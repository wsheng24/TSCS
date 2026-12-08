"""LLM teammates play Overcooked with one trained AI agent; every prompt and reply is logged to --out-dir."""
from __future__ import annotations

import argparse
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from envs.overcooked_env import OvercookedMadrona
from inf_div.envs.make_env import resolve_num_players
from qual.config import DEFAULT_LAYOUT, default_predictor_root
from tests.eval_with_pool import _augment_obs, load_model, seed_all
from tests.game_utils import (
    AIDX,
    build_id2s_mapping_from_spawns,
    decode_positions_dirs_held_and_objects,
    decode_pots_from_slot0,
    load_grid_from_layout_name,
    normalize_action,
    pack_actions_in_s_order,
    render_board,
    render_state_text,
)


THIS_DIR = Path(__file__).resolve().parent
GAME_MANUAL_PATH = THIS_DIR / "game_manual.txt"
PERSONALITY_DIR = THIS_DIR / "personalities"
PERSONALITIES = ("agreeable", "extraversion", "neuroticism")
PROVIDERS = ("openai", "genai")
DEFAULT_MODELS = {"openai": "gpt-5-mini", "genai": "gemini-2.5-flash-lite"}
API_KEY_ENV = {"openai": "OPENAI_API_KEY", "genai": "GEMINI_API_KEY"}
DEFAULT_PERSONALITY = "extraversion"
DEFAULT_PROVIDER = "openai"
DEFAULT_AGENT_IDX = 0
DEFAULT_STEPS = 400
DEFAULT_SEED = 1
GPU_ID = 0
USE_CPU = True
USE_ENV_CPU = True
HORIZON = 400
MAX_RETRIES = 3
RETRY_WAIT_SECONDS = (2, 4, 8)
LLM_NAME = "LLMPartner"
AI_NAME = "AI"
PROMPT_HISTORY_FILE = "prompt_history.txt"
KEY_LIKE = re.compile(r"\b(sk-[A-Za-z0-9_*\-]{6,}|AIza[0-9A-Za-z_\-]{10,})")


@dataclass(frozen=True)
class LLMSettings:
    """Provider, model, and API key used for every LLM call."""

    provider: str
    model: str
    api_key: str


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Play Overcooked with LLM teammates and one trained AI agent.")
    parser.add_argument("--layout", type=str, default=DEFAULT_LAYOUT, help="Layout name.")
    parser.add_argument(
        "--num-players",
        type=int,
        default=None,
        help="Number of players. Default: the layout's player count; if given, it must match the layout.",
    )
    parser.add_argument("--agent", type=str, required=True, help="Path to the AI agent's model file.")
    parser.add_argument(
        "--agent-idx",
        type=int,
        default=DEFAULT_AGENT_IDX,
        help="0-based slot the AI agent plays; the LLM plays every other slot.",
    )
    parser.add_argument("--personality", type=str, default=DEFAULT_PERSONALITY, choices=PERSONALITIES)
    parser.add_argument(
        "--provider",
        type=str,
        default=DEFAULT_PROVIDER,
        choices=PROVIDERS,
        help="LLM provider; the key is read from OPENAI_API_KEY (openai) or GEMINI_API_KEY (genai).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="LLM model. Default: gpt-5-mini (openai) or gemini-2.5-flash-lite (genai).",
    )
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="Number of game steps.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed for the AI agent's sampled actions.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Folder for the prompt history. Default: runs/llm/<layout>/<personality>.",
    )
    parser.add_argument(
        "--predictor-root",
        type=Path,
        default=None,
        help="Predictor folder for a TSCS agent. Default: runs/predictor/<layout>.",
    )
    parser.add_argument(
        "--transformer-run-name",
        type=str,
        default=None,
        help="Predictor run under <predictor-root>/training_runs; required when there is more than one.",
    )
    return parser.parse_args()


def require_api_key(provider: str) -> str:
    """Return the provider's API key from its environment variable; raise if it is not set."""
    name = API_KEY_ENV[provider]
    key = os.environ.get(name, "").strip()
    if not key:
        raise RuntimeError(f"{name} is not set. Set it in the environment to use --provider {provider}.")
    return key


def check_agent_idx(agent_idx: int, num_players: int) -> None:
    """Raise if the AI agent's slot is outside the layout's player slots."""
    if not 0 <= agent_idx < num_players:
        raise ValueError(f"--agent-idx must be in [0, {num_players}), got {agent_idx}.")


def default_out_dir(layout: str, personality: str) -> Path:
    """Return the default prompt-history folder runs/llm/<layout>/<personality>."""
    return Path("runs") / "llm" / layout / personality


def load_text(path: Path) -> str:
    """Return the stripped text of a prompt file."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def load_agent(
    path: str,
    layout: str,
    num_players: int,
    pid: int,
    training_runs_root: Path,
    transformer_run_name: str | None,
):
    """Load the AI agent with load_model from tests/eval_with_pool.py and reset it."""
    model, resolved_path, model_kind = load_model(
        path,
        layout,
        num_players,
        pid,
        training_runs_root=training_runs_root,
        transformer_run_name=transformer_run_name,
    )
    if hasattr(model, "reset"):
        model.reset()
    print(f"[AI] loaded layout={layout} pid={pid} path={resolved_path} kind={model_kind}")
    return model


def _append_recent(history: Dict[int, List], pid: int, value, limit: int = 5) -> None:
    items = history.setdefault(pid, [])
    items.append(value)
    if len(items) > limit:
        del items[:-limit]


def _append_prompt_history(
    *,
    path: Path,
    tick: int,
    query_pid: int,
    prompt_text: str,
    raw_response: str | None = None,
) -> None:
    """Append one prompt and its raw reply to the prompt history file."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"===== PROMPT START tick={tick} player={query_pid} =====\n")
        f.write(prompt_text)
        if not prompt_text.endswith("\n"):
            f.write("\n")
        if raw_response is not None:
            f.write(f"===== RAW RESPONSE START tick={tick} player={query_pid} =====\n")
            f.write(raw_response)
            if not raw_response.endswith("\n"):
                f.write("\n")
            f.write(f"===== RAW RESPONSE END tick={tick} player={query_pid} =====\n")
        f.write(f"===== PROMPT END tick={tick} player={query_pid} =====\n\n")


def _held_to_name(value) -> str:
    if value is None:
        return "nothing"
    if isinstance(value, str):
        return value.lower()
    if isinstance(value, dict) and "SOUP" in value:
        soup = value["SOUP"]
        onions = int(soup.get("onions", 0))
        return f"soup(onions={onions})"
    return str(value)


def _object_to_name(value) -> str:
    if value == "o":
        return "onion"
    if value == "d":
        return "dish"
    if isinstance(value, dict) and value.get("type") == "soup":
        onions = int(value.get("onions", 0))
        ready = int(value.get("ready", 0))
        return f"soup(onions={onions}, ready={ready})"
    return str(value)


def build_llm_state_text(
    *,
    env,
    grid_chars,
    tick: int,
    step_budget: int,
    total_reward: float,
    recent_positions,
    recent_actions,
    query_pid: int,
) -> str:
    pos_by_id, dir_by_id, held_by_id, objects = decode_positions_dirs_held_and_objects(env)
    pots = decode_pots_from_slot0(env, grid_chars)
    board = render_board(int(env.width), int(env.height), grid_chars, pos_by_id, objects)

    lines: List[str] = []
    lines.append(f"Current step: {tick} / {step_budget}")
    lines.append(f"Total reward so far: {total_reward}")
    lines.append(f"You are player {query_pid}.")
    lines.append("Board:")
    lines.extend(board.splitlines())
    lines.append("Your current state:")
    lines.append(f"- position: {pos_by_id[query_pid]}")
    lines.append(f"- facing: {dir_by_id[query_pid]}")
    lines.append(f"- holding: {_held_to_name(held_by_id[query_pid])}")
    lines.append("Your recent history:")
    lines.append(f"- recent_positions: {recent_positions.get(query_pid, [])}")
    lines.append(f"- recent_actions: {recent_actions.get(query_pid, [])}")
    lines.append("Teammates:")
    for pid in range(1, int(env.num_players) + 1):
        if pid == query_pid:
            continue
        lines.append(
            f"- player {pid}: position={pos_by_id[pid]}, facing={dir_by_id[pid]}, "
            f"holding={_held_to_name(held_by_id[pid])}, "
            f"recent_positions={recent_positions.get(pid, [])}, "
            f"recent_actions={recent_actions.get(pid, [])}"
        )
    lines.append("Loose objects:")
    for (x, y), sym in sorted(objects.items()):
        lines.append(f"- ({x}, {y}): {_object_to_name(sym)}")
    lines.append("Pots:")
    for pot in pots:
        lines.append(
            f"- ({pot['x']}, {pot['y']}): state={pot['state']}, onions={pot['onions']}, "
            f"remaining={pot['remaining']:.0f}, ready={pot['ready']}"
        )
    lines.append("Legal actions:")
    lines.append("north, south, east, west, stay, interact")
    return "\n".join(lines)


def build_llm_prompt_text(
    *,
    layout: str,
    personality_name: str,
    personality_text: str,
    manual_text: str,
    llm_state_text: str,
    query_pid: int,
    include_personality: bool,
    include_manual: bool,
) -> str:
    lines: List[str] = []
    manual_intro = f"You are controlling player `{query_pid}`"
    lines.append(f"Layout: {layout}")
    lines.append(f"Queried player: {query_pid}")
    if include_personality:
        lines.append(f"Personality: {personality_name}")
        lines.append("")
        lines.append("Personality:")
        lines.append(personality_text)
        lines.append("")
    if include_manual:
        lines.append("Game manual:")
        lines.append(manual_intro)
        lines.append("")
        lines.append(manual_text)
        lines.append("")
    lines.append("Current state:")
    lines.append(llm_state_text)
    lines.append("")
    lines.append("FINAL instruction:")
    lines.append("Return exactly one legal action word and nothing else.")
    lines.append("Your entire response MUST BE exactly ONLY ONE of:")
    lines.append("north")
    lines.append("south")
    lines.append("east")
    lines.append("west")
    lines.append("stay")
    lines.append("interact")
    return "\n".join(lines)


def _parse_legal_action(text: str) -> tuple[str, bool]:
    cleaned = (text or "").strip().lower()
    legal = {"north", "south", "east", "west", "stay", "interact"}
    if cleaned in legal:
        return cleaned, True

    matches: List[str] = []
    for token in re.findall(r"[a-z]+", cleaned):
        normalized = normalize_action(token)
        if normalized in legal:
            matches.append(normalized)
    if matches:
        return matches[-1], False
    return "stay", False


def _redact(text: str, api_key: str) -> str:
    """Remove the API key and anything key-like from a message before it is printed."""
    if api_key:
        text = text.replace(api_key, "<redacted>")
    return KEY_LIKE.sub("<redacted>", text)


def _call_genai(*, prompt_text: str, model: str, api_key: str) -> str:
    """Send one prompt to Gemini and return the reply text."""
    from google import genai

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt_text,
    )
    return getattr(response, "text", "") or ""


def _call_openai(*, prompt_text: str, model: str, api_key: str) -> str:
    """Send one prompt to OpenAI and return the reply text."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key, max_retries=0)
    response = client.responses.create(
        model=model,
        input=prompt_text,
    )
    output_text = getattr(response, "output_text", None)
    if output_text:
        return output_text
    return ""


def _call_llm(*, settings: LLMSettings, prompt_text: str) -> str:
    """Send one prompt to the selected provider; its SDK is imported only here."""
    call = _call_openai if settings.provider == "openai" else _call_genai
    return call(prompt_text=prompt_text, model=settings.model, api_key=settings.api_key)


def _call_llm_with_retries(*, pid: int, layout: str, settings: LLMSettings, prompt_text: str) -> str:
    """Call the LLM; retry a failed call up to MAX_RETRIES times after waiting RETRY_WAIT_SECONDS, then raise."""
    error = ""
    for attempt in range(1, MAX_RETRIES + 2):
        try:
            return _call_llm(settings=settings, prompt_text=prompt_text)
        except Exception as exc:
            error = _redact(f"{type(exc).__name__}: {exc}", settings.api_key)
            print(f"[LLM] pid={pid} layout={layout} provider={settings.provider} call {attempt} failed: {error}")
            if attempt <= MAX_RETRIES:
                time.sleep(RETRY_WAIT_SECONDS[attempt - 1])
    raise RuntimeError(f"LLM call for player {pid} failed {MAX_RETRIES + 1} times; last error: {error}")


def _choose_llm_action(
    *,
    pid: int,
    layout: str,
    settings: LLMSettings,
    prompt_text: str,
    tick: int,
    history_path: Path,
) -> str:
    """Ask the LLM for an action; ask again up to MAX_RETRIES times after an invalid reply, then raise."""
    for _ in range(MAX_RETRIES + 1):
        raw_text = _call_llm_with_retries(pid=pid, layout=layout, settings=settings, prompt_text=prompt_text)
        shown_text = _redact(raw_text, settings.api_key)
        _append_prompt_history(
            path=history_path,
            tick=tick,
            query_pid=pid,
            prompt_text=prompt_text,
            raw_response=shown_text,
        )
        action, exact_match = _parse_legal_action(raw_text)
        if exact_match:
            print(
                f"[LLM] pid={pid} layout={layout} provider={settings.provider} "
                f"raw={shown_text!r} parsed={action}"
            )
            return action
        print(
            f"[LLM] pid={pid} layout={layout} provider={settings.provider} "
            f"invalid-format response={shown_text!r} "
            f"candidate_action={action!r}"
        )
    raise RuntimeError(
        f"Stopped because the LLM returned an invalid-format response {MAX_RETRIES + 1} times "
        f"for pid={pid}, layout={layout}."
    )


def main():
    args = parse_args()
    settings = LLMSettings(
        provider=args.provider,
        model=args.model or DEFAULT_MODELS[args.provider],
        api_key=require_api_key(args.provider),
    )
    layout = str(args.layout)
    requested_players = resolve_num_players(layout, args.num_players)
    check_agent_idx(args.agent_idx, requested_players)
    out_dir = args.out_dir or default_out_dir(layout, args.personality)
    training_runs_root = (args.predictor_root or default_predictor_root(layout)) / "training_runs"
    seed_all(args.seed)

    env = OvercookedMadrona(
        layout_name=layout,
        num_envs=1,
        gpu_id=GPU_ID,
        debug_compile=True,
        use_cpu=USE_CPU,
        use_env_cpu=USE_ENV_CPU,
        ego_agent_idx=0,
        horizon=HORIZON,
        num_players=requested_players,
    )

    grid_chars = load_grid_from_layout_name(layout)
    actual_players = int(env.num_players)
    ai_pid = args.agent_idx + 1
    controllers = {pid: AI_NAME if pid == ai_pid else LLM_NAME for pid in range(1, actual_players + 1)}

    try:
        id2s, s2id = build_id2s_mapping_from_spawns(env, grid_chars)
    except Exception:
        id2s = {i: i - 1 for i in range(1, actual_players + 1)}
        s2id = {s: s + 1 for s in range(actual_players)}

    manual_text = load_text(GAME_MANUAL_PATH)
    personality_text = load_text(PERSONALITY_DIR / f"{args.personality}.txt")
    _ = s2id
    model = load_agent(args.agent, layout, actual_players, ai_pid, training_runs_root, args.transformer_run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / PROMPT_HISTORY_FILE

    print(
        f"LLM game ready: layout={layout} players={actual_players} horizon={HORIZON} "
        f"step_budget={args.steps}"
    )
    print(f"Controller map: {controllers}")
    print(f"id2s mapping: {id2s}")

    tick = 0
    total_reward = 0.0
    recent_positions: Dict[int, List[tuple[int, int]]] = {pid: [] for pid in range(1, actual_players + 1)}
    recent_actions: Dict[int, List[str]] = {pid: [] for pid in range(1, actual_players + 1)}

    while tick < int(args.steps):
        cur_pos, _, _, _ = decode_positions_dirs_held_and_objects(env)
        for pid in range(1, actual_players + 1):
            _append_recent(recent_positions, pid, cur_pos[pid])

        print()
        state_text = render_state_text(
            env=env,
            grid_chars=grid_chars,
            tick=tick,
            step_budget=int(args.steps),
            total_reward=total_reward,
            recent_positions=recent_positions,
            recent_actions=recent_actions,
        )
        print(state_text)

        acts_by_id = {pid: "stay" for pid in range(1, actual_players + 1)}
        obs_list = env.get_obs()
        for pid in range(1, actual_players + 1):
            if controllers[pid] == LLM_NAME:
                llm_state_text = build_llm_state_text(
                    env=env,
                    grid_chars=grid_chars,
                    tick=tick,
                    step_budget=int(args.steps),
                    total_reward=total_reward,
                    recent_positions=recent_positions,
                    recent_actions=recent_actions,
                    query_pid=pid,
                )
                llm_prompt_text = build_llm_prompt_text(
                    layout=layout,
                    personality_name=args.personality,
                    personality_text=personality_text,
                    manual_text=manual_text,
                    llm_state_text=llm_state_text,
                    query_pid=pid,
                    include_personality=True,
                    include_manual=True,
                )
                acts_by_id[pid] = normalize_action(
                    _choose_llm_action(
                        pid=pid,
                        layout=layout,
                        settings=settings,
                        prompt_text=llm_prompt_text,
                        tick=tick,
                        history_path=history_path,
                    )
                )
                continue

            s = id2s.get(pid, pid - 1)
            obs = obs_list[s].obs[0].detach().cpu().numpy().astype(np.float32, copy=False)
            expected_c = int(model.observation_space.shape[-1])
            obs = _augment_obs(obs, pid, total_roles=actual_players, expected_c=expected_c)
            act_idx, _ = model.predict(obs, deterministic=False)
            acts_by_id[pid] = {
                0: "north",
                1: "south",
                2: "east",
                3: "west",
                4: "stay",
                5: "interact",
            }[int(act_idx)]

        acts_s = pack_actions_in_s_order(acts_by_id, id2s, actual_players)
        idxs = [int(AIDX[a]) for a in acts_s]

        print("Chosen actions:")
        for pid in range(1, actual_players + 1):
            print(
                f"  P{pid}: controller={controllers[pid]} "
                f"action={acts_by_id[pid]}"
            )
            _append_recent(recent_actions, pid, acts_by_id[pid])

        if hasattr(model, "record_step"):
            model.record_step(env=env, joint_action_indices=idxs)

        acts_tensor = torch.tensor(idxs, dtype=torch.int32).view(actual_players, 1, 1)
        _, rewards, dones, _ = env.n_step(acts_tensor)

        try:
            reward_total = float(rewards[0, 0].item())
        except Exception:
            reward_total = float(rewards.sum().item()) if hasattr(rewards, "sum") else 0.0
        total_reward += reward_total

        try:
            done_flag = bool(dones[0].item())
        except Exception:
            done_flag = bool(dones)

        print(f"Step result: reward={reward_total} total_reward={total_reward} done={done_flag}")

        tick += 1
        if done_flag:
            if hasattr(model, "mark_done"):
                model.mark_done()
            print()
            cur_pos, _, _, _ = decode_positions_dirs_held_and_objects(env)
            for pid in range(1, actual_players + 1):
                _append_recent(recent_positions, pid, cur_pos[pid])
            print(
                render_state_text(
                    env=env,
                    grid_chars=grid_chars,
                    tick=tick,
                    step_budget=int(args.steps),
                    total_reward=total_reward,
                    recent_positions=recent_positions,
                    recent_actions=recent_actions,
                )
            )
            print("Episode finished.")
            return

    print("Reached step budget.")


if __name__ == "__main__":
    main()
