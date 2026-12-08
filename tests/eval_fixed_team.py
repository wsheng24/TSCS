from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from envs.overcooked_env import OvercookedMadrona
from inf_div.envs.make_env import resolve_num_players
from qual.config import DEFAULT_LAYOUT, default_predictor_root
from tests.eval_with_pool import _augment_obs, load_model, seed_all


DEFAULT_TIME_SECONDS = 80
DEFAULT_ROUNDS = 3
DEFAULT_SEED = 1
MAX_ROUNDS = 1000


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate one fixed team: one model file per player slot.")
    parser.add_argument("--layout", type=str, default=DEFAULT_LAYOUT, help="Layout name.")
    parser.add_argument(
        "--num-players",
        type=int,
        default=None,
        help="Number of players. Default: the layout's player count; if given, it must match the layout.",
    )
    parser.add_argument(
        "--agents",
        type=str,
        nargs="+",
        required=True,
        help="Path to one model file per player slot, in slot order.",
    )
    parser.add_argument("--time", type=int, default=DEFAULT_TIME_SECONDS, help="Seconds per episode (1s = 5 steps).")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS, help="Number of repeated runs to average.")
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help=f"Base seed; round i (from 0) uses seed * {MAX_ROUNDS} + i."
    )
    parser.add_argument(
        "--unstick",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sample actions on steps whose state was already seen in the episode.",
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


def check_agent_count(agents: list[str], num_players: int, layout: str) -> None:
    """Raise if the number of agent files differs from the player count."""
    if len(agents) != num_players:
        raise ValueError(f"--agents needs {num_players} model files for layout '{layout}', got {len(agents)}.")


def check_rounds(rounds: int) -> None:
    """Raise if there are more rounds than per-seed round seeds."""
    if rounds > MAX_ROUNDS:
        raise ValueError(f"--rounds must be at most {MAX_ROUNDS}, got {rounds}.")


def load_team(
    agents: list[str],
    layout: str,
    num_players: int,
    training_runs_root: Path,
    transformer_run_name: str | None,
) -> dict[int, object]:
    """Load one controller per player slot, in slot order."""
    ctrls: dict[int, object] = {}
    for pid, spec in enumerate(agents, start=1):
        model, path, kind = load_model(
            spec,
            layout,
            num_players,
            pid,
            training_runs_root=training_runs_root,
            transformer_run_name=transformer_run_name,
        )
        if hasattr(model, "reset"):
            model.reset()
        ctrls[pid] = model
        print(f"[load] pid{pid} -> {path} ({kind})")
    return ctrls


def state_key(obs_list) -> bytes:
    """Return the raw slot-0 observation as a hashable environment state."""
    return obs_list[0].obs[0].detach().cpu().numpy().tobytes()


def seen_before(state: bytes, seen: set[bytes]) -> bool:
    """Return True if the state was already seen in this episode; otherwise remember it."""
    if state in seen:
        return True
    seen.add(state)
    return False


@torch.no_grad()
def run_once(
    layout: str, seconds: int, ctrls: dict[int, object], num_players: int, unstick: bool
) -> tuple[float, int]:
    """Run one episode, sampling on repeated states if unstick is on; return the reward and sampled steps."""
    steps = max(1, int(seconds) * 5)
    env = OvercookedMadrona(
        layout_name=layout,
        num_envs=1,
        gpu_id=0,
        debug_compile=False,
        use_cpu=True,
        use_env_cpu=True,
        ego_agent_idx=0,
        horizon=steps,
        num_players=num_players,
    )

    prev_r = {pid: 0.0 for pid in range(1, num_players + 1)}
    need_reset = {pid: True for pid in range(1, num_players + 1)}
    total_reward = 0.0
    seen: set[bytes] = set()
    sampled_steps = 0

    for _ in range(steps):
        obs_list = env.get_obs()
        is_deterministic = not (unstick and seen_before(state_key(obs_list), seen))
        sampled_steps += int(not is_deterministic)
        idxs: list[int] = []
        for s in range(num_players):
            pid = s + 1
            model = ctrls[pid]
            obs = obs_list[s].obs[0].detach().cpu().numpy().astype(np.float32, copy=False)
            expected_c = int(model.observation_space.shape[-1])
            obs = _augment_obs(obs, pid, total_roles=num_players, expected_c=expected_c)
            try:
                act_idx, _ = model.predict(
                    obs,
                    deterministic=is_deterministic,
                    reward=float(prev_r[pid]),
                    done=bool(need_reset[pid]),
                )
            except TypeError:
                act_idx, _ = model.predict(obs, deterministic=is_deterministic)
            need_reset[pid] = False
            act_idx = int(np.asarray(act_idx).item()) if np.asarray(act_idx).shape != () else int(act_idx)
            idxs.append(act_idx)

        for pid in range(1, num_players + 1):
            model = ctrls[pid]
            if hasattr(model, "record_step"):
                model.record_step(env=env, joint_action_indices=idxs)

        acts_tensor = torch.tensor(idxs, dtype=torch.int32).view(num_players, 1, 1)
        _, rewards, dones, _ = env.n_step(acts_tensor)

        try:
            r_t = float(rewards[0, 0].item())
        except Exception:
            r_t = 0.0
        total_reward += r_t
        for pid in range(1, num_players + 1):
            prev_r[pid] = r_t

        done_flag = bool(dones[0].item()) if hasattr(dones, "__getitem__") else bool(dones)
        if done_flag:
            for pid in range(1, num_players + 1):
                need_reset[pid] = True
                if hasattr(ctrls[pid], "mark_done"):
                    ctrls[pid].mark_done()
            break

    try:
        env.close()
    except Exception:
        pass
    return total_reward, sampled_steps


def print_summary(layout: str, agents: list[str], rounds: int, seconds: int, rewards: list[float]) -> None:
    """Print the per-round rewards and their mean."""
    mean_r = float(np.mean(rewards)) if rewards else 0.0
    print("\n=== Team Evaluation Summary ===")
    print(f"Layout: {layout}")
    print(f"Agents: {agents}")
    print(f"Rounds: {rounds}, Time per round: {seconds}s ({seconds * 5} steps)")
    print(f"Rewards per round: {[f'{r:.3f}' for r in rewards]}")
    print(f"Average reward: {mean_r:.3f}")


def main() -> None:
    args = parse_args()
    layout = str(args.layout)
    num_players = resolve_num_players(layout, args.num_players)
    check_agent_count(args.agents, num_players, layout)
    check_rounds(args.rounds)
    training_runs_root = (args.predictor_root or default_predictor_root(layout)) / "training_runs"

    seed_all(args.seed)
    ctrls = load_team(args.agents, layout, num_players, training_runs_root, args.transformer_run_name)

    rewards: list[float] = []
    for i in range(args.rounds):
        seed_all(args.seed * MAX_ROUNDS + i)
        r, sampled = run_once(
            layout=layout, seconds=args.time, ctrls=ctrls, num_players=num_players, unstick=args.unstick
        )
        rewards.append(r)
        line = f"Round {i + 1:02d}: reward = {r:.3f}"
        print(f"{line}, sampled steps = {sampled}" if args.unstick else line)

    print_summary(layout, args.agents, args.rounds, args.time, rewards)


if __name__ == "__main__":
    main()
