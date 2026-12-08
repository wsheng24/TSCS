import argparse
import ipaddress
import json
import os
import random
import re
import threading
import time
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, request, send_file

from envs.overcooked_env import OvercookedMadrona
from inf_div.envs.make_env import resolve_num_players
from qual.config import DEFAULT_LAYOUT, default_predictor_root
from tests.eval_with_pool import load_model, seed_all
from tests.game_utils import (
    AIDX,
    build_id2s_mapping_from_spawns,
    decode_positions_dirs_held_and_objects,
    decode_pots_from_slot0,
    find_spawn_positions_from_grid,
    load_grid_from_layout_name,
    normalize_action,
    pack_actions_in_s_order,
)

app = Flask(__name__)

PAGE_PATH = Path(__file__).resolve().parent / "index.html"
LAYOUTS_DIR = Path(__file__).resolve().parents[2] / "layouts"
DEFAULT_OUT_DIR = Path("runs") / "human_study"
DEFAULT_METHOD = "AI"
DEFAULT_MODE = "formal"
DEFAULT_AGENT_IDX = 0
DEFAULT_SEED = 1
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5000
MODES = ("formal", "practice", "replay")
LABEL_RE = re.compile(r"[A-Za-z0-9_-]+")

IDX2A = {v: k for k, v in AIDX.items()}
DEFAULT_STEP_BUDGET = 400
NUM_PLAYERS = 3
RANDOM_ACTIONS = ("north", "south", "east", "west", "stay", "interact")
REPLACE_ATTEMPTS = 10
REPLACE_WAIT_SECONDS = 0.2

# Filled from the command-line arguments by configure().
USER_STUDY_CONFIG: dict = {}
SETTINGS: dict = {}

ENV = {
    "env": None,
    "layout": None,
    "n_players": 0,
    "horizon": 0,
    "ticks": 0,
    "grid_chars": None,
    "id2s": None,
    "s2id": None,
    "create_params": None,
    "controllers": {pid: "Human" for pid in range(1, NUM_PLAYERS + 1)},
    "ai_models": {},
    "mode": DEFAULT_MODE,
    "game_id": None,
    "human_players": [],
    "history": None,
    "history_path": None,
    "replay_steps": [],
    "replay_index": 0,
    "game_over": False,
}

def _init_step_budget(env: dict, step_budget: int | None = None):
    env["step_budget"] = int(step_budget or DEFAULT_STEP_BUDGET)


def _display_controller_name(name: str) -> str:
    return str(name)


def _public_controller_name(name: str) -> str:
    return "Human" if name == "Human" else "AI"


def _ai_names() -> tuple[str, ...]:
    """Return the controller names played by the AI agent: the --method label."""
    return (SETTINGS["method"],)


def _sanitize_game_id(game_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(game_id or "").strip())
    return cleaned.strip("._-")


def _normalize_ai_players(ai_players) -> dict[int, str]:
    out = {}
    for pid, name in (ai_players or {}).items():
        out[int(pid)] = str(name)
    return out


def _validate_user_study_config(config: dict) -> dict:
    mode = str(config.get("mode", "formal")).lower()
    if mode not in ("formal", "practice", "replay"):
        raise ValueError("--mode must be formal, practice, or replay")

    n_players = int(config.get("n_players", NUM_PLAYERS))
    if n_players not in (2, 3):
        raise ValueError("--num-players must be 2 or 3 for the study app")

    human_players = sorted(int(pid) for pid in config.get("human_players", []))
    ai_players = _normalize_ai_players(config.get("ai_players", {}))
    game_id = _sanitize_game_id(config.get("game_id", ""))
    player_ids = set(range(1, n_players + 1))

    if mode in ("formal", "practice"):
        expected_humans = 1 if n_players == 2 else 2
        if len(human_players) != expected_humans:
            raise ValueError(f"{mode} mode with {n_players} players needs {expected_humans} human player(s)")
        if len(ai_players) != 1:
            raise ValueError(f"{mode} mode needs exactly one AI player")
        if set(human_players) - player_ids or set(ai_players) - player_ids:
            raise ValueError("human_players and ai_players must be within 1..n_players")
        if set(human_players) & set(ai_players):
            raise ValueError("human_players and ai_players cannot overlap")
        if set(human_players) | set(ai_players) != player_ids:
            raise ValueError("human_players and ai_players must cover all configured players")
        for name in ai_players.values():
            if name not in _ai_names():
                raise ValueError(f"Unsupported AI controller: {name}")
    if mode in ("formal", "practice") and not game_id:
        raise ValueError("--game-id is required for formal and practice modes")

    return {
        "mode": mode,
        "game_id": game_id,
        "layout": str(config.get("layout") or DEFAULT_LAYOUT),
        "n_players": n_players,
        "human_players": human_players,
        "ai_players": ai_players,
        "step_budget": int(config.get("step_budget") or DEFAULT_STEP_BUDGET),
        "replay_file": config.get("replay_file"),
    }


def _active_config() -> dict:
    return _validate_user_study_config(USER_STUDY_CONFIG)


def _controllers_from_config(config: dict) -> dict[int, str]:
    controllers = {}
    for pid in range(1, int(config["n_players"]) + 1):
        controllers[pid] = "Human" if pid in config["human_players"] else config["ai_players"].get(pid, "Human")
    return controllers


def _history_run_dir(config: dict, controllers: dict[int, str]) -> str:
    if config["mode"] == "practice":
        return os.path.join(SETTINGS["out_dir"], config["layout"], config["mode"], config["game_id"])
    ai_names = [ctrl for ctrl in controllers.values() if ctrl != "Human"]
    ai_type = _display_controller_name(ai_names[0] if ai_names else "unknown").lower()
    return os.path.join(SETTINGS["out_dir"], config["layout"], config["mode"], ai_type, config["game_id"])


def _history_metadata(config: dict, controllers: dict[int, str]) -> dict:
    return {
        "mode": config["mode"],
        "game_id": config.get("game_id"),
        "layout": config["layout"],
        "n_players": int(config["n_players"]),
        "step_budget": int(config["step_budget"]),
        "controllers": {str(k): v for k, v in controllers.items()},
        "controller_display": {str(k): _display_controller_name(v) for k, v in controllers.items()},
        "public_controllers": {str(k): _public_controller_name(v) for k, v in controllers.items()},
        "human_players": [int(pid) for pid in config["human_players"]],
        "ai_players": {str(k): v for k, v in config["ai_players"].items()},
    }


def _new_history(config: dict, controllers: dict[int, str]) -> tuple[dict | None, str | None]:
    """Create and write the log of a new game; return (None, None) in replay mode; raise if it cannot be created."""
    if config["mode"] not in ("formal", "practice"):
        return None, None

    out_dir = _history_run_dir(config, controllers)
    if os.path.exists(out_dir):
        raise FileExistsError(f"Game history path already exists for game_id '{config['game_id']}': {out_dir}")
    os.makedirs(out_dir, exist_ok=False)
    path = os.path.join(out_dir, f"{config['game_id']}.json")
    history = {"metadata": _history_metadata(config, controllers), "steps": []}
    _write_history(history, path)
    return history, path


def _write_history(history: dict, path: str) -> None:
    """Write a game log through a temporary file."""
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
        f.write("\n")
    _replace_with_retries(tmp_path, path)


def _replace_with_retries(src: str, dst: str) -> None:
    """Replace dst with src, retrying while another process holds the file; raise after the last attempt."""
    for attempt in range(1, REPLACE_ATTEMPTS + 1):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == REPLACE_ATTEMPTS:
                raise
            time.sleep(REPLACE_WAIT_SECONDS)


def _save_history() -> None:
    history = ENV.get("history")
    path = ENV.get("history_path")
    if not history or not path:
        return
    _write_history(history, path)


def _record_history_step(actions_by_id: dict[int, str], reward: float, done: bool) -> None:
    history = ENV.get("history")
    if not history:
        return
    total_score = float(ENV.get("episode_reward", 0.0)) + float(reward)
    ENV["episode_reward"] = total_score
    history["steps"].append(
        {
            "step": int(ENV.get("ticks", 0)),
            "actions_by_player": {str(k): v for k, v in sorted(actions_by_id.items())},
            "reward": float(reward),
            "total_score": total_score,
            "done": bool(done),
        }
    )
    _save_history()


def _load_replay_file(path: str) -> dict:
    if not path:
        raise ValueError("--replay-file is required for replay mode")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data.get("steps"), list) or not isinstance(data.get("metadata"), dict):
        raise ValueError(f"Invalid replay file: {path}")
    return data


def _create_overcooked_env(layout: str, n_players: int, gpu_id: int, use_cpu: bool, use_env_cpu: bool, horizon: int):
    return OvercookedMadrona(
        layout_name=layout,
        num_envs=1,
        gpu_id=gpu_id,
        debug_compile=True,
        use_cpu=use_cpu,
        use_env_cpu=use_env_cpu,
        ego_agent_idx=0,
        horizon=horizon,
        num_players=n_players,
    )


def _get_ai_model(name: str, layout: str, pid: int):
    """Return the AI agent for a player slot, loading --agent with load_model on first use in this game."""
    if name not in _ai_names():
        raise KeyError(f"Unsupported controller name: {name}")

    cache_key = f"{layout}:{name}:pid{pid}"
    if cache_key in ENV["ai_models"]:
        return ENV["ai_models"][cache_key]

    env_obj = ENV.get("env")
    if env_obj is None:
        raise RuntimeError("Environment must be created before loading models")

    model, path, model_kind = load_model(
        SETTINGS["agent"],
        layout,
        int(env_obj.num_players),
        pid,
        training_runs_root=SETTINGS["training_runs_root"],
        transformer_run_name=SETTINGS["transformer_run_name"],
    )
    ENV["ai_models"][cache_key] = model
    print(f"[AI] {name} loaded ({model_kind}): layout='{layout}', pid={pid}, path='{path}'")
    return model


def _ai_action(model, obs_list, id2s: dict[int, int], pid: int) -> str:
    """Return the action the AI agent samples for its player slot."""
    s = id2s.get(pid, pid - 1)
    obs = obs_list[s].obs[0].detach().cpu().numpy().astype(np.float32, copy=False)
    act_idx, _ = model.predict(obs, deterministic=False)
    return IDX2A[int(act_idx)]


def _choose_ai_actions(env, controllers: dict[int, str], acts_by_id: dict[int, str], id2s: dict[int, int],
                       layout: str, mode: str) -> None:
    """Set the action of every AI slot (random in practice mode); raise if the agent cannot act."""
    obs_list = None if mode == "practice" else env.get_obs()
    for pid in range(1, len(acts_by_id) + 1):
        ctrl = controllers.get(pid, "Human")
        if ctrl == "Human":
            continue
        if mode == "practice":
            acts_by_id[pid] = random.choice(RANDOM_ACTIONS)
            continue
        if ctrl not in _ai_names():
            continue
        model = _get_ai_model(ctrl, layout, pid=pid)
        acts_by_id[pid] = _ai_action(model, obs_list, id2s, pid)


def _record_ai_steps(env, controllers: dict[int, str], idxs: list[int], layout: str, mode: str) -> None:
    """Pass the joint action to every AI agent that keeps a history; raise if one cannot."""
    for pid in range(1, len(idxs) + 1):
        ctrl = controllers.get(pid, "Human")
        if mode == "practice" or ctrl not in _ai_names():
            continue
        model = _get_ai_model(ctrl, layout, pid=pid)
        if hasattr(model, "record_step"):
            model.record_step(env=env, joint_action_indices=idxs)


@app.route("/")
def root():
    return send_file(PAGE_PATH)


@app.get("/api/layouts")
def api_layouts():
    if not os.path.isdir(LAYOUTS_DIR):
        return jsonify({"layouts": []})
    names = [os.path.splitext(f)[0] for f in os.listdir(LAYOUTS_DIR) if f.endswith(".layout")]
    names.sort()
    return jsonify({"layouts": names})


@app.get("/api/config")
def api_config():
    try:
        config = _active_config()
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    controllers = _controllers_from_config(config) if config["mode"] != "replay" else {}
    return jsonify(
        {
            **config,
            "ai_players": {str(k): v for k, v in config["ai_players"].items()},
            "controllers": {str(k): v for k, v in controllers.items()},
            "controller_display": {str(k): _public_controller_name(v) for k, v in controllers.items()},
        }
    )


@app.post("/api/env/create")
def api_env_create():
    try:
        config = _active_config()
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    replay_data = None
    if config["mode"] == "replay":
        try:
            replay_data = _load_replay_file(config["replay_file"])
            meta = replay_data["metadata"]
            config["layout"] = str(meta["layout"])
            config["n_players"] = int(meta["n_players"])
            config["human_players"] = [int(pid) for pid in meta.get("human_players", [])]
            config["ai_players"] = _normalize_ai_players(meta.get("ai_players", {}))
            config["step_budget"] = int(meta.get("step_budget") or DEFAULT_STEP_BUDGET)
        except Exception as e:
            return jsonify({"error": f"replay load failed: {e}"}), 500

    layout = config["layout"]
    n_players = int(config["n_players"])
    gpu_id = 0
    use_cpu = True
    use_env_cpu = True
    horizon = int(config["step_budget"])
    duration_override = config["step_budget"]

    if not layout:
        return jsonify({"error": "missing 'layout'"}), 400

    controllers = _controllers_from_config(config) if config["mode"] != "replay" else {
        int(k): v for k, v in (replay_data["metadata"].get("controllers") or {}).items()
    }
    if config["mode"] in ("formal", "practice"):
        run_dir = _history_run_dir(config, controllers)
        if os.path.exists(run_dir):
            return jsonify({"error": f"Game history path already exists for game_id '{config['game_id']}': {run_dir}"}), 409

    env = _create_overcooked_env(layout, n_players, gpu_id, use_cpu, use_env_cpu, horizon)

    try:
        grid_chars = load_grid_from_layout_name(layout)
    except Exception as e:
        return jsonify({"error": f"layout read failed: {e}"}), 500

    try:
        id2s, s2id = build_id2s_mapping_from_spawns(env, grid_chars)
    except Exception:
        p = int(env.num_players)
        id2s = {i: i - 1 for i in range(1, p + 1)}
        s2id = {s: s + 1 for s in range(p)}

    try:
        history, history_path = _new_history(config, controllers)
    except FileExistsError as e:
        return jsonify({"error": f"No game was started because its log could not be created: {e}"}), 409
    except Exception as e:
        return jsonify({"error": f"No game was started because its log could not be created: {e}"}), 500

    ENV.update(
        {
            "env": env,
            "layout": layout,
            "n_players": int(env.num_players),
            "horizon": horizon,
            "ticks": 0,
            "grid_chars": grid_chars,
            "id2s": None,
            "s2id": None,
            "ai_models": {},
            "controllers": controllers,
            "mode": config["mode"],
            "game_id": config.get("game_id"),
            "human_players": list(config["human_players"]),
            "history": history,
            "history_path": history_path,
            "replay_steps": replay_data["steps"] if replay_data else [],
            "replay_index": 0,
            "episode_reward": 0.0,
            "game_over": False,
        }
    )
    _init_step_budget(ENV, step_budget=duration_override)
    ENV["create_params"] = {
        "layout_name": layout,
        "num_envs": 1,
        "gpu_id": gpu_id,
        "debug_compile": True,
        "use_cpu": use_cpu,
        "use_env_cpu": use_env_cpu,
        "ego_agent_idx": 0,
        "horizon": horizon,
        "num_players": n_players,
    }
    ENV["id2s"] = id2s
    ENV["s2id"] = s2id

    spawns_from_grid = find_spawn_positions_from_grid(grid_chars)
    pos0, _, _, _ = decode_positions_dirs_held_and_objects(env)

    return jsonify(
        {
            "ok": True,
            "layout": layout,
            "engine_n_players": int(env.num_players),
            "requested_n_players": n_players,
            "width": int(env.width),
            "height": int(env.height),
            "horizon": horizon,
            "step_budget": int(ENV["step_budget"]),
            "mode": config["mode"],
            "game_id": config.get("game_id"),
            "human_players": list(config["human_players"]),
            "controllers": {str(k): v for k, v in controllers.items()},
            "controller_display": {str(k): _public_controller_name(v) for k, v in controllers.items()},
            "history_path": ENV.get("history_path"),
            "replay_length": len(ENV.get("replay_steps") or []),
            "spawn_from_grid": spawns_from_grid,
            "decoded_spawn": pos0,
            "id2s": id2s,
        }
    )


def _formal_reset_message() -> str:
    """Return the message that refuses a reset in formal mode."""
    return (
        f"Reset is not allowed in formal mode. The log of game '{ENV.get('game_id')}' is kept unchanged at "
        f"{ENV.get('history_path')}. Restart the server with a new --game-id to play another game."
    )


def _next_practice_game_id(config: dict, controllers: dict[int, str]) -> str:
    """Return the first '<game_id>_<n>' (n >= 2) whose practice log folder does not exist yet."""
    n = 2
    while os.path.exists(_history_run_dir({**config, "game_id": f"{config['game_id']}_{n}"}, controllers)):
        n += 1
    return f"{config['game_id']}_{n}"


@app.post("/api/env/reset")
def api_env_reset():
    old_env = ENV.get("env")
    if old_env is None:
        return jsonify({"error": "env not created"}), 400

    params = ENV.get("create_params")
    if not params:
        return jsonify({"error": "missing create params to recreate env"}), 500
    if ENV.get("mode") == "formal":
        return jsonify({"error": _formal_reset_message()}), 409

    config = _active_config()
    controllers = ENV.get("controllers") or {}
    if config["mode"] == "practice":
        config["game_id"] = _next_practice_game_id(config, controllers)
    try:
        history, history_path = _new_history(config, controllers)
    except Exception as e:
        return jsonify(
            {"error": f"The game was not reset because its new log could not be created: {e}. "
                      "Restart the server with a new --game-id."}
        ), 409

    env = OvercookedMadrona(**params)
    ENV["env"] = env
    ENV["ticks"] = 0
    ENV["ai_models"] = {}
    ENV["episode_reward"] = 0.0
    ENV["replay_index"] = 0
    ENV["game_over"] = False
    _init_step_budget(ENV, ENV.get("step_budget", DEFAULT_STEP_BUDGET))

    grid_chars = ENV.get("grid_chars") or []
    try:
        id2s, s2id = build_id2s_mapping_from_spawns(env, grid_chars)
    except Exception:
        p = int(env.num_players)
        id2s = {i: i - 1 for i in range(1, p + 1)}
        s2id = {s: s + 1 for s in range(p)}
    ENV["id2s"] = id2s
    ENV["s2id"] = s2id
    ENV["history"] = history
    ENV["history_path"] = history_path
    if history:
        ENV["game_id"] = history["metadata"]["game_id"]

    return jsonify(
        {"ok": True, "id2s": id2s, "step_budget": int(ENV["step_budget"]), "game_id": ENV.get("game_id")}
    )


@app.post("/api/env/step")
def api_env_step():
    env = ENV.get("env")
    if env is None:
        return jsonify({"error": "env not created"}), 400

    data = request.get_json(force=True, silent=True) or {}
    p = int(env.num_players)
    controllers = {int(k): v for k, v in (ENV.get("controllers") or {}).items()}

    acts_by_id = {i: "stay" for i in range(1, p + 1)}
    if isinstance(data.get("actions"), list):
        for item in data["actions"]:
            try:
                pid = int(item.get("id", -1))
                aname = normalize_action(item.get("action", "stay"))
                if 1 <= pid <= p and controllers.get(pid, "Human") == "Human":
                    acts_by_id[pid] = aname
            except Exception:
                pass

    id2s = ENV.get("id2s") or {i: i - 1 for i in range(1, p + 1)}
    active_layout = ENV.get("layout")
    mode = ENV.get("mode", "formal")
    if active_layout is None:
        return jsonify({"error": "active layout is not set"}), 500
    if mode == "replay":
        return jsonify({"error": "use /api/replay/step in replay mode"}), 400
    if ENV.get("game_over"):
        return jsonify(
            {
                "ok": True,
                "done": True,
                "game_over": True,
                "reward": 0.0,
                "step_limit_reached": True,
                "ticks": int(ENV.get("ticks", 0)),
                "step_budget": int(ENV.get("step_budget", DEFAULT_STEP_BUDGET)),
            }
        )
    if mode == "formal" and int(ENV.get("ticks", 0)) >= int(ENV.get("step_budget", DEFAULT_STEP_BUDGET)):
        ENV["game_over"] = True
        return jsonify(
            {
                "ok": True,
                "done": True,
                "game_over": True,
                "reward": 0.0,
                "step_limit_reached": True,
                "ticks": int(ENV.get("ticks", 0)),
                "step_budget": int(ENV.get("step_budget", DEFAULT_STEP_BUDGET)),
            }
        )

    if mode in ("formal", "practice") and not ENV.get("history"):
        return jsonify({"error": "No game log is open, so the step was not played. Create a new game."}), 409

    try:
        _choose_ai_actions(env, controllers, acts_by_id, id2s, active_layout, mode)
    except Exception as e:
        return jsonify({"error": f"The AI agent could not choose its action, so the step was not played: {e}"}), 500

    acts_s = pack_actions_in_s_order(acts_by_id, id2s, p)
    idxs = [int(AIDX[a]) for a in acts_s]

    try:
        _record_ai_steps(env, controllers, idxs, active_layout, mode)
    except Exception as e:
        return jsonify({"error": f"The AI agent could not record the joint action, so the step was not played: {e}"}), 500

    acts_tensor = torch.tensor(idxs, dtype=torch.int32).view(p, 1, 1)
    _, rewards, dones, _ = env.n_step(acts_tensor)
    ENV["ticks"] = int(ENV.get("ticks", 0)) + 1

    try:
        r_total = float(rewards[0, 0].item())
    except Exception:
        r_total = 0.0

    try:
        done_flag = bool(dones[0].item())
    except Exception:
        done_flag = bool(dones)

    _record_history_step(acts_by_id, r_total, done_flag)
    step_limit_reached = mode == "formal" and int(ENV.get("ticks", 0)) >= int(ENV.get("step_budget", DEFAULT_STEP_BUDGET))
    game_over = bool((done_flag and mode != "practice") or step_limit_reached)
    if game_over:
        ENV["game_over"] = True

    if done_flag:
        for pid in range(1, p + 1):
            ctrl = controllers.get(pid, "Human")
            if ctrl not in _ai_names():
                continue
            try:
                model = _get_ai_model(ctrl, active_layout, pid=pid)
                if hasattr(model, "mark_done"):
                    model.mark_done()
            except Exception:
                pass

    return jsonify(
        {
            "ok": True,
            "done": game_over,
            "game_over": game_over,
            "step_limit_reached": bool(step_limit_reached),
            "ticks": int(ENV.get("ticks", 0)),
            "step_budget": int(ENV.get("step_budget", DEFAULT_STEP_BUDGET)),
            "steps_remaining": max(0, int(ENV.get("step_budget", DEFAULT_STEP_BUDGET)) - int(ENV.get("ticks", 0))),
            "reward": r_total,
            "actions_by_player": {str(k): v for k, v in sorted(acts_by_id.items())},
        }
    )


@app.post("/api/replay/step")
def api_replay_step():
    env = ENV.get("env")
    if env is None:
        return jsonify({"error": "env not created"}), 400
    if ENV.get("mode") != "replay":
        return jsonify({"error": "not in replay mode"}), 400

    replay_steps = ENV.get("replay_steps") or []
    replay_index = int(ENV.get("replay_index", 0))
    if replay_index >= len(replay_steps):
        return jsonify({"ok": True, "done": True, "reward": 0.0, "replay_done": True})

    p = int(env.num_players)
    step = replay_steps[replay_index]
    raw_actions = step.get("actions_by_player") or {}
    acts_by_id = {pid: normalize_action(raw_actions.get(str(pid), "stay")) for pid in range(1, p + 1)}
    id2s = ENV.get("id2s") or {i: i - 1 for i in range(1, p + 1)}
    acts_s = pack_actions_in_s_order(acts_by_id, id2s, p)
    idxs = [int(AIDX[a]) for a in acts_s]

    acts_tensor = torch.tensor(idxs, dtype=torch.int32).view(p, 1, 1)
    _, rewards, dones, _ = env.n_step(acts_tensor)
    ENV["ticks"] = int(ENV.get("ticks", 0)) + 1
    ENV["replay_index"] = replay_index + 1

    try:
        r_total = float(rewards[0, 0].item())
    except Exception:
        r_total = float(step.get("reward", 0.0))

    try:
        done_flag = bool(dones[0].item())
    except Exception:
        done_flag = bool(dones)

    return jsonify(
        {
            "ok": True,
            "done": bool(done_flag),
            "reward": r_total,
            "replay_index": int(ENV["replay_index"]),
            "replay_length": len(replay_steps),
            "replay_done": int(ENV["replay_index"]) >= len(replay_steps),
        }
    )


@app.get("/api/state")
def api_state():
    env = ENV.get("env")
    if env is None:
        return jsonify({"error": "env not created"}), 400

    width, height = int(env.width), int(env.height)
    p = int(env.num_players)
    pos_by_id, dir_by_id, held_by_id, objects = decode_positions_dirs_held_and_objects(env)

    players = []
    for pid in range(1, p + 1):
        x, y = pos_by_id[pid]
        players.append({"id": pid, "x": int(x), "y": int(y), "dir": dir_by_id[pid], "held": held_by_id[pid]})

    obj_list = []
    for (x, y), sym in objects.items():
        if isinstance(sym, dict) and sym.get("type") == "soup":
            obj_list.append(
                {
                    "x": int(x),
                    "y": int(y),
                    "type": "soup",
                    "onions": int(sym.get("onions", 0)),
                    "tomatoes": int(sym.get("tomatoes", 0)),
                    "ready": int(sym.get("ready", 0)),
                }
            )
        else:
            obj_list.append({"x": int(x), "y": int(y), "type": {"o": "onion", "t": "tomato", "d": "dish"}[sym]})

    grid_chars = ENV.get("grid_chars") or []
    pots = decode_pots_from_slot0(env, grid_chars)

    return jsonify(
        {
            "width": width,
            "height": height,
            "terrain": ENV.get("grid_chars") or [],
            "players": players,
            "objects": obj_list,
            "pots": pots,
            "ticks": int(ENV.get("ticks", 0)),
            "mode": ENV.get("mode", "formal"),
            "game_id": ENV.get("game_id"),
            "game_over": bool(ENV.get("game_over", False)),
            "step_budget": int(ENV.get("step_budget", DEFAULT_STEP_BUDGET)),
            "steps_remaining": None
            if ENV.get("mode") == "practice"
            else max(0, int(ENV.get("step_budget", DEFAULT_STEP_BUDGET)) - int(ENV.get("ticks", 0))),
            "human_players": [int(pid) for pid in ENV.get("human_players", [])],
            "controllers": {str(k): v for k, v in (ENV.get("controllers") or {}).items()},
            "controller_display": {
                str(k): _public_controller_name(v) for k, v in (ENV.get("controllers") or {}).items()
            },
            "replay_index": int(ENV.get("replay_index", 0)),
            "replay_length": len(ENV.get("replay_steps") or []),
        }
    )


@app.post("/api/controllers/set")
def api_set_controllers():
    data = request.get_json(force=True, silent=True) or {}
    mapping = data.get("controllers") or {}

    new_map = {}
    for k, v in mapping.items():
        try:
            pid = int(k)
        except Exception:
            return jsonify({"ok": False, "error": f"Invalid player id key: {k}"}), 400
        if v not in ("Human", *_ai_names()):
            return jsonify({"ok": False, "error": f"Unknown controller '{v}' for player {pid}"}), 400
        new_map[pid] = v

    config = _active_config()
    if config["mode"] in ("formal", "practice"):
        fixed = _controllers_from_config(config)
        changed = sorted(pid for pid, v in new_map.items() if fixed.get(pid) != v)
        if changed:
            return jsonify(
                {"ok": False, "error": f"Roles are fixed in {config['mode']} mode; "
                                      f"the controller of player(s) {changed} cannot change."}
            ), 409

    cur = ENV.get("controllers") or {}
    cur.update(new_map)
    ENV["controllers"] = cur

    active_layout = ENV.get("layout")
    if ENV.get("env") is None or active_layout is None:
        print("[controllers/set] Env not created yet; stored controllers, skipping warm-load.")
        return jsonify({"ok": True, "controllers": ENV["controllers"], "layout": None})

    for pid, val in cur.items():
        if val == "Human":
            continue
        try:
            _get_ai_model(val, active_layout, pid=pid)
        except Exception as e:
            print("[AI load warning]", e)

    return jsonify({"ok": True, "controllers": ENV["controllers"]})


@app.post("/api/server/stop")
def api_server_stop():
    def stop_process():
        time.sleep(0.2)
        os._exit(0)

    threading.Thread(target=stop_process, daemon=True).start()
    return jsonify({"ok": True, "message": "Server stopping"})


def _assert_startup_history_path_available() -> None:
    config = _active_config()
    if config["mode"] not in ("formal", "practice"):
        return

    controllers = _controllers_from_config(config)
    run_dir = _history_run_dir(config, controllers)
    history_path = os.path.join(run_dir, f"{config['game_id']}.json")
    if os.path.exists(run_dir) or os.path.exists(history_path):
        raise FileExistsError(
            "Game history already exists. Choose another --game-id or --out-dir.\n"
            f"Existing path: {history_path}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Human-study game server: humans play with one AI agent in a browser.")
    parser.add_argument("--agent", type=str, required=True, help="Path to the AI agent's model file.")
    parser.add_argument(
        "--method",
        type=str,
        default=DEFAULT_METHOD,
        help="Label for the agent, used in the log folder and the controller fields.",
    )
    parser.add_argument("--layout", type=str, default=DEFAULT_LAYOUT, help="Layout name.")
    parser.add_argument(
        "--num-players",
        type=int,
        default=None,
        help="Number of players. Default: the layout's player count; if given, it must match the layout.",
    )
    parser.add_argument(
        "--agent-idx",
        type=int,
        default=DEFAULT_AGENT_IDX,
        help="0-based slot the AI agent plays; humans play every other slot.",
    )
    parser.add_argument("--mode", type=str, default=DEFAULT_MODE, choices=MODES, help="formal, practice, or replay.")
    parser.add_argument("--game-id", type=str, default=None, help="Game ID; required for formal and practice modes.")
    parser.add_argument("--replay-file", type=str, default=None, help="Game log to replay in replay mode.")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEP_BUDGET, help="Steps per game.")
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Seed for the AI agent's sampled actions and the practice-mode random actions.",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Root folder for the game logs.")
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
    parser.add_argument("--host", type=str, default=DEFAULT_HOST, help="Address to listen on.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port to listen on.")
    return parser.parse_args(argv)


def check_agent_file(path: str) -> None:
    """Raise if the agent model file does not exist."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"--agent file not found: '{path}' (resolved to {Path(path).resolve()}).")


def check_label(value: str, flag: str) -> None:
    """Raise unless a value used in a log path has only letters, digits, '_' and '-'."""
    if not LABEL_RE.fullmatch(value or ""):
        raise ValueError(f"{flag} may contain only letters, digits, '_' and '-', got {value!r}.")


def check_agent_idx(agent_idx: int, num_players: int) -> None:
    """Raise if the AI agent's slot is outside the layout's player slots."""
    if not 0 <= agent_idx < num_players:
        raise ValueError(f"--agent-idx must be in [0, {num_players}), got {agent_idx}.")


def config_from_args(args: argparse.Namespace, num_players: int) -> dict:
    """Return the study configuration: the AI plays --agent-idx and humans play every other slot."""
    ai_pid = args.agent_idx + 1
    return {
        "mode": args.mode,
        "game_id": args.game_id or "",
        "layout": args.layout,
        "n_players": num_players,
        "human_players": [pid for pid in range(1, num_players + 1) if pid != ai_pid],
        "ai_players": {ai_pid: args.method},
        "step_budget": args.steps,
        "replay_file": args.replay_file,
    }


def configure(args: argparse.Namespace) -> None:
    """Validate the arguments and store the configuration and agent settings."""
    check_agent_file(args.agent)
    check_label(args.method, "--method")
    check_label(args.layout, "--layout")
    num_players = resolve_num_players(args.layout, args.num_players)
    check_agent_idx(args.agent_idx, num_players)
    USER_STUDY_CONFIG.clear()
    USER_STUDY_CONFIG.update(config_from_args(args, num_players))
    SETTINGS.update(
        agent=args.agent,
        method=args.method,
        out_dir=str(args.out_dir),
        training_runs_root=(args.predictor_root or default_predictor_root(args.layout)) / "training_runs",
        transformer_run_name=args.transformer_run_name,
    )
    config = _active_config()
    ENV.update(
        mode=config["mode"],
        game_id=config.get("game_id"),
        human_players=list(config["human_players"]),
        controllers={pid: "Human" for pid in range(1, num_players + 1)},
    )


def check_agent_acts(config: dict) -> None:
    """Load --agent for the configured layout and AI slot and let it act once; raise if it cannot."""
    ai_pid = int(next(iter(config["ai_players"])))
    layout, num_players = config["layout"], int(config["n_players"])
    try:
        model, path, kind = load_model(
            SETTINGS["agent"],
            layout,
            num_players,
            ai_pid,
            training_runs_root=SETTINGS["training_runs_root"],
            transformer_run_name=SETTINGS["transformer_run_name"],
        )
        _check_first_action(model, layout, num_players, ai_pid, int(config["step_budget"]))
    except Exception as e:
        raise RuntimeError(f"--agent cannot play player {ai_pid} on layout '{layout}': {e}") from e
    print(f"[AI] {SETTINGS['method']} ({kind}) can play player {ai_pid} on '{layout}': {path}")


def _check_first_action(model, layout: str, num_players: int, pid: int, horizon: int) -> None:
    """Let the agent choose one action on the layout's first state; raise if it cannot."""
    env = _create_overcooked_env(layout, num_players, 0, True, True, horizon)
    try:
        id2s, _ = build_id2s_mapping_from_spawns(env, load_grid_from_layout_name(layout))
        _ai_action(model, env.get_obs(), id2s, pid)
    finally:
        env.close()


def is_loopback(host: str) -> bool:
    """Return True if the host is localhost or a loopback IP address."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def warn_if_not_loopback(host: str) -> None:
    """Print a warning when the server listens on an address other machines may reach."""
    if not is_loopback(host):
        print(
            f"WARNING: --host {host} is not a loopback address. Anyone who can reach it can play, change the "
            "controllers, and stop the server. Use 127.0.0.1 unless the study needs other machines."
        )


def main() -> None:
    args = parse_args()
    configure(args)
    warn_if_not_loopback(args.host)
    _assert_startup_history_path_available()
    config = _active_config()
    if config["mode"] != "replay":
        check_agent_acts(config)
    seed_all(args.seed)
    app.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
