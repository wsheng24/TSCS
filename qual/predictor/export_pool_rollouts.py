from __future__ import annotations

import argparse
import json
import random
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
USER_STUDY_DIR = REPO_ROOT / "user_study_demo"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(USER_STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(USER_STUDY_DIR))


SEED_DIR_RE = re.compile(r"^seed(?P<seed>\d+)$")
CHECKPOINT_RE = re.compile(r"^team(?P<team>\d+)_actor(?P<actor>\d+)_upd(?P<update>\d+)\.pt$")

ACTION_ID_TO_NAME = {
    0: "NORTH",
    1: "SOUTH",
    2: "EAST",
    3: "WEST",
    4: "STAY",
    5: "INTERACT",
}

HELD_ID_TO_NAME = {
    0: "EMPTY",
    1: "ONION",
    2: "TOMATO",
    3: "DISH",
    4: "SOUP",
    5: "OTHER",
}


def seed_all(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def repo_relative_str(path: Path) -> str:
    path = path.resolve()
    try:
        return str(path.relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def repo_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path.resolve()
    return (REPO_ROOT / path).resolve()


@lru_cache(maxsize=None)
def infer_obs_act(layout: str, num_players: int) -> tuple[tuple[int, int, int], int]:
    from envs.overcooked_env import OvercookedMadrona

    env = OvercookedMadrona(
        layout_name=layout,
        num_envs=1,
        gpu_id=0,
        debug_compile=False,
        use_cpu=True,
        use_env_cpu=True,
        num_players=num_players,
        horizon=1,
    )
    try:
        vobs = env.n_reset()
        obs_shape = tuple(vobs[0].obs[0].detach().cpu().numpy().shape)
        num_actions = int(env.action_space.n)
    finally:
        env.close()
    return obs_shape, num_actions


def augment_obs(obs: np.ndarray, pid: int, total_roles: int, expected_c: int) -> np.ndarray:
    if obs.ndim != 3 or obs.shape[-1] >= expected_c:
        return obs
    h, w, _ = obs.shape
    planes = np.zeros((h, w, total_roles), dtype=obs.dtype)
    planes[..., pid - 1] = 1.0
    return np.concatenate([obs, planes], axis=-1)


def load_policy(path: Path, layout: str, num_players: int):
    from ctde.core.actor_wrapper import load_ctde_actor_policy
    from rmappo_policy_wrapper import RMAPPOTorchPolicy

    obs_shape, num_actions = infer_obs_act(layout, num_players)
    try:
        model = load_ctde_actor_policy(
            path,
            obs_shape=obs_shape,
            num_actions=num_actions,
            device="cpu",
        )
    except Exception:
        model = RMAPPOTorchPolicy(
            model_path=path,
            obs_shape=obs_shape,
            num_actions=num_actions,
            device="cpu",
        )
    if hasattr(model, "reset"):
        model.reset()
    return model


def decode_state(env: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sc = getattr(env, "static_scattered_observations", None)
    if sc is None:
        raise RuntimeError("static_scattered_observations is missing from environment")

    sc0 = sc.detach().cpu().numpy()[:, 0, :]
    width = int(env.width)
    height = int(env.height)
    num_players = int(env.num_players)
    cells = width * height
    feature_dim = sc0.shape[1]
    orient_base = num_players
    shift = 5 * num_players

    xs = np.zeros((num_players,), dtype=np.int16)
    ys = np.zeros((num_players,), dtype=np.int16)
    facings = np.zeros((num_players,), dtype=np.int8)
    held = np.zeros((num_players,), dtype=np.int8)

    for agent_idx in range(num_players):
        block = sc0[agent_idx * cells:(agent_idx + 1) * cells, :]
        presence = block[:, 0]
        cid = int(np.argmax(presence)) if np.any(presence != 0) else 0
        xs[agent_idx] = cid % width
        ys[agent_idx] = cid // width

        if orient_base + 3 < feature_dim:
            facings[agent_idx] = int(np.argmax(block[cid, orient_base:orient_base + 4]))

        held_id = 0
        if shift + 14 < feature_dim:
            soup_flag = int(block[cid, shift + 11]) if feature_dim > shift + 11 else 0
            dish_flag = int(block[cid, shift + 12]) if feature_dim > shift + 12 else 0
            onion_flag = int(block[cid, shift + 13]) if feature_dim > shift + 13 else 0
            tomato_flag = int(block[cid, shift + 14]) if feature_dim > shift + 14 else 0

            if soup_flag > 0:
                held_id = 4
            elif dish_flag > 0:
                held_id = 3
            elif onion_flag > 0:
                held_id = 1
            elif tomato_flag > 0:
                held_id = 2

        held[agent_idx] = held_id

    return xs, ys, facings, held


def discover_groups(input_dir: Path) -> list[dict[str, Any]]:
    groups: dict[tuple[int, int, int], dict[int, Path]] = {}

    for seed_dir in sorted(input_dir.iterdir()):
        if not seed_dir.is_dir():
            continue
        seed_match = SEED_DIR_RE.match(seed_dir.name)
        if seed_match is None:
            continue
        seed_id = int(seed_match.group("seed"))

        for file_path in sorted(seed_dir.iterdir()):
            if not file_path.is_file():
                continue
            match = CHECKPOINT_RE.match(file_path.name)
            if match is None:
                continue
            team_id = int(match.group("team"))
            actor_id = int(match.group("actor"))
            update_id = int(match.group("update"))
            groups.setdefault((seed_id, team_id, update_id), {})[actor_id] = file_path.resolve()

    discovered = []
    for (seed_id, team_id, update_id), actor_paths in sorted(groups.items()):
        actor_ids = sorted(actor_paths.keys())
        expected_actor_ids = list(range(len(actor_ids)))
        if actor_ids != expected_actor_ids:
            raise RuntimeError(
                f"seed{seed_id}/team{team_id}/upd{update_id:04d} has non-contiguous actor ids {actor_ids}; "
                f"expected {expected_actor_ids}"
            )
        discovered.append(
            {
                "seed_id": seed_id,
                "team_id": team_id,
                "update_id": update_id,
                "num_players": len(actor_ids),
                "model_kind": "pt_team",
                "actor_paths": {k: repo_relative_str(v) for k, v in sorted(actor_paths.items())},
            }
        )
    return discovered


def rollout_once(
    *,
    layout: str,
    actor_paths: dict[int, str],
    deterministic: bool,
    horizon: int,
    rollout_seed: int,
    num_players: int,
) -> dict[str, Any]:
    import torch
    from envs.overcooked_env import OvercookedMadrona

    seed_all(rollout_seed)

    ctrls = {
        actor_id: load_policy(repo_path(path), layout=layout, num_players=num_players)
        for actor_id, path in sorted(actor_paths.items())
    }

    env = OvercookedMadrona(
        layout_name=layout,
        num_envs=1,
        gpu_id=0,
        debug_compile=False,
        use_cpu=True,
        use_env_cpu=True,
        ego_agent_idx=0,
        horizon=horizon,
        num_players=num_players,
    )

    x = np.full((horizon, num_players), -1, dtype=np.int16)
    y = np.full((horizon, num_players), -1, dtype=np.int16)
    facing = np.full((horizon, num_players), -1, dtype=np.int8)
    held = np.full((horizon, num_players), -1, dtype=np.int8)
    action = np.full((horizon, num_players), -1, dtype=np.int8)

    prev_r = {agent_id: 0.0 for agent_id in ctrls}
    need_reset = {agent_id: True for agent_id in ctrls}
    done_step = -1

    try:
        for t in range(horizon):
            obs_list = env.get_obs()
            x_t, y_t, facing_t, held_t = decode_state(env)
            x[t] = x_t
            y[t] = y_t
            facing[t] = facing_t
            held[t] = held_t

            action_ids = []
            for agent_idx in range(num_players):
                actor_id = agent_idx
                model = ctrls[actor_id]
                obs = obs_list[agent_idx].obs[0].detach().cpu().numpy().astype(np.float32, copy=False)
                obs = augment_obs(
                    obs,
                    pid=agent_idx + 1,
                    total_roles=num_players,
                    expected_c=model.observation_space.shape[-1],
                )

                try:
                    act_idx, _ = model.predict(
                        obs,
                        deterministic=deterministic,
                        reward=float(prev_r[actor_id]),
                        done=bool(need_reset[actor_id]),
                    )
                except TypeError:
                    act_idx, _ = model.predict(obs, deterministic=deterministic)

                need_reset[actor_id] = False
                act_value = int(np.asarray(act_idx).item()) if np.asarray(act_idx).shape != () else int(act_idx)
                action[t, agent_idx] = act_value
                action_ids.append(act_value)

            acts_tensor = torch.tensor(action_ids, dtype=torch.int32).view(num_players, 1, 1)
            _, rewards, dones, _ = env.n_step(acts_tensor)

            try:
                reward_t = float(rewards[0, 0].item())
            except Exception:
                reward_t = 0.0

            for actor_id in ctrls:
                prev_r[actor_id] = reward_t

            done_flag = bool(dones[0].item()) if hasattr(dones, "__getitem__") else bool(dones)
            if done_flag:
                done_step = t
                for actor_id, model in ctrls.items():
                    need_reset[actor_id] = True
                    if hasattr(model, "mark_done"):
                        model.mark_done()
                break
    finally:
        env.close()

    num_steps = done_step + 1 if done_step >= 0 else horizon
    return {
        "timestep": np.arange(num_steps, dtype=np.int16),
        "agent_ids": np.arange(num_players, dtype=np.int8),
        "x": x[:num_steps],
        "y": y[:num_steps],
        "facing": facing[:num_steps],
        "held": held[:num_steps],
        "action": action[:num_steps],
        "num_steps": np.array(num_steps, dtype=np.int16),
        "deterministic": np.array(deterministic, dtype=np.bool_),
        "rollout_seed": np.array(rollout_seed, dtype=np.int64),
    }


def write_rollout_npz(
    *,
    output_path: Path,
    rollout_payload: dict[str, Any],
    layout: str,
    seed_id: int,
    team_id: int,
    update_id: int,
    rollout_kind: str,
    model_kind: str,
    actor_paths: dict[int, str],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        layout=np.array(layout),
        seed_id=np.array(seed_id, dtype=np.int16),
        team_id=np.array(team_id, dtype=np.int16),
        update_id=np.array(update_id, dtype=np.int32),
        ckpt_id=np.array(update_id, dtype=np.int32),
        rollout_kind=np.array(rollout_kind),
        model_kind=np.array(model_kind),
        actor_paths=np.array([actor_paths[i] for i in sorted(actor_paths)], dtype=str),
        action_id_to_name=json.dumps(ACTION_ID_TO_NAME),
        held_id_to_name=json.dumps(HELD_ID_TO_NAME),
        **rollout_payload,
    )


def build_manifest_entry(
    *,
    output_path: Path,
    layout: str,
    seed_id: int,
    team_id: int,
    update_id: int,
    rollout_kind: str,
    deterministic: bool,
    rollout_seed: int,
    num_steps: int,
    num_players: int,
    model_kind: str,
    actor_paths: dict[int, str],
) -> dict[str, Any]:
    return {
        "path": repo_relative_str(output_path),
        "layout": layout,
        "seed_id": seed_id,
        "team_id": team_id,
        "update_id": update_id,
        "ckpt_id": update_id,
        "rollout_kind": rollout_kind,
        "deterministic": deterministic,
        "rollout_seed": rollout_seed,
        "num_steps": num_steps,
        "num_players": num_players,
        "model_kind": model_kind,
        "actor_paths": actor_paths,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export deterministic and stochastic rollouts for iscs_mep team checkpoints."
    )
    parser.add_argument("--layout", type=str, default="pipeline", help="Overcooked layout name.")
    parser.add_argument(
        "--experiment-root",
        type=Path,
        default=None,
        help="Optional override for the iscs_mep experiment root. Defaults to user_study_demo/partner/<layout>/experiments/iscs_mep.",
    )
    parser.add_argument("--horizon", type=int, default=400, help="Rollout horizon.")
    parser.add_argument("--num-players", type=int, default=3, help="Number of agents in each rollout.")
    parser.add_argument("--base-seed", type=int, default=12345, help="Base RNG seed for rollout reproducibility.")
    parser.add_argument(
        "--limit-groups",
        type=int,
        default=None,
        help="Optional cap on the number of team/update groups exported.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    experiment_root = args.experiment_root
    if experiment_root is None:
        experiment_root = REPO_ROOT / "user_study_demo" / "partner" / args.layout / "experiments" / "iscs_mep"
    experiment_root = experiment_root.resolve()

    input_dir = experiment_root / "original_data"
    output_dir = experiment_root / "rollout_data"
    if not input_dir.exists():
        raise FileNotFoundError(f"Original data directory not found: {input_dir}")

    groups = discover_groups(input_dir)
    if args.limit_groups is not None:
        groups = groups[: args.limit_groups]

    manifest: list[dict[str, Any]] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for group in groups:
        seed_id = int(group["seed_id"])
        team_id = int(group["team_id"])
        update_id = int(group["update_id"])
        group_num_players = int(group["num_players"])
        actor_paths = {int(k): v for k, v in group["actor_paths"].items()}
        model_kind = str(group["model_kind"])

        if group_num_players != int(args.num_players):
            raise RuntimeError(
                f"seed{seed_id}/team{team_id}/upd{update_id:04d} has {group_num_players} actor shards, "
                f"but --num-players={int(args.num_players)}"
            )

        rollout_specs = [("deterministic", True, 0)] + [
            (f"stochastic{i}", False, i + 1) for i in range(4)
        ]

        for rollout_kind, deterministic, rollout_offset in rollout_specs:
            rollout_seed = int(args.base_seed) + seed_id * 100_000 + team_id * 1_000 + update_id * 10 + rollout_offset
            payload = rollout_once(
                layout=args.layout,
                actor_paths=actor_paths,
                deterministic=deterministic,
                horizon=int(args.horizon),
                rollout_seed=rollout_seed,
                num_players=int(args.num_players),
            )

            output_path = output_dir / f"seed{seed_id}" / f"team{team_id}" / f"upd{update_id:04d}" / f"{rollout_kind}.npz"
            write_rollout_npz(
                output_path=output_path,
                rollout_payload=payload,
                layout=args.layout,
                seed_id=seed_id,
                team_id=team_id,
                update_id=update_id,
                rollout_kind=rollout_kind,
                model_kind=model_kind,
                actor_paths=actor_paths,
            )
            manifest.append(
                build_manifest_entry(
                    output_path=output_path,
                    layout=args.layout,
                    seed_id=seed_id,
                    team_id=team_id,
                    update_id=update_id,
                    rollout_kind=rollout_kind,
                    deterministic=deterministic,
                    rollout_seed=rollout_seed,
                    num_steps=int(payload["num_steps"]),
                    num_players=int(args.num_players),
                    model_kind=model_kind,
                    actor_paths=actor_paths,
                )
            )

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
