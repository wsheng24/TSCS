from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from envs.overcooked_env import OvercookedMadrona
from ctde.core.actor_wrapper import load_ctde_actor_policy

from .config import DEFAULT_LAYOUT, DEFAULT_RUN_PREFIX, default_pool_root
from .envs.make_env import check_layout_players


CHECKPOINT_RE = re.compile(r"^team(?P<team>\d+)_actor(?P<actor>\d+)_upd(?P<update>\d+)\.pt$")
SEED_DIR_RE = re.compile(r"^seed(?P<seed>\d+)$")
REPO_ROOT = Path(__file__).resolve().parents[1]


def seed_all(seed: int) -> None:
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


def infer_obs_act(layout: str, num_players: int) -> tuple[tuple[int, int, int], int]:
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


def augment_obs(obs: np.ndarray, pid: int, total_roles: int = 3, expected_c: int = 31) -> np.ndarray:
    if obs.ndim != 3:
        return obs
    if obs.shape[-1] >= expected_c:
        return obs
    h, w, _ = obs.shape
    planes = np.zeros((h, w, total_roles), dtype=obs.dtype)
    planes[..., pid - 1] = 1.0
    return np.concatenate([obs, planes], axis=-1)


def discover_checkpoints(root: Path) -> dict[int, dict[int, list[Path]]]:
    grouped: dict[int, dict[int, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for path in sorted(root.glob("*.pt")):
        match = CHECKPOINT_RE.match(path.name)
        if not match:
            continue
        team_id = int(match.group("team"))
        update = int(match.group("update"))
        grouped[team_id][update].append(path)

    for team_id, updates in grouped.items():
        for update, paths in updates.items():
            if not paths:
                raise ValueError(
                    f"Expected at least one actor shard for team {team_id} update {update}, found none."
                )
            paths.sort(key=lambda p: int(CHECKPOINT_RE.match(p.name).group("actor")))  # type: ignore[union-attr]
    return grouped


def seed_id_from_root(root: Path) -> int | None:
    match = SEED_DIR_RE.match(root.name)
    if match is None:
        return None
    return int(match.group("seed"))


def discover_seed_checkpoint_roots(root: Path) -> list[tuple[int | None, Path]]:
    if not root.is_dir():
        raise FileNotFoundError(f"Root directory not found: {root}")

    direct_grouped = discover_checkpoints(root)
    seed_dirs: list[tuple[int | None, Path]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        match = SEED_DIR_RE.match(child.name)
        if match is None:
            continue
        seed_dirs.append((int(match.group("seed")), child))

    if direct_grouped and seed_dirs:
        raise RuntimeError(
            f"Root {root} contains both checkpoint files and seed directories; expected one layout."
        )

    if direct_grouped:
        return [(seed_id_from_root(root), root)]
    if seed_dirs:
        return seed_dirs

    raise FileNotFoundError(f"No matching checkpoints found under {root}")


def load_team_controllers(actor_paths: list[Path], layout: str) -> dict[int, object]:
    num_players = len(actor_paths)
    check_layout_players(layout, num_players)
    obs_shape, num_actions = infer_obs_act(layout, num_players)
    ctrls: dict[int, object] = {}
    for pid, path in enumerate(actor_paths, start=1):
        model = load_ctde_actor_policy(
            path,
            obs_shape=obs_shape,
            num_actions=num_actions,
            device="cpu",
        )
        if hasattr(model, "reset"):
            model.reset()
        ctrls[pid] = model
    return ctrls


@torch.no_grad()
def run_once(
    *,
    layout: str,
    seconds: int,
    ctrls: dict[int, object],
    deterministic: bool,
    seed: int,
) -> float:
    seed_all(seed)
    steps = max(1, int(seconds) * 5)
    num_players = len(ctrls)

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

    try:
        env.n_reset()
        prev_r = {pid: 0.0 for pid in range(1, num_players + 1)}
        need_reset = {pid: True for pid in range(1, num_players + 1)}
        total_reward = 0.0

        for ctrl in ctrls.values():
            if hasattr(ctrl, "reset"):
                ctrl.reset()

        for _ in range(steps):
            obs_list = env.get_obs()
            idxs: list[int] = []

            for slot in range(num_players):
                pid = slot + 1
                model = ctrls[pid]
                obs = obs_list[slot].obs[0].detach().cpu().numpy().astype(np.float32, copy=False)
                obs = augment_obs(obs, pid, total_roles=num_players, expected_c=model.observation_space.shape[-1])
                try:
                    act_idx, _ = model.predict(
                        obs,
                        deterministic=deterministic,
                        reward=float(prev_r[pid]),
                        done=bool(need_reset[pid]),
                    )
                except TypeError:
                    act_idx, _ = model.predict(obs, deterministic=deterministic)

                need_reset[pid] = False
                act_idx = int(np.asarray(act_idx).item()) if np.asarray(act_idx).shape != () else int(act_idx)
                idxs.append(act_idx)

            acts_tensor = torch.tensor(idxs, dtype=torch.int32).view(num_players, 1, 1)
            _, rewards, dones, _ = env.n_step(acts_tensor)

            try:
                reward_t = float(rewards[0, 0].item())
            except Exception:
                reward_t = 0.0
            total_reward += reward_t

            for pid in range(1, num_players + 1):
                prev_r[pid] = reward_t

            done_flag = bool(dones[0].item()) if hasattr(dones, "__getitem__") else bool(dones)
            if done_flag:
                for pid in range(1, num_players + 1):
                    need_reset[pid] = True
                    if hasattr(ctrls[pid], "mark_done"):
                        ctrls[pid].mark_done()
                break

        return total_reward
    finally:
        env.close()


def evaluate_checkpoint(
    *,
    actor_paths: list[Path],
    layout: str,
    seconds: int,
    base_seed: int,
) -> list[float]:
    ctrls = load_team_controllers(actor_paths, layout)
    rewards: list[float] = []
    run_specs = [True, False, False, False, False]

    for run_idx, deterministic in enumerate(run_specs):
        reward = run_once(
            layout=layout,
            seconds=seconds,
            ctrls=ctrls,
            deterministic=deterministic,
            seed=base_seed + run_idx,
        )
        rewards.append(reward)

    return rewards


def compute_quality_scores(best_by_team: list[dict[str, Any]]) -> None:
    if not best_by_team:
        return

    scores = [float(entry["checkpoint_score"]) for entry in best_by_team]
    min_score = min(scores)
    max_score = max(scores)
    denom = max_score - min_score

    for entry in best_by_team:
        checkpoint_score = float(entry["checkpoint_score"])
        if denom <= 0.0:
            quality_score = 1.0
        else:
            quality_score = (checkpoint_score - min_score) / denom
        entry["quality_score"] = float(quality_score)


def summarize_best_by_seed(best_by_team: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_seed: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in best_by_team:
        seed_key = "unknown" if entry["seed_id"] is None else f"seed{int(entry['seed_id'])}"
        by_seed[seed_key].append(entry)

    return {
        seed_key: sorted(items, key=lambda item: int(item["team_id"]))
        for seed_key, items in sorted(by_seed.items())
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate grouped ISCS+MEP team checkpoints with 1 deterministic run and 4 stochastic runs."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Directory containing either seed*/ folders or teamX_actorY_updZZZZ.pt files. Default: runs/<run-prefix>_pool/<layout>.",
    )
    parser.add_argument("--layout", type=str, default=DEFAULT_LAYOUT, help="Overcooked layout.")
    parser.add_argument("--run-prefix", type=str, default=DEFAULT_RUN_PREFIX, help="Run folder prefix for the default --root.")
    parser.add_argument("--time", type=int, default=80, help="Seconds per run. 1 second = 5 environment steps.")
    parser.add_argument("--seed", type=int, default=1, help="Base seed for reproducible evaluation.")
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional path to write full evaluation summary as JSON.",
    )
    args = parser.parse_args()

    root = (args.root or default_pool_root(args.layout, args.run_prefix)).resolve()
    seed_roots = discover_seed_checkpoint_roots(root)
    all_results: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    best_by_team: list[dict[str, Any]] = []

    for seed_id, seed_root in seed_roots:
        grouped = discover_checkpoints(seed_root)
        if not grouped:
            continue

        seed_key = "unknown" if seed_id is None else f"seed{seed_id}"
        print(f"\n=== {seed_key} ===")

        for team_id in sorted(grouped):
            print(f"\n--- Team {team_id} ---")
            for update in sorted(grouped[team_id]):
                actor_paths = grouped[team_id][update]
                eval_seed = args.seed
                if seed_id is not None:
                    eval_seed += seed_id * 100000
                eval_seed += team_id * 10000 + update * 10

                rewards = evaluate_checkpoint(
                    actor_paths=actor_paths,
                    layout=args.layout,
                    seconds=args.time,
                    base_seed=eval_seed,
                )
                checkpoint_score = float(np.max(rewards)) if rewards else 0.0
                mean_reward = float(np.mean(rewards)) if rewards else 0.0

                record = {
                    "seed_id": seed_id,
                    "team_id": team_id,
                    "update": update,
                    "actor_paths": [repo_relative_str(p) for p in actor_paths],
                    "rewards": [float(v) for v in rewards],
                    "mean_reward": mean_reward,
                    "checkpoint_score": checkpoint_score,
                }
                all_results[seed_key][str(team_id)].append(record)

                reward_str = ", ".join(f"{r:.3f}" for r in rewards)
                print(
                    f"upd{update:04d} | checkpoint_score={checkpoint_score:.3f} "
                    f"| mean={mean_reward:.3f} | runs=[{reward_str}]"
                )

            best = max(all_results[seed_key][str(team_id)], key=lambda item: float(item["checkpoint_score"]))
            best_entry = {
                "seed_id": seed_id,
                "team_id": team_id,
                "best_update": int(best["update"]),
                "checkpoint_score": float(best["checkpoint_score"]),
                "mean_reward_at_best": float(best["mean_reward"]),
                "actor_paths": list(best["actor_paths"]),
                "source_root": repo_relative_str(seed_root),
                "layout": str(args.layout),
                "eval_time_seconds": int(args.time),
                "eval_seed_base": int(args.seed),
                "best_rewards": list(best["rewards"]),
            }
            best_by_team.append(best_entry)
            print(
                f"best {seed_key} team {team_id}: upd{int(best['update']):04d} | "
                f"checkpoint_score={float(best['checkpoint_score']):.3f}"
            )

    compute_quality_scores(best_by_team)

    print("\n=== Team Quality Summary ===")
    for entry in sorted(best_by_team, key=lambda item: (item["seed_id"] is None, item["seed_id"], item["team_id"])):
        seed_label = "unknown" if entry["seed_id"] is None else f"seed{int(entry['seed_id'])}"
        print(
            f"{seed_label} team {int(entry['team_id'])}: "
            f"upd{int(entry['best_update']):04d} | "
            f"checkpoint_score={float(entry['checkpoint_score']):.3f} | "
            f"quality_score={float(entry['quality_score']):.3f}"
        )

    summary_json = args.summary_json.resolve() if args.summary_json is not None else (root / "evaluation_summary.json")

    summary_payload = {
        "layout": str(args.layout),
        "source_root": repo_relative_str(root),
        "eval_time_seconds": int(args.time),
        "eval_seed_base": int(args.seed),
        "score_definition": {
            "checkpoint_score": "max reward over 1 deterministic + 4 stochastic evaluation runs",
            "team_score": "max checkpoint_score across all checkpoints for that team",
            "quality_score": "(team_score - min_team_score) / (max_team_score - min_team_score)",
        },
        "teams": {
            seed_key: {
                team_key: sorted(items, key=lambda item: int(item["update"]))
                for team_key, items in sorted(seed_results.items(), key=lambda kv: int(kv[0]))
            }
            for seed_key, seed_results in sorted(all_results.items())
        },
        "best_by_team": best_by_team,
        "best_by_seed": summarize_best_by_seed(best_by_team),
    }
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"\nWrote summary JSON: {summary_json}")


if __name__ == "__main__":
    main()
