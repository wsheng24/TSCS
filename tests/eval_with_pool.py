from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from envs.overcooked_env import OvercookedMadrona
from ctde.core.actor_wrapper import load_ctde_actor_policy
from inf_div.config import default_pool_root
from inf_div.envs.make_env import resolve_num_players
from qual.actor_wrapper import load_team_adaptation_actor_policy
from qual.config import DEFAULT_LAYOUT, MEP_RUN_PREFIX, default_predictor_root
from sp_fcp.build_sp_pool import DEFAULT_POOL_ROOT as SP_POOL_ROOT, FINAL_MODEL


# Edit these defaults before each run.
DEFAULT_FIXED_AGENT_SPEC = ""
DEFAULT_FIXED_AGENT_IDX = 0
DEFAULT_PARTNER_POOL = "SP"
DEFAULT_TIME_SECONDS = 80
DEFAULT_BASE_SEED = 1
DEFAULT_NUM_SAMPLES = 3

PARTNER_POOL_SP = "SP"
PARTNER_POOL_FCP = "FCP"
PARTNER_POOL_MEP = "MEP"
PARTNER_POOL_TSCS = "TSCS"
SUPPORTED_PARTNER_POOLS = (
    PARTNER_POOL_SP,
    PARTNER_POOL_FCP,
    PARTNER_POOL_MEP,
    PARTNER_POOL_TSCS,
)
SEED_DIR_RE = re.compile(r"seed(\d+)")
TSCS_TEAM_FIELDS = ("seed_id", "team_id", "best_update")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _infer_obs_act(layout: str, num_players: int) -> tuple[tuple[int, int, int], int]:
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


def _augment_obs(obs: np.ndarray, pid: int, total_roles: int, expected_c: int) -> np.ndarray:
    if obs.ndim != 3:
        return obs
    if obs.shape[-1] >= expected_c:
        return obs
    h, w, _ = obs.shape
    planes = np.zeros((h, w, total_roles), dtype=obs.dtype)
    planes[..., pid - 1] = 1.0
    return np.concatenate([obs, planes], axis=-1)


def default_partner_pool_root(pool_name: str, layout: str) -> Path:
    """Return the default pool folder: runs/sp_pool, runs/mep_pool or runs/inf_div_pool, then the layout."""
    if pool_name in (PARTNER_POOL_SP, PARTNER_POOL_FCP):
        return SP_POOL_ROOT / layout
    if pool_name == PARTNER_POOL_MEP:
        return default_pool_root(layout, MEP_RUN_PREFIX)
    if pool_name == PARTNER_POOL_TSCS:
        return default_pool_root(layout)
    raise ValueError(f"Unsupported partner pool: {pool_name}")


def _load_tscs_best_teams(pool_root: Path) -> list[dict]:
    summary_path = pool_root / "evaluation_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"TSCS evaluation summary not found: {summary_path}")

    with summary_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    best_by_team = payload.get("best_by_team")
    if not isinstance(best_by_team, list):
        raise RuntimeError(f"TSCS evaluation summary missing usable best_by_team list: {summary_path}")
    return best_by_team


def _resolve_model_path(spec: str) -> str:
    """Return the absolute path of an existing model file; anything else is an error."""
    if not spec:
        raise ValueError("Empty model spec is not allowed")

    candidate = Path(spec)
    if not candidate.is_file():
        raise FileNotFoundError(
            f"Model file not found: '{spec}' (resolved to {candidate.resolve()}). Pass the path to an existing file."
        )
    return str(candidate.resolve())


def load_model(
    spec: str,
    layout: str,
    num_players: int,
    pid: int,
    *,
    training_runs_root: Path,
    transformer_run_name: str | None,
):
    path = _resolve_model_path(spec)
    obs_shape, num_actions = _infer_obs_act(layout, num_players=num_players)

    if path.endswith(".zip"):
        return PPO.load(path, device="cpu"), path, "sb3"

    if not path.endswith(".pt"):
        raise ValueError(f"Unsupported model file type: {path}")

    try:
        model = load_ctde_actor_policy(
            path,
            obs_shape=obs_shape,
            num_actions=num_actions,
            device="cpu",
        )
        return model, path, "ctde"
    except Exception as error:
        ctde_error = error

    try:
        model = load_team_adaptation_actor_policy(
            path,
            obs_shape=obs_shape,
            num_actions=num_actions,
            layout=layout,
            num_players=num_players,
            target_agent_idx=pid - 1,
            training_runs_root=training_runs_root,
            transformer_run_name=transformer_run_name,
            device="cpu",
        )
    except Exception as tscs_error:
        raise RuntimeError(
            f"Could not load '{path}' as a CTDE actor or a TSCS actor.\n"
            f"  CTDE loader: {ctde_error}\n"
            f"  TSCS loader: {tscs_error}"
        ) from tscs_error
    return model, path, "team_adaptation"


def _reset_controller_state(ctrls: dict[int, object]) -> None:
    for model in ctrls.values():
        if hasattr(model, "reset"):
            model.reset()


def _sp_seed_dirs(pool_root: Path) -> list[Path]:
    """Return the seed<N> folders of an SP pool, ordered by N."""
    if not pool_root.is_dir():
        raise FileNotFoundError(f"SP pool directory not found: {pool_root}")
    seed_dirs = {}
    for path in pool_root.iterdir():
        match = SEED_DIR_RE.fullmatch(path.name)
        if path.is_dir() and match:
            seed_dirs[int(match.group(1))] = path
    if not seed_dirs:
        raise FileNotFoundError(f"No seed<N> folders in SP pool directory: {pool_root}")
    return [seed_dirs[seed] for seed in sorted(seed_dirs)]


def _sp_final_models(pool_root: Path) -> list[Path]:
    """Return the final model of every seed in an SP pool, ordered by seed."""
    final_models = [seed_dir / FINAL_MODEL for seed_dir in _sp_seed_dirs(pool_root)]
    missing = [str(path) for path in final_models if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"SP pool seed folders without {FINAL_MODEL}: {missing}")
    return final_models


def sample_partners_from_sp(*, pool_root: Path, num_agents: int, fixed_agent_idx: int, run_seed: int) -> list[str]:
    """Pick one seed's final model uniformly and use it in every partner slot."""
    del fixed_agent_idx
    partner_count = num_agents - 1
    if partner_count <= 0:
        return []

    final_models = _sp_final_models(pool_root)
    rng = random.Random(run_seed)
    sampled_path = final_models[rng.randrange(len(final_models))]
    return [str(sampled_path.resolve())] * partner_count


def sample_partners_from_fcp(*, pool_root: Path, num_agents: int, fixed_agent_idx: int, run_seed: int) -> list[str]:
    return sample_partners_from_sp(
        pool_root=pool_root,
        num_agents=num_agents,
        fixed_agent_idx=fixed_agent_idx,
        run_seed=run_seed,
    )


def _sample_partners_from_snapshot_dir(
    *,
    root: Path,
    pool_label: str,
    layout: str,
    num_agents: int,
    fixed_agent_idx: int,
    run_seed: int,
) -> list[str]:
    if not root.is_dir():
        raise FileNotFoundError(f"{pool_label} partner pool directory not found: {root}")

    required_actor_ids = set(range(num_agents))
    snapshot_to_actors: dict[tuple[str, int, str], dict[int, Path]] = {}

    for seed_dir in sorted(root.iterdir()):
        if not seed_dir.is_dir():
            continue
        seed_name = seed_dir.name
        for ckpt_path in seed_dir.glob("team*_actor*_upd*.pt"):
            name = ckpt_path.stem
            try:
                team_part, actor_part, upd_part = name.split("_")
                team_idx = int(team_part.replace("team", ""))
                actor_idx = int(actor_part.replace("actor", ""))
                upd = upd_part.replace("upd", "")
            except Exception:
                continue

            if actor_idx not in required_actor_ids:
                continue
            snapshot_key = (seed_name, team_idx, upd)
            snapshot_to_actors.setdefault(snapshot_key, {})[actor_idx] = ckpt_path

    valid_snapshots = [
        snapshot_key for snapshot_key, actor_map in snapshot_to_actors.items() if required_actor_ids.issubset(actor_map)
    ]
    if not valid_snapshots:
        raise RuntimeError(
            f"No valid {pool_label} partner snapshots found for layout='{layout}', num_agents={num_agents}, "
            f"fixed_agent_idx={fixed_agent_idx}"
        )

    rng = random.Random(run_seed)
    sampled_snapshot = valid_snapshots[rng.randrange(len(valid_snapshots))]
    actor_map = snapshot_to_actors[sampled_snapshot]

    partner_specs: list[str] = []
    for actor_idx in range(num_agents):
        if actor_idx == fixed_agent_idx:
            continue
        partner_specs.append(str(actor_map[actor_idx].resolve()))
    return partner_specs


def sample_partners_from_mep(*, pool_root: Path, layout: str, num_agents: int, fixed_agent_idx: int, run_seed: int) -> list[str]:
    return _sample_partners_from_snapshot_dir(
        root=pool_root,
        pool_label="MEP",
        layout=layout,
        num_agents=num_agents,
        fixed_agent_idx=fixed_agent_idx,
        run_seed=run_seed,
    )


def _tscs_team_key(team: dict) -> tuple[int, int, int]:
    """Return (seed, team, update) of a best_by_team entry; raise if a field is missing."""
    missing = [name for name in TSCS_TEAM_FIELDS if team.get(name) is None]
    if missing:
        raise ValueError(f"TSCS evaluation summary entry lacks {missing}; fields present: {sorted(team)}")
    seed_id, team_id, update = (int(team[name]) for name in TSCS_TEAM_FIELDS)
    return seed_id, team_id, update


def _tscs_actor_paths(pool_root: Path, team: dict, num_agents: int) -> list[str]:
    """Return the pool files of a team's actors at its best update, one per slot, from inside pool_root."""
    seed_id, team_id, update = _tscs_team_key(team)
    seed_dir = pool_root / f"seed{seed_id}"
    paths = [seed_dir / f"team{team_id}_actor{actor_idx}_upd{update:04d}.pt" for actor_idx in range(num_agents)]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"TSCS pool files not found: {', '.join(missing)}")
    return [str(path.resolve()) for path in paths]


def sample_partners_from_tscs(*, pool_root: Path, layout: str, num_agents: int, fixed_agent_idx: int, run_seed: int) -> list[str]:
    best_teams = _load_tscs_best_teams(pool_root)
    eligible_teams: list[dict] = []

    for item in best_teams:
        if not isinstance(item, dict):
            continue
        actor_paths = item.get("actor_paths")
        if not isinstance(actor_paths, list) or len(actor_paths) < num_agents:
            continue
        eligible_teams.append(item)

    if not eligible_teams:
        raise RuntimeError(
            f"No valid TSCS best-team entries found for layout='{layout}', num_agents={num_agents}, "
            f"fixed_agent_idx={fixed_agent_idx}"
        )

    rng = random.Random(run_seed)
    sampled_team = eligible_teams[rng.randrange(len(eligible_teams))]
    actor_paths = _tscs_actor_paths(pool_root, sampled_team, num_agents)

    partner_specs: list[str] = []
    for actor_idx, actor_path in enumerate(actor_paths):
        if actor_idx == fixed_agent_idx:
            continue
        partner_specs.append(actor_path)
    return partner_specs


def sample_partner_specs(
    *, pool_name: str, pool_root: Path, layout: str, num_agents: int, fixed_agent_idx: int, run_seed: int
) -> list[str]:
    if pool_name == PARTNER_POOL_SP:
        return sample_partners_from_sp(
            pool_root=pool_root,
            num_agents=num_agents,
            fixed_agent_idx=fixed_agent_idx,
            run_seed=run_seed,
        )
    if pool_name == PARTNER_POOL_FCP:
        return sample_partners_from_fcp(
            pool_root=pool_root,
            num_agents=num_agents,
            fixed_agent_idx=fixed_agent_idx,
            run_seed=run_seed,
        )
    if pool_name == PARTNER_POOL_MEP:
        return sample_partners_from_mep(
            pool_root=pool_root,
            layout=layout,
            num_agents=num_agents,
            fixed_agent_idx=fixed_agent_idx,
            run_seed=run_seed,
        )
    if pool_name == PARTNER_POOL_TSCS:
        return sample_partners_from_tscs(
            pool_root=pool_root,
            layout=layout,
            num_agents=num_agents,
            fixed_agent_idx=fixed_agent_idx,
            run_seed=run_seed,
        )
    raise ValueError(f"Unsupported partner pool: {pool_name}")


def build_team_specs(*, fixed_agent_spec: str, fixed_agent_idx: int, partner_specs: list[str], num_agents: int) -> list[str]:
    expected_partner_count = num_agents - 1
    if len(partner_specs) != expected_partner_count:
        raise ValueError(
            f"Expected {expected_partner_count} partner specs for num_agents={num_agents}, got {len(partner_specs)}"
        )

    team_specs: list[str] = []
    partner_iter = iter(partner_specs)
    for agent_idx in range(num_agents):
        if agent_idx == fixed_agent_idx:
            team_specs.append(fixed_agent_spec)
        else:
            team_specs.append(next(partner_iter))
    return team_specs


def load_team_controllers(
    *,
    team_specs: list[str],
    layout: str,
    num_agents: int,
    training_runs_root: Path,
    transformer_run_name: str | None,
) -> tuple[dict[int, object], dict[int, str], dict[int, str]]:
    ctrls: dict[int, object] = {}
    resolved_specs: dict[int, str] = {}
    load_kinds: dict[int, str] = {}

    for pid, spec in enumerate(team_specs, start=1):
        model, resolved_path, model_kind = load_model(
            spec,
            layout,
            num_agents,
            pid,
            training_runs_root=training_runs_root,
            transformer_run_name=transformer_run_name,
        )
        if hasattr(model, "reset"):
            model.reset()
        ctrls[pid] = model
        resolved_specs[pid] = resolved_path
        load_kinds[pid] = model_kind
        print(f"[load] pid{pid} -> {resolved_path} ({model_kind})")

    return ctrls, resolved_specs, load_kinds


@torch.no_grad()
def run_once(
    *,
    layout: str,
    seconds: int,
    ctrls: dict[int, object],
    num_players: int,
    deterministic: bool,
) -> float:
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

    try:
        for _ in range(steps):
            obs_list = env.get_obs()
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
                        deterministic=deterministic,
                        reward=float(prev_r[pid]),
                        done=bool(need_reset[pid]),
                    )
                except TypeError:
                    act_idx, _ = model.predict(obs, deterministic=deterministic)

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
    finally:
        try:
            env.close()
        except Exception:
            pass

    return total_reward


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate one fixed agent at one slot against sampled partners from a chosen pool."
    )
    parser.add_argument("--layout", type=str, default=DEFAULT_LAYOUT, help="Layout name.")
    parser.add_argument(
        "--num-players",
        type=int,
        default=None,
        help="Number of players. Default: the layout's player count; if given, it must match the layout.",
    )
    parser.add_argument(
        "--fixed-agent-spec",
        type=str,
        default=DEFAULT_FIXED_AGENT_SPEC,
        help="Path to the model file of the focal fixed agent.",
    )
    parser.add_argument(
        "--fixed-agent-idx",
        type=int,
        default=DEFAULT_FIXED_AGENT_IDX,
        help="0-based slot index of the focal agent.",
    )
    parser.add_argument(
        "--partner-pool",
        type=str,
        default=DEFAULT_PARTNER_POOL,
        choices=SUPPORTED_PARTNER_POOLS,
        help="Which partner pool to sample from. FCP is an alias of SP.",
    )
    parser.add_argument(
        "--pool-root",
        type=Path,
        default=None,
        help="Partner pool folder, used as given. Default: runs/sp_pool/<layout> (SP, FCP), "
        "runs/mep_pool/<layout> (MEP) or runs/inf_div_pool/<layout> (TSCS).",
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
    parser.add_argument("--time", type=int, default=DEFAULT_TIME_SECONDS, help="Seconds per episode.")
    parser.add_argument("--seed", type=int, default=DEFAULT_BASE_SEED, help="Base seed; -1 uses time-based seed.")
    parser.add_argument("--num-samples", type=int, default=DEFAULT_NUM_SAMPLES, help="Number of sampled partner teams.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    num_agents = resolve_num_players(str(args.layout), args.num_players)
    fixed_agent_idx = int(args.fixed_agent_idx)
    fixed_agent_spec = str(args.fixed_agent_spec)
    partner_pool = str(args.partner_pool)
    pool_root = args.pool_root or default_partner_pool_root(partner_pool, str(args.layout))
    training_runs_root = (args.predictor_root or default_predictor_root(str(args.layout))) / "training_runs"
    num_samples = int(args.num_samples)

    if not 1 <= num_agents <= 4:
        raise ValueError("--num-players must be between 1 and 4")
    if not 0 <= fixed_agent_idx < num_agents:
        raise ValueError("--fixed-agent-idx must be in [0, num_agents)")
    if not fixed_agent_spec:
        raise ValueError("--fixed-agent-spec must be non-empty")
    if num_samples < 1:
        raise ValueError("--num-samples must be at least 1")

    base_seed = int(args.seed) if int(args.seed) >= 0 else (time.time_ns() & 0xFFFFFFFF)
    seed_all(base_seed)

    results: list[dict[str, object]] = []
    for sample_idx in range(1, num_samples + 1):
        sample_seed = (base_seed + sample_idx - 1) & 0xFFFFFFFF
        seed_all(sample_seed)

        partner_specs = sample_partner_specs(
            pool_name=partner_pool,
            pool_root=pool_root,
            layout=str(args.layout),
            num_agents=num_agents,
            fixed_agent_idx=fixed_agent_idx,
            run_seed=sample_seed,
        )
        team_specs = build_team_specs(
            fixed_agent_spec=fixed_agent_spec,
            fixed_agent_idx=fixed_agent_idx,
            partner_specs=partner_specs,
            num_agents=num_agents,
        )
        ctrls, resolved_specs, load_kinds = load_team_controllers(
            team_specs=team_specs,
            layout=str(args.layout),
            num_agents=num_agents,
            training_runs_root=training_runs_root,
            transformer_run_name=args.transformer_run_name,
        )

        sample_run_scores: dict[str, float] = {}
        for label, deterministic in (("deterministic", True), ("stochastic", False)):
            run_seed = (sample_seed * 10 + (0 if deterministic else 1)) & 0xFFFFFFFF
            seed_all(run_seed)
            _reset_controller_state(ctrls)
            reward = run_once(
                layout=str(args.layout),
                seconds=int(args.time),
                ctrls=ctrls,
                num_players=num_agents,
                deterministic=deterministic,
            )
            sample_run_scores[label] = reward
            print(f"Sample {sample_idx:02d} [{label:<13}] seed={run_seed} reward={reward:.3f}")

        sample_score = max(sample_run_scores["deterministic"], sample_run_scores["stochastic"])
        result = {
            "sample_idx": sample_idx,
            "sample_seed": sample_seed,
            "team_specs": team_specs,
            "resolved_specs": resolved_specs,
            "load_kinds": load_kinds,
            "deterministic_reward": sample_run_scores["deterministic"],
            "stochastic_reward": sample_run_scores["stochastic"],
            "sample_score": sample_score,
        }
        results.append(result)
        print(f"  team specs: {team_specs}")
        print(f"  sample score (max of deterministic/stochastic): {sample_score:.3f}")

    deterministic_rewards = [float(item["deterministic_reward"]) for item in results]
    stochastic_rewards = [float(item["stochastic_reward"]) for item in results]
    sample_scores = [float(item["sample_score"]) for item in results]

    print("\n=== Integrated Team Evaluation Summary ===")
    print(f"Layout: {args.layout}")
    print(f"Num agents: {num_agents}")
    print(f"Fixed agent spec: {fixed_agent_spec}")
    print(f"Fixed agent idx: {fixed_agent_idx}")
    print(f"Partner pool: {partner_pool}")
    print(f"Pool root: {pool_root}")
    print(f"Time per run: {args.time}s ({int(args.time) * 5} steps)")
    print(f"Base seed: {base_seed}")
    print(f"Num samples: {num_samples}")
    print(f"Sample scores: {[f'{x:.3f}' for x in sample_scores]}")
    print(f"Deterministic rewards: {[f'{x:.3f}' for x in deterministic_rewards]}")
    print(f"Stochastic rewards: {[f'{x:.3f}' for x in stochastic_rewards]}")
    print(f"Deterministic mean: {float(np.mean(deterministic_rewards)) if deterministic_rewards else 0.0:.3f}")
    print(f"Stochastic mean: {float(np.mean(stochastic_rewards)) if stochastic_rewards else 0.0:.3f}")
    print(f"Sample score mean: {float(np.mean(sample_scores)) if sample_scores else 0.0:.3f}")


if __name__ == "__main__":
    main()
