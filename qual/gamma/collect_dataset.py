from __future__ import annotations

import argparse
import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from pprint import pformat
from typing import Any, Iterable, Optional

import numpy as np

from qual.core.paths import repo_path

from .config_gamma import DEFAULT_LAYOUT, Config, make_default_config


SEED_DIR_RE = re.compile(r"^seed(?P<seed>\d+)$")
CHECKPOINT_RE = re.compile(r"^team(?P<team>\d+)_actor(?P<actor>\d+)_upd(?P<update>\d+)\.pt$")


@dataclass(frozen=True)
class TeamCheckpointGroup:
    seed_id: int
    team_id: int
    update_id: int
    actor_paths: dict[int, Path]

    @property
    def key(self) -> tuple[int, int, int]:
        return self.seed_id, self.team_id, self.update_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect independent-agent GAMMA VAE trajectories.")
    parser.add_argument("--layout", type=str, default=DEFAULT_LAYOUT)
    parser.add_argument("--num-players", type=int, default=None)
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--gpu-id", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--pool-root", type=Path, default=None, help="MEP-only pool. Default: runs/mep_pool/<layout>.")
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--split-rule", type=str, default=None, choices=["heldout_seed", "random_group"])
    parser.add_argument("--split-seed", type=int, default=None)
    parser.add_argument("--test-seed-ids", type=str, default=None)
    parser.add_argument("--episodes-per-group", type=int, default=None)
    parser.add_argument("--use-cpu-env", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strict-checkpoints", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--deterministic", action="store_true")
    return parser.parse_args()


def _parse_seed_ids(raw: Optional[str]) -> Optional[tuple[int, ...]]:
    if raw is None:
        return None
    items = [item.strip() for item in raw.split(",") if item.strip()]
    if not items:
        raise ValueError("--test-seed-ids must contain at least one integer when provided.")
    return tuple(int(item) for item in items)


def discover_complete_team_groups(
    original_data_root: str | Path,
    *,
    num_players: int,
    strict: bool = True,
) -> list[TeamCheckpointGroup]:
    root = repo_path(original_data_root)
    if not root.is_dir():
        raise FileNotFoundError(f"MEP original_data root not found: {root}")

    grouped: dict[tuple[int, int, int], dict[int, Path]] = {}
    for seed_dir in sorted(root.iterdir()):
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
            actor_idx = int(match.group("actor"))
            update_id = int(match.group("update"))
            grouped.setdefault((seed_id, team_id, update_id), {})[actor_idx] = file_path.resolve()

    expected_actors = set(range(num_players))
    complete_groups: list[TeamCheckpointGroup] = []
    for (seed_id, team_id, update_id), actor_map in sorted(grouped.items()):
        actor_indices = set(actor_map)
        if actor_indices != expected_actors:
            missing = sorted(expected_actors - actor_indices)
            extra = sorted(actor_indices - expected_actors)
            msg = (
                f"seed{seed_id}/team{team_id}/upd{update_id:04d} has invalid actor shards; "
                f"missing={missing}, extra={extra}"
            )
            if strict:
                raise RuntimeError(msg)
            print(f"[gamma dataset] skipping incomplete checkpoint group: {msg}")
            continue
        complete_groups.append(
            TeamCheckpointGroup(
                seed_id=seed_id,
                team_id=team_id,
                update_id=update_id,
                actor_paths={idx: actor_map[idx] for idx in sorted(actor_map)},
            )
        )

    if not complete_groups:
        raise RuntimeError(f"No complete MEP checkpoint groups discovered under {root}")
    return complete_groups


def split_groups(cfg: Config, groups: list[TeamCheckpointGroup]) -> tuple[list[TeamCheckpointGroup], list[TeamCheckpointGroup]]:
    if cfg.dataset.split_rule == "heldout_seed":
        test_seed_ids = set(cfg.dataset.test_seed_ids)
        train = [group for group in groups if group.seed_id not in test_seed_ids]
        test = [group for group in groups if group.seed_id in test_seed_ids]
    elif cfg.dataset.split_rule == "random_group":
        rng = random.Random(cfg.dataset.split_seed)
        shuffled = list(groups)
        rng.shuffle(shuffled)
        test_count = max(1, len(shuffled) // 5)
        test_keys = {group.key for group in shuffled[:test_count]}
        train = [group for group in groups if group.key not in test_keys]
        test = [group for group in groups if group.key in test_keys]
    else:
        raise ValueError(f"Unsupported split_rule: {cfg.dataset.split_rule}")

    if cfg.dataset.train_group_limit is not None:
        train = train[: cfg.dataset.train_group_limit]
    if cfg.dataset.test_group_limit is not None:
        test = test[: cfg.dataset.test_group_limit]

    if not train:
        raise RuntimeError("Train split is empty.")
    if not test:
        raise RuntimeError("Test split is empty.")
    return train, test


def _group_to_metadata(group: TeamCheckpointGroup, policy_ids: dict[tuple[int, int, int, int], int]) -> dict[str, Any]:
    actors = {}
    for actor_idx, path in sorted(group.actor_paths.items()):
        policy_id = policy_ids[(group.seed_id, group.team_id, group.update_id, actor_idx)]
        actors[str(actor_idx)] = {
            "policy_id": policy_id,
            "seed_id": group.seed_id,
            "team_id": group.team_id,
            "actor_idx": actor_idx,
            "update_id": group.update_id,
            "checkpoint_path": str(path),
        }
    return {
        "seed_id": group.seed_id,
        "team_id": group.team_id,
        "update_id": group.update_id,
        "actors": actors,
    }


def build_policy_id_map(groups: Iterable[TeamCheckpointGroup]) -> dict[tuple[int, int, int, int], int]:
    keys = []
    for group in groups:
        for actor_idx in sorted(group.actor_paths):
            keys.append((group.seed_id, group.team_id, group.update_id, actor_idx))
    return {key: idx for idx, key in enumerate(sorted(keys))}


def stack_obs(obs_list: list[Any], *, device: torch.device | str) -> torch.Tensor:
    import torch

    per_agent = [agent_obs.obs.to(device, non_blocking=True).to(torch.float32) for agent_obs in obs_list]
    return torch.stack(per_agent, dim=1)


def _load_group_policies(
    group: TeamCheckpointGroup,
    *,
    obs_shape: tuple[int, int, int],
    action_dim: int,
) -> dict[int, Any]:
    from ctde.core.actor_wrapper import load_ctde_actor_policy

    return {
        actor_idx: load_ctde_actor_policy(
            path,
            obs_shape=obs_shape,
            num_actions=action_dim,
            device="cpu",
        )
        for actor_idx, path in sorted(group.actor_paths.items())
    }


def _collect_rollout_batch(
    *,
    env,
    group: TeamCheckpointGroup,
    policies: dict[int, Any],
    cfg: Config,
    policy_ids: dict[tuple[int, int, int, int], int],
    obs_shape: tuple[int, int, int],
    deterministic: bool,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    import torch

    n_envs = cfg.env.n_envs
    horizon = cfg.env.horizon
    num_players = cfg.env.num_players

    obs_out = np.empty((n_envs, horizon, num_players, *obs_shape), dtype=np.float32)
    actions_out = np.empty((n_envs, horizon, num_players, 1), dtype=np.int64)
    dones_out = np.empty((n_envs, horizon), dtype=np.bool_)
    masks_out = np.ones((n_envs, horizon), dtype=np.float32)
    policy_id_out = np.empty((n_envs, num_players), dtype=np.int64)

    for actor_idx in range(num_players):
        policy_id_out[:, actor_idx] = policy_ids[(group.seed_id, group.team_id, group.update_id, actor_idx)]

    curr_obs_list = env.n_reset()
    active = np.ones((n_envs,), dtype=np.bool_)

    for t in range(horizon):
        obs_epwhc = stack_obs(curr_obs_list, device=device)
        obs_np = obs_epwhc.detach().cpu().numpy().astype("float32", copy=False)
        obs_out[:, t] = obs_np

        acts_ep = torch.empty((n_envs, num_players), dtype=torch.int64, device=device)
        for env_idx in range(n_envs):
            for actor_idx, policy in policies.items():
                act_idx, _ = policy.predict(obs_np[env_idx, actor_idx], deterministic=deterministic)
                acts_ep[env_idx, actor_idx] = int(act_idx)

        actions_out[:, t, :, 0] = acts_ep.detach().cpu().numpy()
        actions_env = acts_ep.permute(1, 0).to(dtype=torch.int32).unsqueeze(-1)
        next_obs_list, _rewards_pe, dones_e, _info = env.n_step(actions_env)
        done_np = dones_e.detach().cpu().numpy().astype(bool).reshape(-1)
        dones_out[:, t] = done_np
        masks_out[:, t] = active.astype(np.float32)
        active &= ~done_np
        curr_obs_list = next_obs_list

    return obs_out, actions_out, policy_id_out, dones_out, masks_out


def _create_split_datasets(
    h5_file: Any,
    *,
    split: str,
    num_rows: int,
    horizon: int,
    num_players: int,
    obs_shape: tuple[int, int, int],
    save_dones: bool,
    save_masks: bool,
) -> dict[str, Any]:
    group = h5_file.create_group(split)
    datasets = {
        "obs": group.create_dataset(
            "obs",
            shape=(num_rows, horizon, num_players, *obs_shape),
            dtype="float32",
            compression="gzip",
            compression_opts=4,
            chunks=(1, horizon, num_players, *obs_shape),
        ),
        "actions": group.create_dataset(
            "actions",
            shape=(num_rows, horizon, num_players, 1),
            dtype="int64",
            compression="gzip",
            compression_opts=4,
            chunks=(1, horizon, num_players, 1),
        ),
        "policy_id": group.create_dataset(
            "policy_id",
            shape=(num_rows, num_players),
            dtype="int64",
            compression="gzip",
            compression_opts=4,
            chunks=(1, num_players),
        ),
    }
    if save_dones:
        datasets["dones"] = group.create_dataset(
            "dones",
            shape=(num_rows, horizon),
            dtype="bool",
            compression="gzip",
            compression_opts=4,
            chunks=(1, horizon),
        )
    if save_masks:
        datasets["masks"] = group.create_dataset(
            "masks",
            shape=(num_rows, horizon),
            dtype="float32",
            compression="gzip",
            compression_opts=4,
            chunks=(1, horizon),
        )
    return datasets


def _write_rows(
    datasets: dict[str, Any],
    *,
    start: int,
    count: int,
    obs: np.ndarray,
    actions: np.ndarray,
    policy_id: np.ndarray,
    dones: np.ndarray,
    masks: np.ndarray,
) -> None:
    end = start + count
    datasets["obs"][start:end] = obs[:count]
    datasets["actions"][start:end] = actions[:count]
    datasets["policy_id"][start:end] = policy_id[:count]
    if "dones" in datasets:
        datasets["dones"][start:end] = dones[:count]
    if "masks" in datasets:
        datasets["masks"][start:end] = masks[:count]


def make_gamma_vec_env(cfg: Config, *, use_cpu_env: bool):
    import numpy as np
    import torch
    from envs.overcooked_env import OvercookedMadrona

    np.random.seed(cfg.train.seed)
    torch.manual_seed(cfg.train.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.train.seed)

    return OvercookedMadrona(
        layout_name=cfg.env.layout,
        num_envs=cfg.env.n_envs,
        gpu_id=cfg.env.gpu_id,
        debug_compile=True,
        use_cpu=use_cpu_env,
        use_env_cpu=use_cpu_env,
        ego_agent_idx=cfg.train.ego_agent_idx,
        horizon=cfg.env.horizon,
        num_players=cfg.env.num_players,
    )


def collect_dataset(
    cfg: Config,
    *,
    deterministic: bool = False,
    use_cpu_env: bool = True,
    strict_checkpoints: bool = True,
) -> dict[str, Any]:
    import h5py
    import torch

    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    random.seed(cfg.train.seed)

    all_groups = discover_complete_team_groups(
        cfg.dataset.original_data_root,
        num_players=cfg.env.num_players,
        strict=strict_checkpoints,
    )
    train_groups, test_groups = split_groups(cfg, all_groups)
    policy_ids = build_policy_id_map(all_groups)

    out_path = repo_path(cfg.dataset.dataset_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset: {out_path}")

    device = torch.device("cpu")
    env = make_gamma_vec_env(cfg, use_cpu_env=use_cpu_env)
    obs_shape, action_dim = tuple(env.observation_space.shape), int(env.action_space.n)
    obs_shape = tuple(int(dim) for dim in obs_shape)
    rows_per_group = cfg.dataset.episodes_per_group
    split_specs = {
        "train": train_groups,
        "test": test_groups,
    }

    metadata = {
        "baseline_name": "independent-agent GAMMA",
        "config": cfg.to_dict(),
        "source_root": str(repo_path(cfg.dataset.original_data_root)),
        "dataset_path": str(out_path),
        "layout": cfg.env.layout,
        "num_players": cfg.env.num_players,
        "horizon": cfg.env.horizon,
        "observation_layout": cfg.dataset.observation_layout,
        "observation_shape": list(obs_shape),
        "action_shape": [1],
        "action_dim": int(action_dim),
        "split_rule": cfg.dataset.split_rule,
        "split_seed": cfg.dataset.split_seed,
        "test_seed_ids": list(cfg.dataset.test_seed_ids),
        "episodes_per_group": cfg.dataset.episodes_per_group,
        "deterministic_policy_actions": deterministic,
        "policy_id_map": {
            str(policy_id): {
                "seed_id": seed_id,
                "team_id": team_id,
                "actor_idx": actor_idx,
                "update_id": update_id,
                "checkpoint_path": str(
                    next(
                        group.actor_paths[actor_idx]
                        for group in all_groups
                        if group.key == (seed_id, team_id, update_id)
                    )
                ),
            }
            for (seed_id, team_id, update_id, actor_idx), policy_id in sorted(
                policy_ids.items(), key=lambda item: item[1]
            )
        },
        "splits": {
            split: [_group_to_metadata(group, policy_ids) for group in groups]
            for split, groups in split_specs.items()
        },
    }

    metadata_sidecar_path = out_path.with_name("dataset_metadata.json")

    print("[gamma dataset config]\n" + pformat(cfg.to_dict()))
    print(f"[gamma dataset] writing {out_path}")
    sys.stdout.flush()

    try:
        metadata_sidecar_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        with h5py.File(out_path, "w") as h5_file:
            h5_file.attrs["metadata_json"] = json.dumps(metadata, indent=2)
            h5_file.attrs["observation_layout"] = cfg.dataset.observation_layout
            h5_file.attrs["baseline_name"] = "independent-agent GAMMA"

            split_datasets = {
                split: _create_split_datasets(
                    h5_file,
                    split=split,
                    num_rows=len(groups) * rows_per_group,
                    horizon=cfg.env.horizon,
                    num_players=cfg.env.num_players,
                    obs_shape=obs_shape,
                    save_dones=cfg.dataset.save_dones,
                    save_masks=cfg.dataset.save_masks,
                )
                for split, groups in split_specs.items()
            }

            for split, groups in split_specs.items():
                write_idx = 0
                for group_idx, group in enumerate(groups, start=1):
                    policies = _load_group_policies(
                        group,
                        obs_shape=obs_shape,
                        action_dim=action_dim,
                    )
                    remaining = rows_per_group
                    while remaining > 0:
                        obs, actions, policy_id, dones, masks = _collect_rollout_batch(
                            env=env,
                            group=group,
                            policies=policies,
                            cfg=cfg,
                            policy_ids=policy_ids,
                            obs_shape=obs_shape,
                            deterministic=deterministic,
                            device=device,
                        )
                        count = min(remaining, cfg.env.n_envs)
                        _write_rows(
                            split_datasets[split],
                            start=write_idx,
                            count=count,
                            obs=obs,
                            actions=actions,
                            policy_id=policy_id,
                            dones=dones,
                            masks=masks,
                        )
                        write_idx += count
                        remaining -= count

                    print(
                        f"[gamma dataset] {split} group {group_idx}/{len(groups)} "
                        f"seed={group.seed_id} team={group.team_id} update={group.update_id}"
                    )
                    sys.stdout.flush()
    finally:
        env.close()

    return metadata


def main() -> None:
    args = parse_args()
    from inf_div.envs.make_env import resolve_num_players

    cfg = make_default_config(
        layout=args.layout,
        num_players=resolve_num_players(args.layout, args.num_players),
        n_envs=args.n_envs,
        horizon=args.horizon,
        gpu_id=args.gpu_id,
        seed=args.seed,
        original_data_root=args.pool_root,
        dataset_path=args.dataset_path,
        split_rule=args.split_rule,
        split_seed=args.split_seed,
        test_seed_ids=_parse_seed_ids(args.test_seed_ids),
        episodes_per_group=args.episodes_per_group,
    )
    collect_dataset(
        cfg,
        deterministic=args.deterministic,
        use_cpu_env=args.use_cpu_env,
        strict_checkpoints=args.strict_checkpoints,
    )


if __name__ == "__main__":
    main()
