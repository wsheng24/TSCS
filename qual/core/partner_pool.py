from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .paths import repo_path, repo_relative_str


SEED_DIR_RE = re.compile(r"^seed(?P<seed>\d+)$")
CHECKPOINT_RE = re.compile(r"^team(?P<team>\d+)_actor(?P<actor>\d+)_upd(?P<update>\d+)\.pt$")


@dataclass(frozen=True)
class PartnerSet:
    seed_id: int
    team_id: int
    update_id: int
    target_agent_idx: int
    num_players: int
    actor_paths: dict[int, str]

    @property
    def partner_indices(self) -> tuple[int, ...]:
        return tuple(sorted(self.actor_paths))

    def target_excluded(self) -> bool:
        return self.target_agent_idx not in self.actor_paths


@dataclass
class PartnerPool:
    sets: list[PartnerSet]

    def sample(self, rng: random.Random | None = None) -> PartnerSet:
        if not self.sets:
            raise RuntimeError("Partner pool is empty")
        chooser = random if rng is None else rng
        return chooser.choice(self.sets)

    def __len__(self) -> int:
        return len(self.sets)


def discover_partner_sets(
    original_data_root: str | Path,
    *,
    target_agent_idx: int,
    num_players: int,
) -> list[PartnerSet]:
    root = repo_path(original_data_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Partner pool root not found: {root}")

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

    discovered: list[PartnerSet] = []
    expected_actors = set(range(num_players))
    for (seed_id, team_id, update_id), actor_map in sorted(grouped.items()):
        if set(actor_map) != expected_actors:
            missing = sorted(expected_actors - set(actor_map))
            raise RuntimeError(
                f"seed{seed_id}/team{team_id}/upd{update_id:04d} is missing actor shards: {missing}"
            )
        partner_paths = {
            actor_idx: repo_relative_str(path)
            for actor_idx, path in sorted(actor_map.items())
            if actor_idx != target_agent_idx
        }
        partner_set = PartnerSet(
            seed_id=seed_id,
            team_id=team_id,
            update_id=update_id,
            target_agent_idx=target_agent_idx,
            num_players=num_players,
            actor_paths=partner_paths,
        )
        if not partner_set.target_excluded():
            raise RuntimeError("Partner set construction failed to exclude target agent")
        discovered.append(partner_set)

    if not discovered:
        raise RuntimeError(f"No partner sets discovered under {root}")
    return discovered


def build_partner_pool(
    original_data_root: str | Path,
    *,
    target_agent_idx: int,
    num_players: int,
) -> PartnerPool:
    return PartnerPool(
        sets=discover_partner_sets(
            original_data_root,
            target_agent_idx=target_agent_idx,
            num_players=num_players,
        )
    )


def summarize_partner_pool(pool: PartnerPool) -> dict[str, int]:
    by_seed: dict[str, int] = {}
    for item in pool.sets:
        key = f"seed{item.seed_id}"
        by_seed[key] = by_seed.get(key, 0) + 1
    return {k: by_seed[k] for k in sorted(by_seed)}
