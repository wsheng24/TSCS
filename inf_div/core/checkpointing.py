from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict

import torch

from ..config import Config
from .population_manager import PopulationManager
from .team_bundle import TeamBundle


def save_population_checkpoint(
    *,
    path: Path,
    cfg: Config,
    manager: PopulationManager,
    global_steps: int,
    global_updates: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")

    payload: Dict[str, Any] = {
        "global_steps": int(global_steps),
        "global_updates": int(global_updates),
        "config": cfg.to_dict(),
        "manager": manager.state_dict(),
        "teams": {
            team.team_id: team.state_dict()
            for team in manager.live_teams()
        },
        "meta": {
            "time": time.time(),
            "torch_version": torch.__version__,
            "cuda": torch.version.cuda,
        },
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)

    save_latest_actor_shards(path.parent, manager.live_teams(), suffix=path.suffix)


def save_latest_actor_shards(
    directory: Path,
    teams: list[TeamBundle],
    *,
    suffix: str = ".pt",
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for team in teams:
        for actor_idx, actor in enumerate(team.nets.actors):
            shard_path = directory / f"team{team.team_id}_actor{actor_idx}{suffix}"
            _save_state_dict_atomic(actor.state_dict(), shard_path)


def save_actor_snapshot(
    *,
    directory: Path,
    team: TeamBundle,
    update_tag: str,
    suffix: str = ".pt",
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for actor_idx, actor in enumerate(team.nets.actors):
        shard_path = directory / f"team{team.team_id}_actor{actor_idx}_{update_tag}{suffix}"
        _save_state_dict_atomic(actor.state_dict(), shard_path)


def load_population_checkpoint(
    *,
    path: Path,
    manager: PopulationManager,
    map_location: str | torch.device = "cpu",
) -> dict:
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)

    manager.load_state_dict(checkpoint["manager"])

    team_states = checkpoint.get("teams", {})
    for team in manager.live_teams():
        tid = team.team_id
        if tid in team_states:
            team_state = team_states[tid]
        elif str(tid) in team_states:
            team_state = team_states[str(tid)]
        else:
            raise KeyError(f"missing team state for team_id={tid} in checkpoint {path}")
        team.load_state_dict(team_state)

    return checkpoint


def _save_state_dict_atomic(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)
