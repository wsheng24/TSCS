from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from .paths import repo_relative_str


def save_latest_checkpoint(
    *,
    path: str | Path,
    cfg_dict: dict[str, Any],
    actor: torch.nn.Module,
    critic: torch.nn.Module,
    opt_actor: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    global_steps: int,
    global_updates: int,
    frozen_transformer_meta: dict[str, Any],
    partner_pool_meta: dict[str, Any],
) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cfg": cfg_dict,
        "actor_state_dict": actor.state_dict(),
        "critic_state_dict": critic.state_dict(),
        "opt_actor_state_dict": opt_actor.state_dict(),
        "opt_critic_state_dict": opt_critic.state_dict(),
        "global_steps": int(global_steps),
        "global_updates": int(global_updates),
        "frozen_transformer": frozen_transformer_meta,
        "partner_pool": partner_pool_meta,
    }
    torch.save(payload, out)


def save_actor_snapshot(*, directory: str | Path, actor: torch.nn.Module, update_tag: str) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / f"target_actor_{update_tag}.pt"
    torch.save(actor.state_dict(), out)
    return out
