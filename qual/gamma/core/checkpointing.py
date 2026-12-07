from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import torch

from qual.core.paths import repo_path

from .vae_model import GammaVAE


def write_json(path: str | Path, payload: Any) -> None:
    out = repo_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_vae_components(
    *,
    directory: str | Path,
    model: GammaVAE,
    config: dict[str, Any],
    metadata: Optional[dict[str, Any]] = None,
) -> None:
    out_dir = repo_path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.encoder.state_dict(), out_dir / "encoder.pt")
    torch.save(model.decoder.state_dict(), out_dir / "decoder.pt")
    write_json(out_dir / "vae_config.json", config)
    if metadata is not None:
        write_json(out_dir / "dataset_metadata.json", metadata)


def save_vae_checkpoint(
    *,
    path: str | Path,
    model: GammaVAE,
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    epoch: int,
    stats: dict[str, Any],
    metadata: Optional[dict[str, Any]] = None,
) -> None:
    out = repo_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "encoder_state_dict": model.encoder.state_dict(),
        "decoder_state_dict": model.decoder.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        "epoch": int(epoch),
        "stats": stats,
        "metadata": metadata or {},
    }
    torch.save(payload, out)


def save_actor_snapshot(*, directory: str | Path, actor: torch.nn.Module, update_tag: str) -> Path:
    out_dir = repo_path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"ego_actor_{update_tag}.pt"
    torch.save(actor.state_dict(), out)
    return out


def save_gamma_checkpoint(
    *,
    path: str | Path,
    cfg_dict: dict[str, Any],
    actor: torch.nn.Module,
    critic: torch.nn.Module,
    opt_actor: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    global_steps: int,
    global_updates: int,
    vae_model_dir: str | Path,
) -> None:
    out = repo_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cfg": cfg_dict,
        "actor_state_dict": actor.state_dict(),
        "critic_state_dict": critic.state_dict(),
        "opt_actor_state_dict": opt_actor.state_dict(),
        "opt_critic_state_dict": opt_critic.state_dict(),
        "global_steps": int(global_steps),
        "global_updates": int(global_updates),
        "vae_model_dir": str(vae_model_dir),
    }
    torch.save(payload, out)
