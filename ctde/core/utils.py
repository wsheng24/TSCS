# marl_ctde_empowerment/core/utils.py
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

from ..config import Config
from .nets import Networks


# ---------------------------
# Reproducibility
# ---------------------------
def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Optional: make CUDA/deterministic trade-offs explicit
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ---------------------------
# Simple meters
# ---------------------------
class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.sum = 0.0
        self.cnt = 0
        self.avg = 0.0

    def update(self, val: float, n: int = 1) -> None:
        self.val = float(val)
        self.sum += float(val) * n
        self.cnt += n
        self.avg = self.sum / max(1, self.cnt)


class Stopwatch:
    def __init__(self) -> None:
        self._t0 = None
        self.elapsed = 0.0

    def start(self) -> None:
        self._t0 = time.time()

    def stop(self) -> float:
        if self._t0 is None:
            return 0.0
        self.elapsed = time.time() - self._t0
        self._t0 = None
        return self.elapsed


# ---------------------------
# Parameter utils
# ---------------------------
def count_parameters(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


# ---------------------------
# Checkpointing
# ---------------------------
def _state_dict_actors(nets: Networks) -> Dict[str, Any]:
    return {f"actor{i}": nets.actors[i].state_dict() for i in range(len(nets.actors))}
    
def _load_state_dict_actors(nets: Networks, state: Dict[str, Any], *, strict: bool = True) -> None:
    for i in range(len(nets.actors)):
        nets.actors[i].load_state_dict(state[f"actor{i}"], strict=strict)


def save_checkpoint(
    *,
    path: Path,
    step: int,
    cfg: Config,
    nets: Networks,
    opt_actors: Tuple[torch.optim.Optimizer, ...],
    opt_critic: torch.optim.Optimizer,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")

    payload = {
        "step": step,
        "config": {
            "env": cfg.to_dict()["env"],
            "ppo": cfg.to_dict()["ppo"],
            "train": {k: v for k, v in cfg.to_dict()["train"].items() if k != "run_dir"},
            "ctde": cfg.to_dict()["ctde"],
        },
        "nets": {
            "critic": nets.critic.state_dict(),
            **_state_dict_actors(nets),
        },
        "opt": {
            **{f"actor{i}": opt_actors[i].state_dict() for i in range(len(opt_actors))},
            "critic": opt_critic.state_dict(),
        },
        "meta": {
            "time": time.time(),
            "torch_version": torch.__version__,
            "cuda": torch.version.cuda,
        },
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)
    
    # Files: <stem>_actor0.pt, <stem>_actor1.pt, <stem>_actor2.pt
    stem = path.stem                     # e.g., "ctde_step30015488"
    parent = path.parent
    suffix = path.suffix                 # ".pt"
    
    for i in range(len(nets.actors)):
        shard_path = parent / f"{stem}_actor{i}{suffix}"
        _save_state_dict_atomic(payload["nets"][f"actor{i}"], shard_path)


def load_checkpoint(
    *,
    path: Path,
    nets: Networks,
    opt_actors: Tuple[torch.optim.Optimizer, ...] | None = None,
    opt_critic: torch.optim.Optimizer | None = None,
    strict: bool = True,
) -> int:
    ckpt = torch.load(path, map_location="cpu")
    # Load nets
    nets.critic.load_state_dict(ckpt["nets"]["critic"], strict=strict)
    _load_state_dict_actors(nets, ckpt["nets"], strict=strict)
    # Load optimizers if provided
    if opt_actors is not None:
        for i in range(len(opt_actors)):
            opt_actors[i].load_state_dict(ckpt["opt"][f"actor{i}"])
    if opt_critic is not None:
        opt_critic.load_state_dict(ckpt["opt"]["critic"])
    return int(ckpt.get("step", 0))


# ---------------------------
# Lightweight logging helpers
# ---------------------------
def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)


def format_stats(prefix: str, stats: Dict[str, float]) -> str:
    parts = [prefix]
    for k, v in stats.items():
        parts.append(f"{k}={v:.4f}")
    return " | ".join(parts)

# ---------------------------
# Atomic torch.save helper
# ---------------------------
def _save_state_dict_atomic(obj: dict, path: Path) -> None:
    """
    Atomically save a plain state_dict (no pickled objects) to `path`.
    Produces files that load cleanly with torch.load(..., weights_only=True).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp_path)  # pure tensors/arrays only -> safe on Windows
    os.replace(tmp_path, path)
