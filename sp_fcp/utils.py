# sp_fcp/utils.py
from __future__ import annotations

import os
import json
from collections import OrderedDict, defaultdict
from typing import Optional, Tuple, List, Dict, Set

import numpy as np
import torch
import torch.nn as nn

from sp_fcp.partner_policy import PolicyPartner, Partner

# ---------------------- env params helpers ----------------------
def _is_cnn_policy(policy: Optional[str]) -> bool:
    if policy is None:
        return False
    return policy.lower().startswith("cnn")

# ---------------------- FCP additions (VecEnv + helpers) ----------------------

# Minimal entry record: (seed, tag, abs_path)
_FCPEntry = Tuple[str, str, str]

def _load_fcp_manifest(pool_manifest: str | dict, pool_root: str, expect_layout: str) -> list[_FCPEntry]:
    """
    Load/expand manifest into flat entries [(seed, tag, abs_path), ...] for the given layout.
    """
    if isinstance(pool_manifest, str):
        with open(pool_manifest, "r") as f:
            manifest = json.load(f)
    else:
        manifest = pool_manifest

    schema = manifest.get("schema", 1)
    if schema != 1:
        raise ValueError(f"Unsupported manifest schema={schema}")

    layout = manifest.get("layout", None)
    if layout is not None and expect_layout is not None and layout != expect_layout:
        raise ValueError(f"Manifest layout '{layout}' != env layout '{expect_layout}'")

    seeds: dict[str, dict[str, str]] = manifest["seeds"]
    entries: list[_FCPEntry] = []
    for seed, slots in seeds.items():
        for tag, rel in slots.items():
            abs_path = os.path.join(pool_root, expect_layout, seed, rel) if pool_root else os.path.join(expect_layout, seed, rel)
            entries.append((seed, tag, abs_path))
    if not entries:
        raise ValueError("Empty FCP pool: no entries expanded from manifest")
    return entries

def _reindex_obs_for_ego(obs_batch: np.ndarray, pid: int, num_players: int) -> np.ndarray:
    """
    obs_batch: (K, W, H, C) float32, ego-centric for pid
    pid: actual player id of this obs
    num_players: total number of players
    Returns obs_batch reindexed so that this pid appears as ego=0.

    In Madrona Overcooked each players observation is already ego-centric:
    index 0 contains the current player, and the remaining indices contain
    the other players in a consistent order. Therefore no reindexing is
    required; keep the array unchanged.
    """
    return obs_batch

class _LRUPartnerCache:
    """
    LRU cache: checkpoint path -> PolicyPartner(model on requested device).
    Aligns with your Partner API (act / act_batch).
    """
    def __init__(self, capacity: int, device: torch.device, deterministic: bool = False):
        self.capacity = int(max(1, capacity))
        self.device = device
        self.deterministic = bool(deterministic)
        self._map: OrderedDict[str, PolicyPartner] = OrderedDict()
        self._bad: Set[str] = set()

    def get(self, path: str) -> Optional[PolicyPartner]:
        if path in self._bad:
            return None
        partner = self._map.get(path, None)
        if partner is not None:
            self._map.move_to_end(path, last=True)
            return partner
        # Load a new PolicyPartner
        try:
            partner = PolicyPartner(path, device=self.device, deterministic=self.deterministic)
        except Exception as e:
            print(f"[FCP] Failed to load PolicyPartner '{path}': {e}. Marking as bad.")
            self._bad.add(path)
            return None
        self._map[path] = partner
        if len(self._map) > self.capacity:
            evict_path, evicted_partner = self._map.popitem(last=False)
            try:
                del evicted_partner
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            except Exception:
                pass
        return partner

    def mark_bad(self, path: str):
        self._bad.add(path)
        if path in self._map:
            del self._map[path]
            try:
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            except Exception:
                pass
            
class _UniformSampler:
    """
    Uniform sampling over manifest entries.
    - couple_by_seed=False: each partner slot samples independently over all entries.
    - couple_by_seed=True: pick one seed per world, then sample tags only within that seed.
    """
    def __init__(self, entries: list[tuple[str, str, str]], couple_by_seed: bool, rng: np.random.Generator):
        self.entries = entries
        self.couple = bool(couple_by_seed)
        self.rng = rng
        self.seed2entries: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for seed, tag, path in entries:
            self.seed2entries[seed].append((seed, tag, path))
        self.seeds = list(self.seed2entries.keys())
        
        if not self.entries:
            raise ValueError("UniformSampler: entries list is empty")
        if self.couple and not self.seeds:
            raise ValueError("UniformSampler(coupled): no seeds found")

    def sample_for_world(self, num_partner_slots: int) -> list[tuple[str, str, str]]:
        if not self.couple:
            idxs = self.rng.integers(0, len(self.entries), size=num_partner_slots)
            return [self.entries[int(i)] for i in idxs]
        seed = self.seeds[int(self.rng.integers(0, len(self.seeds)))]
        pool = self.seed2entries[seed]
        idxs = self.rng.integers(0, len(pool), size=num_partner_slots)
        return [pool[int(i)] for i in idxs]


# ---------------------- NFCP additions (VecEnv + helpers) ----------------------
def _load_nfcp_manifest(pool_manifest: str | dict, pool_root: str, expect_layout: str):
    """
    New version supporting schema=2 and relative paths.
    Compatible with schema=1 as fallback.
    """
    if isinstance(pool_manifest, str):
        with open(pool_manifest, "r") as f:
            manifest = json.load(f)
        base_dir = os.path.dirname(pool_manifest)
    else:
        manifest = pool_manifest
        base_dir = "."

    schema = manifest.get("schema", 1)

    if schema == 1:
        # fallback to old logic
        return _load_fcp_manifest(pool_manifest, pool_root, expect_layout)

    if schema == 2:
        layout = manifest.get("layout", None)
        if layout and expect_layout and layout != expect_layout:
            raise ValueError(f"Manifest layout '{layout}' != env layout '{expect_layout}'")

        entries = []
        for it in manifest.get("items", []):
            rel = it["path"]
            # ---- INSERT 1: normalize relative path ----
            path = rel if os.path.isabs(rel) else os.path.normpath(os.path.join(base_dir, rel))
            # ---- INSERT 2: make it absolute ----
            path = os.path.abspath(path)
            entries.append((it["seed"], it.get("tag", ""), path))

        if not entries:
            raise ValueError("Empty nfcp manifest: no items found")
        return entries

    raise ValueError(f"Unsupported manifest schema={schema}")


def _filter_entries_for_mode(entries, *, ego_id: int, mode: str) -> list[tuple[str,str,str]]:
    """
    mode in {"sp-only","fcp-ego","mixed"}
    Uses path patterns to route entries without changing the 3-tuple API.
    """
    def is_sp(p):   return "/partner_pool_train/" in p.replace("\\","/")
    def is_fcp(p):  return f"/partner_pool_train_ego{ego_id}/" in p.replace("\\","/")
    out = []
    for seed, tag, path in entries:
        if   mode == "sp-only" and is_sp(path): out.append((seed, tag, path))
        elif mode == "fcp-ego" and is_fcp(path): out.append((seed, tag, path))
        elif mode == "mixed"   and (is_sp(path) or is_fcp(path)): out.append((seed, tag, path))
    if not out:
        raise ValueError(f"No entries after filtering (mode={mode}, ego={ego_id})")
    return out


# --- New: mixed ZIP/PT partner cache ---------------------------------
class _LRUTorchCache:
    """
    LRU cache for partner models supporting:
      - SB3 PPO .zip  -> PolicyPartner
      - R-MAPPO .pt   -> not supported in this release (raises NotImplementedError)
    Assumes a fixed obs_shape across the run (same layout), passed at init.
    """
    def __init__(
        self,
        capacity: int,
        device: torch.device,
        *,
        obs_shape: tuple[int, int, int],   # (W, H, C) from env
        num_actions: int = 6,
        deterministic: bool = False,
    ):
        self.PolicyPartner = PolicyPartner

        self.capacity = int(max(1, capacity))
        self.device = device
        self.obs_shape = tuple(obs_shape)
        self.num_actions = int(num_actions)
        self.deterministic = bool(deterministic)

        self._map: OrderedDict[str, Partner] = OrderedDict()
        self._bad: Set[str] = set()

    def _load_partner(self, path: str) -> Optional["Partner"]:
        if path.endswith(".pt"):
            # rMAPPO actor checkpoint
            raise NotImplementedError(f"R-MAPPO partners (.pt) are not supported in this release: '{path}'")
        try:
            if path.endswith(".zip"):
                # SB3 PPO policy
                return self.PolicyPartner(path, device=self.device, deterministic=self.deterministic)
            print(f"[LRUTorchCache] Unsupported file extension for '{path}'")
            return None
        except Exception as e:
            print(f"[LRUTorchCache] Failed to load '{path}': {e}")
            return None

    def get(self, path: str) -> Optional["Partner"]:
        if path in self._bad:
            return None
        p = self._map.get(path)
        if p is not None:
            self._map.move_to_end(path, last=True)
            return p

        partner = self._load_partner(path)
        if partner is None:
            self._bad.add(path)
            return None

        self._map[path] = partner
        if len(self._map) > self.capacity:
            evict_path, evicted = self._map.popitem(last=False)
            try:
                del evicted
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            except Exception:
                pass
        return partner

    def mark_bad(self, path: str):
        self._bad.add(path)
        if path in self._map:
            del self._map[path]
            try:
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            except Exception:
                pass

# ---------------------- Pruning utilities (Self-Play Prune) ----------------------
def generate_prune_masks(model: nn.Module, num_agents: int, prune_ratio: float = 0.5, mode: str = "random") -> dict[int, dict[str, torch.Tensor]]:
    """
    Generate per-agent binary masks for pruning a shared model.
    Each mask has the same parameter structure as `model.state_dict()`.

    Args:
        model: PyTorch model (e.g., policy network)
        num_agents: number of agents that share parameters
        prune_ratio: fraction of weights to prune (0.0-1.0)
        mode: "random" (uniform random) or "magnitude" (keep largest weights)

    Returns:
        Dict[pid -> Dict[param_name -> mask_tensor]]
    """
    masks: dict[int, dict[str, torch.Tensor]] = {}
    with torch.no_grad():
        for pid in range(num_agents):
            masks[pid] = {}
            for name, param in model.policy.state_dict().items():
                if not torch.is_floating_point(param):
                    continue
                if mode == "random":
                    mask = (torch.rand_like(param) > prune_ratio).to(param.device)
                elif mode == "magnitude":
                    k = int(param.numel() * (1 - prune_ratio))
                    if k <= 0:
                        mask = torch.zeros_like(param, dtype=torch.bool)
                    else:
                        flat = param.view(-1).abs()
                        thresh = torch.topk(flat, k, largest=True).values[-1]
                        mask = (param.abs() >= thresh)
                else:
                    raise ValueError(f"Unsupported prune mode: {mode}")
                masks[pid][name] = mask
    return masks


def apply_prune_mask(model: nn.Module, mask_dict: dict[str, torch.Tensor]) -> None:
    """
    Apply a pruning mask by zeroing out weights.
    Modifies the model parameters in-place.
    """
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in mask_dict:
                param.mul_(mask_dict[name].to(param.device))


def masked_forward_hook(module: nn.Module, inputs, output, mask: torch.Tensor):
    """
    Optional forward hook that enforces mask during forward pass.
    """
    if hasattr(module, "weight") and module.weight.shape == mask.shape:
        module.weight.data.mul_(mask.to(module.weight.device))
    return output


def analyze_mask_overlap(masks: dict[int, dict[str, torch.Tensor]]) -> dict[str, float]:
    """
    Compute average pairwise overlap (%) between agents' masks per parameter.
    """
    overlap_stats = {}
    keys = next(iter(masks.values())).keys()
    for k in keys:
        all_masks = [m[k].float().flatten() for m in masks.values()]
        base = all_masks[0]
        overlaps = []
        for m in all_masks[1:]:
            overlap = (base * m).sum() / base.numel()
            overlaps.append(overlap.item())
        overlap_stats[k] = float(np.mean(overlaps)) if overlaps else 0.0
    return overlap_stats
