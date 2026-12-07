# minimal_sp_sb3/mep.py
from __future__ import annotations

import json
import os
from collections import OrderedDict
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.distributions import CategoricalDistribution


# =========================
# Manifest helpers (Schema 1)
# =========================

def _expand_manifest_paths(
    manifest: str | dict,
    pool_root: Optional[str] = None,
    expect_layout: Optional[str] = None,
) -> List[str]:
    """
    Expand a manifest.json (schema==1) into absolute file paths to .zip checkpoints.

    Manifest format expected (like your pool manifest):
    {
      "seeds": {
        "seed42": {"p0": "ppo_step_...zip", "p1": "...", ...},
        "seed0": {...}
      },
      "layout": "pipeline",
      "schema": 1
    }
    """
    if isinstance(manifest, str):
        with open(manifest, "r") as f:
            data = json.load(f)
    else:
        data = manifest

    schema = data.get("schema", 1)
    if schema != 1:
        raise ValueError(f"Unsupported manifest schema={schema}")

    layout = data.get("layout", None)
    if expect_layout is not None and layout is not None and layout != expect_layout:
        raise ValueError(f"Manifest layout '{layout}' != expected '{expect_layout}'")

    seeds = data.get("seeds", {})
    paths: List[str] = []
    for seed_name, slots in seeds.items():
        for _, rel in slots.items():
            if pool_root:
                # pool_root/<layout>/<seed>/<file>
                paths.append(os.path.join(pool_root, layout or "", seed_name, rel))
            else:
                paths.append(os.path.join(layout or "", seed_name, rel))

    if not paths:
        raise ValueError("Empty manifest: no partner checkpoints found")
    return paths


# =========================
# Frozen population pool
# =========================

class _LRUModelCache:
    """
    Tiny LRU cache for PPO models. Useful if your pool is large
    and you're short on VRAM/CPU RAM.
    """
    def __init__(self, capacity: int = 16, device: torch.device | str = "cpu"):
        self.capacity = max(1, int(capacity))
        self.device = torch.device(device) if isinstance(device, str) else device
        self._map: OrderedDict[str, PPO] = OrderedDict()

    def get(self, path: str) -> PPO:
        model = self._map.get(path)
        if model is not None:
            self._map.move_to_end(path, last=True)
            return model
        # Load
        model = PPO.load(path, device=self.device)
        self._map[path] = model
        # Evict LRU
        if len(self._map) > self.capacity:
            old_path, old_model = self._map.popitem(last=False)
            del old_model
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        return model


class FrozenPopulationPool:
    """
    A frozen pool of SB3 PPO checkpoints that exposes q(a|s) as the
    uniform average of members' policies: q(a|s) = (1/K) sum_k π_k(a|s).

    - Assumes Discrete action space across all models and same n_actions.
    - Accepts observations as numpy arrays in the *same* shape each model
      was trained on (your Overcooked runs use (W,H,C) MultiBinary tensors,
      which SB3 passes through unchanged; CNN extractors internally
      reformat if needed).

    Usage:
        pool = FrozenPopulationPool.from_manifest(
            manifest_path="minimal_sp_sb3/partner_pool/pipeline/manifest.json",
            pool_root="minimal_sp_sb3/partner_pool",
            device="cpu"       # or "cuda"
        )
        q = pool.probs(obs_batch)  # shape (B, n_actions)
    """
    def __init__(
        self,
        model_paths: Sequence[str],
        device: torch.device | str = "cpu",
        cache_size: int = 16,
        batch_size: int = 4096,
        dtype: np.dtype = np.float32,
        strict_check: bool = True,
    ):
        self.paths = list(model_paths)
        if len(self.paths) == 0:
            raise ValueError("FrozenPopulationPool requires at least 1 model path")

        self.device = torch.device(device) if isinstance(device, str) else device
        self.cache = _LRUModelCache(capacity=cache_size, device=self.device)
        self.batch_size = int(batch_size)
        self.dtype = dtype
        self.strict_check = bool(strict_check)

        # Probe first model to record action space size
        m0 = self.cache.get(self.paths[0])
        if not hasattr(m0, "action_space") or not hasattr(m0.action_space, "n"):
            raise ValueError("Models must have Discrete action space")
        self.n_actions = int(m0.action_space.n)

        # Optional: sanity check remaining files (lazy-load on first use otherwise)
        if self.strict_check:
            for p in self.paths[1:]:
                mi = self.cache.get(p)
                if int(getattr(mi.action_space, "n", -1)) != self.n_actions:
                    raise ValueError(f"Action space mismatch for {p}")

    @classmethod
    def from_manifest(
        cls,
        manifest_path: str,
        pool_root: Optional[str] = None,
        expect_layout: Optional[str] = None,
        **kwargs,
    ) -> "FrozenPopulationPool":
        paths = _expand_manifest_paths(manifest_path, pool_root, expect_layout)
        return cls(paths, **kwargs)

    @torch.no_grad()
    def _model_probs(self, model: PPO, obs_batch: np.ndarray) -> np.ndarray:
        """
        Compute π(a|s) for a single model over a batch of observations.
        Returns numpy array (B, n_actions).
        """
        # SB3 expects torch tensors (B, *obs_shape)
        obs_t = torch.as_tensor(obs_batch, device=self.device, dtype=torch.float32)
        # get_distribution works for Discrete (Categorical)
        dist = model.policy.get_distribution(obs_t)
        if isinstance(dist.distribution, torch.distributions.Categorical):
            # For Categorical, logits exist; use probabilities for stability
            probs = dist.distribution.probs  # (B, n_actions)
        else:
            # Fallback (shouldn't happen for Discrete)
            probs = torch.softmax(dist.distribution.logits, dim=-1)
        return probs.detach().cpu().numpy()

    def probs(
        self,
        obs_batch: np.ndarray,
        sample_size: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Compute q(a|s) = mean_k pi_k(a|s).
        If sample_size is provided (< len(self.paths)), randomly subsample that many models.
        """
        if obs_batch.ndim == 3:
            obs_batch = obs_batch[None, ...]
        obs_batch = obs_batch.astype(self.dtype, copy=False)

        # choose model subset
        if sample_size is None or sample_size >= len(self.paths):
            paths = self.paths
        else:
            if rng is None:
                idxs = np.random.choice(len(self.paths), size=sample_size, replace=False)
            else:
                idxs = rng.choice(len(self.paths), size=sample_size, replace=False)
            paths = [self.paths[int(i)] for i in idxs]

        B = obs_batch.shape[0]
        q = np.zeros((B, self.n_actions), dtype=np.float32)

        for path in paths:
            model = self.cache.get(path)
            for i in range(0, B, self.batch_size):
                sl = slice(i, min(i + self.batch_size, B))
                q[sl] += self._model_probs(model, obs_batch[sl])

        q /= float(len(paths))
        return q


# =========================
# MEP intrinsic bonus callback
# =========================

class MEPBonusCallback(BaseCallback):
    """
    Minimum-Entropy Population (MEP) style bonus:
    r_t <- r_t + coef * ( - log q(a_t | s_t) ),
    where q is the frozen population mixture over actions.

    This is implemented as an *on-step* callback so the bonus is added
    before transitions are pushed to the rollout buffer (so GAE uses it).

    Requirements:
      - Discrete actions
      - `pool.probs(obs_batch)` returns (B, n_actions)

    Add to PPO.learn(..., callback=MEPBonusCallback(pool, coef=0.05))
    """
    def __init__(
        self,
        pool: FrozenPopulationPool,
        coef: float = 0.05,
        eps: float = 1e-8,
        verbose: int = 0,
    ):
        super().__init__(verbose=verbose)
        self.pool = pool
        self.coef = float(coef)
        self.eps = float(eps)

    def _on_step(self) -> bool:
        """
        self.locals (from SB3) contains:
          - 'new_obs': np.ndarray (n_envs, *obs_shape)
          - 'actions': np.ndarray (n_envs,)
          - 'rewards': np.ndarray (n_envs,)
          - 'dones':   np.ndarray (n_envs,)
        We mutate 'rewards' in place.
        """
        new_obs = self.locals.get("new_obs", None)
        actions = self.locals.get("actions", None)
        rewards = self.locals.get("rewards", None)

        if new_obs is None or actions is None or rewards is None:
            return True  # nothing to do

        # Ensure array shapes
        obs_batch = np.asarray(new_obs)
        act_batch = np.asarray(actions)
        rew_batch = rewards  # mutable view from SB3

        # Compute q(a|s) over the pool
        q = self.pool.probs(obs_batch)  # (B, n_actions)
        # Gather probability of taken action
        # handle vectorized envs (B,)
        B = act_batch.shape[0]
        act_idx = act_batch.astype(np.int64)
        pa = q[np.arange(B), act_idx]
        bonus = -np.log(np.clip(pa, self.eps, 1.0))  # (B,)
        
        if self.verbose > 0 and self.n_calls % 1000 == 0:  # every 1000 steps
            print(f"[MEP] step={self.n_calls} mean_bonus={bonus.mean():.4f} "
                f"min={bonus.min():.4f} max={bonus.max():.4f}")
        
        rew_batch += self.coef * bonus.astype(rew_batch.dtype, copy=False)

        return True
    

# =========================
# Rollout-level MEP intrinsic bonus callback
# =========================
class RolloutMEPBonusCallback(BaseCallback):
    def __init__(
        self,
        pool,
        coef: float = 0.05,
        eps: float = 1e-8,
        batch_size: int = 8192,
        sample_size: int | None = None,
        seed: int | None = None,
    ):
        super().__init__()
        self.pool = pool
        self.coef = float(coef)
        self.eps = float(eps)
        self.batch_size = int(batch_size)
        self.sample_size = sample_size
        self._rng = np.random.default_rng(seed)

    def _on_step(self) -> bool:
        # Required by BaseCallback
        return True

    def _on_rollout_end(self) -> None:
        buf = self.model.rollout_buffer
        obs = buf.observations
        acts = buf.actions
        rews = buf.rewards

        if isinstance(obs, torch.Tensor):
            obs = obs.detach().cpu().numpy()
        if isinstance(acts, torch.Tensor):
            acts = acts.detach().cpu().numpy()
        if isinstance(rews, torch.Tensor):
            rews = rews.detach().cpu().numpy()

        n_steps, n_envs = acts.shape[:2]
        flat_obs = obs.reshape(n_steps * n_envs, *obs.shape[2:])
        flat_acts = acts.reshape(n_steps * n_envs).astype(np.int64)
        if flat_acts.ndim > 1:
            flat_acts = flat_acts.squeeze(-1)

        bonus_flat = np.empty((flat_obs.shape[0],), dtype=np.float32)
        for i in range(0, flat_obs.shape[0], self.batch_size):
            sl = slice(i, min(i + self.batch_size, flat_obs.shape[0]))
            q = self.pool.probs(flat_obs[sl], sample_size=self.sample_size, rng=self._rng)
            pa = q[np.arange(sl.stop - sl.start), flat_acts[sl]]
            bonus_flat[sl] = -np.log(np.clip(pa, self.eps, 1.0))

        bonus = bonus_flat.reshape(n_steps, n_envs)
        buf.rewards += self.coef * bonus.astype(buf.rewards.dtype, copy=False)

        print(
            f"[MEP-Rollout] mean={bonus.mean():.4f} "
            f"min={bonus.min():.4f} max={bonus.max():.4f}"
        )


# =========================
# Minimal PPO wrapper (optional)
# =========================
# class PPOWithMEP(PPO):
#     """
#     Thin convenience wrapper: attaches MEPBonusCallback automatically
#     if provided a pool and mep_coef. Otherwise, behaves like PPO.
#     """
#     def __init__(
#         self,
#         *args,
#         pool: Optional["FrozenPopulationPool"] = None,
#         mep_coef: float = 0.0,
#         mep_eps: float = 1e-8,
#         **kwargs,
#     ):
#         super().__init__(*args, **kwargs)
#         self._mep_cb = None
#         if pool is not None and mep_coef > 0:
#             self._mep_cb = MEPBonusCallback(pool, coef=mep_coef, eps=mep_eps)

#     # Correct: return a list from a METHOD, not assign a list
#     def _excluded_save_params(self):
#         try:
#             parent = super()._excluded_save_params()  # SB3 BaseAlgorithm defines this
#         except Exception:
#             parent = []
#         return list(parent) + ["_mep_cb"]

#     def learn(self, total_timesteps: int, callback: Optional[BaseCallback] = None, *args, **kwargs):
#         if self._mep_cb is not None:
#             if callback is None:
#                 callback = self._mep_cb
#             else:
#                 # Properly chain callbacks so SB3 passes locals() to both
#                 callback = CallbackList([callback, self._mep_cb])
#         return super().learn(total_timesteps=total_timesteps, callback=callback, *args, **kwargs)
class PPOWithMEP(PPO):
    def __init__(
        self,
        *args,
        pool=None,
        mep_coef=0.0,
        mep_eps=1e-8,
        mep_batch_size=8192,
        mep_sample_size=16,
        mep_seed=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._mep_cb = None
        if pool is not None and mep_coef > 0:
            self._mep_cb = RolloutMEPBonusCallback(
                pool=pool,
                coef=mep_coef,
                eps=mep_eps,
                batch_size=mep_batch_size,
                sample_size=mep_sample_size,
                seed=mep_seed,
            )

    def _excluded_save_params(self):
        parent = super()._excluded_save_params()
        return list(parent) + ["_mep_cb"]

    def learn(self, total_timesteps: int, callback: Optional[BaseCallback] = None, *args, **kwargs):
        if self._mep_cb is not None:
            if callback is None:
                callback = self._mep_cb
            elif isinstance(callback, CallbackList):
                callback.callbacks.append(self._mep_cb)
            elif isinstance(callback, (list, tuple)):
                callback = CallbackList([*callback, self._mep_cb])
            else:
                callback = CallbackList([callback, self._mep_cb])
        return super().learn(total_timesteps=total_timesteps, callback=callback, *args, **kwargs)


