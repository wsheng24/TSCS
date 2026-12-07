# minimal_sp_sb3/partner_policy.py
from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import torch
from stable_baselines3 import PPO
import torch.nn.functional as F

# ---- simple partner interface ----
class Partner:
    def act(self, mask: Optional[np.ndarray], rng: np.random.Generator) -> int:
        raise NotImplementedError
    
    def act_batch(self, masks: Optional[np.ndarray], rng: np.random.Generator, obs_batch: Optional[np.ndarray] = None) -> np.ndarray:
        if obs_batch is None:
            return np.array([self.act(masks, rng, None)], dtype=np.int64)
        K = obs_batch.shape[0]
        return np.asarray(
            [self.act(None if masks is None else masks[i], rng, obs_batch[i]) for i in range(K)],
            dtype=np.int64,
        )


class RandomPartner(Partner):
    def __init__(self, num_actions: int):
        self.num_actions = int(num_actions)

    def act(self, mask: Optional[np.ndarray], rng: np.random.Generator) -> int:
        if mask is None:
            return int(rng.integers(self.num_actions))
        valid = mask.astype(np.float32)
        if valid.sum() <= 0:
            return int(rng.integers(self.num_actions))
        probs = valid / valid.sum()
        return int(rng.choice(self.num_actions, p=probs))
    

# Fixed-policy partner backed by an SB3 PPO .zip
class PolicyPartner(Partner):
    """
    Fixed SB3 policy that acts as a partner.
    - Expects MLP policy trained on (H, W, C) float32 Box inputs.
    - Action space: Discrete(6).
    """
    def __init__(self, model_path: str, device: str | torch.device = "cpu", deterministic: bool = False):
        self.model_path = model_path
        self.device = torch.device(device) if isinstance(device, str) else device
        self.deterministic = bool(deterministic)

        # Load PPO model once
        self.model: PPO = PPO.load(model_path, device=self.device)

        # Light sanity checks (best-effort; SB3 doesn't always persist full spaces)
        # We assume Discrete(6) here for Overcooked.
        if hasattr(self.model, "action_space"):
            n = getattr(self.model.action_space, "n", None)
            if n is not None and n != 6:
                raise ValueError(f"PolicyPartner expects Discrete(6) actions, got {n}")

        # Log a short note (one-time)
        # print(f"[PolicyPartner] Loaded {model_path} (device={self.device}, deterministic={self.deterministic})")

        # One-time flag to print observed input shape
        self._printed_shape = False

    def _predict_single(self, obs: np.ndarray) -> int:
        if obs.ndim != 3:
            raise ValueError(f"Expected obs shape (H,W,C); got {obs.shape}")
        obs = obs.astype(np.float32, copy=False)[None, ...]  # (1,H,W,C)
        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        if not self._printed_shape:
            # print(f"[PolicyPartner] Inference obs shape: {obs.shape[1:]}")
            self._printed_shape = True
        return int(action[0])

    def _predict_batch(self, obs_batch: np.ndarray) -> np.ndarray:
        if obs_batch.ndim != 4:
            raise ValueError(f"Expected obs_batch shape (K,H,W,C); got {obs_batch.shape}")
        obs_batch = obs_batch.astype(np.float32, copy=False)
        actions, _ = self.model.predict(obs_batch, deterministic=self.deterministic)
        if not self._printed_shape:
            # print(f"[PolicyPartner] Inference obs_batch shape: {obs_batch.shape}")
            self._printed_shape = True
        return actions.astype(np.int64, copy=False)

    def act(self, mask: Optional[np.ndarray], rng: np.random.Generator, obs: Optional[np.ndarray] = None) -> int:
        if obs is None:
            # Fallback to random if obs not provided (shouldn't happen once env is patched)
            return int(rng.integers(getattr(self.model.action_space, "n", 6)))
        # (Optional) mask handling could be added later
        return self._predict_single(obs)

    def act_batch(self, masks: Optional[np.ndarray], rng: np.random.Generator, obs_batch: Optional[np.ndarray] = None) -> np.ndarray:
        if obs_batch is None:
            # Fallback to single
            return np.array([self.act(masks, rng, None)], dtype=np.int64)
        return self._predict_batch(obs_batch)
        
            
