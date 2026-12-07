# marl_ctde_empowerment/core/rollout_buffer.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Generator, Iterable, Tuple

import torch


@dataclass(frozen=True)
class BufferSpec:
    n_steps: int
    n_envs: int
    num_players: int
    obs_shape: Tuple[int, int, int]   # (W, H, C)
    action_dim: int = 6
    device: torch.device | str = "cpu"


class CTDERolloutBuffer:
    """
    Rollout storage for CTDE with a centralized critic and 3 decentralized actors.
    Stores per-agent trajectories needed by PPO (obs, act, logp), and shared
    team signals for the centralized critic (reward, done, value, adv, ret).

    Shapes:
      T = n_steps, E = n_envs, P = num_players, O = (W,H,C)
      obs       : (T, E, P, *O)
      actions   : (T, E, P)         int64
      logp      : (T, E, P)         float32

      rewards   : (T, E)            float32   # team reward
      dones     : (T, E)            bool
      values    : (T, E)            float32   # centralized critic V(s_t)

      advantages: (T, E)            float32   # joint advantages (broadcast to actors)
      returns   : (T, E)            float32   # joint discounted returns
    """

    def __init__(self, spec: BufferSpec):
        self.spec = spec
        T, E, P = spec.n_steps, spec.n_envs, spec.num_players
        W, H, C = spec.obs_shape
        dev = torch.device(spec.device)

        # Per-agent
        self.obs      = torch.empty((T, E, P, W, H, C), dtype=torch.float32, device=dev)
        self.actions  = torch.empty((T, E, P), dtype=torch.int64, device=dev)
        self.logp     = torch.empty((T, E, P), dtype=torch.float32, device=dev)

        # Shared (team)
        self.rewards  = torch.empty((T, E), dtype=torch.float32, device=dev)
        self.dones    = torch.empty((T, E), dtype=torch.bool, device=dev)
        self.values   = torch.empty((T, E), dtype=torch.float32, device=dev)

        # Computed after rollout
        self.advantages = torch.empty((T, E), dtype=torch.float32, device=dev)
        self.returns    = torch.empty((T, E), dtype=torch.float32, device=dev)

        self._t = 0  # write head

    # -----------------------
    # Write API (called by Runner)
    # -----------------------
    @torch.no_grad()
    def add_step(
        self,
        *,
        t: int,
        obs_tensor: torch.Tensor,      # (E, P, W, H, C)
        actions: torch.Tensor,         # (E, P)
        logp: torch.Tensor,            # (E, P)
        reward_team: torch.Tensor,     # (E,)
        done: torch.Tensor,            # (E,)
        value_joint: torch.Tensor,     # (E,)
    ) -> None:
        """Write one timestep worth of samples."""
        assert t == self._t, f"Non-sequential write: expected t={self._t}, got {t}"
        E, P, W, H, C = obs_tensor.shape
        assert (E, P, W, H, C) == (self.spec.n_envs, self.spec.num_players, *self.spec.obs_shape), \
            f"obs shape mismatch: {(E,P,W,H,C)} vs {(self.spec.n_envs, self.spec.num_players, *self.spec.obs_shape)}"

        self.obs[t].copy_(obs_tensor)
        self.actions[t].copy_(actions)
        self.logp[t].copy_(logp)

        self.rewards[t].copy_(reward_team)
        self.dones[t].copy_(done.to(torch.bool))
        self.values[t].copy_(value_joint)

        self._t += 1

    @torch.no_grad()
    def full(self) -> bool:
        return self._t >= self.spec.n_steps

    # -----------------------
    # Post-processing (GAE)
    # -----------------------
    @torch.no_grad()
    def compute_gae(
        self,
        *,
        last_values: torch.Tensor,   # (E,) V(s_{T})
        gamma: float,
        lam: float,
    ) -> None:
        """
        Standard (vectorized) GAE over joint values/rewards with episode truncation at dones.
        """
        assert self.full(), "Buffer not full before computing GAE."
        T, E = self.spec.n_steps, self.spec.n_envs
        assert last_values.shape == (E,), f"last_values must be (n_envs,), got {tuple(last_values.shape)}"

        adv_next = torch.zeros((E,), dtype=torch.float32, device=self.values.device)
        for t in reversed(range(T)):
            nonterminal = (~self.dones[t]).float()  # 1 if not done at t, else 0
            v = self.values[t]
            v_next = torch.where(self.dones[t], torch.zeros_like(v), self.values[t + 1] if t + 1 < T else last_values)

            delta = self.rewards[t] + gamma * v_next - v
            adv = delta + gamma * lam * nonterminal * adv_next
            self.advantages[t].copy_(adv)
            adv_next = adv

        self.returns.copy_(self.advantages + self.values)

        # Normalize advantages globally (optional but standard for PPO)
        flat_adv = self.advantages.view(-1)
        mean, std = flat_adv.mean(), flat_adv.std().clamp_min(1e-6)
        self.advantages.sub_(mean).div_(std)

    # -----------------------
    # Minibatch iterators
    # -----------------------
    def _flatten_actor(self) -> Tuple[torch.Tensor, ...]:
        """
        Flatten per-agent arrays to (T*E*P, ...)
        """
        T, E, P = self.spec.n_steps, self.spec.n_envs, self.spec.num_players
        obs = self.obs.view(T * E * P, *self.spec.obs_shape)
        acts = self.actions.view(T * E * P)
        logp = self.logp.view(T * E * P)

        # Broadcast joint advantages/returns to per-agent
        adv = self.advantages.view(T * E)
        ret = self.returns.view(T * E)
        adv = adv.unsqueeze(1).expand(T * E, P).reshape(T * E * P)
        ret = ret.unsqueeze(1).expand(T * E, P).reshape(T * E * P)
        return obs, acts, logp, adv, ret

    def _flatten_critic(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Flatten joint arrays to (T*E, ...)
        """
        T, E = self.spec.n_steps, self.spec.n_envs
        returns = self.returns.view(T * E)
        values  = self.values.view(T * E)
        return returns, values

    @torch.no_grad()
    def iter_actor_minibatches(
        self, batch_size: int, *, shuffle: bool = True
    ) -> Generator[Dict[str, torch.Tensor], None, None]:
        """
        Yields dicts with:
          obs: (B, W,H,C)
          actions: (B,)
          logp: (B,)
          advantages: (B,)
          returns: (B,)
        """
        obs, acts, logp, adv, ret = self._flatten_actor()
        N = obs.shape[0]
        idx = torch.randperm(N, device=obs.device) if shuffle else torch.arange(N, device=obs.device)
        for start in range(0, N, batch_size):
            take = idx[start:start + batch_size]
            yield {
                "obs": obs[take],
                "actions": acts[take],
                "logp": logp[take],
                "advantages": adv[take],
                "returns": ret[take],   # not strictly needed by the actor loss, but handy for logging
            }

    @torch.no_grad()
    def iter_critic_minibatches(
        self, batch_size: int, *, shuffle: bool = True
    ) -> Generator[Dict[str, torch.Tensor], None, None]:
        """
        Yields dicts with:
          returns: (B,)
          values_old: (B,)
        """
        ret, val = self._flatten_critic()
        N = ret.shape[0]
        idx = torch.randperm(N, device=ret.device) if shuffle else torch.arange(N, device=ret.device)
        for start in range(0, N, batch_size):
            take = idx[start:start + batch_size]
            yield {
                "returns": ret[take],
                "values_old": val[take],
            }

    # -----------------------
    # Utilities
    # -----------------------
    def reset(self) -> None:
        self._t = 0

    def sizes(self) -> Dict[str, int]:
        T, E, P = self.spec.n_steps, self.spec.n_envs, self.spec.num_players
        return {
            "actor_samples": T * E * P,
            "critic_samples": T * E,
        }
