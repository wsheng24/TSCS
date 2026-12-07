# marl_ctde_empowerment/core/rollout_buffer_per_agent.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Generator, Tuple

import torch

from .rollout_buffer import BufferSpec, CTDERolloutBuffer


@dataclass(frozen=True)
class PerAgentBufferSpec:
    n_steps: int
    n_envs: int
    num_players: int
    obs_shape: Tuple[int, int, int]   # (W, H, C)
    action_dim: int = 6
    device: torch.device | str = "cpu"


class PerAgentRolloutBuffer:
    """
    Per-agent rollout storage built *after* a team rollout.
    Intended for offline EITI/EDTI where each agent gets its own shaped reward.

    Shapes:
      T = n_steps, E = n_envs, P = num_players, O=(W,H,C)

      Copied from team buffer:
        obs        : (T, E, P, *O)
        actions    : (T, E, P)            int64
        logp       : (T, E, P)            float32
        dones      : (T, E)               bool
        values     : (T, E)               float32   # centralized critic V(s_t)

      New (per-agent):
        rewards_i  : (T, E, P)            float32   # extrinsic (broadcast) + per-agent intrinsic
        advantages_i:(T, E, P)            float32
        returns_i  : (T, E, P)            float32

      Team-reduced (for critic):
        rewards_team_mean : (T, E)
        advantages_team   : (T, E)
        returns_team      : (T, E)
    """

    def __init__(self, spec: PerAgentBufferSpec):
        self.spec = spec
        T, E, P = spec.n_steps, spec.n_envs, spec.num_players
        W, H, C = spec.obs_shape
        dev = torch.device(spec.device)

        # From team buffer (cloned in from_team_buffer)
        self.obs     = torch.empty((T, E, P, W, H, C), dtype=torch.float32, device=dev)
        self.actions = torch.empty((T, E, P), dtype=torch.int64, device=dev)
        self.logp    = torch.empty((T, E, P), dtype=torch.float32, device=dev)
        self.dones   = torch.empty((T, E), dtype=torch.bool, device=dev)
        self.values  = torch.empty((T, E), dtype=torch.float32, device=dev)  # centralized V(s_t)

        # Per-agent rewards/GAE
        self.rewards_i    = torch.zeros((T, E, P), dtype=torch.float32, device=dev)
        self.advantages_i = torch.empty((T, E, P), dtype=torch.float32, device=dev)
        self.returns_i    = torch.empty((T, E, P), dtype=torch.float32, device=dev)

        # Team-reduced (mean over agents) for critic training
        self.rewards_team_mean = torch.empty((T, E), dtype=torch.float32, device=dev)
        self.advantages_team   = torch.empty((T, E), dtype=torch.float32, device=dev)
        self.returns_team      = torch.empty((T, E), dtype=torch.float32, device=dev)

    # ---------------------------------------------------------------------
    # Construction: clone from an existing team buffer and seed extrinsic
    # ---------------------------------------------------------------------
    @classmethod
    @torch.no_grad()
    def from_team_buffer(cls, team_buf: CTDERolloutBuffer) -> "PerAgentRolloutBuffer":
        spec = PerAgentBufferSpec(
            n_steps=team_buf.spec.n_steps,
            n_envs=team_buf.spec.n_envs,
            num_players=team_buf.spec.num_players,
            obs_shape=team_buf.spec.obs_shape,
            action_dim=team_buf.spec.action_dim,
            device=team_buf.obs.device,
        )
        buf = cls(spec)

        # Copy shared tensors
        buf.obs.copy_(team_buf.obs)
        buf.actions.copy_(team_buf.actions)
        buf.logp.copy_(team_buf.logp)
        buf.dones.copy_(team_buf.dones)
        buf.values.copy_(team_buf.values)

        # Initialize per-agent rewards from *team extrinsic*, broadcast to P
        # rewards_team: (T, E) -> (T, E, P)
        rewards_team = team_buf.rewards
        buf.rewards_i.copy_(rewards_team.unsqueeze(-1).expand(-1, -1, spec.num_players))
        # Initialize team mean to the extrinsic for now
        buf.rewards_team_mean.copy_(rewards_team)

        return buf

    # ---------------------------------------------------------------------
    # Per-agent intrinsic shaping API
    # ---------------------------------------------------------------------
    @torch.no_grad()
    def add_intrinsic_per_agent(self, t: int, delta_ep: torch.Tensor) -> None:
        """
        Add per-agent intrinsic at time t.
        delta_ep: (E, P) float32
        """
        assert 0 <= t < self.spec.n_steps, f"t={t} out of range"
        assert delta_ep.shape == (self.spec.n_envs, self.spec.num_players), \
            f"delta_ep shape {tuple(delta_ep.shape)} != {(self.spec.n_envs, self.spec.num_players)}"
        self.rewards_i[t].add_(delta_ep)

    @torch.no_grad()
    def finalize_team_from_per_agent(self, reduction: str = "mean") -> torch.Tensor:
        """
        Reduce per-agent rewards into team rewards for the critic (default: mean over agents).
        Returns the (T,E) reduced team reward.
        """
        if reduction == "mean":
            team = self.rewards_i.mean(dim=2)  # (T,E)
        elif reduction == "sum":
            team = self.rewards_i.sum(dim=2)
        else:
            raise ValueError(f"Unsupported reduction: {reduction}")
        self.rewards_team_mean.copy_(team)
        return team

    # ---------------------------------------------------------------------
    # GAE for actors (per-agent) and critic (team-reduced)
    # ---------------------------------------------------------------------
    @torch.no_grad()
    def compute_gae_per_agent(self, *, last_values: torch.Tensor, gamma: float, lam: float) -> None:
        """
        Compute per-agent GAE using the centralized critic V(s) as baseline.
        last_values: (E,) = V(s_T)
        """
        T, E, P = self.spec.n_steps, self.spec.n_envs, self.spec.num_players
        assert last_values.shape == (E,), f"last_values must be (E,), got {tuple(last_values.shape)}"

        # Per-agent advantages
        adv_next = torch.zeros((E, P), dtype=torch.float32, device=self.values.device)
        for t in reversed(range(T)):
            nonterminal = (~self.dones[t]).float().unsqueeze(-1)  # (E,1)
            v = self.values[t].unsqueeze(-1)                      # (E,1)
            v_next = torch.where(
                self.dones[t].unsqueeze(-1),
                torch.zeros_like(v),
                (self.values[t + 1].unsqueeze(-1) if t + 1 < T else last_values.unsqueeze(-1)),
            )  # (E,1)

            r_i = self.rewards_i[t]                               # (E,P)
            delta = r_i + gamma * v_next - v                      # (E,P)
            adv = delta + gamma * lam * nonterminal * adv_next    # (E,P)
            self.advantages_i[t].copy_(adv)
            adv_next = adv

        self.returns_i.copy_(self.advantages_i + self.values.unsqueeze(-1))  # (T,E,P)

        # Normalize advantages per-actor globally (standard PPO)
        flat = self.advantages_i.view(T * E, P)  # normalize across T*E for each actor
        mean = flat.mean(dim=0, keepdim=True)    # (1,P)
        std = flat.std(dim=0, keepdim=True).clamp_min(1e-6)
        self.advantages_i.sub_(mean.view(1, 1, P)).div_(std.view(1, 1, P))

    @torch.no_grad()
    def compute_gae_team(self, *, last_values: torch.Tensor, gamma: float, lam: float) -> None:
        """
        Compute team GAE on the reduced team reward (mean over agents).
        Populates advantages_team and returns_team.
        """
        T, E = self.spec.n_steps, self.spec.n_envs
        assert last_values.shape == (E,), f"last_values must be (E,), got {tuple(last_values.shape)}"

        adv_next = torch.zeros((E,), dtype=torch.float32, device=self.values.device)
        for t in reversed(range(T)):
            nonterminal = (~self.dones[t]).float()  # (E,)
            v = self.values[t]                      # (E,)
            v_next = torch.where(
                self.dones[t],
                torch.zeros_like(v),
                self.values[t + 1] if t + 1 < T else last_values,
            )
            r_team = self.rewards_team_mean[t]      # (E,)
            delta = r_team + gamma * v_next - v
            adv = delta + gamma * lam * nonterminal * adv_next
            self.advantages_team[t].copy_(adv)
            adv_next = adv

        self.returns_team.copy_(self.advantages_team + self.values)

        # Normalize team advantages globally
        flat_adv = self.advantages_team.view(-1)
        mean, std = flat_adv.mean(), flat_adv.std().clamp_min(1e-6)
        self.advantages_team.sub_(mean).div_(std)

    # ---------------------------------------------------------------------
    # Minibatch iterators (per-actor and critic)
    # ---------------------------------------------------------------------
    @torch.no_grad()
    def iter_actor_minibatches_i(
        self, actor_idx: int, batch_size: int, *, shuffle: bool = True
    ) -> Generator[Dict[str, torch.Tensor], None, None]:
        """
        Per-actor minibatches for PPO.
        Yields dicts with:
          obs: (B, W,H,C)
          actions: (B,)
          logp: (B,)
          advantages: (B,)
          returns: (B,)
        """
        T, E, P = self.spec.n_steps, self.spec.n_envs, self.spec.num_players
        assert 0 <= actor_idx < P

        obs   = self.obs[:, :, actor_idx].reshape(T * E, *self.spec.obs_shape)  # (N,*O)
        acts  = self.actions[:, :, actor_idx].reshape(T * E)                    # (N,)
        logp  = self.logp[:, :, actor_idx].reshape(T * E)                       # (N,)
        adv   = self.advantages_i[:, :, actor_idx].reshape(T * E)               # (N,)
        ret   = self.returns_i[:, :, actor_idx].reshape(T * E)                  # (N,)

        N = obs.shape[0]
        idx = torch.randperm(N, device=obs.device) if shuffle else torch.arange(N, device=obs.device)
        for start in range(0, N, batch_size):
            take = idx[start:start + batch_size]
            yield {
                "obs":        obs[take],
                "actions":    acts[take],
                "logp":       logp[take],
                "advantages": adv[take],
                "returns":    ret[take],
            }

    @torch.no_grad()
    def iter_critic_minibatches_team(
        self, batch_size: int, *, shuffle: bool = True
    ) -> Generator[Dict[str, torch.Tensor], None, None]:
        """
        Team critic minibatches (on reduced team reward).
        Yields dicts with:
          returns: (B,)
          values_old: (B,)
        """
        T, E = self.spec.n_steps, self.spec.n_envs
        ret = self.returns_team.view(T * E)
        val = self.values.view(T * E)

        N = ret.shape[0]
        idx = torch.randperm(N, device=ret.device) if shuffle else torch.arange(N, device=ret.device)
        for start in range(0, N, batch_size):
            take = idx[start:start + batch_size]
            yield {
                "returns":    ret[take],
                "values_old": val[take],
            }

    # ---------------------------------------------------------------------
    # Convenience: sizes for logging
    # ---------------------------------------------------------------------
    def sizes(self) -> Dict[str, int]:
        T, E, P = self.spec.n_steps, self.spec.n_envs, self.spec.num_players
        return {
            "actor_samples_per_agent": T * E,
            "actor_samples_total": T * E * P,
            "critic_samples": T * E,
        }
