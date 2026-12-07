from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ctde.core.nets import ObsEncoder, orthogonal_


class PlainActor(nn.Module):
    """
    Plain decentralized actor for one target slot.
    The latent argument is accepted for compatibility with the existing PPO updater.
    """

    def __init__(
        self,
        obs_shape: Tuple[int, int, int],
        *,
        action_dim: int = 6,
        embed_dim: int = 256,
    ) -> None:
        super().__init__()
        self.encoder = ObsEncoder(obs_shape, out_dim=embed_dim)
        self.policy = nn.Linear(embed_dim, action_dim)
        self.apply(orthogonal_)
        nn.init.orthogonal_(self.policy.weight, gain=0.01)
        nn.init.zeros_(self.policy.bias)

    def forward(self, obs: torch.Tensor, latent: torch.Tensor | None = None) -> torch.Tensor:
        del latent
        return self.policy(self.encoder(obs))

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        latent: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.forward(obs, latent)
        if deterministic:
            action = torch.argmax(logits, dim=-1)
            logp = F.log_softmax(logits, dim=-1).gather(1, action.unsqueeze(-1)).squeeze(-1)
            return action.to(torch.int64), logp
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        logp = dist.log_prob(action)
        return action.to(torch.int64), logp
