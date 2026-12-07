from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ctde.core.nets import ObsEncoder, orthogonal_


class LatentConditionedActor(nn.Module):
    """
    Reuses the existing obs encoder path and adds a small latent adapter for c_t.
    Fusion is additive in the shared actor feature space to keep the architecture close
    to the original actor while always conditioning on the transformer latent.
    """

    def __init__(
        self,
        obs_shape: Tuple[int, int, int],
        *,
        latent_dim: int,
        action_dim: int = 6,
        embed_dim: int = 256,
    ) -> None:
        super().__init__()
        self.encoder = ObsEncoder(obs_shape, out_dim=embed_dim)
        self.latent_adapter = nn.Sequential(
            nn.Linear(latent_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(inplace=True),
        )
        self.policy = nn.Linear(embed_dim, action_dim)
        self.apply(orthogonal_)
        nn.init.orthogonal_(self.policy.weight, gain=0.01)
        nn.init.zeros_(self.policy.bias)

    def fused_features(self, obs: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        obs_feat = self.encoder(obs)
        latent_feat = self.latent_adapter(latent.float())
        return obs_feat + latent_feat

    def forward(self, obs: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        features = self.fused_features(obs, latent)
        return self.policy(features)

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        latent: torch.Tensor,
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
