from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal

from ctde.core.nets import ObsEncoder, orthogonal_


def _flatten_time_batch(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.shape[0] * x.shape[1], *x.shape[2:])


@dataclass(frozen=True)
class VAEOutput:
    q_z: Normal
    z: torch.Tensor
    logits: torch.Tensor
    distribution: Categorical


class RecurrentEncoder(nn.Module):
    def __init__(
        self,
        *,
        obs_shape: tuple[int, int, int],
        action_dim: int,
        z_dim: int,
        hidden_size: int = 256,
        embed_dim: int = 256,
    ) -> None:
        super().__init__()
        self.obs_encoder = ObsEncoder(obs_shape, out_dim=embed_dim)
        self.action_dim = int(action_dim)
        self.z_dim = int(z_dim)
        self.hidden_size = int(hidden_size)

        self.action_proj = nn.Sequential(
            nn.Linear(action_dim, embed_dim),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(
            input_size=embed_dim * 2,
            hidden_size=hidden_size,
            batch_first=True,
        )
        self.mu = nn.Linear(hidden_size, z_dim)
        self.log_std = nn.Linear(hidden_size, z_dim)
        self.apply(orthogonal_)

    def forward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Normal:
        if obs.ndim != 5:
            raise ValueError(f"obs must have shape [B, L, W, H, C], got {tuple(obs.shape)}")
        if actions.ndim != 2:
            raise ValueError(f"actions must have shape [B, L], got {tuple(actions.shape)}")

        batch_size, seq_len = obs.shape[:2]
        obs_features = self.obs_encoder(_flatten_time_batch(obs)).reshape(batch_size, seq_len, -1)
        action_onehot = F.one_hot(actions.long(), num_classes=self.action_dim).to(dtype=obs_features.dtype)
        action_features = self.action_proj(action_onehot)
        seq_input = torch.cat([obs_features, action_features], dim=-1)

        if mask is not None:
            seq_input = seq_input * mask.to(seq_input.dtype).unsqueeze(-1)

        encoded, _ = self.gru(seq_input)
        final = self._last_valid_hidden(encoded, mask)
        mu = self.mu(final)
        std = F.softplus(self.log_std(final)).clamp_min(1e-4)
        return Normal(mu, std)

    @staticmethod
    def _last_valid_hidden(encoded: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if mask is None:
            return encoded[:, -1]
        lengths = mask.to(torch.long).sum(dim=1).clamp_min(1)
        batch_idx = torch.arange(encoded.shape[0], device=encoded.device)
        return encoded[batch_idx, lengths - 1]


class RecurrentDecoder(nn.Module):
    def __init__(
        self,
        *,
        obs_shape: tuple[int, int, int],
        action_dim: int,
        z_dim: int,
        hidden_size: int = 256,
        embed_dim: int = 256,
    ) -> None:
        super().__init__()
        self.obs_encoder = ObsEncoder(obs_shape, out_dim=embed_dim)
        self.action_dim = int(action_dim)
        self.z_dim = int(z_dim)
        self.hidden_size = int(hidden_size)

        self.z_proj = nn.Sequential(
            nn.Linear(z_dim, embed_dim),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(
            input_size=embed_dim * 2,
            hidden_size=hidden_size,
            batch_first=True,
        )
        self.policy = nn.Linear(hidden_size, action_dim)
        self.apply(orthogonal_)
        nn.init.orthogonal_(self.policy.weight, gain=0.01)
        nn.init.zeros_(self.policy.bias)

    @property
    def default_hidden_state(self) -> torch.Tensor:
        return torch.zeros(1, 1, self.hidden_size)

    def forward(
        self,
        obs: torch.Tensor,
        z: torch.Tensor,
        hidden_state: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if obs.ndim != 5:
            raise ValueError(f"obs must have shape [B, L, W, H, C], got {tuple(obs.shape)}")
        if z.ndim != 2:
            raise ValueError(f"z must have shape [B, Z], got {tuple(z.shape)}")

        batch_size, seq_len = obs.shape[:2]
        obs_features = self.obs_encoder(_flatten_time_batch(obs)).reshape(batch_size, seq_len, -1)
        z_features = self.z_proj(z).unsqueeze(1).expand(-1, seq_len, -1)
        seq_input = torch.cat([obs_features, z_features], dim=-1)
        decoded, next_hidden = self.gru(seq_input, hidden_state)
        logits = self.policy(decoded)
        return logits, next_hidden

    def step(
        self,
        obs: torch.Tensor,
        z: torch.Tensor,
        hidden_state: Optional[torch.Tensor] = None,
    ) -> tuple[Categorical, torch.Tensor]:
        if obs.ndim != 4:
            raise ValueError(f"obs must have shape [B, W, H, C], got {tuple(obs.shape)}")
        logits, next_hidden = self.forward(obs.unsqueeze(1), z, hidden_state)
        return Categorical(logits=logits[:, 0]), next_hidden


class GammaVAE(nn.Module):
    def __init__(
        self,
        *,
        obs_shape: tuple[int, int, int],
        action_dim: int,
        z_dim: int = 16,
        hidden_size: int = 256,
        embed_dim: int = 256,
    ) -> None:
        super().__init__()
        self.obs_shape = tuple(obs_shape)
        self.action_dim = int(action_dim)
        self.z_dim = int(z_dim)
        self.hidden_size = int(hidden_size)
        self.embed_dim = int(embed_dim)
        self.encoder = RecurrentEncoder(
            obs_shape=self.obs_shape,
            action_dim=self.action_dim,
            z_dim=self.z_dim,
            hidden_size=self.hidden_size,
            embed_dim=self.embed_dim,
        )
        self.decoder = RecurrentDecoder(
            obs_shape=self.obs_shape,
            action_dim=self.action_dim,
            z_dim=self.z_dim,
            hidden_size=self.hidden_size,
            embed_dim=self.embed_dim,
        )

    def encode(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Normal:
        return self.encoder(obs, actions, mask=mask)

    def decode(
        self,
        obs: torch.Tensor,
        z: torch.Tensor,
        hidden_state: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.decoder(obs, z, hidden_state=hidden_state)

    def forward(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> VAEOutput:
        q_z = self.encode(obs, actions, mask=mask)
        z = q_z.rsample()
        logits, _ = self.decode(obs, z)
        return VAEOutput(
            q_z=q_z,
            z=z,
            logits=logits,
            distribution=Categorical(logits=logits),
        )

    @torch.no_grad()
    def sample_actions(
        self,
        obs: torch.Tensor,
        z: torch.Tensor,
        hidden_state: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, next_hidden = self.decoder.step(obs, z, hidden_state)
        if deterministic:
            actions = torch.argmax(dist.logits, dim=-1)
        else:
            actions = dist.sample()
        logp = dist.log_prob(actions)
        return actions.to(torch.int64), logp, next_hidden
