# marl_ctde_empowerment/core/nets.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# Small helpers
# -------------------------
def orthogonal_(m: nn.Module, gain: float = 1.0) -> None:
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(m.weight, gain)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


# -------------------------
# Encoders
# -------------------------
class ObsEncoder(nn.Module):
    """
    CNN encoder for (B, W, H, C) observations from OvercookedMadrona.
    Produces a compact embedding used by Actor and CentralCritic.
    """
    def __init__(self, obs_shape: Tuple[int, int, int], out_dim: int = 256):
        super().__init__()
        w, h, c = obs_shape
        self.cnn = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # /2
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # /4
            nn.ReLU(inplace=True),
        )
        # compute conv output size
        dummy = torch.zeros(1, c, h, w)
        with torch.no_grad():
            conv_out = self.cnn(dummy).view(1, -1).size(1)
        self.proj = nn.Sequential(
            nn.Linear(conv_out, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, out_dim),
            nn.ReLU(inplace=True),
        )
        self.apply(lambda m: orthogonal_(m, gain=nn.init.calculate_gain("relu")))

    def forward(self, obs_whc: torch.Tensor) -> torch.Tensor:
        """
        obs_whc: (B, W, H, C) float/bool -> converted to float32 in [0,1]
        returns: (B, D)
        """
        x = obs_whc.float()
        # channels-last -> channels-first
        # input (B,W,H,C) -> (B,C,H,W)
        x = x.permute(0, 3, 2, 1).contiguous()
        x = self.cnn(x)
        x = x.flatten(1)
        x = self.proj(x)
        return x


# -------------------------
# Policy / Value heads
# -------------------------
class Actor(nn.Module):
    """
    Decentralized actor for a single agent.
    forward(obs) -> logits for Discrete(6)
    """
    def __init__(self, obs_shape: Tuple[int, int, int], action_dim: int = 6, embed_dim: int = 256):
        super().__init__()
        self.encoder = ObsEncoder(obs_shape, out_dim=embed_dim)
        self.policy = nn.Linear(embed_dim, action_dim)
        self.apply(orthogonal_)
        # Slightly smaller init on final linear to stabilize early logits
        nn.init.orthogonal_(self.policy.weight, gain=0.01)
        nn.init.zeros_(self.policy.bias)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convenience method:
        returns (action_int64, log_prob) with shape (B,)
        """
        logits = self.forward(obs)
        if deterministic:
            action = torch.argmax(logits, dim=-1)
            # log prob of the chosen action under a one-hot (approx) – used rarely
            logp = F.log_softmax(logits, dim=-1).gather(1, action.unsqueeze(-1)).squeeze(-1)
            return action.to(torch.int64), logp
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        logp = dist.log_prob(action)
        return action.to(torch.int64), logp

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        obs: (B, W, H, C)
        return: logits (B, action_dim)
        """
        emb = self.encoder(obs)
        logits = self.policy(emb)
        return logits


class CentralCritic(nn.Module):
    """
    Centralized critic over the joint observation of all agents.
    Accepts either a list of agent-local observations (length==num_players)
    or a pre-concatenated tensor along feature dimension.

    forward(obs_list) where
      - obs_list: Sequence[Tensor], each (B, W, H, C)
    returns:
      - values: (B, 1)
    """
    def __init__(self, obs_shape: Tuple[int, int, int], num_players: int = 3, embed_dim: int = 256):
        super().__init__()
        self.num_players = num_players
        # Shared encoder across agents (weight sharing helps sample efficiency)
        self.shared_encoder = ObsEncoder(obs_shape, out_dim=embed_dim)
        self.value_head = nn.Sequential(
            nn.Linear(embed_dim * num_players, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1),
        )
        self.apply(orthogonal_)
        nn.init.orthogonal_(self.value_head[-1].weight, gain=1.0)
        nn.init.zeros_(self.value_head[-1].bias)

    def forward(self, obs_list: Sequence[torch.Tensor]) -> torch.Tensor:
        assert len(obs_list) == self.num_players, f"Expected {self.num_players} obs tensors"
        embs: List[torch.Tensor] = [self.shared_encoder(obs) for obs in obs_list]
        joint = torch.cat(embs, dim=-1)  # (B, embed_dim * num_players)
        v = self.value_head(joint)
        return v


# -------------------------
# Factory
# -------------------------
@dataclass
class Networks:
    actors: Tuple[Actor, ...]
    critic: CentralCritic

    def to(self, device: torch.device | str) -> "Networks":
        for a in self.actors:
            a.to(device)
        self.critic.to(device)
        return self


def build_default_networks(
    obs_shape: Tuple[int, int, int],
    action_dim: int = 6,
    num_players: int = 3,
    embed_dim: int = 256,
    device: torch.device | str = "cpu",
) -> Networks:
    """
    Construct three decentralized actors and one centralized critic.
    """
    actors = tuple(
        Actor(obs_shape, action_dim=action_dim, embed_dim=embed_dim) for _ in range(num_players)
    )
    critic = CentralCritic(obs_shape, num_players=num_players, embed_dim=embed_dim)
    nets = Networks(actors=actors, critic=critic).to(device)
    return nets
