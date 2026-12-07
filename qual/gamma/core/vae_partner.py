from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

from qual.core.paths import repo_path

from .vae_model import RecurrentDecoder


class VAEPartner:
    """
    Runtime wrapper for frozen independent-agent GAMMA generated partners.

    State is indexed by both env_id and agent_idx. For the first fixed-ego setup,
    generated_agent_indices is expected to be (0, 2), but the implementation is
    generic over non-ego generated slots.
    """

    def __init__(
        self,
        *,
        decoder_path: str | Path,
        obs_shape: tuple[int, int, int],
        action_dim: int,
        z_dim: int,
        hidden_size: int,
        generated_agent_indices: tuple[int, ...],
        n_envs: int,
        device: torch.device | str,
        embed_dim: Optional[int] = None,
    ) -> None:
        self.device = torch.device(device)
        self.obs_shape = tuple(obs_shape)
        self.action_dim = int(action_dim)
        self.z_dim = int(z_dim)
        self.hidden_size = int(hidden_size)
        self.generated_agent_indices = tuple(int(idx) for idx in generated_agent_indices)
        self.n_envs = int(n_envs)
        self.embed_dim = int(embed_dim if embed_dim is not None else hidden_size)

        self.decoder = RecurrentDecoder(
            obs_shape=self.obs_shape,
            action_dim=self.action_dim,
            z_dim=self.z_dim,
            hidden_size=self.hidden_size,
            embed_dim=self.embed_dim,
        ).to(self.device)
        self._load_decoder(decoder_path)
        self.decoder.eval()

        self.latents = torch.zeros(
            self.n_envs,
            len(self.generated_agent_indices),
            self.z_dim,
            dtype=torch.float32,
            device=self.device,
        )
        self.hidden_states = torch.zeros(
            1,
            self.n_envs,
            len(self.generated_agent_indices),
            self.hidden_size,
            dtype=torch.float32,
            device=self.device,
        )
        self.reset_all()

    def _load_decoder(self, decoder_path: str | Path) -> None:
        decoder_path = repo_path(decoder_path)
        try:
            state = torch.load(decoder_path, map_location=self.device, weights_only=True)
        except TypeError:
            state = torch.load(decoder_path, map_location=self.device)
        self.decoder.load_state_dict(state, strict=True)

    def reset_all(self) -> None:
        env_ids = torch.arange(self.n_envs, device=self.device)
        self.reset_envs(env_ids)

    @torch.no_grad()
    def reset_envs(self, env_ids: torch.Tensor | list[int] | tuple[int, ...]) -> None:
        env_tensor = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if env_tensor.numel() == 0:
            return
        self.latents[env_tensor] = torch.randn(
            env_tensor.numel(),
            len(self.generated_agent_indices),
            self.z_dim,
            dtype=torch.float32,
            device=self.device,
        )
        self.hidden_states[:, env_tensor] = 0.0

    @torch.no_grad()
    def mark_done(self, dones: torch.Tensor) -> None:
        done_envs = torch.nonzero(dones.to(self.device, dtype=torch.bool).view(-1), as_tuple=False).squeeze(-1)
        self.reset_envs(done_envs)

    @torch.no_grad()
    def act(
        self,
        obs_epwhc: torch.Tensor,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            obs_epwhc: [E, P, W, H, C] current observations.

        Returns:
            actions: [E, P] with generated slots filled and other slots set to 0.
            logp: [E, P] with generated slots filled and other slots set to 0.
        """
        if obs_epwhc.ndim != 5:
            raise ValueError(f"obs_epwhc must have shape [E, P, W, H, C], got {tuple(obs_epwhc.shape)}")
        if obs_epwhc.shape[0] != self.n_envs:
            raise ValueError(f"Expected {self.n_envs} envs, got {obs_epwhc.shape[0]}")

        obs_epwhc = obs_epwhc.to(self.device, non_blocking=True).to(torch.float32)
        actions = torch.zeros((self.n_envs, obs_epwhc.shape[1]), dtype=torch.int64, device=self.device)
        logp = torch.zeros((self.n_envs, obs_epwhc.shape[1]), dtype=torch.float32, device=self.device)

        for local_idx, agent_idx in enumerate(self.generated_agent_indices):
            obs = obs_epwhc[:, agent_idx]
            z = self.latents[:, local_idx]
            hidden = self.hidden_states[:, :, local_idx, :].contiguous()
            agent_actions, agent_logp, next_hidden = self._sample_agent_actions(
                obs=obs,
                z=z,
                hidden=hidden,
                deterministic=deterministic,
            )
            actions[:, agent_idx] = agent_actions
            logp[:, agent_idx] = agent_logp
            self.hidden_states[:, :, local_idx, :] = next_hidden

        return actions, logp

    def _sample_agent_actions(
        self,
        *,
        obs: torch.Tensor,
        z: torch.Tensor,
        hidden: torch.Tensor,
        deterministic: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, next_hidden = self.decoder.step(obs, z, hidden)
        if deterministic:
            actions = torch.argmax(dist.logits, dim=-1)
        else:
            actions = dist.sample()
        return actions.to(torch.int64), dist.log_prob(actions), next_hidden
