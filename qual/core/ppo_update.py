from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn, optim

from ctde.core.nets import CentralCritic

from .latent_policy import LatentConditionedActor
from .rollout import AdaptationRolloutBuffer


@dataclass
class TargetPPOStats:
    actor_loss: float
    policy_loss: float
    entropy: float
    kl: float
    critic_loss: float


class TargetAgentPPO:
    def __init__(
        self,
        *,
        actor: LatentConditionedActor,
        critic: CentralCritic,
        ppo_cfg,
        target_agent_idx: int,
        device: torch.device | str = "cuda",
    ) -> None:
        self.actor = actor
        self.critic = critic
        self.target_agent_idx = target_agent_idx
        self.device = torch.device(device)

        self.opt_actor = optim.Adam(self.actor.parameters(), lr=ppo_cfg.learning_rate)
        self.opt_critic = optim.Adam(self.critic.parameters(), lr=ppo_cfg.learning_rate)

        self.clip_range = ppo_cfg.clip_range
        self.ent_coef = ppo_cfg.ent_coef
        self.max_grad_norm = ppo_cfg.max_grad_norm
        self.n_epochs = ppo_cfg.n_epochs
        self.batch_size = ppo_cfg.batch_size
        self.target_kl = ppo_cfg.target_kl

    def update(self, buffer: AdaptationRolloutBuffer) -> TargetPPOStats:
        policy_loss = 0.0
        entropy = 0.0
        kl = 0.0
        actor_loss = 0.0
        critic_loss = 0.0

        for _ in range(self.n_epochs):
            critic_loss = self._update_critic(buffer)
            policy_loss, entropy, kl, actor_loss = self._update_actor(buffer)

        return TargetPPOStats(
            actor_loss=float(actor_loss),
            policy_loss=float(policy_loss),
            entropy=float(entropy),
            kl=float(kl),
            critic_loss=float(critic_loss),
        )

    def _update_actor(self, buffer: AdaptationRolloutBuffer) -> tuple[float, float, float, float]:
        T, E = buffer.n_steps, buffer.n_envs
        obs = buffer.obs[:, :, self.target_agent_idx].reshape(T * E, *buffer.obs_shape)
        latent = buffer.target_latent.reshape(T * E, buffer.latent_dim)
        actions = buffer.actions[:, :, self.target_agent_idx].reshape(T * E)
        logp_old = buffer.logp[:, :, self.target_agent_idx].reshape(T * E)
        adv = buffer.advantages.reshape(T * E)

        idx = torch.randperm(T * E, device=self.device)
        total_policy_loss = 0.0
        total_entropy = 0.0
        total_kl = 0.0
        total_actor_loss = 0.0
        steps = 0

        for start in range(0, T * E, self.batch_size):
            take = idx[start:start + self.batch_size]
            batch_obs = obs[take]
            batch_latent = latent[take]
            batch_act = actions[take]
            batch_logp_old = logp_old[take]
            batch_adv = adv[take]

            logits = self.actor(batch_obs, batch_latent)
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(batch_act)
            ent = dist.entropy().mean()

            with torch.no_grad():
                approx_kl = (batch_logp_old - logp).mean()

            ratio = torch.exp(logp - batch_logp_old)
            unclipped = ratio * batch_adv
            clipped = torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range) * batch_adv
            pol_loss = -torch.mean(torch.min(unclipped, clipped))
            loss = pol_loss - self.ent_coef * ent

            self.opt_actor.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            self.opt_actor.step()

            total_policy_loss += float(pol_loss.item())
            total_entropy += float(ent.item())
            total_kl += float(approx_kl.item())
            total_actor_loss += float(loss.item())
            steps += 1
            if float(approx_kl.item()) > 1.5 * self.target_kl:
                break

        steps = max(1, steps)
        return (
            total_policy_loss / steps,
            total_entropy / steps,
            total_kl / steps,
            total_actor_loss / steps,
        )

    def _update_critic(self, buffer: AdaptationRolloutBuffer) -> float:
        T, E, P = buffer.n_steps, buffer.n_envs, buffer.num_players
        N = T * E
        obs_list = [buffer.obs[:, :, i].reshape(N, *buffer.obs_shape) for i in range(P)]
        returns = buffer.returns.reshape(N)

        idx = torch.randperm(N, device=self.device)
        total_loss = 0.0
        steps = 0
        for start in range(0, N, self.batch_size):
            take = idx[start:start + self.batch_size]
            batch_obs = [oi[take] for oi in obs_list]
            target = returns[take].unsqueeze(-1)
            values = self.critic(batch_obs)
            loss = F.mse_loss(values, target)

            self.opt_critic.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.opt_critic.step()

            total_loss += float(loss.item())
            steps += 1
        return total_loss / max(1, steps)
