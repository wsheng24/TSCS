from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from envs.overcooked_env import OvercookedMadrona
from ctde.core.nets import CentralCritic
from qual.mep_br.core.policy import PlainActor

from .vae_partner import VAEPartner


@dataclass
class GammaRolloutStats:
    steps_collected: int
    mean_env_reward: float
    mean_done: float
    ep_return_mean: float
    ep_return_count: int
    partner_resets: int


class GammaRolloutBuffer:
    def __init__(
        self,
        *,
        n_steps: int,
        n_envs: int,
        num_players: int,
        obs_shape: tuple[int, int, int],
        device: torch.device | str,
    ) -> None:
        dev = torch.device(device)
        w, h, c = obs_shape
        self.n_steps = int(n_steps)
        self.n_envs = int(n_envs)
        self.num_players = int(num_players)
        self.obs_shape = tuple(obs_shape)
        self.latent_dim = 1
        self.device = dev

        self.obs = torch.empty((n_steps, n_envs, num_players, w, h, c), dtype=torch.float32, device=dev)
        self.actions = torch.empty((n_steps, n_envs, num_players), dtype=torch.int64, device=dev)
        self.logp = torch.empty((n_steps, n_envs, num_players), dtype=torch.float32, device=dev)
        self.rewards_env = torch.empty((n_steps, n_envs), dtype=torch.float32, device=dev)
        self.rewards_total = torch.empty((n_steps, n_envs), dtype=torch.float32, device=dev)
        self.dones = torch.empty((n_steps, n_envs), dtype=torch.bool, device=dev)
        self.values = torch.empty((n_steps, n_envs), dtype=torch.float32, device=dev)
        self.target_latent = torch.zeros((n_steps, n_envs, 1), dtype=torch.float32, device=dev)

        self.advantages = torch.empty((n_steps, n_envs), dtype=torch.float32, device=dev)
        self.returns = torch.empty((n_steps, n_envs), dtype=torch.float32, device=dev)

    @torch.no_grad()
    def add_step(
        self,
        *,
        t: int,
        obs_tensor: torch.Tensor,
        actions: torch.Tensor,
        logp: torch.Tensor,
        reward_env: torch.Tensor,
        reward_total: torch.Tensor,
        done: torch.Tensor,
        value_joint: torch.Tensor,
    ) -> None:
        self.obs[t].copy_(obs_tensor)
        self.actions[t].copy_(actions)
        self.logp[t].copy_(logp)
        self.rewards_env[t].copy_(reward_env)
        self.rewards_total[t].copy_(reward_total)
        self.dones[t].copy_(done)
        self.values[t].copy_(value_joint)

    @torch.no_grad()
    def compute_gae(self, *, last_values: torch.Tensor, gamma: float, lam: float) -> None:
        adv_next = torch.zeros((self.n_envs,), dtype=torch.float32, device=self.device)
        for t in reversed(range(self.n_steps)):
            nonterminal = (~self.dones[t]).float()
            v = self.values[t]
            v_next = torch.where(
                self.dones[t],
                torch.zeros_like(v),
                self.values[t + 1] if t + 1 < self.n_steps else last_values,
            )
            delta = self.rewards_total[t] + gamma * v_next - v
            adv = delta + gamma * lam * nonterminal * adv_next
            self.advantages[t].copy_(adv)
            adv_next = adv
        self.returns.copy_(self.advantages + self.values)
        flat_adv = self.advantages.view(-1)
        self.advantages.sub_(flat_adv.mean()).div_(flat_adv.std().clamp_min(1e-6))


class GammaRunner:
    def __init__(
        self,
        *,
        cfg,
        env: OvercookedMadrona,
        ego_actor: PlainActor,
        critic: CentralCritic,
        vae_partner: VAEPartner,
        device: torch.device | str = "cuda",
    ) -> None:
        self.cfg = cfg
        self.env = env
        self.ego_actor = ego_actor
        self.critic = critic
        self.vae_partner = vae_partner
        self.device = torch.device(device)
        self.obs_shape = tuple(env.observation_space.shape)
        self.action_dim = int(env.action_space.n)
        self.curr_obs_list = self.env.n_reset()
        self._ep_ret = torch.zeros(cfg.env.n_envs, dtype=torch.float32, device=self.device)
        self.vae_partner.reset_all()

    @torch.no_grad()
    def stack_obs(self, obs_list: list[Any]) -> torch.Tensor:
        per_agent = [obs.obs.to(self.device, non_blocking=True).to(torch.float32) for obs in obs_list]
        return torch.stack(per_agent, dim=1)

    @torch.no_grad()
    def collect_rollout(self) -> tuple[GammaRolloutBuffer, GammaRolloutStats]:
        t_steps = self.cfg.ppo.n_steps
        n_envs = self.cfg.env.n_envs
        num_players = self.cfg.env.num_players
        ego_idx = self.cfg.train.ego_agent_idx
        buffer = GammaRolloutBuffer(
            n_steps=t_steps,
            n_envs=n_envs,
            num_players=num_players,
            obs_shape=self.obs_shape,
            device=self.device,
        )

        dones_meter = 0.0
        ep_ret_sum = 0.0
        ep_ret_cnt = 0
        env_reward_sum = 0.0
        partner_resets = 0
        dummy_latent = torch.zeros((n_envs, 1), dtype=torch.float32, device=self.device)

        for t in range(t_steps):
            obs_epwhc = self.stack_obs(self.curr_obs_list)
            acts_ep, logp_ep = self.vae_partner.act(obs_epwhc, deterministic=False)

            ego_obs = obs_epwhc[:, ego_idx, ...]
            ego_action, ego_logp = self.ego_actor.act(ego_obs, dummy_latent, deterministic=False)
            acts_ep[:, ego_idx] = ego_action
            logp_ep[:, ego_idx] = ego_logp

            value_joint = self.critic([obs_epwhc[:, i, ...] for i in range(num_players)]).squeeze(-1)
            actions_env = acts_ep.permute(1, 0).to(dtype=torch.int32).unsqueeze(-1)
            next_obs_list, rewards_pe, dones_e, _ = self.env.n_step(actions_env)
            reward_env = (
                rewards_pe[0, :].to(self.device, dtype=torch.float32)
                if rewards_pe.dim() == 2
                else rewards_pe.to(self.device, dtype=torch.float32)
            )
            done_e = dones_e.to(self.device, dtype=torch.bool).view(-1)

            buffer.add_step(
                t=t,
                obs_tensor=obs_epwhc,
                actions=acts_ep,
                logp=logp_ep,
                reward_env=reward_env,
                reward_total=reward_env,
                done=done_e,
                value_joint=value_joint,
            )

            env_reward_sum += float(reward_env.mean().item())
            dones_meter += float(done_e.float().mean().item())
            self._ep_ret += reward_env
            finished = torch.nonzero(done_e, as_tuple=False).squeeze(-1)
            if finished.numel() > 0:
                ep_ret_sum += float(self._ep_ret[finished].sum().item())
                ep_ret_cnt += int(finished.numel())
                self._ep_ret[finished] = 0.0
                self.vae_partner.reset_envs(finished)
                partner_resets += int(finished.numel())

            self.curr_obs_list = next_obs_list

        stats = GammaRolloutStats(
            steps_collected=n_envs * t_steps,
            mean_env_reward=env_reward_sum / float(t_steps),
            mean_done=dones_meter / float(t_steps),
            ep_return_mean=ep_ret_sum / max(1, ep_ret_cnt),
            ep_return_count=ep_ret_cnt,
            partner_resets=partner_resets,
        )
        return buffer, stats
