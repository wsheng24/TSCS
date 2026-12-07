from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import torch

from envs.overcooked_env import OvercookedMadrona
from ctde.core.learner import LearnerStats
from ctde.core.rollout_buffer import BufferSpec, CTDERolloutBuffer
from ctde.core.rollout_buffer_per_agent import PerAgentRolloutBuffer
from ctde.influence.salient_action import compute_salient_labels

from ..config import Config
from .live_population_mep import compute_live_population_mep_reward_batch
from .team_bundle import TeamBundle


@dataclass
class PopulationRolloutStats:
    steps_collected: int
    mean_reward: float
    mean_reward_env: float
    mean_done: float
    ep_return_mean: float
    ep_return_count: int
    mean_iscs: float
    iscs_loss: float
    iscs_acc: float
    mean_mep: float


class PopulationRunner:
    """
    Rollout + update driver for the currently active team in the live population.

    First-pass contract:
    - exactly one active team collects data per rollout
    - frozen teams are queried only for MEP population-mean policy evaluation
    - reward path is:
        env + lambda_iscs * iscs + lambda_mep * mep
    - team reward for the critic is the mean over agent slots
    """

    def __init__(
        self,
        *,
        cfg: Config,
        env: OvercookedMadrona,
        device: torch.device | str = "cuda",
    ) -> None:
        self.cfg = cfg
        self.env = env
        self.device = torch.device(device)

        w, h, c = tuple(env.observation_space.shape)
        self.obs_shape = (w, h, c)
        self.action_dim = int(env.action_space.n)

        self.buf = CTDERolloutBuffer(
            BufferSpec(
                n_steps=cfg.ppo.n_steps,
                n_envs=cfg.env.n_envs,
                num_players=cfg.env.num_players,
                obs_shape=self.obs_shape,
                action_dim=self.action_dim,
                device=self.device,
            )
        )
        self.per_agent_buf: PerAgentRolloutBuffer | None = None

        self.curr_obs_list = self._reset_env()

    @torch.no_grad()
    def reset_env(self) -> None:
        self.curr_obs_list = self._reset_env()

    @torch.no_grad()
    def collect_rollout(
        self,
        *,
        active_team: TeamBundle,
        live_teams: Iterable[TeamBundle],
        enable_mep: bool = True,
    ) -> PopulationRolloutStats:
        self.buf.reset()
        self.per_agent_buf = None

        n_steps = self.cfg.ppo.n_steps
        n_envs = self.cfg.env.n_envs
        num_players = self.cfg.env.num_players

        dones_meter = 0.0
        reward_env_sum = 0.0

        for t in range(n_steps):
            obs_epwhc = self._stack_obs(self.curr_obs_list)

            acts_ep = torch.empty((n_envs, num_players), dtype=torch.int64, device=self.device)
            logp_ep = torch.empty((n_envs, num_players), dtype=torch.float32, device=self.device)

            for i in range(num_players):
                obs_i = obs_epwhc[:, i, ...]
                a_i, logp_i = active_team.nets.actors[i].act(obs_i, deterministic=False)
                acts_ep[:, i] = a_i
                logp_ep[:, i] = logp_i

            value_joint = active_team.nets.critic(
                [obs_epwhc[:, i, ...] for i in range(num_players)]
            ).squeeze(-1)

            actions_env = acts_ep.permute(1, 0).to(dtype=torch.int32).unsqueeze(-1)
            next_obs_list, rewards_pe, dones_e, _ = self.env.n_step(actions_env)

            if rewards_pe.dim() == 2:
                reward_team = rewards_pe[0, :].to(self.device, dtype=torch.float32)
            else:
                reward_team = rewards_pe.to(self.device, dtype=torch.float32)

            dones_e = dones_e.to(self.device, dtype=torch.bool)

            self.buf.add_step(
                t=t,
                obs_tensor=obs_epwhc,
                actions=acts_ep,
                logp=logp_ep,
                reward_team=reward_team,
                done=dones_e,
                value_joint=value_joint,
            )

            reward_env_sum += float(reward_team.mean().item())
            dones_meter += float(dones_e.float().mean().item())
            self.curr_obs_list = next_obs_list

        per_agent_buf = PerAgentRolloutBuffer.from_team_buffer(self.buf)

        mean_iscs = 0.0
        iscs_loss = 0.0
        iscs_acc = 0.0
        if active_team.iscs_trainer is not None and self.cfg.iscs.use_interact_seq:
            apply_iscs = self._apply_iscs_rewards
            if self.cfg.iscs.salient_mode == "interact":
                apply_iscs = self._apply_iscs_rewards_interact
            mean_iscs, iscs_loss, iscs_acc = apply_iscs(
                active_team=active_team,
                per_agent_buf=per_agent_buf,
            )

        mean_mep = 0.0
        if enable_mep:
            mean_mep = self._apply_mep_rewards(
                active_team=active_team,
                live_teams=live_teams,
                per_agent_buf=per_agent_buf,
            )

        team_reward_te = per_agent_buf.finalize_team_from_per_agent(reduction="mean")
        self.buf.rewards.copy_(team_reward_te)

        last_obs_epwhc = self._stack_obs(self.curr_obs_list)
        last_v = active_team.nets.critic(
            [last_obs_epwhc[:, i, ...] for i in range(num_players)]
        ).squeeze(-1)

        # Keep the team rollout buffer in sync with the shaped team reward so the
        # no-ISCS learner path (`learner.update(self.buf)`) always sees fresh
        # advantages / returns for the current rollout.
        self.buf.compute_gae(
            last_values=last_v,
            gamma=self.cfg.ppo.gamma,
            lam=self.cfg.ppo.gae_lambda,
        )

        per_agent_buf.compute_gae_per_agent(
            last_values=last_v,
            gamma=self.cfg.ppo.gamma,
            lam=self.cfg.ppo.gae_lambda,
        )
        per_agent_buf.compute_gae_team(
            last_values=last_v,
            gamma=self.cfg.ppo.gamma,
            lam=self.cfg.ppo.gae_lambda,
        )

        self.per_agent_buf = per_agent_buf

        mean_reward_used = float(team_reward_te.mean().item())
        ep_return_mean, ep_return_count = self._compute_episode_return_stats(team_reward_te, self.buf.dones)

        return PopulationRolloutStats(
            steps_collected=n_envs * n_steps,
            mean_reward=mean_reward_used,
            mean_reward_env=reward_env_sum / float(n_steps),
            mean_done=dones_meter / float(n_steps),
            ep_return_mean=ep_return_mean,
            ep_return_count=ep_return_count,
            mean_iscs=mean_iscs,
            iscs_loss=iscs_loss,
            iscs_acc=iscs_acc,
            mean_mep=mean_mep,
        )

    def learn(self, *, active_team: TeamBundle, freeze_actors: bool = False) -> LearnerStats:
        assert self.per_agent_buf is not None, "collect_rollout must run before learn"

        if self.cfg.iscs.use_interact_seq:
            stats = active_team.learner.update_per_agent(self.per_agent_buf, freeze_actors=freeze_actors)
        else:
            stats = active_team.learner.update(self.buf, freeze_actors=freeze_actors)

        self.per_agent_buf = None
        return stats

    @torch.no_grad()
    def _apply_iscs_rewards_interact(
        self,
        *,
        active_team: TeamBundle,
        per_agent_buf: PerAgentRolloutBuffer,
    ) -> tuple[float, float, float]:
        trainer = active_team.iscs_trainer
        assert trainer is not None

        t_steps = self.cfg.ppo.n_steps
        n_envs = self.cfg.env.n_envs
        num_players = self.cfg.env.num_players
        k = self.cfg.iscs.interact_seq_k
        coeff = self.cfg.iscs.lambda_iscs

        teff_seq = max(t_steps - k, 0)
        if teff_seq <= 0:
            return 0.0, 0.0, 0.0

        s_t_seq_list = []
        a_t_seq_list = []
        y_event_list = []
        valid_seq_list = []
        dones_te = self.buf.dones

        for t in range(teff_seq):
            s_t_seq_list.append(self.buf.obs[t])
            a_t_seq_list.append(self.buf.actions[t])

            a_win_kep = self.buf.actions[t + 1 : t + 1 + k]
            y_ep = (a_win_kep == 5).any(dim=0).to(torch.long)
            y_event_list.append(y_ep)

            done_win_ke = dones_te[t : t + k]
            valid_e = (~done_win_ke.any(dim=0)).to(torch.bool)
            valid_seq_list.append(valid_e)

        s_t_seq = torch.stack(s_t_seq_list, dim=0)
        a_t_seq = torch.stack(a_t_seq_list, dim=0)
        y_event = torch.stack(y_event_list, dim=0)
        valid_seq_te = torch.stack(valid_seq_list, dim=0)

        batch_size = teff_seq * n_envs
        s_t_seq_b = s_t_seq.view(batch_size, num_players, *self.obs_shape)
        a_t_seq_b = a_t_seq.view(batch_size, num_players)
        y_event_b = y_event.view(batch_size, num_players)
        valid_seq_b = valid_seq_te.reshape(batch_size)

        r_seq_bp = trainer.compute_intrinsic(
            s_t_epwhc=s_t_seq_b,
            actions_t_ep=a_t_seq_b,
            reduce_over_agents="mean",
        )
        r_seq_tep = r_seq_bp.view(teff_seq, n_envs, num_players)
        r_seq_tep = r_seq_tep * valid_seq_te.unsqueeze(-1).to(r_seq_tep.dtype)

        valid_count = int(valid_seq_b.sum().item())
        if valid_count > 0:
            with torch.enable_grad():
                stats = trainer.train_step(
                    s_t_epwhc=s_t_seq_b[valid_seq_b],
                    actions_t_ep=a_t_seq_b[valid_seq_b],
                    event_y_ep=y_event_b[valid_seq_b],
                    batch_size=self.cfg.iscs.posterior_batch,
                    epochs=self.cfg.iscs.posterior_epochs,
                    shuffle=True,
                )
        else:
            stats = {}

        for t in range(teff_seq):
            per_agent_buf.add_intrinsic_per_agent(t, coeff * r_seq_tep[t])

        seq_sum = r_seq_tep.mean(dim=(1, 2)).sum().item()
        mean_iscs = seq_sum / float(teff_seq)
        iscs_loss = float(stats.get("loss_total", 0.0))
        iscs_acc = float(stats.get("acc_influence", 0.0))
        return mean_iscs, iscs_loss, iscs_acc

    @torch.no_grad()
    def _apply_iscs_rewards(
        self,
        *,
        active_team: TeamBundle,
        per_agent_buf: PerAgentRolloutBuffer,
    ) -> tuple[float, float, float]:
        """Add ISCS rewards using one-step-lookahead salient-action labels instead of INTERACT labels."""
        trainer = active_team.iscs_trainer
        assert trainer is not None

        t_steps = self.cfg.ppo.n_steps
        n_envs = self.cfg.env.n_envs
        num_players = self.cfg.env.num_players
        k = self.cfg.iscs.interact_seq_k
        coeff = self.cfg.iscs.lambda_iscs

        teff_seq = max(t_steps - k, 0)
        if teff_seq <= 0:
            return 0.0, 0.0, 0.0

        s_t_seq = self.buf.obs[:teff_seq]
        a_t_seq = self.buf.actions[:teff_seq]
        y_event, valid_seq_te = compute_salient_labels(
            obs=self.buf.obs,
            actions=self.buf.actions,
            dones=self.buf.dones,
            k=k,
            num_players=num_players,
            tie_moves=self.cfg.iscs.tie_moves,
        )

        batch_size = teff_seq * n_envs
        s_t_seq_b = s_t_seq.view(batch_size, num_players, *self.obs_shape)
        a_t_seq_b = a_t_seq.view(batch_size, num_players)
        y_event_b = y_event.view(batch_size, num_players)
        valid_seq_b = valid_seq_te.reshape(batch_size)

        r_seq_bp = trainer.compute_intrinsic(
            s_t_epwhc=s_t_seq_b,
            actions_t_ep=a_t_seq_b,
            reduce_over_agents="mean",
        )
        r_seq_tep = r_seq_bp.view(teff_seq, n_envs, num_players)
        r_seq_tep = r_seq_tep * valid_seq_te.unsqueeze(-1).to(r_seq_tep.dtype)

        valid_count = int(valid_seq_b.sum().item())
        if valid_count > 0:
            with torch.enable_grad():
                stats = trainer.train_step(
                    s_t_epwhc=s_t_seq_b[valid_seq_b],
                    actions_t_ep=a_t_seq_b[valid_seq_b],
                    event_y_ep=y_event_b[valid_seq_b],
                    batch_size=self.cfg.iscs.posterior_batch,
                    epochs=self.cfg.iscs.posterior_epochs,
                    shuffle=True,
                )
        else:
            stats = {}

        for t in range(teff_seq):
            per_agent_buf.add_intrinsic_per_agent(t, coeff * r_seq_tep[t])

        seq_sum = r_seq_tep.mean(dim=(1, 2)).sum().item()
        mean_iscs = seq_sum / float(teff_seq)
        iscs_loss = float(stats.get("loss_total", 0.0))
        iscs_acc = float(stats.get("acc_influence", 0.0))
        return mean_iscs, iscs_loss, iscs_acc

    @torch.no_grad()
    def _apply_mep_rewards(
        self,
        *,
        active_team: TeamBundle,
        live_teams: Iterable[TeamBundle],
        per_agent_buf: PerAgentRolloutBuffer,
    ) -> float:
        t_steps = self.cfg.ppo.n_steps
        n_envs = self.cfg.env.n_envs
        num_players = self.cfg.env.num_players

        obs_batch = self.buf.obs.view(t_steps * n_envs, num_players, *self.obs_shape)
        actions_batch = self.buf.actions.view(t_steps * n_envs, num_players)

        r_mep_bp = compute_live_population_mep_reward_batch(
            active_team=active_team,
            live_teams=live_teams,
            obs_bpwhtc=obs_batch,
            actions_bp=actions_batch,
            epsilon=self.cfg.mep.mep_epsilon,
            include_self_in_population_mean=self.cfg.mep.include_self_in_population_mean,
        )
        r_mep_tep = r_mep_bp.view(t_steps, n_envs, num_players)

        for t in range(t_steps):
            per_agent_buf.add_intrinsic_per_agent(t, self.cfg.mep.lambda_mep * r_mep_tep[t])

        return float(r_mep_tep.mean().item())

    @torch.no_grad()
    def _compute_episode_return_stats(
        self,
        reward_te: torch.Tensor,
        dones_te: torch.Tensor,
    ) -> tuple[float, int]:
        t_steps, n_envs = reward_te.shape
        assert dones_te.shape == (t_steps, n_envs)

        ep_ret_sum = 0.0
        ep_ret_count = 0
        ep_running = torch.zeros(n_envs, dtype=torch.float32, device=reward_te.device)
        for t in range(t_steps):
            ep_running += reward_te[t]
            finished = torch.nonzero(dones_te[t], as_tuple=False).squeeze(-1)
            if finished.numel() > 0:
                ep_ret_sum += float(ep_running[finished].sum().item())
                ep_ret_count += int(finished.numel())
                ep_running[finished] = 0.0

        return ep_ret_sum / max(1, ep_ret_count), ep_ret_count

    @torch.no_grad()
    def _reset_env(self) -> List:
        return self.env.n_reset()

    @torch.no_grad()
    def _stack_obs(self, obs_list: List) -> torch.Tensor:
        per_agent = [o.obs.to(self.device, non_blocking=True).to(torch.float32) for o in obs_list]
        return torch.stack(per_agent, dim=1)

