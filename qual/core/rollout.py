from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from envs.overcooked_env import OvercookedMadrona
from ctde.core.nets import Actor, CentralCritic
from ctde.core.actor_wrapper import load_ctde_actor_policy

from .history import HistorySchema, build_window_batch
from .latent_policy import LatentConditionedActor
from .partner_pool import PartnerPool, PartnerSet
from .paths import repo_path
from .transformer_runtime import FrozenTransformerBundle


@dataclass
class RolloutStats:
    steps_collected: int
    mean_env_reward: float
    mean_done: float
    ep_return_mean: float
    ep_return_count: int
    partner_resamples: int


class AdaptationRolloutBuffer:
    def __init__(
        self,
        *,
        n_steps: int,
        n_envs: int,
        num_players: int,
        obs_shape: tuple[int, int, int],
        latent_dim: int,
        device: torch.device | str,
    ) -> None:
        dev = torch.device(device)
        W, H, C = obs_shape
        self.n_steps = n_steps
        self.n_envs = n_envs
        self.num_players = num_players
        self.obs_shape = obs_shape
        self.latent_dim = latent_dim
        self.device = dev

        self.obs = torch.empty((n_steps, n_envs, num_players, W, H, C), dtype=torch.float32, device=dev)
        self.actions = torch.empty((n_steps, n_envs, num_players), dtype=torch.int64, device=dev)
        self.logp = torch.empty((n_steps, n_envs, num_players), dtype=torch.float32, device=dev)
        self.rewards_env = torch.empty((n_steps, n_envs), dtype=torch.float32, device=dev)
        self.rewards_total = torch.empty((n_steps, n_envs), dtype=torch.float32, device=dev)
        self.dones = torch.empty((n_steps, n_envs), dtype=torch.bool, device=dev)
        self.values = torch.empty((n_steps, n_envs), dtype=torch.float32, device=dev)
        self.target_latent = torch.empty((n_steps, n_envs, latent_dim), dtype=torch.float32, device=dev)

        self.advantages = torch.empty((n_steps, n_envs), dtype=torch.float32, device=dev)
        self.returns = torch.empty((n_steps, n_envs), dtype=torch.float32, device=dev)

        self.feature_traces: dict[str, torch.Tensor] = {
            name: torch.empty((n_steps, n_envs, num_players), dtype=torch.int16, device=dev)
            for name in ("x", "y", "facing", "held", "action")
        }
        self.episode_ids = torch.empty((n_steps, n_envs), dtype=torch.int64, device=dev)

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
        target_latent: torch.Tensor,
        feature_step: dict[str, torch.Tensor],
        episode_ids: torch.Tensor,
    ) -> None:
        self.obs[t].copy_(obs_tensor)
        self.actions[t].copy_(actions)
        self.logp[t].copy_(logp)
        self.rewards_env[t].copy_(reward_env)
        self.rewards_total[t].copy_(reward_total)
        self.dones[t].copy_(done)
        self.values[t].copy_(value_joint)
        self.target_latent[t].copy_(target_latent)
        self.episode_ids[t].copy_(episode_ids)
        for name, tensor in feature_step.items():
            self.feature_traces[name][t].copy_(tensor)

    @torch.no_grad()
    def compute_gae(self, *, last_values: torch.Tensor, gamma: float, lam: float) -> None:
        T, E = self.n_steps, self.n_envs
        adv_next = torch.zeros((E,), dtype=torch.float32, device=self.device)
        for t in reversed(range(T)):
            nonterminal = (~self.dones[t]).float()
            v = self.values[t]
            v_next = torch.where(
                self.dones[t],
                torch.zeros_like(v),
                self.values[t + 1] if t + 1 < T else last_values,
            )
            delta = self.rewards_total[t] + gamma * v_next - v
            adv = delta + gamma * lam * nonterminal * adv_next
            self.advantages[t].copy_(adv)
            adv_next = adv
        self.returns.copy_(self.advantages + self.values)
        flat_adv = self.advantages.view(-1)
        mean = flat_adv.mean()
        std = flat_adv.std().clamp_min(1e-6)
        self.advantages.sub_(mean).div_(std)


class PartnerPolicyCache:
    def __init__(self, *, obs_shape: tuple[int, int, int], action_dim: int, device: torch.device | str) -> None:
        self.obs_shape = obs_shape
        self.action_dim = action_dim
        self.device = device
        self._cache: dict[str, Any] = {}

    def load(self, path_str: str):
        if path_str not in self._cache:
            self._cache[path_str] = load_ctde_actor_policy(
                repo_path(path_str),
                obs_shape=self.obs_shape,
                num_actions=self.action_dim,
                device=self.device,
            )
        return self._cache[path_str]


class AdaptationRunner:
    def __init__(
        self,
        *,
        cfg,
        env: OvercookedMadrona,
        target_actor: LatentConditionedActor,
        critic: CentralCritic,
        transformer: FrozenTransformerBundle,
        partner_pool: PartnerPool,
        device: torch.device | str = "cuda",
    ) -> None:
        self.cfg = cfg
        self.env = env
        self.target_actor = target_actor
        self.critic = critic
        self.transformer = transformer
        self.partner_pool = partner_pool
        self.device = torch.device(device)
        self.obs_shape = tuple(env.observation_space.shape)
        self.action_dim = int(env.action_space.n)
        self.curr_obs_list = self.env.n_reset()
        self.current_episode_ids = torch.arange(cfg.env.n_envs, dtype=torch.int64, device=self.device)
        self.next_episode_id = int(cfg.env.n_envs)
        self.current_partner_sets: list[PartnerSet] = []
        self.partner_cache = PartnerPolicyCache(obs_shape=self.obs_shape, action_dim=self.action_dim, device="cpu")
        self._ep_ret = torch.zeros(cfg.env.n_envs, dtype=torch.float32, device=self.device)
        self._resample_all_partners()

    def _resample_all_partners(self) -> None:
        rng = random.Random(self.cfg.train.seed)
        self.current_partner_sets = [self.partner_pool.sample(rng) for _ in range(self.cfg.env.n_envs)]

    @torch.no_grad()
    def _stack_obs(self, obs_list: list[Any]) -> torch.Tensor:
        per_agent = [o.obs.to(self.device, non_blocking=True).to(torch.float32) for o in obs_list]
        return torch.stack(per_agent, dim=1)

    def _decode_state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sc = getattr(self.env, "static_scattered_observations", None)
        if sc is None:
            raise RuntimeError("static_scattered_observations is missing from environment")

        sc_np = sc.detach().cpu().numpy()
        width = int(self.env.width)
        num_players = int(self.env.num_players)
        cells = width * int(self.env.height)
        feature_dim = sc_np.shape[2]
        orient_base = num_players
        shift = 5 * num_players
        n_envs = int(self.cfg.env.n_envs)

        xs = np.zeros((n_envs, num_players), dtype=np.int16)
        ys = np.zeros((n_envs, num_players), dtype=np.int16)
        facings = np.zeros((n_envs, num_players), dtype=np.int16)
        held = np.zeros((n_envs, num_players), dtype=np.int16)

        for env_idx in range(n_envs):
            env_slice = sc_np[:, env_idx, :]
            for agent_idx in range(num_players):
                block = env_slice[agent_idx * cells:(agent_idx + 1) * cells, :]
                if block.shape[0] != cells:
                    raise RuntimeError(
                        f"Unexpected scattered observation block shape {block.shape} "
                        f"for env={env_idx}, agent={agent_idx}, expected ({cells}, {feature_dim})"
                    )
                presence = block[:, 0]
                cid = int(np.argmax(presence)) if np.any(presence != 0) else 0
                xs[env_idx, agent_idx] = cid % width
                ys[env_idx, agent_idx] = cid // width
                if orient_base + 3 < feature_dim:
                    facings[env_idx, agent_idx] = int(np.argmax(block[cid, orient_base:orient_base + 4]))
                held_id = 0
                if shift + 14 < feature_dim:
                    soup_flag = int(block[cid, shift + 11]) if feature_dim > shift + 11 else 0
                    dish_flag = int(block[cid, shift + 12]) if feature_dim > shift + 12 else 0
                    onion_flag = int(block[cid, shift + 13]) if feature_dim > shift + 13 else 0
                    tomato_flag = int(block[cid, shift + 14]) if feature_dim > shift + 14 else 0
                    if soup_flag > 0:
                        held_id = 4
                    elif dish_flag > 0:
                        held_id = 3
                    elif onion_flag > 0:
                        held_id = 1
                    elif tomato_flag > 0:
                        held_id = 2
                held[env_idx, agent_idx] = held_id

        return (
            torch.from_numpy(xs).to(self.device),
            torch.from_numpy(ys).to(self.device),
            torch.from_numpy(facings).to(self.device),
            torch.from_numpy(held).to(self.device),
        )

    def _build_online_latent(self, *, t: int, feature_traces: dict[str, torch.Tensor], episode_ids: torch.Tensor) -> torch.Tensor:
        """
        Build c_act_t from the most recent completed history h_{<=t-1}.
        No sentinel / fake current-step action values are ever fed into the transformer.
        If an env slot is at the first timestep of a fresh episode, its acting latent is the zero vector.
        """
        E = self.cfg.env.n_envs
        latent_dim = int(self.transformer.model.head.in_features)
        embedding = torch.zeros((E, latent_dim), dtype=torch.float32, device=self.device)
        if t <= 0:
            return embedding

        valid_envs = [
            e for e in range(E)
            if int(episode_ids[t - 1, e].item()) == int(self.current_episode_ids[e].item())
        ]
        if not valid_envs:
            return embedding

        partial_traces = {name: feature_traces[name][:t] for name in feature_traces}
        positions = [(t - 1, e) for e in valid_envs]
        batch = build_window_batch(
            partial_traces,
            episode_ids[:t],
            schema=HistorySchema(
                selected_agents=tuple(self.transformer.selected_agents),
                feature_names=tuple(self.transformer.feature_names),
                max_seq_len=self.transformer.max_seq_len,
            ),
            positions=positions,
            device=self.device,
        )
        _, valid_embedding, _, _ = self.transformer.infer(batch.X, batch.mask)
        for row_idx, env_idx in enumerate(valid_envs):
            embedding[env_idx] = valid_embedding[row_idx]
        return embedding

    @torch.no_grad()
    def collect_rollout(self) -> tuple[AdaptationRolloutBuffer, RolloutStats]:
        T = self.cfg.ppo.n_steps
        E = self.cfg.env.n_envs
        P = self.cfg.env.num_players
        target_idx = self.cfg.train.target_agent_idx
        latent_dim = int(self.transformer.model.head.in_features)
        buffer = AdaptationRolloutBuffer(
            n_steps=T,
            n_envs=E,
            num_players=P,
            obs_shape=self.obs_shape,
            latent_dim=latent_dim,
            device=self.device,
        )

        feature_traces = {name: buffer.feature_traces[name] for name in buffer.feature_traces}
        partner_resamples = 0
        dones_meter = 0.0
        ep_ret_sum = 0.0
        ep_ret_cnt = 0
        env_reward_sum = 0.0

        for t in range(T):
            obs_epwhc = self._stack_obs(self.curr_obs_list)
            x_ep, y_ep, facing_ep, held_ep = self._decode_state()

            episode_ids_prefix = buffer.episode_ids[: t + 1]
            if t == 0:
                episode_ids_prefix[0] = self.current_episode_ids
            else:
                episode_ids_prefix[t] = self.current_episode_ids

            target_latent = self._build_online_latent(
                t=t,
                feature_traces=feature_traces,
                episode_ids=buffer.episode_ids,
            )

            acts_ep = torch.empty((E, P), dtype=torch.int64, device=self.device)
            logp_ep = torch.zeros((E, P), dtype=torch.float32, device=self.device)

            target_obs = obs_epwhc[:, target_idx, ...]
            target_action, target_logp = self.target_actor.act(target_obs, target_latent, deterministic=False)
            acts_ep[:, target_idx] = target_action
            logp_ep[:, target_idx] = target_logp

            for env_idx in range(E):
                partner_set = self.current_partner_sets[env_idx]
                for actor_idx, path_str in partner_set.actor_paths.items():
                    obs_np = obs_epwhc[env_idx, actor_idx].detach().cpu().numpy().astype(np.float32, copy=False)
                    policy = self.partner_cache.load(path_str)
                    act_idx, _ = policy.predict(obs_np, deterministic=False)
                    acts_ep[env_idx, actor_idx] = int(act_idx)
                    logp_ep[env_idx, actor_idx] = 0.0

            value_joint = self.critic([obs_epwhc[:, i, ...] for i in range(P)]).squeeze(-1)
            actions_env = acts_ep.permute(1, 0).to(dtype=torch.int32).unsqueeze(-1)
            next_obs_list, rewards_pe, dones_e, _ = self.env.n_step(actions_env)
            reward_env = rewards_pe[0, :].to(self.device, dtype=torch.float32) if rewards_pe.dim() == 2 else rewards_pe.to(self.device, dtype=torch.float32)
            done_e = dones_e.to(self.device).to(torch.bool).view(-1)

            action_int16 = acts_ep.to(dtype=torch.int16)
            feature_step = {
                "x": x_ep.to(dtype=torch.int16),
                "y": y_ep.to(dtype=torch.int16),
                "facing": facing_ep.to(dtype=torch.int16),
                "held": held_ep.to(dtype=torch.int16),
                "action": action_int16,
            }
            buffer.add_step(
                t=t,
                obs_tensor=obs_epwhc,
                actions=acts_ep,
                logp=logp_ep,
                reward_env=reward_env,
                reward_total=reward_env,
                done=done_e,
                value_joint=value_joint,
                target_latent=target_latent,
                feature_step=feature_step,
                episode_ids=self.current_episode_ids,
            )

            env_reward_sum += float(reward_env.mean().item())
            dones_meter += float(done_e.float().mean().item())
            self._ep_ret += reward_env
            finished = torch.nonzero(done_e, as_tuple=False).squeeze(-1)
            if finished.numel() > 0:
                ep_ret_sum += float(self._ep_ret[finished].sum().item())
                ep_ret_cnt += int(finished.numel())
                self._ep_ret[finished] = 0.0
                rng = random.Random(self.cfg.train.seed + t + 1)
                for env_idx in finished.tolist():
                    self.current_episode_ids[env_idx] = self.next_episode_id
                    self.next_episode_id += 1
                    self.current_partner_sets[env_idx] = self.partner_pool.sample(rng)
                    partner_resamples += 1

            self.curr_obs_list = next_obs_list

        stats = RolloutStats(
            steps_collected=E * T,
            mean_env_reward=env_reward_sum / float(T),
            mean_done=dones_meter / float(T),
            ep_return_mean=ep_ret_sum / max(1, ep_ret_cnt),
            ep_return_count=ep_ret_cnt,
            partner_resamples=partner_resamples,
        )
        return buffer, stats
