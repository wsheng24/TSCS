# marl_ctde_empowerment/core/learner.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch import nn, optim

from ..config import PPOConfig
from .nets import Networks, Actor, CentralCritic
from .rollout_buffer import CTDERolloutBuffer
from .rollout_buffer_per_agent import PerAgentRolloutBuffer


@dataclass
class LearnerStats:
    actor_losses: Tuple[float, ...]
    policy_losses: Tuple[float, ...]
    entropies: Tuple[float, ...]
    kls: Tuple[float, ...]
    critic_loss: float


class Learner:
    """
    PPO-CTDE learner: 3 decentralized actors + centralized critic.
    - Uses joint GAE/returns from the buffer for all actors.
    - Updates actors separately (per-actor minibatches from buffer).
    - Updates critic on joint obs batches.

    Contract expectations:
      * Buffer obs dtype is float32 with shape (T, E, P, W, H, C)
      * Actions, logp per-actor: (T, E, P)
      * Returns/advantages are joint (T, E) and will be broadcast per-actor.
    """

    def __init__(
        self,
        *,
        nets: Networks,
        ppo: PPOConfig,
        obs_shape: Tuple[int, int, int],
        num_players: int = 3,
        device: torch.device | str = "cuda",
    ) -> None:
        self.device = torch.device(device)
        self.actors: Tuple[Actor, Actor, Actor] = nets.actors
        self.critic: CentralCritic = nets.critic

        # Optimizers (separate for stability & clear stats)
        self.opt_actors: Tuple[optim.Optimizer, optim.Optimizer, optim.Optimizer] = tuple(
            optim.Adam(self.actors[i].parameters(), lr=ppo.learning_rate) for i in range(num_players)
        )
        self.opt_critic = optim.Adam(self.critic.parameters(), lr=ppo.learning_rate)

        # PPO hyperparameters
        self.clip_range = ppo.clip_range
        self.ent_coef = ppo.ent_coef
        self.max_grad_norm = ppo.max_grad_norm
        self.gamma = ppo.gamma
        self.gae_lambda = ppo.gae_lambda
        self.n_epochs = ppo.n_epochs
        self.batch_size = ppo.batch_size
        self.target_kl = ppo.target_kl

        self.obs_shape = obs_shape
        self.num_players = num_players

    # ---------------------------
    # Public API
    # ---------------------------
    def update(self, buf: CTDERolloutBuffer, freeze_actors: bool = False) -> LearnerStats:
        """
        Performs n_epochs of PPO updates over the data in `buf`.
        Returns aggregated stats.
        """
        # Aggregate stats over epochs (report last-epoch means)
        P = self.num_players
        policy_losses = [0.0] * P
        entropies = [0.0] * P
        kls = [0.0] * P
        actor_losses = [0.0] * P
        critic_loss_val = 0.0

        for epoch in range(self.n_epochs):
            # ---- Critic update (joint) ----
            critic_loss_val = self._update_critic(buf)

            # ---- Optionally update actors ----
            if not freeze_actors:
                # ---- Actor updates (each actor separately) ----
                for i in range(self.num_players):
                    pl, ent, kl, al = self._update_actor(buf, actor_idx=i)
                    policy_losses[i] = pl
                    entropies[i] = ent
                    kls[i] = kl
                    actor_losses[i] = al

        return LearnerStats(
            actor_losses=tuple(actor_losses),
            policy_losses=tuple(policy_losses),
            entropies=tuple(entropies),
            kls=tuple(kls),
            critic_loss=float(critic_loss_val),
        )
        
    
    def update_per_agent(self, buf_i: PerAgentRolloutBuffer, freeze_actors: bool = False) -> LearnerStats:
        """
        PPO-CTDE update using a per-agent rollout buffer:
          - Actors use their OWN advantages/returns (no broadcasting).
          - Critic remains centralized V(s) and is trained against the mean of per-agent returns.
        """
        T, E, P = buf_i.spec.n_steps, buf_i.spec.n_envs, buf_i.spec.num_players
        assert P == self.num_players, f"buffer players {P} != learner players {self.num_players}"

        # Aggregate stats (report last-epoch means)
        policy_losses = [0.0] * P
        entropies     = [0.0] * P
        kls           = [0.0] * P
        actor_losses  = [0.0] * P
        critic_loss_val = 0.0

        # ------------ helpers ------------
        def _critic_epoch_update() -> float:
            """
            Train centralized critic V(s) against the mean per-agent returns:
            target(t,e) = mean_j returns_j(t,e)
            """
            N = T * E

            # Flatten per-agent obs for critic (list of (N, W,H,C)), same as joint mode
            obs_list = []
            for i in range(P):
                oi = buf_i.obs[:, :, i].reshape(N, *buf_i.spec.obs_shape)
                obs_list.append(oi)

            # already mean-reduced in compute_gae_team -> (T,E)->(N,)
            target_mean = buf_i.returns_team.reshape(N)

            idx = torch.randperm(N, device=target_mean.device)
            total_loss = 0.0
            steps = 0
            for start in range(0, N, self.batch_size):
                take = idx[start:start + self.batch_size]
                batch_obs_list = [oi[take] for oi in obs_list]
                target = target_mean[take].unsqueeze(-1)  # (B,1)

                values = self.critic(batch_obs_list)      # (B,1)
                loss = F.mse_loss(values, target)

                self.opt_critic.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.opt_critic.step()

                total_loss += float(loss.item())
                steps += 1

            if steps > 0:
                total_loss /= steps
            return total_loss

        def _actor_epoch_update(actor_idx: int) -> Tuple[float, float, float, float]:
            """
            Standard PPO update for one actor using its own slices:
              obs_i  : (T,E,W,H,C)
              acts_i : (T,E)
              logp_i : (T,E)
              adv_i  : (T,E)
              ret_i  : (T,E)  (not needed for loss; used for logging if desired)
            """
            actor = self.actors[actor_idx]
            opt   = self.opt_actors[actor_idx]

            # Slice out this agent
            obs = buf_i.obs[:, :, actor_idx]         # (T,E,W,H,C)
            acts = buf_i.actions[:, :, actor_idx]    # (T,E)
            logp_old = buf_i.logp[:, :, actor_idx]   # (T,E)
            adv = buf_i.advantages_i[:, :, actor_idx]  # (T,E)
            # ret = buf_i.returns_i[:, :, actor_idx]   # optional for logs

            # Flatten
            N = T * E
            obs = obs.reshape(N, *buf_i.spec.obs_shape)
            acts = acts.reshape(N)
            logp_old = logp_old.reshape(N)
            adv = adv.reshape(N)

            idx = torch.randperm(N, device=obs.device)

            total_policy_loss = 0.0
            total_entropy = 0.0
            total_kl = 0.0
            total_actor_loss = 0.0
            steps = 0

            for start in range(0, N, self.batch_size):
                take = idx[start:start + self.batch_size]
                batch_obs = obs[take]
                batch_act = acts[take]
                batch_logp_old = logp_old[take]
                batch_adv = adv[take]

                logits = actor(batch_obs)                          # (B, A)
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(batch_act)                    # (B,)
                entropy = dist.entropy().mean()

                with torch.no_grad():
                    approx_kl = (batch_logp_old - logp).mean()

                # PPO objective
                ratio = torch.exp(logp - batch_logp_old)
                unclipped = ratio * batch_adv
                clipped = torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range) * batch_adv
                policy_loss = -torch.mean(torch.min(unclipped, clipped))

                loss = policy_loss - self.ent_coef * entropy

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), self.max_grad_norm)
                opt.step()

                total_policy_loss += float(policy_loss.item())
                total_entropy += float(entropy.item())
                total_kl += float(approx_kl.item())
                total_actor_loss += float(loss.item())
                steps += 1

                if self.target_kl and approx_kl.item() > self.target_kl:
                    break

            if steps > 0:
                total_policy_loss /= steps
                total_entropy /= steps
                total_kl /= steps
                total_actor_loss /= steps

            return total_policy_loss, total_entropy, total_kl, total_actor_loss

        # ------------ epochs loop ------------
        for _ in range(self.n_epochs):
            # critic against mean of per-agent returns
            critic_loss_val = _critic_epoch_update()

            if not freeze_actors:
                for i in range(P):
                    pl, ent, kl, al = _actor_epoch_update(i)
                    policy_losses[i] = pl
                    entropies[i]     = ent
                    kls[i]           = kl
                    actor_losses[i]  = al
        
        return LearnerStats(
            actor_losses=tuple(actor_losses),
            policy_losses=tuple(policy_losses),
            entropies=tuple(entropies),
            kls=tuple(kls),
            critic_loss=float(critic_loss_val),
        )

    def update_happo_per_agent(self, buf_i: PerAgentRolloutBuffer, freeze_actors: bool = False) -> LearnerStats:
        """
        HAPPO-style PPO update using a per-agent rollout buffer:
        - Critic stays centralized and is trained against returns_team (mean over agents).
        - Actors are updated sequentially each epoch with HAPPO importance weights M
            accumulated from previously-updated agents.
        """
        # ------------------------ DEBUG (toggle) ------------------------
        DEBUG_HAPPO = False  # set to False to disable prints
        DEBUG_MAX_SAMPLES = 4096  # subsample for stats to reduce overhead

        def _stat_tensor_1d(x: torch.Tensor, name: str) -> None:
            if not DEBUG_HAPPO:
                return
            with torch.no_grad():
                x = x.detach()
                if x.numel() == 0:
                    print(f"[HAPPO][{name}] empty")
                    return
                # subsample for speed
                if x.numel() > DEBUG_MAX_SAMPLES:
                    idx_s = torch.randint(0, x.numel(), (DEBUG_MAX_SAMPLES,), device=x.device)
                    xs = x.view(-1)[idx_s]
                else:
                    xs = x.view(-1)

                finite = torch.isfinite(xs)
                xs_f = xs[finite]
                if xs_f.numel() == 0:
                    print(f"[HAPPO][{name}] no finite values (nan/inf present)")
                    return

                # Quantiles are very diagnostic for weight collapse/explosion
                q01 = torch.quantile(xs_f, 0.01).item()
                q50 = torch.quantile(xs_f, 0.50).item()
                q99 = torch.quantile(xs_f, 0.99).item()
                print(
                    f"[HAPPO][{name}] "
                    f"mean={xs_f.mean().item():.6g} std={xs_f.std(unbiased=False).item():.6g} "
                    f"min={xs_f.min().item():.6g} p01={q01:.6g} p50={q50:.6g} p99={q99:.6g} max={xs_f.max().item():.6g} "
                    f"finite={int(xs_f.numel())}/{int(xs.numel())}"
                )

        T, E, P = buf_i.spec.n_steps, buf_i.spec.n_envs, buf_i.spec.num_players
        assert P == self.num_players, f"buffer players {P} != learner players {self.num_players}"
        N = T * E

        policy_losses = [0.0] * P
        entropies = [0.0] * P
        kls = [0.0] * P
        actor_losses = [0.0] * P
        critic_loss_val = 0.0

        # -------- critic update (same target as update_per_agent) --------
        def _critic_epoch_update() -> float:
            obs_list = []
            for i in range(P):
                oi = buf_i.obs[:, :, i].reshape(N, *buf_i.spec.obs_shape)
                obs_list.append(oi)

            target_mean = buf_i.returns_team.reshape(N)  # already mean-reduced and computed upstream
            idx = torch.randperm(N, device=target_mean.device)

            total_loss = 0.0
            steps = 0
            for start in range(0, N, self.batch_size):
                take = idx[start:start + self.batch_size]
                batch_obs_list = [oi[take] for oi in obs_list]
                target = target_mean[take].unsqueeze(-1)  # (B,1)

                values = self.critic(batch_obs_list)      # (B,1)
                loss = F.mse_loss(values, target)

                self.opt_critic.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.opt_critic.step()

                total_loss += float(loss.item())
                steps += 1

            return total_loss / steps if steps > 0 else 0.0

        # ------------------------ HAPPO actor update ------------------------
        for epoch in range(self.n_epochs):
            critic_loss_val = _critic_epoch_update()
            if DEBUG_HAPPO:
                print(f"[HAPPO] epoch={epoch} critic_loss={critic_loss_val:.6g} N={N} batch_size={self.batch_size}")

            if freeze_actors:
                continue

            # Shared sample order for this epoch (required for shared M alignment)
            idx = torch.randperm(N, device=buf_i.obs.device)

            # HAPPO agent update order (shuffle each epoch)
            agent_order = torch.randperm(P, device=buf_i.obs.device).tolist()
            if DEBUG_HAPPO:
                print(f"[HAPPO] epoch={epoch} agent_order={agent_order}")

            # HAPPO cumulative importance weights over samples (N,)
            M = torch.ones((N,), dtype=torch.float32, device=buf_i.obs.device)
            _stat_tensor_1d(M, f"epoch{epoch}/M_init")

            for actor_idx in agent_order:
                actor = self.actors[actor_idx]
                opt = self.opt_actors[actor_idx]

                obs_all = buf_i.obs[:, :, actor_idx].reshape(N, *buf_i.spec.obs_shape)         # (N,*O)
                act_all = buf_i.actions[:, :, actor_idx].reshape(N)                            # (N,)
                logp_old_all = buf_i.logp[:, :, actor_idx].reshape(N)                          # (N,)
                adv_all = buf_i.advantages_i[:, :, actor_idx].reshape(N)                       # (N,)

                if DEBUG_HAPPO:
                    _stat_tensor_1d(adv_all, f"epoch{epoch}/agent{actor_idx}/adv")
                    _stat_tensor_1d(M, f"epoch{epoch}/agent{actor_idx}/M_before")

                total_pl = 0.0
                total_ent = 0.0
                total_kl = 0.0
                total_al = 0.0
                steps = 0

                for start in range(0, N, self.batch_size):
                    take = idx[start:start + self.batch_size]

                    batch_obs = obs_all[take]
                    batch_act = act_all[take]
                    batch_logp_old = logp_old_all[take]
                    batch_adv = adv_all[take]
                    batch_M = M[take]

                    logits = actor(batch_obs)  # (B,A)
                    dist = torch.distributions.Categorical(logits=logits)
                    logp_new = dist.log_prob(batch_act)  # (B,)
                    entropy = dist.entropy().mean()

                    with torch.no_grad():
                        approx_kl = (batch_logp_old - logp_new).mean()

                    # Per-agent PPO ratio (clip on ratio), then weight by HAPPO M
                    ratio = torch.exp(logp_new - batch_logp_old)  # (B,)
                    ratio_clipped = torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range)
                    surrogate = torch.min(ratio * batch_adv, ratio_clipped * batch_adv)  # (B,)
                    obj = (batch_M * surrogate).mean()
                    policy_loss = -obj

                    loss = policy_loss - self.ent_coef * entropy

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), self.max_grad_norm)
                    opt.step()

                    total_pl += float(policy_loss.item())
                    total_ent += float(entropy.item())
                    total_kl += float(approx_kl.item())
                    total_al += float(loss.item())
                    steps += 1

                    # Update M using the *post-update* policy for this actor on the same samples
                    with torch.no_grad():
                        logits_post = actor(batch_obs)
                        dist_post = torch.distributions.Categorical(logits=logits_post)
                        logp_post = dist_post.log_prob(batch_act)
                        ratio_post = torch.exp(logp_post - batch_logp_old).clamp_min(1e-8)

                        if DEBUG_HAPPO and steps == 1:
                            # print ratio stats only on first minibatch per agent (reduce spam)
                            _stat_tensor_1d(ratio,      f"epoch{epoch}/agent{actor_idx}/ratio_pre_mb0")
                            _stat_tensor_1d(ratio_post, f"epoch{epoch}/agent{actor_idx}/ratio_post_mb0")

                        M[take] = batch_M * ratio_post

                    if self.target_kl and approx_kl.item() > self.target_kl:
                        if DEBUG_HAPPO:
                            print(
                                f"[HAPPO] epoch={epoch} agent={actor_idx} early_stop "
                                f"mb={steps} approx_kl={approx_kl.item():.6g} > target_kl={self.target_kl}"
                            )
                        break

                if steps > 0:
                    total_pl /= steps
                    total_ent /= steps
                    total_kl /= steps
                    total_al /= steps

                policy_losses[actor_idx] = total_pl
                entropies[actor_idx] = total_ent
                kls[actor_idx] = total_kl
                actor_losses[actor_idx] = total_al

                if DEBUG_HAPPO:
                    print(
                        f"[HAPPO] epoch={epoch} agent={actor_idx} "
                        f"policy_loss={total_pl:.6g} entropy={total_ent:.6g} kl={total_kl:.6g} actor_loss={total_al:.6g}"
                    )
                    _stat_tensor_1d(M, f"epoch{epoch}/agent{actor_idx}/M_after")

            if DEBUG_HAPPO:
                _stat_tensor_1d(M, f"epoch{epoch}/M_final")

        return LearnerStats(
            actor_losses=tuple(actor_losses),
            policy_losses=tuple(policy_losses),
            entropies=tuple(entropies),
            kls=tuple(kls),
            critic_loss=float(critic_loss_val),
        )


    # ---------------------------
    # Internal helpers
    # ---------------------------
    def _update_actor(self, buf: CTDERolloutBuffer, *, actor_idx: int) -> Tuple[float, float, float, float]:
        """
        One actor PPO update over all its samples.
        Returns (policy_loss, entropy, approx_kl, total_actor_loss).
        """
        actor = self.actors[actor_idx]
        opt = self.opt_actors[actor_idx]

        T, E, P = buf.spec.n_steps, buf.spec.n_envs, buf.spec.num_players
        assert actor_idx < P

        # Flatten this actor's slices to N = T*E
        obs = buf.obs[:, :, actor_idx]          # (T, E, W,H,C)
        acts = buf.actions[:, :, actor_idx]     # (T, E)
        logp_old = buf.logp[:, :, actor_idx]    # (T, E)

        # Broadcast joint adv/ret to this actor
        adv = buf.advantages                     # (T, E)
        ret = buf.returns                        # (T, E)

        # Flatten to (N, ...)
        N = T * E
        obs = obs.reshape(N, *buf.spec.obs_shape)
        acts = acts.reshape(N)
        logp_old = logp_old.reshape(N)
        adv = adv.reshape(N)
        ret = ret.reshape(N)

        # Shuffled indices for minibatches
        idx = torch.randperm(N, device=obs.device)

        total_policy_loss = 0.0
        total_entropy = 0.0
        total_kl = 0.0
        total_actor_loss = 0.0
        steps = 0

        for start in range(0, N, self.batch_size):
            take = idx[start:start + self.batch_size]
            batch_obs = obs[take]
            batch_act = acts[take]
            batch_logp_old = logp_old[take]
            batch_adv = adv[take]

            logits = actor(batch_obs)                          # (B, A)
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(batch_act)                    # (B,)
            entropy = dist.entropy().mean()

            with torch.no_grad():
                approx_kl = (batch_logp_old - logp).mean()

            # PPO clipped objective
            ratio = torch.exp(logp - batch_logp_old)           # (B,)
            unclipped = ratio * batch_adv
            clipped = torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range) * batch_adv
            policy_loss = -torch.mean(torch.min(unclipped, clipped))

            # Combine losses
            loss = policy_loss - self.ent_coef * entropy

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), self.max_grad_norm)
            opt.step()

            total_policy_loss += float(policy_loss.item())
            total_entropy += float(entropy.item())
            total_kl += float(approx_kl.item())
            total_actor_loss += float(loss.item())
            steps += 1
            
            # early stop if policy update is too large
            if self.target_kl and approx_kl.item() > self.target_kl:
                break

        # Averages over minibatches
        if steps > 0:
            total_policy_loss /= steps
            total_entropy /= steps
            total_kl /= steps
            total_actor_loss /= steps

        return total_policy_loss, total_entropy, total_kl, total_actor_loss

    def _update_critic(self, buf: CTDERolloutBuffer) -> float:
        """
        Central critic update over joint observations vs. returns.
        """
        T, E, P = buf.spec.n_steps, buf.spec.n_envs, buf.spec.num_players
        N = T * E

        # Prepare flattened (N, W,H,C) for each agent
        obs_list: List[torch.Tensor] = []
        for i in range(P):
            oi = buf.obs[:, :, i].reshape(N, *buf.spec.obs_shape)
            obs_list.append(oi)

        returns = buf.returns.reshape(N)  # (N,)

        # Shuffled indices for minibatches
        idx = torch.randperm(N, device=returns.device)

        total_loss = 0.0
        steps = 0

        for start in range(0, N, self.batch_size):
            take = idx[start:start + self.batch_size]
            batch_obs_list = [oi[take] for oi in obs_list]
            target = returns[take].unsqueeze(-1)  # (B,1)

            values = self.critic(batch_obs_list)  # (B,1)
            loss = F.mse_loss(values, target)

            self.opt_critic.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.opt_critic.step()

            total_loss += float(loss.item())
            steps += 1

        if steps > 0:
            total_loss /= steps
        return total_loss
