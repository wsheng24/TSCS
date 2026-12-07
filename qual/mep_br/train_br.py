from __future__ import annotations

import argparse
import sys
from pathlib import Path
from pprint import pformat

import torch
from torch.utils.tensorboard import SummaryWriter

from ctde.core.nets import CentralCritic
from inf_div.envs.make_env import resolve_num_players

from qual.core.paths import write_json
from qual.core.ppo_update import TargetAgentPPO
from qual.envs.make_env import make_vec_env, spaces_summary

from .config_br import DEFAULT_LAYOUT, make_default_config
from .core.checkpointing import save_actor_snapshot, save_latest_checkpoint
from .core.logging import build_update_message
from qual.core.partner_pool import build_partner_pool, summarize_partner_pool
from .core.policy import PlainActor
from .core.rollout import BRRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plain PPO best-response training against frozen MEP partners")
    parser.add_argument("--layout", type=str, default=DEFAULT_LAYOUT)
    parser.add_argument("--num-players", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--gpu-id", type=int, default=None)
    parser.add_argument("--target-agent-idx", type=int, default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--pool-root", type=Path, default=None, help="MEP-only pool. Default: runs/mep_pool/<layout>.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = make_default_config(
        layout=args.layout,
        num_players=resolve_num_players(args.layout, args.num_players),
        seed=args.seed,
        gpu_id=args.gpu_id,
        target_agent_idx=args.target_agent_idx,
        total_steps=args.total_steps,
        original_data_root=args.pool_root,
    )

    run_dir = Path(cfg.train.run_dir(cfg.env))
    ckpt_dir = run_dir / "checkpoints"
    log_dir = run_dir / "logs"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))
    write_json(run_dir / "config_snapshot.json", cfg.to_dict())

    device = torch.device(f"cuda:{cfg.env.gpu_id}" if torch.cuda.is_available() else "cpu")
    partner_pool = build_partner_pool(
        cfg.partner_pool.original_data_root,
        target_agent_idx=cfg.train.target_agent_idx,
        num_players=cfg.env.num_players,
    )

    env = make_vec_env(cfg)
    obs_shape, action_dim = spaces_summary(env)
    actor = PlainActor(obs_shape=obs_shape, action_dim=action_dim).to(device)
    critic = CentralCritic(obs_shape=obs_shape, num_players=cfg.env.num_players).to(device)

    runner = BRRunner(
        cfg=cfg,
        env=env,
        target_actor=actor,
        critic=critic,
        partner_pool=partner_pool,
        device=device,
    )
    ppo = TargetAgentPPO(
        actor=actor,
        critic=critic,
        ppo_cfg=cfg.ppo,
        target_agent_idx=cfg.train.target_agent_idx,
        device=device,
    )

    print("[config]\n" + pformat(cfg.to_dict()))
    sys.stdout.flush()

    global_steps = 0
    global_updates = 0
    updates_total = cfg.train.updates_total(cfg.env, cfg.ppo)

    while global_updates < updates_total:
        rollout_buf, rollout_stats = runner.collect_rollout()
        last_obs_epwhc = runner.stack_obs(runner.curr_obs_list)
        last_v = critic([last_obs_epwhc[:, i, ...] for i in range(cfg.env.num_players)]).squeeze(-1)
        rollout_buf.compute_gae(last_values=last_v, gamma=cfg.ppo.gamma, lam=cfg.ppo.gae_lambda)

        ppo_stats = ppo.update(rollout_buf)
        global_updates += 1
        global_steps += cfg.env.n_envs * cfg.ppo.n_steps

        if global_updates % cfg.train.log_every_updates == 0:
            msg = build_update_message(
                update=global_updates,
                global_steps=global_steps,
                rollout_stats=rollout_stats,
                ppo_stats=ppo_stats,
            )
            print(msg)
            sys.stdout.flush()

            writer.add_scalar("reward/env_mean", rollout_stats.mean_env_reward, global_steps)
            writer.add_scalar("reward/ep_return_mean", rollout_stats.ep_return_mean, global_steps)
            writer.add_scalar("reward/done_mean", rollout_stats.mean_done, global_steps)
            writer.add_scalar("ppo/actor_loss", ppo_stats.actor_loss, global_steps)
            writer.add_scalar("ppo/policy_loss", ppo_stats.policy_loss, global_steps)
            writer.add_scalar("ppo/entropy", ppo_stats.entropy, global_steps)
            writer.add_scalar("ppo/critic_loss", ppo_stats.critic_loss, global_steps)
            writer.add_scalar("ppo/kl", ppo_stats.kl, global_steps)

        if global_updates % cfg.train.snapshot_every_updates == 0:
            save_actor_snapshot(directory=ckpt_dir, actor=actor, update_tag=f"upd{global_updates:04d}")

        save_latest_checkpoint(
            path=ckpt_dir / "latest_resume.pt",
            cfg_dict=cfg.to_dict(),
            actor=actor,
            critic=critic,
            opt_actor=ppo.opt_actor,
            opt_critic=ppo.opt_critic,
            global_steps=global_steps,
            global_updates=global_updates,
            partner_pool_meta={
                "source_root": str(cfg.partner_pool.original_data_root),
                "size": len(partner_pool),
                "by_seed": summarize_partner_pool(partner_pool),
            },
        )

    writer.close()
    env.close()


if __name__ == "__main__":
    main()
