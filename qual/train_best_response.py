from __future__ import annotations

import argparse
import sys
from pathlib import Path
from pprint import pformat

import torch
from torch.utils.tensorboard import SummaryWriter

from ctde.core.nets import CentralCritic

from inf_div.config import default_pool_root
from inf_div.envs.make_env import resolve_num_players
from qual.config import DEFAULT_LAYOUT, default_predictor_root, make_default_config
from qual.core.checkpointing import save_actor_snapshot, save_latest_checkpoint
from qual.core.latent_policy import LatentConditionedActor
from qual.core.logging import build_update_message
from qual.core.partner_pool import PartnerPool, build_partner_pool, summarize_partner_pool
from qual.core.paths import write_json
from qual.core.ppo_update import TargetAgentPPO
from qual.core.rollout import AdaptationRunner
from qual.core.quality_reward import annotate_steering_rewards
from qual.core.transformer_runtime import load_frozen_transformer_bundle
from qual.envs.make_env import make_vec_env, spaces_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase-3 team adaptation training")
    parser.add_argument("--layout", type=str, default=DEFAULT_LAYOUT)
    parser.add_argument("--num-players", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--gpu-id", type=int, default=None)
    parser.add_argument("--target-agent-idx", type=int, default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--delta", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--pool-root", type=Path, default=None, help="Stage 1 pool. Default: runs/inf_div_pool/<layout>.")
    parser.add_argument("--predictor-root", type=Path, default=None, help="Predictor folder. Default: runs/predictor/<layout>.")
    parser.add_argument(
        "--transformer-run-name",
        type=str,
        default=None,
        help="Predictor run under <predictor-root>/training_runs; required when there is more than one.",
    )
    return parser.parse_args()


def check_pool_covered(partner_pool: PartnerPool, label_names: list[str]) -> None:
    """Raise if a partner-pool team is not one of the predictor's classes."""
    pool_teams = {f"seed{s.seed_id}_team{s.team_id}" for s in partner_pool.sets}
    missing = sorted(pool_teams - set(label_names))
    if missing:
        raise ValueError(f"Predictor has no class for these partner-pool teams: {', '.join(missing)}")


def main() -> None:
    args = parse_args()
    pool_root = args.pool_root or default_pool_root(args.layout)
    predictor_root = args.predictor_root or default_predictor_root(args.layout)
    cfg = make_default_config(
        layout=args.layout,
        num_players=resolve_num_players(args.layout, args.num_players),
        seed=args.seed,
        gpu_id=args.gpu_id,
        target_agent_idx=args.target_agent_idx,
        total_steps=args.total_steps,
        delta=args.delta,
        alpha=args.alpha,
        transformer_run_name=args.transformer_run_name,
        training_runs_root=predictor_root / "training_runs",
        evaluation_summary_path=pool_root / "evaluation_summary.json",
        original_data_root=pool_root,
    )

    run_dir = Path(cfg.train.run_dir(cfg.env, cfg.steering))
    ckpt_dir = run_dir / "checkpoints"
    log_dir = run_dir / "logs"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))
    write_json(run_dir / "config_snapshot.json", cfg.to_dict())

    device = torch.device(f"cuda:{cfg.env.gpu_id}" if torch.cuda.is_available() else "cpu")
    transformer = load_frozen_transformer_bundle(
        training_runs_root=cfg.transformer.training_runs_root,
        run_name=cfg.transformer.run_name,
        checkpoint_name=cfg.transformer.checkpoint_name,
        evaluation_summary_path=cfg.transformer.evaluation_summary_path,
        device=device,
    )
    partner_pool = build_partner_pool(
        cfg.partner_pool.original_data_root,
        target_agent_idx=cfg.train.target_agent_idx,
        num_players=cfg.env.num_players,
    )
    check_pool_covered(partner_pool, transformer.label_names)

    env = make_vec_env(cfg)
    obs_shape, action_dim = spaces_summary(env)
    actor = LatentConditionedActor(
        obs_shape=obs_shape,
        latent_dim=int(transformer.model.head.in_features),
        action_dim=action_dim,
    ).to(device)
    critic = CentralCritic(obs_shape=obs_shape, num_players=cfg.env.num_players).to(device)

    runner = AdaptationRunner(
        cfg=cfg,
        env=env,
        target_actor=actor,
        critic=critic,
        transformer=transformer,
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
        steer_result = annotate_steering_rewards(
            feature_traces=rollout_buf.feature_traces,
            episode_ids=rollout_buf.episode_ids,
            env_rewards=rollout_buf.rewards_env,
            transformer=transformer,
            delta=cfg.steering.delta,
            alpha=cfg.steering.alpha,
            device=device,
        )
        rollout_buf.rewards_total.copy_(steer_result.total_reward)
        last_obs_epwhc = runner._stack_obs(runner.curr_obs_list)
        last_v = critic([last_obs_epwhc[:, i, ...] for i in range(cfg.env.num_players)]).squeeze(-1)
        rollout_buf.compute_gae(last_values=last_v, gamma=cfg.ppo.gamma, lam=cfg.ppo.gae_lambda)

        ppo_stats = ppo.update(rollout_buf)
        global_updates += 1
        global_steps += cfg.env.n_envs * cfg.ppo.n_steps

        msg = build_update_message(
            update=global_updates,
            global_steps=global_steps,
            rollout_stats=rollout_stats,
            steer_stats=steer_result.stats,
            ppo_stats=ppo_stats,
        )
        print(msg)
        sys.stdout.flush()

        writer.add_scalar("reward/env_mean", rollout_stats.mean_env_reward, global_steps)
        writer.add_scalar("reward/total_mean", steer_result.stats.mean_total_reward, global_steps)
        writer.add_scalar("reward/q_t_mean", steer_result.stats.mean_q_t, global_steps)
        writer.add_scalar("reward/q_future_valid_mean", steer_result.stats.mean_q_future_valid, global_steps)
        writer.add_scalar("reward/steer_valid_mean", steer_result.stats.mean_steer_reward_valid, global_steps)
        writer.add_scalar("reward/steer_valid_abs_mean", steer_result.stats.mean_abs_steer_reward_valid, global_steps)
        writer.add_scalar("reward/valid_future_fraction", steer_result.stats.valid_fraction, global_steps)
        writer.add_scalar("ppo/actor_loss", ppo_stats.actor_loss, global_steps)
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
            frozen_transformer_meta=transformer.metadata_dict(),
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
