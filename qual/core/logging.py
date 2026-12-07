from __future__ import annotations

from dataclasses import asdict


def build_update_message(*, update: int, global_steps: int, rollout_stats, steer_stats, ppo_stats) -> str:
    return (
        f"[update {update}] steps={global_steps} "
        f"env_reward={rollout_stats.mean_env_reward:.3f} "
        f"total_reward={steer_stats.mean_total_reward:.3f} "
        f"ep_return={rollout_stats.ep_return_mean:.3f} "
        f"partner_resamples={rollout_stats.partner_resamples} "
        f"valid_future={steer_stats.valid_fraction:.3f} "
        f"q_t={steer_stats.mean_q_t:.4f} "
        f"q_fut={steer_stats.mean_q_future_valid:.4f} "
        f"steer_valid={steer_stats.mean_steer_reward_valid:.4f} "
        f"abs_steer_valid={steer_stats.mean_abs_steer_reward_valid:.4f} "
        f"actor_loss={ppo_stats.actor_loss:.4f} critic_loss={ppo_stats.critic_loss:.4f} kl={ppo_stats.kl:.5f}"
    )
