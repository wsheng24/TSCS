from __future__ import annotations


def build_update_message(*, update: int, global_steps: int, rollout_stats, ppo_stats) -> str:
    return (
        f"[update {update}] steps={global_steps} "
        f"env_reward={rollout_stats.mean_env_reward:.3f} "
        f"ep_return={rollout_stats.ep_return_mean:.3f} "
        f"done_mean={rollout_stats.mean_done:.3f} "
        f"partner_resamples={rollout_stats.partner_resamples} "
        f"actor_loss={ppo_stats.actor_loss:.4f} "
        f"critic_loss={ppo_stats.critic_loss:.4f} "
        f"entropy={ppo_stats.entropy:.4f} "
        f"kl={ppo_stats.kl:.5f}"
    )
