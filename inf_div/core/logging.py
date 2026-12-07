from __future__ import annotations

from typing import Dict

from torch.utils.tensorboard import SummaryWriter

from ctde.core.learner import LearnerStats
from ctde.core.utils import format_stats

from .population_manager import PopulationManager
from .population_runner import PopulationRolloutStats
from .team_bundle import TeamBundle


def build_update_message(
    *,
    global_updates: int,
    global_steps: int,
    active_team: TeamBundle,
    manager: PopulationManager,
    rollout: PopulationRolloutStats,
    learner: LearnerStats,
    collect_s: float,
    update_s: float,
    steps_per_update: int,
) -> str:
    ppo_stats: Dict[str, float] = {}
    for i in range(active_team.num_players):
        ppo_stats[f"actor_loss{i}"] = learner.actor_losses[i]
        ppo_stats[f"policy_loss{i}"] = learner.policy_losses[i]
        ppo_stats[f"entropy{i}"] = learner.entropies[i]
        ppo_stats[f"kl{i}"] = learner.kls[i]

    return format_stats(
        f"[upd {global_updates}]",
        {
            "steps_global": float(global_steps),
            "active_team": float(active_team.team_id),
            "team_steps": float(active_team.progress.env_steps_completed),
            "cycle": float(manager.current_cycle),
            "mean_reward": rollout.mean_reward,
            "mean_reward_env": rollout.mean_reward_env,
            "mean_done": rollout.mean_done,
            "ep_return_mean": rollout.ep_return_mean,
            "mean_iscs": rollout.mean_iscs,
            "iscs_loss": rollout.iscs_loss,
            "iscs_acc": rollout.iscs_acc,
            "mean_mep": rollout.mean_mep,
            "critic_loss": learner.critic_loss,
            **ppo_stats,
            "t_collect": collect_s,
            "t_update": update_s,
            "fps_env": steps_per_update / max(1e-6, collect_s),
        },
    )


def write_update_scalars(
    *,
    writer: SummaryWriter,
    global_steps: int,
    active_team: TeamBundle,
    manager: PopulationManager,
    rollout: PopulationRolloutStats,
    learner: LearnerStats,
    collect_s: float,
    update_s: float,
    steps_per_update: int,
) -> None:
    writer.add_scalar("population/active_team", active_team.team_id, global_steps)
    writer.add_scalar("population/current_cycle", manager.current_cycle, global_steps)
    writer.add_scalar("reward/mean_used", rollout.mean_reward, global_steps)
    writer.add_scalar("reward/mean_env", rollout.mean_reward_env, global_steps)
    writer.add_scalar("reward/ep_return_mean", rollout.ep_return_mean, global_steps)
    writer.add_scalar("intrinsic/iscs_mean", rollout.mean_iscs, global_steps)
    writer.add_scalar("intrinsic/mep_mean", rollout.mean_mep, global_steps)
    writer.add_scalar("iscs/loss", rollout.iscs_loss, global_steps)
    writer.add_scalar("iscs/acc", rollout.iscs_acc, global_steps)
    writer.add_scalar("ppo/critic_loss", learner.critic_loss, global_steps)
    writer.add_scalar("timing/collect_s", collect_s, global_steps)
    writer.add_scalar("timing/update_s", update_s, global_steps)
    writer.add_scalar("timing/fps_env", steps_per_update / max(1e-6, collect_s), global_steps)

    for i in range(active_team.num_players):
        writer.add_scalar(f"ppo/actor{i}/actor_loss", learner.actor_losses[i], global_steps)
        writer.add_scalar(f"ppo/actor{i}/policy_loss", learner.policy_losses[i], global_steps)
        writer.add_scalar(f"ppo/actor{i}/entropy", learner.entropies[i], global_steps)
        writer.add_scalar(f"ppo/actor{i}/kl", learner.kls[i], global_steps)
        writer.add_scalar(
            f"population/team{active_team.team_id}/ppo/actor{i}/entropy",
            learner.entropies[i],
            active_team.progress.env_steps_completed,
        )


def write_team_progress_scalars(
    *,
    writer: SummaryWriter,
    manager: PopulationManager,
    global_steps: int,
) -> None:
    summary = manager.progress_summary()
    for team_id, steps_done in summary["team_steps_completed"].items():
        writer.add_scalar(f"population/team{team_id}/steps_completed", steps_done, global_steps)
    for team_id, chunks_done in summary["team_chunks_completed"].items():
        writer.add_scalar(f"population/team{team_id}/chunks_completed", chunks_done, global_steps)
