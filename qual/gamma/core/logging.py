from __future__ import annotations

from typing import Optional


def _fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def build_dataset_message(
    *,
    split: str,
    group_idx: int,
    group_total: int,
    seed_id: int,
    team_id: int,
    update_id: int,
    rows_written: int,
) -> str:
    return (
        f"[gamma dataset] split={split} group={group_idx}/{group_total} "
        f"seed={seed_id} team={team_id} update={update_id} rows={rows_written}"
    )


def build_vae_epoch_message(
    *,
    epoch: int,
    epochs: int,
    train_stats: dict[str, float],
    val_stats: Optional[dict[str, float]] = None,
    test_stats: Optional[dict[str, float]] = None,
) -> str:
    parts = [
        f"[gamma vae] epoch={epoch}/{epochs}",
        "train{" + _stats_payload(train_stats) + "}",
    ]
    if val_stats is not None:
        parts.append("val{" + _stats_payload(val_stats) + "}")
    if test_stats is not None:
        parts.append("test{" + _stats_payload(test_stats) + "}")
    return " ".join(parts)


def build_gamma_update_message(
    *,
    update: int,
    global_steps: int,
    rollout_stats: object,
    ppo_stats: object,
) -> str:
    return (
        f"[gamma train] update={update} steps={global_steps} "
        f"env_r={_fmt(getattr(rollout_stats, 'mean_env_reward', 'NA'))} "
        f"ep_return={_fmt(getattr(rollout_stats, 'ep_return_mean', 'NA'))} "
        f"done={_fmt(getattr(rollout_stats, 'mean_done', 'NA'))} "
        f"actor_loss={_fmt(getattr(ppo_stats, 'actor_loss', 'NA'))} "
        f"critic_loss={_fmt(getattr(ppo_stats, 'critic_loss', 'NA'))} "
        f"entropy={_fmt(getattr(ppo_stats, 'entropy', 'NA'))} "
        f"kl={_fmt(getattr(ppo_stats, 'kl', 'NA'))}"
    )


def _stats_payload(stats: dict[str, float]) -> str:
    keys = [
        "loss",
        "log_likelihood",
        "kl",
        "kl_penalty",
        "entropy",
        "action_acc",
        "meaningful_action_acc",
    ]
    return " ".join(f"{key}={_fmt(stats[key])}" for key in keys if key in stats)
