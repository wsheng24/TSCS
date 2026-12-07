from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .history import HistorySchema, build_window_pair_batch, validate_feature_traces
from .transformer_runtime import FrozenTransformerBundle


@dataclass(frozen=True)
class SteeringRewardStats:
    mean_q_t: float
    mean_q_future_valid: float
    mean_steer_reward_valid: float
    mean_abs_steer_reward_valid: float
    mean_total_reward: float
    valid_fraction: float


@dataclass(frozen=True)
class SteeringRewardResult:
    steer_reward: torch.Tensor
    total_reward: torch.Tensor
    q_t: torch.Tensor
    q_future: torch.Tensor
    valid_future: torch.Tensor
    stats: SteeringRewardStats


@torch.no_grad()
def annotate_steering_rewards(
    *,
    feature_traces: dict[str, np.ndarray | torch.Tensor],
    episode_ids: np.ndarray | torch.Tensor,
    env_rewards: np.ndarray | torch.Tensor,
    transformer: FrozenTransformerBundle,
    delta: int,
    alpha: float,
    device: torch.device | str = "cpu",
    inference_batch_size: int = 4096,
) -> SteeringRewardResult:
    if inference_batch_size <= 0:
        raise ValueError("inference_batch_size must be positive")

    T, E, num_players = validate_feature_traces(
        feature_traces,
        schema=HistorySchema(
            selected_agents=tuple(transformer.selected_agents),
            feature_names=tuple(transformer.feature_names),
            max_seq_len=transformer.max_seq_len,
        ),
    )
    schema = HistorySchema(
        selected_agents=tuple(transformer.selected_agents),
        feature_names=tuple(transformer.feature_names),
        max_seq_len=transformer.max_seq_len,
    )

    env_rewards_t = torch.as_tensor(env_rewards, dtype=torch.float32, device=device)
    if env_rewards_t.shape != (T, E):
        raise ValueError(f"env_rewards must have shape {(T, E)}, got {tuple(env_rewards_t.shape)}")

    pair_batch = build_window_pair_batch(
        feature_traces,
        episode_ids,
        schema=schema,
        delta=delta,
        device=device,
    )

    total_positions = T * E
    q_t_flat = torch.zeros((total_positions,), dtype=torch.float32, device=device)
    q_future_flat = torch.zeros((total_positions,), dtype=torch.float32, device=device)

    for start in range(0, total_positions, inference_batch_size):
        stop = min(start + inference_batch_size, total_positions)
        cur_x = pair_batch.current.X[start:stop]
        cur_mask = pair_batch.current.mask[start:stop]
        fut_x = pair_batch.future.X[start:stop]
        fut_mask = pair_batch.future.mask[start:stop]

        _, _, _, q_t = transformer.infer(cur_x, cur_mask)
        _, _, _, q_future = transformer.infer(fut_x, fut_mask)
        q_t_flat[start:stop] = q_t
        q_future_flat[start:stop] = q_future

    valid_flat = pair_batch.valid_future.to(dtype=torch.bool)
    steer_flat = torch.zeros_like(q_t_flat)
    steer_delta = q_future_flat[valid_flat] - q_t_flat[valid_flat]
    steer_flat[valid_flat] = torch.clamp(steer_delta, min=0.0)

    q_t = q_t_flat.view(T, E)
    q_future = q_future_flat.view(T, E)
    steer_reward = steer_flat.view(T, E)
    total_reward = env_rewards_t + alpha * steer_reward
    valid_future = valid_flat.view(T, E)

    valid_q_future = q_future[valid_future]
    valid_steer = steer_reward[valid_future]
    stats = SteeringRewardStats(
        mean_q_t=float(q_t.mean().item()) if q_t.numel() else 0.0,
        mean_q_future_valid=float(valid_q_future.mean().item()) if valid_q_future.numel() else 0.0,
        mean_steer_reward_valid=float(valid_steer.mean().item()) if valid_steer.numel() else 0.0,
        mean_abs_steer_reward_valid=float(valid_steer.abs().mean().item()) if valid_steer.numel() else 0.0,
        mean_total_reward=float(total_reward.mean().item()) if total_reward.numel() else 0.0,
        valid_fraction=float(valid_future.float().mean().item()) if valid_future.numel() else 0.0,
    )
    return SteeringRewardResult(
        steer_reward=steer_reward,
        total_reward=total_reward,
        q_t=q_t,
        q_future=q_future,
        valid_future=valid_future,
        stats=stats,
    )


def steering_result_to_dict(result: SteeringRewardResult) -> dict[str, Any]:
    return {
        "stats": {
            "mean_q_t": result.stats.mean_q_t,
            "mean_q_future_valid": result.stats.mean_q_future_valid,
            "mean_steer_reward_valid": result.stats.mean_steer_reward_valid,
            "mean_abs_steer_reward_valid": result.stats.mean_abs_steer_reward_valid,
            "mean_total_reward": result.stats.mean_total_reward,
            "valid_fraction": result.stats.valid_fraction,
        },
        "shapes": {
            "steer_reward": tuple(result.steer_reward.shape),
            "total_reward": tuple(result.total_reward.shape),
            "q_t": tuple(result.q_t.shape),
            "q_future": tuple(result.q_future.shape),
            "valid_future": tuple(result.valid_future.shape),
        },
    }
