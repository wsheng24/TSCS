from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch


ArrayLike = np.ndarray | torch.Tensor


@dataclass(frozen=True)
class HistorySchema:
    selected_agents: tuple[int, ...]
    feature_names: tuple[str, ...]
    max_seq_len: int

    @property
    def feature_dim(self) -> int:
        return len(self.selected_agents) * len(self.feature_names)


@dataclass(frozen=True)
class WindowBatch:
    X: torch.Tensor
    mask: torch.Tensor
    positions: list[tuple[int, int]]


@dataclass(frozen=True)
class WindowPairBatch:
    current: WindowBatch
    future: WindowBatch
    valid_future: torch.Tensor


def _to_numpy(arr: ArrayLike) -> np.ndarray:
    if isinstance(arr, np.ndarray):
        return arr
    return arr.detach().cpu().numpy()


def validate_feature_traces(
    feature_traces: dict[str, ArrayLike],
    *,
    schema: HistorySchema,
) -> tuple[int, int, int]:
    if not feature_traces:
        raise ValueError("feature_traces is empty")

    shape_ref: tuple[int, int, int] | None = None
    for feature_name in schema.feature_names:
        if feature_name not in feature_traces:
            raise KeyError(f"Missing feature trace '{feature_name}'")
        arr = _to_numpy(feature_traces[feature_name])
        if arr.ndim != 3:
            raise ValueError(
                f"Feature '{feature_name}' must have shape (T, E, P), got {arr.shape}"
            )
        if shape_ref is None:
            shape_ref = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
        elif shape_ref != (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])):
            raise ValueError(
                f"Feature '{feature_name}' shape {arr.shape} does not match {shape_ref}"
            )

    assert shape_ref is not None
    _, _, num_players = shape_ref
    for agent_idx in schema.selected_agents:
        if not (0 <= int(agent_idx) < num_players):
            raise ValueError(
                f"Selected agent {agent_idx} out of range for num_players={num_players}"
            )
    return shape_ref


def validate_episode_ids(episode_ids: ArrayLike, *, T: int, E: int) -> np.ndarray:
    ids = _to_numpy(episode_ids)
    if ids.shape != (T, E):
        raise ValueError(f"episode_ids must have shape {(T, E)}, got {ids.shape}")
    return ids.astype(np.int64, copy=False)


def build_history_window(
    feature_traces: dict[str, ArrayLike],
    episode_ids: ArrayLike,
    *,
    schema: HistorySchema,
    timestep: int,
    env_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    T, E, _ = validate_feature_traces(feature_traces, schema=schema)
    ids = validate_episode_ids(episode_ids, T=T, E=E)

    if not (0 <= timestep < T):
        raise IndexError(f"timestep {timestep} out of range [0, {T})")
    if not (0 <= env_idx < E):
        raise IndexError(f"env_idx {env_idx} out of range [0, {E})")

    current_episode = int(ids[timestep, env_idx])
    start = timestep
    while start > 0 and int(ids[start - 1, env_idx]) == current_episode:
        start -= 1

    history_start = max(start, timestep + 1 - schema.max_seq_len)
    history_indices = list(range(history_start, timestep + 1))
    history_len = len(history_indices)

    seq = np.zeros((schema.max_seq_len, schema.feature_dim), dtype=np.int16)
    mask = np.zeros((schema.max_seq_len,), dtype=np.int8)
    dest_start = schema.max_seq_len - history_len

    np_features = {name: _to_numpy(feature_traces[name]) for name in schema.feature_names}
    for rel_t, src_t in enumerate(history_indices):
        flat_features: list[int] = []
        for agent_idx in schema.selected_agents:
            for feature_name in schema.feature_names:
                flat_features.append(int(np_features[feature_name][src_t, env_idx, agent_idx]))
        seq[dest_start + rel_t] = np.asarray(flat_features, dtype=np.int16)
    mask[dest_start:] = 1
    return seq, mask


def build_window_batch(
    feature_traces: dict[str, ArrayLike],
    episode_ids: ArrayLike,
    *,
    schema: HistorySchema,
    positions: Iterable[tuple[int, int]],
    device: torch.device | str = "cpu",
) -> WindowBatch:
    pos_list = list(positions)
    X_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    for timestep, env_idx in pos_list:
        seq, mask = build_history_window(
            feature_traces,
            episode_ids,
            schema=schema,
            timestep=int(timestep),
            env_idx=int(env_idx),
        )
        X_list.append(seq)
        mask_list.append(mask)

    if X_list:
        X = torch.from_numpy(np.stack(X_list, axis=0).astype(np.float32, copy=False)).to(device)
        mask = torch.from_numpy(np.stack(mask_list, axis=0).astype(np.int64, copy=False)).to(device)
    else:
        X = torch.empty((0, schema.max_seq_len, schema.feature_dim), dtype=torch.float32, device=device)
        mask = torch.empty((0, schema.max_seq_len), dtype=torch.int64, device=device)
    return WindowBatch(X=X, mask=mask, positions=pos_list)


def valid_future_mask(episode_ids: ArrayLike, *, delta: int) -> np.ndarray:
    ids = _to_numpy(episode_ids).astype(np.int64, copy=False)
    if ids.ndim != 2:
        raise ValueError(f"episode_ids must have shape (T, E), got {ids.shape}")
    if delta <= 0:
        raise ValueError("delta must be positive")

    T, E = ids.shape
    valid = np.zeros((T, E), dtype=np.bool_)
    if delta >= T:
        return valid

    valid[:-delta] = ids[:-delta] == ids[delta:]
    return valid


def build_window_pair_batch(
    feature_traces: dict[str, ArrayLike],
    episode_ids: ArrayLike,
    *,
    schema: HistorySchema,
    delta: int,
    device: torch.device | str = "cpu",
) -> WindowPairBatch:
    T, E, _ = validate_feature_traces(feature_traces, schema=schema)
    ids = validate_episode_ids(episode_ids, T=T, E=E)
    valid_future = valid_future_mask(ids, delta=delta)

    positions = [(t, e) for t in range(T) for e in range(E)]
    future_positions = [((t + delta), e) if valid_future[t, e] else (t, e) for t, e in positions]

    current_batch = build_window_batch(
        feature_traces,
        ids,
        schema=schema,
        positions=positions,
        device=device,
    )
    future_batch = build_window_batch(
        feature_traces,
        ids,
        schema=schema,
        positions=future_positions,
        device=device,
    )
    valid_tensor = torch.from_numpy(valid_future.reshape(T * E)).to(device)
    return WindowPairBatch(
        current=current_batch,
        future=future_batch,
        valid_future=valid_tensor,
    )
