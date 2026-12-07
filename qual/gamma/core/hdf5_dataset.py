from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from qual.core.paths import repo_path


class GammaHDF5Dataset(Dataset):
    """
    HDF5 reader for independent-agent GAMMA VAE training.

    The file stores team trajectories as [N, T, P, *obs_shape]. This dataset
    exposes independent per-agent samples, so __len__ is N * P and a sample maps
    to one trajectory plus one agent slot.
    """

    def __init__(
        self,
        dataset_path: str | Path,
        *,
        split: str,
        chunk_length: int,
        random_chunks: bool = True,
        require_masks: bool = False,
    ) -> None:
        self.dataset_path = repo_path(dataset_path)
        self.split = split
        self.chunk_length = int(chunk_length)
        self.random_chunks = random_chunks
        self.require_masks = require_masks

        self._file = None
        self._split_group = None

        import h5py

        with h5py.File(self.dataset_path, "r") as h5_file:
            if split not in h5_file:
                raise KeyError(f"Split '{split}' not found in {self.dataset_path}")
            group = h5_file[split]
            self._metadata = self._read_metadata(h5_file)
            self.num_trajectories = int(group["obs"].shape[0])
            self.episode_length = int(group["obs"].shape[1])
            self.num_players = int(group["obs"].shape[2])
            self.obs_shape = tuple(int(dim) for dim in group["obs"].shape[3:])
            self.has_masks = "masks" in group
            self.has_dones = "dones" in group

        if self.num_trajectories <= 0:
            raise ValueError(f"Split '{split}' is empty in {self.dataset_path}")
        if self.num_players <= 0:
            raise ValueError("num_players must be positive.")
        if not (0 < self.chunk_length <= self.episode_length):
            raise ValueError(
                f"chunk_length must be in (0, {self.episode_length}], got {self.chunk_length}"
            )
        if require_masks and not self.has_masks:
            raise ValueError(f"Split '{split}' does not contain masks.")

        self._chunk_starts = np.zeros((self.num_trajectories, self.num_players), dtype=np.int64)
        self.reset()

    @staticmethod
    def _read_metadata(h5_file: Any) -> dict[str, Any]:
        raw = h5_file.attrs.get("metadata_json")
        if raw is None:
            return {}
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(str(raw))

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    @property
    def observation_layout(self) -> Optional[str]:
        return self.metadata.get("observation_layout")

    @property
    def action_dim(self) -> Optional[int]:
        value = self.metadata.get("action_dim")
        return None if value is None else int(value)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
            self._split_group = None

    def __del__(self) -> None:
        self.close()

    def _ensure_open(self) -> Any:
        if self._file is None:
            import h5py

            self._file = h5py.File(self.dataset_path, "r")
            self._split_group = self._file[self.split]
        return self._split_group

    def _valid_starts_for(self, trajectory_idx: int) -> np.ndarray:
        max_start = self.episode_length - self.chunk_length
        if max_start == 0:
            return np.array([0], dtype=np.int64)

        group = self._ensure_open()
        if not self.has_masks:
            return np.arange(max_start + 1, dtype=np.int64)

        masks = np.asarray(group["masks"][trajectory_idx], dtype=np.float32)
        valid = []
        for start in range(max_start + 1):
            chunk_mask = masks[start : start + self.chunk_length]
            if float(chunk_mask.sum()) > 0.0:
                valid.append(start)
        if not valid:
            return np.array([0], dtype=np.int64)
        return np.asarray(valid, dtype=np.int64)

    def reset(self) -> None:
        for trajectory_idx in range(self.num_trajectories):
            starts = self._valid_starts_for(trajectory_idx)
            if self.random_chunks:
                chosen = int(np.random.choice(starts))
            else:
                chosen = int(starts[0])
            self._chunk_starts[trajectory_idx, :] = chosen

    def __len__(self) -> int:
        return self.num_trajectories * self.num_players

    def _unflatten_index(self, idx: int) -> tuple[int, int]:
        if idx < 0:
            idx += len(self)
        if not (0 <= idx < len(self)):
            raise IndexError(idx)
        trajectory_idx = idx // self.num_players
        agent_idx = idx % self.num_players
        return trajectory_idx, agent_idx

    def policy_metadata(self, policy_id: int) -> dict[str, Any]:
        policy_map = self.metadata.get("policy_id_map", {})
        return policy_map.get(str(int(policy_id)), {})

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        group = self._ensure_open()
        trajectory_idx, agent_idx = self._unflatten_index(idx)
        start = int(self._chunk_starts[trajectory_idx, agent_idx])
        end = start + self.chunk_length

        obs = group["obs"][trajectory_idx, start:end, agent_idx]
        actions = group["actions"][trajectory_idx, start:end, agent_idx, 0]
        policy_id = group["policy_id"][trajectory_idx, agent_idx]
        if self.has_masks:
            mask = group["masks"][trajectory_idx, start:end]
        else:
            mask = np.ones((self.chunk_length,), dtype=np.float32)

        return {
            "obs": torch.as_tensor(np.asarray(obs), dtype=torch.float32),
            "actions": torch.as_tensor(np.asarray(actions), dtype=torch.long),
            "mask": torch.as_tensor(np.asarray(mask), dtype=torch.float32),
            "policy_id": torch.as_tensor(int(policy_id), dtype=torch.long),
            "agent_idx": torch.as_tensor(agent_idx, dtype=torch.long),
            "trajectory_idx": torch.as_tensor(trajectory_idx, dtype=torch.long),
            "chunk_start": torch.as_tensor(start, dtype=torch.long),
        }
