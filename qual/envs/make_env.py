from __future__ import annotations

from typing import Tuple

import numpy as np
import torch

from envs.overcooked_env import OvercookedMadrona

from ..config import Config


def make_vec_env(cfg: Config) -> OvercookedMadrona:
    if cfg.train.seed is not None:
        np.random.seed(cfg.train.seed)
        torch.manual_seed(cfg.train.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.train.seed)

    use_cpu = not torch.cuda.is_available()
    env = OvercookedMadrona(
        layout_name=cfg.env.layout,
        num_envs=cfg.env.n_envs,
        gpu_id=cfg.env.gpu_id,
        debug_compile=True,
        use_cpu=use_cpu,
        use_env_cpu=False,
        ego_agent_idx=cfg.train.target_agent_idx,
        horizon=cfg.env.horizon,
        num_players=cfg.env.num_players,
    )
    _validate_observation_contract(env, cfg)
    return env


def _validate_observation_contract(env: OvercookedMadrona, cfg: Config) -> None:
    w, h = env.width, env.height
    c = 5 * cfg.env.num_players + 16

    space = env.observation_space
    assert tuple(space.shape) == (w, h, c), (
        f"Obs space shape mismatch: got {space.shape}, expected {(w, h, c)}"
    )

    obs_list = env.n_reset()
    assert len(obs_list) == cfg.env.num_players, (
        f"Expected {cfg.env.num_players} agent obs, got {len(obs_list)}"
    )
    for agent_obs in obs_list:
        arr = agent_obs.obs
        assert arr.shape[1:] == (w, h, c), (
            f"Per-agent obs last dims must be {(w, h, c)}, got {arr.shape[1:]}"
        )


def spaces_summary(env: OvercookedMadrona) -> Tuple[tuple, int]:
    return tuple(env.observation_space.shape), env.action_space.n
