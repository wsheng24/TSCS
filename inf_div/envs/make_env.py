from __future__ import annotations

from typing import Tuple

import numpy as np
import torch

from ..config import Config
from envs.overcooked_env import OvercookedMadrona, get_base_layout_params


def make_vec_env(cfg: Config) -> OvercookedMadrona:
    """
    Create the vectorized OvercookedMadrona env with the locked ISCS+MEP contract.
    """
    assert cfg.env.horizon == 400, "Horizon must be 400."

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
        ego_agent_idx=0,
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


def check_layout_players(layout: str, num_players: int) -> None:
    """Raise ValueError if the layout's player count differs from num_players."""
    layout_players = get_base_layout_params(layout, horizon=1)["num_players"]
    if layout_players != num_players:
        raise ValueError(
            f"Layout '{layout}' has {layout_players} players, but {num_players} agents were given."
        )


def resolve_num_players(layout: str, num_players: int | None) -> int:
    """Return the layout's player count, or num_players after checking it against the layout."""
    if num_players is None:
        return get_base_layout_params(layout, horizon=1)["num_players"]
    check_layout_players(layout, num_players)
    return num_players


def spaces_summary(env: OvercookedMadrona) -> Tuple[tuple, int]:
    return tuple(env.observation_space.shape), env.action_space.n
