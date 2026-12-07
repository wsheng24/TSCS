from __future__ import annotations

from typing import Iterable, List

import torch

from .team_bundle import TeamBundle


def _resolve_population_teams(
    *,
    active_team: TeamBundle,
    live_teams: Iterable[TeamBundle],
    include_self_in_population_mean: bool,
) -> list[TeamBundle]:
    teams = list(live_teams)
    if include_self_in_population_mean:
        filtered = teams
    else:
        filtered = [team for team in teams if team.team_id != active_team.team_id]
    assert len(filtered) > 0, "population mean team set must be non-empty"
    return filtered


@torch.no_grad()
def compute_live_population_mep_reward(
    *,
    active_team: TeamBundle,
    live_teams: Iterable[TeamBundle],
    obs_epwhc: torch.Tensor,
    actions_ep: torch.Tensor,
    epsilon: float,
    include_self_in_population_mean: bool = True,
) -> torch.Tensor:
    """
    Compute slot-wise live-population MEP reward for one active team.

    Args:
        active_team:
            The team that produced `obs_epwhc` and `actions_ep`.
        live_teams:
            All live teams in the population. For the first implementation,
            the active team is included in the slot-wise mean.
        obs_epwhc:
            Tensor of shape (E, P, W, H, C) for the active team observations.
        actions_ep:
            Tensor of shape (E, P) for the active team's sampled actions.
        epsilon:
            Stability clamp used inside `-log(max(pi_bar, epsilon))`.
        include_self_in_population_mean:
            Whether to include the active team in the slot-wise population mean.

    Returns:
        Tensor of shape (E, P) containing per-agent MEP rewards.
    """
    assert epsilon > 0.0, "epsilon must be > 0."

    teams = _resolve_population_teams(
        active_team=active_team,
        live_teams=live_teams,
        include_self_in_population_mean=include_self_in_population_mean,
    )

    device = active_team.device
    obs = obs_epwhc.to(device=device, dtype=torch.float32)
    actions = actions_ep.to(device=device, dtype=torch.long)

    if obs.dim() != 5:
        raise ValueError(f"expected obs_epwhc to have 5 dims (E,P,W,H,C), got shape {tuple(obs.shape)}")
    if actions.dim() != 2:
        raise ValueError(f"expected actions_ep to have 2 dims (E,P), got shape {tuple(actions.shape)}")

    n_envs, num_players = actions.shape
    if obs.shape[0] != n_envs or obs.shape[1] != num_players:
        raise ValueError(
            "observation/action shape mismatch: "
            f"obs shape {tuple(obs.shape)} vs actions shape {tuple(actions.shape)}"
        )
    if num_players != active_team.num_players:
        raise ValueError(
            f"num_players mismatch: active_team has {active_team.num_players}, actions have {num_players}"
        )

    reward_ep = torch.empty((n_envs, num_players), dtype=torch.float32, device=device)

    for slot_idx in range(num_players):
        obs_slot = obs[:, slot_idx, ...]  # (E, W, H, C)
        act_slot = actions[:, slot_idx]   # (E,)

        probs_sum = None
        num_teams_used = 0
        for team in teams:
            logits = team.nets.actors[slot_idx](obs_slot)
            probs = torch.softmax(logits, dim=-1)
            if probs_sum is None:
                probs_sum = probs
            else:
                probs_sum = probs_sum + probs
            num_teams_used += 1

        assert probs_sum is not None and num_teams_used > 0
        probs_mean = probs_sum / float(num_teams_used)

        chosen_prob = probs_mean.gather(1, act_slot.unsqueeze(-1)).squeeze(-1)
        chosen_prob = torch.clamp(chosen_prob, min=epsilon)
        reward_ep[:, slot_idx] = -torch.log(chosen_prob)

    return reward_ep


@torch.no_grad()
def compute_live_population_mep_reward_batch(
    *,
    active_team: TeamBundle,
    live_teams: Iterable[TeamBundle],
    obs_bpwhtc: torch.Tensor,
    actions_bp: torch.Tensor,
    epsilon: float,
    include_self_in_population_mean: bool = True,
) -> torch.Tensor:
    """
    Batched variant for flattened rollout batches.

    Args:
        obs_bpwhtc:
            Tensor of shape (B, P, W, H, C)
        actions_bp:
            Tensor of shape (B, P)

    Returns:
        Tensor of shape (B, P)
    """
    assert epsilon > 0.0, "epsilon must be > 0."

    teams = _resolve_population_teams(
        active_team=active_team,
        live_teams=live_teams,
        include_self_in_population_mean=include_self_in_population_mean,
    )

    device = active_team.device
    obs = obs_bpwhtc.to(device=device, dtype=torch.float32)
    actions = actions_bp.to(device=device, dtype=torch.long)

    if obs.dim() != 5:
        raise ValueError(f"expected obs_bpwhtc to have 5 dims (B,P,W,H,C), got shape {tuple(obs.shape)}")
    if actions.dim() != 2:
        raise ValueError(f"expected actions_bp to have 2 dims (B,P), got shape {tuple(actions.shape)}")

    batch_size, num_players = actions.shape
    if obs.shape[0] != batch_size or obs.shape[1] != num_players:
        raise ValueError(
            "observation/action shape mismatch: "
            f"obs shape {tuple(obs.shape)} vs actions shape {tuple(actions.shape)}"
        )
    if num_players != active_team.num_players:
        raise ValueError(
            f"num_players mismatch: active_team has {active_team.num_players}, actions have {num_players}"
        )

    reward_bp = torch.empty((batch_size, num_players), dtype=torch.float32, device=device)

    for slot_idx in range(num_players):
        obs_slot = obs[:, slot_idx, ...]  # (B, W, H, C)
        act_slot = actions[:, slot_idx]   # (B,)

        probs_sum = None
        num_teams_used = 0
        for team in teams:
            logits = team.nets.actors[slot_idx](obs_slot)
            probs = torch.softmax(logits, dim=-1)
            if probs_sum is None:
                probs_sum = probs
            else:
                probs_sum = probs_sum + probs
            num_teams_used += 1

        assert probs_sum is not None and num_teams_used > 0
        probs_mean = probs_sum / float(num_teams_used)

        chosen_prob = probs_mean.gather(1, act_slot.unsqueeze(-1)).squeeze(-1)
        chosen_prob = torch.clamp(chosen_prob, min=epsilon)
        reward_bp[:, slot_idx] = -torch.log(chosen_prob)

    return reward_bp


@torch.no_grad()
def compute_live_population_slot_mean_probs(
    *,
    active_team: TeamBundle,
    live_teams: Iterable[TeamBundle],
    obs_epwhc: torch.Tensor,
    include_self_in_population_mean: bool = True,
) -> List[torch.Tensor]:
    """
    Diagnostic helper that returns slot-wise live-population mean action probabilities.

    Returns:
        list of length P where each tensor has shape (E, A)
    """
    teams = _resolve_population_teams(
        active_team=active_team,
        live_teams=live_teams,
        include_self_in_population_mean=include_self_in_population_mean,
    )

    device = active_team.device
    obs = obs_epwhc.to(device=device, dtype=torch.float32)
    if obs.dim() != 5:
        raise ValueError(f"expected obs_epwhc to have 5 dims (E,P,W,H,C), got shape {tuple(obs.shape)}")

    n_envs, num_players = obs.shape[:2]
    if num_players != active_team.num_players:
        raise ValueError(
            f"num_players mismatch: active_team has {active_team.num_players}, obs have {num_players}"
        )

    mean_probs: List[torch.Tensor] = []
    for slot_idx in range(num_players):
        obs_slot = obs[:, slot_idx, ...]
        probs_sum = None
        num_teams_used = 0
        for team in teams:
            logits = team.nets.actors[slot_idx](obs_slot)
            probs = torch.softmax(logits, dim=-1)
            if probs_sum is None:
                probs_sum = probs
            else:
                probs_sum = probs_sum + probs
            num_teams_used += 1

        assert probs_sum is not None and num_teams_used > 0
        probs_mean = probs_sum / float(num_teams_used)
        assert probs_mean.shape[0] == n_envs
        mean_probs.append(probs_mean)

    return mean_probs
