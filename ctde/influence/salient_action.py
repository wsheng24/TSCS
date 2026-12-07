"""One-step lookahead scores and salient-action masks over decoded Overcooked states."""
from __future__ import annotations

import torch

from .salient_features import (
    COUNTER,
    DISH,
    DISH_SRC,
    EMPTY,
    FILLING,
    FLOOR,
    NONE,
    ONION,
    ONION_SRC,
    POT,
    READY,
    SERVING,
    SOUP,
    TOMATO,
    TOMATO_SRC,
    DecodedState,
    decode_state,
    faced_cell,
)

MAX_INGREDIENTS = 3


def move_scores(state: DecodedState) -> torch.Tensor:
    """Return the (N, P, 4) move scores: 2 if the target cell is free floor, else 0."""
    directions = torch.arange(4, device=state.pos.device)
    target = faced_cell(state.pos.unsqueeze(-1), directions, state.height)
    free = (state.terrain[target] == FLOOR) & ~_occupied(target, state.pos)
    return 2.0 * free.float()


def interact_scores(state: DecodedState) -> torch.Tensor:
    """Return the (N, P) INTERACT score of each agent, 0 if it has no effect."""
    faced = faced_cell(state.pos, state.facing, state.height)
    terrain, held = state.terrain[faced], state.held
    count, phase = state.pot_count.gather(1, faced), state.pot_phase.gather(1, faced)
    return (
        _dispenser_score(terrain, held)
        + _counter_score(terrain, held, state.counter_obj.gather(1, faced))
        + _pot_score(terrain, held, count, phase)
        + _serving_score(terrain, held)
    )


def salient_mask(state: DecodedState, tie_moves: str = "random") -> torch.Tensor:
    """Return the (N, P, 6) salient-action mask: INTERACT if it scores best, else the open moves."""
    assert tie_moves in ("random", "any"), f"unknown tie_moves: {tie_moves}"
    moves, interact = move_scores(state), interact_scores(state)
    use_interact = (interact > 0) & (interact >= moves.max(-1).values)
    open_moves = (moves > 0) & ~use_interact.unsqueeze(-1)
    if tie_moves == "random":
        open_moves = _pick_random_tied(open_moves)
    stay = torch.zeros_like(use_interact)
    return torch.cat([open_moves, stay.unsqueeze(-1), use_interact.unsqueeze(-1)], dim=-1)


def build_labels(
    actions: torch.Tensor, mask: torch.Tensor, dones: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return y (T-k, E, P) long, 1 if a salient action is taken in steps t+1..t+k, and valid (T-k, E) bool."""
    hit = mask.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    length = max(actions.shape[0] - k, 0)
    y = _window_any(hit, 1, k, length).long()
    valid = ~_window_any(dones.bool(), 0, k, length)
    return y, valid


def compute_salient_labels(
    obs: torch.Tensor,
    actions: torch.Tensor,
    dones: torch.Tensor,
    k: int,
    num_players: int,
    tie_moves: str = "random",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode a (T, E, P, W, H, C) rollout and return its salient-action labels y and window validity."""
    t_steps, n_envs = actions.shape[:2]
    state = decode_state(obs.flatten(0, 1), num_players)
    mask = salient_mask(state, tie_moves).view(t_steps, n_envs, num_players, 6)
    return build_labels(actions, mask, dones, k)


def _window_any(x: torch.Tensor, first: int, k: int, length: int) -> torch.Tensor:
    """Return out[t] = any(x[t + first : t + first + k]) along time for t in range(length)."""
    out = torch.zeros_like(x[:length])
    for offset in range(first, first + k):
        out |= x[offset:offset + length]
    return out


def _occupied(cells: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Return whether any player stands on each of the (N, P, K) cells."""
    return (cells.unsqueeze(-1) == pos[:, None, None, :]).any(-1)


def _dispenser_score(terrain: torch.Tensor, held: torch.Tensor) -> torch.Tensor:
    """Return 2 where an empty-handed agent faces a dispenser."""
    at_dispenser = (terrain == ONION_SRC) | (terrain == TOMATO_SRC) | (terrain == DISH_SRC)
    return 2.0 * (at_dispenser & (held == NONE)).float()


def _counter_score(terrain: torch.Tensor, held: torch.Tensor, counter_obj: torch.Tensor) -> torch.Tensor:
    """Return 3 where an agent picks up from or places on the faced counter."""
    pick = (held == NONE) & (counter_obj != NONE)
    place = (held != NONE) & (counter_obj == NONE)
    return 3.0 * ((terrain == COUNTER) & (pick | place)).float()


def _pot_score(terrain: torch.Tensor, held: torch.Tensor, count: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    """Return the score of starting, filling, or emptying the faced pot."""
    ingredient = (held == ONION) | (held == TOMATO)
    start = (held == NONE) & (phase == FILLING)
    add_empty = ingredient & (phase == EMPTY)
    add_partial = ingredient & (phase == FILLING) & (count < MAX_INGREDIENTS)
    take = (held == DISH) & (phase == READY)
    score = (
        2.0 * start.float()
        + 5.0 * add_empty.float()
        + 3.0 * add_partial.float()
        + (4.0 + count.float() ** 2) * take.float()
    )
    return score * (terrain == POT).float()


def _serving_score(terrain: torch.Tensor, held: torch.Tensor) -> torch.Tensor:
    """Return 2 where an agent holding soup faces the serving counter."""
    return 2.0 * ((terrain == SERVING) & (held == SOUP)).float()


def _pick_random_tied(tied: torch.Tensor) -> torch.Tensor:
    """Keep one uniformly random True entry in each row of a boolean (N, P, 4) mask."""
    keys = torch.rand(tied.shape, device=tied.device).masked_fill(~tied, -1.0)
    pick = torch.zeros_like(tied).scatter(-1, keys.argmax(-1, keepdim=True), True)
    return pick & tied
