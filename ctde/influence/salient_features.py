"""Batched decoding of Madrona Overcooked observations into a compact grid state."""
from __future__ import annotations

from typing import NamedTuple

import torch

FLOOR, POT, COUNTER, ONION_SRC, TOMATO_SRC, DISH_SRC, SERVING = range(7)
NONE, ONION, TOMATO, DISH, SOUP = range(5)
EMPTY, FILLING, COOKING, READY = range(4)


class DecodedState(NamedTuple):
    """Grid state decoded from view 0, with cells flattened as x * height + y."""

    pos: torch.Tensor
    facing: torch.Tensor
    held: torch.Tensor
    terrain: torch.Tensor
    counter_obj: torch.Tensor
    pot_count: torch.Tensor
    pot_phase: torch.Tensor
    width: int
    height: int


def decode_state(obs: torch.Tensor, num_players: int) -> DecodedState:
    """Decode view 0 of (N, P, W, H, C) observations into a DecodedState."""
    obs0 = obs[:, 0]
    _, width, height, channels = obs0.shape
    shift = 5 * num_players
    assert channels == shift + 16, f"expected {shift + 16} channels, got {channels}"
    terrain = _terrain(obs0, shift)
    pos = _positions(obs0, num_players)
    items = _cell_items(obs0, shift)
    pot_count, pot_phase = _pot_state(obs0, terrain, shift)
    return DecodedState(
        pos=pos,
        facing=_facing(obs0, pos, num_players),
        held=items.gather(1, pos),
        terrain=terrain,
        counter_obj=items * (terrain == COUNTER),
        pot_count=pot_count,
        pot_phase=pot_phase,
        width=width,
        height=height,
    )


def faced_cell(pos: torch.Tensor, facing: torch.Tensor, height: int) -> torch.Tensor:
    """Return the flat cell in front of each agent."""
    offsets = torch.tensor([-1, 1, height, -height], device=pos.device)
    return pos + offsets[facing]


def _terrain(obs0: torch.Tensor, shift: int) -> torch.Tensor:
    """Return the (G,) terrain code of every cell from the static terrain channels."""
    onehot = obs0[0, ..., shift:shift + 6].flatten(0, 1) > 0.5
    return (onehot.long() * torch.arange(1, 7, device=obs0.device)).sum(-1)


def _positions(obs0: torch.Tensor, num_players: int) -> torch.Tensor:
    """Return the (N, P) flat cell of each player from its presence channel."""
    presence = obs0[..., :num_players].flatten(1, 2) > 0.5
    assert bool((presence.sum(1) == 1).all()), "each player must occupy exactly one cell"
    return presence.float().argmax(1)


def _facing(obs0: torch.Tensor, pos: torch.Tensor, num_players: int) -> torch.Tensor:
    """Return the (N, P) facing of each player from its orientation channels."""
    height = obs0.shape[2]
    rows = torch.arange(obs0.shape[0], device=obs0.device).unsqueeze(1)
    cell = obs0[rows, pos // height, pos % height]
    blocks = cell[..., num_players:5 * num_players].reshape(*pos.shape, num_players, 4)
    own = torch.arange(num_players, device=obs0.device)
    return blocks[:, own, own].argmax(-1)


def _cell_items(obs0: torch.Tensor, shift: int) -> torch.Tensor:
    """Return the (N, G) item code drawn on every cell, placed or held."""
    flags = obs0[..., shift + 11:shift + 15].flatten(1, 2) > 0.5
    codes = torch.tensor([SOUP, DISH, ONION, TOMATO], device=obs0.device)
    return (flags.long() * codes).sum(-1)


def _pot_state(obs0: torch.Tensor, terrain: torch.Tensor, shift: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the (N, G) pot ingredient count and phase, zero outside pots."""
    channels = obs0[..., shift + 6:shift + 12].flatten(1, 2)
    count = channels[..., :4].sum(-1).round().long()
    phase = torch.full_like(count, EMPTY)
    phase[count > 0] = FILLING
    phase[channels[..., 4] > 0.5] = COOKING
    phase[channels[..., 5] > 0.5] = READY
    is_pot = terrain == POT
    return count * is_pot, phase * is_pot
