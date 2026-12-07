"""Tests for the salient-action lookahead, checked against DummyMDP."""
import ast
import copy
from pathlib import Path

import numpy as np
import torch

from envs import overcooked_reimplement as ovr
from ctde.influence import salient_action as sa
from ctde.influence import salient_features as sf

LAYOUT_DIR = Path(__file__).resolve().parents[1] / "layouts"
LAYOUTS = (
    "pipeline_two_agents",
    "pipeline_three_agents",
    "pipeline_four_agents",
    "forced_coordination_two_agents",
    "forced_coordination_three_agents",
    "asymmetric_advantages_two_agents",
    "asymmetric_advantages_three_agents",
)
MADRONA_LAYOUTS = ("pipeline_three_agents", "forced_coordination_three_agents", "asymmetric_advantages_two_agents")
TERRAIN_CHARS = " PXOTDS"
PLAYER_CHARS = "1234567890"
COOK_TIME = 20
NUM_STATES = 200
HORIZON = 400
MADRONA_ENVS = 8
MADRONA_STEPS = 450
P_INTERACT = 0.5
ITEM_CODES = {ovr.ONION: sf.ONION, ovr.TOMATO: sf.TOMATO, ovr.DISH: sf.DISH, ovr.SOUP: sf.SOUP}


def _load_layout(name: str) -> dict:
    """Parse a .layout file into terrain codes, grid size, and spawn positions."""
    spec = ast.literal_eval((LAYOUT_DIR / f"{name}.layout").read_text())
    rows = [list(row.strip()) for row in spec["grid"].split("\n")]
    spawns = {}
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch in PLAYER_CHARS:
                spawns[PLAYER_CHARS.index(ch)] = (x, y)
                row[x] = " "
    order = sorted(spawns)
    return {
        "terrain": [TERRAIN_CHARS.index(ch) for row in rows for ch in row],
        "width": len(rows[0]),
        "height": len(rows),
        "start_x": [spawns[i][0] for i in order],
        "start_y": [spawns[i][1] for i in order],
    }


def _make_mdp(layout: dict) -> ovr.DummyMDP:
    """Build a DummyMDP for a parsed layout with a fixed cook time."""
    return ovr.DummyMDP(
        terrain=layout["terrain"],
        height=layout["height"],
        width=layout["width"],
        num_players=len(layout["start_x"]),
        start_player_x=layout["start_x"],
        start_player_y=layout["start_y"],
        recipe_values=[20] * 16,
        recipe_times=[COOK_TIME] * 16,
    )


def _make_soup(onions: int, tomatoes: int, tick: int) -> ovr.ObjectState:
    """Make a soup with the given ingredients and cooking tick."""
    soup = ovr.ObjectState(ovr.SOUP, onions, tomatoes)
    soup._cooking_tick = tick
    return soup


def _soup(rng: np.random.Generator, tick: int) -> ovr.ObjectState:
    """Make a soup with 1-3 random ingredients and the given cooking tick."""
    total = int(rng.integers(1, 4))
    onions = int(rng.integers(total + 1))
    return _make_soup(onions, total - onions, tick)


def _random_item(rng: np.random.Generator):
    """Sample nothing, an onion, a tomato, a dish, or a ready soup."""
    kind = int(rng.integers(5))
    if kind == 0:
        return ovr.NONE
    if kind == 4:
        return _soup(rng, COOK_TIME)
    return ovr.ObjectState((ovr.ONION, ovr.TOMATO, ovr.DISH)[kind - 1])


def _random_pot(rng: np.random.Generator):
    """Sample an empty, filling, cooking, or ready pot."""
    phase = int(rng.integers(4))
    if phase == 0:
        return ovr.NONE
    return _soup(rng, (-1, int(rng.integers(1, COOK_TIME)), COOK_TIME)[phase - 1])


def _random_object(mdp: ovr.DummyMDP, rng: np.random.Generator, p: int):
    """Sample what lies on a cell given its terrain."""
    terrain = mdp.terrain_mtx[p]
    if terrain == ovr.COUNTER:
        return _random_item(rng)
    if terrain == ovr.POT:
        return _random_pot(rng)
    return ovr.NONE


def _random_state(mdp: ovr.DummyMDP, rng: np.random.Generator) -> ovr.OvercookedState:
    """Sample a DummyMDP state with random players, held items, counters, and pots."""
    floor = [p for p in range(mdp.size) if mdp.terrain_mtx[p] == ovr.AIR]
    cells = rng.choice(floor, size=mdp.num_players, replace=False)
    players = [ovr.PlayerState(int(p), int(rng.integers(4)), _random_item(rng)) for p in cells]
    objects = [_random_object(mdp, rng, p) for p in range(mdp.size)]
    return ovr.OvercookedState(players, objects, timestep=int(rng.integers(mdp.horizon)))


def _obs_from_state(mdp: ovr.DummyMDP, state: ovr.OvercookedState) -> torch.Tensor:
    """Encode a DummyMDP state as (P, W, H, C) observations in the Madrona layout."""
    views = mdp.lossless_state_encoding(state)
    grids = [view.reshape(mdp.height, mdp.width, -1).transpose(1, 0, 2) for view in views]
    return torch.from_numpy(np.stack(grids)).float()


def _to_cell(mdp: ovr.DummyMDP, p: int) -> int:
    """Convert a DummyMDP row-major position to the flat x * height + y cell."""
    return (p % mdp.width) * mdp.height + p // mdp.width


def _item_code(obj) -> int:
    """Map a DummyMDP object, or NONE, to a salient_features item code."""
    return sf.NONE if obj == ovr.NONE else ITEM_CODES[obj.name]


def _pot_phase(mdp: ovr.DummyMDP, soup) -> int:
    """Return the expected phase code of a DummyMDP pot object."""
    if soup == ovr.NONE:
        return sf.EMPTY
    if soup._cooking_tick < 0:
        return sf.FILLING
    return sf.READY if mdp.is_ready(soup) else sf.COOKING


def _expected_players(mdp: ovr.DummyMDP, state: ovr.OvercookedState) -> dict:
    """Return the expected per-player fields of a DummyMDP state."""
    players = state.players
    return {
        "pos": [_to_cell(mdp, pl.position) for pl in players],
        "facing": [pl.orientation for pl in players],
        "held": [_item_code(pl.held_object) for pl in players],
        "faced": [
            _to_cell(mdp, ovr.move_in_direction(pl.position, pl.orientation, mdp.width)) for pl in players
        ],
    }


def _expected_cells(mdp: ovr.DummyMDP, state: ovr.OvercookedState) -> dict:
    """Return the expected per-cell terrain, counter, and pot fields of a DummyMDP state."""
    fields = {key: [0] * mdp.size for key in ("terrain", "counter_obj", "pot_count", "pot_phase")}
    for p, obj in enumerate(state.objects):
        cell, terrain = _to_cell(mdp, p), mdp.terrain_mtx[p]
        fields["terrain"][cell] = terrain
        if terrain == ovr.COUNTER:
            fields["counter_obj"][cell] = _item_code(obj)
        if terrain == ovr.POT:
            fields["pot_count"][cell] = 0 if obj == ovr.NONE else obj.num_ingredients()
            fields["pot_phase"][cell] = _pot_phase(mdp, obj)
    return fields


def _stack(rows: list, key: str) -> torch.Tensor:
    """Stack one field from a list of expected-field dicts into a long tensor."""
    return torch.tensor([row[key] for row in rows], dtype=torch.long)


def _phi_players(mdp: ovr.DummyMDP, state: ovr.OvercookedState) -> np.ndarray:
    """Return the position and held-item one-hots of every player."""
    pos = np.zeros((mdp.num_players, mdp.size))
    held = np.zeros((mdp.num_players, 5))
    for i, pl in enumerate(state.players):
        pos[i, pl.position] = 1
        held[i, _item_code(pl.held_object)] = 1
    return np.concatenate([pos.ravel(), held.ravel()])


def _phi_cells(mdp: ovr.DummyMDP, state: ovr.OvercookedState) -> np.ndarray:
    """Return the counter-object one-hots and the pot count plus phase one-hot of every cell."""
    counter = np.zeros((mdp.size, 5))
    pot = np.zeros((mdp.size, 5))
    for p, obj in enumerate(state.objects):
        if mdp.terrain_mtx[p] == ovr.COUNTER and obj != ovr.NONE:
            counter[p, _item_code(obj)] = 1
        if mdp.terrain_mtx[p] == ovr.POT:
            pot[p, 0] = 0 if obj == ovr.NONE else obj.num_ingredients()
            pot[p, 1 + _pot_phase(mdp, obj)] = 1
    return np.concatenate([counter.ravel(), pot.ravel()])


def _phi(mdp: ovr.DummyMDP, state: ovr.OvercookedState) -> np.ndarray:
    """Return the full decoded-state feature vector Phi of a DummyMDP state."""
    return np.concatenate([_phi_players(mdp, state), _phi_cells(mdp, state)])


def _step_without_tick(mdp: ovr.DummyMDP, state: ovr.OvercookedState, joint: list) -> ovr.OvercookedState:
    """Return a copy of the state after interacts and movement, without the pot tick."""
    nxt = copy.deepcopy(state)
    mdp.resolve_interacts(nxt, joint)
    mdp.resolve_movement(nxt, joint)
    return nxt


def _ref_scores(mdp: ovr.DummyMDP, state: ovr.OvercookedState, agent: int) -> np.ndarray:
    """Return the squared Phi change of each of one agent's six actions while the others STAY."""
    base = _phi(mdp, state)
    scores = np.zeros(6)
    for action in range(6):
        joint = [ovr.Action.STAY] * mdp.num_players
        joint[agent] = action
        scores[action] = np.sum((_phi(mdp, _step_without_tick(mdp, state, joint)) - base) ** 2)
    return scores


def _decode_one(mdp: ovr.DummyMDP, state: ovr.OvercookedState) -> sf.DecodedState:
    """Decode a single DummyMDP state as a batch of one."""
    return sf.decode_state(_obs_from_state(mdp, state).unsqueeze(0), mdp.num_players)


def _all_scores(decoded: sf.DecodedState) -> torch.Tensor:
    """Return the (N, P, 6) scores in action order, with STAY fixed at 0."""
    moves = sa.move_scores(decoded)
    stay = torch.zeros(moves.shape[:-1] + (1,))
    return torch.cat([moves, stay, sa.interact_scores(decoded).unsqueeze(-1)], dim=-1)


def _assert_decoded(got: sf.DecodedState, mdp: ovr.DummyMDP, states: list, label: str) -> None:
    """Assert that a batch of decoded states matches the given DummyMDP states."""
    players = [_expected_players(mdp, s) for s in states]
    cells = [_expected_cells(mdp, s) for s in states]
    assert (got.width, got.height) == (mdp.width, mdp.height), label
    assert torch.equal(got.terrain, _stack(cells, "terrain")[0]), f"{label}: terrain"
    for key in ("pos", "facing", "held"):
        assert torch.equal(getattr(got, key), _stack(players, key)), f"{label}: {key}"
    for key in ("counter_obj", "pot_count", "pot_phase"):
        assert torch.equal(getattr(got, key), _stack(cells, key)), f"{label}: {key}"
    faced = sf.faced_cell(got.pos, got.facing, got.height)
    assert torch.equal(faced, _stack(players, "faced")), f"{label}: faced"


def _check_decode(name: str) -> None:
    """Assert that decode_state recovers random DummyMDP states on one layout."""
    mdp = _make_mdp(_load_layout(name))
    rng = np.random.default_rng(0)
    states = [_random_state(mdp, rng) for _ in range(NUM_STATES)]
    obs = torch.stack([_obs_from_state(mdp, s) for s in states])
    _assert_decoded(sf.decode_state(obs, mdp.num_players), mdp, states, name)


def _random_actions(rng: np.random.Generator, num_players: int) -> torch.Tensor:
    """Sample (P, E, 1) int32 actions with INTERACT drawn at probability P_INTERACT."""
    probs = [(1 - P_INTERACT) / 5] * 5 + [P_INTERACT]
    actions = rng.choice(6, size=(num_players, MADRONA_ENVS), p=probs)
    return torch.tensor(actions, dtype=torch.int32).unsqueeze(-1)


def _madrona_obs(obs_list: list) -> torch.Tensor:
    """Stack per-agent Madrona observations into an (E, P, W, H, C) float tensor."""
    return torch.stack([o.obs for o in obs_list], dim=1).float()


def _step_dummies(dummies: list, actions: torch.Tensor, dones: torch.Tensor) -> None:
    """Apply the same actions to each SimplifiedOvercooked and reset it where Madrona reported done."""
    for e, dummy in enumerate(dummies):
        dummy.n_step(actions[:, e, 0])
        if bool(dones.view(-1)[e]):
            dummy.n_reset()


def _assert_madrona_step(obs_list: list, dummies: list, label: str) -> None:
    """Assert that the decoded Madrona observations match every DummyMDP state."""
    mdp = dummies[0].mdp
    got = sf.decode_state(_madrona_obs(obs_list), mdp.num_players)
    _assert_decoded(got, mdp, [d.state for d in dummies], label)


def _check_madrona(name: str, env, dummies: list) -> None:
    """Step Madrona and DummyMDP with the same random actions past the horizon, checking every step."""
    rng = np.random.default_rng(0)
    obs_list = env.n_reset()
    _assert_madrona_step(obs_list, dummies, f"{name} step 0")
    for step in range(1, MADRONA_STEPS + 1):
        actions = _random_actions(rng, env.num_players)
        obs_list, _, dones, _ = env.n_step(actions)
        _step_dummies(dummies, actions, dones)
        _assert_madrona_step(obs_list, dummies, f"{name} step {step}")


def test_decode_roundtrip() -> None:
    """decode_state recovers random DummyMDP states on the seven paper layouts."""
    for name in LAYOUTS:
        _check_decode(name)


def test_decode_matches_madrona() -> None:
    """decode_state on real OvercookedMadrona observations matches DummyMDP stepped with the same actions."""
    from envs import overcooked_env

    for name in MADRONA_LAYOUTS:
        env = overcooked_env.OvercookedMadrona(
            name, num_envs=MADRONA_ENVS, gpu_id=0, use_cpu=True, use_env_cpu=True, horizon=HORIZON
        )
        dummies = [overcooked_env.SimplifiedOvercooked(name, horizon=HORIZON) for _ in range(MADRONA_ENVS)]
        _check_madrona(name, env, dummies)


def _assert_random_moves(chosen: torch.Tensor, open_moves: torch.Tensor, label: str) -> None:
    """Assert that "random" keeps exactly one open move per row and does not always keep the first."""
    assert not (chosen & ~open_moves).any(), f"{label}: random picked a blocked move"
    assert torch.equal(chosen.sum(-1), open_moves.any(-1).long()), f"{label}: random count"
    several = open_moves.sum(-1) > 1
    differs = chosen.float().argmax(-1) != open_moves.float().argmax(-1)
    assert differs[several].any(), f"{label}: random always keeps the first open move"


def _assert_rules(mask: torch.Tensor, ref: torch.Tensor, tie_moves: str, label: str) -> None:
    """Assert that a salient mask follows the three agreed rules given reference scores."""
    moves, interact = ref[..., :4], ref[..., 5]
    use_interact = (interact > 0) & (interact >= moves.max(-1).values)
    open_moves = (moves > 0) & ~use_interact.unsqueeze(-1)
    assert not mask[..., 4].any(), f"{label}: STAY"
    assert torch.equal(mask[..., 5], use_interact), f"{label}: INTERACT"
    assert not mask[(ref == 0).all(-1)].any(), f"{label}: all-zero rows"
    if tie_moves == "any":
        assert torch.equal(mask[..., :4], open_moves), f"{label}: any"
    else:
        _assert_random_moves(mask[..., :4], open_moves, label)


def _check_scores(name: str) -> None:
    """Assert that scores match DummyMDP and masks follow the rules for random states on one layout."""
    mdp = _make_mdp(_load_layout(name))
    rng = np.random.default_rng(0)
    states = [_random_state(mdp, rng) for _ in range(NUM_STATES)]
    decoded = sf.decode_state(torch.stack([_obs_from_state(mdp, s) for s in states]), mdp.num_players)
    ref = np.array([[_ref_scores(mdp, s, j) for j in range(mdp.num_players)] for s in states])
    ref = torch.tensor(ref, dtype=torch.float32)
    assert torch.equal(_all_scores(decoded), ref), f"{name}: scores"
    for tie_moves in ("random", "any"):
        _assert_rules(sa.salient_mask(decoded, tie_moves), ref, tie_moves, f"{name} {tie_moves}")


def test_scores_match_dummy_mdp() -> None:
    """Scores match DummyMDP and salient masks follow the rules on the seven paper layouts."""
    for name in LAYOUTS:
        _check_scores(name)


def _fixed_state(mdp: ovr.DummyMDP, players: tuple, objects: dict) -> ovr.OvercookedState:
    """Build a DummyMDP state from (x, y, facing, held) players and an {(x, y): object} map."""
    cells = [ovr.NONE] * mdp.size
    for (x, y), obj in objects.items():
        cells[y * mdp.width + x] = obj
    return ovr.OvercookedState([ovr.PlayerState(y * mdp.width + x, f, h) for x, y, f, h in players], cells)


OTHERS = ((7, 1, ovr.Action.NORTH, ovr.NONE), (7, 3, ovr.Action.NORTH, ovr.NONE))
FIXED_CASES = (
    ("dispenser pickup", (3, 5, ovr.Action.SOUTH, ovr.NONE), {}, 2.0),
    ("counter pickup", (2, 5, ovr.Action.NORTH, ovr.NONE), {(2, 4): ovr.ObjectState(ovr.ONION)}, 3.0),
    ("counter place", (2, 5, ovr.Action.NORTH, ovr.ObjectState(ovr.DISH)), {}, 3.0),
    ("ingredient into empty pot", (3, 1, ovr.Action.NORTH, ovr.ObjectState(ovr.ONION)), {}, 5.0),
    (
        "ingredient into partly filled pot",
        (3, 1, ovr.Action.NORTH, ovr.ObjectState(ovr.ONION)),
        {(3, 0): _make_soup(2, 0, -1)},
        3.0,
    ),
    ("start cooking", (3, 1, ovr.Action.NORTH, ovr.NONE), {(3, 0): _make_soup(3, 0, -1)}, 2.0),
    (
        "dish takes ready soup",
        (3, 1, ovr.Action.NORTH, ovr.ObjectState(ovr.DISH)),
        {(3, 0): _make_soup(3, 0, COOK_TIME)},
        13.0,
    ),
    ("deliver", (4, 5, ovr.Action.SOUTH, _make_soup(3, 0, COOK_TIME)), {}, 2.0),
    (
        "no effect",
        (3, 1, ovr.Action.NORTH, ovr.ObjectState(ovr.ONION)),
        {(3, 0): _make_soup(3, 0, 5)},
        0.0,
    ),
)
ALL_ZERO_PLAYERS = (
    (1, 3, ovr.Action.WEST, ovr.NONE),
    (1, 2, ovr.Action.NORTH, ovr.NONE),
    (1, 4, ovr.Action.NORTH, ovr.NONE),
)


def _assert_fixed(mdp: ovr.DummyMDP, state: ovr.OvercookedState, expected: float, label: str) -> None:
    """Assert agent 0's INTERACT score, its DummyMDP reference, and its mask in a hand-built state."""
    decoded = _decode_one(mdp, state)
    assert float(sa.interact_scores(decoded)[0, 0]) == expected, f"{label}: score"
    assert float(_ref_scores(mdp, state, 0)[5]) == expected, f"{label}: reference"
    mask = sa.salient_mask(decoded, "any")[0, 0].tolist()
    if expected > 0:
        assert mask == [False] * 5 + [True], f"{label}: mask"
    else:
        assert not mask[5], f"{label}: mask"


def _assert_all_zero(mdp: ovr.DummyMDP, state: ovr.OvercookedState) -> None:
    """Assert that agent 0 scores 0 on every action and has no salient action."""
    decoded = _decode_one(mdp, state)
    assert not _all_scores(decoded)[0, 0].any(), "all-zero: scores"
    assert not _ref_scores(mdp, state, 0).any(), "all-zero: reference"
    for tie_moves in ("random", "any"):
        assert not sa.salient_mask(decoded, tie_moves)[0, 0].any(), f"all-zero: mask {tie_moves}"


def test_fixed_cases() -> None:
    """Each score-table case and the all-zero case give the expected scores and masks on pipeline_three_agents."""
    mdp = _make_mdp(_load_layout("pipeline_three_agents"))
    for label, agent, objects, expected in FIXED_CASES:
        _assert_fixed(mdp, _fixed_state(mdp, (agent,) + OTHERS, objects), expected, label)
    _assert_all_zero(mdp, _fixed_state(mdp, ALL_ZERO_PLAYERS, {}))


def _old_interact_labels(actions: torch.Tensor, dones: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Reproduce today's `== 5` labels and valid mask from population_runner.py."""
    y, valid = [], []
    for t in range(actions.shape[0] - k):
        y.append((actions[t + 1 : t + 1 + k] == 5).any(dim=0).to(torch.long))
        valid.append((~dones[t : t + k].any(dim=0)).to(torch.bool))
    return torch.stack(y), torch.stack(valid)


def _no_dones(t_steps: int, n_envs: int) -> torch.Tensor:
    """Return an all-False (T, E) dones tensor."""
    return torch.zeros((t_steps, n_envs), dtype=torch.bool)


def _check_hand_window() -> None:
    """One hit at step 5 with k = 4 gives y = 1 exactly for t = 1..4, and only for the action taken."""
    actions = torch.zeros((10, 1, 2), dtype=torch.long)
    mask = torch.zeros((10, 1, 2, 6), dtype=torch.bool)
    mask[5, 0, 0, 0] = True
    mask[5, 0, 1, 3] = True
    y, valid = sa.build_labels(actions, mask, _no_dones(10, 1), 4)
    assert y[:, 0, 0].tolist() == [0, 1, 1, 1, 1, 0], "hand: agent 0"
    assert not y[:, 0, 1].any(), "hand: agent 1 did not take its salient action"
    assert valid.all(), "hand: valid"


def _check_done_window() -> None:
    """A done at step 6 with k = 4 invalidates exactly the windows t = 3..5."""
    dones = _no_dones(10, 1)
    dones[6, 0] = True
    actions = torch.zeros((10, 1, 2), dtype=torch.long)
    _, valid = sa.build_labels(actions, torch.zeros((10, 1, 2, 6), dtype=torch.bool), dones, 4)
    assert valid[:, 0].tolist() == [True, True, True, False, False, False], "done window"


def _check_interact_equivalence() -> None:
    """A mask with only INTERACT set reproduces today's `== 5` labels and valid mask exactly."""
    gen = torch.Generator().manual_seed(0)
    actions = torch.randint(0, 6, (64, 8, 3), generator=gen)
    dones = torch.rand((64, 8), generator=gen) < 0.05
    mask = torch.zeros((64, 8, 3, 6), dtype=torch.bool)
    mask[..., 5] = True
    y, valid = sa.build_labels(actions, mask, dones, 4)
    y_old, valid_old = _old_interact_labels(actions, dones, 4)
    assert y.dtype == y_old.dtype and torch.equal(y, y_old), "interact: y"
    assert valid.dtype == valid_old.dtype and torch.equal(valid, valid_old), "interact: valid"


def _check_short_rollout() -> None:
    """T <= k returns empty y and valid with the right trailing shapes and dtypes."""
    for t_steps in (2, 4):
        actions = torch.zeros((t_steps, 3, 2), dtype=torch.long)
        mask = torch.zeros((t_steps, 3, 2, 6), dtype=torch.bool)
        y, valid = sa.build_labels(actions, mask, _no_dones(t_steps, 3), 4)
        assert y.shape == (0, 3, 2) and y.dtype == torch.long, f"short T={t_steps}: y"
        assert valid.shape == (0, 3) and valid.dtype == torch.bool, f"short T={t_steps}: valid"


def _check_compute_shapes() -> None:
    """compute_salient_labels returns runner-shaped outputs that match per-step masks on a small batch."""
    mdp = _make_mdp(_load_layout("pipeline_three_agents"))
    rng, gen = np.random.default_rng(0), torch.Generator().manual_seed(0)
    t_steps, n_envs, k, players = 12, 2, 4, mdp.num_players
    obs = torch.stack(
        [torch.stack([_obs_from_state(mdp, _random_state(mdp, rng)) for _ in range(n_envs)]) for _ in range(t_steps)]
    )
    actions = torch.randint(0, 6, (t_steps, n_envs, players), generator=gen)
    dones = _no_dones(t_steps, n_envs)
    y, valid = sa.compute_salient_labels(obs, actions, dones, k, players)
    assert y.shape == (t_steps - k, n_envs, players) and y.dtype == torch.long, "compute: y shape"
    assert valid.shape == (t_steps - k, n_envs) and valid.dtype == torch.bool, "compute: valid shape"
    mask = torch.stack([sa.salient_mask(sf.decode_state(obs[t], players), "any") for t in range(t_steps)])
    y_ref, _ = sa.build_labels(actions, mask, dones, k)
    y_any, _ = sa.compute_salient_labels(obs, actions, dones, k, players, tie_moves="any")
    assert y_ref.any() and torch.equal(y_any, y_ref), "compute: per-step masks"


def test_label_window() -> None:
    """build_labels windows hits and dones correctly, and compute_salient_labels returns runner-shaped outputs."""
    _check_hand_window()
    _check_done_window()
    _check_interact_equivalence()
    _check_short_rollout()
    _check_compute_shapes()


if __name__ == "__main__":
    tests = (
        test_decode_roundtrip,
        test_decode_matches_madrona,
        test_scores_match_dummy_mdp,
        test_fixed_cases,
        test_label_window,
    )
    for test in tests:
        test()
        print(f"{test.__name__} PASS")
