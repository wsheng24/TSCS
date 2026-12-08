"""Board rendering and state decoding helpers shared by the LLM game and the human-study app."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from overcooked_ai_py.utils import read_layout_dict

from envs.overcooked_env import OvercookedMadrona

DIR_NAMES = ["NORTH", "SOUTH", "EAST", "WEST"]

# Action mapping and aliases in ONE place to avoid drift
AIDX = {"north": 0, "south": 1, "east": 2, "west": 3, "stay": 4, "interact": 5}
_ACTION_ALIASES = {
    "up": "north", "down": "south", "right": "east", "left": "west",
    "idle": "stay", "noop": "stay", "hold": "stay",
    "interact": "interact",
}


def load_grid_from_layout_name(layout_name: str):
    """Read layout via read_layout_dict(layout_name) and return a list[str] grid."""
    ld = read_layout_dict(layout_name)
    for key in ("grid", "layout", "map", "layout_grid"):
        if key in ld and ld[key]:
            grid = ld[key]
            if isinstance(grid, (list, tuple)):
                return [str(row) for row in grid]
            if isinstance(grid, str):
                return [line for line in grid.splitlines()]
    raise RuntimeError(f"Could not find a grid in layout dict for '{layout_name}'. Keys: {list(ld.keys())}")


def refresh_scatter(env: OvercookedMadrona):
    """Ensure scattered observations are up to date (get_obs refreshes them)."""
    try:
        env.get_obs()
    except Exception:
        pass


def decode_positions_and_dirs(env: OvercookedMadrona):
    """
    Decode absolute players' (x, y, dir) from Madrona tensors.
    For absolute player s: slot = s, relative-group 0.
    """
    W, H = int(env.width), int(env.height)
    P = int(env.num_players)
    cells = W * H

    refresh_scatter(env)

    sc = getattr(env, "static_scattered_observations", None)
    if sc is None:
        raise RuntimeError("static_scattered_observations is missing")

    sc0 = sc.detach().cpu().numpy()[:, 0, :]  # (cells*P, 5*P+16)
    feat = sc0.shape[1]

    presence_idx = 0
    orient_base = P + 0  # n_players + 4*0

    pos_by_id = {}
    dir_by_id = {}

    for s in range(P):
        block = sc0[s * cells:(s + 1) * cells, :]  # (cells, 5*P+16)
        presence = block[:, presence_idx]
        cid = int(np.argmax(presence)) if np.any(presence != 0) else 0
        x, y = cid % W, cid // W
        pid = s + 1
        pos_by_id[pid] = (x, y)

        if orient_base + 3 < feat:
            ovec = block[:, orient_base:orient_base + 4]
            o = int(np.argmax(ovec[cid])) if ovec.shape[0] == cells else 0
        else:
            o = 0
        dir_by_id[pid] = DIR_NAMES[o]

    return pos_by_id, dir_by_id


def decode_positions_dirs_held_and_objects(env: OvercookedMadrona):
    """
    Decode players (positions, directions, held items) and a coarse map of placed objects
    from Madrona scattered observations.

    Players (per absolute s in 0..P-1):
      - Slot s (block shape: (H*W, 5*P + 16)).
      - Presence (rel-group 0): index 0 -> argmax -> cell id.
      - Orientation (rel-group 0): [P + 0 .. P + 3] at the same cell.
      - Held items from the same cell in the global tail (shift = 5*P):
            shift+11 > 0  -> SOUP present in hand (ready flag > 0)
            shift+12 > 0  -> DISH in hand
            shift+13 > 0  -> ONION in hand
            shift+14 > 0  -> TOMATO in hand
        If SOUP is held: composition is given by counts
            shift+8  (onions count > 0)
            shift+9  (tomatoes count > 0)

    Map objects (slot 0, surface-level only):
      - For each cell cid, check tail channels with the same shift.
      - Emits:
            'd' for dish    if shift+12 != 0
            'o' for onion   if shift+13 != 0
            't' for tomato  if shift+14 != 0
            For soup (dict):
              {"type":"soup","onions":int,"tomatoes":int,"ready":1}
              Only emitted when BOTH:
                shift+11 != 0 (ready flag) AND (shift+8 != 0 OR shift+9 != 0).
      - Filters out "held-shadow" artifacts by skipping any (x,y) that is currently
        occupied by a player position. This prevents duplicating the item a player holds.

    Returns:
      pos_by_id:  Dict[int, (int,int)]
      dir_by_id:  Dict[int, Literal["NORTH","SOUTH","EAST","WEST"]]
      held_by_id: Dict[int, None | "ONION" | "TOMATO" | "DISH" |
                       {"SOUP": {"onions": int, "tomatoes": int}}]
      objects:    Dict[(int,int), Union[
                       Literal['o','t','d'],
                       Dict[str, Any]  # only for soup, contains composition/ready
                    ]]
    """
    # ensure scatter is refreshed
    try: env.get_obs()
    except Exception: pass

    W, H = int(env.width), int(env.height)
    P = int(env.num_players)
    cells = W * H

    sc = getattr(env, "static_scattered_observations", None)
    if sc is None:
        raise RuntimeError("static_scattered_observations is missing")

    sc0 = sc.detach().cpu().numpy()[:, 0, :]  # (cells*P, 5*P + 16)
    feat = sc0.shape[1]

    presence_idx = 0
    orient_base = P          # relative-group 0 (self): N,S,E,W start
    shift = 5 * P            # start of map/object channels

    pos_by_id, dir_by_id, held_by_id = {}, {}, {}

    # players: pos/dir/held
    for s in range(P):
        block = sc0[s * cells:(s + 1) * cells, :]  # (cells, feat)

        presence = block[:, presence_idx]
        cid = int(np.argmax(presence)) if np.any(presence != 0) else 0
        x, y = cid % W, cid // W
        pid = s + 1
        pos_by_id[pid] = (x, y)

        if orient_base + 3 < feat:
            ovec = block[:, orient_base:orient_base + 4]
            o = int(np.argmax(ovec[cid])) if ovec.shape[0] == cells else 0
        else:
            o = 0
        dir_by_id[pid] = ["NORTH", "SOUTH", "EAST", "WEST"][o]

        held = None
        if shift + 14 < feat:
            soup_flag   = int(block[cid, shift + 11]) if feat > shift + 11 else 0
            dish_flag   = int(block[cid, shift + 12]) if feat > shift + 12 else 0
            onion_flag  = int(block[cid, shift + 13]) if feat > shift + 13 else 0
            tomato_flag = int(block[cid, shift + 14]) if feat > shift + 14 else 0

            if soup_flag > 0:
                num_onions   = int(block[cid, shift + 8]) if feat > shift + 8 else 0
                num_tomatoes = int(block[cid, shift + 9]) if feat > shift + 9 else 0
                held = {"SOUP": {"onions": num_onions, "tomatoes": num_tomatoes}}
            elif dish_flag > 0:
                held = "DISH"
            elif onion_flag > 0:
                held = "ONION"
            elif tomato_flag > 0:
                held = "TOMATO"

        held_by_id[pid] = held

    # collect player positions once, outside loop
    player_positions = set(pos_by_id.values())

    # map objects from slot 0
    objects = {}
    block0 = sc0[0:cells, :]
    for cid in range(cells):
        x, y = cid % W, cid // W

        # filter out "held-shadow" cells where a player stands
        if (x, y) in player_positions:
            continue

        # discrete items on counters/pots
        if block0[cid, shift + 12] != 0:
            objects[(x, y)] = 'd'  # dish
        elif block0[cid, shift + 13] != 0:
            objects[(x, y)] = 'o'  # onion
        elif block0[cid, shift + 14] != 0:
            objects[(x, y)] = 't'  # tomato
        else:
            # soup on surface: requires ready flag AND some ingredient
            if (block0[cid, shift + 11] != 0 and
                (block0[cid, shift + 8] != 0 or block0[cid, shift + 9] != 0)):
                num_onions = int(block0[cid, shift + 8])
                num_tomatoes = int(block0[cid, shift + 9])
                objects[(x, y)] = {
                    "type": "soup",
                    "onions": num_onions,
                    "tomatoes": num_tomatoes,
                    "ready": 1
                }

    return pos_by_id, dir_by_id, held_by_id, objects


def decode_pots_from_slot0(env, grid_chars):
    """
    Decode pot states for cells marked 'P' in the layout using slot 0.
    Returns a list of dictionaries:
      {
        "x": int, "y": int,
        "onions": int, "tomatoes": int,
        "remaining": float,     # timer remaining during cooking; 0.0 otherwise
        "ready": int,           # 1 if soup ready at pot; 0 otherwise
        "has_soup": bool,       # True if there are ingredients or the soup is cooking/ready
        "state": str            # one of {"empty","ingredients","cooking","ready"}
      }
    The mapping matches your sim.cpp:
      - Pre-cook counts: shift+6 (onions), shift+7 (tomatoes)
      - Cooking/ready:   shift+8 (onions), shift+9 (tomatoes),
                         shift+10 (remaining time), shift+11 (ready flag)
    """
    try:
        env.get_obs()
    except Exception:
        pass

    W, H = int(env.width), int(env.height)
    P = int(env.num_players)
    cells = W * H
    shift = 5 * P

    sc = getattr(env, "static_scattered_observations", None)
    if sc is None:
        return []

    sc0 = sc.detach().cpu().numpy()[:, 0, :]  # slot 0
    feat = sc0.shape[1]

    def cid(x, y):
        return y * W + x

    pots = []
    for y in range(H):
        for x in range(W):
            if grid_chars[y][x] != "P":
                continue

            c = cid(x, y)

            # Read pre-cook and cooking/ready channels
            o_pre = sc0[c, shift + 6] if feat > shift + 6 else 0.0
            t_pre = sc0[c, shift + 7] if feat > shift + 7 else 0.0
            o_cok = sc0[c, shift + 8] if feat > shift + 8 else 0.0
            t_cok = sc0[c, shift + 9] if feat > shift + 9 else 0.0
            remaining = sc0[c, shift + 10] if feat > shift + 10 else 0.0
            ready_f = sc0[c, shift + 11] if feat > shift + 11 else 0.0

            # Choose counts depending on phase; also keep a robust integer count
            # - when cooking/ready, counts are written to +8/+9
            # - before cooking, counts live in +6/+7
            if ready_f != 0 or remaining > 0:
                onions = int(round(o_cok))
                tomatoes = int(round(t_cok))
            else:
                onions = int(round(o_pre))
                tomatoes = int(round(t_pre))

            ready = 1 if ready_f != 0 else 0
            has_soup = (onions + tomatoes) > 0 or remaining > 0 or ready == 1

            # Derive a simple state label for the frontend
            if ready == 1:
                state = "ready"
            elif remaining > 0:
                state = "cooking"
            elif (onions + tomatoes) > 0:
                state = "ingredients"
            else:
                state = "empty"

            pots.append({
                "x": int(x),
                "y": int(y),
                "onions": onions,
                "tomatoes": tomatoes,
                "remaining": float(remaining),
                "ready": ready,
                "has_soup": bool(has_soup),
                "state": state,
            })

    return pots


def find_spawn_positions_from_grid(grid_chars):
    """
    Parse spawn positions from digits in the layout (1-based ids).
    Returns: dict {1:(x,y), 2:(x,y), ...}
    """
    spawns = {}
    H = len(grid_chars)
    W = len(grid_chars[0]) if H > 0 else 0
    for y in range(H):
        for x in range(W):
            ch = grid_chars[y][x]
            if ch.isdigit():
                spawns[int(ch)] = (x, y)
    return spawns


def build_id2s_mapping_from_spawns(env: OvercookedMadrona, grid_chars):
    """
    Build the UI id (1..P) -> absolute index s (0..P-1) mapping based on spawn positions.
    - Decode positions from env (absolute s).
    - Read spawn positions from layout digits.
    - Match by (x,y).
    Fallback to identity if not all matched.
    """
    P = int(env.num_players)
    pos_by_id, _ = decode_positions_and_dirs(env)  # currently at reset => spawn
    # pos_by_id keys are 1..P for absolute s (pid = s+1)
    # We also parse digits from grid to be safe
    spawn_from_grid = find_spawn_positions_from_grid(grid_chars)

    id2s = {}
    matched = set()
    for pid in range(1, P + 1):
        if pid in spawn_from_grid:
            want_xy = spawn_from_grid[pid]
            # find which absolute s has this xy
            found = None
            for s in range(P):
                xy = pos_by_id[s + 1]
                if xy == want_xy:
                    found = s
                    break
            if found is not None:
                id2s[pid] = found
                matched.add(pid)

    # Fallback: identity for any missing
    for pid in range(1, P + 1):
        if pid not in id2s:
            id2s[pid] = pid - 1

    s2id = {s: pid for pid, s in id2s.items()}
    return id2s, s2id


def pack_actions_in_s_order(actions_by_id, id2s, P):
    """
    Convert UI id -> action name into absolute index order list [a_s0, a_s1, ...].
    action names must be keys of AIDX.
    """
    acts_s = ["stay"] * P
    for pid, name in actions_by_id.items():
        s = id2s.get(pid, pid - 1)
        acts_s[s] = name if name in AIDX else "stay"
    return acts_s


def normalize_action(name: str) -> str:
    """Map UI/legacy action names to engine names, fall back to 'stay'."""
    if not name:
        return "stay"
    key = str(name).strip().lower()
    mapped = _ACTION_ALIASES.get(key, key)  # map if alias; otherwise keep as-is
    return mapped if mapped in AIDX else "stay"


def _object_to_char(sym) -> str:
    if sym == "d":
        return "d"
    if sym == "o":
        return "o"
    if sym == "t":
        return "t"
    if isinstance(sym, dict) and sym.get("type") == "soup":
        return "b"
    return "?"


def render_board(width: int, height: int, grid_chars: List[str], positions_by_id: dict, objects: dict) -> str:
    base = []
    for row in grid_chars:
        base.append(list("".join(" " if ch.isdigit() else ch for ch in row)))

    for (x, y), sym in objects.items():
        if 0 <= x < width and 0 <= y < height:
            base[y][x] = _object_to_char(sym)

    for pid, (x, y) in positions_by_id.items():
        if 0 <= x < width and 0 <= y < height:
            base[y][x] = str(pid)[-1]

    return "\n".join("".join(row) for row in base)


def render_state_text(
    *,
    env: OvercookedMadrona,
    grid_chars: List[str],
    tick: int,
    step_budget: int,
    total_reward: float,
    recent_positions: Dict[int, List[tuple[int, int]]],
    recent_actions: Dict[int, List[str]],
) -> str:
    pos_by_id, dir_by_id, held_by_id, objects = decode_positions_dirs_held_and_objects(env)
    pots = decode_pots_from_slot0(env, grid_chars)
    board = render_board(int(env.width), int(env.height), grid_chars, pos_by_id, objects)

    lines = []
    lines.append(f"=== STEP {tick} / {step_budget} ===")
    lines.append(f"Total reward: {total_reward}")
    lines.append(board)
    lines.append("")
    lines.append("Players:")
    for pid in range(1, int(env.num_players) + 1):
        lines.append(
            f"  P{pid}: pos={pos_by_id[pid]} facing={dir_by_id[pid]} held={held_by_id[pid]}"
        )
        history = recent_positions.get(pid, [])
        if history:
            lines.append(f"      recent_positions={history}")
        action_history = recent_actions.get(pid, [])
        if action_history:
            lines.append(f"      recent_actions={action_history}")

    if objects:
        lines.append("Loose objects:")
        for (x, y), sym in sorted(objects.items()):
            lines.append(f"  ({x},{y}): {sym}")

    if pots:
        lines.append("Pots:")
        for pot in pots:
            lines.append(
                f"  ({pot['x']},{pot['y']}): state={pot['state']} "
                f"onions={pot['onions']} tomatoes={pot['tomatoes']} "
                f"remaining={pot['remaining']:.0f} ready={pot['ready']}"
            )

    return "\n".join(lines)
