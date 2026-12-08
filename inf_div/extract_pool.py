from __future__ import annotations

import argparse
import math
import re
import shutil
from collections import defaultdict
from pathlib import Path

from .config import DEFAULT_LAYOUT, DEFAULT_RUN_PREFIX


RUN_PATTERN = re.compile(r"^(.+)_seed(\d+)$")
ACTOR_PATTERN = re.compile(r"^team(\d+)_actor(\d+)_upd(\d+)\.pt$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract the last actor snapshot before each team-switch into a pooled folder "
            "grouped by layout and seed."
        )
    )
    parser.add_argument(
        "--layout",
        default=DEFAULT_LAYOUT,
        help="Layout name embedded in the run folder, for example 'pipeline_three_agents'.",
    )
    parser.add_argument(
        "--run-prefix",
        default=DEFAULT_RUN_PREFIX,
        help="Run folder prefix, as passed to train_population.py.",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
        help="Root directory containing run folders.",
    )
    parser.add_argument(
        "--dest-root",
        type=Path,
        default=None,
        help="Root directory for the extracted pool. Default: runs/<run-prefix>_pool.",
    )
    parser.add_argument(
        "--include-seed0",
        action="store_true",
        help="Include seed0 runs. By default they are skipped.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned copies without writing files.",
    )
    return parser.parse_args()


def infer_snapshot_interval(team_updates: list[int]) -> int:
    diffs = [b - a for a, b in zip(team_updates, team_updates[1:]) if b > a]
    if not diffs:
        raise ValueError("Need at least two update tags to infer snapshot interval.")

    interval = diffs[0]
    for diff in diffs[1:]:
        interval = math.gcd(interval, diff)

    if interval <= 0:
        raise ValueError(f"Invalid inferred snapshot interval: {interval}")
    return interval


def select_pre_switch_updates(team_updates: list[int]) -> list[int]:
    if not team_updates:
        return []
    if len(team_updates) == 1:
        return team_updates[:]

    ordered = sorted(team_updates)
    interval = infer_snapshot_interval(ordered)

    selected: list[int] = []
    for idx, update in enumerate(ordered):
        is_last = idx == len(ordered) - 1
        next_gap = None if is_last else ordered[idx + 1] - update
        if is_last or next_gap > interval:
            selected.append(update)
    return selected


def collect_team_updates(checkpoint_dir: Path) -> dict[int, list[int]]:
    updates_by_team: dict[int, set[int]] = defaultdict(set)

    for path in checkpoint_dir.iterdir():
        match = ACTOR_PATTERN.match(path.name)
        if match is None:
            continue
        team_id = int(match.group(1))
        update = int(match.group(3))
        updates_by_team[team_id].add(update)

    return {team_id: sorted(updates) for team_id, updates in sorted(updates_by_team.items())}


def collect_actor_indices(checkpoint_dir: Path) -> dict[int, list[int]]:
    actors_by_team: dict[int, set[int]] = defaultdict(set)

    for path in checkpoint_dir.iterdir():
        match = ACTOR_PATTERN.match(path.name)
        if match is None:
            continue
        team_id = int(match.group(1))
        actor_idx = int(match.group(2))
        actors_by_team[team_id].add(actor_idx)

    return {
        team_id: sorted(actor_indices)
        for team_id, actor_indices in sorted(actors_by_team.items())
    }


def copy_selected_checkpoints(
    *,
    checkpoint_dir: Path,
    destination_dir: Path,
    actor_indices_by_team: dict[int, list[int]],
    selected_updates_by_team: dict[int, list[int]],
    dry_run: bool,
) -> int:
    copied = 0
    if not dry_run:
        destination_dir.mkdir(parents=True, exist_ok=True)
        for existing in destination_dir.glob("*.pt"):
            existing.unlink()

    for team_id, updates in selected_updates_by_team.items():
        actor_indices = actor_indices_by_team.get(team_id, [])
        if not actor_indices:
            raise FileNotFoundError(f"No actor shards found for team{team_id} in {checkpoint_dir}")
        for update in updates:
            for actor_idx in actor_indices:
                src = checkpoint_dir / f"team{team_id}_actor{actor_idx}_upd{update:04d}.pt"
                if not src.is_file():
                    raise FileNotFoundError(f"Missing checkpoint shard: {src}")
                dst = destination_dir / src.name
                if dry_run:
                    print(f"[dry-run] {src} -> {dst}")
                else:
                    shutil.copy2(src, dst)
                copied += 1
    return copied


def main() -> None:
    args = parse_args()
    dest_root = args.dest_root or Path("runs") / f"{args.run_prefix}_pool"

    runs_root = args.runs_root
    if not runs_root.is_dir():
        raise FileNotFoundError(f"Runs root not found: {runs_root}")

    layout_token = f"{args.run_prefix}_{args.layout}_"
    matched_runs: list[tuple[int, Path]] = []
    for run_dir in sorted(runs_root.iterdir()):
        if not run_dir.is_dir():
            continue
        match = RUN_PATTERN.match(run_dir.name)
        if match is None:
            continue
        base_name, seed_text = match.groups()
        seed = int(seed_text)
        if not args.include_seed0 and seed == 0:
            continue
        if not base_name.startswith(layout_token):
            continue
        matched_runs.append((seed, run_dir))

    if not matched_runs:
        raise FileNotFoundError(
            f"No runs found for layout '{args.layout}' under {runs_root}"
        )

    total_copied = 0
    for seed, run_dir in matched_runs:
        checkpoint_dir = run_dir / "checkpoints"
        if not checkpoint_dir.is_dir():
            raise FileNotFoundError(f"Missing checkpoints directory: {checkpoint_dir}")

        updates_by_team = collect_team_updates(checkpoint_dir)
        actor_indices_by_team = collect_actor_indices(checkpoint_dir)
        if not updates_by_team:
            raise FileNotFoundError(f"No actor snapshot checkpoints found in {checkpoint_dir}")

        selected_updates_by_team = {
            team_id: select_pre_switch_updates(updates)
            for team_id, updates in updates_by_team.items()
        }

        destination_dir = dest_root / args.layout / f"seed{seed}"
        copied = copy_selected_checkpoints(
            checkpoint_dir=checkpoint_dir,
            destination_dir=destination_dir,
            actor_indices_by_team=actor_indices_by_team,
            selected_updates_by_team=selected_updates_by_team,
            dry_run=args.dry_run,
        )
        total_copied += copied

        summary = ", ".join(
            f"team{team_id}={len(updates)}"
            for team_id, updates in sorted(selected_updates_by_team.items())
        )
        print(f"{run_dir.name} -> {destination_dir} | copied={copied} | {summary}")

    print(f"Total copied checkpoint shards: {total_copied}")


if __name__ == "__main__":
    main()
