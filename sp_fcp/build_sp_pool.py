"""Build the SP partner pool for FCP from finished SP runs.

Reads runs/sp_<layout>_seed<N>/ (written by train_ppo --env-backend selfplay_vec) and writes
<pool-root>/<layout>/seed<N>/ plus a schema-1 manifest.json that fcp_vec reads.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from inf_div.config import DEFAULT_LAYOUT

DEFAULT_RUNS_ROOT = Path("runs")
DEFAULT_POOL_ROOT = DEFAULT_RUNS_ROOT / "sp_pool"
FINAL_MODEL = "ppo_ego_sp.zip"
DEFAULT_CHECKPOINT_STEPS = (999936, 5999616, 10999296, 15998976, 20998656, 25998336, 29998080)
MANIFEST_SCHEMA = 1


def sp_run_name(layout: str, seed: int) -> str:
    """Return the SP run folder name for a layout and seed."""
    return f"sp_{layout}_seed{seed}"


def checkpoint_name(step: int) -> str:
    """Return the file name of the SB3 checkpoint saved at a step."""
    return f"ppo_step_{step}_steps.zip"


def pool_files(checkpoint_steps: list[int]) -> list[str]:
    """Return the per-seed pool files: the selected checkpoints, then the final model."""
    return [checkpoint_name(step) for step in checkpoint_steps] + [FINAL_MODEL]


def find_sp_runs(runs_root: Path, layout: str) -> dict[int, Path]:
    """Return {seed: run folder} for every SP run of the layout, sorted by seed."""
    pattern = re.compile(rf"sp_{re.escape(layout)}_seed(\d+)")
    runs = {}
    for run_dir in runs_root.iterdir() if runs_root.is_dir() else []:
        match = pattern.fullmatch(run_dir.name)
        if run_dir.is_dir() and match:
            runs[int(match.group(1))] = run_dir
    if not runs:
        raise FileNotFoundError(f"No SP runs named sp_{layout}_seed<N> under {runs_root}")
    return dict(sorted(runs.items()))


def source_path(run_dir: Path, name: str) -> Path:
    """Return where an SP run keeps a pool file; raise if it is missing."""
    path = run_dir / name if name == FINAL_MODEL else run_dir / "ckpts" / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing SP checkpoint: {path}")
    return path


def rotated(files: list[str], seed: int) -> list[str]:
    """Return files rotated left by seed mod len(files), the per-seed tag order."""
    shift = seed % len(files)
    return files[shift:] + files[:shift]


def build_manifest(layout: str, seeds: list[int], files: list[str]) -> dict:
    """Return the schema-1 manifest: seed<N> -> {p<i>: file name}."""
    seed_tags = {f"seed{seed}": {f"p{i}": name for i, name in enumerate(rotated(files, seed))} for seed in seeds}
    return {"seeds": seed_tags, "layout": layout, "schema": MANIFEST_SCHEMA}


def copy_seed(sources: list[Path], seed_dir: Path) -> None:
    """Copy one seed's pool files into seed_dir."""
    seed_dir.mkdir(parents=True, exist_ok=True)
    for source in sources:
        shutil.copy2(source, seed_dir / source.name)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description="Build the SP partner pool for FCP from SP runs.")
    p.add_argument("--layout", default=DEFAULT_LAYOUT)
    p.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT,
                   help="Folder that holds the SP runs sp_<layout>_seed<N>.")
    p.add_argument("--pool-root", type=Path, default=DEFAULT_POOL_ROOT,
                   help="Pool root; the pool is written to <pool-root>/<layout>/.")
    p.add_argument("--checkpoint-steps", type=int, nargs="+", default=list(DEFAULT_CHECKPOINT_STEPS),
                   help="Steps of the ckpts/ppo_step_<N>_steps.zip files to include, besides the final model.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    runs = find_sp_runs(args.runs_root, args.layout)
    files = pool_files(args.checkpoint_steps)
    sources = {seed: [source_path(run_dir, name) for name in files] for seed, run_dir in runs.items()}
    layout_dir = args.pool_root / args.layout
    for seed, seed_sources in sources.items():
        copy_seed(seed_sources, layout_dir / f"seed{seed}")
        print(f"[seed{seed}] copied {len(seed_sources)} files from {runs[seed]}")
    manifest_path = layout_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(build_manifest(args.layout, list(runs), files), f, indent=2)
    print(f"Wrote manifest: {manifest_path} ({len(runs)} seeds x {len(files)} files)")


if __name__ == "__main__":
    main()
