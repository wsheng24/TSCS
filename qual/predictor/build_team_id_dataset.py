from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from inf_div.config import default_pool_root
from qual.config import DEFAULT_LAYOUT, default_predictor_root

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MAX_SEQ_LEN = 20
DEFAULT_FEATURE_NAMES = ("x", "y", "facing", "held", "action")
DEFAULT_SCORE_THRESHOLD_FRACTION = 0.0


@dataclass(frozen=True)
class RolloutRecord:
    path: Path
    path_str: str
    layout: str
    seed_id: int
    team_id: int
    update_id: int
    rollout_kind: str
    rollout_seed: int
    num_steps: int
    label_id: int
    label_name: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a processed team-ID trajectory dataset from iscs_mep rollout files."
    )
    parser.add_argument("--layout", type=str, default=DEFAULT_LAYOUT, help="Single layout to process.")
    parser.add_argument("--pool-root", type=Path, default=None, help="Stage 1 pool. Default: runs/inf_div_pool/<layout>.")
    parser.add_argument("--predictor-root", type=Path, default=None, help="Predictor folder. Default: runs/predictor/<layout>.")
    parser.add_argument(
        "--rollout-dir",
        type=Path,
        default=None,
        help="Optional override for the rollout_data directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override for the processed_data directory.",
    )
    parser.add_argument(
        "--evaluation-summary",
        type=Path,
        default=None,
        help="Optional override for evaluation_summary.json used to filter checkpoints.",
    )
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN, help="Maximum history length.")
    parser.add_argument("--split-seed", type=int, default=12345, help="Random seed for rollout-level split.")
    parser.add_argument(
        "--train-frac",
        type=float,
        default=0.8,
        help="Train fraction for rollout-level split.",
    )
    parser.add_argument(
        "--val-frac",
        type=float,
        default=0.1,
        help="Validation fraction for rollout-level split.",
    )
    parser.add_argument(
        "--selected-agents",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit agent ids to include. Defaults to all team members present in the rollout.",
    )
    parser.add_argument(
        "--features",
        type=str,
        nargs="+",
        default=list(DEFAULT_FEATURE_NAMES),
        help="Per-agent feature names to concatenate.",
    )
    parser.add_argument(
        "--score-threshold-frac",
        type=float,
        default=DEFAULT_SCORE_THRESHOLD_FRACTION,
        help="Keep only checkpoints with checkpoint_score >= frac * best team score.",
    )
    return parser.parse_args()


def repo_relative_str(path: Path) -> str:
    path = path.resolve()
    try:
        return str(path.relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    predictor_root = (args.predictor_root or default_predictor_root(args.layout)).resolve()
    pool_root = args.pool_root or default_pool_root(args.layout)
    rollout_dir = (args.rollout_dir or (predictor_root / "rollout_data")).resolve()
    output_dir = (args.output_dir or (predictor_root / "processed_data")).resolve()
    evaluation_summary = (args.evaluation_summary or (pool_root / "evaluation_summary.json")).resolve()
    return predictor_root, rollout_dir, output_dir, evaluation_summary


def load_rollout_manifest(rollout_dir: Path) -> list[dict[str, Any]]:
    manifest_path = rollout_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing rollout manifest: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def load_evaluation_summary(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing evaluation summary: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_allowed_checkpoint_set(
    evaluation_summary: dict[str, Any],
    *,
    threshold_frac: float,
) -> tuple[set[tuple[int, int, int]], dict[tuple[int, int], float]]:
    teams = evaluation_summary.get("teams")
    if not isinstance(teams, dict):
        raise ValueError("evaluation_summary.json is missing the 'teams' mapping")

    best_scores_by_team: dict[tuple[int, int], float] = {}
    allowed: set[tuple[int, int, int]] = set()

    for seed_key, team_map in teams.items():
        if not isinstance(team_map, dict) or not seed_key.startswith("seed"):
            continue
        seed_id = int(seed_key[4:])
        for team_key, checkpoints in team_map.items():
            team_id = int(team_key)
            if not checkpoints:
                continue
            checkpoint_scores = [float(item["checkpoint_score"]) for item in checkpoints]
            best_score = max(checkpoint_scores)
            best_scores_by_team[(seed_id, team_id)] = best_score
            threshold = threshold_frac * best_score
            for item in checkpoints:
                update_id = int(item["update"])
                checkpoint_score = float(item["checkpoint_score"])
                if checkpoint_score >= threshold:
                    allowed.add((seed_id, team_id, update_id))

    return allowed, best_scores_by_team


def check_manifest_scored(manifest: list[dict[str, Any]], evaluation_summary: dict[str, Any], summary_path: Path) -> None:
    """Raise if a rollout checkpoint has no checkpoint score in the evaluation summary."""
    scored = {
        (int(seed_key[4:]), int(team_key), int(item["update"]))
        for seed_key, team_map in evaluation_summary["teams"].items()
        if isinstance(team_map, dict) and seed_key.startswith("seed")
        for team_key, checkpoints in team_map.items()
        for item in checkpoints
    }
    rollout_checkpoints = {(int(e["seed_id"]), int(e["team_id"]), int(e["update_id"])) for e in manifest}
    missing = sorted(rollout_checkpoints - scored)
    if missing:
        names = ", ".join(f"seed{s}/team{t}/upd{u:04d}" for s, t, u in missing)
        raise ValueError(f"{summary_path} has no score for these rollout checkpoints: {names}")


def build_label_map(manifest: list[dict[str, Any]]) -> dict[tuple[int, int], int]:
    pairs = sorted({(int(entry["seed_id"]), int(entry["team_id"])) for entry in manifest})
    return {pair: idx for idx, pair in enumerate(pairs)}


def normalize_manifest_path(path_str: str) -> tuple[Path, str]:
    path = Path(path_str)
    if path.is_absolute():
        resolved = path.resolve()
    else:
        resolved = (REPO_ROOT / path).resolve()
    return resolved, repo_relative_str(resolved)


def filter_manifest_by_score(
    manifest: list[dict[str, Any]],
    *,
    allowed_checkpoints: set[tuple[int, int, int]],
) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for entry in manifest:
        key = (int(entry["seed_id"]), int(entry["team_id"]), int(entry["update_id"]))
        if key in allowed_checkpoints:
            filtered.append(entry)
    return filtered


def make_rollout_records(manifest: list[dict[str, Any]], label_map: dict[tuple[int, int], int]) -> list[RolloutRecord]:
    records: list[RolloutRecord] = []
    for entry in manifest:
        seed_id = int(entry["seed_id"])
        team_id = int(entry["team_id"])
        label_id = int(label_map[(seed_id, team_id)])
        resolved_path, relative_path = normalize_manifest_path(str(entry["path"]))
        records.append(
            RolloutRecord(
                path=resolved_path,
                path_str=relative_path,
                layout=str(entry["layout"]),
                seed_id=seed_id,
                team_id=team_id,
                update_id=int(entry["update_id"]),
                rollout_kind=str(entry["rollout_kind"]),
                rollout_seed=int(entry["rollout_seed"]),
                num_steps=int(entry["num_steps"]),
                label_id=label_id,
                label_name=f"seed{seed_id}_team{team_id}",
            )
        )
    return records


def infer_selected_agents(rollout_path: Path, explicit_selected_agents: tuple[int, ...] | None) -> tuple[int, ...]:
    with np.load(rollout_path, allow_pickle=False) as data:
        if "x" not in data.files:
            raise KeyError(f"Missing feature 'x' in rollout {rollout_path}")
        num_agents = int(data["x"].shape[1])

    if explicit_selected_agents is None:
        return tuple(range(num_agents))

    for agent_id in explicit_selected_agents:
        if agent_id < 0 or agent_id >= num_agents:
            raise ValueError(
                f"Selected agent {agent_id} is out of range for rollout {rollout_path} with {num_agents} agents."
            )
    return explicit_selected_agents


def stratified_rollout_split(
    records: list[RolloutRecord],
    *,
    train_frac: float,
    val_frac: float,
    split_seed: int,
) -> dict[str, list[RolloutRecord]]:
    if not (0.0 < train_frac < 1.0):
        raise ValueError("--train-frac must be in (0, 1)")
    if not (0.0 <= val_frac < 1.0):
        raise ValueError("--val-frac must be in [0, 1)")
    test_frac = 1.0 - train_frac - val_frac
    if test_frac <= 0.0:
        raise ValueError("train/val fractions must leave positive mass for test split")

    rng = random.Random(split_seed)
    by_label: dict[int, list[RolloutRecord]] = {}
    for record in records:
        by_label.setdefault(record.label_id, []).append(record)

    splits = {"train": [], "val": [], "test": []}
    for label_id in sorted(by_label):
        items = list(by_label[label_id])
        rng.shuffle(items)
        n = len(items)

        n_train = int(round(n * train_frac))
        n_val = int(round(n * val_frac))
        n_test = n - n_train - n_val

        if n >= 3:
            if n_train <= 0:
                n_train = 1
            if n_val <= 0:
                n_val = 1
            if n_test <= 0:
                n_test = 1
            while n_train + n_val + n_test > n:
                if n_train >= max(n_val, n_test) and n_train > 1:
                    n_train -= 1
                elif n_val >= n_test and n_val > 1:
                    n_val -= 1
                else:
                    n_test -= 1
        else:
            n_train = max(1, n - 1)
            n_val = 0 if n == 1 else 1
            n_test = n - n_train - n_val

        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train:n_train + n_val])
        splits["test"].extend(items[n_train + n_val:])

    return splits


def validate_feature_schema(
    rollout_path: Path,
    *,
    feature_names: tuple[str, ...],
    selected_agents: tuple[int, ...],
) -> dict[str, tuple[tuple[int, ...], str]]:
    with np.load(rollout_path, allow_pickle=False) as data:
        schema: dict[str, tuple[tuple[int, ...], str]] = {}
        for name in feature_names:
            if name not in data.files:
                raise KeyError(f"Missing feature '{name}' in rollout {rollout_path}")
            arr = data[name]
            if arr.ndim != 2:
                raise ValueError(f"Feature '{name}' must have shape (T, P), got {arr.shape} in {rollout_path}")
            for agent_id in selected_agents:
                if agent_id < 0 or agent_id >= arr.shape[1]:
                    raise ValueError(
                        f"Selected agent {agent_id} is out of range for rollout {rollout_path} with {arr.shape[1]} agents."
                    )
            schema[name] = (tuple(arr.shape), str(arr.dtype))
        return schema


def make_sequence_samples(
    record: RolloutRecord,
    *,
    max_seq_len: int,
    selected_agents: tuple[int, ...],
    feature_names: tuple[str, ...],
) -> dict[str, list[Any]]:
    with np.load(record.path, allow_pickle=False) as data:
        tensors = {name: data[name] for name in feature_names}
        num_steps = int(data["num_steps"])

    feature_dim = len(selected_agents) * len(feature_names)
    result: dict[str, list[Any]] = {
        "X": [],
        "mask": [],
        "y": [],
        "seed_id": [],
        "team_id": [],
        "update_id": [],
        "rollout_kind": [],
        "rollout_seed": [],
        "source_path": [],
        "timestep_idx": [],
    }

    for t in range(num_steps):
        start = 0 if t + 1 <= max_seq_len else t + 1 - max_seq_len
        end = t + 1
        history_len = end - start

        seq = np.zeros((max_seq_len, feature_dim), dtype=np.int16)
        mask = np.zeros((max_seq_len,), dtype=np.int8)
        dest_start = max_seq_len - history_len

        for rel_t, src_t in enumerate(range(start, end)):
            flat_features: list[int] = []
            for agent_id in selected_agents:
                for feature_name in feature_names:
                    value = tensors[feature_name][src_t, agent_id]
                    flat_features.append(int(value))
            seq[dest_start + rel_t] = np.asarray(flat_features, dtype=np.int16)

        mask[dest_start:] = 1

        result["X"].append(seq)
        result["mask"].append(mask)
        result["y"].append(record.label_id)
        result["seed_id"].append(record.seed_id)
        result["team_id"].append(record.team_id)
        result["update_id"].append(record.update_id)
        result["rollout_kind"].append(record.rollout_kind)
        result["rollout_seed"].append(record.rollout_seed)
        result["source_path"].append(record.path_str)
        result["timestep_idx"].append(t)

    return result


def merge_example_dicts(example_dicts: list[dict[str, list[Any]]], *, max_seq_len: int, feature_dim: int) -> dict[str, np.ndarray]:
    merged: dict[str, list[Any]] = {
        "X": [],
        "mask": [],
        "y": [],
        "seed_id": [],
        "team_id": [],
        "update_id": [],
        "rollout_kind": [],
        "rollout_seed": [],
        "source_path": [],
        "timestep_idx": [],
    }
    for example_dict in example_dicts:
        for key in merged:
            merged[key].extend(example_dict[key])

    if not merged["y"]:
        return {
            "X": np.empty((0, max_seq_len, feature_dim), dtype=np.int16),
            "mask": np.empty((0, max_seq_len), dtype=np.int8),
            "y": np.empty((0,), dtype=np.int16),
            "seed_id": np.empty((0,), dtype=np.int16),
            "team_id": np.empty((0,), dtype=np.int16),
            "update_id": np.empty((0,), dtype=np.int32),
            "rollout_kind": np.empty((0,), dtype=str),
            "rollout_seed": np.empty((0,), dtype=np.int64),
            "source_path": np.empty((0,), dtype=str),
            "timestep_idx": np.empty((0,), dtype=np.int16),
        }

    return {
        "X": np.stack(merged["X"], axis=0).astype(np.int16, copy=False),
        "mask": np.stack(merged["mask"], axis=0).astype(np.int8, copy=False),
        "y": np.asarray(merged["y"], dtype=np.int16),
        "seed_id": np.asarray(merged["seed_id"], dtype=np.int16),
        "team_id": np.asarray(merged["team_id"], dtype=np.int16),
        "update_id": np.asarray(merged["update_id"], dtype=np.int32),
        "rollout_kind": np.asarray(merged["rollout_kind"], dtype=str),
        "rollout_seed": np.asarray(merged["rollout_seed"], dtype=np.int64),
        "source_path": np.asarray(merged["source_path"], dtype=str),
        "timestep_idx": np.asarray(merged["timestep_idx"], dtype=np.int16),
    }


def build_split_dataset(
    records: list[RolloutRecord],
    *,
    max_seq_len: int,
    selected_agents: tuple[int, ...],
    feature_names: tuple[str, ...],
) -> dict[str, np.ndarray]:
    feature_dim = len(selected_agents) * len(feature_names)
    per_rollout = [
        make_sequence_samples(
            record,
            max_seq_len=max_seq_len,
            selected_agents=selected_agents,
            feature_names=feature_names,
        )
        for record in records
    ]
    return merge_example_dicts(per_rollout, max_seq_len=max_seq_len, feature_dim=feature_dim)


def write_processed_split(
    *,
    output_path: Path,
    split_name: str,
    dataset: dict[str, np.ndarray],
    max_seq_len: int,
    selected_agents: tuple[int, ...],
    feature_names: tuple[str, ...],
    label_names: list[str],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        split=np.array(split_name),
        max_seq_len=np.array(max_seq_len, dtype=np.int16),
        selected_agents=np.asarray(selected_agents, dtype=np.int8),
        feature_names=np.asarray(feature_names, dtype=str),
        label_names=np.asarray(label_names, dtype=str),
        **dataset,
    )


def build_dataset_manifest(
    *,
    layout: str,
    rollout_dir: Path,
    output_dir: Path,
    evaluation_summary_path: Path,
    splits: dict[str, list[RolloutRecord]],
    datasets: dict[str, dict[str, np.ndarray]],
    max_seq_len: int,
    selected_agents: tuple[int, ...],
    feature_names: tuple[str, ...],
    label_map: dict[tuple[int, int], int],
    score_threshold_frac: float,
    allowed_checkpoints: set[tuple[int, int, int]],
    best_scores_by_team: dict[tuple[int, int], float],
    filtered_manifest_count: int,
    original_manifest_count: int,
) -> dict[str, Any]:
    label_items = sorted(label_map.items(), key=lambda item: item[1])
    manifest: dict[str, Any] = {
        "layout": layout,
        "rollout_dir": repo_relative_str(rollout_dir),
        "output_dir": repo_relative_str(output_dir),
        "evaluation_summary": repo_relative_str(evaluation_summary_path),
        "max_seq_len": max_seq_len,
        "selected_agents": list(selected_agents),
        "feature_names": list(feature_names),
        "feature_dim": len(selected_agents) * len(feature_names),
        "num_classes": len(label_map),
        "score_threshold_frac": score_threshold_frac,
        "num_rollouts_before_filter": original_manifest_count,
        "num_rollouts_after_filter": filtered_manifest_count,
        "num_allowed_checkpoints": len(allowed_checkpoints),
        "label_map": [
            {"label_id": label_id, "seed_id": seed_id, "team_id": team_id, "label_name": f"seed{seed_id}_team{team_id}"}
            for (seed_id, team_id), label_id in label_items
        ],
        "allowed_team_scores": [
            {
                "seed_id": seed_id,
                "team_id": team_id,
                "best_team_score": best_score,
                "threshold_score": score_threshold_frac * best_score,
            }
            for (seed_id, team_id), best_score in sorted(best_scores_by_team.items())
        ],
        "splits": {},
    }

    for split_name in ("train", "val", "test"):
        split_records = splits[split_name]
        per_label_rollouts: dict[str, int] = {}
        for record in split_records:
            per_label_rollouts[record.label_name] = per_label_rollouts.get(record.label_name, 0) + 1

        manifest["splits"][split_name] = {
            "num_rollouts": len(split_records),
            "num_samples": int(datasets[split_name]["y"].shape[0]),
            "rollouts_per_label": per_label_rollouts,
            "rollout_paths": [record.path_str for record in split_records],
        }

    return manifest


def print_stats(
    *,
    schema: dict[str, tuple[tuple[int, ...], str]],
    splits: dict[str, list[RolloutRecord]],
    datasets: dict[str, dict[str, np.ndarray]],
    max_seq_len: int,
    selected_agents: tuple[int, ...],
    feature_names: tuple[str, ...],
    label_map: dict[tuple[int, int], int],
    score_threshold_frac: float,
    original_manifest_count: int,
    filtered_manifest_count: int,
) -> None:
    print("Feature schema:")
    for name in feature_names:
        shape, dtype = schema[name]
        print(f"  {name}: shape={shape}, dtype={dtype}")

    print("\nBuilder configuration:")
    print(f"  max_seq_len={max_seq_len}")
    print(f"  selected_agents={selected_agents}")
    print(f"  feature_names={feature_names}")
    print(f"  per_timestep_feature_dim={len(selected_agents) * len(feature_names)}")
    print(f"  num_classes={len(label_map)}")
    print(f"  score_threshold_frac={score_threshold_frac}")
    print(f"  rollouts_before_filter={original_manifest_count}")
    print(f"  rollouts_after_filter={filtered_manifest_count}")

    print("\nSplit stats:")
    for split_name in ("train", "val", "test"):
        X = datasets[split_name]["X"]
        mask = datasets[split_name]["mask"]
        y = datasets[split_name]["y"]
        print(
            f"  {split_name}: rollouts={len(splits[split_name])}, "
            f"samples={y.shape[0]}, X_shape={tuple(X.shape)}, mask_shape={tuple(mask.shape)}"
        )


def main() -> None:
    args = parse_args()
    if args.max_seq_len <= 0:
        raise ValueError("--max-seq-len must be positive")
    if not (0.0 <= float(args.score_threshold_frac) <= 1.0):
        raise ValueError("--score-threshold-frac must be in [0, 1]")

    explicit_selected_agents = None if args.selected_agents is None else tuple(int(v) for v in args.selected_agents)
    feature_names = tuple(str(v) for v in args.features)
    predictor_root, rollout_dir, output_dir, evaluation_summary_path = resolve_paths(args)

    manifest = load_rollout_manifest(rollout_dir)
    if not manifest:
        raise RuntimeError(f"No rollout entries found in {rollout_dir}")
    original_manifest_count = len(manifest)

    evaluation_summary = load_evaluation_summary(evaluation_summary_path)
    allowed_checkpoints, best_scores_by_team = build_allowed_checkpoint_set(
        evaluation_summary,
        threshold_frac=float(args.score_threshold_frac),
    )
    check_manifest_scored(manifest, evaluation_summary, evaluation_summary_path)
    manifest = filter_manifest_by_score(manifest, allowed_checkpoints=allowed_checkpoints)
    if not manifest:
        raise RuntimeError("No rollout entries remain after applying checkpoint-score filtering")

    label_map = build_label_map(manifest)
    records = make_rollout_records(manifest, label_map)
    selected_agents = infer_selected_agents(records[0].path, explicit_selected_agents)
    schema = validate_feature_schema(records[0].path, feature_names=feature_names, selected_agents=selected_agents)
    splits = stratified_rollout_split(
        records,
        train_frac=float(args.train_frac),
        val_frac=float(args.val_frac),
        split_seed=int(args.split_seed),
    )

    datasets: dict[str, dict[str, np.ndarray]] = {}
    label_names = [f"seed{seed_id}_team{team_id}" for (seed_id, team_id), _ in sorted(label_map.items(), key=lambda item: item[1])]
    for split_name in ("train", "val", "test"):
        datasets[split_name] = build_split_dataset(
            splits[split_name],
            max_seq_len=int(args.max_seq_len),
            selected_agents=selected_agents,
            feature_names=feature_names,
        )

    print(f"Predictor root: {repo_relative_str(predictor_root)}")
    print(f"Rollout dir: {repo_relative_str(rollout_dir)}")
    print(f"Output dir: {repo_relative_str(output_dir)}")
    print(f"Evaluation summary: {repo_relative_str(evaluation_summary_path)}\n")
    print_stats(
        schema=schema,
        splits=splits,
        datasets=datasets,
        max_seq_len=int(args.max_seq_len),
        selected_agents=selected_agents,
        feature_names=feature_names,
        label_map=label_map,
        score_threshold_frac=float(args.score_threshold_frac),
        original_manifest_count=original_manifest_count,
        filtered_manifest_count=len(manifest),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "val", "test"):
        write_processed_split(
            output_path=output_dir / f"{split_name}.npz",
            split_name=split_name,
            dataset=datasets[split_name],
            max_seq_len=int(args.max_seq_len),
            selected_agents=selected_agents,
            feature_names=feature_names,
            label_names=label_names,
        )

    dataset_manifest = build_dataset_manifest(
        layout=str(args.layout),
        rollout_dir=rollout_dir,
        output_dir=output_dir,
        evaluation_summary_path=evaluation_summary_path,
        splits=splits,
        datasets=datasets,
        max_seq_len=int(args.max_seq_len),
        selected_agents=selected_agents,
        feature_names=feature_names,
        label_map=label_map,
        score_threshold_frac=float(args.score_threshold_frac),
        allowed_checkpoints=allowed_checkpoints,
        best_scores_by_team=best_scores_by_team,
        filtered_manifest_count=len(manifest),
        original_manifest_count=original_manifest_count,
    )
    (output_dir / "split_manifest.json").write_text(json.dumps(dataset_manifest, indent=2), encoding="utf-8")

    label_manifest = {
        "num_classes": len(label_map),
        "labels": dataset_manifest["label_map"],
    }
    (output_dir / "label_map.json").write_text(json.dumps(label_manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
