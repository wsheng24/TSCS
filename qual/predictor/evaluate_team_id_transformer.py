from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_RUN_NAME = "seed12345_lr0.001_bs256_dm64_h4_L2"
DEFAULT_PARTNER_ROOT = REPO_ROOT / "user_study_demo" / "partner"
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT
    / "user_study_demo"
    / "neurips_experiments"
    / "trajectory_predictor_evaluation"
)
EXPECTED_MAX_SEQ_LEN = 20
EXPECTED_FEATURE_NAMES = ("x", "y", "facing", "held", "action")


@dataclass(frozen=True)
class LayoutSpec:
    alias: str
    layout: str


DEFAULT_LAYOUT_SPECS = (
    LayoutSpec("PL2", "pipeline_two_agents"),
    LayoutSpec("PL3", "pipeline"),
    LayoutSpec("AA2", "asymmetric_advantages_two_agents"),
    # The repository uses tripleway_coordination as the three-agent AA setting.
    LayoutSpec("AA3", "tripleway_coordination"),
    LayoutSpec("FC2", "forced_coordination_two_agents"),
    LayoutSpec("FC3", "forced_coordination"),
)


@dataclass(frozen=True)
class LayoutArtifacts:
    spec: LayoutSpec
    experiment_root: Path
    train_path: Path
    val_path: Path
    test_path: Path
    checkpoint_path: Path


@dataclass
class TestArrays:
    X: np.ndarray
    mask: np.ndarray
    y: np.ndarray
    source_path: np.ndarray
    timestep_idx: np.ndarray
    label_names: list[str]
    selected_agents: list[int]
    feature_names: list[str]
    max_seq_len: int


class EvaluationError(RuntimeError):
    pass


class RolloutLeakageError(EvaluationError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate frozen team-ID trajectory transformers on held-out "
            "reference-pool test trajectories. This script never retrains or "
            "regenerates preprocessing data."
        )
    )
    parser.add_argument(
        "--partner-root",
        type=Path,
        default=DEFAULT_PARTNER_ROOT,
        help="Root containing per-layout partner experiment directories.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=DEFAULT_RUN_NAME,
        help="Predictor training-run directory name used for every layout.",
    )
    parser.add_argument(
        "--layouts",
        nargs="+",
        default=None,
        help=(
            "Optional subset specified by alias or directory name. "
            "Defaults to PL2, PL3, AA2, AA3, FC2, and FC3."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device such as cpu, cuda, or auto.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for JSON, summary CSV, and confusion-matrix CSV outputs.",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Only verify artifact availability and rollout-level split disjointness.",
    )
    return parser.parse_args()


def resolve_from_repo(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def repo_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def select_layout_specs(requested: Sequence[str] | None) -> list[LayoutSpec]:
    if not requested:
        return list(DEFAULT_LAYOUT_SPECS)

    lookup: dict[str, LayoutSpec] = {}
    for spec in DEFAULT_LAYOUT_SPECS:
        lookup[spec.alias.casefold()] = spec
        lookup[spec.layout.casefold()] = spec

    selected: list[LayoutSpec] = []
    seen: set[str] = set()
    for value in requested:
        key = value.casefold()
        if key not in lookup:
            choices = ", ".join(
                f"{spec.alias} ({spec.layout})" for spec in DEFAULT_LAYOUT_SPECS
            )
            raise EvaluationError(f"Unknown layout '{value}'. Choices: {choices}")
        spec = lookup[key]
        if spec.alias not in seen:
            selected.append(spec)
            seen.add(spec.alias)
    return selected


def discover_artifacts(
    *,
    partner_root: Path,
    run_name: str,
    layout_specs: Sequence[LayoutSpec],
) -> list[LayoutArtifacts]:
    artifacts: list[LayoutArtifacts] = []
    missing: list[Path] = []

    for spec in layout_specs:
        experiment_root = (
            partner_root / spec.layout / "experiments" / "no_inf"
        ).resolve()
        processed_dir = experiment_root / "processed_data"
        run_dir = experiment_root / "training_runs" / run_name
        item = LayoutArtifacts(
            spec=spec,
            experiment_root=experiment_root,
            train_path=processed_dir / "train.npz",
            val_path=processed_dir / "val.npz",
            test_path=processed_dir / "test.npz",
            checkpoint_path=run_dir / "best_model.pt",
        )
        artifacts.append(item)
        for path in (
            item.train_path,
            item.val_path,
            item.test_path,
            item.checkpoint_path,
        ):
            if not path.is_file():
                missing.append(path)

    if missing:
        lines = "\n".join(f"  - {repo_relative(path)}" for path in missing)
        raise EvaluationError(f"Missing required evaluation artifacts:\n{lines}")
    return artifacts


def canonical_source_path(value: Any) -> str:
    return str(value).strip().replace("\\", "/").casefold()


def load_split_source_paths(path: Path) -> tuple[int, set[str]]:
    with np.load(path, allow_pickle=False) as data:
        if "source_path" not in data.files:
            raise EvaluationError(f"Missing source_path metadata in {path}")
        values = np.asarray(data["source_path"]).astype(str)
    canonical = {canonical_source_path(value) for value in values.tolist()}
    return int(values.size), canonical


def audit_layout_splits(artifacts: LayoutArtifacts) -> dict[str, Any]:
    split_paths = {
        "train": artifacts.train_path,
        "val": artifacts.val_path,
        "test": artifacts.test_path,
    }
    split_sets: dict[str, set[str]] = {}
    audit: dict[str, Any] = {"splits": {}, "pairwise_overlap": {}}

    for split_name, path in split_paths.items():
        num_windows, source_paths = load_split_source_paths(path)
        split_sets[split_name] = source_paths
        audit["splits"][split_name] = {
            "path": repo_relative(path),
            "num_windows": num_windows,
            "num_rollouts": len(source_paths),
        }

    overlaps: list[tuple[str, str, set[str]]] = []
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = split_sets[first] & split_sets[second]
        key = f"{first}_{second}"
        audit["pairwise_overlap"][key] = {
            "num_shared_rollouts": len(shared),
            "examples": sorted(shared)[:10],
        }
        if shared:
            overlaps.append((first, second, shared))

    if overlaps:
        details = []
        for first, second, shared in overlaps:
            examples = ", ".join(sorted(shared)[:5])
            details.append(
                f"{artifacts.spec.alias} {first}/{second}: "
                f"{len(shared)} shared source_path values; examples: {examples}"
            )
        raise RolloutLeakageError(
            "ROLLOUT-LEVEL LEAKAGE DETECTED. Evaluation aborted.\n"
            + "\n".join(details)
        )

    audit["status"] = "passed"
    return audit


def load_test_arrays(path: Path) -> TestArrays:
    required = {
        "X",
        "mask",
        "y",
        "source_path",
        "timestep_idx",
        "label_names",
        "selected_agents",
        "feature_names",
        "max_seq_len",
    }
    with np.load(path, allow_pickle=False) as data:
        missing = sorted(required - set(data.files))
        if missing:
            raise EvaluationError(f"{path} is missing arrays: {missing}")
        arrays = TestArrays(
            X=np.asarray(data["X"]),
            mask=np.asarray(data["mask"]),
            y=np.asarray(data["y"], dtype=np.int64),
            source_path=np.asarray(data["source_path"]).astype(str),
            timestep_idx=np.asarray(data["timestep_idx"], dtype=np.int64),
            label_names=[str(value) for value in data["label_names"].tolist()],
            selected_agents=[
                int(value) for value in data["selected_agents"].tolist()
            ],
            feature_names=[
                str(value) for value in data["feature_names"].tolist()
            ],
            max_seq_len=int(np.asarray(data["max_seq_len"]).item()),
        )

    num_examples = arrays.y.size
    aligned = {
        "X": arrays.X.shape[0],
        "mask": arrays.mask.shape[0],
        "source_path": arrays.source_path.size,
        "timestep_idx": arrays.timestep_idx.size,
    }
    bad = {name: size for name, size in aligned.items() if size != num_examples}
    if bad:
        raise EvaluationError(
            f"Misaligned test arrays in {path}: y={num_examples}, others={bad}"
        )
    if arrays.X.ndim != 3:
        raise EvaluationError(f"Expected X with shape (N, T, D), got {arrays.X.shape}")
    if arrays.mask.shape != arrays.X.shape[:2]:
        raise EvaluationError(
            f"Mask shape {arrays.mask.shape} does not match X {arrays.X.shape}"
        )
    if arrays.max_seq_len != EXPECTED_MAX_SEQ_LEN:
        raise EvaluationError(
            f"Expected history length {EXPECTED_MAX_SEQ_LEN}, "
            f"found {arrays.max_seq_len} in {path}"
        )
    if tuple(arrays.feature_names) != EXPECTED_FEATURE_NAMES:
        raise EvaluationError(
            f"Expected features {EXPECTED_FEATURE_NAMES}, "
            f"found {tuple(arrays.feature_names)} in {path}"
        )
    if arrays.X.shape[1] != arrays.max_seq_len:
        raise EvaluationError(
            f"X sequence length {arrays.X.shape[1]} does not match "
            f"metadata {arrays.max_seq_len}"
        )
    if arrays.y.size == 0:
        raise EvaluationError(f"Empty test dataset: {path}")
    if arrays.y.min() < 0 or arrays.y.max() >= len(arrays.label_names):
        raise EvaluationError(f"Out-of-range labels in {path}")
    return arrays


def import_torch() -> Any:
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise EvaluationError(
            "PyTorch is required for model evaluation but is not installed in "
            f"the current interpreter ({sys.executable})."
        ) from exc
    return torch


def resolve_device(torch_module: Any, requested: str) -> Any:
    if requested.casefold() == "auto":
        return torch_module.device(
            "cuda" if torch_module.cuda.is_available() else "cpu"
        )
    device = torch_module.device(requested)
    if device.type == "cuda" and not torch_module.cuda.is_available():
        raise EvaluationError(
            f"CUDA device '{requested}' was requested, but CUDA is unavailable."
        )
    return device


def load_checkpoint(path: Path, torch_module: Any) -> dict[str, Any]:
    original_windows_path = pathlib.WindowsPath
    try:
        # Supports checkpoints whose argparse metadata contains WindowsPath
        # objects when evaluation is run on another platform.
        pathlib.WindowsPath = pathlib.PureWindowsPath  # type: ignore[assignment]
        try:
            checkpoint = torch_module.load(
                path,
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            checkpoint = torch_module.load(path, map_location="cpu")
    finally:
        pathlib.WindowsPath = original_windows_path  # type: ignore[assignment]

    if not isinstance(checkpoint, dict):
        raise EvaluationError(f"Unexpected checkpoint payload in {path}")
    return checkpoint


def reconstruct_model(
    *,
    checkpoint_path: Path,
    test_data: TestArrays,
    torch_module: Any,
    device: Any,
) -> tuple[Any, dict[str, Any]]:
    from qual.predictor.transformer_classifier import (
        TransformerClassifier,
    )

    checkpoint = load_checkpoint(checkpoint_path, torch_module)
    required = {
        "model_state_dict",
        "label_names",
        "selected_agents",
        "feature_names",
        "max_seq_len",
        "input_dim",
        "num_classes",
    }
    missing = sorted(required - set(checkpoint))
    if missing:
        raise EvaluationError(
            f"Checkpoint {checkpoint_path} is missing metadata: {missing}"
        )

    checkpoint_labels = [str(value) for value in checkpoint["label_names"]]
    checkpoint_agents = [int(value) for value in checkpoint["selected_agents"]]
    checkpoint_features = [str(value) for value in checkpoint["feature_names"]]
    checkpoint_seq_len = int(checkpoint["max_seq_len"])
    checkpoint_input_dim = int(checkpoint["input_dim"])
    checkpoint_num_classes = int(checkpoint["num_classes"])

    mismatches: list[str] = []
    if checkpoint_labels != test_data.label_names:
        mismatches.append("label_names")
    if checkpoint_agents != test_data.selected_agents:
        mismatches.append("selected_agents")
    if checkpoint_features != test_data.feature_names:
        mismatches.append("feature_names")
    if checkpoint_seq_len != test_data.max_seq_len:
        mismatches.append("max_seq_len")
    if checkpoint_input_dim != int(test_data.X.shape[-1]):
        mismatches.append("input_dim")
    if checkpoint_num_classes != len(test_data.label_names):
        mismatches.append("num_classes")
    if mismatches:
        raise EvaluationError(
            f"Checkpoint/test metadata mismatch for {checkpoint_path}: {mismatches}"
        )

    training_args = dict(checkpoint.get("args", {}))
    model = TransformerClassifier(
        input_dim=checkpoint_input_dim,
        num_classes=checkpoint_num_classes,
        max_seq_len=checkpoint_seq_len,
        d_model=int(training_args.get("d_model", 64)),
        num_heads=int(training_args.get("num_heads", 4)),
        num_layers=int(training_args.get("num_layers", 2)),
        dim_feedforward=int(training_args.get("dim_feedforward", 128)),
        dropout=float(training_args.get("dropout", 0.1)),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    metadata = {
        "checkpoint_path": repo_relative(checkpoint_path),
        "checkpoint_epoch": (
            int(checkpoint["epoch"]) if "epoch" in checkpoint else None
        ),
        "best_val_accuracy": (
            float(checkpoint["best_val_accuracy"])
            if "best_val_accuracy" in checkpoint
            else None
        ),
        "input_dim": checkpoint_input_dim,
        "num_classes": checkpoint_num_classes,
        "max_seq_len": checkpoint_seq_len,
        "selected_agents": checkpoint_agents,
        "feature_names": checkpoint_features,
        "architecture": {
            "d_model": int(training_args.get("d_model", 64)),
            "num_heads": int(training_args.get("num_heads", 4)),
            "num_layers": int(training_args.get("num_layers", 2)),
            "dim_feedforward": int(
                training_args.get("dim_feedforward", 128)
            ),
            "dropout": float(training_args.get("dropout", 0.1)),
        },
    }
    return model, metadata


def run_batched_inference(
    *,
    model: Any,
    X: np.ndarray,
    mask: np.ndarray,
    num_classes: int,
    batch_size: int,
    torch_module: Any,
    device: Any,
) -> np.ndarray:
    if batch_size <= 0:
        raise EvaluationError("--batch-size must be positive")

    probabilities = np.empty((X.shape[0], num_classes), dtype=np.float32)
    with torch_module.inference_mode():
        for start in range(0, X.shape[0], batch_size):
            end = min(start + batch_size, X.shape[0])
            X_batch = torch_module.as_tensor(
                X[start:end],
                dtype=torch_module.float32,
                device=device,
            )
            mask_batch = torch_module.as_tensor(
                mask[start:end],
                dtype=torch_module.int64,
                device=device,
            )
            logits, _embedding = model(X_batch, mask_batch)
            probabilities[start:end] = (
                torch_module.softmax(logits, dim=-1).detach().cpu().numpy()
            )

    if not np.isfinite(probabilities).all():
        raise EvaluationError("Model produced non-finite softmax probabilities")
    return probabilities


def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (y_true, y_pred), 1)
    return matrix


def classification_metrics(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: Sequence[str],
) -> dict[str, Any]:
    if y_true.shape != y_pred.shape:
        raise EvaluationError(
            f"Metric arrays have different shapes: {y_true.shape} vs {y_pred.shape}"
        )
    if y_true.size == 0:
        raise EvaluationError("Cannot compute classification metrics on no examples")

    num_classes = len(label_names)
    matrix = confusion_matrix(y_true, y_pred, num_classes)
    true_counts = matrix.sum(axis=1)
    predicted_counts = matrix.sum(axis=0)
    true_positive = np.diag(matrix)

    precision = np.divide(
        true_positive,
        predicted_counts,
        out=np.zeros(num_classes, dtype=np.float64),
        where=predicted_counts > 0,
    )
    recall = np.divide(
        true_positive,
        true_counts,
        out=np.zeros(num_classes, dtype=np.float64),
        where=true_counts > 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros(num_classes, dtype=np.float64),
        where=(precision + recall) > 0.0,
    )

    num_correct = int(true_positive.sum())
    per_class = []
    for class_id, label_name in enumerate(label_names):
        per_class.append(
            {
                "label_id": class_id,
                "label_name": label_name,
                "sample_count": int(true_counts[class_id]),
                "predicted_count": int(predicted_counts[class_id]),
                "true_positive": int(true_positive[class_id]),
                "precision": float(precision[class_id]),
                "recall": float(recall[class_id]),
                "f1": float(f1[class_id]),
            }
        )

    return {
        "num_examples": int(y_true.size),
        "num_correct": num_correct,
        "accuracy": float(num_correct / y_true.size),
        "macro_f1": float(f1.mean()),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }


def aggregate_trajectory_predictions(
    *,
    source_paths: np.ndarray,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    label_names: Sequence[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    canonical_paths = np.asarray(
        [canonical_source_path(value) for value in source_paths.tolist()],
        dtype=str,
    )
    unique_paths, inverse = np.unique(canonical_paths, return_inverse=True)
    num_rollouts = int(unique_paths.size)
    probability_sums = np.zeros(
        (num_rollouts, probabilities.shape[1]),
        dtype=np.float64,
    )
    np.add.at(probability_sums, inverse, probabilities)
    window_counts = np.bincount(inverse, minlength=num_rollouts)
    mean_probabilities = probability_sums / window_counts[:, None]

    original_path_by_canonical: dict[str, str] = {}
    for canonical, original in zip(canonical_paths.tolist(), source_paths.tolist()):
        original_path_by_canonical.setdefault(canonical, str(original))

    rollout_targets = np.empty(num_rollouts, dtype=np.int64)
    records: list[dict[str, Any]] = []
    for rollout_idx, canonical in enumerate(unique_paths.tolist()):
        row_indices = np.flatnonzero(inverse == rollout_idx)
        labels = np.unique(y_true[row_indices])
        if labels.size != 1:
            raise EvaluationError(
                "A test rollout has more than one team label: "
                f"{original_path_by_canonical[canonical]} -> {labels.tolist()}"
            )
        rollout_targets[rollout_idx] = int(labels[0])

    rollout_predictions = mean_probabilities.argmax(axis=1).astype(np.int64)
    for rollout_idx, canonical in enumerate(unique_paths.tolist()):
        target = int(rollout_targets[rollout_idx])
        predicted = int(rollout_predictions[rollout_idx])
        records.append(
            {
                "source_path": original_path_by_canonical[canonical],
                "window_count": int(window_counts[rollout_idx]),
                "true_label_id": target,
                "true_label_name": label_names[target],
                "predicted_label_id": predicted,
                "predicted_label_name": label_names[predicted],
                "correct": bool(target == predicted),
                "predicted_confidence": float(
                    mean_probabilities[rollout_idx, predicted]
                ),
                "mean_softmax": mean_probabilities[rollout_idx].tolist(),
            }
        )

    metrics = classification_metrics(
        y_true=rollout_targets,
        y_pred=rollout_predictions,
        label_names=label_names,
    )
    metrics["aggregation"] = (
        "Arithmetic mean of softmax distributions across all stored test "
        "windows belonging to one source_path."
    )
    metrics["num_windows_aggregated"] = int(y_true.size)
    return metrics, records


def evaluate_layout(
    *,
    artifacts: LayoutArtifacts,
    split_audit: dict[str, Any],
    torch_module: Any,
    device: Any,
    batch_size: int,
) -> dict[str, Any]:
    test_data = load_test_arrays(artifacts.test_path)
    model, checkpoint_metadata = reconstruct_model(
        checkpoint_path=artifacts.checkpoint_path,
        test_data=test_data,
        torch_module=torch_module,
        device=device,
    )
    probabilities = run_batched_inference(
        model=model,
        X=test_data.X,
        mask=test_data.mask,
        num_classes=len(test_data.label_names),
        batch_size=batch_size,
        torch_module=torch_module,
        device=device,
    )
    predictions = probabilities.argmax(axis=1).astype(np.int64)

    all_window_metrics = classification_metrics(
        y_true=test_data.y,
        y_pred=predictions,
        label_names=test_data.label_names,
    )
    all_window_metrics["window_scope"] = (
        "All stored windows, including masked prefixes at timesteps 0-18."
    )

    full_context_selector = (
        test_data.mask.sum(axis=1) == test_data.max_seq_len
    )
    if not np.any(full_context_selector):
        raise EvaluationError(
            f"No full-context windows found in {artifacts.test_path}"
        )
    full_window_metrics = classification_metrics(
        y_true=test_data.y[full_context_selector],
        y_pred=predictions[full_context_selector],
        label_names=test_data.label_names,
    )
    full_window_metrics["window_scope"] = (
        "Only windows whose attention mask contains all 20 history steps."
    )

    trajectory_metrics, trajectory_predictions = (
        aggregate_trajectory_predictions(
            source_paths=test_data.source_path,
            y_true=test_data.y,
            probabilities=probabilities,
            label_names=test_data.label_names,
        )
    )

    return {
        "layout_alias": artifacts.spec.alias,
        "layout": artifacts.spec.layout,
        "experiment_root": repo_relative(artifacts.experiment_root),
        "test_dataset_path": repo_relative(artifacts.test_path),
        "split_audit": split_audit,
        "checkpoint": checkpoint_metadata,
        "dataset": {
            "X_shape": [int(value) for value in test_data.X.shape],
            "mask_shape": [int(value) for value in test_data.mask.shape],
            "num_classes": len(test_data.label_names),
            "label_names": test_data.label_names,
            "selected_agents": test_data.selected_agents,
            "feature_names": test_data.feature_names,
            "max_seq_len": test_data.max_seq_len,
            "num_prefix_windows": int((~full_context_selector).sum()),
            "num_full_context_windows": int(full_context_selector.sum()),
        },
        "window_level": {
            "all_stored_windows": all_window_metrics,
            "full_context_windows": full_window_metrics,
        },
        "trajectory_level": trajectory_metrics,
        "trajectory_predictions": trajectory_predictions,
    }


def metric_for_scope(layout_result: dict[str, Any], scope: str) -> dict[str, Any]:
    if scope == "window_all":
        return layout_result["window_level"]["all_stored_windows"]
    if scope == "window_full_context":
        return layout_result["window_level"]["full_context_windows"]
    if scope == "trajectory":
        return layout_result["trajectory_level"]
    raise KeyError(scope)


def build_overall_summary(
    layout_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    scopes = ("window_all", "window_full_context", "trajectory")
    overall: dict[str, Any] = {}
    for scope in scopes:
        metrics = [metric_for_scope(result, scope) for result in layout_results]
        total_examples = sum(int(metric["num_examples"]) for metric in metrics)
        total_correct = sum(int(metric["num_correct"]) for metric in metrics)
        overall[scope] = {
            "num_layouts": len(metrics),
            "num_examples": total_examples,
            "num_correct": total_correct,
            "micro_accuracy": float(total_correct / total_examples),
            "macro_accuracy_across_layouts": float(
                np.mean([float(metric["accuracy"]) for metric in metrics])
            ),
            "mean_layout_macro_f1": float(
                np.mean([float(metric["macro_f1"]) for metric in metrics])
            ),
        }
    return overall


def write_confusion_matrix_csv(
    path: Path,
    *,
    matrix: Sequence[Sequence[int]],
    label_names: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix_array = np.asarray(matrix, dtype=np.int64)
    expected_shape = (len(label_names), len(label_names))
    if matrix_array.shape != expected_shape:
        raise EvaluationError(
            f"Confusion matrix shape {matrix_array.shape} does not match "
            f"{expected_shape}"
        )
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["true_label", *label_names])
        for label_name, row in zip(label_names, matrix_array.tolist()):
            writer.writerow([label_name, *row])


def build_summary_rows(
    layout_results: Sequence[dict[str, Any]],
    overall: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in layout_results:
        for scope in ("window_all", "window_full_context", "trajectory"):
            metric = metric_for_scope(result, scope)
            rows.append(
                {
                    "row_type": "layout",
                    "scope": scope,
                    "layout_alias": result["layout_alias"],
                    "layout": result["layout"],
                    "num_examples": metric["num_examples"],
                    "num_correct": metric["num_correct"],
                    "accuracy": metric["accuracy"],
                    "macro_f1": metric["macro_f1"],
                }
            )

    for scope in ("window_all", "window_full_context", "trajectory"):
        metric = overall[scope]
        rows.append(
            {
                "row_type": "overall_micro",
                "scope": scope,
                "layout_alias": "ALL",
                "layout": "all_layouts",
                "num_examples": metric["num_examples"],
                "num_correct": metric["num_correct"],
                "accuracy": metric["micro_accuracy"],
                "macro_f1": "",
            }
        )
        rows.append(
            {
                "row_type": "overall_layout_macro",
                "scope": scope,
                "layout_alias": "ALL",
                "layout": "all_layouts",
                "num_examples": metric["num_layouts"],
                "num_correct": "",
                "accuracy": metric["macro_accuracy_across_layouts"],
                "macro_f1": metric["mean_layout_macro_f1"],
            }
        )
    return rows


def write_summary_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    fieldnames = (
        "row_type",
        "scope",
        "layout_alias",
        "layout",
        "num_examples",
        "num_correct",
        "accuracy",
        "macro_f1",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_split_audit(
    artifacts: Sequence[LayoutArtifacts],
    audits: dict[str, dict[str, Any]],
) -> None:
    print("Rollout-level split audit: PASSED")
    for item in artifacts:
        audit = audits[item.spec.alias]
        split_text = ", ".join(
            f"{name}={details['num_rollouts']} rollouts/"
            f"{details['num_windows']} windows"
            for name, details in audit["splits"].items()
        )
        print(f"  {item.spec.alias} ({item.spec.layout}): {split_text}")
    print("  Pairwise shared source_path count: 0 for every layout/split pair")


def format_metric(metric: dict[str, Any]) -> str:
    return (
        f"n={int(metric['num_examples'])}, "
        f"acc={float(metric['accuracy']):.4f}, "
        f"macro-F1={float(metric['macro_f1']):.4f}"
    )


def print_evaluation_summary(
    layout_results: Sequence[dict[str, Any]],
    overall: dict[str, Any],
) -> None:
    print("\nPer-layout test results:")
    for result in layout_results:
        print(f"  {result['layout_alias']} ({result['layout']})")
        print(
            "    windows/all:  "
            + format_metric(result["window_level"]["all_stored_windows"])
        )
        print(
            "    windows/full: "
            + format_metric(result["window_level"]["full_context_windows"])
        )
        print(
            "    trajectories: "
            + format_metric(result["trajectory_level"])
        )

    print("\nOverall accuracy:")
    for scope in ("window_all", "window_full_context", "trajectory"):
        metric = overall[scope]
        print(
            f"  {scope}: n={metric['num_examples']}, "
            f"micro={metric['micro_accuracy']:.4f}, "
            f"layout-macro={metric['macro_accuracy_across_layouts']:.4f}, "
            f"mean layout macro-F1={metric['mean_layout_macro_f1']:.4f}"
        )


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0:
        raise EvaluationError("--batch-size must be positive")

    partner_root = resolve_from_repo(args.partner_root)
    output_dir = resolve_from_repo(args.output_dir)
    layout_specs = select_layout_specs(args.layouts)
    artifacts = discover_artifacts(
        partner_root=partner_root,
        run_name=str(args.run_name),
        layout_specs=layout_specs,
    )

    split_audits: dict[str, dict[str, Any]] = {}
    for item in artifacts:
        split_audits[item.spec.alias] = audit_layout_splits(item)
    print_split_audit(artifacts, split_audits)

    if args.audit_only:
        print("Audit-only mode complete; no model inference or output files written.")
        return 0

    torch_module = import_torch()
    device = resolve_device(torch_module, str(args.device))
    print(f"\nInference device: {device}")

    layout_results: list[dict[str, Any]] = []
    for item in artifacts:
        print(
            f"Evaluating {item.spec.alias} ({item.spec.layout}) from "
            f"{repo_relative(item.checkpoint_path)}"
        )
        layout_results.append(
            evaluate_layout(
                artifacts=item,
                split_audit=split_audits[item.spec.alias],
                torch_module=torch_module,
                device=device,
                batch_size=int(args.batch_size),
            )
        )

    overall = build_overall_summary(layout_results)
    output_dir.mkdir(parents=True, exist_ok=True)
    confusion_dir = output_dir / "confusion_matrices"

    for result in layout_results:
        alias = str(result["layout_alias"]).casefold()
        label_names = result["dataset"]["label_names"]
        confusion_files = {
            "window_all": confusion_dir / f"{alias}_window_all_confusion.csv",
            "window_full_context": (
                confusion_dir / f"{alias}_window_full_context_confusion.csv"
            ),
            "trajectory": confusion_dir / f"{alias}_trajectory_confusion.csv",
        }
        for scope, path in confusion_files.items():
            metric = metric_for_scope(result, scope)
            write_confusion_matrix_csv(
                path,
                matrix=metric["confusion_matrix"],
                label_names=label_names,
            )
        result["output_files"] = {
            scope: repo_relative(path) for scope, path in confusion_files.items()
        }

    summary_rows = build_summary_rows(layout_results, overall)
    summary_csv_path = output_dir / "team_id_evaluation_summary.csv"
    report_json_path = output_dir / "team_id_evaluation.json"
    write_summary_csv(summary_csv_path, summary_rows)

    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_target": (
            "Held-out reference-pool trajectories from stored test.npz files"
        ),
        "excluded": [
            "human trajectories",
            "K-means",
            "retraining",
            "preprocessing regeneration",
        ],
        "configuration": {
            "partner_root": repo_relative(partner_root),
            "run_name": str(args.run_name),
            "batch_size": int(args.batch_size),
            "device": str(device),
            "layout_order": [spec.alias for spec in layout_specs],
            "history_length": EXPECTED_MAX_SEQ_LEN,
            "feature_names": list(EXPECTED_FEATURE_NAMES),
        },
        "overall": overall,
        "layouts": {
            result["layout_alias"]: result for result in layout_results
        },
        "output_files": {
            "json": repo_relative(report_json_path),
            "summary_csv": repo_relative(summary_csv_path),
            "confusion_matrix_directory": repo_relative(confusion_dir),
        },
    }
    report_json_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print_evaluation_summary(layout_results, overall)
    print("\nWrote:")
    print(f"  JSON: {repo_relative(report_json_path)}")
    print(f"  summary CSV: {repo_relative(summary_csv_path)}")
    print(f"  confusion matrices: {repo_relative(confusion_dir)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RolloutLeakageError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    except EvaluationError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
