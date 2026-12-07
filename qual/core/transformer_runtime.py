from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from qual.predictor.transformer_classifier import TransformerClassifier

from .paths import repo_path, repo_relative_str


@dataclass
class FrozenTransformerBundle:
    model: TransformerClassifier
    checkpoint_path: Path
    label_names: list[str]
    quality_scores: torch.Tensor | None
    selected_agents: list[int]
    feature_names: list[str]
    max_seq_len: int
    input_dim: int
    num_classes: int
    embedding_definition: str
    posterior_definition: str

    def to(self, device: torch.device | str) -> "FrozenTransformerBundle":
        self.model.to(device)
        if self.quality_scores is not None:
            self.quality_scores = self.quality_scores.to(device)
        return self

    @torch.no_grad()
    def infer(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, embedding = self.model(x, mask)
        posterior = torch.softmax(logits, dim=-1)
        quality = posterior @ self.quality_scores
        return logits, embedding, posterior, quality

    @torch.no_grad()
    def embed(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return the predictor embedding only, without computing Q."""
        return self.model(x, mask)[1]

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_path": repo_relative_str(self.checkpoint_path),
            "label_names": list(self.label_names),
            "selected_agents": list(self.selected_agents),
            "feature_names": list(self.feature_names),
            "max_seq_len": self.max_seq_len,
            "input_dim": self.input_dim,
            "num_classes": self.num_classes,
            "embedding_definition": self.embedding_definition,
            "posterior_definition": self.posterior_definition,
        }


def _seed_team_from_label(label_name: str) -> tuple[int, int]:
    prefix, team_part = label_name.split("_team", maxsplit=1)
    seed_id = int(prefix.replace("seed", "", 1))
    team_id = int(team_part)
    return seed_id, team_id


def _load_quality_score_map(evaluation_summary_path: Path) -> dict[str, float]:
    payload = json.loads(evaluation_summary_path.read_text(encoding="utf-8"))
    best_by_team = payload.get("best_by_team")
    if not isinstance(best_by_team, list):
        raise ValueError(f"evaluation summary missing 'best_by_team': {evaluation_summary_path}")

    quality_by_label: dict[str, float] = {}
    for item in best_by_team:
        seed_id = int(item["seed_id"])
        team_id = int(item["team_id"])
        quality_score = float(item["quality_score"])
        quality_by_label[f"seed{seed_id}_team{team_id}"] = quality_score
    return quality_by_label


def resolve_transformer_checkpoint(training_runs_root: str | Path, run_name: str | None, checkpoint_name: str) -> Path:
    root = repo_path(training_runs_root)
    if not root.is_dir():
        raise FileNotFoundError(f"training_runs root not found: {root}")

    if run_name is not None:
        checkpoint_path = root / run_name / checkpoint_name
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"transformer checkpoint not found: {checkpoint_path}")
        return checkpoint_path.resolve()

    run_dirs = [p for p in sorted(root.iterdir()) if p.is_dir() and (p / checkpoint_name).is_file()]
    if len(run_dirs) != 1:
        names = ", ".join(p.name for p in run_dirs) or "none"
        raise FileNotFoundError(
            f"Expected exactly one predictor run with {checkpoint_name} under {root}, found: {names}. "
            "Choose one with --transformer-run-name (train_best_response) or --run-name (evaluate_team_id_transformer)."
        )
    return (run_dirs[0] / checkpoint_name).resolve()


def _quality_scores(evaluation_summary_path: str | Path, label_names: list[str]) -> torch.Tensor:
    """Return each predictor class's quality score from the evaluation summary, in class order."""
    evaluation_summary = repo_path(evaluation_summary_path)
    if not evaluation_summary.is_file():
        raise FileNotFoundError(f"evaluation summary not found: {evaluation_summary}")
    quality_by_label = _load_quality_score_map(evaluation_summary)
    missing = [label for label in label_names if label not in quality_by_label]
    if missing:
        raise ValueError(
            f"evaluation summary missing quality scores for transformer labels: {missing[:5]}"
        )
    return torch.tensor([quality_by_label[label] for label in label_names], dtype=torch.float32)


def load_frozen_transformer_bundle(
    *,
    training_runs_root: str | Path,
    run_name: str | None,
    checkpoint_name: str,
    evaluation_summary_path: str | Path | None,
    device: torch.device | str = "cpu",
) -> FrozenTransformerBundle:
    checkpoint_path = resolve_transformer_checkpoint(training_runs_root, run_name, checkpoint_name)

    checkpoint = _load_checkpoint_cross_platform(checkpoint_path)
    label_names = [str(v) for v in checkpoint["label_names"]]
    selected_agents = [int(v) for v in checkpoint["selected_agents"]]
    feature_names = [str(v) for v in checkpoint["feature_names"]]
    max_seq_len = int(checkpoint["max_seq_len"])
    input_dim = int(checkpoint["input_dim"])
    num_classes = int(checkpoint["num_classes"])
    args = dict(checkpoint.get("args", {}))

    model = TransformerClassifier(
        input_dim=input_dim,
        num_classes=num_classes,
        max_seq_len=max_seq_len,
        d_model=int(args.get("d_model", 64)),
        num_heads=int(args.get("num_heads", 4)),
        num_layers=int(args.get("num_layers", 2)),
        dim_feedforward=int(args.get("dim_feedforward", 128)),
        dropout=float(args.get("dropout", 0.1)),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    quality_scores = None if evaluation_summary_path is None else _quality_scores(evaluation_summary_path, label_names)

    bundle = FrozenTransformerBundle(
        model=model,
        checkpoint_path=checkpoint_path,
        label_names=label_names,
        quality_scores=quality_scores,
        selected_agents=selected_agents,
        feature_names=feature_names,
        max_seq_len=max_seq_len,
        input_dim=input_dim,
        num_classes=num_classes,
        embedding_definition=str(
            checkpoint.get(
                "embedding_definition",
                "Phase-2 continuous latent c_t after masked mean pooling and LayerNorm, before dropout and head",
            )
        ),
        posterior_definition=str(checkpoint.get("posterior_definition", "softmax(logits) = p_t(j)")),
    )
    return bundle.to(device)


def _load_checkpoint_cross_platform(checkpoint_path: Path) -> dict[str, Any]:
    """
    Allow Linux to load checkpoints that were saved on Windows and contain
    pickled pathlib.WindowsPath objects in metadata such as argparse fields.
    """
    original_windows_path = pathlib.WindowsPath
    try:
        pathlib.WindowsPath = pathlib.PureWindowsPath  # type: ignore[assignment]
        return torch.load(checkpoint_path, map_location="cpu")
    finally:
        pathlib.WindowsPath = original_windows_path  # type: ignore[assignment]
