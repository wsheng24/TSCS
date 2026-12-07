from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from qual.config import DEFAULT_LAYOUT, default_predictor_root
from qual.predictor.transformer_classifier import TransformerClassifier


@dataclass
class SplitData:
    X: np.ndarray
    mask: np.ndarray
    y: np.ndarray
    label_names: list[str]
    selected_agents: list[int]
    feature_names: list[str]
    max_seq_len: int


class SequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(self, split: SplitData) -> None:
        self.X = torch.from_numpy(split.X.astype(np.float32, copy=False))
        self.mask = torch.from_numpy(split.mask.astype(np.int64, copy=False))
        self.y = torch.from_numpy(split.y.astype(np.int64, copy=False))

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.X[idx], self.mask[idx], self.y[idx]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a transformer classifier for team-ID prediction.")
    parser.add_argument("--layout", type=str, default=DEFAULT_LAYOUT, help="Layout name; selects the default predictor folder.")
    parser.add_argument("--predictor-root", type=Path, default=None, help="Predictor folder. Default: runs/predictor/<layout>.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Processed dataset directory. Default: <predictor-root>/processed_data.")
    parser.add_argument("--runs-dir", type=Path, default=None, help="Output directory for training runs. Default: <predictor-root>/training_runs.")
    parser.add_argument("--run-name", type=str, default=None, help="Optional explicit run name.")
    parser.add_argument("--seed", type=int, default=1, help="Random seed.")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size.")
    parser.add_argument("--epochs", type=int, default=500, help="Maximum number of epochs.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--patience", type=int, default=25, help="Early stopping patience on validation accuracy.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers.")
    parser.add_argument("--d-model", type=int, default=64, help="Transformer model width.")
    parser.add_argument("--num-heads", type=int, default=4, help="Transformer attention heads.")
    parser.add_argument("--num-layers", type=int, default=2, help="Transformer encoder layers.")
    parser.add_argument("--dim-feedforward", type=int, default=128, help="Transformer FFN dimension.")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate.")
    return parser.parse_args()


def resolve_dirs(args: argparse.Namespace) -> None:
    """Fill --data-dir and --runs-dir from --predictor-root when they are not given."""
    predictor_root = args.predictor_root or default_predictor_root(args.layout)
    args.data_dir = args.data_dir or predictor_root / "processed_data"
    args.runs_dir = args.runs_dir or predictor_root / "training_runs"


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(path: Path) -> SplitData:
    with np.load(path, allow_pickle=False) as data:
        return SplitData(
            X=data["X"],
            mask=data["mask"],
            y=data["y"],
            label_names=[str(v) for v in data["label_names"].tolist()],
            selected_agents=[int(v) for v in data["selected_agents"].tolist()],
            feature_names=[str(v) for v in data["feature_names"].tolist()],
            max_seq_len=int(data["max_seq_len"]),
        )


def check_label_names(train: SplitData, others: dict[str, SplitData]) -> None:
    """Raise if a split's label_names differ from the training split's."""
    for name, split in others.items():
        if split.label_names != train.label_names:
            raise ValueError(f"{name} label_names {split.label_names} differ from train label_names {train.label_names}")


def print_dataset_stats(name: str, split: SplitData) -> None:
    counts = np.bincount(split.y, minlength=len(split.label_names))
    print(
        f"{name}: X_shape={tuple(split.X.shape)}, mask_shape={tuple(split.mask.shape)}, "
        f"y_shape={tuple(split.y.shape)}, classes={len(split.label_names)}"
    )
    print(f"{name}: samples_per_class={counts.tolist()}")


def make_loader(split: SplitData, *, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(
        SequenceDataset(split),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    mat = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_idx, pred_idx in zip(y_true.tolist(), y_pred.tolist()):
        mat[int(true_idx), int(pred_idx)] += 1
    return mat


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return 0.0
    return float((y_true == y_pred).mean())


def balanced_accuracy_score(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    cm = confusion_matrix(y_true, y_pred, num_classes)
    recalls: list[float] = []
    for class_idx in range(num_classes):
        denom = int(cm[class_idx].sum())
        if denom > 0:
            recalls.append(float(cm[class_idx, class_idx]) / float(denom))
    return float(np.mean(recalls)) if recalls else 0.0


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    num_classes: int,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_embeddings: list[np.ndarray] = []

    with torch.no_grad():
        for X, mask, y in loader:
            X = X.to(device)
            mask = mask.to(device)
            y = y.to(device)
            logits, embedding = model(X, mask)
            loss = criterion(logits, y)

            batch_size = int(y.size(0))
            total_loss += float(loss.item()) * batch_size
            total_examples += batch_size
            all_targets.append(y.cpu().numpy())
            all_preds.append(logits.argmax(dim=-1).cpu().numpy())
            all_embeddings.append(embedding.cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0) if all_targets else np.empty((0,), dtype=np.int64)
    y_pred = np.concatenate(all_preds, axis=0) if all_preds else np.empty((0,), dtype=np.int64)
    embeddings = np.concatenate(all_embeddings, axis=0) if all_embeddings else np.empty((0, 0), dtype=np.float32)
    metrics = {
        "loss": total_loss / max(total_examples, 1),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred, num_classes),
        "confusion_matrix": confusion_matrix(y_true, y_pred, num_classes),
        "y_true": y_true,
        "y_pred": y_pred,
        "embeddings": embeddings,
    }
    return metrics


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    criterion: nn.Module,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0

    for X, mask, y in loader:
        X = X.to(device)
        mask = mask.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(X, mask)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        batch_size = int(y.size(0))
        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size

    return total_loss / max(total_examples, 1)


def export_confusion_matrix(path: Path, matrix: np.ndarray, label_names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("label," + ",".join(label_names) + "\n")
        for label_name, row in zip(label_names, matrix):
            f.write(label_name + "," + ",".join(str(int(v)) for v in row.tolist()) + "\n")


def build_run_dir(args: argparse.Namespace) -> Path:
    if args.run_name:
        run_name = args.run_name
    else:
        run_name = (
            f"seed{args.seed}"
            f"_lr{args.lr:g}"
            f"_bs{args.batch_size}"
            f"_dm{args.d_model}"
            f"_h{args.num_heads}"
            f"_L{args.num_layers}"
        )
    run_dir = args.runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def main() -> None:
    args = parse_args()
    resolve_dirs(args)
    set_random_seed(int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_split = load_split(args.data_dir / "train.npz")
    val_split = load_split(args.data_dir / "val.npz")
    test_split = load_split(args.data_dir / "test.npz")
    check_label_names(train_split, {"val": val_split, "test": test_split})

    print_dataset_stats("train", train_split)
    print_dataset_stats("val", val_split)
    print_dataset_stats("test", test_split)
    print(
        f"selected_agents={train_split.selected_agents}, feature_names={train_split.feature_names}, "
        f"max_seq_len={train_split.max_seq_len}, input_dim={train_split.X.shape[-1]}"
    )
    print(
        "Latent outputs: embedding is the Phase-2 continuous latent c_t; "
        "softmax(logits) gives the posterior p_t(j)."
    )

    train_loader = make_loader(
        train_split,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
    )
    val_loader = make_loader(
        val_split,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
    )
    test_loader = make_loader(
        test_split,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
    )

    num_classes = len(train_split.label_names)
    model = TransformerClassifier(
        input_dim=int(train_split.X.shape[-1]),
        num_classes=num_classes,
        max_seq_len=int(train_split.max_seq_len),
        d_model=int(args.d_model),
        num_heads=int(args.num_heads),
        num_layers=int(args.num_layers),
        dim_feedforward=int(args.dim_feedforward),
        dropout=float(args.dropout),
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    run_dir = build_run_dir(args)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")

    best_val_accuracy = -1.0
    best_epoch = -1
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    best_ckpt_path = run_dir / "best_model.pt"

    start_time = time.time()
    for epoch in range(1, int(args.epochs) + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, criterion)
        train_metrics = evaluate(model, train_loader, device, criterion, num_classes)
        val_metrics = evaluate(model, val_loader, device, criterion, num_classes)

        epoch_summary = {
            "epoch": epoch,
            "train_loss_epoch": train_loss,
            "train_loss_eval": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_balanced_accuracy": train_metrics["balanced_accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
        }
        history.append(epoch_summary)

        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_loss:.4f} "
            f"train_acc={train_metrics['accuracy']:.4f} "
            f"train_bal_acc={train_metrics['balanced_accuracy']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} "
            f"val_bal_acc={val_metrics['balanced_accuracy']:.4f}"
        )

        if val_metrics["accuracy"] > best_val_accuracy:
            best_val_accuracy = float(val_metrics["accuracy"])
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "epoch": epoch,
                    "best_val_accuracy": best_val_accuracy,
                    "label_names": train_split.label_names,
                    "selected_agents": train_split.selected_agents,
                    "feature_names": train_split.feature_names,
                    "max_seq_len": train_split.max_seq_len,
                    "input_dim": int(train_split.X.shape[-1]),
                    "num_classes": num_classes,
                    "embedding_definition": (
                        "Phase-2 continuous latent c_t taken after masked mean pooling and LayerNorm, "
                        "before dropout and the final classification head"
                    ),
                    "posterior_definition": "softmax(logits) = p_t(j)",
                },
                best_ckpt_path,
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= int(args.patience):
            print(f"Early stopping at epoch {epoch} after {epochs_without_improvement} epochs without improvement.")
            break

    checkpoint = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    final_train = evaluate(model, train_loader, device, criterion, num_classes)
    final_val = evaluate(model, val_loader, device, criterion, num_classes)
    final_test = evaluate(model, test_loader, device, criterion, num_classes)

    export_confusion_matrix(run_dir / "confusion_train.csv", final_train["confusion_matrix"], train_split.label_names)
    export_confusion_matrix(run_dir / "confusion_val.csv", final_val["confusion_matrix"], train_split.label_names)
    export_confusion_matrix(run_dir / "confusion_test.csv", final_test["confusion_matrix"], train_split.label_names)
    np.save(run_dir / "confusion_train.npy", final_train["confusion_matrix"])
    np.save(run_dir / "confusion_val.npy", final_val["confusion_matrix"])
    np.save(run_dir / "confusion_test.npy", final_test["confusion_matrix"])

    summary = {
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
        "elapsed_seconds": time.time() - start_time,
        "embedding_definition": (
            "embedding is the Phase-2 continuous latent c_t after masked mean pooling and LayerNorm, "
            "before dropout and the final classification head"
        ),
        "posterior_definition": "softmax(logits) gives the posterior p_t(j)",
        "train": {
            "loss": final_train["loss"],
            "accuracy": final_train["accuracy"],
            "balanced_accuracy": final_train["balanced_accuracy"],
        },
        "val": {
            "loss": final_val["loss"],
            "accuracy": final_val["accuracy"],
            "balanced_accuracy": final_val["balanced_accuracy"],
        },
        "test": {
            "loss": final_test["loss"],
            "accuracy": final_test["accuracy"],
            "balanced_accuracy": final_test["balanced_accuracy"],
        },
        "history": history,
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nFinal metrics:")
    print(
        f"train: loss={final_train['loss']:.4f}, acc={final_train['accuracy']:.4f}, "
        f"bal_acc={final_train['balanced_accuracy']:.4f}"
    )
    print(
        f"val:   loss={final_val['loss']:.4f}, acc={final_val['accuracy']:.4f}, "
        f"bal_acc={final_val['balanced_accuracy']:.4f}"
    )
    print(
        f"test:  loss={final_test['loss']:.4f}, acc={final_test['accuracy']:.4f}, "
        f"bal_acc={final_test['balanced_accuracy']:.4f}"
    )
    print(f"Best checkpoint: {best_ckpt_path}")
    print(f"Run directory: {run_dir}")


if __name__ == "__main__":
    main()

