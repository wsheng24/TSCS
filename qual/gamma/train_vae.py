from __future__ import annotations

import argparse
import sys
from pathlib import Path
from pprint import pformat

from qual.core.paths import repo_path

from .config_gamma import DEFAULT_LAYOUT, make_default_config
from .core.logging import build_vae_epoch_message


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train independent-agent GAMMA VAE.")
    parser.add_argument("--layout", type=str, default=DEFAULT_LAYOUT)
    parser.add_argument("--num-players", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--gpu-id", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--z-dim", type=int, default=None)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--chunk-length", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--init-kl-penalty", type=float, default=None)
    parser.add_argument("--kl-penalty", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--max-grad-norm", type=float, default=None)
    parser.add_argument("--run-root", type=Path, default=None)
    return parser.parse_args()


def _override_vae_config(cfg, args: argparse.Namespace):
    vae = cfg.vae
    values = {
        "z_dim": vae.z_dim if args.z_dim is None else args.z_dim,
        "hidden_size": vae.hidden_size if args.hidden_size is None else args.hidden_size,
        "chunk_length": vae.chunk_length if args.chunk_length is None else args.chunk_length,
        "epochs": vae.epochs if args.epochs is None else args.epochs,
        "batch_size": vae.batch_size if args.batch_size is None else args.batch_size,
        "eval_batch_size": vae.eval_batch_size if args.eval_batch_size is None else args.eval_batch_size,
        "learning_rate": vae.learning_rate if args.learning_rate is None else args.learning_rate,
        "init_kl_penalty": (
            vae.init_kl_penalty if args.init_kl_penalty is None else args.init_kl_penalty
        ),
        "kl_penalty": vae.kl_penalty if args.kl_penalty is None else args.kl_penalty,
        "weight_decay": vae.weight_decay if args.weight_decay is None else args.weight_decay,
        "max_grad_norm": vae.max_grad_norm if args.max_grad_norm is None else args.max_grad_norm,
        "meaningful_idle_action": vae.meaningful_idle_action,
        "run_root": vae.run_root if args.run_root is None else args.run_root,
        "checkpoint_every_epochs": vae.checkpoint_every_epochs,
        "log_every_epochs": vae.log_every_epochs,
    }

    from dataclasses import replace

    new_cfg = replace(cfg, vae=replace(vae, **values))
    new_cfg.validate()
    return new_cfg


def main() -> None:
    args = parse_args()
    import torch

    from .core.checkpointing import save_vae_checkpoint, save_vae_components, write_json
    from .core.hdf5_dataset import GammaHDF5Dataset
    from .core.vae_model import GammaVAE
    from .core.vae_trainer import GammaVAETrainer
    from inf_div.envs.make_env import resolve_num_players

    cfg = make_default_config(
        layout=args.layout,
        num_players=resolve_num_players(args.layout, args.num_players),
        horizon=args.horizon,
        gpu_id=args.gpu_id,
        seed=args.seed,
        dataset_path=args.dataset_path,
    )
    cfg = _override_vae_config(cfg, args)

    torch.manual_seed(cfg.train.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.train.seed)

    dataset_path = repo_path(cfg.dataset.dataset_path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"GAMMA dataset not found: {dataset_path}")

    train_dataset = GammaHDF5Dataset(
        dataset_path,
        split="train",
        chunk_length=cfg.vae.chunk_length,
        random_chunks=True,
    )
    test_dataset = GammaHDF5Dataset(
        dataset_path,
        split="test",
        chunk_length=cfg.vae.chunk_length,
        random_chunks=True,
    )
    val_dataset = test_dataset

    action_dim = test_dataset.action_dim
    if action_dim is None:
        raise RuntimeError("Dataset metadata is missing action_dim.")

    device = torch.device(f"cuda:{cfg.env.gpu_id}" if torch.cuda.is_available() else "cpu")
    model = GammaVAE(
        obs_shape=train_dataset.obs_shape,
        action_dim=action_dim,
        z_dim=cfg.vae.z_dim,
        hidden_size=cfg.vae.hidden_size,
        embed_dim=cfg.vae.hidden_size,
    )
    trainer = GammaVAETrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        vae_cfg=cfg.vae,
        device=device,
    )

    run_dir = repo_path(cfg.vae.run_dir(cfg.env))
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config_snapshot.json", cfg.to_dict())

    print("[gamma vae config]\n" + pformat(cfg.to_dict()))
    print(f"[gamma vae] dataset={dataset_path}")
    print(f"[gamma vae] run_dir={run_dir}")
    sys.stdout.flush()

    last_train_stats = {}
    last_val_stats = {}
    for epoch in range(1, cfg.vae.epochs + 1):
        last_train_stats = trainer.train_one_epoch(epoch=epoch - 1, epochs=cfg.vae.epochs)
        last_val_stats = trainer.validate_one_epoch()

        if epoch % cfg.vae.log_every_epochs == 0:
            print(
                build_vae_epoch_message(
                    epoch=epoch,
                    epochs=cfg.vae.epochs,
                    train_stats=last_train_stats,
                    val_stats=last_val_stats,
                )
            )
            sys.stdout.flush()

        latest_stats = {
            "train": last_train_stats,
            "val": last_val_stats,
        }
        save_vae_checkpoint(
            path=ckpt_dir / "latest_vae.pt",
            model=trainer.model,
            optimizer=trainer.optimizer,
            config=cfg.to_dict(),
            epoch=epoch,
            stats=latest_stats,
            metadata=train_dataset.metadata,
        )

        if epoch % cfg.vae.checkpoint_every_epochs == 0 or epoch == cfg.vae.epochs:
            save_vae_checkpoint(
                path=ckpt_dir / f"vae_epoch{epoch:04d}.pt",
                model=trainer.model,
                optimizer=trainer.optimizer,
                config=cfg.to_dict(),
                epoch=epoch,
                stats=latest_stats,
                metadata=train_dataset.metadata,
            )
            save_vae_components(
                directory=run_dir,
                model=trainer.model,
                config=cfg.to_dict(),
                metadata=train_dataset.metadata,
            )

    final_test_stats = trainer.test_one_epoch()
    if final_test_stats is not None:
        print(
            build_vae_epoch_message(
                epoch=cfg.vae.epochs,
                epochs=cfg.vae.epochs,
                train_stats=last_train_stats,
                val_stats=last_val_stats,
                test_stats=final_test_stats,
            )
        )
        write_json(run_dir / "final_test_stats.json", final_test_stats)
    save_vae_components(
        directory=run_dir,
        model=trainer.model,
        config=cfg.to_dict(),
        metadata=train_dataset.metadata,
    )

    train_dataset.close()
    test_dataset.close()


if __name__ == "__main__":
    main()
