from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from typing import Optional

import numpy as np
import torch
from torch.distributions import Normal
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from .hdf5_dataset import GammaHDF5Dataset
from .vae_model import GammaVAE


class GammaVAETrainer:
    def __init__(
        self,
        *,
        model: GammaVAE,
        train_dataset: GammaHDF5Dataset,
        val_dataset: GammaHDF5Dataset,
        test_dataset: Optional[GammaHDF5Dataset],
        vae_cfg,
        device: torch.device | str,
    ) -> None:
        self.model = model.to(device)
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.vae_cfg = vae_cfg
        self.device = torch.device(device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=vae_cfg.learning_rate,
            weight_decay=vae_cfg.weight_decay,
        )
        self.kl_0 = float(vae_cfg.init_kl_penalty)
        self.kl_t = float(vae_cfg.kl_penalty)
        self.kl_penalty = self.kl_0
        self.meaningful_idle_action = int(vae_cfg.meaningful_idle_action)

    def make_loader(self, dataset: GammaHDF5Dataset, *, train: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.vae_cfg.batch_size if train else self.vae_cfg.eval_batch_size,
            shuffle=train,
            num_workers=0,
            drop_last=False,
        )

    def update_kl_penalty(self, epoch: int, epochs: int) -> None:
        if epochs <= 1:
            self.kl_penalty = self.kl_t
            return
        ratio = float(epoch) / float(epochs - 1)
        self.kl_penalty = self.kl_0 + ratio * (self.kl_t - self.kl_0)

    def _prepare_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            "obs": batch["obs"].to(self.device, non_blocking=True).to(torch.float32),
            "actions": batch["actions"].to(self.device, non_blocking=True).to(torch.long),
            "mask": batch["mask"].to(self.device, non_blocking=True).to(torch.float32),
        }

    def objective(self, batch: dict[str, torch.Tensor], *, update: bool) -> tuple[torch.Tensor, dict[str, float]]:
        data = self._prepare_batch(batch)
        obs = data["obs"]
        actions = data["actions"]
        mask = data["mask"]
        batch_size = float(actions.shape[0])

        out = self.model(obs, actions, mask)
        logits = out.logits
        dist = out.distribution
        log_prob = dist.log_prob(actions)
        valid_count = mask.sum().clamp_min(1.0)

        # Match original GAMMA scaling: sum log-prob across each chunk, then average over samples.
        log_likelihood_per_sample = (log_prob * mask).sum(dim=1)
        log_likelihood = log_likelihood_per_sample.mean()
        entropy_per_sample = (dist.entropy() * mask).sum(dim=1)
        entropy = entropy_per_sample.mean()
        prior = Normal(
            torch.zeros_like(out.q_z.mean),
            torch.ones_like(out.q_z.stddev),
        )
        kl_per_sample = torch.distributions.kl_divergence(out.q_z, prior).sum(-1)
        kl = kl_per_sample.mean()
        loss = -(log_likelihood - self.kl_penalty * kl)

        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            correct = (pred == actions).to(torch.float32)
            action_acc = (correct * mask).sum() / valid_count

            meaningful_mask = mask * (actions != self.meaningful_idle_action).to(torch.float32)
            meaningful_count = meaningful_mask.sum()
            if float(meaningful_count.item()) > 0.0:
                meaningful_action_acc = (correct * meaningful_mask).sum() / meaningful_count
            else:
                meaningful_action_acc = torch.zeros((), dtype=torch.float32, device=self.device)

        if update:
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_(self.model.parameters(), self.vae_cfg.max_grad_norm)
            self.optimizer.step()

        info = {
            "loss": float(loss.detach().item()),
            "log_likelihood": float(log_likelihood.detach().item()),
            "kl": float(kl.detach().item()),
            "entropy": float(entropy.detach().item()),
            "action_acc": float(action_acc.detach().item()),
            "meaningful_action_acc": float(meaningful_action_acc.detach().item()),
            "num_samples": batch_size,
            "num_valid": float(valid_count.detach().item()),
            "kl_penalty": float(self.kl_penalty),
        }
        return loss, info

    def run_epoch(self, dataset: GammaHDF5Dataset, *, update: bool) -> dict[str, float]:
        if update:
            self.model.train()
            dataset.reset()
        else:
            self.model.eval()
            dataset.reset()

        loader = self.make_loader(dataset, train=update)
        values: dict[str, list[float]] = defaultdict(list)
        context = nullcontext() if update else torch.no_grad()
        with context:
            for batch in loader:
                _loss, info = self.objective(batch, update=update)
                for key, value in info.items():
                    values[key].append(value)

        return self._summarize(values)

    @staticmethod
    def _summarize(values: dict[str, list[float]]) -> dict[str, float]:
        summary: dict[str, float] = {}
        sample_weights = np.asarray(values.get("num_samples", []), dtype=np.float64)
        weights = np.asarray(values.get("num_valid", []), dtype=np.float64)
        for key, vals in values.items():
            arr = np.asarray(vals, dtype=np.float64)
            if key == "num_valid":
                summary[key] = float(arr.sum())
            elif key == "num_samples":
                summary[key] = float(arr.sum())
            elif key in {
                "loss",
                "log_likelihood",
                "kl",
                "entropy",
                "kl_penalty",
            } and sample_weights.size == arr.size and sample_weights.sum() > 0:
                summary[key] = float(np.average(arr, weights=sample_weights))
            elif key in {
                "action_acc",
                "meaningful_action_acc",
            } and weights.size == arr.size and weights.sum() > 0:
                summary[key] = float(np.average(arr, weights=weights))
            else:
                summary[key] = float(arr.mean())
        return summary

    def train_one_epoch(self, *, epoch: int, epochs: int) -> dict[str, float]:
        self.update_kl_penalty(epoch, epochs)
        return self.run_epoch(self.train_dataset, update=True)

    def validate_one_epoch(self) -> dict[str, float]:
        return self.run_epoch(self.val_dataset, update=False)

    def test_one_epoch(self) -> Optional[dict[str, float]]:
        if self.test_dataset is None:
            return None
        return self.run_epoch(self.test_dataset, update=False)
