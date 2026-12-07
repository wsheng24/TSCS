# marl_ctde_empowerment/influence/interact_seq_trainer.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal

import torch
import torch.nn.functional as F
from torch import nn

from ..core.posterior_net import PosteriorNet
from .interact_seq_calc import interact_seq_lift_from_logits


@dataclass
class InteractSeqStats:
    loss_total: float
    acc_influence: float


class InteractSeqTrainer:
    """
    Sequence-level INTERACT event lift (direct event model, K-step horizon handled upstream).

    Event label per target agent j at time t:
        y_{j,t}^{(K)} = 1  iff  agent j takes INTERACT at least once within next K steps.

    Models:
      - Influence (per ordered pair i->j):
          q_{i->j}(y | s_t, a_t^i)
      - Baseline (per target j):
          w_j(y | s_t)

    Intrinsic (lift vs baseline):
        r^{Δp,(K)}_{i,t}
          = 1/(P-1) * sum_{j != i} [
                q_{i->j}(y=1 | s_t, a_t^i) - w_j(y=1 | s_t)
            ]

    Notes:
      - This trainer does NOT build y^{(K)} from rollouts. Upstream code (Runner) must:
          * build y_ep (B,P) labels from actions_{t+1:t+K}
          * apply done/episode-end masking (skip invalid windows)
      - Training uses cross-entropy on y (binary classes 0/1).
    """

    def __init__(
        self,
        *,
        num_players: int,
        num_actions: int,
        device: torch.device | str = "cuda",
        lr: float = 3e-4,
        weight_decay: float = 0.0,
        max_grad_norm: float = 1.0,
        label_smoothing: float = 0.0,
        event_num_classes: int = 2,
        event_class_index: int = 1,
    ) -> None:
        self.num_players = int(num_players)
        self.num_actions = int(num_actions)
        self.device = torch.device(device)
        self.max_grad_norm = float(max_grad_norm)

        self.event_num_classes = int(event_num_classes)
        self.event_class_index = int(event_class_index)

        assert self.event_num_classes >= 2, "event_num_classes must be >= 2."
        assert 0 <= self.event_class_index < self.event_num_classes, (
            "event_class_index must be in [0, event_num_classes)."
        )

        P = self.num_players
        Y = self.event_num_classes

        # Influence heads q_{i->j}(y | s_t, a_t^i)
        self.influence: list[list[PosteriorNet]] = []

        # Baseline heads w_j(y | s_t)
        self.baseline: list[PosteriorNet] = []

        params: list[nn.Parameter] = []

        for i in range(P):
            row: list[PosteriorNet] = []
            for j in range(P):
                net_ij = PosteriorNet(num_actions=Y).to(self.device)
                row.append(net_ij)
                params += list(net_ij.parameters())
            self.influence.append(row)

        for j in range(P):
            base_j = PosteriorNet(num_actions=Y).to(self.device)
            self.baseline.append(base_j)
            params += list(base_j.parameters())

        self.opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
        self.criterion = nn.CrossEntropyLoss(
            label_smoothing=label_smoothing if label_smoothing > 0.0 else 0.0
        )

    # ------------------------------------------------------------------ #
    # Public API: intrinsic reward
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def compute_intrinsic(
        self,
        *,
        s_t_epwhc: torch.Tensor,        # (B, P, W, H, C)
        actions_t_ep: torch.Tensor,     # (B, P)
        reduce_over_agents: Literal["mean", "sum"] = "mean",
    ) -> torch.Tensor:
        """
        Compute per-agent sequence-event lift intrinsic rewards, shape (B, P).
        """
        B, P, _, _, _ = s_t_epwhc.shape
        assert P == self.num_players, f"num_players mismatch: {P} vs {self.num_players}"

        s_t = s_t_epwhc.to(self.device, dtype=torch.float32)
        a_t = actions_t_ep.to(self.device, dtype=torch.long)

        logits_infl_bppY = self._forward_influence_logits(s_t=s_t, actions_t=a_t)  # (B,P,P,Y)
        logits_base_bpY = self._forward_baseline_logits(s_t=s_t)                  # (B,P,Y)

        r_bp = interact_seq_lift_from_logits(
            logits_influence_epij_y=logits_infl_bppY,
            logits_baseline_epj_y=logits_base_bpY,
            event_class_index=self.event_class_index,
            reduce_over_agents=reduce_over_agents,
        )  # (B,P)
        return r_bp

    # ------------------------------------------------------------------ #
    # Public API: training
    # ------------------------------------------------------------------ #
    def train_step(
        self,
        *,
        s_t_epwhc: torch.Tensor,         # (B, P, W, H, C)
        actions_t_ep: torch.Tensor,      # (B, P) = a_t
        event_y_ep: torch.Tensor,        # (B, P) in {0,1} or {0..Y-1}
        batch_size: int,
        epochs: int = 1,
        shuffle: bool = True,
    ) -> Dict[str, float]:
        """
        Train all q_{i->j} and w_j by cross-entropy on event labels y_{j,t}^{(K)}.

        - Influence heads q_{i->j} are conditioned on (s_t, a_t^i) and predict y_j.
        - Baseline heads w_j are conditioned only on s_t and also predict y_j.
        """
        B, P, _, _, _ = s_t_epwhc.shape
        assert P == self.num_players, f"num_players mismatch: {P} vs {self.num_players}"

        s_t = s_t_epwhc.to(self.device, dtype=torch.float32)     # (B,P,W,H,C)
        a_t = actions_t_ep.to(self.device, dtype=torch.long)     # (B,P)
        y = event_y_ep.to(self.device, dtype=torch.long)         # (B,P)

        s_flat_bD = s_t.view(B, -1)  # (B, D_state)

        total_loss = 0.0
        total_acc_inf = 0.0
        n_steps = 0

        for _ in range(int(epochs)):
            if shuffle:
                idx = torch.randperm(B, device=self.device)
            else:
                idx = torch.arange(B, device=self.device)

            for start in range(0, B, int(batch_size)):
                batch_idx = idx[start:start + int(batch_size)]
                if batch_idx.numel() == 0:
                    continue

                sb = s_flat_bD[batch_idx]   # (b, D_state)
                a_t_b = a_t[batch_idx]      # (b, P)
                y_b = y[batch_idx]          # (b, P)
                bsz = sb.size(0)

                onehot_t_bPA = F.one_hot(
                    a_t_b,
                    num_classes=self.num_actions,
                ).to(torch.float32)  # (b,P,A)

                loss_inf = 0.0
                loss_base = 0.0
                correct_inf = 0.0
                count_inf = 0
                num_pairs = max(1, P * (P - 1))

                # Influence heads q_{i->j}
                for i in range(P):
                    onehot_i = onehot_t_bPA[:, i, :]            # (b,A)
                    feat_i = torch.cat([sb, onehot_i], dim=-1)  # (b, D_state + A)

                    for j in range(P):
                        if i == j:
                            continue

                        logits_ij = self.influence[i][j](feat_i)   # (b, Y)
                        target_j = y_b[:, j]                       # (b,)

                        li = self.criterion(logits_ij, target_j)
                        loss_inf = loss_inf + li

                        preds_ij = logits_ij.argmax(dim=-1)
                        correct_inf += (preds_ij == target_j).float().sum().item()
                        count_inf += bsz

                # Baseline heads w_j
                for j in range(P):
                    logits_base_j = self.baseline[j](sb)        # (b, Y)
                    target_j = y_b[:, j]                        # (b,)
                    lb = self.criterion(logits_base_j, target_j)
                    loss_base = loss_base + lb

                loss_inf = loss_inf / float(num_pairs)
                loss_base = loss_base / float(max(P, 1))
                loss_total = loss_inf + loss_base

                self.opt.zero_grad(set_to_none=True)
                loss_total.backward()
                nn.utils.clip_grad_norm_(list(self._all_parameters()), self.max_grad_norm)
                self.opt.step()

                total_loss += float(loss_total.item())
                if count_inf > 0:
                    total_acc_inf += correct_inf / float(count_inf)
                n_steps += 1

        if n_steps > 0:
            total_loss /= n_steps
            total_acc_inf /= n_steps

        return {
            "loss_total": float(total_loss),
            "acc_influence": float(total_acc_inf),
        }

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _all_parameters(self):
        for row in self.influence:
            for net in row:
                for p in net.parameters():
                    if p.requires_grad:
                        yield p
        for net in self.baseline:
            for p in net.parameters():
                if p.requires_grad:
                    yield p

    def _forward_influence_logits(
        self,
        *,
        s_t: torch.Tensor,          # (B, P, W, H, C)
        actions_t: torch.Tensor,    # (B, P)
    ) -> torch.Tensor:
        """
        Forward pass through all q_{i->j} to obtain logits:

            logits_influence_bppY: (B, P, P, Y)
              - dim 1: source agent i
              - dim 2: target agent j
        """
        B, P, _, _, _ = s_t.shape
        assert P == self.num_players

        s_flat_bD = s_t.view(B, -1)  # (B, D_state)
        a_t = actions_t.to(self.device, dtype=torch.long)
        onehot_bPA = F.one_hot(a_t, num_classes=self.num_actions).to(torch.float32)  # (B,P,A)

        logits_influence = torch.empty(
            B, P, P, self.event_num_classes, device=self.device, dtype=torch.float32
        )

        for i in range(P):
            onehot_i = onehot_bPA[:, i, :]                      # (B,A)
            feat_i = torch.cat([s_flat_bD, onehot_i], dim=-1)   # (B, D_state + A)

            for j in range(P):
                logits_influence[:, i, j, :] = self.influence[i][j](feat_i)

        return logits_influence

    def _forward_baseline_logits(
        self,
        *,
        s_t: torch.Tensor,          # (B, P, W, H, C)
    ) -> torch.Tensor:
        """
        Forward pass through all w_j to obtain baseline logits:

            logits_baseline_bpY: (B, P, Y)
              - dim 1: target agent j
        """
        B, P, _, _, _ = s_t.shape
        assert P == self.num_players

        s_flat_bD = s_t.view(B, -1)  # (B, D_state)

        logits_baseline = torch.empty(
            B, P, self.event_num_classes, device=self.device, dtype=torch.float32
        )

        for j in range(P):
            logits_baseline[:, j, :] = self.baseline[j](s_flat_bD)

        return logits_baseline
