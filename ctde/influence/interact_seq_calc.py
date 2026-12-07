# marl_ctde_empowerment/influence/interact_seq_calc.py
from __future__ import annotations

from typing import Literal

import torch


@torch.no_grad()
def interact_seq_lift_from_logits(
    *,
    logits_influence_epij_y: torch.Tensor,
    logits_baseline_epj_y: torch.Tensor,
    event_class_index: int = 1,
    reduce_over_agents: Literal["mean", "sum"] = "mean",
) -> torch.Tensor:
    """
    Compute per-agent sequence-level "INTERACT event lift" intrinsic rewards.

    Let y=1 denote the event:
        y_{j,t}^{(K)} = 1  iff  agent j takes INTERACT at least once within the next K steps.

    Influence model (per ordered pair i->j) predicts:
        q_{i->j}(y | s_t, a_t^i)

    Baseline model (per target j) predicts:
        w_j(y | s_t)

    Intrinsic (lift vs baseline):
        r^{Δp,(K)}_{i,t}
          = 1/(P-1) * sum_{j != i} [
                q_{i->j}(y=1 | s_t, a_t^i) - w_j(y=1 | s_t)
            ]

    Args:
        logits_influence_epij_y:
            Influence logits for each ordered pair (i -> j), shape (E, P, P, Y).
            Y is typically 2 (classes: 0/1).
            logits_influence_epij_y[e, i, j, :] are logits over y for target j
            under the influence model conditioned on source i.

        logits_baseline_epj_y:
            Baseline logits per target agent j, shape (E, P, Y).
            logits_baseline_epj_y[e, j, :] are logits over y under the baseline model.

        event_class_index:
            Index for the positive event class y=1 (default 1).

        reduce_over_agents:
            Aggregation over targets j != i:
              - "mean": divide by (P-1)
              - "sum":  no division

    Returns:
        r_ep: tensor of shape (E, P), where r_ep[e, i] is the intrinsic reward for agent i.
    """
    assert logits_influence_epij_y.dim() == 4, (
        f"logits_influence_epij_y must be (E,P,P,Y), got {tuple(logits_influence_epij_y.shape)}"
    )
    assert logits_baseline_epj_y.dim() == 3, (
        f"logits_baseline_epj_y must be (E,P,Y), got {tuple(logits_baseline_epj_y.shape)}"
    )

    E, P, _, Y = logits_influence_epij_y.shape
    assert logits_baseline_epj_y.shape == (E, P, Y), (
        f"logits_baseline_epj_y must be (E,P,Y), got {tuple(logits_baseline_epj_y.shape)}"
    )
    assert 0 <= int(event_class_index) < Y, (
        f"event_class_index out of range: {event_class_index} for num_classes={Y}"
    )

    # p_infl[e,i,j] = q_{i->j}(y=1 | ...)
    p_infl_epij = torch.softmax(logits_influence_epij_y, dim=-1)[..., int(event_class_index)]  # (E,P,P)

    # p_base[e,j] = w_j(y=1 | ...)
    p_base_epj = torch.softmax(logits_baseline_epj_y, dim=-1)[..., int(event_class_index)]  # (E,P)

    # Broadcast baseline over source i: (E,P) -> (E,1,P) -> (E,P,P)
    p_base_ep1j = p_base_epj.unsqueeze(1)  # (E,1,P)

    # Original ISCS lift per ordered pair (i,j):
    #   lift_epij = p_infl_epij - p_base_ep1j
    # ISCS+ variant keeps only positive lift so the intrinsic stays non-negative.
    lift_epij = torch.clamp(p_infl_epij - p_base_ep1j, min=0.0)  # (E,P,P)

    if P > 1:
        mask = (1.0 - torch.eye(P, device=lift_epij.device)).view(1, P, P)  # (1,P,P)
        lift_epij = lift_epij * mask  # zero out diagonal

        if reduce_over_agents == "mean":
            denom = float(P - 1)
        elif reduce_over_agents == "sum":
            denom = 1.0
        else:
            raise ValueError(f"Unsupported reduce_over_agents: {reduce_over_agents}")
    else:
        denom = 1.0

    # Aggregate over targets j for each source i
    r_ep = lift_epij.sum(dim=2) / denom  # (E,P)
    return r_ep
