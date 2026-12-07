# marl_ctde_empowerment/empowerment/posterior_net.py
from __future__ import annotations

import torch
from torch import nn
from torch.nn.parameter import UninitializedParameter


def _ortho_init(module: nn.Module, gain: float = 1.0) -> None:
    if isinstance(module, nn.Linear):
        # If LazyLinear hasn't been materialized yet, skip init for now.
        w = module.weight
        if isinstance(w, UninitializedParameter):
            return
        nn.init.orthogonal_(w, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class PosteriorNet(nn.Module):
    """
    Simple MLP to model p(a_t | s_t, s_{t+1}) for a single agent.
    Input x is the flattened concat([s_t_joint, s_{t+1}_joint]) with shape (N, F).
    Output are unnormalized logits over actions: (N, num_actions).
    """

    def __init__(
        self,
        *,
        num_actions: int,
        hidden: int = 256,
        orthogonal: bool = True,
    ) -> None:
        super().__init__()
        # Lazy first layer so caller doesn't need to pass input dim F.
        self.net = nn.Sequential(
            nn.LazyLinear(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_actions),
        )

        if orthogonal:
            self.apply(lambda m: _ortho_init(m, gain=nn.init.calculate_gain("relu")))
            # Final layer gain ~1.0 for logits
            if isinstance(self.net[-1], nn.Linear):
                nn.init.orthogonal_(self.net[-1].weight, gain=1.0)
                if self.net[-1].bias is not None:
                    nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (N, F) flattened features; F = 2 * P * W * H * C
        returns: (N, num_actions) logits
        """
        return self.net(x)
