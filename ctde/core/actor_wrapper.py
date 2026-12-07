# policy_utils/ctde_actor_wrapper.py
from __future__ import annotations

import torch
from ctde.core.nets import Actor


class CTDEActorPolicy:
    """
    Thin wrapper exposing predict(obs, deterministic=False) over a CTDE Actor shard.
    """
    def __init__(self, model: Actor, obs_shape: tuple[int, int, int], num_actions: int):
        self.model = model
        self.model.eval()
        self.observation_space = type("S", (), {"shape": obs_shape})
        self.action_space = type("D", (), {"n": num_actions})

    @torch.no_grad()
    def predict(self, obs, deterministic: bool = False):
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)  # (1, W, H, C)
        a, _ = self.model.act(x, deterministic=deterministic)
        return int(a[0].item()), None

    def reset(self):  # compatibility no-op
        pass

    def mark_done(self):  # compatibility no-op
        pass


def load_ctde_actor_policy(path: str | bytes | "os.PathLike[str]", *,
                           obs_shape: tuple[int, int, int],
                           num_actions: int,
                           device: str | torch.device = "cpu") -> CTDEActorPolicy:
    """
    Load a single CTDE Actor shard (.pt) and return a CTDEActorPolicy.
    """
    model = Actor(obs_shape=obs_shape, action_dim=num_actions).to(device)
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)  # torch >= 2.4
    except TypeError:
        state = torch.load(path, map_location="cpu")  # older torch
    model.load_state_dict(state, strict=True)
    return CTDEActorPolicy(model, obs_shape, num_actions)
