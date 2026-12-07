# minimal_sp_sb3/cnn.py
from __future__ import annotations
import numpy as np
import torch as th
import torch.nn as nn
import warnings
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env.base_vec_env import VecEnvWrapper


def _init_layer(layer: nn.Module, gain: float = 1.0, use_orthogonal: bool = True):
    if isinstance(layer, (nn.Conv2d, nn.Linear)):
        if use_orthogonal:
            nn.init.orthogonal_(layer.weight, gain=gain)
        else:
            nn.init.xavier_uniform_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.constant_(layer.bias, 0.0)


# ---------- features extractor ----------

class SmallOvercookedCNN(BaseFeaturesExtractor):
    """
    CNN feature extractor for small Overcooked grids.

    Robust to either NHWC (N, W, H, C) or NCHW (N, C, H, W) inputs:
    - If obs is NHWC, we permute to NCHW inside forward().
    - If obs is already NCHW (e.g., after an external transpose wrapper), we skip permutation.

    Light per-channel scaling (to [0,1]) is applied for a few non-binary channels:
      shift+6,7  : onions/tomatoes in pot        ∈ [0..3]   -> /3
      shift+8,9  : onions/tomatoes in soup/hand  ∈ [0..3]   -> /3
      shift+10   : pot timer                     ∈ [0..20]  -> /20
    where shift = 5 * num_players and C = 5*num_players + 16.

    Architecture (stable):
      Conv2d(C -> conv_out, k=3, s=1, p=1) -> GroupNorm -> ReLU
      Conv2d(conv_out -> conv_out, k=3, s=1, p=1)       -> GroupNorm -> ReLU
      AdaptiveAvgPool2d(1) -> Flatten -> Linear(conv_out -> features_dim) -> LayerNorm -> ReLU

    Notes:
    - Global Avg Pool makes features size-invariant (doesn't scale with HxW).
    - GroupNorm is batch-size-agnostic and tames activation scale.
    """
    def __init__(
        self,
        observation_space: spaces.Box,
        features_dim: int = 128,
        conv_out: int = 32,
        gn_groups: int | None = 8,
        use_orthogonal_init: bool = True,
    ):
        assert isinstance(observation_space, spaces.Box), "SmallOvercookedCNN expects a Box observation space"

        # Try to parse both (W,H,C) and (C,H,W) at construction time
        shp = observation_space.shape
        if len(shp) != 3:
            raise ValueError(f"Expected 3D observation, got shape={shp}")
        # Heuristic: C is the largest dim in Overcooked (channels ~ 31+), W,H are <= 16
        if shp[-1] > 16:        # likely (W, H, C)
            w, h, c = shp
            self.space_layout = "NHWC"  # what the space advertises
        else:                    # likely (C, H, W)
            c, h, w = shp
            self.space_layout = "NCHW"

        super().__init__(observation_space, features_dim)

        self.W, self.H, self.C = int(w), int(h), int(c)

        # Infer num_players from channel count: C = 5*M + 16
        self.num_players = max(1, (self.C - 16) // 5)
        self.shift = 5 * self.num_players

        # Build per-channel scale (applied in NCHW as (1, C, 1, 1))
        scale = th.ones(self.C, dtype=th.float32)
        for i in [self.shift + 6, self.shift + 7, self.shift + 8, self.shift + 9]:
            if 0 <= i < self.C:
                scale[i] = 1.0 / 3.0
        if 0 <= self.shift + 10 < self.C:
            scale[self.shift + 10] = 1.0 / 20.0
        self.register_buffer("channel_scale_nchw", scale.view(1, self.C, 1, 1))  # (1, C, 1, 1)

        # ---- Conv trunk with GroupNorm ----
        # Choose num_groups that divides conv_out; fallback to 1 (LayerNorm-like over channels).
        if gn_groups is None or gn_groups <= 0 or conv_out % gn_groups != 0:
            gn_groups = 1
        self.conv = nn.Sequential(
            nn.Conv2d(self.C, conv_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.GroupNorm(num_groups=gn_groups, num_channels=conv_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(conv_out, conv_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.GroupNorm(num_groups=gn_groups, num_channels=conv_out),
            nn.ReLU(inplace=True),
        )
        _init_layer(self.conv[0], gain=nn.init.calculate_gain("relu"), use_orthogonal=use_orthogonal_init)
        _init_layer(self.conv[3], gain=nn.init.calculate_gain("relu"), use_orthogonal=use_orthogonal_init)

        # ---- Size-invariant readout: GAP -> Linear -> LayerNorm -> ReLU ----
        self.readout = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),  # shape now (N, conv_out)
            nn.Linear(conv_out, features_dim, bias=True),
            nn.LayerNorm(features_dim, elementwise_affine=True),
            nn.ReLU(inplace=True),
        )
        _init_layer(self.readout[2], gain=nn.init.calculate_gain("relu"), use_orthogonal=use_orthogonal_init)

        # One-time sanity print
        self._printed_once = False

    def _to_nchw(self, x: th.Tensor) -> th.Tensor:
        """Return x in NCHW. Accepts (N, W, H, C) or (N, C, H, W)."""
        if x.ndim == 3:
            x = x.unsqueeze(0)  # (1, ..., ..., ...)
        if x.shape[-1] == self.C and x.shape[1] != self.C:
            # NHWC (N, W, H, C) -> NCHW (N, C, H, W)
            x = x.permute(0, 3, 2, 1).contiguous()
            layout = "NHWC->NCHW"
        elif x.shape[1] == self.C:
            layout = "NCHW (as-is)"
        else:
            # Fallback: assume NHWC
            x = x.permute(0, 3, 2, 1).contiguous()
            layout = "NHWC->NCHW (fallback)"
        if not self._printed_once:
            print(f"[SmallOvercookedCNN] space={self.space_layout}, input={tuple(x.shape)}, layout={layout}, "
                  f"players={self.num_players}, C={self.C}, HxW={self.H}x{self.W}")
            self._printed_once = True
        return x

    def forward(self, obs: th.Tensor) -> th.Tensor:
        # Debug (once)
        if not hasattr(self, "_printed_debug"):
            print(
                "[SmallOvercookedCNN.forward] "
                f"observation_space.shape={self._observation_space.shape}, "
                f"obs.shape={tuple(obs.shape)}, "
                f"space_layout={self.space_layout}"
            )
            if obs.ndim == 4:
                if obs.shape[1] == self.C:  # already NCHW
                    print("[SmallOvercookedCNN.forward] Detected NCHW branch")
                elif obs.shape[-1] == self.C:  # NHWC
                    print("[SmallOvercookedCNN.forward] Detected NHWC branch")
                else:
                    print("[SmallOvercookedCNN.forward] Unexpected shape")
            self._printed_debug = True

        # Ensure float32
        x = obs.float()
        # Move to NCHW
        x = self._to_nchw(x)
        # Light per-channel scaling (only a few channels differ from {0,1})
        x = x * self.channel_scale_nchw
        # Conv trunk -> GAP readout
        x = self.conv(x)
        x = self.readout(x)
        return x


# ---------- compatibility wrapper (NO-OP) ----------

class VecTransposeObs(VecEnvWrapper):
    """
    Compatibility shim to avoid double-transpose mistakes.
    This wrapper does NOT transpose. It exists so that older imports
    `from minimal_sp_sb3.cnn import VecTransposeObs` keep working.

    If you truly need a transpose wrapper for other experiments, implement it elsewhere.
    """
    def __init__(self, venv):
        super().__init__(venv)
        old_space = venv.observation_space
        if not isinstance(old_space, spaces.Box):
            raise TypeError("VecTransposeObs expects a Box observation space")
        # Keep the same space (no transpose)
        self.observation_space = old_space
        warnings.warn(
            "VecTransposeObs in minimal_sp_sb3.cnn is a NO-OP to prevent double-transpose. "
            "Do not wrap the env when using SmallOvercookedCNN.",
            stacklevel=2,
        )

    def reset(self):
        return self.venv.reset()

    def step_wait(self):
        return self.venv.step_wait()


# NOTE:
# Do NOT wrap the env with any VecTransposeObs when using SmallOvercookedCNN.
# The transpose and scaling are handled inside the feature extractor now.
#
# If you still keep a VecTransposeObs helper around for other experiments,
# make sure it is NOT used for CnnPolicy in train_ppo.py.


# class SmallOvercookedCNN(BaseFeaturesExtractor):
#     """
#     Small CNN for tiny Overcooked grids.
#     Assumes VecTransposeObs has been applied, so obs has shape (C, H, W).
#     Handles the case where observation_space.shape is still given as (W, H, C).
#     """
#     def __init__(self, observation_space: spaces.Box, features_dim: int = 256):
#         assert isinstance(observation_space, spaces.Box), "Expected Box observation space"

#         shape = observation_space.shape
#         # Detect if obs space is NHWC (W,H,C) instead of (C,H,W)
#         if shape[0] <= 10 and shape[1] <= 10:  # likely W,H small, C large
#             w, h, c = shape
#         else:  # already (C,H,W)
#             c, h, w = shape

#         # print(f"[SmallOvercookedCNN] Initialized with c={c}, h={h}, w={w}")

#         super().__init__(observation_space, features_dim)

#         self.cnn = nn.Sequential(
#             nn.Conv2d(c, 32, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(inplace=True),
#             nn.Flatten(),
#         )

#         with th.no_grad():
#             n_flat = self.cnn(th.zeros(1, c, h, w)).shape[1]

#         self.proj = nn.Sequential(
#             nn.Linear(n_flat, features_dim),
#             nn.ReLU(inplace=True),
#         )

#     def forward(self, obs: th.Tensor) -> th.Tensor:
#         # obs is expected as (N, C, H, W) after VecTransposeObs
#         x = self.cnn(obs)
#         return self.proj(x)


# class VecTransposeObs(VecEnvWrapper):
#     def __init__(self, venv):
#         super().__init__(venv)
#         old_space = venv.observation_space
#         assert isinstance(old_space, spaces.Box), "VecTransposeObs expects a Box space"
#         # Reorder (H, W, C) -> (C, H, W)
#         h, w, c = old_space.shape
#         self.observation_space = spaces.Box(
#             low=np.transpose(old_space.low, (2, 0, 1)),
#             high=np.transpose(old_space.high, (2, 0, 1)),
#             shape=(c, h, w),
#             dtype=old_space.dtype,
#         )

#     def reset(self):
#         obs = self.venv.reset()
#         return self._transpose_obs(obs)

#     def step_wait(self):
#         obs, rewards, dones, infos = self.venv.step_wait()
#         return self._transpose_obs(obs), rewards, dones, infos

#     def _transpose_obs(self, obs: np.ndarray) -> np.ndarray:
#         return obs.transpose(0, 3, 1, 2)  # NHWC -> NCHW

# class VecTransposeObs(VecEnvWrapper):
#     def __init__(self, venv):
#         super().__init__(venv)
#         old_space = venv.observation_space
#         assert isinstance(old_space, spaces.Box), "VecTransposeObs expects a Box space"
#         # Source is actually (W, H, C); convert to (C, H, W).
#         w, h, c = old_space.shape
#         self.observation_space = spaces.Box(
#             low=np.transpose(old_space.low, (2, 1, 0)),   # (W, H, C) -> (C, H, W)
#             high=np.transpose(old_space.high, (2, 1, 0)),
#             shape=(c, h, w),
#             dtype=old_space.dtype,
#         )

#     def reset(self):
#         obs = self.venv.reset()
#         return self._transpose_obs(obs)

#     def step_wait(self):
#         obs, rewards, dones, infos = self.venv.step_wait()
#         return self._transpose_obs(obs), rewards, dones, infos

#     def _transpose_obs(self, obs: np.ndarray) -> np.ndarray:
#         # (N, W, H, C) -> (N, C, H, W)
#         return obs.transpose(0, 3, 2, 1)


