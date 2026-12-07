# minimal_sp_sb3/env_wrapper.py
from __future__ import annotations
from typing import Any, Set, Dict, Optional, Callable, Tuple, List
import numpy as np
import torch, os, json
from collections import OrderedDict, defaultdict

# Use gymnasium with SB3>=2.0
import gymnasium as gym
from gymnasium import spaces

from envs.overcooked_env import OvercookedMadrona
from sp_fcp.partner_policy import Partner, RandomPartner, PolicyPartner
from sp_fcp.utils import _FCPEntry, _load_fcp_manifest, _UniformSampler, _LRUPartnerCache, _is_cnn_policy

from stable_baselines3.common.vec_env import VecEnv, VecEnvWrapper
from stable_baselines3.common.vec_env.base_vec_env import VecEnvStepReturn


# ---- ego-centric Gymnasium env (single world inside) ----
class OvercookedEgoGymEnv(gym.Env):
    """
    Gymnasium-style wrapper that trains only the ego. Partners are sampled internally.
    Compatible with Stable-Baselines3 >= 2.0.
    """
    metadata = {"render_modes": []}

    def __init__(
        self,
        layout: str = "simple",
        num_players: int = 2,
        ego_id: int = 0,
        partner_builder: Optional[Callable[[int], Partner]] = None,
        use_env_cpu: bool = False,
        gpu_id: int = 0,
        horizon: int = 400,
        policy: str = "MlpPolicy",
    ):
        super().__init__()
        assert 0 <= ego_id < num_players, "ego_id out of range"
        self.ego_id = ego_id
        self.num_players = num_players
        self.horizon = int(horizon)
        self.render_mode = None
        self._use_cnn = _is_cnn_policy(policy)
        self._last_vobs_list = None # cache all agents' VectorObservation

        # 1 Madrona world internally; vectorize with Dummy/SubprocVecEnv outside
        force_cpu = bool(use_env_cpu) or (gpu_id is None) or (gpu_id < 0)

        self._env = OvercookedMadrona(
            layout_name=layout,
            num_envs=1,
            gpu_id=(gpu_id if not force_cpu else 0),  # gpu_id ignored if force_cpu
            debug_compile=False,
            use_cpu=force_cpu,                         # sim exec mode
            use_env_cpu=force_cpu,                     # env tensors device
            num_players=num_players,
            horizon=horizon,
        )

        self.device = torch.device("cpu") if force_cpu else torch.device("cuda", gpu_id)

        # spaces (assume underlying wrapper exposes valid gymnasium spaces)
        W, H = self._env.width, self._env.height
        C = 5 * self._env.num_players + 16

        # if self._use_cnn:
        #     # CNN expects continuous Box; we output float32 in [0,1]
        #     self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(W, H, C), dtype=np.float32)
        # else:
        #     # MLP uses MultiBinary; we output 0/1 int8
        #     self.observation_space = spaces.MultiBinary((W, H, C))
        
        # NEW
        low = np.zeros((W, H, C), dtype=np.float32)
        high = np.ones((W, H, C), dtype=np.float32)
        
        shift = 5 * self.num_players
        high[..., shift + 6] = 3.0   # onions in pot
        high[..., shift + 7] = 3.0   # tomatoes in pot
        high[..., shift + 8] = 3.0   # onions in soup
        high[..., shift + 9] = 3.0   # tomatoes in soup
        high[..., shift + 10] = 20.0 # pot timer
        # +11, +12, +13, +14, +15 remain binary (flags/items)

        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
            
        self.action_space = spaces.Discrete(int(self._env.action_space.n))
        self.num_actions = self.action_space.n
        
        # partners
        if partner_builder is None:
            partner_builder = lambda n: RandomPartner(n)
        self.partners: Dict[int, Partner] = {
            pid: partner_builder(self.num_actions) for pid in range(num_players) if pid != ego_id
        }

        # state
        self._last_obs = None  # ego's last VectorObservation
        self._t = 0            # step counter for truncation

        # RNG (set in reset(seed))
        self.np_random: np.random.Generator = np.random.default_rng()

    # ----- internal helpers -----
    def _reset_internal(self):
        vobs_all = self._env.n_reset()   # list[VectorObservation], len = num_players
        self._last_vobs_list = vobs_all
        ego_vobs = vobs_all[self.ego_id]
        self._last_obs = ego_vobs
        self._t = 0
        return ego_vobs

    # ----- Gymnasium API -----
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        if seed is not None:
            super().reset(seed=seed)
            # gymnasium provides self.np_random
            if not isinstance(self.np_random, np.random.Generator):
                # Older gymnasium may give RandomState; normalize to Generator
                self.np_random = np.random.default_rng(seed)
        ego_vobs = self._reset_internal()
        raw = ego_vobs.obs[0].detach().cpu().numpy()
        
        # if self._use_cnn:
        #     obs = raw.astype(np.float32)  # already 0/1 -> [0,1] float32
        # else:
        #     obs = raw  # 0/1 int8 for MultiBinary
        # obs = ego_vobs.obs[0].detach().cpu().numpy()
        obs = raw.astype(np.float32)
        info = {}
        return obs, info

    def step(self, action: int):
        # Build joint actions [M, N, 1] with N=1
        M, N = self.num_players, 1
        actions_full = torch.zeros((M, N, 1), dtype=torch.long, device=self.device)
        actions_full[self.ego_id, 0, 0] = int(action)

        # Sample partner actions (masking optional / TODO)
        # for pid, partner in self.partners.items():
        #     mask = None
        #     # If/when you expose masks per-agent, thread them here
        #     a = partner.act(mask, self.np_random)
        #     actions_full[pid, 0, 0] = a
            
        # Partner actions from cached obs (current state)
        for pid, partner in self.partners.items():
            # obs for this partner: (N=1, H, W, C) -> take [0]
            partner_obs = self._last_vobs_list[pid].obs[0].detach().cpu().numpy().astype(np.float32, copy=False)
            a = partner.act(mask=None, rng=self.np_random, obs=partner_obs)
            actions_full[pid, 0, 0] = a

        # env step
        vobs_list, rewards_all, done_vec, info = self._env.n_step(actions_full)

        # cache new obs for next step
        self._last_vobs_list = vobs_list
        
        # select ego view
        ego_vobs = vobs_list[self.ego_id]
        self._last_obs = ego_vobs

        # reward & termination
        r = float(rewards_all[self.ego_id, 0].item())
        terminated = bool(done_vec[0].item())
        self._t += 1
        # If the underlying env already enforces horizon via done, truncated can be False.
        # Otherwise, declare truncation if we hit horizon without termination.
        truncated = (self._t >= self.horizon) and (not terminated)

        # obs = ego_vobs.obs[0].detach().cpu().numpy()
        raw = ego_vobs.obs[0].detach().cpu().numpy()
        # if self._use_cnn:
        #     obs = raw.astype(np.float32)
        # else:
        #     obs = raw
        obs = raw.astype(np.float32)
        # You can propagate extra diagnostics via info if desired (e.g., masks)
        return obs, r, terminated, truncated, {}


class OvercookedEgoMadronaVecEnv(VecEnv):
    """
    Stable-Baselines3 VecEnv that trains only the ego while sampling partners internally.
    Internally holds ONE OvercookedMadrona(num_envs=K) simulator on GPU/CPU to avoid
    multi-process CUDA issues. SB3 sees K parallel envs.

    Observations: (K, W, H, C) MultiBinary
    Actions:      (K,) Discrete
    Rewards:      (K,)
    Dones:        (K,)
    Infos:        list of K dicts
    """

    def __init__(
        self,
        layout: str = "simple",
        num_players: int = 2,
        ego_id: int = 0,
        n_envs: int = 8,
        partner_builder: Optional[Callable[[int], Partner]] = None,
        use_env_cpu: bool = False,
        gpu_id: int = 0,
        horizon: int = 400,
        policy: str = "MlpPolicy",
    ):
        assert 0 <= ego_id < num_players, "ego_id out of range"
        self.ego_id = ego_id
        self.num_players = int(num_players)
        self.horizon = int(horizon)
        self.render_mode = None
        self._use_cnn = _is_cnn_policy(policy)
        self._last_vobs_list = None  # cache all agents' VectorObservation

        force_cpu = bool(use_env_cpu) or (gpu_id is None) or (gpu_id < 0)

        # ONE simulator with K worlds inside
        self._env = OvercookedMadrona(
            layout_name=layout,
            num_envs=n_envs,
            gpu_id=(gpu_id if not force_cpu else 0),
            debug_compile=False,
            use_cpu=force_cpu,
            use_env_cpu=force_cpu,
            num_players=self.num_players,
            horizon=self.horizon,
        )

        self.device = torch.device("cpu") if force_cpu else torch.device("cuda", gpu_id)

        # Spaces (must match SB3 VecEnv contract)
        W, H = self._env.width, self._env.height
        C = 5 * self._env.num_players + 16
        
        # if self._use_cnn:
        #     observation_space = spaces.Box(low=0.0, high=1.0, shape=(W, H, C), dtype=np.float32)
        # else:
        #     observation_space = spaces.MultiBinary((W, H, C))
        
        # NEW
        low = np.zeros((W, H, C), dtype=np.float32)
        high = np.ones((W, H, C), dtype=np.float32)

        shift = 5 * self.num_players
        high[..., shift + 6] = 3.0   # onions in pot
        high[..., shift + 7] = 3.0   # tomatoes in pot
        high[..., shift + 8] = 3.0   # onions in soup
        high[..., shift + 9] = 3.0   # tomatoes in soup
        high[..., shift + 10] = 20.0 # pot timer

        observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        
        action_space = spaces.Discrete(int(self._env.action_space.n))

        # Partners (one policy per non-ego agent)
        if partner_builder is None:
            partner_builder = lambda n: RandomPartner(n)
        self.partners: Dict[int, Partner] = {
            pid: partner_builder(action_space.n) for pid in range(self.num_players) if pid != self.ego_id
        }

        # RNG for partner sampling
        self.np_random: np.random.Generator = np.random.default_rng()

        # Async buffer
        self._pending_actions: Optional[np.ndarray] = None

        # Required by VecEnv base
        super().__init__(num_envs=n_envs, observation_space=observation_space, action_space=action_space)

    # -------- VecEnv API --------
    def reset(self) -> np.ndarray:
        vobs_list = self._env.n_reset()
        self._last_vobs_list = vobs_list
        raw = vobs_list[self.ego_id].obs.detach().cpu().numpy()  # (K, W, H, C)
        # if self.observation_space.dtype == np.float32:
        #     obs = raw.astype(np.float32)     # 0/1 float
        # else:
        #     obs = raw # 0/1 int8
        obs = raw.astype(np.float32)
        # print("reset obs", raw.shape, raw.dtype, raw.min(), raw.max())
        return obs

    def step_async(self, actions: np.ndarray) -> None:
        assert actions.shape == (self.num_envs,), f"Expected actions shape {(self.num_envs,)}, got {actions.shape}"
        self._pending_actions = actions.astype(np.int64, copy=False)

    def step_wait(self) -> VecEnvStepReturn:
        assert self._pending_actions is not None, "step_async must be called before step_wait"

        M, K = self.num_players, self.num_envs
        actions_full = torch.zeros((M, K, 1), dtype=torch.long, device=self.device)

        # Ego actions
        actions_full[self.ego_id, :, 0] = torch.as_tensor(self._pending_actions, dtype=torch.long, device=self.device)

        # Partner actions (currently random; TODO: use masks if exposed)
        # for pid, partner in self.partners.items():
        #     rand_acts = [partner.act(mask=None, rng=self.np_random) for _ in range(K)]
        #     actions_full[pid, :, 0] = torch.as_tensor(rand_acts, dtype=torch.long, device=self.device)
        
        # Partner actions (batched, from cached obs)
        for pid, partner in self.partners.items():
            # (K, W, H, C) -> cast float32
            partner_obs_batch = self._last_vobs_list[pid].obs.detach().cpu().numpy().astype(np.float32, copy=False)
            partner_acts = partner.act_batch(masks=None, rng=self.np_random, obs_batch=partner_obs_batch)
            actions_full[pid, :, 0] = torch.as_tensor(partner_acts, dtype=torch.long, device=self.device)

        vobs_list, rewards_all, done_vec, _infos = self._env.n_step(actions_full)
        
        # cache for next step
        self._last_vobs_list = vobs_list

        # obs = vobs_list[self.ego_id].obs.detach().cpu().numpy()
        raw = vobs_list[self.ego_id].obs.detach().cpu().numpy()
        # if self.observation_space.dtype == np.float32:
        #     obs = raw.astype(np.float32)
        # else:
        #     obs = raw
        obs = raw.astype(np.float32)
        
        rews = rewards_all[self.ego_id].detach().cpu().numpy().astype(np.float32)
        dones = done_vec.detach().cpu().numpy().astype(bool)
        infos: List[dict] = [{} for _ in range(K)]

        self._pending_actions = None
        return obs, rews, dones, infos

    def close(self) -> None:
        try:
            self._env.close()
        except Exception:
            pass

    def seed(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.np_random = np.random.default_rng(int(seed))

    # ---- VecEnv abstract helpers required by SB3 ----
    def env_method(self, method_name: str, *args, indices=None, **kwargs):
        if hasattr(self, method_name):
            fn = getattr(self, method_name)
            out = fn(*args, **kwargs)
            return [out] * self.num_envs
        if hasattr(self._env, method_name):
            fn = getattr(self._env, method_name)
            out = fn(*args, **kwargs)
            return [out] * self.num_envs
        raise AttributeError(f"Method {method_name} not found")

    def get_attr(self, attr_name: str, indices=None):
        if hasattr(self, attr_name):
            val = getattr(self, attr_name)
        elif hasattr(self._env, attr_name):
            val = getattr(self._env, attr_name)
        else:
            raise AttributeError(f"Attribute {attr_name} not found")
        return [val] * self.num_envs

    def set_attr(self, attr_name: str, value, indices=None):
        if hasattr(self, attr_name):
            setattr(self, attr_name, value)
            return
        if hasattr(self._env, attr_name):
            setattr(self._env, attr_name, value)
            return
        raise AttributeError(f"Attribute {attr_name} not found")

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs


# ---- Self-Play VecEnv (all agents share one PPO policy) ----
class OvercookedSelfPlayMadronaVecEnv(VecEnv):
    """
    Self-Play VecEnv:
      - Flattens players (M) and parallel worlds (K) into K*M SB3 env slots.
      - Every slot corresponds to (player_id = pid, world_id = k) using the same policy.
      - No partner classes are used in this mode.
    """

    def __init__(
        self,
        layout: str = "simple",
        num_players: int = 2,
        n_envs: int = 8,            # K worlds internally
        use_env_cpu: bool = False,
        gpu_id: int = 0,
        horizon: int = 400,
        policy: str = "MlpPolicy",
    ):
        self.num_players = int(num_players)  # M
        self.K = int(n_envs)                 # K
        self.M = self.num_players
        self.horizon = int(horizon)
        self.render_mode = None

        self._use_cnn = _is_cnn_policy(policy)

        force_cpu = bool(use_env_cpu) or (gpu_id is None) or (gpu_id < 0)

        # Single simulator with K worlds
        self._env = OvercookedMadrona(
            layout_name=layout,
            num_envs=self.K,
            gpu_id=(gpu_id if not force_cpu else 0),
            debug_compile=False,
            use_cpu=force_cpu,
            use_env_cpu=force_cpu,
            num_players=self.M,
            horizon=self.horizon,
        )

        self.device = torch.device("cpu") if force_cpu else torch.device("cuda", gpu_id)

        # Spaces
        W, H = self._env.width, self._env.height
        C = 5 * self._env.num_players + 16

        low = np.zeros((W, H, C), dtype=np.float32)
        high = np.ones((W, H, C), dtype=np.float32)

        shift = 5 * self.M
        high[..., shift + 6]  = 3.0   # onions in pot
        high[..., shift + 7]  = 3.0   # tomatoes in pot
        high[..., shift + 8]  = 3.0   # onions in soup
        high[..., shift + 9]  = 3.0   # tomatoes in soup
        high[..., shift + 10] = 20.0  # pot timer

        observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        action_space = spaces.Discrete(int(self._env.action_space.n))

        # Flattened number of env slots for SB3
        self.num_slots = self.K * self.M  # K*M

        # Required by VecEnv base (note: SB3 will see num_envs = K*M)
        super().__init__(num_envs=self.num_slots, observation_space=observation_space, action_space=action_space)

        # Async buffer
        self._pending_actions: Optional[np.ndarray] = None

        # RNG if needed (not used here, but keep for symmetry)
        self.np_random: np.random.Generator = np.random.default_rng()

    # -------- VecEnv API --------
    def reset(self) -> np.ndarray:
        # Get per-player observations from simulator
        vobs_list = self._env.n_reset()  # list[VectorObservation] of length M
        obs_out = self._pack_obs(vobs_list)
        return obs_out

    def step_async(self, actions: np.ndarray) -> None:
        # actions: shape (K*M,)
        assert actions.shape == (self.num_slots,), f"Expected actions shape {(self.num_slots,)}, got {actions.shape}"
        self._pending_actions = actions.astype(np.int64, copy=False)

    def step_wait(self) -> VecEnvStepReturn:
        assert self._pending_actions is not None, "step_async must be called before step_wait"

        # Reshape (K*M,) -> (M, K) then build (M, K, 1)
        acts_mk = self._pending_actions.reshape(self.M, self.K)
        actions_full = torch.as_tensor(acts_mk, dtype=torch.long, device=self.device).unsqueeze(-1)  # (M, K, 1)

        vobs_list, rewards_all, done_vec, _infos = self._env.n_step(actions_full)  # rewards_all: (M, K), done_vec: (K,)
        obs_out = self._pack_obs(vobs_list)  # (K*M, W, H, C)

        # Rewards: (M, K) -> (K*M,)
        rews = rewards_all.detach().cpu().numpy().astype(np.float32).reshape(self.M * self.K)

        # Dones: world-level (K,) broadcast to players -> (M, K) -> (K*M,)
        dones_world = done_vec.detach().cpu().numpy().astype(bool)  # (K,)
        dones_mk = np.repeat(dones_world[None, :], self.M, axis=0)   # (M, K)
        dones = dones_mk.reshape(self.M * self.K)

        infos: List[dict] = [{} for _ in range(self.num_slots)]

        self._pending_actions = None
        return obs_out, rews, dones, infos

    def close(self) -> None:
        try:
            self._env.close()
        except Exception:
            pass

    def seed(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.np_random = np.random.default_rng(int(seed))

    # ---- Helpers ----
    def _pack_obs(self, vobs_list) -> np.ndarray:
        """
        vobs_list: list length M, each has .obs shape (K, W, H, C)
        Returns a float32 array of shape (K*M, W, H, C) in row-major order:
          slots are ordered by player-major: [pid=0,k=0..K-1, pid=1,k=0..K-1, ...]
        """
        W, H = self._env.width, self._env.height
        C = 5 * self._env.num_players + 16
        out = np.empty((self.M * self.K, W, H, C), dtype=np.float32)
        base = 0
        for pid in range(self.M):
            raw = vobs_list[pid].obs.detach().cpu().numpy().astype(np.float32, copy=False)  # (K, W, H, C)
            out[base:base + self.K, ...] = raw
            base += self.K
        return out

    # ---- VecEnv abstract helpers required by SB3 ----
    def env_method(self, method_name: str, *args, indices=None, **kwargs):
        if hasattr(self, method_name):
            fn = getattr(self, method_name)
            out = fn(*args, **kwargs)
            return [out] * self.num_envs
        if hasattr(self._env, method_name):
            fn = getattr(self._env, method_name)
            out = fn(*args, **kwargs)
            return [out] * self.num_envs
        raise AttributeError(f"Method {method_name} not found")

    def get_attr(self, attr_name: str, indices=None):
        if hasattr(self, attr_name):
            val = getattr(self, attr_name)
        elif hasattr(self._env, attr_name):
            val = getattr(self._env, attr_name)
        else:
            raise AttributeError(f"Attribute {attr_name} not found")
        return [val] * self.num_envs

    def set_attr(self, attr_name: str, value, indices=None):
        if hasattr(self, attr_name):
            setattr(self, attr_name, value)
            return
        if hasattr(self._env, attr_name):
            setattr(self._env, attr_name, value)
            return
        raise AttributeError(f"Attribute {attr_name} not found")

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs
    

# ---------------------- SP Domain Randomized Initialization ----------------------
class WarmStartVecWrapper(VecEnvWrapper):
    """
    Warm-start after reset() and after any sub-env finishes (done=True).

    Self-play layout: slots are player-major [pid=0,k=0..K-1, pid=1,k=0..K-1, ...].
    On each reset event:
      - For each finished world w, with probability `prob`, run `steps` short random steps
        ONLY on that world's slots (others do STAY).
      - At the very first reset, apply the same logic per-world.

    Actions sampled uniformly from the full action space (moves + STAY + INTERACT).
    """
    def __init__(
        self,
        venv: VecEnv,
        steps: int = 8,
        prob: float = 1.0,
        seed: int = 0,
        default_action: int = 4,   # STAY for non-warmed slots
        verbose: int = 0,
    ):
        super().__init__(venv)
        self.steps = int(steps)
        self.prob = float(prob)
        self.rng = np.random.default_rng(seed)
        self.default_action = int(default_action)
        self.verbose = int(verbose)
        self._reset_count = 0

        # ---- FIX: read M, K from underlying self-play env and store consistently ----
        self._M = int(getattr(venv, "M", 3))  # number of players
        self._K = int(getattr(venv, "K", venv.num_envs // max(self._M, 1)))  # number of worlds

        # Slot indices per world (player-major flattening)
        # slot = pid * K + w  =>  slots for world w are [0*K+w, 1*K+w, ..., (M-1)*K+w]
        # self._slots_for_world = [[pid * self._K + w for pid in range(self._M)] for w in range(self._K)]
        
        ego_only = (venv.num_envs == self._K)  # FCP / NestedFCP expose K slots only
        if ego_only:
            # One visible slot per world
            self._slots_for_world = [[w] for w in range(self._K)]
        else:
            # Self-play: player-major flattening
            self._slots_for_world = [[pid * self._K + w for pid in range(self._M)]
                                    for w in range(self._K)]

        # Precompute the uniform action set (allow INTERACT)
        self._n_actions = int(self.action_space.n)
        self._all_actions = np.arange(self._n_actions, dtype=np.int64)

    # ---- helpers ----
    def _sample_actions(self, size: int) -> np.ndarray:
        idxs = self.rng.integers(0, self._n_actions, size=size)
        return self._all_actions[idxs]

    def _warm_worlds_in_place(self, obs, worlds: list[int]):
        """Run `self.steps` random ticks on the selected worlds only."""
        if not worlds or self.steps <= 0:
            return obs
        warm_slots = [s for w in worlds for s in self._slots_for_world[w]]

        for _ in range(self.steps):
            actions = np.full(self.num_envs, self.default_action, dtype=np.int64)  # STAY elsewhere
            actions[np.array(warm_slots, dtype=np.int64)] = self._sample_actions(len(warm_slots))
            obs, _, _, _ = self.venv.step(actions)
        if self.verbose:
            print(f"[WarmStart] worlds={worlds} steps={self.steps} slots={warm_slots[:min(12,len(warm_slots))]}{'...' if len(warm_slots)>12 else ''}")
        return obs

    # ---- VecEnvWrapper API ----
    def reset(self):
        obs = self.venv.reset()
        self._reset_count += 1

        # First reset: coin flip per world
        if self.steps > 0 and self.prob > 0.0:
            worlds = [w for w in range(self._K) if self.rng.random() < self.prob]
            obs = self._warm_worlds_in_place(obs, worlds)
        else:
            if self.verbose:
                print(f"[WarmStart] reset#{self._reset_count}: skipped")

        return obs

    def step_wait(self):
        # Take one normal step
        obs, rews, dones, infos = self.venv.step_wait()
        if self.steps <= 0 or self.prob <= 0.0:
            return obs, rews, dones, infos

        # Convert per-slot dones (len = K*M) -> set of finished worlds
        if np.any(dones):
            # world_id = slot_idx % K for player-major ordering
            worlds_done = sorted({int(i % self._K) for i, d in enumerate(dones) if d})
            # Apply warm-start probabilistically per finished world
            worlds_to_warm = [w for w in worlds_done if self.rng.random() < self.prob]
            if worlds_to_warm:
                obs = self._warm_worlds_in_place(obs, worlds_to_warm)

        return obs, rews, dones, infos
    
    
# ---------------------- Role Assignment One-hot to break symmetry ----------------------
class RoleAugmentVecEnv(VecEnvWrapper):
    """
    Append role one-hot planes to (W, H, C) observations *per env slot*.

    - Expects channel-last obs: (W, H, C).
    - Adds `num_roles` extra channels; for slot b, channel[ role_ids[b] ] is 1 everywhere, others 0.
    - Works for both MLP (flattened later) and CNN policies.
    """
    def __init__(self, venv, num_roles: int, role_ids: np.ndarray):
        super().__init__(venv)
        assert isinstance(venv.observation_space, spaces.Box), "Box obs space required"
        assert venv.observation_space.dtype in (np.float32, np.float64), "float obs required"
        assert role_ids.shape == (venv.num_envs,), f"role_ids must have shape ({venv.num_envs},)"
        self.num_roles = int(num_roles)
        self.role_ids = role_ids.astype(np.int64)
        # Validate roles
        assert (self.role_ids >= 0).all() and (self.role_ids < self.num_roles).all(), "role_ids out of range"

        # Old space: (W, H, C)
        low  = venv.observation_space.low
        high = venv.observation_space.high
        assert low.ndim == 3 and high.ndim == 3, "expect (W,H,C) channel-last"

        W, H, C = low.shape
        extra = np.zeros((W, H, self.num_roles), dtype=low.dtype)
        # New space is concat along channels
        new_low  = np.concatenate([low,  extra], axis=-1)
        new_high = np.concatenate([high, np.ones_like(extra)], axis=-1)
        self.observation_space = spaces.Box(low=new_low, high=new_high, dtype=venv.observation_space.dtype)

        # Prebuild per-role planes: shape (num_roles, W, H, num_roles)
        # We’ll index them by role and tile per batch to avoid reallocs each call.
        self._role_planes = np.zeros((self.num_roles, W, H, self.num_roles), dtype=venv.observation_space.dtype)
        for r in range(self.num_roles):
            self._role_planes[r, :, :, r] = 1.0

    def _augment(self, obs: np.ndarray) -> np.ndarray:
        # obs: (B, W, H, C)
        B, W, H, C = obs.shape
        # Gather correct plane for each slot
        role_planes = self._role_planes[self.role_ids]  # (B, W, H, num_roles)
        return np.concatenate([obs, role_planes], axis=-1)

    def reset(self):
        obs = self.venv.reset()
        return self._augment(obs)

    def step_wait(self):
        obs, rews, dones, infos = self.venv.step_wait()
        return self._augment(obs), rews, dones, infos
        

# ---------------------- FCP VecEnv (Fictitious Co-Play) ----------------------
class OvercookedFCPMadronaVecEnv(VecEnv):
    """
    Fixed-Partner Co-Play VecEnv (new semantics).

    Key behavior (new):
      1) A single integer `rng_seed` is used for BOTH:
         - PPO training seed (external)
         - partner selection seed restriction + sampling RNG (internal)

      2) The partner pool is RESTRICTED to entries with manifest seed == f"seed{rng_seed}".
         Example: rng_seed=2 -> only use the 8 checkpoints under "seed2".

      3) Within each world k, ALL non-ego partner pids share the SAME sampled checkpoint path.
         (For 3 players and ego_id=0, pid=1 and pid=2 use the same zip in that world.)

    Option A (PPO-stable rollouts):
      - Partner assignments are FIXED within a PPO rollout.
      - We DO NOT resample partners on per-world done.
      - You MUST trigger partner resampling at the PPO rollout boundary by calling:
            vec_env.env_method("resample_partners")
        (or equivalent hook in your training loop/callback), typically once per PPO update.

    Sampling options remain:
      - couple_by_seed=False: uniform over the restricted entries (still just that one seed set).
      - couple_by_seed=True: no practical difference after restriction, but kept for compatibility.

    Uses LRU cache for partner models.

    IMPORTANT (SB3 semantics):
      - reset() MUST call simulator reset and refresh internal cached obs.
      - We resample partners on reset() (fresh initial episode distribution).
    """

    def __init__(
        self,
        layout: str,
        num_players: int,
        ego_id: int,
        n_envs: int,
        pool_manifest: str | dict,
        pool_root: str,
        sampler_mode: str = "uniform_all",
        couple_by_seed: bool = False,
        model_device: str = "cpu",
        model_cache_size: int = 8,
        use_env_cpu: bool = False,
        gpu_id: int = 0,
        horizon: int = 400,
        policy: str = "MlpPolicy",
        rng_seed: int | None = None,
    ):
        assert 0 <= ego_id < num_players, "ego_id out of range"
        self.ego_id = int(ego_id)
        self.M = int(num_players)
        self.K = int(n_envs)
        self.horizon = int(horizon)
        self.render_mode = None
        self._use_cnn = _is_cnn_policy(policy)

        # ---------------- Simulator ----------------
        force_cpu = bool(use_env_cpu) or (gpu_id is None) or (gpu_id < 0)
        self._env = OvercookedMadrona(
            layout_name=layout,
            num_envs=self.K,
            gpu_id=(gpu_id if not force_cpu else 0),
            debug_compile=False,
            use_cpu=force_cpu,
            use_env_cpu=force_cpu,
            num_players=self.M,
            horizon=self.horizon,
        )
        self.device = torch.device("cpu") if force_cpu else torch.device("cuda", gpu_id)

        # ---------------- Spaces ----------------
        W, H = self._env.width, self._env.height
        C = 5 * self._env.num_players + 16
        low = np.zeros((W, H, C), dtype=np.float32)
        high = np.ones((W, H, C), dtype=np.float32)
        shift = 5 * self.M
        high[..., shift + 6] = 3.0
        high[..., shift + 7] = 3.0
        high[..., shift + 8] = 3.0
        high[..., shift + 9] = 3.0
        high[..., shift + 10] = 20.0
        observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        action_space = spaces.Discrete(int(self._env.action_space.n))
        super().__init__(num_envs=self.K, observation_space=observation_space, action_space=action_space)

        # ---------------- RNG ----------------
        self.np_random: np.random.Generator = np.random.default_rng(int(rng_seed) if rng_seed is not None else None)
        self._partner_seed_name: Optional[str] = (f"seed{int(rng_seed)}" if rng_seed is not None else None)

        # ---------------- Pool ingestion ----------------
        if sampler_mode != "uniform_all":
            raise ValueError(f"Unsupported sampler_mode='{sampler_mode}' (only 'uniform_all' supported)")

        all_entries = _load_fcp_manifest(pool_manifest, pool_root, expect_layout=layout)
        self._all_entries: list[tuple[str, str, str]] = list(all_entries)  # keep full pool for reseed()

        entries = self._restrict_entries_to_seed(self._all_entries, self._partner_seed_name)

        # Sampler
        self._sampler = _UniformSampler(entries=entries, couple_by_seed=couple_by_seed, rng=self.np_random)

        # ---------------- Partner cache ----------------
        self.model_device = torch.device(model_device)
        self._cache = _LRUPartnerCache(capacity=model_cache_size, device=self.model_device, deterministic=False)

        # ---------------- Assignments ----------------
        self.partner_pids: list[int] = [pid for pid in range(self.M) if pid != self.ego_id]
        self._assign_paths: dict[int, np.ndarray] = {
            pid: np.empty((self.K,), dtype=object) for pid in self.partner_pids
        }

        # ---------------- Shape validation ----------------
        self._validated_shape: dict[str, tuple[int, int, int]] = {}

        # ---------------- Async buffer ----------------
        self._pending_actions: Optional[np.ndarray] = None

        # ---------------- Diagnostics ----------------
        self._diag_sample_counts: dict[tuple[str, str], int] = defaultdict(int)
        self._diag_cache_hits = 0
        self._diag_cache_misses = 0
        self._stay_fallbacks = 0

        self._diag_print_every = 100
        self._diag_print_counter = 0

        # Cached obs from simulator
        self._last_vobs_list = None

        # Initial reset (must reset simulator + sample partners)
        _ = self.reset()

    # ---------------- Internal helpers ----------------
    @staticmethod
    def _restrict_entries_to_seed(
        entries: list[tuple[str, str, str]],
        seed_name: Optional[str],
    ) -> list[tuple[str, str, str]]:
        if seed_name is None:
            return entries
        before = len(entries)
        out = [e for e in entries if e[0] == seed_name]
        if not out:
            raise ValueError(
                f"Empty FCP pool after seed restriction: wanted '{seed_name}' "
                f"but no entries matched (before={before}). Check manifest seeds."
            )
        return out

    def _sample_assignments_for_worlds(self, world_indices: np.ndarray) -> None:
        """
        New: sample ONE checkpoint per world, and assign it to ALL partner pids.
        """
        for k in world_indices.tolist():
            seed, tag, path = self._sampler.sample_for_world(num_partner_slots=1)[0]
            for pid in self.partner_pids:
                self._assign_paths[pid][k] = path
            self._diag_sample_counts[(seed, tag)] += 1

    def resample_partners(self) -> None:
        """
        Option A hook: resample partner assignments for ALL worlds.
        Call this once per PPO rollout boundary (e.g., once per PPO update).
        """
        self._sample_assignments_for_worlds(np.arange(self.K, dtype=np.int64))

    def _validate_or_mark_bad(self, path: str, obs_batch: np.ndarray) -> bool:
        partner = self._cache.get(path)
        if partner is None:
            self._stay_fallbacks += obs_batch.shape[0]
            return False

        want = obs_batch.shape[-3:]
        prev = self._validated_shape.get(path, None)

        if prev is None:
            try:
                probe = obs_batch[: min(2, obs_batch.shape[0])].astype(np.float32, copy=False)
                _ = partner.act_batch(masks=None, rng=self.np_random, obs_batch=probe)
                self._validated_shape[path] = want
                return True
            except Exception as e:
                print(f"[FCP] First predict failed for '{path}' on shape {want}: {e}. Marking as bad.")
                self._cache.mark_bad(path)
                self._stay_fallbacks += obs_batch.shape[0]
                return False

        if prev != want:
            print(f"[FCP] Shape mismatch for '{path}': seen {prev}, now {want}. Marking as bad.")
            self._cache.mark_bad(path)
            self._stay_fallbacks += obs_batch.shape[0]
            return False

        return True

    # ---------------- VecEnv API ----------------
    def reset(self) -> np.ndarray:
        """
        SB3 expects reset() to reset the underlying simulator and return a fresh obs batch.
        We also resample partners for ALL worlds on reset (fresh initial distribution).
        """
        vobs_list = self._env.n_reset()
        self._last_vobs_list = vobs_list

        # Clear pending action buffer (defensive)
        self._pending_actions = None

        # Resample partners for every world on reset
        self.resample_partners()

        raw = vobs_list[self.ego_id].obs.detach().cpu().numpy().astype(np.float32, copy=False)
        return raw

    def step_async(self, actions: np.ndarray) -> None:
        assert actions.shape == (self.num_envs,), f"Expected actions shape {(self.num_envs,)}, got {actions.shape}"
        self._pending_actions = actions.astype(np.int64, copy=False)

    def step_wait(self) -> VecEnvStepReturn:
        assert self._pending_actions is not None, "step_async must be called before step_wait"
        assert self._last_vobs_list is not None, "reset() must be called before step_wait"

        M, K = self.M, self.K
        actions_full = torch.zeros((M, K, 1), dtype=torch.long, device=self.device)
        actions_full[self.ego_id, :, 0] = torch.as_tensor(self._pending_actions, dtype=torch.long, device=self.device)

        # Group worlds by (pid, path) to batch partner inference
        group_worlds: dict[tuple[int, str], list[int]] = defaultdict(list)
        for pid in self.partner_pids:
            paths = self._assign_paths[pid]
            for k in range(K):
                group_worlds[(pid, paths[k])].append(k)

        stay_idx = 4
        for (pid, path), world_idxs in group_worlds.items():
            partner_obs_all = self._last_vobs_list[pid].obs.detach().cpu().numpy().astype(np.float32, copy=False)
            obs_batch = partner_obs_all[np.array(world_idxs, dtype=np.int64), ...]

            if not self._validate_or_mark_bad(path, obs_batch):
                actions_full[pid, world_idxs, 0] = stay_idx
                continue

            partner = self._cache.get(path)
            if partner is None:
                actions_full[pid, world_idxs, 0] = stay_idx
                continue

            try:
                acts = partner.act_batch(masks=None, rng=self.np_random, obs_batch=obs_batch)
                acts = np.array(acts, dtype=np.int64, copy=False)
                if acts.shape[0] != len(world_idxs):
                    raise RuntimeError(f"partner.act_batch returned {acts.shape[0]} but expected {len(world_idxs)}")

                actions_full[pid, world_idxs, 0] = torch.as_tensor(acts, dtype=torch.long, device=self.device)

                # Lightweight counters (not strict hit/miss semantics)
                if path in self._validated_shape:
                    self._diag_cache_hits += 1
                else:
                    self._diag_cache_misses += 1

            except Exception as e:
                print(f"[FCP] act_batch failed for '{path}' (pid={pid}): {e}. Using STAY.")
                actions_full[pid, world_idxs, 0] = stay_idx
                self._stay_fallbacks += len(world_idxs)

        vobs_list, rewards_all, done_vec, _infos = self._env.n_step(actions_full)
        self._last_vobs_list = vobs_list

        raw = vobs_list[self.ego_id].obs.detach().cpu().numpy().astype(np.float32, copy=False)
        rews = rewards_all[self.ego_id].detach().cpu().numpy().astype(np.float32)
        dones = done_vec.detach().cpu().numpy().astype(bool)
        infos: list[dict] = [{} for _ in range(K)]

        # Option A: DO NOT resample partners on per-world done.
        # Partners remain fixed until you call resample_partners() at the PPO rollout boundary.

        self._pending_actions = None
        self._diag_print_counter += 1
        return raw, rews, dones, infos

    def close(self) -> None:
        try:
            self._env.close()
        except Exception:
            pass

    def seed(self, seed: Optional[int] = None) -> None:
        """
        Reseed partner sampling RNG AND rebuild the restricted sampler entries accordingly.
        This keeps your "seed controls everything" story consistent.

        Note: train_ppo() can avoid calling this if it passes rng_seed at construction.
        """
        if seed is None:
            return

        self.np_random = np.random.default_rng(int(seed))
        self._partner_seed_name = f"seed{int(seed)}"

        # Rebuild sampler entries with the new restriction
        entries = self._restrict_entries_to_seed(self._all_entries, self._partner_seed_name)
        self._sampler = _UniformSampler(entries=entries, couple_by_seed=self._sampler.couple, rng=self.np_random)

        # Resample immediately so behavior changes right away
        self.resample_partners()

    # ---------------- SB3 VecEnv helper passthroughs ----------------
    def env_method(self, method_name: str, *args, indices=None, **kwargs):
        if hasattr(self, method_name):
            fn = getattr(self, method_name)
            out = fn(*args, **kwargs)
            return [out] * self.num_envs
        if hasattr(self._env, method_name):
            fn = getattr(self._env, method_name)
            out = fn(*args, **kwargs)
            return [out] * self.num_envs
        raise AttributeError(f"Method {method_name} not found")

    def get_attr(self, attr_name: str, indices=None):
        if hasattr(self, attr_name):
            val = getattr(self, attr_name)
        elif hasattr(self._env, attr_name):
            val = getattr(self._env, attr_name)
        else:
            raise AttributeError(f"Attribute {attr_name} not found")
        return [val] * self.num_envs

    def set_attr(self, attr_name: str, value, indices=None):
        if hasattr(self, attr_name):
            setattr(self, attr_name, value)
            return
        if hasattr(self._env, attr_name):
            setattr(self._env, attr_name, value)
            return
        raise AttributeError(f"Attribute {attr_name} not found")

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    # ---------------- Diagnostics ----------------
    def get_fcp_diagnostics(self):
        return {
            "partner_seed": self._partner_seed_name,
            "sample_counts": dict(self._diag_sample_counts),
            "cache_hits": int(self._diag_cache_hits),
            "cache_misses": int(self._diag_cache_misses),
            "stay_fallbacks": int(self._stay_fallbacks),
            "validated_paths": len(self._validated_shape),
        }
# ---------------------- end FCP VecEnv ----------------------



# ---------------------- Nested FCP VecEnv (SP + FCP pools) ----------------------
class NestedFCPMadronaVecEnv(VecEnv):
    """
    Mixed-pool VecEnv:
      - Ego is trained by PPO.
      - Each non-ego partner slot draws from one of TWO pools:
          * SP pool (self-play checkpoints)
          * FCP pool (first-layer FCP checkpoints)
      - Pool selection is per-partner-id and fixed across training (default: cycle SP,FCP,SP,FCP,... over non-ego pids).
      - Sampling within each chosen pool follows your existing UniformSampler
        (optionally coupled-by-seed).

    Usage example:
      env = NestedFCPMadronaVecEnv(
          layout="pipeline", num_players=3, ego_id=0, n_envs=64,
          sp_pool_manifest="minimal_sp_sb3/partner_pool/pipeline/manifest.json",
          fcp_pool_manifest="minimal_sp_sb3/fcp_partner_pool/pipeline/manifest.json",
          pool_root="minimal_sp_sb3",  # or separate roots via sp_pool_root / fcp_pool_root
          couple_by_seed=True, model_device="cpu", model_cache_size=128,
          gpu_id=0, policy="MlpPolicy",
      )
    """

    def __init__(
        self,
        layout: str,
        num_players: int,
        ego_id: int,
        n_envs: int,
        sp_pool_manifest: str | dict,
        fcp_pool_manifest: str | dict,
        pool_root: str | None = None,          # common root for both pools (optional)
        sp_pool_root: str | None = None,       # overrides for SP pool (optional)
        fcp_pool_root: str | None = None,      # overrides for FCP pool (optional)
        sampler_mode: str = "uniform_all",
        couple_by_seed: bool = False,
        model_device: str = "cpu",
        model_cache_size: int = 8,
        use_env_cpu: bool = False,
        gpu_id: int = 0,
        horizon: int = 400,
        policy: str = "MlpPolicy",
        rng_seed: int | None = None,
    ):
        assert 0 <= ego_id < num_players, "ego_id out of range"
        self.ego_id = int(ego_id)
        self.M = int(num_players)
        self.K = int(n_envs)
        self.horizon = int(horizon)
        self.render_mode = None
        self._use_cnn = _is_cnn_policy(policy)

        # ----- Simulator -----
        force_cpu = bool(use_env_cpu) or (gpu_id is None) or (gpu_id < 0)
        self._env = OvercookedMadrona(
            layout_name=layout,
            num_envs=self.K,
            gpu_id=(gpu_id if not force_cpu else 0),
            debug_compile=False,
            use_cpu=force_cpu,
            use_env_cpu=force_cpu,
            num_players=self.M,
            horizon=self.horizon,
        )
        self.device = torch.device("cpu") if force_cpu else torch.device("cuda", gpu_id)

        # ----- Spaces -----
        W, H = self._env.width, self._env.height
        C = 5 * self._env.num_players + 16
        low = np.zeros((W, H, C), dtype=np.float32)
        high = np.ones((W, H, C), dtype=np.float32)
        shift = 5 * self.M
        high[..., shift + 6] = 3.0
        high[..., shift + 7] = 3.0
        high[..., shift + 8] = 3.0
        high[..., shift + 9] = 3.0
        high[..., shift + 10] = 20.0
        observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        action_space = spaces.Discrete(int(self._env.action_space.n))
        super().__init__(num_envs=self.K, observation_space=observation_space, action_space=action_space)

        # ----- RNG -----
        self.np_random: np.random.Generator = np.random.default_rng(int(rng_seed) if rng_seed is not None else None)

        # ----- Pools & samplers -----
        if sampler_mode != "uniform_all":
            raise ValueError(f"Unsupported sampler_mode='{sampler_mode}' (only 'uniform_all' supported)")

        sp_root = sp_pool_root if sp_pool_root is not None else (pool_root or "")
        fcp_root = fcp_pool_root if fcp_pool_root is not None else (pool_root or "")

        sp_entries  = _load_fcp_manifest(sp_pool_manifest,  sp_root,  expect_layout=layout)
        fcp_entries = _load_fcp_manifest(fcp_pool_manifest, fcp_root, expect_layout=layout)

        self._sp_sampler  = _UniformSampler(entries=sp_entries,  couple_by_seed=couple_by_seed, rng=self.np_random)
        self._fcp_sampler = _UniformSampler(entries=fcp_entries, couple_by_seed=couple_by_seed, rng=self.np_random)

        # Map each non-ego pid -> which sampler ("sp" or "fcp"); default: cycle SP, FCP, SP, FCP, ...
        self.partner_pids: list[int] = [pid for pid in range(self.M) if pid != self.ego_id]
        self._pid_pool_kind: dict[int, str] = {}
        for i, pid in enumerate(self.partner_pids):
            self._pid_pool_kind[pid] = "sp" if (i % 2 == 0) else "fcp"

        # Assignments: for each pid, per-world chosen checkpoint path
        self._assign_paths: dict[int, np.ndarray] = {pid: np.empty((self.K,), dtype=object) for pid in self.partner_pids}

        # Partner cache
        self.model_device = torch.device(model_device)
        self._cache = _LRUPartnerCache(capacity=model_cache_size, device=self.model_device, deterministic=False)

        # Shape validation
        self._validated_shape: dict[str, tuple[int, int, int]] = {}

        # Async buffer
        self._pending_actions: Optional[np.ndarray] = None

        # Diagnostics
        self._diag_sample_counts_sp: dict[tuple[str, str], int] = defaultdict(int)
        self._diag_sample_counts_fcp: dict[tuple[str, str], int] = defaultdict(int)
        self._diag_cache_hits = 0
        self._diag_cache_misses = 0
        self._stay_fallbacks = 0

        # Initial reset & assignments
        self._initial_reset_and_assign()

    # ----- Internal helpers -----
    def _initial_reset_and_assign(self):
        vobs_list = self._env.n_reset()
        self._last_vobs_list = vobs_list
        self._sample_assignments_for_worlds(np.arange(self.K, dtype=np.int64))

    def _sample_assignments_for_worlds(self, world_indices: np.ndarray):
        for k in world_indices.tolist():
            for pid in self.partner_pids:
                kind = self._pid_pool_kind[pid]
                sampler = self._sp_sampler if kind == "sp" else self._fcp_sampler
                seed, tag, path = sampler.sample_for_world(num_partner_slots=1)[0]
                self._assign_paths[pid][k] = path
                if kind == "sp":
                    self._diag_sample_counts_sp[(seed, tag)] += 1
                else:
                    self._diag_sample_counts_fcp[(seed, tag)] += 1

    def _validate_or_mark_bad(self, path: str, obs_batch: np.ndarray) -> bool:
        partner = self._cache.get(path)
        if partner is None:
            self._stay_fallbacks += obs_batch.shape[0]
            return False
        want = obs_batch.shape[-3:]
        prev = self._validated_shape.get(path, None)
        if prev is None:
            try:
                probe = obs_batch[: min(2, obs_batch.shape[0])].astype(np.float32, copy=False)
                _ = partner.act_batch(masks=None, rng=self.np_random, obs_batch=probe)
                self._validated_shape[path] = want
                return True
            except Exception as e:
                print(f"[NestedFCP] First predict failed for '{path}' on shape {want}: {e}. Marking as bad.")
                self._cache.mark_bad(path)
                self._stay_fallbacks += obs_batch.shape[0]
                return False
        else:
            if prev != want:
                print(f"[NestedFCP] Shape mismatch for '{path}': seen {prev}, now {want}. Marking as bad.")
                self._cache.mark_bad(path)
                self._stay_fallbacks += obs_batch.shape[0]
                return False
            return True

    # ----- VecEnv API -----
    def reset(self) -> np.ndarray:
        raw = self._last_vobs_list[self.ego_id].obs.detach().cpu().numpy().astype(np.float32, copy=False)
        return raw

    def step_async(self, actions: np.ndarray) -> None:
        assert actions.shape == (self.num_envs,), f"Expected actions shape {(self.num_envs,)}, got {actions.shape}"
        self._pending_actions = actions.astype(np.int64, copy=False)

    def step_wait(self) -> VecEnvStepReturn:
        assert self._pending_actions is not None, "step_async must be called before step_wait"
        M, K = self.M, self.K
        actions_full = torch.zeros((M, K, 1), dtype=torch.long, device=self.device)
        actions_full[self.ego_id, :, 0] = torch.as_tensor(self._pending_actions, dtype=torch.long, device=self.device)

        # Group worlds by (pid, path) to batch partner inference
        group_worlds: dict[tuple[int, str], list[int]] = defaultdict(list)
        for pid in self.partner_pids:
            paths = self._assign_paths[pid]
            for k in range(K):
                group_worlds[(pid, paths[k])].append(k)

        stay_idx = 4  # "STAY"
        for (pid, path), world_idxs in group_worlds.items():
            partner_obs_all = self._last_vobs_list[pid].obs.detach().cpu().numpy().astype(np.float32, copy=False)
            obs_batch = partner_obs_all[np.array(world_idxs, dtype=np.int64), ...]
            if not self._validate_or_mark_bad(path, obs_batch):
                actions_full[pid, world_idxs, 0] = stay_idx
                continue
            partner = self._cache.get(path)
            if partner is None:
                actions_full[pid, world_idxs, 0] = stay_idx
                continue
            try:
                acts = partner.act_batch(masks=None, rng=self.np_random, obs_batch=obs_batch)
                acts = np.array(acts, dtype=np.int64, copy=False)
                if acts.shape[0] != len(world_idxs):
                    raise RuntimeError(f"partner.act_batch returned {acts.shape[0]} but expected {len(world_idxs)}")
                actions_full[pid, world_idxs, 0] = torch.as_tensor(acts, dtype=torch.long, device=self.device)
                # basic hit/miss accounting
                if path in self._validated_shape:
                    self._diag_cache_hits += 1
                else:
                    self._diag_cache_misses += 1
            except Exception as e:
                print(f"[NestedFCP] act_batch failed for '{path}' (pid={pid}): {e}. Using STAY.")
                actions_full[pid, world_idxs, 0] = stay_idx
                self._stay_fallbacks += len(world_idxs)

        vobs_list, rewards_all, done_vec, _infos = self._env.n_step(actions_full)
        self._last_vobs_list = vobs_list

        raw = vobs_list[self.ego_id].obs.detach().cpu().numpy().astype(np.float32, copy=False)
        rews = rewards_all[self.ego_id].detach().cpu().numpy().astype(np.float32)
        dones = done_vec.detach().cpu().numpy().astype(bool)
        infos: list[dict] = [{} for _ in range(K)]

        done_world_idxs = np.nonzero(dones)[0]
        if done_world_idxs.size > 0:
            self._sample_assignments_for_worlds(done_world_idxs.astype(np.int64))

        self._pending_actions = None
        return raw, rews, dones, infos

    def close(self) -> None:
        try:
            self._env.close()
        except Exception:
            pass

    def seed(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.np_random = np.random.default_rng(int(seed))

    # ----- SB3 VecEnv helper passthroughs -----
    def env_method(self, method_name: str, *args, indices=None, **kwargs):
        if hasattr(self, method_name):
            fn = getattr(self, method_name)
            out = fn(*args, **kwargs)
            return [out] * self.num_envs
        if hasattr(self._env, method_name):
            fn = getattr(self._env, method_name)
            out = fn(*args, **kwargs)
            return [out] * self.num_envs
        raise AttributeError(f"Method {method_name} not found")

    def get_attr(self, attr_name: str, indices=None):
        if hasattr(self, attr_name):
            val = getattr(self, attr_name)
        elif hasattr(self._env, attr_name):
            val = getattr(self._env, attr_name)
        else:
            raise AttributeError(f"Attribute {attr_name} not found")
        return [val] * self.num_envs

    def set_attr(self, attr_name: str, value, indices=None):
        if hasattr(self, attr_name):
            setattr(self, attr_name, value)
            return
        if hasattr(self._env, attr_name):
            setattr(self._env, attr_name, value)
            return
        raise AttributeError(f"Attribute {attr_name} not found")

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    # ----- Diagnostics -----
    def get_nested_fcp_diagnostics(self):
        return {
            "sample_counts_sp": dict(self._diag_sample_counts_sp),
            "sample_counts_fcp": dict(self._diag_sample_counts_fcp),
            "cache_hits": int(self._diag_cache_hits),
            "cache_misses": int(self._diag_cache_misses),
            "stay_fallbacks": int(self._stay_fallbacks),
            "validated_paths": len(self._validated_shape),
            "pid_pool_kind": dict(self._pid_pool_kind),
        }
# ---------------------- end Nested FCP VecEnv ----------------------

# ---------------------- start Prune SP VecEnv ----------------------
class OvercookedSelfPlayPruneVecEnv(OvercookedSelfPlayMadronaVecEnv):
    """
    Self-Play + Structured Pruning environment.
    Extends OvercookedSelfPlayMadronaVecEnv with agent-identity and mask info.
    """

    def __init__(self, layout="pipeline", num_players=3, n_envs=64, **kwargs):
        super().__init__(layout=layout, num_players=num_players, n_envs=n_envs, **kwargs)

        # Each agent slot can have its own pruning mask id
        self.role_ids = np.arange(self.M, dtype=np.int64)  # [0, 1, 2, ...]
        self.prune_masks: Dict[int, np.ndarray] = {
            pid: None for pid in range(self.M)
        }

        # Optionally augment obs with one-hot role planes (same as RoleAugmentVecEnv)
        self.use_role_planes = kwargs.get("use_role_planes", True)

    def set_prune_mask(self, pid: int, mask: np.ndarray):
        """Externally assign a pruning mask for a specific agent id."""
        self.prune_masks[pid] = mask

    def step_wait(self):
        # identical to parent but you could log prune activity here
        obs, rews, dones, infos = super().step_wait()
        for i in range(len(infos)):
            infos[i]["role_id"] = int(i // self.K)
            infos[i]["prune_mask"] = self.prune_masks[infos[i]["role_id"]]
        return obs, rews, dones, infos

# ---------------------- end  SP VecEnv ----------------------