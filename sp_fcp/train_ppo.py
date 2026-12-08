# sp_fcp/train_ppo.py
from __future__ import annotations
import os
import argparse
from pathlib import Path
import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecMonitor,
    VecNormalize,
    # VecTransposeImage,
)
from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList

from sp_fcp.env_wrapper import (
    OvercookedEgoGymEnv,
    OvercookedEgoMadronaVecEnv,
    OvercookedSelfPlayMadronaVecEnv,
    OvercookedFCPMadronaVecEnv,
    NestedFCPMadronaVecEnv,
    WarmStartVecWrapper,
    RoleAugmentVecEnv,
    OvercookedSelfPlayPruneVecEnv
)

from sp_fcp.cnn import SmallOvercookedCNN, VecTransposeObs
from sp_fcp.partner_policy import RandomPartner, PolicyPartner
from sp_fcp.mep import FrozenPopulationPool, PPOWithMEP, MEPBonusCallback, RolloutMEPBonusCallback
from sp_fcp.utils import generate_prune_masks, apply_prune_mask
from sp_fcp.build_sp_pool import DEFAULT_POOL_ROOT, DEFAULT_RUNS_ROOT, sp_run_name
from inf_div.config import DEFAULT_LAYOUT
from inf_div.envs.make_env import resolve_num_players

# MODEL_ZIP = "runs/test2_mlp_1M/ppo_ego_sp.zip"
MODEL_ZIP = "runs/open_room_mlp_strongteam_1M/ppo_ego_sp.zip"


# def make_env_old(layout: str, num_players: int, ego_id: int, use_env_cpu: bool, gpu_id: int, horizon: int, seed: int, policy: str):
#     def thunk():
#         env = OvercookedEgoGymEnv(
#             layout=layout,
#             num_players=num_players,
#             ego_id=ego_id,
#             partner_builder=lambda n: RandomPartner(n),
#             use_env_cpu=use_env_cpu,
#             gpu_id=gpu_id,
#             horizon=horizon,
#             policy=policy,
#         )
#         env = Monitor(env)
#         env.reset(seed=seed)
#         return env
#     return thunk

def make_env(layout: str, num_players: int, ego_id: int, use_env_cpu: bool, gpu_id: int, horizon: int, seed: int, policy: str):
    def thunk():
        env = OvercookedEgoGymEnv(
            layout=layout,
            num_players=num_players,
            ego_id=ego_id,
            partner_builder=lambda n: PolicyPartner(MODEL_ZIP, device="cpu", deterministic=True),
            use_env_cpu=use_env_cpu,
            gpu_id=gpu_id,
            horizon=horizon,
            policy=policy,
        )
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return thunk


def pick_device(gpu_id: int) -> torch.device:
    """Return cuda:<gpu_id> if CUDA is available, otherwise CPU (the Stage 1 rule)."""
    return torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")


def default_run_dir(env_backend: str, layout: str, ego_id: int, seed: int) -> str:
    """Return the default run folder for a backend; backends other than SP and FCP keep runs/sb3_sp."""
    if env_backend == "selfplay_vec":
        return (DEFAULT_RUNS_ROOT / sp_run_name(layout, seed)).as_posix()
    if env_backend == "fcp_vec":
        return (DEFAULT_RUNS_ROOT / f"fcp_{layout}_ego{ego_id}_seed{seed}").as_posix()
    return "runs/sb3_sp"


def default_pool_manifest(pool_root: str, layout: str) -> str:
    """Return the FCP pool manifest path <pool_root>/<layout>/manifest.json."""
    return (Path(pool_root) / layout / "manifest.json").as_posix()


def main():
    p = argparse.ArgumentParser()
    
    # Basic shared params
    p.add_argument("--layout", default=DEFAULT_LAYOUT)
    p.add_argument("--num-players", type=int, default=None, help="Default: the layout's player count.")
    p.add_argument("--ego-id", type=int, default=0)
    p.add_argument("--n-envs", type=int, default=64)
    p.add_argument("--horizon", type=int, default=400)
    
    # Logging / runtime params
    p.add_argument("--run-dir", default=None,
                   help="Default: runs/sp_<layout>_seed<s> (selfplay_vec), runs/fcp_<layout>_ego<i>_seed<s> (fcp_vec), "
                        "runs/sb3_sp (other backends). A given path is used as is.")
    p.add_argument("--checkpoint-every", type=int, default=1_000_000,
                   help="Save a checkpoint every N environment steps.")
    p.add_argument("--cpu", action="store_true", help="force env to run on CPU")
    p.add_argument("--gpu-id", type=int, default=0, help="CUDA device id for Madrona")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--subproc", action="store_true", help="use SubprocVecEnv instead of DummyVecEnv")
    
    # Env choice params
    p.add_argument("--env-backend",
        choices=["gym", "madrona_vec", "selfplay_vec", "selfplay_prune_vec", "fcp_vec", "nested_fcp_vec"],  # added selfplay_prune_vec
        default="selfplay_vec",
        help="Supported in this release: selfplay_vec (SP) and fcp_vec (FCP); the other backends are kept but not "
             "maintained. gym: single-world per proc; madrona_vec: ego-only VecEnv; selfplay_vec/selfplay_prune_vec: all agents share one policy (K*M slots); fcp_vec: fixed-partner coplay; nested_fcp_vec: SP+FCP mixed partners",
    )
    
    # PPO training hyperparams
    p.add_argument("--n-steps", type=int, default=1024, help="PPO rollout steps per env")
    p.add_argument("--batch-size", type=int, default=512, help="PPO minibatch size")
    p.add_argument("--n-epochs", type=int, default=10, help="PPO epochs per update")
    p.add_argument("--total-steps", type=int, default=30_000_000)
    p.add_argument("--policy", default="MlpPolicy", help="SB3 policy class, e.g. MlpPolicy or CnnPolicy")
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--target-kl", type=float, default=None)
    p.add_argument("--features-dim", type=int, default=256)
    p.add_argument("--vecnorm", action="store_true")
    p.add_argument("--ent-coef", type=float, default=0.1, help="Paper: 0.02 for SP, 0.1 for FCP.")
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--gamma", type=float, default=0.99)

    # --- Round-robin / evolve helpers ---
    # If provided, continue training from an existing PPO checkpoint (ego).
    p.add_argument("--init-checkpoint", type=str, default=None,
                   help="Optional: path to an initial PPO checkpoint to load and continue training as ego.")
    # If provided, atomically overwrite this exact path at the end of training (in addition to normal save).
    p.add_argument("--save-to-path", type=str, default=None,
                   help="Optional: final save target for ego (atomic replace). Useful for fixed *_current.zip files.")
    
    # Domain Initialization params
    p.add_argument("--warmstart-enabled", action="store_true",
                help="Enable warm-start wrapper on reset")
    p.add_argument("--warmstart-steps", type=int, default=0,
                help="Number of warm-start steps after reset (default=0 = disabled)")
    p.add_argument("--warmstart-prob", type=float, default=1.0,
                help="Probability of applying warm-start on a reset (0.0-1.0)")
    p.add_argument("--warmstart-seed", type=int, default=None,
                help="Optional separate RNG seed for warm-starts (default=None -> use args.seed+1234)")
    
    # Asymmetry params
    p.add_argument("--role-onehot", action="store_true",
               help="Append per-slot role one-hot planes to observations (selfplay_vec only)")
    
    # FCP params
    p.add_argument("--pool-manifest", type=str, default=None,
                   help="Path to FCP manifest.json or JSON string. Default for fcp_vec: <pool-root>/<layout>/manifest.json")
    p.add_argument("--pool-root", type=str, default=DEFAULT_POOL_ROOT.as_posix(), help="Root folder that contains <layout>/<seed>/files")
    p.add_argument("--sampler-mode", type=str, default="uniform_all", help="FCP sampler mode (currently only 'uniform_all')")
    p.add_argument("--couple-by-seed", action="store_true", help="Couple partner sampling by seed within each world")
    p.add_argument("--model-device", type=str, default="cpu", help="Device for frozen partner models: 'cpu' or 'cuda'")
    p.add_argument("--model-cache-size", type=int, default=128, help="LRU cache size for partner models")
    # p.add_argument("--fcp-seed", type=int, default=None, help="RNG seed for FCP partner sampling")
    
    # Nested-FCP params (two pools: SP + FCP)
    p.add_argument("--sp-pool-manifest", type=str, default=None,
                help="Path to SP pool manifest.json for NestedFCP (or JSON string)")
    p.add_argument("--sp-pool-root", type=str, default=None,
                help="Root folder for SP pool (contains <layout>/<seed>/files)")

    p.add_argument("--fcp-pool-manifest", type=str, default=None,
                help="Path to FCP pool manifest.json for NestedFCP (or JSON string)")
    p.add_argument("--fcp-pool-root", type=str, default=None,
                help="Root folder for FCP pool (contains <layout>/<seed>/files)")

    # (Optional) separate RNG seed for NestedFCP partner sampling; if None, reuse --fcp-seed
    p.add_argument("--nested-fcp-seed", type=int, default=None,
                help="RNG seed for NestedFCP partner sampling (defaults to --fcp-seed)")
    
    # --- MEP / population-entropy knobs (off by default) ---
    p.add_argument("--mep-pool-manifest", type=str, default=None)
    p.add_argument("--mep-pool-root", type=str, default=None)
    p.add_argument("--mep-coef", type=float, default=0.0)
    p.add_argument("--mep-device", type=str, default="cpu")
    
    # --- Structured Pruning params ---
    p.add_argument("--prune-ratio", type=float, default=0.5,
                   help="Fraction of weights to prune (0.0-1.0)")
    p.add_argument("--prune-mode", type=str, default="random",
                   choices=["random", "magnitude"],
                   help="Pruning strategy for mask generation")
    p.add_argument("--prune-seed", type=int, default=None,
                   help="Optional RNG seed for mask generation (default = args.seed + 999)")

    args = p.parse_args()
    args.num_players = resolve_num_players(args.layout, args.num_players)
    if args.run_dir is None:
        args.run_dir = default_run_dir(args.env_backend, args.layout, args.ego_id, args.seed)

    os.makedirs(args.run_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.run_dir, "ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    device = pick_device(args.gpu_id)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    
    if args.env_backend == "selfplay_vec":
        vec_env = OvercookedSelfPlayMadronaVecEnv(
            layout=args.layout,
            num_players=args.num_players,
            n_envs=args.n_envs,      # K worlds; SB3 will see K*M slots
            use_env_cpu=args.cpu,
            gpu_id=args.gpu_id,
            horizon=args.horizon,
            policy=args.policy,
        )
        
        if args.warmstart_enabled and args.warmstart_steps > 0:
            ws_seed = args.warmstart_seed if args.warmstart_seed is not None else (args.seed + 1234)
            vec_env = WarmStartVecWrapper(
                vec_env,
                steps=args.warmstart_steps,
                prob=args.warmstart_prob,
                seed=ws_seed,
            )
        else:
            if hasattr(vec_env, "seed"):
                vec_env.seed(args.seed)
                
        vec_env = VecMonitor(vec_env)
        
        # === Add role one-hot planes ===
        if args.role_onehot:
            # In our self-play env, slots are player-major:
            # [pid=0,k=0..K-1, pid=1,k=0..K-1, ...]
            K = vec_env.K if hasattr(vec_env, "K") else (vec_env.num_envs // args.num_players)
            role_ids = np.concatenate([np.full(K, pid, dtype=np.int64) for pid in range(args.num_players)])
            vec_env = RoleAugmentVecEnv(vec_env, num_roles=args.num_players, role_ids=role_ids)

    elif args.env_backend == "selfplay_prune_vec":
        vec_env = OvercookedSelfPlayPruneVecEnv(
            layout=args.layout,
            num_players=args.num_players,
            n_envs=args.n_envs,
            gpu_id=args.gpu_id,
            horizon=args.horizon,
            policy=args.policy,
        )
        vec_env = VecMonitor(vec_env)
    
    elif args.env_backend == "madrona_vec":
        # vec_env = OvercookedEgoMadronaVecEnv(
        #     layout=args.layout,
        #     num_players=args.num_players,
        #     ego_id=args.ego_id,
        #     n_envs=args.n_envs,
        #     partner_builder=lambda n: RandomPartner(n),
        #     use_env_cpu=args.cpu,
        #     gpu_id=args.gpu_id,
        #     horizon=args.horizon,
        #     policy=args.policy,
        # )
        vec_env = OvercookedEgoMadronaVecEnv(
            layout=args.layout,
            num_players=args.num_players,
            ego_id=args.ego_id,
            n_envs=args.n_envs,
            partner_builder=lambda n: PolicyPartner(MODEL_ZIP, device=device, deterministic=True),
            use_env_cpu=args.cpu,
            gpu_id=args.gpu_id,
            horizon=args.horizon,
            policy=args.policy,
        )
        if hasattr(vec_env, "seed"):
            vec_env.seed(args.seed)
        vec_env = VecMonitor(vec_env)
        
    elif args.env_backend == "fcp_vec":
        if args.pool_manifest is None:
            args.pool_manifest = default_pool_manifest(args.pool_root, args.layout)

        vec_env = OvercookedFCPMadronaVecEnv(
            layout=args.layout,
            num_players=args.num_players,
            ego_id=args.ego_id,
            n_envs=args.n_envs,
            pool_manifest=args.pool_manifest,
            pool_root=args.pool_root,
            sampler_mode=args.sampler_mode,
            couple_by_seed=args.couple_by_seed,
            model_device=args.model_device,
            model_cache_size=args.model_cache_size,
            use_env_cpu=args.cpu,
            gpu_id=args.gpu_id,
            horizon=args.horizon,
            policy=args.policy,
            rng_seed=args.seed,
        )
        if args.warmstart_enabled and args.warmstart_steps > 0:
            ws_seed = args.warmstart_seed if args.warmstart_seed is not None else (args.seed + 1234)
            vec_env = WarmStartVecWrapper(vec_env, steps=args.warmstart_steps,
                                        prob=args.warmstart_prob, seed=ws_seed)
        # else:
        #     if hasattr(vec_env, "seed"):
        #         vec_env.seed(args.seed)
        vec_env = VecMonitor(vec_env)
        
    elif args.env_backend == "nested_fcp_vec":
        # Sanity checks
        if args.sp_pool_manifest is None or args.fcp_pool_manifest is None:
            raise ValueError("--sp-pool-manifest and --fcp-pool-manifest are required for env_backend=nested_fcp_vec")
        if args.sp_pool_root is None or args.fcp_pool_root is None:
            raise ValueError("--sp-pool-root and --fcp-pool-root are required for env_backend=nested_fcp_vec")

        vec_env = NestedFCPMadronaVecEnv(
            layout=args.layout,
            num_players=args.num_players,
            ego_id=args.ego_id,
            n_envs=args.n_envs,
            sp_pool_manifest=args.sp_pool_manifest,
            sp_pool_root=args.sp_pool_root,
            fcp_pool_manifest=args.fcp_pool_manifest,
            fcp_pool_root=args.fcp_pool_root,
            sampler_mode=args.sampler_mode,           # reuse
            couple_by_seed=args.couple_by_seed,       # reuse
            model_device=args.model_device,           # reuse
            model_cache_size=args.model_cache_size,   # reuse
            use_env_cpu=args.cpu,
            gpu_id=args.gpu_id,
            horizon=args.horizon,
            policy=args.policy,
            rng_seed=(args.nested_fcp_seed if args.nested_fcp_seed is not None else args.fcp_seed),
        )
        if args.warmstart_enabled and args.warmstart_steps > 0:
            ws_seed = args.warmstart_seed if args.warmstart_seed is not None else (args.seed + 1234)
            vec_env = WarmStartVecWrapper(vec_env, steps=args.warmstart_steps,
                                        prob=args.warmstart_prob, seed=ws_seed)
        else:
            if hasattr(vec_env, "seed"):
                vec_env.seed(args.seed)
        vec_env = VecMonitor(vec_env)
        
    else:
        # Per-env seeds
        rng = np.random.default_rng(args.seed)
        env_seeds = rng.integers(0, 2**31 - 1, size=args.n_envs, dtype=np.int64).tolist()

        env_fns = [
            make_env(args.layout, args.num_players, args.ego_id, args.cpu, args.gpu_id, args.horizon, seed, args.policy)
            for seed in env_seeds
        ]

        VecCls = SubprocVecEnv if args.subproc else DummyVecEnv
        vec_env = VecCls(env_fns)
        vec_env = VecMonitor(vec_env)
    
    
    policy_kwargs = None
    if args.policy == "CnnPolicy":
        # print("Obs space before transpose:", vec_env.observation_space)
        # vec_env = VecTransposeObs(vec_env)
        policy_kwargs = dict(
            features_extractor_class=SmallOvercookedCNN,
            features_extractor_kwargs=dict(features_dim=args.features_dim, conv_out=64, gn_groups=8),
        )
        
    if args.vecnorm:
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True,
                            clip_obs=10.0, clip_reward=10.0)
        
    # make checkpoints for FCP partner pool
    save_every_env_steps = args.checkpoint_every
    save_freq = max(1, save_every_env_steps // vec_env.num_envs)  # SB3 steps per callback fire
    
    checkpoint_cb = CheckpointCallback(
        save_freq=save_freq,
        save_path=ckpt_dir,
        name_prefix="ppo_step",  # files like ppo_step_XXXX_steps.zip
        save_replay_buffer=False,
        save_vecnormalize=False,  # see note below
    )

    # Swap to SaveVecNormCallback if you use --vecnorm
    callback = checkpoint_cb

    # model = PPO(
    #     args.policy, vec_env, verbose=1, tensorboard_log=args.run_dir, seed=args.seed, device='cuda',
    #     n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs,
    #     learning_rate=args.learning_rate, 
    #     clip_range=args.clip_range,
    #     target_kl=args.target_kl, 
    #     policy_kwargs=policy_kwargs,
    #     ent_coef=args.ent_coef,                   
    #     max_grad_norm=args.max_grad_norm,         
    #     gae_lambda=args.gae_lambda,               
    #     gamma=args.gamma,
    # )
    
    # --- MEP integration ---
    pool = None
    if args.mep_pool_manifest is not None and args.mep_coef > 0:
        pool = FrozenPopulationPool.from_manifest(
            args.mep_pool_manifest,
            pool_root=args.mep_pool_root,
            expect_layout=args.layout,
            device=args.mep_device,
            cache_size=16,   # safe default
        )

    # Build/Load model
    model = None
    mep_cb_for_loaded = None

    # If continuing from an existing checkpoint, prefer loading it and reattaching env.
    if args.init_checkpoint is not None and len(str(args.init_checkpoint)) > 0:
        print(f"[Init] Loading checkpoint: {args.init_checkpoint}")
        # Important: pass env to PPO.load to allow changing the number of vec envs
        # (set_env enforces the same num_envs as in the saved model).
        model = PPO.load(args.init_checkpoint, env=vec_env, device=device)
        # If MEP was requested, attach rollout callback explicitly when calling learn()
        if pool is not None:
            print(f"[MEP] Pool initialized with {len(pool.paths)} models (device={pool.device}, n_actions={pool.n_actions})")
            mep_cb_for_loaded = RolloutMEPBonusCallback(
                pool=pool,
                coef=args.mep_coef,
                eps=1e-8,
                batch_size=8192,
                sample_size=16,
                seed=args.seed,
            )
    else:
        # Fresh construction (retain previous behavior)
        if pool is not None:
            print(f"[MEP] Pool initialized with {len(pool.paths)} models (device={pool.device}, n_actions={pool.n_actions})")
            model = PPOWithMEP(
                args.policy,
                vec_env,
                verbose=1,
                tensorboard_log=args.run_dir,
                seed=args.seed,
                device=device,
                n_steps=args.n_steps,
                batch_size=args.batch_size,
                n_epochs=args.n_epochs,
                learning_rate=args.learning_rate,
                clip_range=args.clip_range,
                target_kl=args.target_kl,
                policy_kwargs=policy_kwargs,
                ent_coef=args.ent_coef,
                max_grad_norm=args.max_grad_norm,
                gae_lambda=args.gae_lambda,
                gamma=args.gamma,
                pool=pool,
                mep_coef=args.mep_coef,
            )
            print("[MEP] callback attached:", isinstance(model._mep_cb, RolloutMEPBonusCallback))
        else:
            model = PPO(
                args.policy,
                vec_env,
                verbose=1,
                tensorboard_log=args.run_dir,
                seed=args.seed,
                device=device,
                n_steps=args.n_steps,
                batch_size=args.batch_size,
                n_epochs=args.n_epochs,
                learning_rate=args.learning_rate,
                clip_range=args.clip_range,
                target_kl=args.target_kl,
                policy_kwargs=policy_kwargs,
                ent_coef=args.ent_coef,
                max_grad_norm=args.max_grad_norm,
                gae_lambda=args.gae_lambda,
                gamma=args.gamma,
            )
            
    # --- Apply structured pruning if enabled ---
    if args.env_backend == "selfplay_prune_vec":
        print("[Prune] Applying structured pruning masks to model parameters...")
        torch.manual_seed(args.prune_seed or args.seed + 999)
        prune_masks = generate_prune_masks(model, args.num_players, args.prune_ratio, args.prune_mode)
        for pid, mask in prune_masks.items():
            vec_env.set_prune_mask(pid, mask)
        print(f"[Prune] Applied {len(prune_masks)} unique subnetworks across agents.")

    # Combine callbacks if we loaded a checkpoint and need to add MEP bonus at learn-time
    learn_cb = callback
    if mep_cb_for_loaded is not None:
        if isinstance(learn_cb, CallbackList):
            learn_cb.callbacks.append(mep_cb_for_loaded)
        else:
            learn_cb = CallbackList([learn_cb, mep_cb_for_loaded])

    model.learn(total_timesteps=args.total_steps, callback=learn_cb)

    # Optional diagnostics for partner-based envs
    def _log_partner_diagnostics(env_backend: str, env):
        def _try(method_name: str, label: str):
            try:
                vals = env.get_attr(method_name)[0]
                print(f"[Diagnostics::{label}]", vals)
            except Exception as exc:
                print(f"[Diagnostics::{label}] unavailable:", exc)

        if env_backend == "fcp_vec":
            _try("get_fcp_diagnostics", "FCP")
        elif env_backend == "nested_fcp_vec":
            _try("get_nested_fcp_diagnostics", "NestedFCP")

    _log_partner_diagnostics(args.env_backend, vec_env)
    
    if args.vecnorm:
        class SaveVecNormCallback(CheckpointCallback):
            def _on_step(self) -> bool:
                res = super()._on_step()
                # Only when we've just hit a 1M-step boundary:
                if self.model.num_timesteps % save_every_env_steps == 0:
                    vecnorm = VecNormalize.get_vec_normalize_env(self.model.get_env())
                    if vecnorm is not None:
                        idx = self.model.num_timesteps // save_every_env_steps
                        vecnorm.save(os.path.join(self.save_path, f"vecnormalize_{idx:03d}.pkl"))
                return res

    # --- Safe save (avoid pickling env & MEP pool) ---
    if hasattr(model, "_mep_cb"):
        model._mep_cb = None
    model.env = None
    model.save(os.path.join(args.run_dir, "ppo_ego_sp"))

    # Optional: atomically overwrite a fixed target path (e.g., *_current.zip)
    if args.save_to_path is not None and len(str(args.save_to_path)) > 0:
        final_path = args.save_to_path
        tmp_path = final_path + ".tmp"
        try:
            model.save(tmp_path)
            os.replace(tmp_path, final_path)
            print(f"[Save] Wrote ego checkpoint to {final_path}")
        except Exception as e:
            print(f"[Save] Failed to write to {final_path}: {e}")
            # best-effort cleanup
            try:
                if os.path.isfile(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass

    vec_env.close()


if __name__ == "__main__":
    main()
