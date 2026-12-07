from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from pprint import pformat
from typing import Any


from qual.core.paths import repo_path

from .config_gamma import DEFAULT_LAYOUT, make_default_config
from .core.logging import build_gamma_update_message
from .collect_dataset import make_gamma_vec_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train fixed-ego PPO against independent-agent GAMMA partners.")
    parser.add_argument("--layout", type=str, default=DEFAULT_LAYOUT)
    parser.add_argument("--num-players", type=int, default=None)
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--gpu-id", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--ego-agent-idx", type=int, default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument(
        "--vae-model-dir",
        type=Path,
        default=None,
        help="VAE run folder; required when runs/gamma/<layout>/vae_runs holds more than one run.",
    )
    parser.add_argument("--run-root", type=Path, default=None)
    return parser.parse_args()


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_vae_model_dir(vae_runs_root: Path, vae_model_dir: Path | None) -> Path:
    """Return vae_model_dir, or the only VAE run under vae_runs_root."""
    if vae_model_dir is not None:
        return vae_model_dir
    root = repo_path(vae_runs_root)
    runs = sorted(p for p in root.glob("*") if (p / "decoder.pt").is_file())
    if len(runs) != 1:
        names = ", ".join(p.name for p in runs) or "none"
        raise FileNotFoundError(
            f"Expected exactly one VAE run under {root}, found: {names}. Choose one with --vae-model-dir."
        )
    return runs[0]


def _load_vae_runtime_info(vae_model_dir: str | Path) -> dict[str, Any]:
    model_dir = repo_path(vae_model_dir)
    config_path = model_dir / "vae_config.json"
    metadata_path = model_dir / "dataset_metadata.json"
    decoder_path = model_dir / "decoder.pt"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing VAE config: {config_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing VAE dataset metadata: {metadata_path}")
    if not decoder_path.is_file():
        raise FileNotFoundError(f"Missing VAE decoder checkpoint: {decoder_path}")

    config = _read_json(config_path)
    metadata = _read_json(metadata_path)
    vae_cfg = config["vae"]
    obs_shape = tuple(int(dim) for dim in metadata["observation_shape"])
    action_dim = int(metadata["action_dim"])
    return {
        "model_dir": model_dir,
        "decoder_path": decoder_path,
        "config": config,
        "metadata": metadata,
        "obs_shape": obs_shape,
        "action_dim": action_dim,
        "z_dim": int(vae_cfg["z_dim"]),
        "hidden_size": int(vae_cfg["hidden_size"]),
    }


def main() -> None:
    args = parse_args()

    import torch
    from ctde.core.nets import CentralCritic
    from qual.core.ppo_update import TargetAgentPPO
    from qual.mep_br.core.policy import PlainActor

    from .core.checkpointing import save_actor_snapshot, save_gamma_checkpoint, write_json
    from .core.rollout import GammaRunner
    from .core.vae_partner import VAEPartner
    from inf_div.envs.make_env import resolve_num_players

    cfg = make_default_config(
        layout=args.layout,
        num_players=resolve_num_players(args.layout, args.num_players),
        n_envs=args.n_envs,
        horizon=args.horizon,
        gpu_id=args.gpu_id,
        seed=args.seed,
        ego_agent_idx=args.ego_agent_idx,
        total_steps=args.total_steps,
        vae_model_dir=args.vae_model_dir,
    )
    if args.run_root is not None:
        cfg = replace(cfg, train=replace(cfg.train, run_root=args.run_root))
        cfg.validate()
    vae_model_dir = resolve_vae_model_dir(cfg.vae.run_root, cfg.train.vae_model_dir)
    cfg = replace(cfg, train=replace(cfg.train, vae_model_dir=vae_model_dir))

    vae_info = _load_vae_runtime_info(cfg.train.vae_model_dir)

    torch.manual_seed(cfg.train.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.train.seed)

    run_dir = repo_path(cfg.train.run_dir(cfg.env))
    ckpt_dir = run_dir / "checkpoints"
    log_dir = run_dir / "logs"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config_snapshot.json", cfg.to_dict())
    write_json(run_dir / "vae_runtime_info.json", {
        "vae_model_dir": str(vae_info["model_dir"]),
        "decoder_path": str(vae_info["decoder_path"]),
        "obs_shape": list(vae_info["obs_shape"]),
        "action_dim": vae_info["action_dim"],
        "z_dim": vae_info["z_dim"],
        "hidden_size": vae_info["hidden_size"],
    })

    device = torch.device(f"cuda:{cfg.env.gpu_id}" if torch.cuda.is_available() else "cpu")
    env = make_gamma_vec_env(cfg, use_cpu_env=True)
    obs_shape, action_dim = tuple(env.observation_space.shape), int(env.action_space.n)
    obs_shape = tuple(int(dim) for dim in obs_shape)
    action_dim = int(action_dim)
    if obs_shape != vae_info["obs_shape"]:
        raise RuntimeError(f"Env obs_shape {obs_shape} does not match VAE obs_shape {vae_info['obs_shape']}")
    if action_dim != vae_info["action_dim"]:
        raise RuntimeError(f"Env action_dim {action_dim} does not match VAE action_dim {vae_info['action_dim']}")

    actor = PlainActor(obs_shape=obs_shape, action_dim=action_dim).to(device)
    critic = CentralCritic(obs_shape=obs_shape, num_players=cfg.env.num_players).to(device)
    vae_partner = VAEPartner(
        decoder_path=vae_info["decoder_path"],
        obs_shape=obs_shape,
        action_dim=action_dim,
        z_dim=vae_info["z_dim"],
        hidden_size=vae_info["hidden_size"],
        generated_agent_indices=cfg.train.resolved_generated_agent_indices(cfg.env),
        n_envs=cfg.env.n_envs,
        device=device,
        embed_dim=vae_info["hidden_size"],
    )
    runner = GammaRunner(
        cfg=cfg,
        env=env,
        ego_actor=actor,
        critic=critic,
        vae_partner=vae_partner,
        device=device,
    )
    ppo = TargetAgentPPO(
        actor=actor,
        critic=critic,
        ppo_cfg=cfg.ppo,
        target_agent_idx=cfg.train.ego_agent_idx,
        device=device,
    )

    print("[gamma train config]\n" + pformat(cfg.to_dict()))
    print(f"[gamma train] run_dir={run_dir}")
    print(f"[gamma train] vae_model_dir={vae_info['model_dir']}")
    sys.stdout.flush()

    global_steps = 0
    global_updates = 0
    updates_total = cfg.train.updates_total(cfg.env, cfg.ppo)

    try:
        while global_updates < updates_total:
            rollout_buf, rollout_stats = runner.collect_rollout()
            last_obs_epwhc = runner.stack_obs(runner.curr_obs_list)
            last_v = critic([last_obs_epwhc[:, i, ...] for i in range(cfg.env.num_players)]).squeeze(-1)
            rollout_buf.compute_gae(last_values=last_v, gamma=cfg.ppo.gamma, lam=cfg.ppo.gae_lambda)

            ppo_stats = ppo.update(rollout_buf)
            global_updates += 1
            global_steps += cfg.env.n_envs * cfg.ppo.n_steps

            if global_updates % cfg.train.log_every_updates == 0:
                print(
                    build_gamma_update_message(
                        update=global_updates,
                        global_steps=global_steps,
                        rollout_stats=rollout_stats,
                        ppo_stats=ppo_stats,
                    )
                )
                sys.stdout.flush()

            if global_updates % cfg.train.snapshot_every_updates == 0:
                save_actor_snapshot(
                    directory=ckpt_dir,
                    actor=actor,
                    update_tag=f"upd{global_updates:04d}",
                )

            save_gamma_checkpoint(
                path=ckpt_dir / "latest_resume.pt",
                cfg_dict=cfg.to_dict(),
                actor=actor,
                critic=critic,
                opt_actor=ppo.opt_actor,
                opt_critic=ppo.opt_critic,
                global_steps=global_steps,
                global_updates=global_updates,
                vae_model_dir=vae_info["model_dir"],
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
