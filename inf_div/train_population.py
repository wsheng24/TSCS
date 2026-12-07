from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from pprint import pformat

import torch
from torch.utils.tensorboard import SummaryWriter

from ctde.core.utils import AverageMeter, set_seed, write_json

from .config import DEFAULT_LAYOUT, DEFAULT_RUN_PREFIX, Config, ISCSConfig, MEPConfig, make_default_config
from .core.checkpointing import save_actor_snapshot, save_population_checkpoint
from .core.logging import build_update_message, write_team_progress_scalars, write_update_scalars
from .core.population_manager import PopulationManager
from .core.population_runner import PopulationRunner
from .core.team_bundle import build_team_bundle
from .envs.make_env import make_vec_env, resolve_num_players, spaces_summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ISCS + MEP live-population training")
    p.add_argument("--layout", default=DEFAULT_LAYOUT, help="Layout name in the overcooked_ai_py layouts folder.")
    p.add_argument("--num-players", type=int, default=None, help="Default: the layout's player count. If given, it must match.")
    p.add_argument("--run-prefix", default=DEFAULT_RUN_PREFIX, help="Prefix of the run folder name.")
    p.add_argument("--lambda-inf", type=float, default=ISCSConfig.lambda_iscs, help="Influence reward weight; 0 turns it off.")
    p.add_argument("--lambda-div", type=float, default=MEPConfig.lambda_mep, help="Diversity (MEP) reward weight; 0 turns it off.")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--gpu-id", type=int, default=None)
    p.add_argument("--population-size", type=int, default=None)
    p.add_argument("--steps-per-team", type=int, default=None)
    p.add_argument("--chunk-steps-per-team", type=int, default=None)
    p.add_argument("--ckpt-every-chunks", type=int, default=None)
    p.add_argument("--log-every-updates", type=int, default=None)
    p.add_argument("--deterministic", action="store_true", help="Use deterministic CuDNN for reproducibility")
    return p.parse_args()


def _override_train_cfg(
    cfg: Config,
    *,
    ckpt_every_chunks: int | None,
    log_every_updates: int | None,
) -> Config:
    if ckpt_every_chunks is None and log_every_updates is None:
        return cfg

    train = cfg.train.__class__(
        seed=cfg.train.seed,
        run_root=cfg.train.run_root,
        run_prefix=cfg.train.run_prefix,
        log_every_updates=(
            cfg.train.log_every_updates if log_every_updates is None else log_every_updates
        ),
        ckpt_every_chunks=(
            cfg.train.ckpt_every_chunks if ckpt_every_chunks is None else ckpt_every_chunks
        ),
    )
    cfg = Config(
        env=cfg.env,
        ppo=cfg.ppo,
        iscs=cfg.iscs,
        mep=cfg.mep,
        population=cfg.population,
        train=train,
    )
    cfg.validate()
    return cfg


def main() -> None:
    args = parse_args()
    num_players = resolve_num_players(args.layout, args.num_players)

    cfg = make_default_config(
        seed=args.seed,
        gpu_id=args.gpu_id,
        layout=args.layout,
        num_players=num_players,
        run_prefix=args.run_prefix,
        population_size=args.population_size,
        steps_per_team=args.steps_per_team,
        chunk_steps_per_team=args.chunk_steps_per_team,
        lambda_iscs=args.lambda_inf,
        lambda_mep=args.lambda_div,
    )
    cfg = _override_train_cfg(
        cfg,
        ckpt_every_chunks=args.ckpt_every_chunks,
        log_every_updates=args.log_every_updates,
    )

    run_dir = Path(cfg.train.run_dir(cfg.env, cfg.population))
    ckpt_dir = run_dir / "checkpoints"
    log_dir = run_dir / "logs"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=str(log_dir))
    write_json(run_dir / "config_snapshot.json", cfg.to_dict())

    print("[config]\n" + pformat(cfg.to_dict()))
    sys.stdout.flush()

    if args.deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    set_seed(cfg.train.seed)

    device = torch.device(f"cuda:{cfg.env.gpu_id}" if torch.cuda.is_available() else "cpu")

    env = make_vec_env(cfg)
    obs_shape, action_n = spaces_summary(env)

    teams = [
        build_team_bundle(
            team_id=team_id,
            cfg=cfg,
            obs_shape=obs_shape,
            action_dim=action_n,
            device=device,
        )
        for team_id in range(cfg.population.population_size)
    ]
    manager = PopulationManager(cfg=cfg, teams=teams)
    runner = PopulationRunner(cfg=cfg, env=env, device=device)

    updates_per_chunk = cfg.train.updates_per_chunk(cfg.env, cfg.ppo, cfg.population)
    steps_per_update = cfg.env.n_envs * cfg.ppo.n_steps
    total_chunks = cfg.population.population_size * cfg.population.cycles_total()

    collect_time_meter = AverageMeter()
    update_time_meter = AverageMeter()

    print(
        f"[init] run_dir={run_dir} | device={device} | pop={cfg.population.population_size} "
        f"| steps_per_team={cfg.population.steps_per_team} | chunk_steps={cfg.population.chunk_steps_per_team} "
        f"| updates_per_chunk={updates_per_chunk} | total_chunks={total_chunks} | obs_shape={obs_shape} | action_n={action_n}"
    )
    sys.stdout.flush()

    global_steps = 0
    global_updates = 0
    t0 = time.time()

    while not manager.training_complete():
        active_team = manager.active_team()
        runner.reset_env()
        chunk_number = manager.total_chunks_completed + 1
        cycle_display = manager.current_cycle + 1

        print(
            f"[chunk {chunk_number}/{total_chunks}] active_team={active_team.team_id} "
            f"cycle={cycle_display}/{manager.cycles_total}"
        )
        sys.stdout.flush()

        for _ in range(updates_per_chunk):
            t_collect0 = time.time()
            ro_stats = runner.collect_rollout(
                active_team=active_team,
                live_teams=manager.live_teams(),
                enable_mep=(manager.current_cycle >= 1 and cfg.mep.lambda_mep > 0),
            )
            collect_time_meter.update(time.time() - t_collect0)

            t_update0 = time.time()
            le_stats = runner.learn(active_team=active_team, freeze_actors=False)
            update_time_meter.update(time.time() - t_update0)

            manager.mark_active_team_update(steps_per_update)
            global_steps += steps_per_update
            global_updates += 1

            if global_updates % cfg.train.log_every_updates == 0:
                msg = build_update_message(
                    global_updates=global_updates,
                    global_steps=global_steps,
                    active_team=active_team,
                    manager=manager,
                    rollout=ro_stats,
                    learner=le_stats,
                    collect_s=collect_time_meter.val,
                    update_s=update_time_meter.val,
                    steps_per_update=steps_per_update,
                )
                print(msg)
                sys.stdout.flush()

                save_actor_snapshot(
                    directory=ckpt_dir,
                    team=active_team,
                    update_tag=f"upd{global_updates:04d}",
                )

                write_update_scalars(
                    writer=writer,
                    global_steps=global_steps,
                    active_team=active_team,
                    manager=manager,
                    rollout=ro_stats,
                    learner=le_stats,
                    collect_s=collect_time_meter.val,
                    update_s=update_time_meter.val,
                    steps_per_update=steps_per_update,
                )

        rotated = manager.rotate_if_needed()
        if not rotated and not manager.training_complete():
            raise RuntimeError("chunk finished without scheduler rotation")

        write_team_progress_scalars(
            writer=writer,
            manager=manager,
            global_steps=global_steps,
        )

        if manager.total_chunks_completed % cfg.train.ckpt_every_chunks == 0 or manager.training_complete():
            ckpt_path = ckpt_dir / "latest_resume.pt"
            save_population_checkpoint(
                path=ckpt_path,
                cfg=cfg,
                manager=manager,
                global_steps=global_steps,
                global_updates=global_updates,
            )

    elapsed = time.time() - t0
    writer.close()

    print(
        f"[done] global_steps={global_steps} global_updates={global_updates} elapsed={elapsed:.1f}s "
        f"avg_collect={collect_time_meter.avg:.3f}s avg_update={update_time_meter.avg:.3f}s"
    )
    sys.stdout.flush()


if __name__ == "__main__":
    main()
