from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import torch

from ctde.core.learner import Learner
from ctde.core.nets import Networks, build_default_networks
from ctde.influence.interact_seq_trainer import InteractSeqTrainer

from ..config import Config


@dataclass
class TeamProgress:
    env_steps_completed: int = 0
    chunks_completed: int = 0
    updates_completed: int = 0
    cycles_completed: int = 0


@dataclass
class TeamBundle:
    team_id: int
    nets: Networks
    learner: Learner
    iscs_trainer: InteractSeqTrainer | None
    obs_shape: Tuple[int, int, int]
    action_dim: int
    num_players: int
    device: torch.device
    progress: TeamProgress = field(default_factory=TeamProgress)

    def state_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "team_id": self.team_id,
            "obs_shape": tuple(self.obs_shape),
            "action_dim": int(self.action_dim),
            "num_players": int(self.num_players),
            "progress": {
                "env_steps_completed": int(self.progress.env_steps_completed),
                "chunks_completed": int(self.progress.chunks_completed),
                "updates_completed": int(self.progress.updates_completed),
                "cycles_completed": int(self.progress.cycles_completed),
            },
            "actors": [actor.state_dict() for actor in self.nets.actors],
            "critic": self.nets.critic.state_dict(),
            "opt_actors": [opt.state_dict() for opt in self.learner.opt_actors],
            "opt_critic": self.learner.opt_critic.state_dict(),
        }

        if self.iscs_trainer is not None:
            payload["iscs_trainer"] = _interact_seq_state_dict(self.iscs_trainer)
        else:
            payload["iscs_trainer"] = None

        return payload

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        assert int(state["team_id"]) == self.team_id, (
            f"checkpoint team_id={state['team_id']} does not match bundle team_id={self.team_id}"
        )
        assert tuple(state["obs_shape"]) == tuple(self.obs_shape), (
            f"checkpoint obs_shape={state['obs_shape']} != bundle obs_shape={self.obs_shape}"
        )
        assert int(state["action_dim"]) == self.action_dim, (
            f"checkpoint action_dim={state['action_dim']} != bundle action_dim={self.action_dim}"
        )
        assert int(state["num_players"]) == self.num_players, (
            f"checkpoint num_players={state['num_players']} != bundle num_players={self.num_players}"
        )

        actor_states = state["actors"]
        assert len(actor_states) == self.num_players, "actor state count mismatch"
        for actor, actor_state in zip(self.nets.actors, actor_states):
            actor.load_state_dict(actor_state, strict=True)
        self.nets.critic.load_state_dict(state["critic"], strict=True)

        opt_actor_states = state["opt_actors"]
        assert len(opt_actor_states) == self.num_players, "actor optimizer state count mismatch"
        for opt, opt_state in zip(self.learner.opt_actors, opt_actor_states):
            opt.load_state_dict(opt_state)
        self.learner.opt_critic.load_state_dict(state["opt_critic"])

        progress_state = state.get("progress", {})
        self.progress.env_steps_completed = int(progress_state.get("env_steps_completed", 0))
        self.progress.chunks_completed = int(progress_state.get("chunks_completed", 0))
        self.progress.updates_completed = int(progress_state.get("updates_completed", 0))
        self.progress.cycles_completed = int(progress_state.get("cycles_completed", 0))

        trainer_state = state.get("iscs_trainer")
        if self.iscs_trainer is None:
            assert trainer_state is None, "checkpoint contains ISCS state but bundle has no ISCS trainer"
        else:
            assert trainer_state is not None, "checkpoint missing ISCS trainer state"
            _load_interact_seq_state_dict(self.iscs_trainer, trainer_state)

    def mark_update(self, steps_per_update: int) -> None:
        self.progress.env_steps_completed += int(steps_per_update)
        self.progress.updates_completed += 1

    def mark_chunk_complete(self, cycles_completed: int | None = None) -> None:
        self.progress.chunks_completed += 1
        if cycles_completed is not None:
            self.progress.cycles_completed = int(cycles_completed)


def build_team_bundle(
    *,
    team_id: int,
    cfg: Config,
    obs_shape: Tuple[int, int, int],
    action_dim: int,
    device: torch.device | str,
    embed_dim: int = 256,
) -> TeamBundle:
    device_t = torch.device(device)

    nets = build_default_networks(
        obs_shape=obs_shape,
        action_dim=action_dim,
        num_players=cfg.env.num_players,
        embed_dim=embed_dim,
        device=device_t,
    )
    learner = Learner(
        nets=nets,
        ppo=cfg.ppo,
        obs_shape=obs_shape,
        num_players=cfg.env.num_players,
        device=device_t,
    )

    iscs_trainer = None
    if cfg.iscs.use_interact_seq:
        iscs_trainer = InteractSeqTrainer(
            num_players=cfg.env.num_players,
            num_actions=action_dim,
            device=device_t,
            lr=cfg.iscs.posterior_lr,
            weight_decay=0.0,
            max_grad_norm=cfg.iscs.posterior_max_grad_norm,
            label_smoothing=cfg.iscs.posterior_label_smoothing,
            event_num_classes=2,
            event_class_index=1,
        )

    return TeamBundle(
        team_id=team_id,
        nets=nets,
        learner=learner,
        iscs_trainer=iscs_trainer,
        obs_shape=tuple(obs_shape),
        action_dim=int(action_dim),
        num_players=cfg.env.num_players,
        device=device_t,
    )


def _interact_seq_state_dict(trainer: InteractSeqTrainer) -> Dict[str, Any]:
    return {
        "num_players": int(trainer.num_players),
        "num_actions": int(trainer.num_actions),
        "event_num_classes": int(trainer.event_num_classes),
        "event_class_index": int(trainer.event_class_index),
        "influence": [
            [net.state_dict() for net in row]
            for row in trainer.influence
        ],
        "baseline": [net.state_dict() for net in trainer.baseline],
        "optimizer": trainer.opt.state_dict(),
    }


def _load_interact_seq_state_dict(trainer: InteractSeqTrainer, state: Dict[str, Any]) -> None:
    assert int(state["num_players"]) == trainer.num_players, "ISCS num_players mismatch"
    assert int(state["num_actions"]) == trainer.num_actions, "ISCS num_actions mismatch"
    assert int(state["event_num_classes"]) == trainer.event_num_classes, (
        "ISCS event_num_classes mismatch"
    )
    assert int(state["event_class_index"]) == trainer.event_class_index, (
        "ISCS event_class_index mismatch"
    )

    influence_state = state["influence"]
    assert len(influence_state) == trainer.num_players, "ISCS influence row count mismatch"
    for row, row_state in zip(trainer.influence, influence_state):
        assert len(row_state) == trainer.num_players, "ISCS influence column count mismatch"
        for net, net_state in zip(row, row_state):
            net.load_state_dict(net_state, strict=True)

    baseline_state = state["baseline"]
    assert len(baseline_state) == trainer.num_players, "ISCS baseline count mismatch"
    for net, net_state in zip(trainer.baseline, baseline_state):
        net.load_state_dict(net_state, strict=True)

    trainer.opt.load_state_dict(state["optimizer"])
