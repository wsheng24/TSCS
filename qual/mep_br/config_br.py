from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from inf_div.config import default_pool_root
from qual.config import MEP_RUN_PREFIX


DEFAULT_LAYOUT = "pipeline_three_agents"
DEFAULT_NUM_PLAYERS = 3
DEFAULT_ORIGINAL_DATA_ROOT = default_pool_root(DEFAULT_LAYOUT, MEP_RUN_PREFIX)


@dataclass(frozen=True)
class EnvConfig:
    layout: str = DEFAULT_LAYOUT
    num_players: int = DEFAULT_NUM_PLAYERS
    n_envs: int = 64
    horizon: int = 400
    gpu_id: int = 0

    def validate(self) -> None:
        assert self.n_envs > 0, "n_envs must be positive."
        assert self.num_players >= 2, "Best-response training requires at least two players."
        assert self.horizon > 0, "horizon must be positive."


@dataclass(frozen=True)
class PPOConfig:
    n_steps: int = 1024
    batch_size: int = 1024
    n_epochs: int = 6
    learning_rate: float = 1e-4
    clip_range: float = 0.15
    gae_lambda: float = 0.95
    ent_coef: float = 0.05
    max_grad_norm: float = 0.5
    gamma: float = 0.99
    target_kl: float = 0.025


@dataclass(frozen=True)
class PartnerPoolConfig:
    original_data_root: Path = DEFAULT_ORIGINAL_DATA_ROOT


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 1
    total_steps: int = 30_015_488
    target_agent_idx: int = 0
    run_root: Path = Path("runs")
    log_every_updates: int = 1
    snapshot_every_updates: int = 10

    def run_dir(self, env: EnvConfig) -> Path:
        total_m = self.total_steps // 1_000_000
        return self.run_root / (
            f"mep_br_{env.layout}_"
            f"p{env.num_players}_"
            f"target{self.target_agent_idx}_"
            f"steps{total_m}M_"
            f"seed{self.seed}"
        )

    def updates_total(self, env: EnvConfig, ppo: PPOConfig) -> int:
        denom = env.n_envs * ppo.n_steps
        assert self.total_steps % denom == 0, (
            f"total_steps ({self.total_steps}) should be a multiple of n_envs*n_steps ({denom})."
        )
        return self.total_steps // denom


@dataclass(frozen=True)
class Config:
    env: EnvConfig
    ppo: PPOConfig
    partner_pool: PartnerPoolConfig
    train: TrainConfig

    def validate(self) -> None:
        self.env.validate()
        assert 0 <= self.train.target_agent_idx < self.env.num_players, (
            f"target_agent_idx ({self.train.target_agent_idx}) must be in [0, {self.env.num_players - 1}]"
        )
        assert self.train.log_every_updates > 0, "log_every_updates must be positive."
        assert self.train.snapshot_every_updates > 0, "snapshot_every_updates must be positive."
        _ = self.train.updates_total(self.env, self.ppo)

    def to_dict(self) -> dict:
        return {
            "env": asdict(self.env),
            "ppo": asdict(self.ppo),
            "partner_pool": {
                "original_data_root": str(self.partner_pool.original_data_root),
            },
            "train": {
                **{
                    **asdict(self.train),
                    "run_root": str(self.train.run_root),
                },
                "run_dir": str(self.train.run_dir(self.env)),
                "updates_total": self.train.updates_total(self.env, self.ppo),
            },
        }


def make_default_config(
    *,
    layout: Optional[str] = None,
    num_players: Optional[int] = None,
    seed: Optional[int] = None,
    gpu_id: Optional[int] = None,
    target_agent_idx: Optional[int] = None,
    total_steps: Optional[int] = None,
    original_data_root: Optional[Path] = None,
) -> Config:
    env_layout = DEFAULT_LAYOUT if layout is None else layout
    env = EnvConfig(
        layout=env_layout,
        num_players=DEFAULT_NUM_PLAYERS if num_players is None else num_players,
        gpu_id=EnvConfig.gpu_id if gpu_id is None else gpu_id,
    )
    ppo = PPOConfig()
    default_original = default_pool_root(env_layout, MEP_RUN_PREFIX)
    partner_pool = PartnerPoolConfig(
        original_data_root=default_original if original_data_root is None else original_data_root,
    )
    train = TrainConfig(
        seed=TrainConfig.seed if seed is None else seed,
        total_steps=TrainConfig.total_steps if total_steps is None else total_steps,
        target_agent_idx=TrainConfig.target_agent_idx if target_agent_idx is None else target_agent_idx,
    )
    cfg = Config(env=env, ppo=ppo, partner_pool=partner_pool, train=train)
    cfg.validate()
    return cfg
