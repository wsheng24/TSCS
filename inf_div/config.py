from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


# ---------------------------
# Defaults
# ---------------------------
DEFAULT_LAYOUT = "pipeline_three_agents"
DEFAULT_NUM_PLAYERS = 3
DEFAULT_RUN_PREFIX = "inf_div"


def default_pool_root(layout: str, run_prefix: str = DEFAULT_RUN_PREFIX) -> Path:
    """Return the pool folder runs/<run_prefix>_pool/<layout>."""
    return Path("runs") / f"{run_prefix}_pool" / layout


@dataclass(frozen=True)
class EnvConfig:
    layout: str = DEFAULT_LAYOUT
    num_players: int = DEFAULT_NUM_PLAYERS
    n_envs: int = 64
    horizon: int = 400
    gpu_id: int = 0

    def validate(self) -> None:
        assert self.horizon == 400, (
            "Horizon is fixed at 400."
        )
        assert self.n_envs > 0, "n_envs must be positive."


@dataclass(frozen=True)
class PPOConfig:
    # Keep aligned with the current CTDE defaults unless intentionally changed.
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
class ISCSConfig:
    # Influence reward is on by default.
    use_interact_seq: bool = True
    interact_seq_k: int = 4
    lambda_iscs: float = 5.0
    salient_mode: str = "lookahead"
    tie_moves: str = "random"

    # Per-team ISCS trainer settings.
    posterior_lr: float = 1e-4
    posterior_batch: int = 2048
    posterior_epochs: int = 1
    posterior_max_grad_norm: float = 0.5
    posterior_label_smoothing: float = 0.0

    def validate(self) -> None:
        if self.use_interact_seq:
            assert self.lambda_iscs > 0.0, "lambda_iscs must be > 0 when use_interact_seq=True."
            assert self.interact_seq_k > 0, "interact_seq_k must be > 0 when use_interact_seq=True."
        assert self.salient_mode in ("lookahead", "interact"), "salient_mode must be 'lookahead' or 'interact'."
        assert self.tie_moves in ("random", "any"), "tie_moves must be 'random' or 'any'."


@dataclass(frozen=True)
class MEPConfig:
    lambda_mep: float = 0.01
    mep_epsilon: float = 1e-8
    include_self_in_population_mean: bool = True

    def validate(self) -> None:
        assert self.lambda_mep >= 0.0, "lambda_mep must be >= 0."
        assert self.mep_epsilon > 0.0, "mep_epsilon must be > 0."


@dataclass(frozen=True)
class PopulationConfig:
    population_size: int = 5
    # Exact multiples of (n_envs * n_steps) = 64 * 1024 = 65,536, split into 6 equal chunks.
    steps_per_team: int = 30_277_632
    chunk_steps_per_team: int = 5_046_272
    deterministic_round_robin: bool = True

    def cycles_total(self) -> int:
        assert self.chunk_steps_per_team > 0
        assert self.steps_per_team % self.chunk_steps_per_team == 0
        return self.steps_per_team // self.chunk_steps_per_team

    def total_steps_all_teams(self) -> int:
        return self.population_size * self.steps_per_team

    def validate(self) -> None:
        assert self.population_size > 0, "population_size must be positive."
        assert self.steps_per_team > 0, "steps_per_team must be positive."
        assert self.chunk_steps_per_team > 0, "chunk_steps_per_team must be positive."
        assert self.steps_per_team % self.chunk_steps_per_team == 0, (
            "steps_per_team must be divisible by chunk_steps_per_team."
        )
        assert self.deterministic_round_robin, (
            "First implementation requires deterministic round-robin scheduling."
        )


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 1
    run_root: Path = Path("runs")
    run_prefix: str = DEFAULT_RUN_PREFIX
    log_every_updates: int = 1
    ckpt_every_chunks: int = 1

    def run_dir(self, env: EnvConfig, pop: PopulationConfig) -> Path:
        return self.run_root / (
            f"{self.run_prefix}_{env.layout}_"
            f"pop{pop.population_size}_"
            f"team{pop.steps_per_team // 1_000_000}M_"
            f"chunk{pop.chunk_steps_per_team // 1_000_000}M_"
            f"seed{self.seed}"
        )

    def updates_per_team(self, env: EnvConfig, ppo: PPOConfig, pop: PopulationConfig) -> int:
        denom = env.n_envs * ppo.n_steps
        assert pop.steps_per_team % denom == 0, (
            f"steps_per_team ({pop.steps_per_team}) should be a multiple of n_envs*n_steps ({denom})."
        )
        return pop.steps_per_team // denom

    def updates_per_chunk(self, env: EnvConfig, ppo: PPOConfig, pop: PopulationConfig) -> int:
        denom = env.n_envs * ppo.n_steps
        assert pop.chunk_steps_per_team % denom == 0, (
            "chunk_steps_per_team should be a multiple of n_envs*n_steps "
            f"({denom}); got {pop.chunk_steps_per_team}."
        )
        return pop.chunk_steps_per_team // denom

    def updates_total_all_teams(self, env: EnvConfig, ppo: PPOConfig, pop: PopulationConfig) -> int:
        return self.updates_per_team(env, ppo, pop) * pop.population_size


@dataclass(frozen=True)
class Config:
    env: EnvConfig
    ppo: PPOConfig
    iscs: ISCSConfig
    mep: MEPConfig
    population: PopulationConfig
    train: TrainConfig

    def validate(self) -> None:
        self.env.validate()
        self.iscs.validate()
        self.mep.validate()
        self.population.validate()

        assert self.env.num_players > 0, "num_players must be positive."

        denom = self.env.n_envs * self.ppo.n_steps
        assert self.population.steps_per_team % denom == 0, (
            "steps_per_team must be divisible by n_envs*n_steps for exact round-robin chunk accounting."
        )
        assert self.population.chunk_steps_per_team % denom == 0, (
            "chunk_steps_per_team must be divisible by n_envs*n_steps for exact chunk accounting."
        )

    def to_dict(self) -> dict:
        return {
            "env": asdict(self.env),
            "ppo": asdict(self.ppo),
            "iscs": asdict(self.iscs),
            "mep": asdict(self.mep),
            "population": {
                **asdict(self.population),
                "cycles_total": self.population.cycles_total(),
                "total_steps_all_teams": self.population.total_steps_all_teams(),
            },
            "train": {
                **asdict(self.train),
                "run_dir": str(self.train.run_dir(self.env, self.population)),
                "updates_per_team": self.train.updates_per_team(self.env, self.ppo, self.population),
                "updates_per_chunk": self.train.updates_per_chunk(self.env, self.ppo, self.population),
                "updates_total_all_teams": self.train.updates_total_all_teams(
                    self.env, self.ppo, self.population
                ),
            },
        }


def make_default_config(
    *,
    seed: Optional[int] = None,
    gpu_id: Optional[int] = None,
    layout: Optional[str] = None,
    num_players: Optional[int] = None,
    run_prefix: Optional[str] = None,
    population_size: Optional[int] = None,
    steps_per_team: Optional[int] = None,
    chunk_steps_per_team: Optional[int] = None,
    lambda_iscs: Optional[float] = None,
    lambda_mep: Optional[float] = None,
) -> Config:
    env = EnvConfig(
        layout=EnvConfig.layout if layout is None else layout,
        num_players=EnvConfig.num_players if num_players is None else num_players,
        gpu_id=EnvConfig.gpu_id if gpu_id is None else gpu_id,
    )
    ppo = PPOConfig()
    lambda_iscs = ISCSConfig.lambda_iscs if lambda_iscs is None else lambda_iscs
    iscs = ISCSConfig(use_interact_seq=lambda_iscs != 0.0, lambda_iscs=lambda_iscs)
    mep = MEPConfig(lambda_mep=MEPConfig.lambda_mep if lambda_mep is None else lambda_mep)
    population = PopulationConfig(
        population_size=PopulationConfig.population_size if population_size is None else population_size,
        steps_per_team=PopulationConfig.steps_per_team if steps_per_team is None else steps_per_team,
        chunk_steps_per_team=(
            PopulationConfig.chunk_steps_per_team
            if chunk_steps_per_team is None
            else chunk_steps_per_team
        ),
    )
    train = TrainConfig(
        seed=TrainConfig.seed if seed is None else seed,
        run_prefix=TrainConfig.run_prefix if run_prefix is None else run_prefix,
    )

    cfg = Config(
        env=env,
        ppo=ppo,
        iscs=iscs,
        mep=mep,
        population=population,
        train=train,
    )
    cfg.validate()
    return cfg
