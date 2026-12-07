from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional


DEFAULT_LAYOUT = "forced_coordination"
DEFAULT_NUM_PLAYERS = 3
DEFAULT_EGO_AGENT_IDX = 0
DEFAULT_GENERATED_AGENT_INDICES = None
DEFAULT_ORIGINAL_DATA_ROOT = (
    Path("user_study_demo/partner") / DEFAULT_LAYOUT / "experiments/mep/original_data"
)
DEFAULT_GAMMA_EXPERIMENT_ROOT = (
    Path("user_study_demo/partner") / DEFAULT_LAYOUT / "experiments/gamma"
)
DEFAULT_DATASET_PATH = DEFAULT_GAMMA_EXPERIMENT_ROOT / "dataset/dataset.hdf5"


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return value


@dataclass(frozen=True)
class EnvConfig:
    layout: str = DEFAULT_LAYOUT
    num_players: int = DEFAULT_NUM_PLAYERS
    n_envs: int = 64
    horizon: int = 400
    gpu_id: int = 0

    def validate(self) -> None:
        assert self.num_players >= 2, "num_players must be at least 2."
        assert self.n_envs > 0, "n_envs must be positive."
        assert self.horizon > 0, "horizon must be positive."


@dataclass(frozen=True)
class DatasetConfig:
    original_data_root: Path = DEFAULT_ORIGINAL_DATA_ROOT
    dataset_path: Path = DEFAULT_DATASET_PATH
    split_rule: str = "heldout_seed"
    split_seed: int = 0
    test_seed_ids: tuple[int, ...] = (6,)
    train_group_limit: Optional[int] = None
    test_group_limit: Optional[int] = None
    episodes_per_group: Optional[int] = None
    save_dones: bool = True
    save_masks: bool = True
    observation_layout: str = "N,T,P,W,H,C"

    def validate(self) -> None:
        if self.episodes_per_group is not None:
            assert self.episodes_per_group > 0, "episodes_per_group must be positive when set."
        assert self.split_rule in {"heldout_seed", "random_group"}, (
            "split_rule must be one of: heldout_seed, random_group."
        )
        assert self.observation_layout == "N,T,P,W,H,C", (
            "First implementation stores observations as [N, T, P, W, H, C]."
        )
        if self.split_rule == "heldout_seed":
            assert self.test_seed_ids, "heldout_seed split requires at least one test seed."
        if self.train_group_limit is not None:
            assert self.train_group_limit > 0, "train_group_limit must be positive when set."
        if self.test_group_limit is not None:
            assert self.test_group_limit > 0, "test_group_limit must be positive when set."


@dataclass(frozen=True)
class VAEConfig:
    z_dim: int = 16
    hidden_size: int = 256
    chunk_length: int = 100
    epochs: int = 500
    batch_size: int = 64
    eval_batch_size: int = 256
    learning_rate: float = 1e-4
    init_kl_penalty: float = 0.01
    kl_penalty: float = 1.0
    weight_decay: float = 1e-4
    max_grad_norm: float = 0.5
    meaningful_idle_action: int = 4
    run_root: Path = DEFAULT_GAMMA_EXPERIMENT_ROOT / "vae_runs"
    checkpoint_every_epochs: int = 25
    log_every_epochs: int = 1

    def run_dir(self, env: EnvConfig) -> Path:
        return self.run_root / (
            f"gamma_vae_{env.layout}_"
            f"p{env.num_players}_"
            f"z{self.z_dim}_"
            f"chunk{self.chunk_length}"
        )

    def validate(self, env: EnvConfig) -> None:
        assert self.z_dim > 0, "z_dim must be positive."
        assert self.hidden_size > 0, "hidden_size must be positive."
        assert 0 < self.chunk_length <= env.horizon, "chunk_length must be in (0, horizon]."
        assert self.epochs > 0, "epochs must be positive."
        assert self.batch_size > 0, "batch_size must be positive."
        assert self.eval_batch_size > 0, "eval_batch_size must be positive."
        assert self.learning_rate > 0, "learning_rate must be positive."
        assert self.init_kl_penalty >= 0, "init_kl_penalty must be non-negative."
        assert self.kl_penalty >= 0, "kl_penalty must be non-negative."
        assert self.weight_decay >= 0, "weight_decay must be non-negative."
        assert self.checkpoint_every_epochs > 0, "checkpoint_every_epochs must be positive."
        assert self.log_every_epochs > 0, "log_every_epochs must be positive."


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

    def validate(self) -> None:
        assert self.n_steps > 0, "n_steps must be positive."
        assert self.batch_size > 0, "batch_size must be positive."
        assert self.n_epochs > 0, "n_epochs must be positive."
        assert self.learning_rate > 0, "learning_rate must be positive."
        assert self.clip_range > 0, "clip_range must be positive."
        assert 0 < self.gae_lambda <= 1, "gae_lambda must be in (0, 1]."
        assert self.ent_coef >= 0, "ent_coef must be non-negative."
        assert self.max_grad_norm > 0, "max_grad_norm must be positive."
        assert 0 < self.gamma <= 1, "gamma must be in (0, 1]."
        assert self.target_kl > 0, "target_kl must be positive."


@dataclass(frozen=True)
class GammaTrainConfig:
    seed: int = 0
    total_steps: int = 30_015_488
    ego_agent_idx: int = DEFAULT_EGO_AGENT_IDX
    generated_agent_indices: Optional[tuple[int, ...]] = DEFAULT_GENERATED_AGENT_INDICES
    vae_model_dir: Optional[Path] = None
    run_root: Path = DEFAULT_GAMMA_EXPERIMENT_ROOT / "training_runs"
    log_every_updates: int = 1
    snapshot_every_updates: int = 10

    def run_dir(self, env: EnvConfig) -> Path:
        total_m = self.total_steps // 1_000_000
        generated = "".join(str(idx) for idx in self.resolved_generated_agent_indices(env))
        return self.run_root / (
            f"gamma_independent_{env.layout}_"
            f"p{env.num_players}_"
            f"ego{self.ego_agent_idx}_"
            f"gen{generated}_"
            f"steps{total_m}M_"
            f"seed{self.seed}"
        )

    @property
    def target_agent_idx(self) -> int:
        return self.ego_agent_idx

    def resolved_generated_agent_indices(self, env: EnvConfig) -> tuple[int, ...]:
        if self.generated_agent_indices is not None:
            return tuple(int(idx) for idx in self.generated_agent_indices)
        return tuple(idx for idx in range(env.num_players) if idx != self.ego_agent_idx)

    def updates_total(self, env: EnvConfig, ppo: PPOConfig) -> int:
        denom = env.n_envs * ppo.n_steps
        assert self.total_steps % denom == 0, (
            f"total_steps ({self.total_steps}) should be a multiple of n_envs*n_steps ({denom})."
        )
        return self.total_steps // denom

    def validate(self, env: EnvConfig, ppo: PPOConfig) -> None:
        all_indices = set(range(env.num_players))
        assert 0 <= self.ego_agent_idx < env.num_players, (
            f"ego_agent_idx ({self.ego_agent_idx}) must be in [0, {env.num_players - 1}]."
        )
        generated_indices = self.resolved_generated_agent_indices(env)
        generated = set(generated_indices)
        assert generated == all_indices - {self.ego_agent_idx}, (
            "GAMMA expects generated_agent_indices to be all non-ego agents."
        )
        assert len(generated_indices) == len(generated), (
            "generated_agent_indices must not contain duplicates."
        )
        assert self.log_every_updates > 0, "log_every_updates must be positive."
        assert self.snapshot_every_updates > 0, "snapshot_every_updates must be positive."
        _ = self.updates_total(env, ppo)


@dataclass(frozen=True)
class Config:
    env: EnvConfig
    dataset: DatasetConfig
    vae: VAEConfig
    ppo: PPOConfig
    train: GammaTrainConfig

    def validate(self) -> None:
        self.env.validate()
        self.dataset.validate()
        self.vae.validate(self.env)
        self.ppo.validate()
        self.train.validate(self.env, self.ppo)

    def to_dict(self) -> dict[str, Any]:
        return {
            "env": _jsonable(asdict(self.env)),
            "dataset": _jsonable(asdict(self.dataset)),
            "vae": {
                **_jsonable(asdict(self.vae)),
                "run_dir": str(self.vae.run_dir(self.env)),
            },
            "ppo": _jsonable(asdict(self.ppo)),
            "train": {
                **_jsonable(asdict(self.train)),
                "resolved_generated_agent_indices": list(
                    self.train.resolved_generated_agent_indices(self.env)
                ),
                "run_dir": str(self.train.run_dir(self.env)),
                "updates_total": self.train.updates_total(self.env, self.ppo),
            },
        }


def make_default_config(
    *,
    layout: Optional[str] = None,
    num_players: Optional[int] = None,
    n_envs: Optional[int] = None,
    horizon: Optional[int] = None,
    gpu_id: Optional[int] = None,
    seed: Optional[int] = None,
    original_data_root: Optional[Path] = None,
    dataset_path: Optional[Path] = None,
    split_rule: Optional[str] = None,
    split_seed: Optional[int] = None,
    test_seed_ids: Optional[tuple[int, ...]] = None,
    episodes_per_group: Optional[int] = None,
    ego_agent_idx: Optional[int] = None,
    generated_agent_indices: Optional[tuple[int, ...]] = None,
    total_steps: Optional[int] = None,
    vae_model_dir: Optional[Path] = None,
) -> Config:
    env_layout = DEFAULT_LAYOUT if layout is None else layout
    env = EnvConfig(
        layout=env_layout,
        num_players=DEFAULT_NUM_PLAYERS if num_players is None else num_players,
        n_envs=EnvConfig.n_envs if n_envs is None else n_envs,
        horizon=EnvConfig.horizon if horizon is None else horizon,
        gpu_id=EnvConfig.gpu_id if gpu_id is None else gpu_id,
    )

    default_original = Path("user_study_demo/partner") / env_layout / "experiments/mep/original_data"
    default_gamma_root = Path("user_study_demo/partner") / env_layout / "experiments/gamma"
    default_dataset = default_gamma_root / "dataset/dataset.hdf5"
    dataset = DatasetConfig(
        original_data_root=default_original if original_data_root is None else original_data_root,
        dataset_path=default_dataset if dataset_path is None else dataset_path,
        split_rule=DatasetConfig.split_rule if split_rule is None else split_rule,
        split_seed=DatasetConfig.split_seed if split_seed is None else split_seed,
        test_seed_ids=DatasetConfig.test_seed_ids if test_seed_ids is None else test_seed_ids,
        episodes_per_group=env.n_envs if episodes_per_group is None else episodes_per_group,
    )

    vae = VAEConfig(run_root=default_gamma_root / "vae_runs")
    ppo = PPOConfig()
    train = GammaTrainConfig(
        seed=GammaTrainConfig.seed if seed is None else seed,
        ego_agent_idx=GammaTrainConfig.ego_agent_idx if ego_agent_idx is None else ego_agent_idx,
        generated_agent_indices=generated_agent_indices,
        total_steps=GammaTrainConfig.total_steps if total_steps is None else total_steps,
        vae_model_dir=vae_model_dir,
        run_root=default_gamma_root / "training_runs",
    )

    cfg = Config(env=env, dataset=dataset, vae=vae, ppo=ppo, train=train)
    cfg.validate()
    return cfg
