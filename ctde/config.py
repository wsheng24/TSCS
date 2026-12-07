from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


# ---------------------------
# Project-wide fixed choices
# ---------------------------
# Locked for this project unless you explicitly change them:
DEFAULT_LAYOUT = "pipeline"  # DO NOT change without instruction
DEFAULT_NUM_PLAYERS = 3  # 3-agent CTDE, asymmetric streamline passing


# ---------------------------
# Dataclass configs
# ---------------------------
@dataclass(frozen=True)
class EnvConfig:
    layout: str = DEFAULT_LAYOUT
    num_players: int = DEFAULT_NUM_PLAYERS
    n_envs: int = 64
    horizon: int = 400
    gpu_id: int = 0

    # Safety checks to prevent accidental drift
    def validate(self) -> None:
        assert self.layout == DEFAULT_LAYOUT, "Layout must remain 'pipeline' for this project."
        assert self.num_players == DEFAULT_NUM_PLAYERS, "This project assumes exactly 3 agents."
        assert self.horizon == 400, "Horizon is fixed at 400 for the pipeline layout."
        assert self.n_envs > 0, "n_envs must be positive."


@dataclass(frozen=True)
class PPOConfig:
    # PPO hyperparameters aligned with your SP runs (kept identical)
    n_steps: int = 1024
    batch_size: int = 1024
    n_epochs: int = 8
    learning_rate: float = 2e-4
    clip_range: float = 0.15
    gae_lambda: float = 0.95
    ent_coef: float = 0.05
    max_grad_norm: float = 0.5
    gamma: float = 0.99
    target_kl: float = 0.025

    # Derived helpers
    def num_minibatches(self) -> int:
        # Computed later in TrainConfig using n_envs; left here for API symmetry.
        return -1  # placeholder; use TrainConfig.minibatches_per_epoch()


@dataclass(frozen=True)
class TrainConfig:
    total_steps: int = 30015488
    seed: int = 24  # default; you can override via CLI
    run_root: Path = Path("runs")

    def run_dir(self, env: EnvConfig) -> Path:
        # Stable, explicit naming for reproducibility
        return self.run_root / f"SCIC_test_{env.layout}_30M_seed{self.seed}"

    def updates_total(self, env: EnvConfig, ppo: PPOConfig) -> int:
        # total steps divided by samples per update (n_envs * n_steps)
        denom = env.n_envs * ppo.n_steps
        assert self.total_steps % denom == 0, (
            f"total_steps ({self.total_steps}) should be a multiple of n_envs*n_steps ({denom})."
        )
        return self.total_steps // denom

    def minibatches_per_epoch(self, env: EnvConfig, ppo: PPOConfig) -> int:
        # samples per epoch / batch_size
        samples = env.n_envs * ppo.n_steps * env.num_players  # 3 actors generate actions each step
        assert samples % ppo.batch_size == 0, (
            f"(n_envs*n_steps*num_players) must be divisible by batch_size; got {samples} vs {ppo.batch_size}."
        )
        return samples // ppo.batch_size


@dataclass(frozen=True)
class CTDEConfig:
    # --- Behavior Cloning warm start ---
    use_bc_init: bool = False
    bc_path: str = "marl_ctde_empowerment/bc/pipeline_bc_actors.pt"
    bc_freeze_updates: int = 10  # how many PPO updates to freeze actor weights

    # HAPPO
    use_happo: bool = False

    # Annealing coeff
    use_anneal: bool = False

    # Alternatively w/ and w/o empowerment
    use_alternative: bool = False

    # State empowerment (team-level empowerment shaping)
    use_state_emp: bool = False
    state_emp_coef: float = 0.03  # R += state_emp_coef * r_state

    # Joint empowerment shaping (paper's EJ, joint empowerment)
    use_joint: bool = False
    joint_coef: float = 0.03  # R += joint_coef * r_joint

    # transfer empowerment (agent->agent influence)
    use_transfer: bool = False
    transfer_coef: float = 0.02  # R += transfer_coef * r_transfer

    # posterior training knobs (used by Runner for online updates)
    posterior_lr: float = 1e-4
    posterior_batch: int = 2048
    posterior_epochs: int = 1
    posterior_max_grad_norm: float = 0.5
    posterior_label_smoothing: float = 0.0

    # Coverage curiosity shaping (log coverage imbalance)
    use_coverage: bool = False
    coverage_coef: float = 1  # team_reward += coverage_coef * r_cov

    # Influence-based (per-agent) shaping - offline EITI/EDTI
    use_eiti: bool = False  # Information-theoretic influence
    use_edti: bool = False  # Decision-theoretic influence (mutually exclusive with EITI)
    use_interact: bool = False  # INTERACT-lift influence shaping (mutually exclusive with EITI/EDTI)
    influence_coef: float = 10  # R_i += influence_coef * r_i^{EITI/EDTI/INTERACT}

    # Sequence-level INTERACT event shaping (mutually exclusive with other influence branches)
    use_interact_seq: bool = False
    interact_seq_k: int = 4
    interact_seq_coef: float = 5  # R_i += interact_seq_coef * r_i^{Delta p,(K)}
    use_handoff_reward: bool = True
    handoff_reward_coef: float = 0.1
    handoff_reward_k: int = 5

    # SCIC causal influence shaping (mutually exclusive with other influence branches)
    use_scic: bool = False
    scic_coef: float = 1.0
    scic_mc_samples: int = 64
    scic_latent_dim: int = 64
    scic_forward_loss_coef: float = 1.0


@dataclass(frozen=True)
class Config:
    env: EnvConfig
    ppo: PPOConfig
    train: TrainConfig
    ctde: CTDEConfig

    def validate(self) -> None:
        self.env.validate()
        if self.ctde.use_state_emp:
            assert self.ctde.state_emp_coef > 0.0, "state_emp_coef must be > 0 when use_state_emp=True."
        if self.ctde.use_joint:
            assert self.ctde.joint_coef > 0.0, "joint_coef must be > 0 when use_joint=True."
        if self.ctde.use_coverage:
            assert self.ctde.coverage_coef > 0.0, "coverage_coef must be > 0 when use_coverage=True."
        if self.ctde.use_transfer:
            assert self.ctde.transfer_coef > 0.0, "transfer_coef must be > 0 when use_transfer=True."

        influence_modes = [
            self.ctde.use_eiti,
            self.ctde.use_edti,
            self.ctde.use_interact,
            self.ctde.use_interact_seq,
            self.ctde.use_scic,
        ]
        if sum(influence_modes) > 1:
            raise AssertionError(
                "ctde.use_eiti, ctde.use_edti, ctde.use_interact, ctde.use_interact_seq, "
                "and ctde.use_scic are mutually exclusive (at most one can be True)."
            )

        if self.ctde.use_eiti or self.ctde.use_edti or self.ctde.use_interact:
            assert self.ctde.influence_coef > 0.0, (
                "influence_coef must be > 0 when use_eiti=True or use_edti=True or use_interact=True."
            )
        if self.ctde.use_interact_seq:
            assert self.ctde.interact_seq_coef > 0.0 and self.ctde.interact_seq_k > 0, (
                "interact_seq_coef and interact_seq_k must be > 0 when use_interact_seq=True."
            )
        if self.ctde.use_handoff_reward:
            assert self.ctde.handoff_reward_coef > 0.0, (
                "handoff_reward_coef must be > 0 when use_handoff_reward=True."
            )
            assert self.ctde.handoff_reward_k > 0, (
                "handoff_reward_k must be > 0 when use_handoff_reward=True."
            )
        if self.ctde.use_scic:
            assert self.ctde.scic_coef > 0.0, "scic_coef must be > 0 when use_scic=True."

    def to_dict(self) -> dict:
        return {
            "env": asdict(self.env),
            "ppo": asdict(self.ppo),
            "train": {
                **asdict(self.train),
                "run_dir": str(self.train.run_dir(self.env)),
                "updates_total": self.train.updates_total(self.env, self.ppo),
                "minibatches_per_epoch": self.train.minibatches_per_epoch(self.env, self.ppo),
            },
            "ctde": asdict(self.ctde),
        }


# ---------------------------
# Factory
# ---------------------------
def make_default_config(
    *,
    seed: Optional[int] = None,
    total_steps: Optional[int] = None,
    gpu_id: Optional[int] = None,
) -> Config:
    env = EnvConfig(gpu_id=EnvConfig.gpu_id if gpu_id is None else gpu_id)
    ppo = PPOConfig()
    train = TrainConfig(
        seed=TrainConfig.seed if seed is None else seed,
        total_steps=TrainConfig.total_steps if total_steps is None else total_steps,
    )
    ctde = CTDEConfig()

    cfg = Config(env=env, ppo=ppo, train=train, ctde=ctde)
    cfg.validate()
    return cfg
