from __future__ import annotations

from pathlib import Path, PosixPath, WindowsPath

import numpy as np
import torch

from qual.config import make_default_config
from qual.core.history import HistorySchema, build_window_batch
from qual.core.latent_policy import LatentConditionedActor
from qual.core.transformer_runtime import FrozenTransformerBundle, load_frozen_transformer_bundle


class TeamAdaptationActorPolicy:
    """
    Thin wrapper exposing a predict(obs, deterministic=False) API over a
    LatentConditionedActor snapshot, while keeping the transformer-based latent
    computation and history bookkeeping internal to the wrapper.
    """

    def __init__(
        self,
        model: LatentConditionedActor,
        *,
        transformer: FrozenTransformerBundle,
        obs_shape: tuple[int, int, int],
        num_actions: int,
        target_agent_idx: int,
        num_players: int,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model
        self.model.eval()
        self.transformer = transformer
        self.device = torch.device(device)
        self.target_agent_idx = int(target_agent_idx)
        self.num_players = int(num_players)
        self.latent_dim = int(transformer.model.head.in_features)
        self.schema = HistorySchema(
            selected_agents=tuple(transformer.selected_agents),
            feature_names=tuple(transformer.feature_names),
            max_seq_len=transformer.max_seq_len,
        )
        self.observation_space = type("S", (), {"shape": obs_shape})
        self.action_space = type("D", (), {"n": num_actions})

        self._feature_history: dict[str, list[np.ndarray]] = {
            name: [] for name in ("x", "y", "facing", "held", "action")
        }
        self._episode_ids: list[np.ndarray] = []
        self._current_episode_id = 0
        self._last_latent = torch.zeros((1, self.latent_dim), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def predict(self, obs, deterministic: bool = False):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)  # (1, W, H, C)
        latent = self._compute_current_latent()
        self._last_latent = latent.detach().clone()
        a, _ = self.model.act(x, latent, deterministic=deterministic)
        return int(a[0].item()), None

    def record_step(self, *, env, joint_action_indices) -> None:
        action_vec = np.asarray(joint_action_indices, dtype=np.int16).reshape(-1)
        if action_vec.shape[0] != self.num_players:
            raise ValueError(
                f"joint_action_indices must have length {self.num_players}, got {action_vec.shape[0]}"
            )

        x, y, facing, held = self._decode_state(env)
        feature_step = {
            "x": x,
            "y": y,
            "facing": facing,
            "held": held,
            "action": action_vec,
        }
        for name, arr in feature_step.items():
            self._feature_history[name].append(np.asarray(arr, dtype=np.int16).reshape(1, self.num_players))
        self._episode_ids.append(np.asarray([[self._current_episode_id]], dtype=np.int64))

    def reset(self):
        self._feature_history = {name: [] for name in ("x", "y", "facing", "held", "action")}
        self._episode_ids = []
        self._current_episode_id = 0
        self._last_latent = torch.zeros((1, self.latent_dim), dtype=torch.float32, device=self.device)

    def mark_done(self):
        self._current_episode_id += 1
        self._last_latent = torch.zeros((1, self.latent_dim), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def last_latent(self) -> np.ndarray:
        return self._last_latent[0].detach().cpu().numpy().astype(np.float32, copy=True)

    @torch.no_grad()
    def _compute_current_latent(self) -> torch.Tensor:
        if not self._episode_ids:
            return torch.zeros((1, self.latent_dim), dtype=torch.float32, device=self.device)

        feature_traces = {
            name: np.stack(history, axis=0) for name, history in self._feature_history.items() if history
        }
        episode_ids = np.stack(self._episode_ids, axis=0).reshape(-1, 1)
        t_last = episode_ids.shape[0] - 1

        if int(episode_ids[t_last, 0]) != self._current_episode_id:
            return torch.zeros((1, self.latent_dim), dtype=torch.float32, device=self.device)

        batch = build_window_batch(
            feature_traces,
            episode_ids,
            schema=self.schema,
            positions=[(t_last, 0)],
            device=self.device,
        )
        _, embedding, _, _ = self.transformer.infer(batch.X, batch.mask)
        return embedding

    def _decode_state(self, env) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        try:
            env.get_obs()
        except Exception:
            pass

        sc = getattr(env, "static_scattered_observations", None)
        if sc is None:
            raise RuntimeError("static_scattered_observations is missing from environment")

        sc_np = sc.detach().cpu().numpy()
        width = int(env.width)
        height = int(env.height)
        num_players = int(env.num_players)
        cells = width * height
        feature_dim = sc_np.shape[2]
        orient_base = num_players
        shift = 5 * num_players
        env_slice = sc_np[:, 0, :]

        xs = np.zeros((num_players,), dtype=np.int16)
        ys = np.zeros((num_players,), dtype=np.int16)
        facings = np.zeros((num_players,), dtype=np.int16)
        held = np.zeros((num_players,), dtype=np.int16)

        for agent_idx in range(num_players):
            block = env_slice[agent_idx * cells:(agent_idx + 1) * cells, :]
            presence = block[:, 0]
            cid = int(np.argmax(presence)) if np.any(presence != 0) else 0
            xs[agent_idx] = cid % width
            ys[agent_idx] = cid // width

            if orient_base + 3 < feature_dim:
                facings[agent_idx] = int(np.argmax(block[cid, orient_base:orient_base + 4]))

            held_id = 0
            if shift + 14 < feature_dim:
                soup_flag = int(block[cid, shift + 11]) if feature_dim > shift + 11 else 0
                dish_flag = int(block[cid, shift + 12]) if feature_dim > shift + 12 else 0
                onion_flag = int(block[cid, shift + 13]) if feature_dim > shift + 13 else 0
                tomato_flag = int(block[cid, shift + 14]) if feature_dim > shift + 14 else 0
                if soup_flag > 0:
                    held_id = 4
                elif dish_flag > 0:
                    held_id = 3
                elif onion_flag > 0:
                    held_id = 1
                elif tomato_flag > 0:
                    held_id = 2
            held[agent_idx] = held_id

        return xs, ys, facings, held


def _infer_latent_dim(state: dict[str, torch.Tensor]) -> int:
    try:
        return int(state["latent_adapter.0.weight"].shape[1])
    except KeyError as exc:
        raise KeyError("Could not infer latent_dim from checkpoint; missing latent_adapter.0.weight") from exc


def load_team_adaptation_actor_policy(
    path: str | bytes | "os.PathLike[str]",
    *,
    obs_shape: tuple[int, int, int],
    num_actions: int,
    layout: str,
    num_players: int,
    target_agent_idx: int,
    latent_dim: int | None = None,
    transformer_run_name: str | None = None,
    training_runs_root: str | Path | None = None,
    evaluation_summary_path: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> TeamAdaptationActorPolicy:
    """
    Load a LatentConditionedActor snapshot together with the frozen transformer
    needed to compute c_t online during play.
    """
    torch.serialization.add_safe_globals([WindowsPath, PosixPath])
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")

    cfg = make_default_config(
        layout=layout,
        num_players=num_players,
        target_agent_idx=target_agent_idx,
        training_runs_root=(None if training_runs_root is None else Path(training_runs_root)),
        transformer_run_name=transformer_run_name,
        evaluation_summary_path=(None if evaluation_summary_path is None else Path(evaluation_summary_path)),
    )
    inferred_latent_dim = _infer_latent_dim(state) if latent_dim is None else int(latent_dim)
    transformer = load_frozen_transformer_bundle(
        training_runs_root=cfg.transformer.training_runs_root,
        run_name=cfg.transformer.run_name,
        checkpoint_name=cfg.transformer.checkpoint_name,
        evaluation_summary_path=cfg.transformer.evaluation_summary_path,
        device=device,
    )
    if inferred_latent_dim != int(transformer.model.head.in_features):
        raise ValueError(
            "Latent dimension mismatch between actor checkpoint and transformer: "
            f"{inferred_latent_dim} vs {int(transformer.model.head.in_features)}"
        )

    model = LatentConditionedActor(
        obs_shape=obs_shape,
        latent_dim=inferred_latent_dim,
        action_dim=num_actions,
    ).to(device)
    model.load_state_dict(state, strict=True)
    return TeamAdaptationActorPolicy(
        model,
        transformer=transformer,
        obs_shape=obs_shape,
        num_actions=num_actions,
        target_agent_idx=target_agent_idx,
        num_players=num_players,
        device=device,
    )
