from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .team_bundle import TeamBundle
from ..config import Config


@dataclass
class PopulationManagerState:
    active_team_id: int
    current_cycle: int
    current_chunk_index: int
    total_chunks_completed: int


class PopulationManager:
    """
    Owns the live population of teams and the deterministic round-robin chunk schedule.

    First implementation contract:
    - exactly one active team at a time
    - population is fixed-size and live for the whole run
    - scheduler is deterministic round-robin only
    - chunk rotation happens only when the current team's chunk target is reached
    """

    def __init__(self, *, cfg: Config, teams: List[TeamBundle]) -> None:
        self.cfg = cfg
        self.teams: List[TeamBundle] = list(teams)

        pop_size = self.cfg.population.population_size
        assert len(self.teams) == pop_size, (
            f"expected {pop_size} teams, got {len(self.teams)}"
        )
        team_ids = [team.team_id for team in self.teams]
        assert sorted(team_ids) == list(range(pop_size)), (
            f"team ids must be 0..{pop_size - 1}; got {team_ids}"
        )

        self._team_by_id: Dict[int, TeamBundle] = {team.team_id: team for team in self.teams}
        self._round_robin_order: List[int] = list(range(pop_size))

        self.active_team_id: int = self._round_robin_order[0]
        self.current_cycle: int = 0
        self.current_chunk_index: int = 0
        self.total_chunks_completed: int = 0

        self._chunk_target_steps = self.cfg.population.chunk_steps_per_team
        self._steps_per_team_target = self.cfg.population.steps_per_team
        self._cycles_total = self.cfg.population.cycles_total()

    @property
    def population_size(self) -> int:
        return len(self.teams)

    @property
    def round_robin_order(self) -> List[int]:
        return list(self._round_robin_order)

    @property
    def cycles_total(self) -> int:
        return self._cycles_total

    @property
    def chunk_target_steps(self) -> int:
        return self._chunk_target_steps

    @property
    def steps_per_team_target(self) -> int:
        return self._steps_per_team_target

    def active_team(self) -> TeamBundle:
        return self._team_by_id[self.active_team_id]

    def frozen_teams(self) -> List[TeamBundle]:
        return [team for team in self.teams if team.team_id != self.active_team_id]

    def live_teams(self) -> List[TeamBundle]:
        return list(self.teams)

    def team(self, team_id: int) -> TeamBundle:
        return self._team_by_id[team_id]

    def team_steps_completed(self, team_id: int) -> int:
        return self.team(team_id).progress.env_steps_completed

    def chunk_steps_completed_for_active_team(self) -> int:
        team = self.active_team()
        return team.progress.env_steps_completed % self._chunk_target_steps

    def chunk_steps_remaining_for_active_team(self) -> int:
        completed = self.chunk_steps_completed_for_active_team()
        remaining = self._chunk_target_steps - completed
        if remaining == 0:
            return 0
        return remaining

    def team_is_finished(self, team_id: int) -> bool:
        return self.team_steps_completed(team_id) >= self._steps_per_team_target

    def all_teams_finished(self) -> bool:
        return all(self.team_is_finished(team.team_id) for team in self.teams)

    def training_complete(self) -> bool:
        return self.all_teams_finished()

    def mark_active_team_update(self, steps_per_update: int) -> None:
        assert steps_per_update > 0, "steps_per_update must be positive"
        team = self.active_team()
        next_steps = team.progress.env_steps_completed + steps_per_update
        assert next_steps <= self._steps_per_team_target, (
            f"team {team.team_id} would exceed target steps: {next_steps} > {self._steps_per_team_target}"
        )

        current_chunk_completed = self.chunk_steps_completed_for_active_team()
        next_chunk_completed = current_chunk_completed + steps_per_update
        assert next_chunk_completed <= self._chunk_target_steps, (
            "active team update would cross the current chunk boundary; "
            f"chunk progress {current_chunk_completed} + {steps_per_update} > {self._chunk_target_steps}"
        )

        team.mark_update(steps_per_update)

    def active_team_completed_chunk(self) -> bool:
        team = self.active_team()
        steps = team.progress.env_steps_completed
        return steps > 0 and (steps % self._chunk_target_steps == 0)

    def rotate_if_needed(self) -> bool:
        if not self.active_team_completed_chunk():
            return False

        active = self.active_team()
        chunks_completed = active.progress.env_steps_completed // self._chunk_target_steps
        active.mark_chunk_complete(cycles_completed=chunks_completed // self.population_size)

        self.total_chunks_completed += 1

        next_chunk_index = self.current_chunk_index + 1
        if next_chunk_index >= self.population_size:
            self.current_chunk_index = 0
            self.current_cycle += 1
        else:
            self.current_chunk_index = next_chunk_index

        if not self.training_complete():
            self.active_team_id = self._round_robin_order[self.current_chunk_index]

        return True

    def expected_active_team_id(self) -> int:
        return self._round_robin_order[self.current_chunk_index]

    def scheduler_state(self) -> PopulationManagerState:
        return PopulationManagerState(
            active_team_id=self.active_team_id,
            current_cycle=self.current_cycle,
            current_chunk_index=self.current_chunk_index,
            total_chunks_completed=self.total_chunks_completed,
        )

    def state_dict(self) -> dict:
        return {
            "population_size": self.population_size,
            "round_robin_order": list(self._round_robin_order),
            "active_team_id": self.active_team_id,
            "current_cycle": self.current_cycle,
            "current_chunk_index": self.current_chunk_index,
            "total_chunks_completed": self.total_chunks_completed,
            "team_steps_completed": {
                team.team_id: team.progress.env_steps_completed for team in self.teams
            },
            "team_chunks_completed": {
                team.team_id: team.progress.chunks_completed for team in self.teams
            },
            "team_updates_completed": {
                team.team_id: team.progress.updates_completed for team in self.teams
            },
            "team_cycles_completed": {
                team.team_id: team.progress.cycles_completed for team in self.teams
            },
        }

    def load_state_dict(self, state: dict) -> None:
        assert int(state["population_size"]) == self.population_size, "population size mismatch"

        rr = [int(v) for v in state["round_robin_order"]]
        assert rr == self._round_robin_order, (
            f"round robin order mismatch: checkpoint={rr}, expected={self._round_robin_order}"
        )

        self.active_team_id = int(state["active_team_id"])
        self.current_cycle = int(state["current_cycle"])
        self.current_chunk_index = int(state["current_chunk_index"])
        self.total_chunks_completed = int(state["total_chunks_completed"])

        team_steps = state.get("team_steps_completed", {})
        team_chunks = state.get("team_chunks_completed", {})
        team_updates = state.get("team_updates_completed", {})
        team_cycles = state.get("team_cycles_completed", {})

        for team in self.teams:
            tid = team.team_id
            if tid in team_steps:
                team.progress.env_steps_completed = int(team_steps[tid])
            elif str(tid) in team_steps:
                team.progress.env_steps_completed = int(team_steps[str(tid)])

            if tid in team_chunks:
                team.progress.chunks_completed = int(team_chunks[tid])
            elif str(tid) in team_chunks:
                team.progress.chunks_completed = int(team_chunks[str(tid)])

            if tid in team_updates:
                team.progress.updates_completed = int(team_updates[tid])
            elif str(tid) in team_updates:
                team.progress.updates_completed = int(team_updates[str(tid)])

            if tid in team_cycles:
                team.progress.cycles_completed = int(team_cycles[tid])
            elif str(tid) in team_cycles:
                team.progress.cycles_completed = int(team_cycles[str(tid)])

        assert self.expected_active_team_id() == self.active_team_id, (
            f"active_team_id={self.active_team_id} does not match scheduler position "
            f"for chunk index {self.current_chunk_index}"
        )

    def progress_summary(self) -> dict:
        return {
            "active_team_id": self.active_team_id,
            "current_cycle": self.current_cycle,
            "cycles_total": self._cycles_total,
            "current_chunk_index": self.current_chunk_index,
            "total_chunks_completed": self.total_chunks_completed,
            "chunk_target_steps": self._chunk_target_steps,
            "steps_per_team_target": self._steps_per_team_target,
            "team_steps_completed": {
                team.team_id: team.progress.env_steps_completed for team in self.teams
            },
            "team_chunks_completed": {
                team.team_id: team.progress.chunks_completed for team in self.teams
            },
        }
