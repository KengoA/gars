"""OptunaHub ``samplers/gars`` wrapper backed by ``gars.integrations.GarsSampler``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from gars.integrations.optuna import GarsSampler as _BaseGarsSampler


class GarsSampler(_BaseGarsSampler):
    """Rust-accelerated evolutionary and swarm Optuna sampler powered by ``gars``.

    Automatically dispatches across ``gars`` ask-tell engines based on the study's
    parameter distributions and objective count:

    - **Continuous single-objective**: ``"cmaes"`` (default), ``"sep-cmaes"``,
      ``"pso"`` (``"gbest"`` or ``"lbest"`` ring topology), or ``"ga"`` (SBX / BLX-alpha).
    - **Discrete / categorical single-objective**: slot-constrained genetic algorithm.
    - **Mixed discrete + continuous**: ``MixedAskTell`` evolutionary engine.
    - **Multi-objective (2+ directions)**: ``"nsga2"`` (default), ``"nsga3"``,
      or ``"moead"`` across discrete, continuous, and mixed spaces.
    - **Constrained optimization**: feasibility-first (Deb's rule) handling via
      ``constraints_func`` or ``trial.set_constraint`` / ``system_attrs["constraints"]``.
    """

    def __init__(
        self,
        *,
        search_space: dict[str, Any] | None = None,
        n_pop: int | None = None,
        n_breed: int | None = None,
        n_mutate: int | None = None,
        algorithm: str = "cmaes",
        moo_algorithm: str = "nsga2",
        n_partitions: int = 12,
        crossover: str | None = None,
        mutation: str = "gaussian",
        mutation_sigma: float | None = None,
        pso_topology: str = "gbest",
        seed: int | None = None,
        constraints_func: Callable[[Any], Sequence[float]] | None = None,
        eliminate_duplicates: bool = False,
    ) -> None:
        super().__init__(
            search_space=search_space,
            n_pop=n_pop,
            n_breed=n_breed,
            n_mutate=n_mutate,
            algorithm=algorithm,
            moo_algorithm=moo_algorithm,
            n_partitions=n_partitions,
            crossover=crossover,
            mutation=mutation,
            mutation_sigma=mutation_sigma,
            pso_topology=pso_topology,
            seed=seed,
            constraints_func=constraints_func,
            eliminate_duplicates=eliminate_duplicates,
        )
