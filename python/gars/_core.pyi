from collections.abc import Callable, Sequence
from typing import Any

class GASession:
    def __init__(
        self,
        slots: list[list[int]],
        n_pop: int = 1000,
        n_breed: int = 100,
        n_mutate: int = 100,
        unique: bool = False,
        crossover: str = "uniform",
        selection: str = "elitism",
        tournament_k: int = 3,
        max_swaps: int = 2,
        seed: int | None = None,
        parallel_threshold: int = 4096,
        fitness_capsule: Any | None = None,
        fitness_expr: tuple[Any, ...] | None = None,
        fitness_batch: Callable[[list[list[int]]], Sequence[float]] | None = None,
        fitness_fn: Callable[[list[int]], float] | None = None,
        init_pop: bool = True,
    ) -> None: ...
    def create_random_pop(self) -> None: ...
    def evaluate(self) -> None: ...
    def breed(self) -> None: ...
    def mutate(self) -> None: ...
    def step(self) -> None: ...
    def add_random_pop(self) -> None: ...
    @property
    def population(self) -> list[list[int]]: ...
    @property
    def scores(self) -> list[float]: ...
    @property
    def best_score(self) -> float | None: ...
    @property
    def best_individual(self) -> list[int] | None: ...

def run_ga(
    slots: list[list[int]],
    n_pop: int,
    n_gen: int,
    n_breed: int,
    n_mutate: int,
    n_compound: int,
    unique: bool,
    crossover: str,
    selection: str,
    tournament_k: int,
    max_swaps: int,
    seed: int | None,
    parallel_threshold: int,
    fitness_capsule: Any | None,
    fitness_expr: tuple[Any, ...] | None,
    fitness_batch: Callable[[list[list[int]]], Sequence[float]] | None,
    fitness_fn: Callable[[list[int]], float] | None,
    on_generation: Callable[[int, float], bool | None] | None = None,
) -> tuple[list[list[int]], list[float]]: ...
def run_real_ga(
    bounds: list[tuple[float, float]],
    n_pop: int,
    n_gen: int,
    n_breed: int,
    n_mutate: int,
    n_compound: int,
    crossover: str,
    selection: str,
    tournament_k: int,
    mutation_sigma: float,
    seed: int | None,
    parallel_threshold: int,
    fitness_expr: tuple[Any, ...] | None,
    fitness_batch: Callable[[list[list[float]]], Sequence[float]] | None,
    fitness_fn: Callable[[list[float]], float] | None,
    on_generation: Callable[[int, float], bool | None] | None = None,
) -> tuple[list[list[float]], list[float]]: ...
def run_discrete_nsga2(
    slots: list[list[int]],
    n_pop: int,
    n_gen: int,
    n_breed: int,
    n_mutate: int,
    unique: bool,
    crossover: str,
    max_swaps: int,
    seed: int | None,
    parallel_threshold: int,
    objectives_expr: list[tuple[Any, ...]] | None,
    objectives_batch: Callable[[list[list[int]]], Sequence[Sequence[float]]] | None,
    objectives_fn: Callable[[list[int]], Sequence[float]] | None,
    on_generation: Callable[[int, int], bool | None] | None = None,
) -> tuple[list[list[int]], list[list[float]], list[int]]: ...
def run_continuous_nsga2(
    bounds: list[tuple[float, float]],
    n_pop: int,
    n_gen: int,
    n_breed: int,
    n_mutate: int,
    crossover: str,
    mutation_sigma: float,
    seed: int | None,
    parallel_threshold: int,
    objectives_expr: list[tuple[Any, ...]] | None,
    objectives_batch: Callable[[list[list[float]]], Sequence[Sequence[float]]] | None,
    objectives_fn: Callable[[list[float]], Sequence[float]] | None,
    on_generation: Callable[[int, int], bool | None] | None = None,
) -> tuple[list[list[float]], list[list[float]], list[int]]: ...
