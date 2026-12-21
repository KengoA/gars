from collections.abc import Callable, Sequence
from typing import Any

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
) -> tuple[list[list[int]], list[float]]: ...
