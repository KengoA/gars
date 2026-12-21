"""High-level Python interface for the fast-ga Rust genetic algorithm solver."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from fast_ga._core import run_ga


def uniform_slots(n_genes: int, low: int, high: int) -> list[list[int]]:
    """Build `n_genes` identical integer candidate lists from `range(low, high)`."""
    if n_genes <= 0:
        raise ValueError("n_genes must be positive")
    if low >= high:
        raise ValueError("low must be strictly less than high")
    domain = list(range(low, high))
    return [domain[:] for _ in range(n_genes)]


@dataclass
class GAConfig:
    """Configuration for the genetic algorithm run."""

    n_pop: int = 1000
    n_gen: int = 32
    n_breed: int = 100
    n_mutate: int = 100
    n_compound: int = 5
    unique: bool = False
    crossover: str = "uniform"
    selection: str = "elitism"
    tournament_k: int = 3
    max_swaps: int = 2
    seed: int | None = None
    parallel_threshold: int = 4096

    def __post_init__(self) -> None:
        if self.crossover not in ("uniform", "one_point"):
            raise ValueError(f"Unsupported crossover: {self.crossover!r}")
        if self.selection not in ("elitism", "tournament"):
            raise ValueError(f"Unsupported selection: {self.selection!r}")
        if self.max_swaps < 1:
            raise ValueError("max_swaps must be >= 1")


@dataclass
class GAResult:
    """Result returned by `GA.fit()`."""

    population: list[list[int]]
    scores: list[float]

    @property
    def best_individual(self) -> list[int]:
        return self.top_n(1, min_diff=0)[0][0]

    @property
    def best_score(self) -> float:
        return self.top_n(1, min_diff=0)[1][0]

    def top_n(self, n: int, min_diff: int = 1) -> tuple[list[list[int]], list[float]]:
        """Return the top `n` individuals sorted by score descending."""
        sorted_idx = sorted(
            range(len(self.scores)), key=lambda i: self.scores[i], reverse=True
        )
        if min_diff <= 0:
            selected = sorted_idx[:n]
        else:
            selected = []
            selected_sets: list[frozenset[int]] = []
            for idx in sorted_idx:
                gene_set = frozenset(self.population[idx])
                if all(len(gene_set - s) >= min_diff for s in selected_sets):
                    selected.append(idx)
                    selected_sets.append(gene_set)
                    if len(selected) == n:
                        break
        return (
            [self.population[i] for i in selected],
            [self.scores[i] for i in selected],
        )


class GA:
    """Generic genetic algorithm solver backed by PyO3 + Rayon Rust."""

    def __init__(
        self,
        slots: Sequence[Sequence[int]],
        config: GAConfig | None = None,
    ) -> None:
        self.slots: list[list[int]] = [list(s) for s in slots]
        self.config: GAConfig = config or GAConfig()

    def fit(
        self,
        *,
        fitness: Callable[[list[int]], float] | None = None,
        fitness_batch: Callable[[list[list[int]]], Sequence[float]] | None = None,
        fitness_capsule: Any | None = None,
    ) -> GAResult:
        """Run the GA using a Rust PyCapsule, batched Python, or single Python callback."""
        provided = sum(x is not None for x in (fitness, fitness_batch, fitness_capsule))
        if provided != 1:
            raise ValueError(
                "Provide exactly one of fitness, fitness_batch, or fitness_capsule"
            )

        pop, scores = run_ga(
            self.slots,
            self.config.n_pop,
            self.config.n_gen,
            self.config.n_breed,
            self.config.n_mutate,
            self.config.n_compound,
            self.config.unique,
            self.config.crossover,
            self.config.selection,
            self.config.tournament_k,
            self.config.max_swaps,
            self.config.seed,
            self.config.parallel_threshold,
            fitness_capsule,
            fitness_batch,
            fitness,
        )
        return GAResult(population=pop, scores=scores)
