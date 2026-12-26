from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from gars.solver import (
        ContinuousResult,
        DiscreteResult,
        MixedResult,
        ParetoResult,
    )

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
        fitness_batch: Callable[[list[list[int]]], Iterable[float]] | None = None,
        fitness_fn: Callable[[list[int]], float] | None = None,
        init_pop: bool = True,
        constraints_expr: list[tuple[Any, ...]] | None = None,
        constraints_batch: Callable[[list[list[int]]], Iterable[Iterable[float]]]
        | None = None,
        constraints_fn: Callable[[list[int]], Sequence[float]] | None = None,
        initial_population: list[list[int]] | None = None,
        minimize: bool = False,
        eq_constraints_expr: list[tuple[Any, ...]] | None = None,
        eq_constraints_batch: Callable[[list[list[int]]], Iterable[Iterable[float]]]
        | None = None,
        eq_constraints_fn: Callable[[list[int]], Sequence[float]] | None = None,
        eq_tol: float = 1e-6,
        repair: Callable[[list[int]], Sequence[int]] | None = None,
        eliminate_duplicates: bool = False,
    ) -> None: ...
    def create_random_pop(self) -> None: ...
    def evaluate(self) -> None: ...
    def breed(self) -> None: ...
    def mutate(self) -> None: ...
    def step(self) -> None: ...
    def add_random_pop(self) -> None: ...
    def tell(
        self,
        scores: Any,
        constraint_violations: Any | None = None,
    ) -> None: ...
    @property
    def population(self) -> list[list[int]]: ...
    @population.setter
    def population(self, value: Sequence[Sequence[int]]) -> None: ...
    @property
    def scores(self) -> list[float]: ...
    @scores.setter
    def scores(self, value: Any) -> None: ...
    @property
    def constraint_violations(self) -> list[float] | None: ...
    @constraint_violations.setter
    def constraint_violations(self, value: Any | None) -> None: ...
    @property
    def best_score(self) -> float | None: ...
    @property
    def best_individual(self) -> list[int] | None: ...

class ContinuousSession:
    def __init__(
        self,
        bounds: list[tuple[float, float]],
        n_pop: int = 1000,
        n_breed: int = 100,
        n_mutate: int = 100,
        crossover: str = "sbx",
        selection: str = "elitism",
        tournament_k: int = 3,
        mutation_sigma: float = 0.1,
        seed: int | None = None,
        parallel_threshold: int = 4096,
        fitness_expr: tuple[Any, ...] | None = None,
        fitness_batch: Callable[[list[list[float]]], Iterable[float]] | None = None,
        fitness_fn: Callable[[list[float]], float] | None = None,
        init_pop: bool = True,
        constraints_expr: list[tuple[Any, ...]] | None = None,
        constraints_batch: Callable[[list[list[float]]], Iterable[Iterable[float]]]
        | None = None,
        constraints_fn: Callable[[list[float]], Sequence[float]] | None = None,
        mutation: str = "gaussian",
        initial_population: list[list[float]] | None = None,
        minimize: bool = False,
        eq_constraints_expr: list[tuple[Any, ...]] | None = None,
        eq_constraints_batch: Callable[[list[list[float]]], Iterable[Iterable[float]]]
        | None = None,
        eq_constraints_fn: Callable[[list[float]], Sequence[float]] | None = None,
        eq_tol: float = 1e-6,
        repair: Callable[[list[float]], Sequence[float]] | None = None,
        eliminate_duplicates: bool = False,
        fitness_capsule: Any | None = None,
    ) -> None: ...
    def create_random_pop(self) -> None: ...
    def evaluate(self) -> None: ...
    def breed(self) -> None: ...
    def mutate(self) -> None: ...
    def step(self) -> None: ...
    def add_random_pop(self) -> None: ...
    def tell(
        self,
        scores: Any,
        constraint_violations: Any | None = None,
    ) -> None: ...
    @property
    def population(self) -> list[list[float]]: ...
    @population.setter
    def population(self, value: Sequence[Sequence[float]]) -> None: ...
    @property
    def scores(self) -> list[float]: ...
    @scores.setter
    def scores(self, value: Any) -> None: ...
    @property
    def constraint_violations(self) -> list[float] | None: ...
    @constraint_violations.setter
    def constraint_violations(self, value: Any | None) -> None: ...
    @property
    def best_score(self) -> float | None: ...
    @property
    def best_individual(self) -> list[float] | None: ...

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
    fitness_batch: Callable[[list[list[int]]], Iterable[float]] | None,
    fitness_fn: Callable[[list[int]], float] | None,
    on_generation: Callable[[int, float], bool | None] | None = None,
    constraints_expr: list[tuple[Any, ...]] | None = None,
    constraints_batch: Callable[[list[list[int]]], Iterable[Iterable[float]]]
    | None = None,
    constraints_fn: Callable[[list[int]], Sequence[float]] | None = None,
    patience: int | None = None,
    tol: float = 1e-9,
    target_score: float | None = None,
    initial_population: list[list[int]] | None = None,
    minimize: bool = False,
    eq_constraints_expr: list[tuple[Any, ...]] | None = None,
    eq_constraints_batch: Callable[[list[list[int]]], Iterable[Iterable[float]]]
    | None = None,
    eq_constraints_fn: Callable[[list[int]], Sequence[float]] | None = None,
    eq_tol: float = 1e-6,
    repair: Callable[[list[int]], Sequence[int]] | None = None,
    max_time: float | None = None,
    max_evals: int | None = None,
    eliminate_duplicates: bool = False,
) -> tuple[list[list[int]], list[float], list[float] | None, list[float]]: ...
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
    fitness_batch: Callable[[list[list[float]]], Iterable[float]] | None,
    fitness_fn: Callable[[list[float]], float] | None,
    on_generation: Callable[[int, float], bool | None] | None = None,
    constraints_expr: list[tuple[Any, ...]] | None = None,
    constraints_batch: Callable[[list[list[float]]], Iterable[Iterable[float]]]
    | None = None,
    constraints_fn: Callable[[list[float]], Sequence[float]] | None = None,
    mutation: str = "gaussian",
    patience: int | None = None,
    tol: float = 1e-9,
    target_score: float | None = None,
    initial_population: list[list[float]] | None = None,
    minimize: bool = False,
    eq_constraints_expr: list[tuple[Any, ...]] | None = None,
    eq_constraints_batch: Callable[[list[list[float]]], Iterable[Iterable[float]]]
    | None = None,
    eq_constraints_fn: Callable[[list[float]], Sequence[float]] | None = None,
    eq_tol: float = 1e-6,
    repair: Callable[[list[float]], Sequence[float]] | None = None,
    algorithm: str = "ga",
    max_time: float | None = None,
    max_evals: int | None = None,
    eliminate_duplicates: bool = False,
    pso_topology: str = "gbest",
    fitness_capsule: Any | None = None,
) -> tuple[list[list[float]], list[float], list[float] | None, list[float]]: ...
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
    objectives_batch: Callable[[list[list[int]]], Iterable[Iterable[float]]] | None,
    objectives_fn: Callable[[list[int]], Sequence[float]] | None,
    on_generation: Callable[[int, int], bool | None] | None = None,
    constraints_expr: list[tuple[Any, ...]] | None = None,
    constraints_batch: Callable[[list[list[int]]], Iterable[Iterable[float]]]
    | None = None,
    constraints_fn: Callable[[list[int]], Sequence[float]] | None = None,
    initial_population: list[list[int]] | None = None,
    minimize: bool = False,
    eq_constraints_expr: list[tuple[Any, ...]] | None = None,
    eq_constraints_batch: Callable[[list[list[int]]], Iterable[Iterable[float]]]
    | None = None,
    eq_constraints_fn: Callable[[list[int]], Sequence[float]] | None = None,
    eq_tol: float = 1e-6,
    repair: Callable[[list[int]], Sequence[int]] | None = None,
    algorithm: str = "nsga2",
    n_partitions: int = 12,
    max_time: float | None = None,
    max_evals: int | None = None,
    eliminate_duplicates: bool = False,
    objectives_capsule: Any | None = None,
) -> tuple[list[list[int]], list[list[float]], list[int], list[float] | None]: ...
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
    objectives_batch: Callable[[list[list[float]]], Iterable[Iterable[float]]] | None,
    objectives_fn: Callable[[list[float]], Sequence[float]] | None,
    on_generation: Callable[[int, int], bool | None] | None = None,
    constraints_expr: list[tuple[Any, ...]] | None = None,
    constraints_batch: Callable[[list[list[float]]], Iterable[Iterable[float]]]
    | None = None,
    constraints_fn: Callable[[list[float]], Sequence[float]] | None = None,
    mutation: str = "gaussian",
    initial_population: list[list[float]] | None = None,
    minimize: bool = False,
    eq_constraints_expr: list[tuple[Any, ...]] | None = None,
    eq_constraints_batch: Callable[[list[list[float]]], Iterable[Iterable[float]]]
    | None = None,
    eq_constraints_fn: Callable[[list[float]], Sequence[float]] | None = None,
    eq_tol: float = 1e-6,
    repair: Callable[[list[float]], Sequence[float]] | None = None,
    algorithm: str = "nsga2",
    n_partitions: int = 12,
    max_time: float | None = None,
    max_evals: int | None = None,
    eliminate_duplicates: bool = False,
    objectives_capsule: Any | None = None,
) -> tuple[list[list[float]], list[list[float]], list[int], list[float] | None]: ...

class MixedSession:
    def __init__(
        self,
        variables: list[tuple[float, float] | list[int]],
        n_pop: int = 1000,
        n_breed: int = 100,
        n_mutate: int = 100,
        crossover: str = "sbx",
        selection: str = "elitism",
        tournament_k: int = 3,
        mutation_sigma: float = 0.1,
        seed: int | None = None,
        parallel_threshold: int = 4096,
        fitness_expr: tuple[Any, ...] | None = None,
        fitness_batch: Callable[[list[list[int | float]]], Iterable[float]]
        | None = None,
        fitness_fn: Callable[[list[int | float]], float] | None = None,
        init_pop: bool = True,
        constraints_expr: list[tuple[Any, ...]] | None = None,
        constraints_batch: Callable[
            [list[list[int | float]]], Iterable[Iterable[float]]
        ]
        | None = None,
        constraints_fn: Callable[[list[int | float]], Sequence[float]] | None = None,
        mutation: str = "gaussian",
        initial_population: list[list[float]] | None = None,
        minimize: bool = False,
        eq_constraints_expr: list[tuple[Any, ...]] | None = None,
        eq_constraints_batch: Callable[
            [list[list[int | float]]], Iterable[Iterable[float]]
        ]
        | None = None,
        eq_constraints_fn: Callable[[list[int | float]], Sequence[float]] | None = None,
        eq_tol: float = 1e-6,
        repair: Callable[[list[int | float]], Sequence[int | float]] | None = None,
        eliminate_duplicates: bool = False,
    ) -> None: ...
    def create_random_pop(self) -> None: ...
    def evaluate(self) -> None: ...
    def breed(self) -> None: ...
    def mutate(self) -> None: ...
    def step(self) -> None: ...
    def add_random_pop(self) -> None: ...
    def tell(
        self,
        scores: Any,
        constraint_violations: Any | None = None,
    ) -> None: ...
    @property
    def population(self) -> list[list[int | float]]: ...
    @population.setter
    def population(self, value: Sequence[Sequence[int | float]]) -> None: ...
    @property
    def scores(self) -> list[float]: ...
    @scores.setter
    def scores(self, value: Any) -> None: ...
    @property
    def constraint_violations(self) -> list[float] | None: ...
    @constraint_violations.setter
    def constraint_violations(self, value: Any | None) -> None: ...
    @property
    def best_score(self) -> float | None: ...
    @property
    def best_individual(self) -> list[int | float] | None: ...

class DiscreteAskTell:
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
        minimize: bool = False,
        eliminate_duplicates: bool = False,
        initial_population: list[list[int]] | None = None,
    ) -> None: ...
    def ask(self) -> list[list[int]]: ...
    def tell(
        self,
        scores: Any,
        constraint_violations: Any | None = None,
        *,
        candidates: Sequence[Sequence[int]] | None = None,
    ) -> None: ...
    @property
    def generation(self) -> int: ...
    @property
    def eval_count(self) -> int: ...
    @property
    def population(self) -> list[list[int]]: ...
    @property
    def scores(self) -> list[float]: ...
    @property
    def constraint_violations(self) -> list[float] | None: ...
    @property
    def best_score(self) -> float | None: ...
    @property
    def best_individual(self) -> list[int] | None: ...
    @property
    def is_feasible(self) -> bool: ...
    @property
    def history(self) -> list[float]: ...
    def result(self) -> DiscreteResult: ...
    def to_bytes(self) -> bytes: ...
    @staticmethod
    def from_bytes(data: bytes) -> DiscreteAskTell: ...

class ContinuousAskTell:
    def __init__(
        self,
        bounds: list[tuple[float, float]],
        n_pop: int = 1000,
        n_breed: int = 100,
        n_mutate: int = 100,
        n_compound: int = 5,
        crossover: str = "sbx",
        selection: str = "elitism",
        tournament_k: int = 3,
        mutation: str = "gaussian",
        mutation_sigma: float = 0.1,
        algorithm: str = "ga",
        pso_topology: str = "gbest",
        seed: int | None = None,
        parallel_threshold: int = 4096,
        minimize: bool = False,
        eliminate_duplicates: bool = False,
        tol: float = 1e-9,
        initial_population: list[list[float]] | None = None,
    ) -> None: ...
    def ask(self) -> list[list[float]]: ...
    def tell(
        self,
        scores: Any,
        constraint_violations: Any | None = None,
        *,
        candidates: Sequence[Sequence[float]] | None = None,
    ) -> None: ...
    @property
    def generation(self) -> int: ...
    @property
    def eval_count(self) -> int: ...
    @property
    def population(self) -> list[list[float]]: ...
    @property
    def scores(self) -> list[float]: ...
    @property
    def constraint_violations(self) -> list[float] | None: ...
    @property
    def best_score(self) -> float | None: ...
    @property
    def best_individual(self) -> list[float] | None: ...
    @property
    def is_feasible(self) -> bool: ...
    @property
    def history(self) -> list[float]: ...
    def result(self) -> ContinuousResult: ...
    def to_bytes(self) -> bytes: ...
    @staticmethod
    def from_bytes(data: bytes) -> ContinuousAskTell: ...

class MixedAskTell:
    def __init__(
        self,
        variables: list[tuple[float, float] | list[int]],
        n_pop: int = 1000,
        n_breed: int = 100,
        n_mutate: int = 100,
        crossover: str = "sbx",
        selection: str = "elitism",
        tournament_k: int = 3,
        mutation: str = "gaussian",
        mutation_sigma: float = 0.1,
        seed: int | None = None,
        parallel_threshold: int = 4096,
        minimize: bool = False,
        eliminate_duplicates: bool = False,
        initial_population: list[list[float]] | None = None,
    ) -> None: ...
    def ask(self) -> list[list[int | float]]: ...
    def tell(
        self,
        scores: Any,
        constraint_violations: Any | None = None,
        *,
        candidates: Sequence[Sequence[int | float]] | None = None,
    ) -> None: ...
    @property
    def generation(self) -> int: ...
    @property
    def eval_count(self) -> int: ...
    @property
    def population(self) -> list[list[int | float]]: ...
    @property
    def scores(self) -> list[float]: ...
    @property
    def constraint_violations(self) -> list[float] | None: ...
    @property
    def best_score(self) -> float | None: ...
    @property
    def best_individual(self) -> list[int | float] | None: ...
    @property
    def is_feasible(self) -> bool: ...
    @property
    def history(self) -> list[float]: ...
    def result(self) -> MixedResult: ...
    def to_bytes(self) -> bytes: ...
    @staticmethod
    def from_bytes(data: bytes) -> MixedAskTell: ...

class DiscreteMultiAskTell:
    def __init__(
        self,
        slots: list[list[int]],
        n_pop: int = 100,
        n_breed: int = 50,
        n_mutate: int = 50,
        unique: bool = False,
        crossover: str = "uniform",
        max_swaps: int = 2,
        seed: int | None = None,
        parallel_threshold: int = 4096,
        minimize: bool = False,
        eliminate_duplicates: bool = False,
        algorithm: str = "nsga2",
        n_partitions: int = 12,
        initial_population: list[list[int]] | None = None,
    ) -> None: ...
    def ask(self) -> list[list[int]]: ...
    def tell(
        self,
        objectives: Any,
        constraint_violations: Any | None = None,
        *,
        candidates: Sequence[Sequence[int]] | None = None,
    ) -> None: ...
    @property
    def generation(self) -> int: ...
    @property
    def eval_count(self) -> int: ...
    @property
    def population(self) -> list[list[int]]: ...
    @property
    def objectives(self) -> list[list[float]]: ...
    @property
    def ranks(self) -> list[int]: ...
    @property
    def constraint_violations(self) -> list[float] | None: ...
    @property
    def pareto_front(self) -> tuple[list[list[int]], list[list[float]]]: ...
    def result(self) -> ParetoResult[int]: ...
    def to_bytes(self) -> bytes: ...
    @staticmethod
    def from_bytes(data: bytes) -> DiscreteMultiAskTell: ...

class ContinuousMultiAskTell:
    def __init__(
        self,
        bounds: list[tuple[float, float]],
        n_pop: int = 100,
        n_breed: int = 50,
        n_mutate: int = 50,
        crossover: str = "sbx",
        mutation: str = "gaussian",
        mutation_sigma: float = 0.1,
        seed: int | None = None,
        parallel_threshold: int = 4096,
        minimize: bool = False,
        eliminate_duplicates: bool = False,
        algorithm: str = "nsga2",
        n_partitions: int = 12,
        initial_population: list[list[float]] | None = None,
    ) -> None: ...
    def ask(self) -> list[list[float]]: ...
    def tell(
        self,
        objectives: Any,
        constraint_violations: Any | None = None,
        *,
        candidates: Sequence[Sequence[float]] | None = None,
    ) -> None: ...
    @property
    def generation(self) -> int: ...
    @property
    def eval_count(self) -> int: ...
    @property
    def population(self) -> list[list[float]]: ...
    @property
    def objectives(self) -> list[list[float]]: ...
    @property
    def ranks(self) -> list[int]: ...
    @property
    def constraint_violations(self) -> list[float] | None: ...
    @property
    def pareto_front(self) -> tuple[list[list[float]], list[list[float]]]: ...
    def result(self) -> ParetoResult[float]: ...
    def to_bytes(self) -> bytes: ...
    @staticmethod
    def from_bytes(data: bytes) -> ContinuousMultiAskTell: ...

class MixedMultiAskTell:
    def __init__(
        self,
        variables: list[tuple[float, float] | list[int]],
        n_pop: int = 100,
        n_breed: int = 50,
        n_mutate: int = 50,
        crossover: str = "sbx",
        mutation: str = "gaussian",
        mutation_sigma: float = 0.1,
        seed: int | None = None,
        parallel_threshold: int = 4096,
        minimize: bool = False,
        eliminate_duplicates: bool = False,
        algorithm: str = "nsga2",
        n_partitions: int = 12,
        initial_population: list[list[float]] | None = None,
    ) -> None: ...
    def ask(self) -> list[list[int | float]]: ...
    def tell(
        self,
        objectives: Any,
        constraint_violations: Any | None = None,
        *,
        candidates: Sequence[Sequence[int | float]] | None = None,
    ) -> None: ...
    @property
    def generation(self) -> int: ...
    @property
    def eval_count(self) -> int: ...
    @property
    def population(self) -> list[list[int | float]]: ...
    @property
    def objectives(self) -> list[list[float]]: ...
    @property
    def ranks(self) -> list[int]: ...
    @property
    def constraint_violations(self) -> list[float] | None: ...
    @property
    def pareto_front(self) -> tuple[list[list[int | float]], list[list[float]]]: ...
    def result(self) -> ParetoResult[int | float]: ...
    def to_bytes(self) -> bytes: ...
    @staticmethod
    def from_bytes(data: bytes) -> MixedMultiAskTell: ...

def run_mixed_ga(
    variables: list[tuple[float, float] | list[int]],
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
    fitness_batch: Callable[[list[list[int | float]]], Iterable[float]] | None,
    fitness_fn: Callable[[list[int | float]], float] | None,
    on_generation: Callable[[int, float], bool | None] | None = None,
    constraints_expr: list[tuple[Any, ...]] | None = None,
    constraints_batch: Callable[[list[list[int | float]]], Iterable[Iterable[float]]]
    | None = None,
    constraints_fn: Callable[[list[int | float]], Sequence[float]] | None = None,
    mutation: str = "gaussian",
    patience: int | None = None,
    tol: float = 1e-9,
    target_score: float | None = None,
    initial_population: list[list[float]] | None = None,
    minimize: bool = False,
    eq_constraints_expr: list[tuple[Any, ...]] | None = None,
    eq_constraints_batch: Callable[[list[list[int | float]]], Iterable[Iterable[float]]]
    | None = None,
    eq_constraints_fn: Callable[[list[int | float]], Sequence[float]] | None = None,
    eq_tol: float = 1e-6,
    repair: Callable[[list[int | float]], Sequence[int | float]] | None = None,
    max_time: float | None = None,
    max_evals: int | None = None,
    eliminate_duplicates: bool = False,
) -> tuple[list[list[int | float]], list[float], list[float] | None, list[float]]: ...
def run_mixed_nsga2(
    variables: list[tuple[float, float] | list[int]],
    n_pop: int,
    n_gen: int,
    n_breed: int,
    n_mutate: int,
    crossover: str,
    mutation_sigma: float,
    seed: int | None,
    parallel_threshold: int,
    objectives_expr: list[tuple[Any, ...]] | None,
    objectives_batch: Callable[[list[list[int | float]]], Iterable[Iterable[float]]]
    | None,
    objectives_fn: Callable[[list[int | float]], Sequence[float]] | None,
    on_generation: Callable[[int, int], bool | None] | None = None,
    constraints_expr: list[tuple[Any, ...]] | None = None,
    constraints_batch: Callable[[list[list[int | float]]], Iterable[Iterable[float]]]
    | None = None,
    constraints_fn: Callable[[list[int | float]], Sequence[float]] | None = None,
    mutation: str = "gaussian",
    initial_population: list[list[float]] | None = None,
    minimize: bool = False,
    eq_constraints_expr: list[tuple[Any, ...]] | None = None,
    eq_constraints_batch: Callable[[list[list[int | float]]], Iterable[Iterable[float]]]
    | None = None,
    eq_constraints_fn: Callable[[list[int | float]], Sequence[float]] | None = None,
    eq_tol: float = 1e-6,
    repair: Callable[[list[int | float]], Sequence[int | float]] | None = None,
    algorithm: str = "nsga2",
    n_partitions: int = 12,
    max_time: float | None = None,
    max_evals: int | None = None,
    eliminate_duplicates: bool = False,
) -> tuple[
    list[list[int | float]], list[list[float]], list[int], list[float] | None
]: ...
def compute_hypervolume(
    objs: Any,
    ref_point: Any,
    minimize: bool = False,
) -> float: ...
def non_dominated_sort(
    objs: Any,
    constraint_violations: Any | None = None,
    minimize: bool = False,
) -> tuple[list[list[int]], list[int]]: ...
def crowding_distance(
    objs: Any,
    front: list[int] | None = None,
) -> list[float]: ...
def eval_expr_batch(
    expr: tuple[Any, ...],
    population: Any,
    discrete: bool | None = None,
    parallel_threshold: int = 4096,
) -> list[float]: ...
def eval_multi_expr_batch(
    exprs: list[tuple[Any, ...]],
    population: Any,
    discrete: bool | None = None,
    parallel_threshold: int = 4096,
) -> list[list[float]]: ...
