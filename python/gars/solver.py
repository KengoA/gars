"""High-level Python interface for the gars Rust genetic algorithm solver."""

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, Protocol, TypeVar, runtime_checkable

from gars._core import (
    ContinuousAskTell,
    ContinuousMultiAskTell,
    ContinuousSession,
    DiscreteAskTell,
    DiscreteMultiAskTell,
    GASession,
    MixedAskTell,
    MixedMultiAskTell,
    MixedSession,
    compute_hypervolume,
    run_continuous_nsga2,
    run_discrete_nsga2,
    run_ga,
    run_mixed_ga,
    run_mixed_nsga2,
    run_real_ga,
)
from gars._core import crowding_distance as _crowding_distance
from gars._core import non_dominated_sort as _non_dominated_sort
from gars.expr import Expr

T = TypeVar("T")


def non_dominated_sort(
    objectives: Any,
    constraint_violations: Any | None = None,
    *,
    minimize: bool = False,
) -> tuple[list[list[int]], list[int]]:
    """Compute Pareto non-dominated ``(fronts, ranks)`` in Rust ($O(N \\log N)$ / ENS-BS)."""
    return _non_dominated_sort(objectives, constraint_violations, minimize)


def crowding_distance(
    objectives: Any,
    front: Sequence[int] | None = None,
) -> list[float]:
    """Compute NSGA-II crowding distances in Rust across ``objectives`` (or ``front`` indices)."""
    front_list = list(front) if front is not None else None
    return _crowding_distance(objectives, front_list)


@dataclass
class ParetoResult(Generic[T]):
    """Multi-objective result (NSGA-II, NSGA-III, or MOEA/D) returned by ``fit_multi()``.

    Attributes:
        population: Final population of individuals.
        objectives: Objective vectors aligned with ``population``.
        ranks: Non-dominated Pareto rank for each individual (``0`` = Pareto front).
        constraint_violations: Total constraint violations when constraints were provided.
        minimize: Whether objectives were minimized instead of maximized.

    Methods:
        pareto_front: Return feasible rank-0 ``(individuals, objectives)``.
        hypervolume(ref_point): Exact hypervolume dominated by the feasible Pareto front.
        igd(reference_front): Inverted Generational Distance to a reference front.
        pseudo_weights(weights): Select best compromise ``(individual, objectives)``.
    """

    population: list[list[T]]
    objectives: list[list[float]]
    ranks: list[int]
    constraint_violations: list[float] | None = None
    minimize: bool = False

    @property
    def pareto_front(self) -> tuple[list[list[T]], list[list[float]]]:
        """Return ``(individuals, objectives)`` on the feasible rank-0 Pareto front."""
        cvs = self.constraint_violations
        idx = [
            i
            for i, r in enumerate(self.ranks)
            if r == 0
            and (cvs is None or (not math.isnan(cvs[i]) and cvs[i] <= 0.0))
            and not any(math.isnan(v) for v in self.objectives[i])
        ]
        return [self.population[i] for i in idx], [self.objectives[i] for i in idx]

    def hypervolume(self, ref_point: Sequence[float]) -> float:
        """Compute the exact hypervolume dominated by the feasible Pareto front."""
        _, objs = self.pareto_front
        if not objs:
            return 0.0
        m = len(objs[0])
        if len(ref_point) != m:
            raise ValueError(
                f"ref_point length ({len(ref_point)}) must match objective count ({m})"
            )
        return compute_hypervolume(objs, list(map(float, ref_point)), self.minimize)

    def igd(self, reference_front: Sequence[Sequence[float]]) -> float:
        """Compute Inverted Generational Distance to ``reference_front``."""
        _, objs = self.pareto_front
        if not objs or not reference_front:
            raise ValueError("Pareto front and reference_front must be non-empty")
        total = 0.0
        for ref_pt in reference_front:
            total += min(math.dist(ref_pt, pt) for pt in objs)
        return total / len(reference_front)

    def pseudo_weights(self, weights: Sequence[float]) -> tuple[list[T], list[float]]:
        """Select the best compromise ``(individual, objectives)`` for ``weights``."""
        inds, objs = self.pareto_front
        if not inds:
            raise ValueError("Pareto front is empty")
        m = len(objs[0])
        if len(weights) != m:
            raise ValueError(
                f"weights length ({len(weights)}) must match objective count ({m})"
            )
        if any(not math.isfinite(w) or w < 0.0 for w in weights) or sum(weights) <= 0.0:
            raise ValueError("weights must be non-negative with positive sum")
        w_sum = float(sum(weights))
        norm_w = [float(w) / w_sum for w in weights]
        mins = [min(row[k] for row in objs) for k in range(m)]
        maxs = [max(row[k] for row in objs) for k in range(m)]
        best_idx = 0
        best_util = float("-inf")
        for i, row in enumerate(objs):
            util = 0.0
            for k in range(m):
                span = maxs[k] - mins[k]
                if span == 0.0:
                    norm_val = 1.0
                elif self.minimize:
                    norm_val = (maxs[k] - row[k]) / span
                else:
                    norm_val = (row[k] - mins[k]) / span
                util += norm_w[k] * norm_val
            if util > best_util:
                best_util = util
                best_idx = i
        return inds[best_idx], objs[best_idx]


def _adapt_evaluate_args(
    evaluate: Callable[[list[Any]], Any] | None,
    evaluate_batch: Callable[[list[list[Any]]], Any] | None,
    other_args: tuple[Any, ...],
) -> tuple[
    Callable[..., Any] | None,
    Callable[..., Any] | None,
    Callable[..., Any] | None,
    Callable[..., Any] | None,
    Callable[..., Any] | None,
    Callable[..., Any] | None,
]:
    """Adapt combined ``evaluate`` / ``evaluate_batch`` into cached callbacks."""
    if evaluate is not None and evaluate_batch is not None:
        raise ValueError("Provide at most one of evaluate or evaluate_batch")
    if (evaluate is not None or evaluate_batch is not None) and any(
        x is not None for x in other_args
    ):
        raise ValueError(
            "Cannot combine evaluate/evaluate_batch with separate fitness/objectives or constraint arguments"
        )
    if evaluate_batch is not None:
        state: list[Any] = [None, ...]

        def _mat(seq: Any) -> Any:
            if hasattr(seq, "__array_interface__"):
                return seq
            rows = seq if isinstance(seq, list | tuple) else list(seq)
            if (
                rows
                and isinstance(rows[0], Iterable)
                and not isinstance(rows[0], list | tuple | str | bytes)
                and not hasattr(rows[0], "__array_interface__")
            ):
                return [list(r) for r in rows]
            return rows

        def primary_batch(pop: list[list[Any]]) -> Any:
            res = evaluate_batch(pop)
            if not isinstance(res, tuple) or len(res) not in (2, 3):
                raise ValueError(
                    "evaluate_batch must return (scores, g_constraints) or (scores, g_constraints, h_constraints)"
                )
            p = _mat(res[0])
            state[0] = _mat(res[1])
            state[1] = _mat(res[2]) if len(res) == 3 and res[2] is not None else ...
            return p

        def g_batch(_pop: list[list[Any]]) -> Any:
            return state[0]

        def h_batch(_pop: list[list[Any]]) -> Any:
            return state[1]

        return None, primary_batch, None, g_batch, None, h_batch

    assert evaluate is not None
    cache: dict[tuple[Any, ...], tuple[Any, Any, Any]] = {}

    def eval_one(ind: list[Any]) -> tuple[Any, Any, Any]:
        key = tuple(ind)
        if key not in cache:
            if len(cache) > 10000:
                cache.clear()
            res = evaluate(ind)
            if not isinstance(res, tuple) or len(res) not in (2, 3):
                raise ValueError(
                    "evaluate must return (score, g_constraints) or (score, g_constraints, h_constraints)"
                )
            p0 = (
                list(res[0])
                if isinstance(res[0], Iterable) and not isinstance(res[0], str | bytes)
                else res[0]
            )
            g1 = list(res[1])
            h = list(res[2]) if len(res) == 3 and res[2] is not None else None
            cache[key] = (p0, g1, h)
        return cache[key]

    def primary_single(ind: list[Any]) -> Any:
        return eval_one(ind)[0]

    def g_single(ind: list[Any]) -> Any:
        return eval_one(ind)[1]

    def h_single(ind: list[Any]) -> Any:
        h = eval_one(ind)[2]
        return h if h is not None else ()

    return primary_single, None, g_single, None, h_single, None


ExprLike = Expr | int | float


def _expr_node(expr: ExprLike) -> tuple[Any, ...]:
    return expr.node if isinstance(expr, Expr) else ("const", float(expr))


def _validate_constraint_args(
    constraints: Callable[[list[Any]], Sequence[float]] | None,
    constraints_batch: Callable[[list[list[Any]]], Iterable[Iterable[float]]] | None,
    constraints_expr: Sequence[ExprLike] | None,
) -> list[tuple[Any, ...]] | None:
    provided = sum(
        x is not None for x in (constraints, constraints_batch, constraints_expr)
    )
    if provided > 1:
        raise ValueError(
            "Provide at most one of constraints, constraints_batch, or constraints_expr"
        )
    if constraints_expr is not None:
        return [_expr_node(e) for e in constraints_expr]
    return None


def _validate_real_fitness_args(
    fitness: Callable[[list[Any]], float] | None,
    fitness_batch: Callable[[list[list[Any]]], Iterable[float]] | None,
    fitness_expr: ExprLike | None,
    fitness_capsule: Any | None = None,
) -> tuple[Any, ...] | None:
    provided = sum(
        x is not None for x in (fitness, fitness_batch, fitness_expr, fitness_capsule)
    )
    if provided != 1:
        raise ValueError(
            "Provide exactly one of fitness, fitness_batch, fitness_expr, or fitness_capsule"
        )
    return _expr_node(fitness_expr) if fitness_expr is not None else None


def _validate_objectives_args(
    objectives: Callable[[list[Any]], Sequence[float]] | None,
    objectives_batch: Callable[[list[list[Any]]], Iterable[Iterable[float]]] | None,
    objectives_expr: Sequence[ExprLike] | None,
    objectives_capsule: Any | None = None,
) -> list[tuple[Any, ...]] | None:
    provided = sum(
        x is not None
        for x in (
            objectives,
            objectives_batch,
            objectives_expr,
            objectives_capsule,
        )
    )
    if provided != 1:
        raise ValueError(
            "Provide exactly one of objectives, objectives_batch, objectives_expr, or objectives_capsule"
        )
    return (
        [_expr_node(e) for e in objectives_expr]
        if objectives_expr is not None
        else None
    )


def _validate_multi_args(algorithm: str, n_partitions: int) -> None:
    if algorithm not in ("nsga2", "nsga3", "moead"):
        raise ValueError(f"Unsupported multi-objective algorithm: {algorithm!r}")
    if n_partitions < 1:
        raise ValueError("n_partitions must be >= 1")


def _coerce_float_population(
    initial_population: Sequence[Sequence[float]] | None,
) -> list[list[float]] | None:
    if initial_population is None:
        return None
    return [list(map(float, r)) for r in initial_population]


def _ranked_indices(
    scores: list[float],
    constraint_violations: list[float] | None,
    minimize: bool = False,
) -> list[int]:
    def score_key(s: float) -> tuple[bool, float]:
        if math.isnan(s):
            return (True, 0.0)
        return (False, s if minimize else -s)

    if constraint_violations is None:
        return sorted(range(len(scores)), key=lambda i: score_key(scores[i]))
    return sorted(
        range(len(scores)),
        key=lambda i: (
            math.isnan(constraint_violations[i]) or constraint_violations[i] > 0.0,
            float("inf")
            if math.isnan(constraint_violations[i])
            else constraint_violations[i],
            score_key(scores[i]),
        ),
    )


def uniform_bounds(n_genes: int, low: float, high: float) -> list[tuple[float, float]]:
    """Build ``n_genes`` identical ``(low, high)`` continuous intervals."""
    if n_genes <= 0:
        raise ValueError("n_genes must be positive")
    if not (math.isfinite(low) and math.isfinite(high)) or low >= high:
        raise ValueError("low must be strictly less than high and finite")
    return [(float(low), float(high)) for _ in range(n_genes)]


def uniform_slots(n_genes: int, low: int, high: int) -> list[list[int]]:
    """Build ``n_genes`` identical integer candidate lists from ``range(low, high)``.

    Args:
        n_genes: Number of gene positions (slots) per individual.
        low: Inclusive lower bound for candidate integers.
        high: Exclusive upper bound for candidate integers.

    Returns:
        A list of ``n_genes`` candidate lists, each equal to ``list(range(low, high))``.

    Raises:
        ValueError: If ``n_genes <= 0`` or ``low >= high``.
    """
    if n_genes <= 0:
        raise ValueError("n_genes must be positive")
    if low >= high:
        raise ValueError("low must be strictly less than high")
    domain = list(range(low, high))
    return [domain[:] for _ in range(n_genes)]


@dataclass
class BaseConfig:
    """Shared solver configuration inherited by all GA config classes.

    Attributes:
        n_pop: Initial population size (and per-round compound restart burst size).
            Each generation retains ``min(len(pop), max(2, n_breed // 4))`` elites
            plus ``n_breed`` crossover children and ``n_mutate`` mutants.
        n_gen: Generations per compound round.
        n_breed: Children generated by crossover per generation.
        n_mutate: Mutated individuals added per generation.
        n_compound: Number of compound restart rounds.
        selection: Parent selection strategy (``"elitism"`` or ``"tournament"``).
        tournament_k: Tournament size when ``selection="tournament"``.
        seed: Optional RNG seed for reproducibility.
        parallel_threshold: Population size threshold for Rayon parallelism.
        patience: Stop early if ``best_score`` improves by ``<= tol`` for ``patience`` gens.
        tol: Minimum improvement threshold for ``patience``.
        target_score: Stop immediately once a feasible solution reaches this score.
        minimize: If True, minimize objectives/fitness instead of maximizing.
        eq_tol: Feasibility tolerance for equality constraints ``|h(x)| <= eq_tol``.
        max_time: Optional wall-clock time budget in seconds.
        max_evals: Optional evaluation-count budget.
        eliminate_duplicates: If True, deduplicate identical individuals before evaluation.
    """

    n_pop: int = 1000
    n_gen: int = 32
    n_breed: int = 100
    n_mutate: int = 100
    n_compound: int = 5
    selection: str = "elitism"
    tournament_k: int = 3
    seed: int | None = None
    parallel_threshold: int = 4096
    patience: int | None = None
    tol: float = 1e-9
    target_score: float | None = None
    minimize: bool = False
    eq_tol: float = 1e-6
    max_time: float | None = None
    max_evals: int | None = None
    eliminate_duplicates: bool = False

    def __post_init__(self) -> None:
        if self.n_pop < 1:
            raise ValueError("n_pop must be >= 1")
        if self.n_gen < 0:
            raise ValueError("n_gen must be >= 0")
        if self.n_breed < 0:
            raise ValueError("n_breed must be >= 0")
        if self.n_mutate < 0:
            raise ValueError("n_mutate must be >= 0")
        if self.n_compound < 0:
            raise ValueError("n_compound must be >= 0")
        if self.selection not in ("elitism", "tournament"):
            raise ValueError(f"Unsupported selection: {self.selection!r}")
        if self.tournament_k < 1:
            raise ValueError("tournament_k must be >= 1")
        if self.parallel_threshold < 0:
            raise ValueError("parallel_threshold must be >= 0")
        if self.seed is not None and (self.seed < 0 or self.seed >= (1 << 64)):
            raise ValueError("seed must be in [0, 2**64)")
        if self.patience is not None and self.patience < 1:
            raise ValueError("patience must be >= 1")
        if not math.isfinite(self.tol) or self.tol < 0.0:
            raise ValueError("tol must be >= 0 and finite")
        if not math.isfinite(self.eq_tol) or self.eq_tol < 0.0:
            raise ValueError("eq_tol must be >= 0 and finite")
        if self.target_score is not None and math.isnan(self.target_score):
            raise ValueError("target_score cannot be NaN")
        if self.max_time is not None and (
            not math.isfinite(self.max_time) or self.max_time <= 0.0
        ):
            raise ValueError("max_time must be > 0 and finite")
        if self.max_evals is not None and self.max_evals < 1:
            raise ValueError("max_evals must be >= 1")


_BaseConfig = BaseConfig


@dataclass
class DiscreteConfig(BaseConfig):
    """Configuration for discrete integer GA runs (:class:`DiscreteGA`).

    Attributes:
        unique: If True, enforce unique gene values within each individual.
        crossover: Crossover operator (``"uniform"``, ``"one_point"``, or ``"two_point"``).
        max_swaps: Maximum gene swaps per mutation (``1`` or ``2``).

    Common patterns:
        - Permutation / assignment: ``DiscreteConfig(n_pop=1000, n_gen=64, unique=True)``
        - Single-round throughput: ``DiscreteConfig(n_pop=2000, n_gen=50, n_breed=1000, n_mutate=1000, n_compound=1)``
        - Multimodal / restarts: ``DiscreteConfig(n_compound=10, selection="tournament", tournament_k=4)``
    """

    unique: bool = False
    crossover: str = "uniform"
    max_swaps: int = 2

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.crossover not in ("uniform", "one_point", "two_point"):
            raise ValueError(f"Unsupported crossover: {self.crossover!r}")
        if self.max_swaps < 1:
            raise ValueError("max_swaps must be >= 1")


@dataclass
class BaseResult(Generic[T]):
    """Shared result container returned by single-objective GA solvers.

    Attributes:
        population: Final population of individuals.
        scores: Fitness scores aligned with ``population``.
        constraint_violations: Total ``g(x) <= 0`` violations when constraints
            were provided, or ``None`` otherwise.
    """

    population: list[list[T]]
    scores: list[float]
    constraint_violations: list[float] | None = None
    history: list[float] = field(default_factory=list)
    minimize: bool = False

    @property
    def is_feasible(self) -> bool:
        """True if no constraints were set or at least one individual is feasible."""
        return self.constraint_violations is None or any(
            not math.isnan(cv) and cv <= 0.0 for cv in self.constraint_violations
        )

    @property
    def best_individual(self) -> list[T]:
        """Highest-scoring (or lowest if ``minimize=True``) feasible-first individual."""
        idx = _ranked_indices(self.scores, self.constraint_violations, self.minimize)[0]
        return self.population[idx]

    @property
    def best_score(self) -> float:
        """Best (feasible-first) score in ``scores``."""
        idx = _ranked_indices(self.scores, self.constraint_violations, self.minimize)[0]
        return self.scores[idx]

    def top_n(self, n: int) -> tuple[list[list[T]], list[float]]:
        """Return the top ``n`` individuals sorted by feasibility and score."""
        sorted_idx = _ranked_indices(
            self.scores, self.constraint_violations, self.minimize
        )[:n]
        return (
            [self.population[i] for i in sorted_idx],
            [self.scores[i] for i in sorted_idx],
        )


_BaseResult = BaseResult


@runtime_checkable
class Session(Protocol[T]):  # pragma: no cover
    """Structural protocol implemented by Rust ``GASession``, ``ContinuousSession``, and ``MixedSession``."""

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
    def population(self) -> list[list[T]]: ...
    @population.setter
    def population(self, value: Sequence[Sequence[T]]) -> None: ...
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
    def best_individual(self) -> list[T] | None: ...


@runtime_checkable
class AskTell(Protocol[T]):  # pragma: no cover
    """Structural protocol implemented by Rust ``DiscreteAskTell``, ``ContinuousAskTell``, and ``MixedAskTell``."""

    def ask(self) -> list[list[T]]: ...
    def tell(
        self,
        scores: Any,
        constraint_violations: Any | None = None,
        *,
        candidates: Sequence[Sequence[T]] | None = None,
    ) -> None: ...
    @property
    def generation(self) -> int: ...
    @property
    def eval_count(self) -> int: ...
    @property
    def population(self) -> list[list[T]]: ...
    @property
    def scores(self) -> list[float]: ...
    @property
    def constraint_violations(self) -> list[float] | None: ...
    @property
    def best_score(self) -> float | None: ...
    @property
    def best_individual(self) -> list[T] | None: ...
    @property
    def is_feasible(self) -> bool: ...
    @property
    def history(self) -> list[float]: ...
    def result(self) -> BaseResult[T]: ...
    def to_bytes(self) -> bytes: ...


@runtime_checkable
class MultiAskTell(Protocol[T]):  # pragma: no cover
    """Structural protocol implemented by Rust ``DiscreteMultiAskTell``, ``ContinuousMultiAskTell``, and ``MixedMultiAskTell``."""

    def ask(self) -> list[list[T]]: ...
    def tell(
        self,
        objectives: Any,
        constraint_violations: Any | None = None,
        *,
        candidates: Sequence[Sequence[T]] | None = None,
    ) -> None: ...
    @property
    def generation(self) -> int: ...
    @property
    def eval_count(self) -> int: ...
    @property
    def population(self) -> list[list[T]]: ...
    @property
    def objectives(self) -> list[list[float]]: ...
    @property
    def ranks(self) -> list[int]: ...
    @property
    def constraint_violations(self) -> list[float] | None: ...
    @property
    def pareto_front(self) -> tuple[list[list[T]], list[list[float]]]: ...
    def result(self) -> ParetoResult[T]: ...
    def to_bytes(self) -> bytes: ...


class BaseSolver(ABC, Generic[T]):  # pragma: no cover
    """Abstract base class shared by :class:`DiscreteGA`, :class:`ContinuousGA`, and :class:`MixedGA`."""

    @abstractmethod
    def session(
        self,
        *,
        fitness: Callable[[list[T]], float] | None = None,
        fitness_batch: Callable[[list[list[T]]], Iterable[float]] | None = None,
        fitness_expr: ExprLike | None = None,
        init_pop: bool = True,
        constraints: Callable[[list[T]], Sequence[float]] | None = None,
        constraints_batch: Callable[[list[list[T]]], Iterable[Iterable[float]]]
        | None = None,
        constraints_expr: Sequence[ExprLike] | None = None,
        initial_population: Sequence[Sequence[T]] | None = None,
        eq_constraints: Callable[[list[T]], Sequence[float]] | None = None,
        eq_constraints_batch: Callable[[list[list[T]]], Iterable[Iterable[float]]]
        | None = None,
        eq_constraints_expr: Sequence[ExprLike] | None = None,
        repair: Callable[[list[T]], Sequence[T]] | None = None,
        evaluate: Callable[[list[T]], Any] | None = None,
        evaluate_batch: Callable[[list[list[T]]], Any] | None = None,
    ) -> Session[T]:
        """Create a stateful generation-by-generation optimization session."""

    @abstractmethod
    def fit(
        self,
        *,
        fitness: Callable[[list[T]], float] | None = None,
        fitness_batch: Callable[[list[list[T]]], Iterable[float]] | None = None,
        fitness_expr: ExprLike | None = None,
        on_generation: Callable[[int, float], bool | None] | None = None,
        constraints: Callable[[list[T]], Sequence[float]] | None = None,
        constraints_batch: Callable[[list[list[T]]], Iterable[Iterable[float]]]
        | None = None,
        constraints_expr: Sequence[ExprLike] | None = None,
        initial_population: Sequence[Sequence[T]] | None = None,
        eq_constraints: Callable[[list[T]], Sequence[float]] | None = None,
        eq_constraints_batch: Callable[[list[list[T]]], Iterable[Iterable[float]]]
        | None = None,
        eq_constraints_expr: Sequence[ExprLike] | None = None,
        repair: Callable[[list[T]], Sequence[T]] | None = None,
        evaluate: Callable[[list[T]], Any] | None = None,
        evaluate_batch: Callable[[list[list[T]]], Any] | None = None,
    ) -> BaseResult[T]:
        """Run single-objective optimization and return the final result."""

    @abstractmethod
    def fit_multi(
        self,
        *,
        objectives: Callable[[list[T]], Sequence[float]] | None = None,
        objectives_batch: Callable[[list[list[T]]], Iterable[Iterable[float]]]
        | None = None,
        objectives_expr: Sequence[ExprLike] | None = None,
        on_generation: Callable[[int, int], bool | None] | None = None,
        constraints: Callable[[list[T]], Sequence[float]] | None = None,
        constraints_batch: Callable[[list[list[T]]], Iterable[Iterable[float]]]
        | None = None,
        constraints_expr: Sequence[ExprLike] | None = None,
        initial_population: Sequence[Sequence[T]] | None = None,
        eq_constraints: Callable[[list[T]], Sequence[float]] | None = None,
        eq_constraints_batch: Callable[[list[list[T]]], Iterable[Iterable[float]]]
        | None = None,
        eq_constraints_expr: Sequence[ExprLike] | None = None,
        repair: Callable[[list[T]], Sequence[T]] | None = None,
        algorithm: str = "nsga2",
        n_partitions: int = 12,
        evaluate: Callable[[list[T]], Any] | None = None,
        evaluate_batch: Callable[[list[list[T]]], Any] | None = None,
    ) -> ParetoResult[T]:
        """Run multi-objective optimization and return a :class:`ParetoResult`."""

    @abstractmethod
    def ask_tell(
        self,
        *,
        initial_population: Sequence[Sequence[T]] | None = None,
    ) -> AskTell[T]:
        """Create a callback-free, picklable single-objective ask-tell engine."""

    @abstractmethod
    def ask_tell_multi(
        self,
        *,
        algorithm: str = "nsga2",
        n_partitions: int = 12,
        initial_population: Sequence[Sequence[T]] | None = None,
    ) -> MultiAskTell[T]:
        """Create a callback-free, picklable multi-objective ask-tell engine."""


@dataclass
class DiscreteResult(BaseResult[int]):
    """Result returned by :meth:`DiscreteGA.fit`."""

    @property
    def best_individual(self) -> list[int]:
        """Best (feasible-first) individual in ``population``."""
        return self.top_n(1, min_diff=0)[0][0]

    @property
    def best_score(self) -> float:
        """Best (feasible-first) score in ``scores``."""
        return self.top_n(1, min_diff=0)[1][0]

    def top_n(
        self, n: int, min_diff: int = 1, *, by_set: bool = False
    ) -> tuple[list[list[int]], list[float]]:
        """Return up to ``n`` diverse top-scoring individuals sorted descending.

        Args:
            n: Maximum number of individuals to return.
            min_diff: Minimum number of differing gene positions (Hamming distance)
                required between each selected individual and previously selected
                ones, or differing set elements when ``by_set=True``. Set to ``0``
                to disable diversity filtering.
            by_set: If True, measure diversity by set difference ``len(set(a) - set(b))``
                (order-invariant subset selection) instead of positional Hamming distance.

        Returns:
            A ``(individuals, scores)`` tuple ordered from highest to lowest score.
        """
        sorted_idx = _ranked_indices(
            self.scores, self.constraint_violations, self.minimize
        )
        if min_diff <= 0:
            selected = sorted_idx[:n]
        elif by_set:
            selected = []
            selected_sets: list[frozenset[int]] = []
            for idx in sorted_idx:
                gene_set = frozenset(self.population[idx])
                if all(len(gene_set - s) >= min_diff for s in selected_sets):
                    selected.append(idx)
                    selected_sets.append(gene_set)
                    if len(selected) == n:
                        break
        else:
            selected = []
            for idx in sorted_idx:
                cand = self.population[idx]
                if all(
                    sum(a != b for a, b in zip(cand, self.population[prev])) >= min_diff
                    for prev in selected
                ):
                    selected.append(idx)
                    if len(selected) == n:
                        break
        return (
            [self.population[i] for i in selected],
            [self.scores[i] for i in selected],
        )


class DiscreteGA(BaseSolver[int]):
    """Discrete integer genetic algorithm solver backed by PyO3 + Rayon Rust."""

    def __init__(
        self,
        slots: Sequence[Sequence[int]],
        config: DiscreteConfig | None = None,
    ) -> None:
        """Initialize the solver with per-gene candidate domains and config.

        Args:
            slots: Candidate integer values for each gene position. Each inner
                sequence defines the allowed values at that index.
            config: Optional :class:`DiscreteConfig` controlling population, operators,
                restarts, and parallelism. Uses ``DiscreteConfig()`` defaults if omitted.
        """
        self.slots: list[list[int]] = [list(s) for s in slots]
        self.config: DiscreteConfig = config or DiscreteConfig()

    def _validate_fitness_args(
        self,
        fitness: Callable[[list[int]], float] | None,
        fitness_batch: Callable[[list[list[int]]], Iterable[float]] | None,
        fitness_expr: ExprLike | None,
        fitness_capsule: Any | None,
    ) -> tuple[Any, ...] | None:
        provided = sum(
            x is not None
            for x in (fitness, fitness_batch, fitness_expr, fitness_capsule)
        )
        if provided != 1:
            raise ValueError(
                "Provide exactly one of fitness, fitness_batch, "
                "fitness_expr, or fitness_capsule"
            )
        return _expr_node(fitness_expr) if fitness_expr is not None else None

    def session(
        self,
        *,
        fitness: Callable[[list[int]], float] | None = None,
        fitness_batch: Callable[[list[list[int]]], Iterable[float]] | None = None,
        fitness_expr: ExprLike | None = None,
        fitness_capsule: Any | None = None,
        init_pop: bool = True,
        constraints: Callable[[list[int]], Sequence[float]] | None = None,
        constraints_batch: Callable[[list[list[int]]], Iterable[Iterable[float]]]
        | None = None,
        constraints_expr: Sequence[ExprLike] | None = None,
        initial_population: Sequence[Sequence[int]] | None = None,
        eq_constraints: Callable[[list[int]], Sequence[float]] | None = None,
        eq_constraints_batch: Callable[[list[list[int]]], Iterable[Iterable[float]]]
        | None = None,
        eq_constraints_expr: Sequence[ExprLike] | None = None,
        repair: Callable[[list[int]], Sequence[int]] | None = None,
        evaluate: Callable[[list[int]], Any] | None = None,
        evaluate_batch: Callable[[list[list[int]]], Any] | None = None,
    ) -> GASession:
        """Create a stateful Rust :class:`GASession` for step-by-step control.

        Exposes ``create_random_pop()``, ``breed()``, ``mutate()``,
        ``evaluate()``, ``step()``, ``add_random_pop()``, ``population``,
        ``scores``, ``constraint_violations``, ``best_score``, and
        ``best_individual`` without copying the population across FFI between steps.
        """
        if evaluate is not None or evaluate_batch is not None:
            (
                fitness,
                fitness_batch,
                constraints,
                constraints_batch,
                eq_constraints,
                eq_constraints_batch,
            ) = _adapt_evaluate_args(
                evaluate,
                evaluate_batch,
                (
                    fitness,
                    fitness_batch,
                    fitness_expr,
                    fitness_capsule,
                    constraints,
                    constraints_batch,
                    constraints_expr,
                    eq_constraints,
                    eq_constraints_batch,
                    eq_constraints_expr,
                ),
            )
        expr_node = self._validate_fitness_args(
            fitness, fitness_batch, fitness_expr, fitness_capsule
        )
        c_nodes = _validate_constraint_args(
            constraints, constraints_batch, constraints_expr
        )
        eq_nodes = _validate_constraint_args(
            eq_constraints, eq_constraints_batch, eq_constraints_expr
        )
        init_pop_list = (
            [list(r) for r in initial_population]
            if initial_population is not None
            else None
        )
        return GASession(
            self.slots,
            self.config.n_pop,
            self.config.n_breed,
            self.config.n_mutate,
            self.config.unique,
            self.config.crossover,
            self.config.selection,
            self.config.tournament_k,
            self.config.max_swaps,
            self.config.seed,
            self.config.parallel_threshold,
            fitness_capsule,
            expr_node,
            fitness_batch,
            fitness,
            init_pop,
            c_nodes,
            constraints_batch,
            constraints,
            init_pop_list,
            self.config.minimize,
            eq_nodes,
            eq_constraints_batch,
            eq_constraints,
            self.config.eq_tol,
            repair,
            self.config.eliminate_duplicates,
        )

    def fit(
        self,
        *,
        fitness: Callable[[list[int]], float] | None = None,
        fitness_batch: Callable[[list[list[int]]], Iterable[float]] | None = None,
        fitness_expr: ExprLike | None = None,
        fitness_capsule: Any | None = None,
        on_generation: Callable[[int, float], bool | None] | None = None,
        constraints: Callable[[list[int]], Sequence[float]] | None = None,
        constraints_batch: Callable[[list[list[int]]], Iterable[Iterable[float]]]
        | None = None,
        constraints_expr: Sequence[ExprLike] | None = None,
        initial_population: Sequence[Sequence[int]] | None = None,
        eq_constraints: Callable[[list[int]], Sequence[float]] | None = None,
        eq_constraints_batch: Callable[[list[list[int]]], Iterable[Iterable[float]]]
        | None = None,
        eq_constraints_expr: Sequence[ExprLike] | None = None,
        repair: Callable[[list[int]], Sequence[int]] | None = None,
        evaluate: Callable[[list[int]], Any] | None = None,
        evaluate_batch: Callable[[list[list[int]]], Any] | None = None,
    ) -> DiscreteResult:
        """Run the genetic algorithm and return the final population and scores.

        Args:
            fitness: Per-individual Python callback ``(ind) -> float``.
            fitness_batch: Batched Python callback ``(population) -> scores``.
                ``population`` exposes a zero-copy 2D PEP 3118 buffer for
                ``np.asarray(population)`` and accepts 1D ``ndarray`` or sequence
                returns directly.
            fitness_expr: Declarative :class:`~gars.expr.Expr` compiled and
                evaluated natively in Rust.
            fitness_capsule: ``PyCapsule`` named ``"gars.batch_scorer"`` wrapping
                a native C/Rust ``CapsuleScorer`` (e.g. via ``gars-capsule``).
            on_generation: Optional callback ``(gen, best_score) -> bool | None``.
            constraints: Per-individual inequality constraint ``(ind) -> [g1, ...]``
                where ``g(x) <= 0`` is feasible.
            constraints_batch: Batched inequality constraint callback.
            constraints_expr: Sequence of :class:`~gars.expr.Expr` inequality constraints.
            initial_population: Optional seed individuals to warm-start the run.
            eq_constraints: Per-individual equality constraint ``(ind) -> [h1, ...]``
                where ``|h(x)| <= eq_tol`` is feasible.
            eq_constraints_batch: Batched equality constraint callback.
            eq_constraints_expr: Sequence of :class:`~gars.expr.Expr` equality constraints.
            repair: Optional callback ``(ind) -> repaired_ind`` applied after
                initialization and mutation.
            evaluate: Combined per-individual callback returning ``(score, g)``
                or ``(score, g, h)`` in a single pass.
            evaluate_batch: Combined batched callback returning ``(scores, g)``
                or ``(scores, g, h)`` in a single pass.

        Returns:
            A :class:`DiscreteResult` containing ``population``, ``scores``,
            ``history``, ``is_feasible``, and ``constraint_violations``.
        """
        if evaluate is not None or evaluate_batch is not None:
            (
                fitness,
                fitness_batch,
                constraints,
                constraints_batch,
                eq_constraints,
                eq_constraints_batch,
            ) = _adapt_evaluate_args(
                evaluate,
                evaluate_batch,
                (
                    fitness,
                    fitness_batch,
                    fitness_expr,
                    fitness_capsule,
                    constraints,
                    constraints_batch,
                    constraints_expr,
                    eq_constraints,
                    eq_constraints_batch,
                    eq_constraints_expr,
                ),
            )
        expr_node = self._validate_fitness_args(
            fitness, fitness_batch, fitness_expr, fitness_capsule
        )
        c_nodes = _validate_constraint_args(
            constraints, constraints_batch, constraints_expr
        )
        eq_nodes = _validate_constraint_args(
            eq_constraints, eq_constraints_batch, eq_constraints_expr
        )
        init_pop_list = (
            [list(r) for r in initial_population]
            if initial_population is not None
            else None
        )
        pop, scores, cvs, history = run_ga(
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
            expr_node,
            fitness_batch,
            fitness,
            on_generation,
            c_nodes,
            constraints_batch,
            constraints,
            self.config.patience,
            self.config.tol,
            self.config.target_score,
            init_pop_list,
            self.config.minimize,
            eq_nodes,
            eq_constraints_batch,
            eq_constraints,
            self.config.eq_tol,
            repair,
            self.config.max_time,
            self.config.max_evals,
            self.config.eliminate_duplicates,
        )
        return DiscreteResult(
            population=pop,
            scores=scores,
            constraint_violations=cvs,
            history=history,
            minimize=self.config.minimize,
        )

    def fit_multi(
        self,
        *,
        objectives: Callable[[list[int]], Sequence[float]] | None = None,
        objectives_batch: Callable[[list[list[int]]], Iterable[Iterable[float]]]
        | None = None,
        objectives_expr: Sequence[ExprLike] | None = None,
        objectives_capsule: Any | None = None,
        on_generation: Callable[[int, int], bool | None] | None = None,
        constraints: Callable[[list[int]], Sequence[float]] | None = None,
        constraints_batch: Callable[[list[list[int]]], Iterable[Iterable[float]]]
        | None = None,
        constraints_expr: Sequence[ExprLike] | None = None,
        initial_population: Sequence[Sequence[int]] | None = None,
        eq_constraints: Callable[[list[int]], Sequence[float]] | None = None,
        eq_constraints_batch: Callable[[list[list[int]]], Iterable[Iterable[float]]]
        | None = None,
        eq_constraints_expr: Sequence[ExprLike] | None = None,
        repair: Callable[[list[int]], Sequence[int]] | None = None,
        algorithm: str = "nsga2",
        n_partitions: int = 12,
        evaluate: Callable[[list[int]], Any] | None = None,
        evaluate_batch: Callable[[list[list[int]]], Any] | None = None,
    ) -> ParetoResult[int]:
        """Run multi-objective NSGA-II, NSGA-III, or MOEA/D and return a :class:`ParetoResult`."""
        _validate_multi_args(algorithm, n_partitions)
        if evaluate is not None or evaluate_batch is not None:
            (
                objectives,
                objectives_batch,
                constraints,
                constraints_batch,
                eq_constraints,
                eq_constraints_batch,
            ) = _adapt_evaluate_args(
                evaluate,
                evaluate_batch,
                (
                    objectives,
                    objectives_batch,
                    objectives_expr,
                    objectives_capsule,
                    constraints,
                    constraints_batch,
                    constraints_expr,
                    eq_constraints,
                    eq_constraints_batch,
                    eq_constraints_expr,
                ),
            )
        expr_nodes = _validate_objectives_args(
            objectives, objectives_batch, objectives_expr, objectives_capsule
        )
        c_nodes = _validate_constraint_args(
            constraints, constraints_batch, constraints_expr
        )
        eq_nodes = _validate_constraint_args(
            eq_constraints, eq_constraints_batch, eq_constraints_expr
        )
        init_pop_list = (
            [list(r) for r in initial_population]
            if initial_population is not None
            else None
        )
        pop, objs, ranks, cvs = run_discrete_nsga2(
            self.slots,
            self.config.n_pop,
            self.config.n_gen,
            self.config.n_breed,
            self.config.n_mutate,
            self.config.unique,
            self.config.crossover,
            self.config.max_swaps,
            self.config.seed,
            self.config.parallel_threshold,
            expr_nodes,
            objectives_batch,
            objectives,
            on_generation,
            c_nodes,
            constraints_batch,
            constraints,
            init_pop_list,
            self.config.minimize,
            eq_nodes,
            eq_constraints_batch,
            eq_constraints,
            self.config.eq_tol,
            repair,
            algorithm,
            n_partitions,
            self.config.max_time,
            self.config.max_evals,
            self.config.eliminate_duplicates,
            objectives_capsule,
        )
        return ParetoResult(
            population=pop,
            objectives=objs,
            ranks=ranks,
            constraint_violations=cvs,
            minimize=self.config.minimize,
        )

    def ask_tell(
        self,
        *,
        initial_population: Sequence[Sequence[int]] | None = None,
    ) -> DiscreteAskTell:
        """Create a callback-free, picklable :class:`DiscreteAskTell` optimizer."""
        init_pop_list = (
            [list(r) for r in initial_population]
            if initial_population is not None
            else None
        )
        return DiscreteAskTell(
            self.slots,
            self.config.n_pop,
            self.config.n_breed,
            self.config.n_mutate,
            self.config.unique,
            self.config.crossover,
            self.config.selection,
            self.config.tournament_k,
            self.config.max_swaps,
            self.config.seed,
            self.config.parallel_threshold,
            self.config.minimize,
            self.config.eliminate_duplicates,
            init_pop_list,
        )

    def ask_tell_multi(
        self,
        *,
        algorithm: str = "nsga2",
        n_partitions: int = 12,
        initial_population: Sequence[Sequence[int]] | None = None,
    ) -> DiscreteMultiAskTell:
        """Create a callback-free, picklable :class:`DiscreteMultiAskTell` optimizer."""
        _validate_multi_args(algorithm, n_partitions)
        init_pop_list = (
            [list(r) for r in initial_population]
            if initial_population is not None
            else None
        )
        return DiscreteMultiAskTell(
            self.slots,
            self.config.n_pop,
            self.config.n_breed,
            self.config.n_mutate,
            self.config.unique,
            self.config.crossover,
            self.config.max_swaps,
            self.config.seed,
            self.config.parallel_threshold,
            self.config.minimize,
            self.config.eliminate_duplicates,
            algorithm,
            n_partitions,
            init_pop_list,
        )


GA = DiscreteGA
GAConfig = DiscreteConfig
GAResult = DiscreteResult


@dataclass
class ContinuousConfig(BaseConfig):
    """Configuration for continuous optimization runs (:class:`ContinuousGA`).

    Attributes:
        algorithm: Continuous solver (``"ga"``, ``"pso"``, ``"cmaes"``, or ``"sep-cmaes"``).
        pso_topology: PSO neighborhood topology (``"gbest"`` or ``"lbest"``).
        crossover: Crossover operator (``"sbx"``, ``"blend"``, ``"uniform"``, or ``"de"``).
        mutation: Mutation operator (``"gaussian"`` or ``"polynomial"``).
        mutation_sigma: Gaussian std dev (or CMA-ES initial normalized step size) as a fraction of ``(high - low)``.
    """

    crossover: str = "sbx"
    mutation: str = "gaussian"
    mutation_sigma: float = 0.1
    algorithm: str = "ga"
    pso_topology: str = "gbest"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.crossover not in ("sbx", "blend", "uniform", "de"):
            raise ValueError(f"Unsupported crossover: {self.crossover!r}")
        if self.mutation not in ("gaussian", "polynomial"):
            raise ValueError(f"Unsupported mutation: {self.mutation!r}")
        if not math.isfinite(self.mutation_sigma) or self.mutation_sigma <= 0.0:
            raise ValueError("mutation_sigma must be > 0 and finite")
        if self.algorithm not in ("ga", "pso", "cmaes", "sep-cmaes"):
            raise ValueError(f"Unsupported continuous algorithm: {self.algorithm!r}")
        if self.pso_topology not in ("gbest", "lbest"):
            raise ValueError(f"Unsupported pso_topology: {self.pso_topology!r}")


@dataclass
class ContinuousResult(BaseResult[float]):
    """Result returned by :meth:`ContinuousGA.fit`."""


class ContinuousGA(BaseSolver[float]):
    """Continuous (floating-point) genetic algorithm solver backed by Rust."""

    def __init__(
        self,
        bounds: Sequence[tuple[float, float]],
        config: ContinuousConfig | None = None,
    ) -> None:
        self.bounds: list[tuple[float, float]] = [
            (float(lo), float(hi)) for lo, hi in bounds
        ]
        self.config: ContinuousConfig = config or ContinuousConfig()

    def session(
        self,
        *,
        fitness: Callable[[list[float]], float] | None = None,
        fitness_batch: Callable[[list[list[float]]], Iterable[float]] | None = None,
        fitness_expr: ExprLike | None = None,
        fitness_capsule: Any | None = None,
        init_pop: bool = True,
        constraints: Callable[[list[float]], Sequence[float]] | None = None,
        constraints_batch: Callable[[list[list[float]]], Iterable[Iterable[float]]]
        | None = None,
        constraints_expr: Sequence[ExprLike] | None = None,
        initial_population: Sequence[Sequence[float]] | None = None,
        eq_constraints: Callable[[list[float]], Sequence[float]] | None = None,
        eq_constraints_batch: Callable[[list[list[float]]], Iterable[Iterable[float]]]
        | None = None,
        eq_constraints_expr: Sequence[ExprLike] | None = None,
        repair: Callable[[list[float]], Sequence[float]] | None = None,
        evaluate: Callable[[list[float]], Any] | None = None,
        evaluate_batch: Callable[[list[list[float]]], Any] | None = None,
    ) -> ContinuousSession:
        """Create a stateful Rust :class:`ContinuousSession` for step-by-step control.

        Exposes ``create_random_pop()``, ``breed()``, ``mutate()``,
        ``evaluate()``, ``step()``, ``add_random_pop()``, ``population``,
        ``scores``, ``constraint_violations``, ``best_score``, and
        ``best_individual`` without copying the population across FFI between steps.
        """
        if evaluate is not None or evaluate_batch is not None:
            (
                fitness,
                fitness_batch,
                constraints,
                constraints_batch,
                eq_constraints,
                eq_constraints_batch,
            ) = _adapt_evaluate_args(
                evaluate,
                evaluate_batch,
                (
                    fitness,
                    fitness_batch,
                    fitness_expr,
                    fitness_capsule,
                    constraints,
                    constraints_batch,
                    constraints_expr,
                    eq_constraints,
                    eq_constraints_batch,
                    eq_constraints_expr,
                ),
            )
        expr_node = _validate_real_fitness_args(
            fitness, fitness_batch, fitness_expr, fitness_capsule
        )
        c_nodes = _validate_constraint_args(
            constraints, constraints_batch, constraints_expr
        )
        eq_nodes = _validate_constraint_args(
            eq_constraints, eq_constraints_batch, eq_constraints_expr
        )
        init_pop_list = _coerce_float_population(initial_population)
        return ContinuousSession(
            self.bounds,
            self.config.n_pop,
            self.config.n_breed,
            self.config.n_mutate,
            self.config.crossover,
            self.config.selection,
            self.config.tournament_k,
            self.config.mutation_sigma,
            self.config.seed,
            self.config.parallel_threshold,
            expr_node,
            fitness_batch,
            fitness,
            init_pop,
            c_nodes,
            constraints_batch,
            constraints,
            self.config.mutation,
            init_pop_list,
            self.config.minimize,
            eq_nodes,
            eq_constraints_batch,
            eq_constraints,
            self.config.eq_tol,
            repair,
            self.config.eliminate_duplicates,
            fitness_capsule,
        )

    def fit(
        self,
        *,
        fitness: Callable[[list[float]], float] | None = None,
        fitness_batch: Callable[[list[list[float]]], Iterable[float]] | None = None,
        fitness_expr: ExprLike | None = None,
        fitness_capsule: Any | None = None,
        on_generation: Callable[[int, float], bool | None] | None = None,
        constraints: Callable[[list[float]], Sequence[float]] | None = None,
        constraints_batch: Callable[[list[list[float]]], Iterable[Iterable[float]]]
        | None = None,
        constraints_expr: Sequence[ExprLike] | None = None,
        initial_population: Sequence[Sequence[float]] | None = None,
        eq_constraints: Callable[[list[float]], Sequence[float]] | None = None,
        eq_constraints_batch: Callable[[list[list[float]]], Iterable[Iterable[float]]]
        | None = None,
        eq_constraints_expr: Sequence[ExprLike] | None = None,
        repair: Callable[[list[float]], Sequence[float]] | None = None,
        evaluate: Callable[[list[float]], Any] | None = None,
        evaluate_batch: Callable[[list[list[float]]], Any] | None = None,
    ) -> ContinuousResult:
        """Run the continuous solver and return the final population and scores.

        Args:
            fitness: Per-individual Python callback ``(ind) -> float``.
            fitness_batch: Batched Python callback ``(population) -> scores``.
                ``population`` exposes a zero-copy 2D PEP 3118 buffer for
                ``np.asarray(population)`` and accepts 1D ``ndarray`` or sequence
                returns directly.
            fitness_expr: Declarative :class:`~gars.expr.Expr` compiled and
                evaluated natively in Rust.
            fitness_capsule: ``PyCapsule`` named ``"gars.real_batch_scorer"``
                wrapping a native C/Rust ``RealCapsuleScorer``.
            on_generation: Optional callback ``(gen, best_score) -> bool | None``.
            constraints: Per-individual inequality constraint ``(ind) -> [g1, ...]``
                where ``g(x) <= 0`` is feasible.
            constraints_batch: Batched inequality constraint callback.
            constraints_expr: Sequence of :class:`~gars.expr.Expr` inequality constraints.
            initial_population: Optional seed individuals to warm-start the run.
            eq_constraints: Per-individual equality constraint ``(ind) -> [h1, ...]``
                where ``|h(x)| <= eq_tol`` is feasible.
            eq_constraints_batch: Batched equality constraint callback.
            eq_constraints_expr: Sequence of :class:`~gars.expr.Expr` equality constraints.
            repair: Optional callback ``(ind) -> repaired_ind``.
            evaluate: Combined per-individual callback returning ``(score, g)``
                or ``(score, g, h)`` in a single pass.
            evaluate_batch: Combined batched callback returning ``(scores, g)``
                or ``(scores, g, h)`` in a single pass.

        Returns:
            A :class:`ContinuousResult` with ``best_individual``, ``best_score``,
            ``history``, ``is_feasible``, and ``constraint_violations``.
        """
        if evaluate is not None or evaluate_batch is not None:
            (
                fitness,
                fitness_batch,
                constraints,
                constraints_batch,
                eq_constraints,
                eq_constraints_batch,
            ) = _adapt_evaluate_args(
                evaluate,
                evaluate_batch,
                (
                    fitness,
                    fitness_batch,
                    fitness_expr,
                    fitness_capsule,
                    constraints,
                    constraints_batch,
                    constraints_expr,
                    eq_constraints,
                    eq_constraints_batch,
                    eq_constraints_expr,
                ),
            )
        expr_node = _validate_real_fitness_args(
            fitness, fitness_batch, fitness_expr, fitness_capsule
        )
        c_nodes = _validate_constraint_args(
            constraints, constraints_batch, constraints_expr
        )
        eq_nodes = _validate_constraint_args(
            eq_constraints, eq_constraints_batch, eq_constraints_expr
        )
        init_pop_list = _coerce_float_population(initial_population)
        pop, scores, cvs, history = run_real_ga(
            self.bounds,
            self.config.n_pop,
            self.config.n_gen,
            self.config.n_breed,
            self.config.n_mutate,
            self.config.n_compound,
            self.config.crossover,
            self.config.selection,
            self.config.tournament_k,
            self.config.mutation_sigma,
            self.config.seed,
            self.config.parallel_threshold,
            expr_node,
            fitness_batch,
            fitness,
            on_generation,
            c_nodes,
            constraints_batch,
            constraints,
            self.config.mutation,
            self.config.patience,
            self.config.tol,
            self.config.target_score,
            init_pop_list,
            self.config.minimize,
            eq_nodes,
            eq_constraints_batch,
            eq_constraints,
            self.config.eq_tol,
            repair,
            self.config.algorithm,
            self.config.max_time,
            self.config.max_evals,
            self.config.eliminate_duplicates,
            self.config.pso_topology,
            fitness_capsule,
        )
        return ContinuousResult(
            population=pop,
            scores=scores,
            constraint_violations=cvs,
            history=history,
            minimize=self.config.minimize,
        )

    def fit_multi(
        self,
        *,
        objectives: Callable[[list[float]], Sequence[float]] | None = None,
        objectives_batch: Callable[[list[list[float]]], Iterable[Iterable[float]]]
        | None = None,
        objectives_expr: Sequence[ExprLike] | None = None,
        objectives_capsule: Any | None = None,
        on_generation: Callable[[int, int], bool | None] | None = None,
        constraints: Callable[[list[float]], Sequence[float]] | None = None,
        constraints_batch: Callable[[list[list[float]]], Iterable[Iterable[float]]]
        | None = None,
        constraints_expr: Sequence[ExprLike] | None = None,
        initial_population: Sequence[Sequence[float]] | None = None,
        eq_constraints: Callable[[list[float]], Sequence[float]] | None = None,
        eq_constraints_batch: Callable[[list[list[float]]], Iterable[Iterable[float]]]
        | None = None,
        eq_constraints_expr: Sequence[ExprLike] | None = None,
        repair: Callable[[list[float]], Sequence[float]] | None = None,
        algorithm: str = "nsga2",
        n_partitions: int = 12,
        evaluate: Callable[[list[float]], Any] | None = None,
        evaluate_batch: Callable[[list[list[float]]], Any] | None = None,
    ) -> ParetoResult[float]:
        """Run multi-objective NSGA-II, NSGA-III, or MOEA/D and return a :class:`ParetoResult`."""
        _validate_multi_args(algorithm, n_partitions)
        if evaluate is not None or evaluate_batch is not None:
            (
                objectives,
                objectives_batch,
                constraints,
                constraints_batch,
                eq_constraints,
                eq_constraints_batch,
            ) = _adapt_evaluate_args(
                evaluate,
                evaluate_batch,
                (
                    objectives,
                    objectives_batch,
                    objectives_expr,
                    objectives_capsule,
                    constraints,
                    constraints_batch,
                    constraints_expr,
                    eq_constraints,
                    eq_constraints_batch,
                    eq_constraints_expr,
                ),
            )
        expr_nodes = _validate_objectives_args(
            objectives, objectives_batch, objectives_expr, objectives_capsule
        )
        c_nodes = _validate_constraint_args(
            constraints, constraints_batch, constraints_expr
        )
        eq_nodes = _validate_constraint_args(
            eq_constraints, eq_constraints_batch, eq_constraints_expr
        )
        init_pop_list = _coerce_float_population(initial_population)
        pop, objs, ranks, cvs = run_continuous_nsga2(
            self.bounds,
            self.config.n_pop,
            self.config.n_gen,
            self.config.n_breed,
            self.config.n_mutate,
            self.config.crossover,
            self.config.mutation_sigma,
            self.config.seed,
            self.config.parallel_threshold,
            expr_nodes,
            objectives_batch,
            objectives,
            on_generation,
            c_nodes,
            constraints_batch,
            constraints,
            self.config.mutation,
            init_pop_list,
            self.config.minimize,
            eq_nodes,
            eq_constraints_batch,
            eq_constraints,
            self.config.eq_tol,
            repair,
            algorithm,
            n_partitions,
            self.config.max_time,
            self.config.max_evals,
            self.config.eliminate_duplicates,
            objectives_capsule,
        )
        return ParetoResult(
            population=pop,
            objectives=objs,
            ranks=ranks,
            constraint_violations=cvs,
            minimize=self.config.minimize,
        )

    def ask_tell(
        self,
        *,
        initial_population: Sequence[Sequence[float]] | None = None,
    ) -> ContinuousAskTell:
        """Create a callback-free, picklable :class:`ContinuousAskTell` optimizer.

        Supports ``algorithm`` in ``("ga", "pso", "cmaes", "sep-cmaes")``.
        """
        init_pop_list = _coerce_float_population(initial_population)
        return ContinuousAskTell(
            self.bounds,
            self.config.n_pop,
            self.config.n_breed,
            self.config.n_mutate,
            self.config.n_compound,
            self.config.crossover,
            self.config.selection,
            self.config.tournament_k,
            self.config.mutation,
            self.config.mutation_sigma,
            self.config.algorithm,
            self.config.pso_topology,
            self.config.seed,
            self.config.parallel_threshold,
            self.config.minimize,
            self.config.eliminate_duplicates,
            self.config.tol,
            init_pop_list,
        )

    def ask_tell_multi(
        self,
        *,
        algorithm: str = "nsga2",
        n_partitions: int = 12,
        initial_population: Sequence[Sequence[float]] | None = None,
    ) -> ContinuousMultiAskTell:
        """Create a callback-free, picklable :class:`ContinuousMultiAskTell` optimizer."""
        _validate_multi_args(algorithm, n_partitions)
        init_pop_list = _coerce_float_population(initial_population)
        return ContinuousMultiAskTell(
            self.bounds,
            self.config.n_pop,
            self.config.n_breed,
            self.config.n_mutate,
            self.config.crossover,
            self.config.mutation,
            self.config.mutation_sigma,
            self.config.seed,
            self.config.parallel_threshold,
            self.config.minimize,
            self.config.eliminate_duplicates,
            algorithm,
            n_partitions,
            init_pop_list,
        )


@dataclass
class MixedConfig(ContinuousConfig):
    """Configuration for mixed-variable GA runs (:class:`MixedGA`).

    Continuous genes use ``crossover`` (``"sbx"``, ``"blend"``, ``"uniform"``, ``"de"``),
    ``mutation`` (``"gaussian"``, ``"polynomial"``), and ``mutation_sigma``.
    Discrete genes automatically use uniform crossover and random-choice mutation.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.algorithm != "ga":
            raise ValueError(
                f"MixedGA only supports algorithm='ga', got {self.algorithm!r}"
            )


@dataclass
class MixedResult(BaseResult[int | float]):
    """Result returned by :meth:`MixedGA.fit`."""


def _normalize_mixed_variables(
    variables: Sequence[tuple[float, float] | Sequence[int]],
) -> list[tuple[float, float] | list[int]]:
    normalized: list[tuple[float, float] | list[int]] = []
    for v in variables:
        if isinstance(v, tuple):
            if len(v) != 2:
                raise ValueError(
                    "Continuous variable tuple must have length 2: (low, high)"
                )
            normalized.append((float(v[0]), float(v[1])))
        else:
            normalized.append(list(v))
    return normalized


class MixedGA(BaseSolver[int | float]):
    """Mixed-variable (discrete + continuous) genetic algorithm solver backed by Rust.

    Each entry in ``variables`` may be:
      - a ``(low, high)`` tuple for a continuous floating-point gene, or
      - a sequence of candidate ``int`` values (e.g. ``[0, 1]`` or ``range(5)``)
        for a discrete integer gene.
    """

    def __init__(
        self,
        variables: Sequence[tuple[float, float] | Sequence[int]],
        config: MixedConfig | None = None,
    ) -> None:
        self.variables: list[tuple[float, float] | list[int]] = (
            _normalize_mixed_variables(variables)
        )
        self.config: MixedConfig = config or MixedConfig()

    def session(
        self,
        *,
        fitness: Callable[[list[int | float]], float] | None = None,
        fitness_batch: Callable[[list[list[int | float]]], Iterable[float]]
        | None = None,
        fitness_expr: ExprLike | None = None,
        init_pop: bool = True,
        constraints: Callable[[list[int | float]], Sequence[float]] | None = None,
        constraints_batch: Callable[
            [list[list[int | float]]], Iterable[Iterable[float]]
        ]
        | None = None,
        constraints_expr: Sequence[ExprLike] | None = None,
        initial_population: Sequence[Sequence[int | float]] | None = None,
        eq_constraints: Callable[[list[int | float]], Sequence[float]] | None = None,
        eq_constraints_batch: Callable[
            [list[list[int | float]]], Iterable[Iterable[float]]
        ]
        | None = None,
        eq_constraints_expr: Sequence[ExprLike] | None = None,
        repair: Callable[[list[int | float]], Sequence[int | float]] | None = None,
        evaluate: Callable[[list[int | float]], Any] | None = None,
        evaluate_batch: Callable[[list[list[int | float]]], Any] | None = None,
    ) -> MixedSession:
        """Create a stateful Rust :class:`MixedSession` for step-by-step control.

        Exposes ``create_random_pop()``, ``breed()``, ``mutate()``,
        ``evaluate()``, ``step()``, ``add_random_pop()``, ``population``,
        ``scores``, ``constraint_violations``, ``best_score``, and
        ``best_individual`` while preserving ``int`` vs ``float`` gene types.
        """
        if evaluate is not None or evaluate_batch is not None:
            (
                fitness,
                fitness_batch,
                constraints,
                constraints_batch,
                eq_constraints,
                eq_constraints_batch,
            ) = _adapt_evaluate_args(
                evaluate,
                evaluate_batch,
                (
                    fitness,
                    fitness_batch,
                    fitness_expr,
                    constraints,
                    constraints_batch,
                    constraints_expr,
                    eq_constraints,
                    eq_constraints_batch,
                    eq_constraints_expr,
                ),
            )
        expr_node = _validate_real_fitness_args(fitness, fitness_batch, fitness_expr)
        c_nodes = _validate_constraint_args(
            constraints, constraints_batch, constraints_expr
        )
        eq_nodes = _validate_constraint_args(
            eq_constraints, eq_constraints_batch, eq_constraints_expr
        )
        init_pop_list = _coerce_float_population(initial_population)
        return MixedSession(
            self.variables,
            self.config.n_pop,
            self.config.n_breed,
            self.config.n_mutate,
            self.config.crossover,
            self.config.selection,
            self.config.tournament_k,
            self.config.mutation_sigma,
            self.config.seed,
            self.config.parallel_threshold,
            expr_node,
            fitness_batch,
            fitness,
            init_pop,
            c_nodes,
            constraints_batch,
            constraints,
            self.config.mutation,
            init_pop_list,
            self.config.minimize,
            eq_nodes,
            eq_constraints_batch,
            eq_constraints,
            self.config.eq_tol,
            repair,
            self.config.eliminate_duplicates,
        )

    def fit(
        self,
        *,
        fitness: Callable[[list[int | float]], float] | None = None,
        fitness_batch: Callable[[list[list[int | float]]], Iterable[float]]
        | None = None,
        fitness_expr: ExprLike | None = None,
        on_generation: Callable[[int, float], bool | None] | None = None,
        constraints: Callable[[list[int | float]], Sequence[float]] | None = None,
        constraints_batch: Callable[
            [list[list[int | float]]], Iterable[Iterable[float]]
        ]
        | None = None,
        constraints_expr: Sequence[ExprLike] | None = None,
        initial_population: Sequence[Sequence[int | float]] | None = None,
        eq_constraints: Callable[[list[int | float]], Sequence[float]] | None = None,
        eq_constraints_batch: Callable[
            [list[list[int | float]]], Iterable[Iterable[float]]
        ]
        | None = None,
        eq_constraints_expr: Sequence[ExprLike] | None = None,
        repair: Callable[[list[int | float]], Sequence[int | float]] | None = None,
        evaluate: Callable[[list[int | float]], Any] | None = None,
        evaluate_batch: Callable[[list[list[int | float]]], Any] | None = None,
    ) -> MixedResult:
        """Run the mixed-variable GA and return the final population and scores."""
        if evaluate is not None or evaluate_batch is not None:
            (
                fitness,
                fitness_batch,
                constraints,
                constraints_batch,
                eq_constraints,
                eq_constraints_batch,
            ) = _adapt_evaluate_args(
                evaluate,
                evaluate_batch,
                (
                    fitness,
                    fitness_batch,
                    fitness_expr,
                    constraints,
                    constraints_batch,
                    constraints_expr,
                    eq_constraints,
                    eq_constraints_batch,
                    eq_constraints_expr,
                ),
            )
        expr_node = _validate_real_fitness_args(fitness, fitness_batch, fitness_expr)
        c_nodes = _validate_constraint_args(
            constraints, constraints_batch, constraints_expr
        )
        eq_nodes = _validate_constraint_args(
            eq_constraints, eq_constraints_batch, eq_constraints_expr
        )
        init_pop_list = _coerce_float_population(initial_population)
        pop, scores, cvs, history = run_mixed_ga(
            self.variables,
            self.config.n_pop,
            self.config.n_gen,
            self.config.n_breed,
            self.config.n_mutate,
            self.config.n_compound,
            self.config.crossover,
            self.config.selection,
            self.config.tournament_k,
            self.config.mutation_sigma,
            self.config.seed,
            self.config.parallel_threshold,
            expr_node,
            fitness_batch,
            fitness,
            on_generation,
            c_nodes,
            constraints_batch,
            constraints,
            self.config.mutation,
            self.config.patience,
            self.config.tol,
            self.config.target_score,
            init_pop_list,
            self.config.minimize,
            eq_nodes,
            eq_constraints_batch,
            eq_constraints,
            self.config.eq_tol,
            repair,
            self.config.max_time,
            self.config.max_evals,
            self.config.eliminate_duplicates,
        )
        return MixedResult(
            population=pop,
            scores=scores,
            constraint_violations=cvs,
            history=history,
            minimize=self.config.minimize,
        )

    def fit_multi(
        self,
        *,
        objectives: Callable[[list[int | float]], Sequence[float]] | None = None,
        objectives_batch: Callable[[list[list[int | float]]], Iterable[Iterable[float]]]
        | None = None,
        objectives_expr: Sequence[ExprLike] | None = None,
        on_generation: Callable[[int, int], bool | None] | None = None,
        constraints: Callable[[list[int | float]], Sequence[float]] | None = None,
        constraints_batch: Callable[
            [list[list[int | float]]], Iterable[Iterable[float]]
        ]
        | None = None,
        constraints_expr: Sequence[ExprLike] | None = None,
        initial_population: Sequence[Sequence[int | float]] | None = None,
        eq_constraints: Callable[[list[int | float]], Sequence[float]] | None = None,
        eq_constraints_batch: Callable[
            [list[list[int | float]]], Iterable[Iterable[float]]
        ]
        | None = None,
        eq_constraints_expr: Sequence[ExprLike] | None = None,
        repair: Callable[[list[int | float]], Sequence[int | float]] | None = None,
        algorithm: str = "nsga2",
        n_partitions: int = 12,
        evaluate: Callable[[list[int | float]], Any] | None = None,
        evaluate_batch: Callable[[list[list[int | float]]], Any] | None = None,
    ) -> ParetoResult[int | float]:
        """Run multi-objective NSGA-II, NSGA-III, or MOEA/D and return a :class:`ParetoResult`."""
        _validate_multi_args(algorithm, n_partitions)
        if evaluate is not None or evaluate_batch is not None:
            (
                objectives,
                objectives_batch,
                constraints,
                constraints_batch,
                eq_constraints,
                eq_constraints_batch,
            ) = _adapt_evaluate_args(
                evaluate,
                evaluate_batch,
                (
                    objectives,
                    objectives_batch,
                    objectives_expr,
                    constraints,
                    constraints_batch,
                    constraints_expr,
                    eq_constraints,
                    eq_constraints_batch,
                    eq_constraints_expr,
                ),
            )
        expr_nodes = _validate_objectives_args(
            objectives, objectives_batch, objectives_expr
        )
        c_nodes = _validate_constraint_args(
            constraints, constraints_batch, constraints_expr
        )
        eq_nodes = _validate_constraint_args(
            eq_constraints, eq_constraints_batch, eq_constraints_expr
        )
        init_pop_list = _coerce_float_population(initial_population)
        pop, objs, ranks, cvs = run_mixed_nsga2(
            self.variables,
            self.config.n_pop,
            self.config.n_gen,
            self.config.n_breed,
            self.config.n_mutate,
            self.config.crossover,
            self.config.mutation_sigma,
            self.config.seed,
            self.config.parallel_threshold,
            expr_nodes,
            objectives_batch,
            objectives,
            on_generation,
            c_nodes,
            constraints_batch,
            constraints,
            self.config.mutation,
            init_pop_list,
            self.config.minimize,
            eq_nodes,
            eq_constraints_batch,
            eq_constraints,
            self.config.eq_tol,
            repair,
            algorithm,
            n_partitions,
            self.config.max_time,
            self.config.max_evals,
            self.config.eliminate_duplicates,
        )
        return ParetoResult(
            population=pop,
            objectives=objs,
            ranks=ranks,
            constraint_violations=cvs,
            minimize=self.config.minimize,
        )

    def ask_tell(
        self,
        *,
        initial_population: Sequence[Sequence[int | float]] | None = None,
    ) -> MixedAskTell:
        """Create a callback-free, picklable :class:`MixedAskTell` optimizer."""
        init_pop_list = _coerce_float_population(initial_population)
        return MixedAskTell(
            self.variables,
            self.config.n_pop,
            self.config.n_breed,
            self.config.n_mutate,
            self.config.crossover,
            self.config.selection,
            self.config.tournament_k,
            self.config.mutation,
            self.config.mutation_sigma,
            self.config.seed,
            self.config.parallel_threshold,
            self.config.minimize,
            self.config.eliminate_duplicates,
            init_pop_list,
        )

    def ask_tell_multi(
        self,
        *,
        algorithm: str = "nsga2",
        n_partitions: int = 12,
        initial_population: Sequence[Sequence[int | float]] | None = None,
    ) -> MixedMultiAskTell:
        """Create a callback-free, picklable :class:`MixedMultiAskTell` optimizer."""
        _validate_multi_args(algorithm, n_partitions)
        init_pop_list = _coerce_float_population(initial_population)
        return MixedMultiAskTell(
            self.variables,
            self.config.n_pop,
            self.config.n_breed,
            self.config.n_mutate,
            self.config.crossover,
            self.config.mutation,
            self.config.mutation_sigma,
            self.config.seed,
            self.config.parallel_threshold,
            self.config.minimize,
            self.config.eliminate_duplicates,
            algorithm,
            n_partitions,
            init_pop_list,
        )
