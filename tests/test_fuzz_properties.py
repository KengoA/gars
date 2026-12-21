"""Hypothesis property-based and differential fuzz tests for gars."""

from __future__ import annotations

import math
from typing import Any

from gars import (
    Abs,
    Const,
    ContinuousConfig,
    ContinuousGA,
    Cos,
    DiscreteConfig,
    DiscreteGA,
    Dot,
    DotNz,
    Expr,
    Gene,
    GeneI,
    GeneJ,
    IdxI,
    IdxJ,
    Log,
    Max,
    Min,
    MixedConfig,
    MixedGA,
    PairwiseSum,
    ParetoResult,
    Sin,
    Sqrt,
    Sum,
    Where,
    genes,
)
from hypothesis import given, settings
from hypothesis import strategies as st


def _py_eval_pair(node: tuple[Any, ...], i: int, j: int, gi: float, gj: float) -> float:
    op = node[0]
    if op == "const":
        return float(node[1])
    if op == "idx_i":
        return float(i)
    if op == "idx_j":
        return float(j)
    if op == "gene_i":
        return float(gi)
    if op == "gene_j":
        return float(gj)
    if op in ("neg", "abs", "sin", "cos", "sqrt", "log"):
        a = _py_eval_pair(node[1], i, j, gi, gj)
        if op == "neg":
            return -a
        if op == "abs":
            return abs(a)
        if op == "sin":
            return math.sin(a) if math.isfinite(a) else float("nan")
        if op == "cos":
            return math.cos(a) if math.isfinite(a) else float("nan")
        if op == "sqrt":
            return math.sqrt(max(a, 0.0)) if not math.isnan(a) else float("nan")
        if math.isnan(a) or a < 0.0:
            return float("nan")
        return float("-inf") if a == 0.0 else math.log(a)
    if op == "where":
        c = _py_eval_pair(node[1], i, j, gi, gj)
        return _py_eval_pair(node[2] if c != 0.0 else node[3], i, j, gi, gj)
    lhs = _py_eval_pair(node[1], i, j, gi, gj)
    rhs = _py_eval_pair(node[2], i, j, gi, gj)
    return _apply_bin(op, lhs, rhs)


def _apply_bin(op: str, lhs: float, rhs: float) -> float:
    if op == "add":
        return lhs + rhs
    if op == "sub":
        return lhs - rhs
    if op == "mul":
        return lhs * rhs
    if op == "div":
        return 0.0 if rhs == 0.0 else lhs / rhs
    if op == "min":
        if math.isnan(lhs):
            return rhs
        if math.isnan(rhs):
            return lhs
        return min(lhs, rhs)
    if op == "max":
        if math.isnan(lhs):
            return rhs
        if math.isnan(rhs):
            return lhs
        return max(lhs, rhs)
    if op == "lt":
        return 1.0 if lhs < rhs else 0.0
    if op == "le":
        return 1.0 if lhs <= rhs else 0.0
    if op == "gt":
        return 1.0 if lhs > rhs else 0.0
    if op == "ge":
        return 1.0 if lhs >= rhs else 0.0
    if op == "eq":
        return 1.0 if lhs == rhs else 0.0
    if op == "ne":
        return 1.0 if lhs != rhs else 0.0
    raise AssertionError(f"Unexpected binary op {op}")


def _py_eval_expr(node: tuple[Any, ...], ind: list[float]) -> float:
    op = node[0]
    if op == "const":
        return float(node[1])
    if op == "gene":
        return float(ind[node[1]])
    if op == "sum":
        return float(sum(ind))
    if op == "dot":
        return float(sum(g * w for g, w in zip(ind, node[1])))
    if op == "dot_nz":
        return float(sum(w for g, w in zip(ind, node[1]) if g != 0.0))
    if op == "pairwise_sum":
        total = 0.0
        for i in range(len(ind)):
            for j in range(i + 1, len(ind)):
                total += _py_eval_pair(node[1], i, j, ind[i], ind[j])
        return total
    if op in ("neg", "abs", "sin", "cos", "sqrt", "log"):
        a = _py_eval_expr(node[1], ind)
        if op == "neg":
            return -a
        if op == "abs":
            return abs(a)
        if op == "sin":
            return math.sin(a) if math.isfinite(a) else float("nan")
        if op == "cos":
            return math.cos(a) if math.isfinite(a) else float("nan")
        if op == "sqrt":
            return math.sqrt(max(a, 0.0)) if not math.isnan(a) else float("nan")
        if math.isnan(a) or a < 0.0:
            return float("nan")
        return float("-inf") if a == 0.0 else math.log(a)
    if op == "where":
        c = _py_eval_expr(node[1], ind)
        return _py_eval_expr(node[2] if c != 0.0 else node[3], ind)
    lhs = _py_eval_expr(node[1], ind)
    rhs = _py_eval_expr(node[2], ind)
    return _apply_bin(op, lhs, rhs)


_SMALL_FLOAT = st.floats(
    min_value=-20.0, max_value=20.0, allow_nan=False, allow_infinity=False
)

_PAIR_LEAVES = st.one_of(
    _SMALL_FLOAT.map(Const),
    st.sampled_from([IdxI, IdxJ, GeneI, GeneJ]),
)

_PAIR_EXPR_ST = st.recursive(
    _PAIR_LEAVES,
    lambda children: st.one_of(
        children.map(lambda a: -a),
        children.map(Abs),
        children.map(Sin),
        children.map(Cos),
        children.map(Sqrt),
        st.tuples(children, children).map(lambda ab: ab[0] + ab[1]),
        st.tuples(children, children).map(lambda ab: ab[0] - ab[1]),
        st.tuples(children, children).map(lambda ab: ab[0] * ab[1]),
        st.tuples(children, children).map(lambda ab: ab[0] / ab[1]),
        st.tuples(children, children).map(lambda ab: ab[0] < ab[1]),
        st.tuples(children, children, children).map(
            lambda cab: Where(cab[0], cab[1], cab[2])
        ),
    ),
    max_leaves=10,
)

_EXPR_LEAVES = st.one_of(
    _SMALL_FLOAT.map(Const),
    st.integers(0, 2).map(Gene),
    st.just(Sum()),
    st.lists(_SMALL_FLOAT, min_size=3, max_size=3).map(Dot),
    st.lists(_SMALL_FLOAT, min_size=3, max_size=3).map(DotNz),
    _PAIR_EXPR_ST.map(PairwiseSum),
)

_EXPR_ST = st.recursive(
    _EXPR_LEAVES,
    lambda children: st.one_of(
        children.map(lambda a: -a),
        children.map(Abs),
        children.map(Sin),
        children.map(Cos),
        children.map(Sqrt),
        children.map(Log),
        st.tuples(children, children).map(lambda ab: ab[0] + ab[1]),
        st.tuples(children, children).map(lambda ab: ab[0] - ab[1]),
        st.tuples(children, children).map(lambda ab: ab[0] * ab[1]),
        st.tuples(children, children).map(lambda ab: ab[0] / ab[1]),
        st.tuples(children, children).map(lambda ab: Min(ab[0], ab[1])),
        st.tuples(children, children).map(lambda ab: Max(ab[0], ab[1])),
        st.tuples(children, children).map(lambda ab: ab[0] <= ab[1]),
        st.tuples(children, children).map(lambda ab: ab[0] == ab[1]),
        st.tuples(children, children).map(lambda ab: ab[0] != ab[1]),
        st.tuples(children, children, children).map(
            lambda cab: Where(cab[0], cab[1], cab[2])
        ),
    ),
    max_leaves=16,
)


def _same_float(a: float, b: float) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    if math.isinf(a) and math.isinf(b):
        return (a > 0) == (b > 0)
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)


@settings(max_examples=40, deadline=None)
@given(
    expr=_EXPR_ST,
    int_pop=st.lists(
        st.lists(st.integers(-5, 5), min_size=3, max_size=3), min_size=4, max_size=6
    ),
    real_pop=st.lists(
        st.lists(_SMALL_FLOAT, min_size=3, max_size=3), min_size=4, max_size=6
    ),
)
def test_fuzz_expr_vm_matches_python_reference(
    expr: Expr, int_pop: list[list[int]], real_pop: list[list[float]]
) -> None:
    slots = [list(range(-5, 6)) for _ in range(3)]
    res_d = DiscreteGA(
        slots,
        DiscreteConfig(n_pop=len(int_pop), n_gen=0, n_compound=1, parallel_threshold=2),
    ).fit(fitness_expr=expr, initial_population=int_pop)
    for row_i, rust_s in zip(res_d.population, res_d.scores):
        py_s = _py_eval_expr(expr.node, [float(v) for v in row_i])
        assert _same_float(rust_s, py_s), (
            f"Discrete mismatch on {row_i}: {rust_s} != {py_s}"
        )

    bounds = [(-20.0, 20.0)] * 3
    res_c = ContinuousGA(
        bounds,
        ContinuousConfig(
            n_pop=len(real_pop), n_gen=0, n_compound=1, parallel_threshold=2
        ),
    ).fit(fitness_expr=expr, initial_population=real_pop)
    for row_f, rust_s in zip(res_c.population, res_c.scores):
        py_s = _py_eval_expr(expr.node, row_f)
        assert _same_float(rust_s, py_s), (
            f"Real mismatch on {row_f}: {rust_s} != {py_s}"
        )


@settings(max_examples=35, deadline=None)
@given(
    n_genes=st.integers(1, 5),
    unique=st.booleans(),
    crossover=st.sampled_from(["uniform", "one_point", "two_point"]),
    selection=st.sampled_from(["elitism", "tournament"]),
    minimize=st.booleans(),
    dedup=st.booleans(),
    seed=st.integers(0, 10_000),
)
def test_fuzz_discrete_domain_and_uniqueness_invariants(
    n_genes: int,
    unique: bool,
    crossover: str,
    selection: str,
    minimize: bool,
    dedup: bool,
    seed: int,
) -> None:
    # Construct heterogeneous but guaranteed-feasible slots when unique=True
    slots = [list(range(j, j + n_genes + 2)) for j in range(n_genes)]
    cfg = DiscreteConfig(
        n_pop=16,
        n_gen=4,
        n_breed=8,
        n_mutate=6,
        n_compound=2,
        unique=unique,
        crossover=crossover,
        selection=selection,
        minimize=minimize,
        eliminate_duplicates=dedup,
        parallel_threshold=8,
        seed=seed,
    )
    res = DiscreteGA(slots, cfg).fit(fitness_expr=genes.sum())
    assert len(res.population) == len(res.scores)
    for ind in res.population:
        assert len(ind) == n_genes
        for j, val in enumerate(ind):
            assert val in slots[j]
        if unique:
            assert len(set(ind)) == n_genes
    if dedup:
        assert len({tuple(r) for r in res.population}) == len(res.population)
    expected_best = min(res.scores) if minimize else max(res.scores)
    assert res.best_score == expected_best
    assert float(sum(res.best_individual)) == expected_best


@settings(max_examples=35, deadline=None)
@given(
    algorithm=st.sampled_from(["ga", "pso", "cmaes", "sep-cmaes"]),
    crossover=st.sampled_from(["sbx", "blend", "uniform", "de"]),
    mutation=st.sampled_from(["gaussian", "polynomial"]),
    topology=st.sampled_from(["gbest", "lbest"]),
    minimize=st.booleans(),
    seed=st.integers(0, 10_000),
)
def test_fuzz_continuous_and_mixed_algorithms_invariants(
    algorithm: str,
    crossover: str,
    mutation: str,
    topology: str,
    minimize: bool,
    seed: int,
) -> None:
    bounds = [(-3.0, -1.0), (0.5, 4.0), (-2.0, 2.0)]
    cfg = ContinuousConfig(
        n_pop=14,
        n_gen=4,
        n_breed=6,
        n_mutate=6,
        n_compound=2,
        crossover=crossover,
        mutation=mutation,
        algorithm=algorithm,
        pso_topology=topology,
        minimize=minimize,
        parallel_threshold=8,
        seed=seed,
    )
    res = ContinuousGA(bounds, cfg).fit(
        fitness_expr=genes[0] ** 2 + genes[1] - genes[2],
        constraints_expr=[genes[1] - 3.0],
    )
    for ind in res.population:
        assert len(ind) == 3
        for x, (lo, hi) in zip(ind, bounds):
            assert lo - 1e-12 <= x <= hi + 1e-12

    if algorithm in ("pso", "cmaes", "sep-cmaes") and len(res.history) > 1:
        for a, b in zip(res.history, res.history[1:]):
            if minimize:
                assert b <= a + 1e-9
            else:
                assert b >= a - 1e-9

    # MixedGA with same crossover/mutation/minimize/seed
    choices = [-10, 0, 7]
    m_cfg = MixedConfig(
        n_pop=14,
        n_gen=4,
        n_breed=6,
        n_mutate=6,
        n_compound=1,
        crossover=crossover,
        mutation=mutation,
        minimize=minimize,
        parallel_threshold=8,
        seed=seed,
    )
    m_res = MixedGA([choices, (1.0, 3.0)], m_cfg).fit(fitness_expr=genes[0] + genes[1])
    for m_ind in m_res.population:
        assert isinstance(m_ind[0], int) and m_ind[0] in choices
        assert isinstance(m_ind[1], float) and 1.0 <= m_ind[1] <= 3.0


def _dominates(a: list[float], b: list[float], minimize: bool) -> bool:
    if minimize:
        return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


@settings(max_examples=30, deadline=None)
@given(
    algorithm=st.sampled_from(["nsga2", "nsga3", "moead"]),
    minimize=st.booleans(),
    dedup=st.booleans(),
    seed=st.integers(0, 10_000),
)
def test_fuzz_multiobjective_nondominance_and_hypervolume_monotonicity(
    algorithm: str,
    minimize: bool,
    dedup: bool,
    seed: int,
) -> None:
    res: ParetoResult[float] = ContinuousGA(
        [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
        ContinuousConfig(
            n_pop=16,
            n_gen=4,
            n_breed=8,
            n_mutate=8,
            minimize=minimize,
            eliminate_duplicates=dedup,
            seed=seed,
        ),
    ).fit_multi(
        objectives_expr=[genes[0], 1.0 - genes[0] + 0.5 * genes[1], genes[2]],
        constraints_expr=[genes[0] + genes[1] - 1.4],
        algorithm=algorithm,
        n_partitions=3,
    )
    pf_inds, pf_objs = res.pareto_front
    for ind in pf_inds:
        assert ind[0] + ind[1] <= 1.4 + 1e-9
    for i, oa in enumerate(pf_objs):
        for j, ob in enumerate(pf_objs):
            if i != j:
                assert not _dominates(oa, ob, minimize)

    if pf_objs:
        ref_tight = [2.0, 2.0, 2.0] if minimize else [-0.5, -0.5, -0.5]
        ref_loose = [3.0, 3.0, 3.0] if minimize else [-1.5, -1.5, -1.5]
        hv_full_tight = res.hypervolume(ref_tight)
        hv_full_loose = res.hypervolume(ref_loose)
        assert hv_full_tight >= 0.0
        assert hv_full_loose >= hv_full_tight - 1e-10

        sub = ParetoResult(
            population=pf_inds[: max(1, len(pf_inds) // 2)],
            objectives=pf_objs[: max(1, len(pf_objs) // 2)],
            ranks=[0] * max(1, len(pf_inds) // 2),
            minimize=minimize,
        )
        assert sub.hypervolume(ref_tight) <= hv_full_tight + 1e-10
