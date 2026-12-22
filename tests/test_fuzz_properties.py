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
    pair,
)
from hypothesis import example, given, settings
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
@example(
    expr=Abs(Sqrt(Log(-Const(1.0)))),
    int_pop=[[0, 0, 0]] * 4,
    real_pop=[[0.0, 0.0, 0.0]] * 4,
)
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


def _ref_nds_ranks(
    objs: list[list[float]], cvs: list[float] | None, minimize: bool
) -> list[int]:
    n = len(objs)
    scaled = [[-v if minimize else v for v in row] for row in objs]

    def dom(p: int, q: int) -> bool:
        if cvs is not None:
            ca = float("inf") if math.isnan(cvs[p]) else max(0.0, cvs[p])
            cb = float("inf") if math.isnan(cvs[q]) else max(0.0, cvs[q])
            if ca <= 0.0 and cb > 0.0:
                return True
            if ca > 0.0 and cb <= 0.0:
                return False
            if ca > 0.0 and cb > 0.0:
                return ca < cb
        a, b = scaled[p], scaled[q]
        a_nan = any(math.isnan(v) for v in a)
        b_nan = any(math.isnan(v) for v in b)
        if a_nan:
            return False
        if b_nan:
            return True
        return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))

    dom_count = [0] * n
    dom_list: list[list[int]] = [[] for _ in range(n)]
    ranks = [0] * n
    for p in range(n):
        for q in range(n):
            if p != q and dom(p, q):
                dom_list[p].append(q)
                dom_count[q] += 1
    front = [p for p in range(n) if dom_count[p] == 0]
    r = 0
    while front:
        nxt: list[int] = []
        for p in front:
            ranks[p] = r
            for q in dom_list[p]:
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    nxt.append(q)
        front = nxt
        r += 1
    return ranks


@settings(max_examples=40, deadline=None)
@given(
    m=st.integers(1, 4),
    n_pop=st.integers(2, 30),
    has_cv=st.booleans(),
    minimize=st.booleans(),
    data=st.data(),
)
def test_fuzz_nds_ranks_match_textbook_reference(
    m: int, n_pop: int, has_cv: bool, minimize: bool, data: st.DataObject
) -> None:
    val_st = st.sampled_from([-2.0, -1.0, -0.0, 0.0, 0.5, 1.0, 2.0, float("nan")])
    objs = data.draw(
        st.lists(
            st.lists(val_st, min_size=m, max_size=m), min_size=n_pop, max_size=n_pop
        )
    )
    cvs = (
        data.draw(
            st.lists(
                st.sampled_from([-1.0, 0.0, 0.5, 1.5, float("nan")]),
                min_size=n_pop,
                max_size=n_pop,
            )
        )
        if has_cv
        else None
    )
    init_pop = [[float(i) / max(n_pop, 1)] for i in range(n_pop)]
    res = ContinuousGA(
        [(0.0, 1.0)],
        ContinuousConfig(n_pop=n_pop, n_gen=0, minimize=minimize),
    ).fit_multi(
        objectives_batch=lambda _pop: objs,
        constraints_batch=(lambda _pop: [[c] for c in cvs])
        if cvs is not None
        else None,
        initial_population=init_pop,
    )
    expected = _ref_nds_ranks(objs, cvs, minimize)
    assert res.ranks == expected


@settings(max_examples=25, deadline=None)
@given(
    n_genes=st.sampled_from([1, 4, 13]),
    ind=st.data(),
)
def test_fuzz_pairwise_peephole_and_chunk_boundaries(
    n_genes: int, ind: st.DataObject
) -> None:
    # n_genes=13 has 78 pairs (> VEC_CHUNK=64), testing multi-chunk SIMD + lookup + fallback
    vals = ind.draw(st.lists(st.integers(0, 3), min_size=n_genes, max_size=n_genes))
    slots = [[0, 1, 2, 3] for _ in range(n_genes)]
    pos_m = [[float((r + 1) * (c + 2)) for c in range(n_genes)] for r in range(n_genes)]
    gene_m = [[float((r - c) * 2 + 1) for c in range(4)] for r in range(4)]

    # Superinstruction fusion + chunking
    peep_expr = (
        ((pair.gi - pair.gj).abs() == (pair.j - pair.i)).pairwise_sum()
        + (
            (pair.gi == pair.gj) + (pair.gi != pair.gj) * (pair.i - pair.j).abs()
        ).pairwise_sum()
        + (pair.lookup_pos(pos_m) * pair.lookup_genes(gene_m)).pairwise_sum()
        + (pair.lookup_genes(gene_m) * pair.lookup_pos(pos_m)).pairwise_sum()
    )
    # Jump-aware peephole + scalar fallback
    jump_expr = Where(
        pair.gi == pair.gj, (pair.j - pair.i).abs(), (pair.gi - pair.gj).abs()
    ).pairwise_sum()
    # Deep stack (> VEC_STACK_CAP=8) scalar fallback
    deep = pair.gi
    for k in range(1, 10):
        deep = float(k) + (pair.gj - deep)
    deep_expr = deep.pairwise_sum()

    ga = DiscreteGA(slots, DiscreteConfig(n_pop=1, n_gen=0, n_compound=1))
    s_peep = ga.fit(fitness_expr=peep_expr, initial_population=[vals]).scores[0]
    s_jump = ga.fit(fitness_expr=jump_expr, initial_population=[vals]).scores[0]
    s_deep = ga.fit(fitness_expr=deep_expr, initial_population=[vals]).scores[0]

    exp_peep = 0.0
    exp_jump = 0.0
    exp_deep = 0.0
    for i in range(n_genes):
        for j in range(i + 1, n_genes):
            gi, gj = vals[i], vals[j]
            exp_peep += float(abs(gi - gj) == (j - i))
            exp_peep += float(gi == gj) + float(gi != gj) * abs(i - j)
            exp_peep += 2.0 * pos_m[i][j] * gene_m[gi][gj]
            exp_jump += float(abs(j - i) if gi == gj else abs(gi - gj))
            d_val = float(gi)
            for k in range(1, 10):
                d_val = float(k) + (float(gj) - d_val)
            exp_deep += d_val

    assert _same_float(s_peep, exp_peep)
    assert _same_float(s_jump, exp_jump)
    assert _same_float(s_deep, exp_deep)


def test_expr_cse_square_cube_and_3d_4d_hypervolume() -> None:
    # Shared subexpression + **2 / **3 fusion across single & multi-objective SIMD batching
    shared = (genes[0] - 0.5) ** 2 + (genes[1] + 0.25) ** 3 + Cos(genes[2])
    f0 = shared * Sin(genes[0]) + shared
    f1 = shared * Cos(genes[0]) - (genes[1] + 0.25) ** 3
    bounds = [(-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)]
    pop = [
        [(i * 0.13) % 2.0 - 1.0, (i * 0.29) % 2.0 - 1.0, (i * 0.41) % 2.0 - 1.0]
        for i in range(80)
    ]
    res_s = ContinuousGA(bounds, ContinuousConfig(n_pop=80, n_gen=0, n_compound=1)).fit(
        fitness_expr=f0, initial_population=pop
    )
    res_m = ContinuousGA(bounds, ContinuousConfig(n_pop=80, n_gen=0)).fit_multi(
        objectives_expr=[f0, f1], initial_population=pop
    )
    for row, sc, mv in zip(pop, res_s.scores, res_m.objectives):
        sh = (row[0] - 0.5) ** 2 + (row[1] + 0.25) ** 3 + math.cos(row[2])
        e0 = sh * math.sin(row[0]) + sh
        e1 = sh * math.cos(row[0]) - (row[1] + 0.25) ** 3
        assert _same_float(sc, e0)
        assert _same_float(mv[0], e0)
        assert _same_float(mv[1], e1)

    # Exact 3D and 4D hypervolume checks (disjoint + overlapping boxes)
    hv3 = ParetoResult(
        population=[[0.0]] * 3,
        objectives=[[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]],
        ranks=[0, 0, 0],
    ).hypervolume([0.0, 0.0, 0.0])
    # Union of [0,2]x[0,1]x[0,1], [0,1]x[0,2]x[0,1], [0,1]x[0,1]x[0,2] = 1 + 3*1 = 4.0
    assert _same_float(hv3, 4.0)

    hv4 = ParetoResult(
        population=[[0.0]] * 2,
        objectives=[[2.0, 2.0, 1.0, 1.0], [1.0, 1.0, 2.0, 2.0]],
        ranks=[0, 0],
    ).hypervolume([0.0, 0.0, 0.0, 0.0])
    # 4 + 4 - 1 = 7.0
    assert _same_float(hv4, 7.0)
