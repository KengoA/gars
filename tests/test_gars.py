import ctypes

import numpy as np
import pytest
from gars import (
    GA,
    Abs,
    Const,
    Dot,
    DotNz,
    GAConfig,
    GASession,
    Gene,
    GeneI,
    GeneJ,
    IdxI,
    IdxJ,
    Max,
    Min,
    PairwiseSum,
    Sum,
    Where,
    genes,
    lit,
    pair,
    uniform_slots,
    when,
)


def test_single_python_fitness_with_heterogeneous_slots():
    # Slot 0: [1, 2], Slot 1: [2, 3, 4], Slot 2: [4, 5], unique=True
    slots = [[1, 2], [2, 3, 4], [4, 5]]
    ga = GA(
        slots,
        GAConfig(
            n_pop=40,
            n_gen=10,
            n_breed=12,
            n_mutate=12,
            n_compound=2,
            unique=True,
            seed=42,
        ),
    )
    res = ga.fit(fitness=lambda ind: float(sum(ind)))
    # Best unique valid combination is [2, 4, 5] -> 11.0
    assert res.best_score == 11.0
    assert res.best_individual == [2, 4, 5]
    top2, scores2 = res.top_n(2, min_diff=1)
    assert len(top2) == 2
    assert scores2[0] == 11.0
    assert len(set(top2[0]) - set(top2[1])) >= 1


def test_batched_numpy_fitness_and_tournament():
    slots = uniform_slots(5, 0, 10)
    weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    def batch_fn(pop):
        arr = np.asarray(pop, dtype=float)
        return (arr * weights).sum(axis=1).tolist()

    ga = GA(
        slots,
        GAConfig(
            n_pop=80,
            n_gen=15,
            n_breed=20,
            n_mutate=20,
            n_compound=2,
            crossover="one_point",
            selection="tournament",
            tournament_k=4,
            max_swaps=1,
            seed=7,
        ),
    )
    res = ga.fit(fitness_batch=batch_fn)
    assert res.best_score == 9.0 * weights.sum()
    assert res.best_individual == [9, 9, 9, 9, 9]


def test_pycapsule_zero_ffi_and_parallel():
    callback_type = ctypes.CFUNCTYPE(
        None,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_void_p,
    )

    class CapsuleScorer(ctypes.Structure):
        _fields_ = [
            ("func", callback_type),
            ("user_data", ctypes.c_size_t),
        ]

    @callback_type
    def sum_scorer(rows, n_pop, n_genes, out_scores, _user_data):
        for i in range(n_pop):
            base = i * n_genes
            out_scores[i] = float(sum(rows[base + j] for j in range(n_genes)))

    scorer = CapsuleScorer(func=sum_scorer, user_data=0)
    pycapsule_new = ctypes.pythonapi.PyCapsule_New
    pycapsule_new.restype = ctypes.py_object
    pycapsule_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    cap = pycapsule_new(ctypes.byref(scorer), b"gars.batch_scorer", None)

    slots = uniform_slots(6, 0, 10)
    ga = GA(
        slots,
        GAConfig(
            n_pop=64,
            n_gen=15,
            n_breed=20,
            n_mutate=20,
            n_compound=2,
            parallel_threshold=32,
            seed=123,
        ),
    )
    res = ga.fit(fitness_capsule=cap)
    assert res.best_score == 54.0
    assert res.best_individual == [9, 9, 9, 9, 9, 9]


def test_validation_errors():
    with pytest.raises(ValueError, match="n_genes must be positive"):
        uniform_slots(0, 0, 5)
    with pytest.raises(ValueError, match="low must be strictly less than high"):
        uniform_slots(3, 5, 5)

    with pytest.raises(ValueError, match="Unsupported crossover"):
        GAConfig(crossover="bad")
    with pytest.raises(ValueError, match="Unsupported selection"):
        GAConfig(selection="bad")
    with pytest.raises(ValueError, match="max_swaps must be >= 1"):
        GAConfig(max_swaps=0)

    ga = GA(uniform_slots(3, 0, 5))
    with pytest.raises(ValueError, match="Provide exactly one"):
        ga.fit()
    with pytest.raises(ValueError, match="Provide exactly one"):
        ga.fit(fitness=sum, fitness_batch=lambda p: [0.0] * len(p))

    with pytest.raises(ValueError, match="slots cannot be empty"):
        GA([]).fit(fitness=sum)
    with pytest.raises(ValueError, match="slot 1 cannot be empty"):
        GA([[1, 2], []]).fit(fitness=sum)
    with pytest.raises(ValueError, match="fitness_batch returned 1 scores, expected 5"):
        GA(uniform_slots(2, 0, 3), GAConfig(n_pop=5, n_gen=1, n_compound=1)).fit(
            fitness_batch=lambda p: [1.0]
        )
    with pytest.raises(ValueError, match="Gene index 5 out of bounds"):
        GA(uniform_slots(2, 0, 3), GAConfig(n_pop=4, n_gen=1, n_compound=1)).fit(
            fitness_expr=Gene(5)
        )
    with pytest.raises(ValueError, match="dot weights length 1 != n_genes 2"):
        GA(uniform_slots(2, 0, 3), GAConfig(n_pop=4, n_gen=1, n_compound=1)).fit(
            fitness_expr=Dot([1.0])
        )
    with pytest.raises(ValueError, match="Cannot satisfy unique=True"):
        GA([[1], [1]], GAConfig(n_pop=4, n_gen=1, unique=True)).fit(fitness=sum)
    with pytest.raises(ValueError, match="sum_lookup index 2 in slot 1 out of bounds"):
        GA([[0, 1], [1, 2]], GAConfig(n_pop=4, n_gen=1)).fit(
            fitness_expr=genes.sum_lookup([10.0, 20.0])
        )
    with pytest.raises(ValueError, match="sum_lookup index -1 in slot 0 out of bounds"):
        GA([[-1, 0], [0, 1]], GAConfig(n_pop=4, n_gen=1)).fit(
            fitness_expr=genes.sum_lookup([10.0, 20.0])
        )


def test_fitness_expr_dsl_and_parallel():
    # Sum + arithmetic + parallel threshold
    res_sum = GA(
        uniform_slots(4, 0, 10),
        GAConfig(
            n_pop=64, n_gen=15, n_breed=20, n_mutate=20, parallel_threshold=32, seed=42
        ),
    ).fit(fitness_expr=Sum())
    assert res_sum.best_score == 36.0

    # Knapsack via DotNz + Where
    wt = DotNz([2.0, 3.0])
    val = DotNz([10.0, 20.0])
    kp_expr = Where(wt <= 3.0, val, 3.0 - wt)
    res_kp = GA(
        uniform_slots(2, 0, 2),
        GAConfig(n_pop=20, n_gen=5, n_breed=10, n_mutate=10, seed=1),
    ).fit(fitness_expr=kp_expr)
    assert res_kp.best_score == 20.0

    # N-Queens via PairwiseSum
    nq_expr = -PairwiseSum(Abs(GeneI - GeneJ) == (IdxJ - IdxI))
    res_nq = GA(
        uniform_slots(4, 0, 4),
        GAConfig(n_pop=30, n_gen=10, n_breed=15, n_mutate=15, unique=True, seed=1),
    ).fit(fitness_expr=nq_expr)
    assert res_nq.best_score == 0.0

    # Exercise all Expr operators & reflected operators
    g0 = Gene(0)
    g1 = Gene(1)
    rich_expr = (
        Const(1.0)
        + (1.0 + g0)
        + (2.0 - g1)
        + (g0 * 2.0)
        + (2.0 * g0)
        + (g0 / 2.0)
        + (4.0 / (g1 + 1.0))
        + abs(g0 - g1)
        + Min(g0, g1)
        + Max(g0, g1)
        + Dot([1.0, 2.0])
        + (g0 < g1)
        + (g0 > g1)
        + (g0 >= g1)
        + (g0 != g1)
        + (g0 == g1)
        + PairwiseSum(
            Where(
                (GeneI != GeneJ) & (IdxI < IdxJ) if False else (GeneI != GeneJ),
                Min(IdxI, IdxJ)
                + Max(GeneI, GeneJ)
                + abs(GeneI - GeneJ)
                + (-GeneI) / 2.0,
                0.0,
            )
            + (1.0 + IdxI)
            - (2.0 - IdxJ)
            + (IdxI * 2.0)
            + (2.0 / (IdxJ + 1.0))
            + (GeneI <= GeneJ)
            + (GeneI > GeneJ)
            + (GeneI >= GeneJ)
        )
    )
    assert (g0 == "not_an_expr") is False
    assert (g0 != "not_an_expr") is True
    res_rich = GA(
        [[1, 2], [2, 3]],
        GAConfig(n_pop=10, n_gen=1, n_breed=2, n_mutate=2, n_compound=1, seed=1),
    ).fit(fitness_expr=rich_expr)
    assert len(res_rich.scores) == 16


def test_polars_style_expr_syntax():
    # Sum via genes.sum()
    res_sum = GA(
        uniform_slots(4, 0, 10),
        GAConfig(n_pop=50, n_gen=12, n_breed=20, n_mutate=20, seed=42),
    ).fit(fitness_expr=genes.sum())
    assert res_sum.best_score == 36.0

    # Knapsack via genes.dot_nz() + when().then().otherwise()
    wt = genes.dot_nz([2.0, 3.0])
    val = genes.dot_nz([10.0, 20.0])
    kp_expr = when(wt <= 3.0).then(val).otherwise(3.0 - wt)
    res_kp = GA(
        uniform_slots(2, 0, 2),
        GAConfig(n_pop=20, n_gen=5, n_breed=10, n_mutate=10, seed=1),
    ).fit(fitness_expr=kp_expr)
    assert res_kp.best_score == 20.0

    # N-Queens via pair + .abs() + .pairwise_sum()
    nq_expr = -((pair.gi - pair.gj).abs() == (pair.j - pair.i)).pairwise_sum()
    res_nq = GA(
        uniform_slots(4, 0, 4),
        GAConfig(n_pop=30, n_gen=10, n_breed=15, n_mutate=15, unique=True, seed=1),
    ).fit(fitness_expr=nq_expr)
    assert res_nq.best_score == 0.0

    # Indexing, dot, clip, &, |, ~, lit
    chain_expr = (
        genes.dot([1.0, 2.0]).clip(0.0, 10.0)
        + genes[0].abs()
        + lit(1.0)
        + ((genes[0] < genes[1]) & ~(genes[0] == 0) | (genes[1] > 10))
    )
    res_chain = GA(
        [[1, 2], [2, 3]],
        GAConfig(n_pop=8, n_gen=1, n_breed=2, n_mutate=2, n_compound=1, seed=1),
    ).fit(fitness_expr=chain_expr)
    assert len(res_chain.scores) == 14

    # Division by zero returns 0.0 instead of NaN/Inf
    div0 = (genes[0] / 0.0) + PairwiseSum(pair.gi / 0.0)
    res_div0 = GA([[1, 2], [3, 4]], GAConfig(n_pop=4, n_gen=1, n_compound=1)).fit(
        fitness_expr=div0
    )
    assert all(s == 0.0 for s in res_div0.scores)

    # sum_lookup with unique=True + salary-cap style constraint
    salaries = [100.0, 200.0, 300.0]
    points = [10.0, 25.0, 40.0]
    sal = genes.sum_lookup(salaries)
    pts = genes.sum_lookup(points)
    lu_expr = when(sal <= 400.0).then(pts).otherwise(400.0 - sal)
    res_lu = GA(
        [[0, 1], [1, 2]],
        GAConfig(n_pop=20, n_gen=5, n_breed=10, n_mutate=10, unique=True, seed=1),
    ).fit(fitness_expr=lu_expr)
    assert res_lu.best_score == 50.0
    assert res_lu.best_individual == [0, 2]


def test_ga_session_step_by_step():
    ga = GA(
        uniform_slots(4, 0, 10),
        GAConfig(n_pop=40, n_breed=12, n_mutate=12, seed=42),
    )
    sess = ga.session(fitness_expr=genes.sum(), init_pop=False)
    assert isinstance(sess, GASession)
    assert sess.population == []
    assert sess.scores == []
    assert sess.best_score is None
    assert sess.best_individual is None

    sess.create_random_pop()
    assert len(sess.population) == 40
    assert len(sess.scores) == 40

    sess.breed()
    sess.mutate()
    sess.evaluate()
    for _ in range(10):
        sess.step()
    sess.add_random_pop()
    assert len(sess.population) == 27 + 40
    assert sess.best_score == 36.0
    assert sess.best_individual == [9, 9, 9, 9]
