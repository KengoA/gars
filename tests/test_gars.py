import ctypes

import numpy as np
import pytest
from gars import (
    GA,
    Abs,
    Const,
    ContinuousConfig,
    ContinuousGA,
    ContinuousResult,
    ContinuousSession,
    Cos,
    DiscreteConfig,
    DiscreteGA,
    Dot,
    DotNz,
    Exp,
    GAConfig,
    GASession,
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
    MixedResult,
    MixedSession,
    PairwiseSum,
    ParetoResult,
    Sin,
    Sqrt,
    Sum,
    TourLookup,
    Where,
    genes,
    lit,
    pair,
    uniform_bounds,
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
    with pytest.raises(ValueError, match="tour_lookup matrix cannot be empty"):
        GA([[0, 1], [0, 1]], GAConfig(n_pop=4, n_gen=1)).fit(
            fitness_expr=TourLookup([])
        )
    with pytest.raises(ValueError, match="tour_lookup row 0 length 1 != 2"):
        GA([[0, 1], [0, 1]], GAConfig(n_pop=4, n_gen=1)).fit(
            fitness_expr=genes.tour_lookup([[0.0], [1.0, 0.0]])
        )
    with pytest.raises(ValueError, match="tour_lookup index 2 in slot 0 out of bounds"):
        GA([[0, 2], [0, 1]], GAConfig(n_pop=4, n_gen=1)).fit(
            fitness_expr=genes.tour_lookup([[0.0, 1.0], [1.0, 0.0]])
        )
    with pytest.raises(ValueError, match="lookup_pos matrix size 1 < n_genes 2"):
        GA([[0, 1], [0, 1]], GAConfig(n_pop=4, n_gen=1)).fit(
            fitness_expr=pair.lookup_pos([[0.0]]).pairwise_sum()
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
    assert len(res_rich.scores) == 6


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
    assert len(res_chain.scores) == 6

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


def test_2d_matrix_lookups_tsp_and_qap():
    # 3-city TSP via genes.tour_lookup
    dist = [
        [0.0, 1.0, 10.0],
        [1.0, 0.0, 2.0],
        [10.0, 2.0, 0.0],
    ]
    res_tsp = GA(
        uniform_slots(3, 0, 3),
        GAConfig(n_pop=20, n_gen=5, n_breed=10, n_mutate=10, unique=True, seed=1),
    ).fit(fitness_expr=-genes.tour_lookup(dist))
    assert res_tsp.best_score == -13.0

    # QAP / Graph Cut via pair.lookup_pos & pair.lookup_genes
    flow = [
        [0.0, 5.0, 0.0],
        [5.0, 0.0, 2.0],
        [0.0, 2.0, 0.0],
    ]
    res_qap = GA(
        uniform_slots(3, 0, 3),
        GAConfig(n_pop=20, n_gen=5, n_breed=10, n_mutate=10, unique=True, seed=1),
    ).fit(
        fitness_expr=-(pair.lookup_pos(flow) * pair.lookup_genes(dist)).pairwise_sum()
    )
    assert res_qap.best_score == -9.0


def test_continuous_ga_modes_and_validation():
    assert GA is DiscreteGA
    assert GAConfig is DiscreteConfig

    # Sphere via fitness_batch (SBX)
    res_sbx = ContinuousGA(
        uniform_bounds(3, -5.0, 5.0),
        ContinuousConfig(
            n_pop=200,
            n_gen=30,
            n_breed=80,
            n_mutate=80,
            n_compound=2,
            crossover="sbx",
            seed=42,
        ),
    ).fit(fitness_batch=lambda pop: [-sum(x * x for x in ind) for ind in pop])
    assert res_sbx.best_score > -1e-2
    assert len(res_sbx.best_individual) == 3

    # Blend crossover + tournament + fitness_fn
    res_blend = ContinuousGA(
        uniform_bounds(2, -2.0, 2.0),
        ContinuousConfig(
            n_pop=100,
            n_gen=20,
            n_breed=40,
            n_mutate=40,
            n_compound=1,
            crossover="blend",
            selection="tournament",
            seed=7,
        ),
    ).fit(fitness=lambda ind: -((ind[0] - 1.0) ** 2 + (ind[1] + 1.0) ** 2))
    assert res_blend.best_score > -0.05

    # Uniform crossover + fitness_expr + parallel threshold
    res_expr = ContinuousGA(
        uniform_bounds(3, -1.0, 3.0),
        ContinuousConfig(
            n_pop=64,
            n_gen=15,
            n_breed=20,
            n_mutate=20,
            n_compound=1,
            crossover="uniform",
            parallel_threshold=32,
            seed=3,
        ),
    ).fit(fitness_expr=genes.dot([1.0, 2.0, -1.0]))
    assert res_expr.best_score > 9.0

    # Validation errors
    with pytest.raises(ValueError, match="n_genes must be positive"):
        uniform_bounds(0, -1.0, 1.0)
    with pytest.raises(ValueError, match="low must be strictly less than high"):
        uniform_bounds(2, 1.0, 1.0)
    with pytest.raises(ValueError, match="Unsupported crossover"):
        ContinuousConfig(crossover="bad")
    with pytest.raises(ValueError, match="Unsupported selection"):
        ContinuousConfig(selection="bad")
    with pytest.raises(ValueError, match="mutation_sigma must be > 0"):
        ContinuousConfig(mutation_sigma=0.0)
    with pytest.raises(ValueError, match="Provide exactly one"):
        ContinuousGA(uniform_bounds(2, 0.0, 1.0)).fit()
    with pytest.raises(ValueError, match="bounds cannot be empty"):
        ContinuousGA([]).fit(fitness=sum)
    with pytest.raises(ValueError, match="invalid bounds at index 0"):
        ContinuousGA([(2.0, 1.0)]).fit(fitness=sum)
    with pytest.raises(ValueError, match="sum_lookup and tour_lookup"):
        ContinuousGA(uniform_bounds(2, 0.0, 1.0)).fit(
            fitness_expr=genes.sum_lookup([1.0, 2.0])
        )


def test_nsga2_discrete_and_continuous():
    # Discrete bi-objective: maximize sum(ind), minimize max-item weight (negative dot)
    res_d = DiscreteGA(
        uniform_slots(4, 0, 2),
        DiscreteConfig(
            n_pop=40,
            n_gen=15,
            n_breed=20,
            n_mutate=20,
            seed=42,
        ),
    ).fit_multi(objectives_expr=[genes.sum(), -genes.dot([1.0, 2.0, 3.0, 4.0])])
    front_pop, front_objs = res_d.pareto_front
    assert len(front_pop) >= 3
    assert all(r == 0 for r in res_d.ranks[: len(front_pop)])
    assert [0, 0, 0, 0] in front_pop
    assert [1, 1, 1, 1] in front_pop

    # Discrete unique + batch + single objectives
    res_du = DiscreteGA(
        uniform_slots(3, 0, 3),
        DiscreteConfig(n_pop=20, n_gen=5, n_breed=10, n_mutate=10, unique=True, seed=1),
    ).fit_multi(
        objectives_batch=lambda pop: [[float(ind[0]), float(-ind[2])] for ind in pop]
    )
    assert len(res_du.pareto_front[0]) >= 1

    res_ds = DiscreteGA(
        uniform_slots(2, 0, 3),
        DiscreteConfig(
            n_pop=16, n_gen=3, n_breed=8, n_mutate=8, crossover="one_point", seed=1
        ),
    ).fit_multi(objectives=lambda ind: [float(ind[0]), float(-ind[0])])
    assert len(res_ds.pareto_front[0]) >= 1

    # Continuous ZDT1-like bi-objective via objectives_batch, objectives_expr, and objectives
    res_c = ContinuousGA(
        uniform_bounds(3, 0.0, 1.0),
        ContinuousConfig(n_pop=40, n_gen=20, n_breed=20, n_mutate=20, seed=42),
    ).fit_multi(
        objectives_batch=lambda pop: [
            [-ind[0], -(1.0 - (ind[0] ** 0.5) + ind[1] ** 2 + ind[2] ** 2)]
            for ind in pop
        ]
    )
    cf_pop, cf_objs = res_c.pareto_front
    assert len(cf_pop) >= 5
    assert max(o[0] for o in cf_objs) > -0.1
    assert min(o[0] for o in cf_objs) < -0.9

    res_ce = ContinuousGA(
        uniform_bounds(2, 0.0, 1.0),
        ContinuousConfig(
            n_pop=24, n_gen=8, n_breed=10, n_mutate=10, parallel_threshold=16, seed=1
        ),
    ).fit_multi(objectives_expr=[genes[0], -genes[0]])
    assert len(res_ce.pareto_front[0]) >= 2

    res_cs = ContinuousGA(
        uniform_bounds(2, 0.0, 1.0),
        ContinuousConfig(
            n_pop=16, n_gen=3, n_breed=8, n_mutate=8, crossover="blend", seed=1
        ),
    ).fit_multi(objectives=lambda ind: [ind[0], -ind[0]])
    assert len(res_cs.pareto_front[0]) >= 1

    # Validation errors
    with pytest.raises(ValueError, match="Provide exactly one"):
        DiscreteGA(uniform_slots(2, 0, 2)).fit_multi()
    with pytest.raises(ValueError, match="Provide exactly one"):
        ContinuousGA(uniform_bounds(2, 0.0, 1.0)).fit_multi()
    with pytest.raises(ValueError, match="objectives_expr cannot be empty"):
        DiscreteGA(uniform_slots(2, 0, 2)).fit_multi(objectives_expr=[])
    with pytest.raises(ValueError, match="objectives_expr cannot be empty"):
        ContinuousGA(uniform_bounds(2, 0.0, 1.0)).fit_multi(objectives_expr=[])


def test_on_generation_early_stopping():
    seen_d: list[int] = []
    DiscreteGA(
        uniform_slots(3, 0, 10),
        DiscreteConfig(n_pop=20, n_gen=20, n_compound=3, seed=1),
    ).fit(
        fitness_expr=genes.sum(),
        on_generation=lambda g, _s: seen_d.append(g) is None and g < 2,
    )
    assert seen_d == [0, 1, 2]

    seen_c: list[int] = []
    ContinuousGA(
        uniform_bounds(2, -1.0, 1.0),
        ContinuousConfig(n_pop=20, n_gen=20, n_compound=3, seed=1),
    ).fit(
        fitness_expr=genes.sum(),
        on_generation=lambda g, _s: seen_c.append(g) is None and g < 1,
    )
    assert seen_c == [0, 1]

    seen_md: list[int] = []
    DiscreteGA(
        uniform_slots(2, 0, 3),
        DiscreteConfig(n_pop=16, n_gen=20, seed=1),
    ).fit_multi(
        objectives_expr=[genes[0], -genes[0]],
        on_generation=lambda g, _n: seen_md.append(g) is None and g < 1,
    )
    assert seen_md == [0, 1]

    seen_mc: list[int] = []
    ContinuousGA(
        uniform_bounds(2, 0.0, 1.0),
        ContinuousConfig(n_pop=16, n_gen=20, seed=1),
    ).fit_multi(
        objectives_expr=[genes[0], -genes[0]],
        on_generation=lambda g, _n: seen_mc.append(g) is None and g < 2,
    )
    assert seen_mc == [0, 1, 2]


def test_expr_math_ops_and_continuous_session():
    # Math ops in Expr and PairExpr (both discrete and continuous)
    math_expr = (
        Sin(genes[0])
        + Cos(genes[1])
        + Exp(genes[0] * 0.1)
        + Sqrt(genes[1])
        + Log(genes[1] + 1.0)
        + (genes[0] ** 2)
        + (2.0 ** genes[0])
        + (
            pair.gi.sin()
            + pair.gj.cos()
            + pair.gi.exp()
            + pair.gj.sqrt()
            + (pair.gj + 1.0).log()
            + (pair.gi**2)
            + (2.0**pair.gi)
        ).pairwise_sum()
    )
    res_d = DiscreteGA(
        [[0, 1], [0, 1]],
        DiscreteConfig(n_pop=10, n_gen=2, n_breed=4, n_mutate=4, n_compound=1, seed=1),
    ).fit(fitness_expr=math_expr)
    assert len(res_d.scores) > 0

    res_c = ContinuousGA(
        uniform_bounds(2, -1.0, 2.0),
        ContinuousConfig(
            n_pop=20, n_gen=5, n_breed=8, n_mutate=8, n_compound=1, seed=1
        ),
    ).fit(
        fitness_expr=-(genes[0].sin() ** 2 + (genes[1] ** 2).sqrt())
        + (pair.gi - pair.gj).abs().pairwise_sum()
    )
    assert len(res_c.scores) > 0

    # ContinuousSession step-by-step + validation
    with pytest.raises(ValueError, match="Provide exactly one"):
        ContinuousGA(uniform_bounds(2, 0.0, 1.0)).session()

    cga = ContinuousGA(
        uniform_bounds(3, -5.0, 5.0),
        ContinuousConfig(n_pop=40, n_breed=16, n_mutate=16, seed=42),
    )
    csess = cga.session(
        fitness_expr=-(genes[0] ** 2 + genes[1] ** 2 + genes[2] ** 2), init_pop=False
    )
    assert isinstance(csess, ContinuousSession)
    assert csess.population == []
    assert csess.scores == []
    assert csess.best_score is None
    assert csess.best_individual is None

    csess.create_random_pop()
    assert len(csess.population) == 40
    csess.breed()
    csess.mutate()
    csess.evaluate()
    for _ in range(15):
        csess.step()
    pop_before = len(csess.population)
    csess.add_random_pop()
    assert len(csess.population) == pop_before + 40
    assert csess.best_score is not None and csess.best_score > -0.1
    assert csess.best_individual is not None and len(csess.best_individual) == 3


def test_constraints_single_and_multi_objective():
    # Continuous single-objective with constraints_expr:
    # Maximize x + y subject to x^2 + y^2 - 1 <= 0 (unit disk -> opt at (1/sqrt(2), 1/sqrt(2)), score sqrt(2))
    res_c = ContinuousGA(
        uniform_bounds(2, -2.0, 2.0),
        ContinuousConfig(n_pop=60, n_gen=30, n_breed=24, n_mutate=24, seed=42),
    ).fit(
        fitness_expr=genes[0] + genes[1],
        constraints_expr=[genes[0] ** 2 + genes[1] ** 2 - 1.0],
    )
    assert res_c.constraint_violations is not None
    assert res_c.constraint_violations[0] >= 0.0
    best_x, best_y = res_c.best_individual
    assert best_x**2 + best_y**2 <= 1.0 + 1e-6
    assert res_c.best_score > 1.35

    # Continuous with constraints_batch & tournament selection
    res_cb = ContinuousGA(
        uniform_bounds(2, 0.0, 3.0),
        ContinuousConfig(
            n_pop=40,
            n_gen=15,
            n_breed=16,
            n_mutate=16,
            selection="tournament",
            seed=7,
        ),
    ).fit(
        fitness=lambda ind: ind[0] + ind[1],
        constraints_batch=lambda pop: [[x[0] + x[1] - 2.0] for x in pop],
    )
    assert res_cb.constraint_violations is not None
    assert sum(res_cb.best_individual) <= 2.0 + 1e-6

    # Discrete with constraints (knapsack-style weight limit) & GASession
    weights = [3, 4, 5, 2, 6]
    values = [10, 12, 15, 7, 18]
    dga = DiscreteGA(
        [[0, 1] for _ in range(5)],
        DiscreteConfig(n_pop=30, n_gen=15, n_breed=12, n_mutate=12, seed=11),
    )
    res_d = dga.fit(
        fitness=lambda ind: float(sum(g * v for g, v in zip(ind, values))),
        constraints=lambda ind: [float(sum(g * w for g, w in zip(ind, weights)) - 8)],
    )
    assert isinstance(res_d, object)
    assert isinstance(MixedConfig(), ContinuousConfig)
    assert res_d.is_feasible is True
    assert res_d.constraint_violations is not None
    best_w = sum(g * w for g, w in zip(res_d.best_individual, weights))
    assert best_w <= 8

    # Session constraint_violations getter (none vs active)
    sess_no_c = dga.session(fitness_expr=genes.sum())
    assert sess_no_c.constraint_violations is None
    sess_c = dga.session(
        fitness_expr=genes.sum(),
        constraints_expr=[genes.sum() - 2.0],
    )
    assert sess_c.constraint_violations is not None
    sess_c.step()
    assert sess_c.best_score is not None and sess_c.best_individual is not None

    csess_no_c = ContinuousGA(uniform_bounds(2, 0.0, 1.0)).session(
        fitness_expr=genes.sum()
    )
    assert csess_no_c.constraint_violations is None

    # Constrained multi-objective NSGA-II (discrete + continuous)
    mo_d = DiscreteGA(
        [[0, 1] for _ in range(4)],
        DiscreteConfig(n_pop=20, n_gen=10, n_breed=10, n_mutate=10, seed=3),
    ).fit_multi(
        objectives_expr=[genes[0] + genes[1], genes[2] + genes[3]],
        constraints_expr=[genes.sum() - 2.0],
    )
    assert mo_d.constraint_violations is not None
    front_inds, _ = mo_d.pareto_front
    assert all(sum(ind) <= 2 for ind in front_inds)

    mo_c = ContinuousGA(
        uniform_bounds(2, 0.0, 2.0),
        ContinuousConfig(n_pop=30, n_gen=15, n_breed=12, n_mutate=12, seed=5),
    ).fit_multi(
        objectives_expr=[-genes[0], -genes[1]],
        constraints=lambda ind: [1.0 - (ind[0] + ind[1])],
    )
    assert mo_c.constraint_violations is not None
    c_front, _ = mo_c.pareto_front
    assert len(c_front) > 0
    assert all(x[0] + x[1] >= 1.0 - 1e-6 for x in c_front)

    # Validation errors
    with pytest.raises(ValueError, match="Provide at most one"):
        dga.fit(
            fitness_expr=genes.sum(),
            constraints=lambda ind: [0.0],
            constraints_expr=[genes.sum() - 1.0],
        )
    with pytest.raises(ValueError, match="constraints_expr cannot be empty"):
        dga.fit(fitness_expr=genes.sum(), constraints_expr=[])
    with pytest.raises(ValueError, match="constraints_expr cannot be empty"):
        ContinuousGA(uniform_bounds(2, 0.0, 1.0)).fit(
            fitness_expr=genes.sum(), constraints_expr=[]
        )
    with pytest.raises(ValueError, match="constraints_batch returned"):
        dga.fit(
            fitness_expr=genes.sum(),
            constraints_batch=lambda pop: [[0.0]],
        )
    with pytest.raises(ValueError, match="constraints_batch returned"):
        ContinuousGA(uniform_bounds(2, 0.0, 1.0)).fit(
            fitness_expr=genes.sum(),
            constraints_batch=lambda pop: [[0.0]],
        )

    # Infeasible-only population ranks by smallest violation
    infeas = ContinuousResult(
        population=[[0.0], [1.0], [2.0]],
        scores=[100.0, 50.0, 10.0],
        constraint_violations=[5.0, 2.0, 8.0],
    )
    assert isinstance(infeas, ContinuousResult)
    assert infeas.is_feasible is False
    assert infeas.best_individual == [1.0]


def test_operators_early_stopping_and_initial_population():
    # Two-point crossover (discrete) + initial_population + target_score
    gens_d = []
    res_d = DiscreteGA(
        [[0, 1] for _ in range(6)],
        DiscreteConfig(
            n_pop=20,
            n_gen=50,
            n_breed=8,
            n_mutate=8,
            n_compound=1,
            crossover="two_point",
            target_score=6.0,
            seed=42,
        ),
    ).fit(
        fitness_expr=genes.sum(),
        initial_population=[[1, 1, 1, 1, 1, 1]],
        on_generation=lambda g, b: gens_d.append(g) or True,
    )
    assert res_d.best_score == 6.0
    assert len(gens_d) == 1  # stopped immediately on target_score

    # Patience early stopping (discrete)
    gens_pat = []
    DiscreteGA(
        [[1] for _ in range(4)],
        DiscreteConfig(
            n_pop=10,
            n_gen=30,
            n_breed=4,
            n_mutate=4,
            n_compound=1,
            patience=3,
            tol=1e-6,
            seed=1,
        ),
    ).fit(
        fitness_expr=genes.sum(),
        on_generation=lambda g, b: gens_pat.append(g) or True,
    )
    assert len(gens_pat) == 4  # initial + 3 stale gens

    # Polynomial mutation (continuous) + initial_population + patience + target_score
    gens_c = []
    res_c = ContinuousGA(
        uniform_bounds(3, -5.0, 5.0),
        ContinuousConfig(
            n_pop=30,
            n_gen=40,
            n_breed=12,
            n_mutate=12,
            n_compound=1,
            mutation="polynomial",
            target_score=-0.01,
            seed=9,
        ),
    ).fit(
        fitness_expr=-(genes[0] ** 2 + genes[1] ** 2 + genes[2] ** 2),
        initial_population=[[0.0, 0.0, 0.0]],
        on_generation=lambda g, b: gens_c.append(g) or True,
    )
    assert res_c.best_score >= -0.01
    assert len(gens_c) == 1

    # Session & fit_multi with initial_population
    dsess = DiscreteGA(
        [[0, 1] for _ in range(4)],
        DiscreteConfig(n_pop=10, seed=1),
    ).session(fitness_expr=genes.sum(), initial_population=[[1, 1, 1, 1]])
    assert dsess.best_score == 4.0

    csess = ContinuousGA(
        uniform_bounds(2, -1.0, 1.0),
        ContinuousConfig(n_pop=10, mutation="polynomial", seed=1),
    ).session(fitness_expr=genes[0] + genes[1], initial_population=[[1.0, 1.0]])
    assert csess.best_score == 2.0
    csess.mutate()

    mo_d = DiscreteGA(
        [[0, 1] for _ in range(4)],
        DiscreteConfig(n_pop=12, n_gen=3, n_breed=6, n_mutate=6, crossover="two_point"),
    ).fit_multi(
        objectives_expr=[genes[0] + genes[1], genes[2] + genes[3]],
        initial_population=[[1, 1, 0, 0], [0, 0, 1, 1]],
    )
    assert len(mo_d.population) == 12

    mo_c = ContinuousGA(
        uniform_bounds(2, 0.0, 1.0),
        ContinuousConfig(
            n_pop=12, n_gen=3, n_breed=6, n_mutate=6, mutation="polynomial"
        ),
    ).fit_multi(
        objectives_expr=[genes[0], genes[1]],
        initial_population=[[0.0, 1.0], [1.0, 0.0]],
    )
    assert len(mo_c.population) == 12

    # Config & initial_population validation errors
    with pytest.raises(ValueError, match="Unsupported mutation"):
        ContinuousConfig(mutation="invalid")
    with pytest.raises(ValueError, match="patience must be >= 1"):
        DiscreteConfig(patience=0)
    with pytest.raises(ValueError, match="tol must be >= 0"):
        DiscreteConfig(tol=-1.0)
    with pytest.raises(ValueError, match="patience must be >= 1"):
        ContinuousConfig(patience=0)
    with pytest.raises(ValueError, match="tol must be >= 0"):
        ContinuousConfig(tol=-1.0)
    with pytest.raises(ValueError, match="initial_population\\[0\\] has length"):
        DiscreteGA([[0, 1], [0, 1]]).fit(
            fitness_expr=genes.sum(), initial_population=[[1]]
        )
    with pytest.raises(ValueError, match="initial_population\\[0\\] has length"):
        ContinuousGA(uniform_bounds(2, 0.0, 1.0)).fit(
            fitness_expr=genes.sum(), initial_population=[[1.0]]
        )
    with pytest.raises(ValueError, match="must be finite"):
        ContinuousGA(uniform_bounds(2, 0.0, 1.0)).fit(
            fitness_expr=genes.sum(), initial_population=[[float("nan"), 0.0]]
        )
    with pytest.raises(ValueError, match="duplicate gene"):
        DiscreteGA([[0, 1, 2], [0, 1, 2]], DiscreteConfig(n_pop=4, unique=True)).fit(
            fitness_expr=genes.sum(), initial_population=[[1, 1]]
        )
    with pytest.raises(ValueError, match="n_pop must be >= 1"):
        DiscreteGA([[0, 1]], DiscreteConfig(n_pop=0)).fit(fitness_expr=genes.sum())


def test_mixed_ga_single_multi_constraints_and_session():
    # Mixed space: [discrete mode in {0, 1, 2}, continuous x in (0.0, 5.0), discrete flag in range(2)]
    variables = [[0, 1, 2], (0.0, 5.0), range(2)]
    mga = MixedGA(
        variables,
        MixedConfig(
            n_pop=40,
            n_gen=20,
            n_breed=16,
            n_mutate=16,
            n_compound=1,
            seed=42,
        ),
    )

    # fitness_expr + constraints_expr + target_score
    res = mga.fit(
        fitness_expr=genes[0] * 2.0 + genes[1] + genes[2] * 3.0,
        constraints_expr=[genes[1] - 3.5],
        initial_population=[[2, 3.0, 1]],
    )
    assert isinstance(res, MixedResult)
    assert res.is_feasible is True
    assert len(res.top_n(2)[0]) == 2
    assert res.constraint_violations is not None
    best = res.best_individual
    assert isinstance(best[0], int)
    assert isinstance(best[1], float)
    assert isinstance(best[2], int)
    assert best[0] == 2
    assert best[2] == 1
    assert best[1] <= 3.5 + 1e-6
    assert res.best_score > 10.0

    # Python fitness + constraints + polynomial mutation + blend crossover + tournament
    res_py = MixedGA(
        [[0, 1], (0.0, 2.0)],
        MixedConfig(
            n_pop=24,
            n_gen=10,
            n_breed=10,
            n_mutate=10,
            crossover="blend",
            mutation="polynomial",
            selection="tournament",
            seed=7,
        ),
    ).fit(
        fitness=lambda ind: float(ind[0]) + ind[1],
        constraints=lambda ind: [ind[1] - 1.5],
    )
    assert res_py.best_individual[1] <= 1.5 + 1e-6

    # fitness_batch + constraints_batch + uniform crossover
    res_batch = MixedGA(
        [[0, 1], (0.0, 2.0)],
        MixedConfig(n_pop=16, n_gen=5, n_breed=6, n_mutate=6, crossover="uniform"),
    ).fit(
        fitness_batch=lambda pop: [float(r[0]) + r[1] for r in pop],
        constraints_batch=lambda pop: [[r[1] - 1.0] for r in pop],
    )
    assert len(res_batch.population) == 14

    # MixedSession
    msess = mga.session(fitness_expr=genes[0] + genes[1], init_pop=False)
    assert isinstance(msess, MixedSession)
    assert msess.population == []
    assert msess.best_score is None
    assert msess.best_individual is None
    assert msess.constraint_violations is None
    msess.create_random_pop()
    assert len(msess.population) == 40
    msess.step()
    msess.add_random_pop()
    assert msess.best_score is not None and msess.best_individual is not None

    msess_init = mga.session(
        fitness_expr=genes[0] + genes[1] + genes[2],
        constraints_expr=[genes[1] - 4.0],
        initial_population=[[2, 4.0, 1]],
    )
    assert msess_init.constraint_violations is not None
    assert len(msess_init.scores) == 40

    # Mixed fit_multi (objectives_expr, objectives_batch, objectives)
    mo_expr = mga.fit_multi(
        objectives_expr=[genes[0] + genes[2], genes[1]],
        constraints_expr=[genes[1] - 3.0],
        initial_population=[[2, 2.5, 1]],
    )
    front_inds, _ = mo_expr.pareto_front
    assert len(front_inds) > 0
    assert all(
        isinstance(ind[0], int) and isinstance(ind[1], float) for ind in front_inds
    )

    mo_batch = MixedGA(
        [[0, 1], (0.0, 1.0)],
        MixedConfig(n_pop=12, n_gen=3, n_breed=6, n_mutate=6, seed=1),
    ).fit_multi(
        objectives_batch=lambda pop: [[float(r[0]), r[1]] for r in pop],
        constraints_batch=lambda pop: [[r[1] - 0.8] for r in pop],
    )
    assert len(mo_batch.population) == 12

    mo_fn = MixedGA(
        [[0, 1], (0.0, 1.0)],
        MixedConfig(n_pop=12, n_gen=3, n_breed=6, n_mutate=6, seed=1),
    ).fit_multi(
        objectives=lambda ind: [float(ind[0]), ind[1]],
        constraints=lambda ind: [ind[1] - 0.8],
    )
    assert len(mo_fn.population) == 12

    # Validation errors
    with pytest.raises(ValueError, match="length 2"):
        MixedGA([(0.0, 1.0, 2.0)])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="variables cannot be empty"):
        MixedGA([]).fit(fitness_expr=genes.sum())
    with pytest.raises(ValueError, match="Provide exactly one"):
        mga.session()
    with pytest.raises(ValueError, match="Provide exactly one"):
        mga.fit()
    with pytest.raises(ValueError, match="Provide exactly one"):
        mga.fit_multi()


def test_minimize_history_eq_constraints_de_and_repair():
    # minimize=True + history + eq_constraints_expr + crossover="de"
    res_de = ContinuousGA(
        uniform_bounds(3, -3.0, 3.0),
        ContinuousConfig(
            n_pop=80,
            n_gen=40,
            n_breed=32,
            n_mutate=32,
            n_compound=1,
            crossover="de",
            minimize=True,
            eq_tol=1e-2,
            seed=42,
        ),
    ).fit(
        fitness_expr=genes[0] ** 2 + genes[1] ** 2 + genes[2] ** 2,
        eq_constraints_expr=[genes[0] + genes[1] - 1.0],
    )
    assert res_de.is_feasible
    assert len(res_de.history) == 40
    assert res_de.history[-1] <= res_de.history[0]
    assert abs(res_de.best_individual[0] + res_de.best_individual[1] - 1.0) <= 1e-2
    assert res_de.best_score < 0.6

    # minimize=True + target_score + DiscreteGA + repair
    res_d = DiscreteGA(
        uniform_slots(4, 0, 10),
        DiscreteConfig(
            n_pop=20,
            n_gen=15,
            n_breed=8,
            n_mutate=8,
            n_compound=1,
            minimize=True,
            target_score=4.0,
            seed=1,
        ),
    ).fit(
        fitness_expr=genes.sum(),
        eq_constraints_expr=[genes[0] - 2.0],
        repair=lambda ind: [max(1, g) for g in ind],
    )
    assert len(res_d.history) >= 1
    assert res_d.best_score >= 4.0
    assert all(g >= 1 for g in res_d.best_individual)

    # MixedGA with minimize=True + eq_constraints + repair + session
    mga_min = MixedGA(
        [[1, 2, 3], (0.0, 5.0)],
        MixedConfig(
            n_pop=24,
            n_gen=10,
            n_breed=10,
            n_mutate=10,
            n_compound=1,
            minimize=True,
            seed=5,
        ),
    )
    res_m = mga_min.fit(
        fitness_expr=genes[0] + genes[1],
        eq_constraints=lambda ind: [ind[1] - 2.0],
        repair=lambda ind: [ind[0], min(ind[1], 3.0)],
    )
    assert res_m.best_score <= 4.0
    assert len(res_m.history) == 10

    msess = mga_min.session(fitness_expr=genes[0] + genes[1])
    msess.step()
    assert msess.best_score is not None and len(msess.scores) > 0

    csess = ContinuousGA(
        uniform_bounds(2, 0.0, 2.0), ContinuousConfig(n_pop=10, minimize=True, seed=1)
    ).session(fitness_expr=genes[0] + genes[1])
    csess.step()
    assert csess.best_score is not None and len(csess.scores) > 0

    dsess = DiscreteGA(
        [[1, 2], [1, 2]], DiscreteConfig(n_pop=10, minimize=True, seed=1)
    ).session(fitness_expr=genes.sum())
    dsess.step()
    assert dsess.best_score is not None and len(dsess.scores) > 0

    # fit_multi with minimize=True + eq_constraints_batch + repair
    mo_d = DiscreteGA(
        [[0, 1], [0, 1]],
        DiscreteConfig(n_pop=10, n_gen=2, n_breed=4, n_mutate=4, minimize=True),
    ).fit_multi(
        objectives_expr=[genes[0], genes[1]],
        eq_constraints_batch=lambda pop: [[float(r[0] + r[1] - 1)] for r in pop],
        repair=lambda ind: [1, 0] if ind[0] + ind[1] == 0 else ind,
    )
    assert len(mo_d.pareto_front[0]) > 0

    mo_c = ContinuousGA(
        uniform_bounds(2, 0.0, 1.0),
        ContinuousConfig(n_pop=12, n_gen=3, n_breed=6, n_mutate=6, minimize=True),
    ).fit_multi(
        objectives_expr=[genes[0], genes[1]],
        repair=lambda ind: [min(x, 0.9) for x in ind],
    )
    assert all(x <= 0.9 + 1e-9 for ind in mo_c.population for x in ind)

    mo_m = mga_min.fit_multi(
        objectives_expr=[genes[0], genes[1]],
        repair=lambda ind: [ind[0], min(ind[1], 4.0)],
    )
    assert len(mo_m.population) == 24

    # Validation errors
    with pytest.raises(ValueError, match="eq_tol must be >= 0"):
        DiscreteConfig(eq_tol=-0.1)
    with pytest.raises(ValueError, match="repair returned length"):
        DiscreteGA([[0, 1]], DiscreteConfig(n_pop=4, n_gen=1)).fit(
            fitness_expr=genes.sum(), repair=lambda ind: [0, 1]
        )
    with pytest.raises(ValueError, match="repair returned length"):
        ContinuousGA(
            uniform_bounds(2, 0.0, 1.0), ContinuousConfig(n_pop=4, n_gen=1)
        ).fit(fitness_expr=genes.sum(), repair=lambda ind: [0.0])
    with pytest.raises(ValueError, match="non-finite"):
        ContinuousGA(
            uniform_bounds(2, 0.0, 1.0), ContinuousConfig(n_pop=4, n_gen=1)
        ).fit(fitness_expr=genes.sum(), repair=lambda ind: [float("nan"), 0.0])
    with pytest.raises(ValueError, match="repair returned length"):
        MixedGA([[0, 1], (0.0, 1.0)], MixedConfig(n_pop=4, n_gen=1)).fit(
            fitness_expr=genes.sum(), repair=lambda ind: [0]
        )
    with pytest.raises(ValueError, match="non-finite"):
        MixedGA([[0, 1], (0.0, 1.0)], MixedConfig(n_pop=4, n_gen=1)).fit(
            fitness_expr=genes.sum(), repair=lambda ind: [0, float("inf")]
        )


def test_nsga3_many_objective():
    # 4-objective DTLZ2 (7D -> 4 objectives, sum of f_i^2 = 1 on true Pareto front)
    n_var, n_obj = 7, 4
    g_expr = sum((genes[i] - 0.5) ** 2 for i in range(n_obj - 1, n_var))
    objs = []
    for m in range(n_obj):
        prod = 1.0 + g_expr
        for k in range(n_obj - 1 - m):
            prod = prod * Cos(0.5 * 3.141592653589793 * genes[k])
        if m > 0:
            prod = prod * Sin(0.5 * 3.141592653589793 * genes[n_obj - 1 - m])
        objs.append(prod)

    pareto = ContinuousGA(
        uniform_bounds(n_var, 0.0, 1.0),
        ContinuousConfig(
            n_pop=84,
            n_gen=20,
            n_breed=42,
            n_mutate=42,
            crossover="sbx",
            mutation="polynomial",
            minimize=True,
            seed=42,
        ),
    ).fit_multi(objectives_expr=objs, algorithm="nsga3", n_partitions=6)

    front_inds, front_objs = pareto.pareto_front
    assert len(front_inds) > 10
    mean_norm_sq = sum(sum(v * v for v in row) for row in front_objs) / len(front_objs)
    assert abs(mean_norm_sq - 1.0) < 0.25

    # Discrete & Mixed NSGA-III
    mo_d = DiscreteGA(
        [[0, 1] for _ in range(4)],
        DiscreteConfig(n_pop=16, n_gen=3, n_breed=8, n_mutate=8, seed=1),
    ).fit_multi(
        objectives_expr=[genes[0], genes[1], genes[2] + genes[3]],
        algorithm="nsga3",
        n_partitions=3,
    )
    assert len(mo_d.population) == 16

    mo_m = MixedGA(
        [[0, 1], (0.0, 1.0), (0.0, 1.0)],
        MixedConfig(n_pop=16, n_gen=3, n_breed=8, n_mutate=8, minimize=True, seed=1),
    ).fit_multi(
        objectives_expr=[genes[0], genes[1], genes[2]],
        algorithm="nsga3",
        n_partitions=3,
    )
    assert len(mo_m.population) == 16

    # Validation errors
    with pytest.raises(ValueError, match="Unsupported multi-objective algorithm"):
        ContinuousGA(uniform_bounds(2, 0.0, 1.0)).fit_multi(
            objectives_expr=[genes[0], genes[1]], algorithm="bad"
        )
    with pytest.raises(ValueError, match="n_partitions must be >= 1"):
        ContinuousGA(uniform_bounds(2, 0.0, 1.0)).fit_multi(
            objectives_expr=[genes[0], genes[1]], algorithm="nsga3", n_partitions=0
        )


def test_pso_and_cmaes_continuous_solvers():
    # PSO on 3D Sphere + inequality constraint + minimize=True
    res_pso = ContinuousGA(
        uniform_bounds(3, -3.0, 3.0),
        ContinuousConfig(
            n_pop=40,
            n_gen=30,
            n_compound=1,
            algorithm="pso",
            minimize=True,
            seed=42,
        ),
    ).fit(
        fitness_expr=genes[0] ** 2 + genes[1] ** 2 + genes[2] ** 2,
        constraints_expr=[1.0 - (genes[0] + genes[1])],
        initial_population=[[0.5, 0.5, 0.0]],
    )
    assert res_pso.is_feasible
    assert res_pso.best_score < 0.55
    assert len(res_pso.history) == 30

    # CMA-ES on 5D Rosenbrock + minimize=True
    rosen5 = sum(
        100.0 * (genes[i + 1] - genes[i] ** 2) ** 2 + (1.0 - genes[i]) ** 2
        for i in range(4)
    )
    res_cma = ContinuousGA(
        uniform_bounds(5, -3.0, 3.0),
        ContinuousConfig(
            n_pop=30,
            n_gen=80,
            n_compound=1,
            mutation_sigma=0.2,
            algorithm="cmaes",
            minimize=True,
            seed=42,
        ),
    ).fit(
        fitness_expr=rosen5,
        initial_population=[[0.0] * 5],
    )
    assert res_cma.best_score < 1.0
    assert len(res_cma.history) == 80

    # Constrained CMA-ES + early stop
    res_cma_c = ContinuousGA(
        uniform_bounds(2, -2.0, 2.0),
        ContinuousConfig(
            n_pop=20,
            n_gen=30,
            n_compound=1,
            algorithm="cmaes",
            target_score=1.3,
            seed=7,
        ),
    ).fit(
        fitness_expr=genes[0] + genes[1],
        constraints_expr=[genes[0] ** 2 + genes[1] ** 2 - 1.0],
    )
    assert res_cma_c.is_feasible
    assert res_cma_c.best_score >= 1.3

    with pytest.raises(ValueError, match="Unsupported continuous algorithm"):
        ContinuousConfig(algorithm="bad")


def test_combined_evaluate_and_evaluate_batch():
    # DiscreteGA.fit with evaluate_batch (2-tuple) verifying single call per generation
    calls = 0

    def disc_eval_batch(pop):
        nonlocal calls
        calls += 1
        scores = [float(sum(ind)) for ind in pop]
        g = [[float(sum(ind) - 6)] for ind in pop]
        return scores, g

    res_d = DiscreteGA(
        uniform_slots(3, 0, 5),
        DiscreteConfig(
            n_pop=20, n_gen=5, n_breed=10, n_mutate=10, n_compound=1, seed=1
        ),
    ).fit(evaluate_batch=disc_eval_batch)
    assert res_d.is_feasible
    assert res_d.best_score == 6.0
    assert calls == 6  # init + 5 gens (no wasted trailing restart)

    # DiscreteGA.session + ContinuousGA.session + ContinuousGA.fit + MixedGA.session/fit with evaluate
    sess_d = DiscreteGA(
        uniform_slots(2, 0, 5),
        DiscreteConfig(n_pop=10, n_breed=4, n_mutate=4, seed=1),
    ).session(evaluate=lambda ind: (float(sum(ind)), [float(ind[0] - 3)]))
    sess_d.step()
    assert sess_d.constraint_violations is not None

    res_cf = ContinuousGA(
        uniform_bounds(2, -2.0, 2.0),
        ContinuousConfig(
            n_pop=20,
            n_gen=6,
            n_breed=10,
            n_mutate=10,
            n_compound=1,
            minimize=True,
            seed=2,
        ),
    ).fit(evaluate=lambda ind: (ind[0] ** 2 + ind[1] ** 2, [-ind[0]]))
    assert res_cf.is_feasible

    sess_m = MixedGA(
        [(0.0, 2.0), [0, 1]],
        MixedConfig(n_pop=10, n_breed=4, n_mutate=4, seed=3),
    ).session(evaluate=lambda ind: (float(ind[0] + ind[1]), [float(ind[0] - 1.5)]))
    sess_m.step()
    assert sess_m.constraint_violations is not None

    # ContinuousGA.session + MixedGA.fit with evaluate (3-tuple with eq constraint)
    sess = ContinuousGA(
        uniform_bounds(2, -2.0, 2.0),
        ContinuousConfig(n_pop=10, n_breed=4, n_mutate=4, minimize=True, seed=2),
    ).session(
        evaluate=lambda ind: (
            ind[0] ** 2 + ind[1] ** 2,
            [-ind[0]],
            [ind[0] + ind[1] - 1.0],
        )
    )
    sess.step()
    assert sess.constraint_violations is not None

    res_m = MixedGA(
        [(0.0, 2.0), [0, 1]],
        MixedConfig(n_pop=20, n_gen=6, n_breed=10, n_mutate=10, n_compound=1, seed=3),
    ).fit(
        evaluate=lambda ind: (
            ind[0] + ind[1],
            [ind[0] - 1.5],
            [ind[1] - 1.0],
        )
    )
    assert res_m.is_feasible
    assert res_m.best_score > 2.0

    # fit_multi with evaluate_batch (3-tuple) and evaluate (2-tuple) on all solvers
    res_dm = DiscreteGA(
        uniform_slots(2, 0, 5),
        DiscreteConfig(n_pop=20, n_gen=4, n_breed=10, n_mutate=10, seed=4),
    ).fit_multi(
        evaluate_batch=lambda pop: (
            [[float(ind[0]), float(ind[1])] for ind in pop],
            [[float(ind[0] + ind[1] - 5)] for ind in pop],
            [[0.0] for _ in pop],
        )
    )
    assert len(res_dm.pareto_front[0]) >= 1

    res_cm = ContinuousGA(
        uniform_bounds(2, 0.0, 2.0),
        ContinuousConfig(n_pop=20, n_gen=4, n_breed=10, n_mutate=10, seed=5),
    ).fit_multi(evaluate=lambda ind: ([ind[0], ind[1]], [ind[0] + ind[1] - 2.0]))
    assert len(res_cm.pareto_front[0]) >= 1

    res_mm = MixedGA(
        [(0.0, 2.0), [0, 1]],
        MixedConfig(n_pop=20, n_gen=4, n_breed=10, n_mutate=10, seed=6),
    ).fit_multi(
        evaluate_batch=lambda pop: (
            [[float(ind[0]), float(ind[1])] for ind in pop],
            [[float(ind[0]) - 1.5] for ind in pop],
        )
    )
    assert len(res_mm.pareto_front[0]) >= 1

    # Cache eviction branch (> 10000 items) & validation errors
    big_pop = [[i, 0] for i in range(10005)]
    _ = DiscreteGA(
        uniform_slots(2, 0, 20000),
        DiscreteConfig(n_pop=10005, n_gen=0, n_compound=1),
    ).fit(
        evaluate=lambda ind: (float(ind[0]), [0.0]),
        initial_population=big_pop,
    )

    with pytest.raises(ValueError, match="at most one of evaluate"):
        DiscreteGA([[0, 1]]).fit(
            evaluate=lambda x: (0.0, []), evaluate_batch=lambda p: ([], [])
        )
    with pytest.raises(ValueError, match="Cannot combine evaluate"):
        ContinuousGA([(0.0, 1.0)]).fit(
            evaluate=lambda x: (0.0, []), fitness=lambda x: 0.0
        )
    with pytest.raises(ValueError, match="evaluate must return"):
        DiscreteGA([[0, 1]], DiscreteConfig(n_pop=2, n_gen=1, n_compound=1)).fit(
            evaluate=lambda x: 1.0
        )
    with pytest.raises(ValueError, match="evaluate_batch must return"):
        DiscreteGA([[0, 1]], DiscreteConfig(n_pop=2, n_gen=1, n_compound=1)).fit(
            evaluate_batch=lambda p: [1.0 for _ in p]
        )


def test_budget_limits_and_eliminate_duplicates():
    # Config validation
    with pytest.raises(ValueError, match="max_time must be > 0"):
        DiscreteConfig(max_time=0.0)
    with pytest.raises(ValueError, match="max_evals must be >= 1"):
        DiscreteConfig(max_evals=0)

    # max_evals stops early across GA, PSO, CMA-ES, Mixed, and NSGA-II
    eval_calls = 0

    def count_batch(pop):
        nonlocal eval_calls
        eval_calls += len(pop)
        return [-sum(x * x for x in ind) for ind in pop]

    ContinuousGA(
        uniform_bounds(2, -1.0, 1.0),
        ContinuousConfig(
            n_pop=10, n_gen=50, n_breed=10, n_mutate=10, max_evals=35, seed=1
        ),
    ).fit(fitness_batch=count_batch)
    assert eval_calls <= 60  # stopped far short of 50 gens * 20

    res_pso = ContinuousGA(
        uniform_bounds(2, -1.0, 1.0),
        ContinuousConfig(n_pop=10, n_gen=50, algorithm="pso", max_evals=25, seed=1),
    ).fit(fitness_expr=-(genes[0] ** 2 + genes[1] ** 2))
    assert len(res_pso.history) <= 3

    res_cma = ContinuousGA(
        uniform_bounds(2, -1.0, 1.0),
        ContinuousConfig(n_pop=10, n_gen=50, algorithm="cmaes", max_evals=25, seed=1),
    ).fit(fitness_expr=-(genes[0] ** 2 + genes[1] ** 2))
    assert len(res_cma.history) <= 3

    # max_time stops before running all 10000 gens
    res_t = DiscreteGA(
        uniform_slots(2, 0, 10),
        DiscreteConfig(n_pop=10, n_gen=10000, n_compound=5, max_time=0.005, seed=1),
    ).fit(fitness_expr=genes[0] + genes[1])
    assert len(res_t.history) < 10000

    # Mixed + Multi max_evals / max_time + eliminate_duplicates=True
    res_dup_d = DiscreteGA(
        uniform_slots(2, 0, 2),
        DiscreteConfig(
            n_pop=10,
            n_gen=3,
            n_breed=10,
            n_mutate=10,
            n_compound=1,
            eliminate_duplicates=True,
            max_evals=15,
            seed=1,
        ),
    ).fit(fitness_expr=genes[0] + genes[1])
    assert len({tuple(r) for r in res_dup_d.population}) == len(res_dup_d.population)

    res_dup_c = ContinuousGA(
        uniform_bounds(2, 0.0, 1.0),
        ContinuousConfig(
            n_pop=10,
            n_gen=3,
            n_breed=10,
            n_mutate=10,
            n_compound=1,
            eliminate_duplicates=True,
            seed=1,
        ),
    ).fit(fitness_expr=genes[0] + genes[1], initial_population=[[0.5, 0.5]] * 5)
    assert len({tuple(r) for r in res_dup_c.population}) == len(res_dup_c.population)

    res_dup_m = MixedGA(
        [(0.0, 1.0), [0, 1]],
        MixedConfig(
            n_pop=10,
            n_gen=3,
            n_breed=10,
            n_mutate=10,
            n_compound=1,
            eliminate_duplicates=True,
            max_time=0.5,
            seed=1,
        ),
    ).fit(fitness_expr=genes[0] + genes[1], initial_population=[[0.5, 1.0]] * 5)
    assert len({tuple(r) for r in res_dup_m.population}) == len(res_dup_m.population)

    # NSGA-II max_evals + max_time + eliminate_duplicates
    DiscreteGA(
        uniform_slots(2, 0, 5),
        DiscreteConfig(
            n_pop=10,
            n_gen=20,
            n_breed=10,
            n_mutate=10,
            eliminate_duplicates=True,
            max_evals=20,
            seed=1,
        ),
    ).fit_multi(objectives_expr=[genes[0], genes[1]])

    ContinuousGA(
        uniform_bounds(2, 0.0, 1.0),
        ContinuousConfig(
            n_pop=10,
            n_gen=100,
            n_breed=10,
            n_mutate=10,
            eliminate_duplicates=True,
            max_time=0.005,
            seed=1,
        ),
    ).fit_multi(objectives_expr=[genes[0], genes[1]])

    MixedGA(
        [(0.0, 1.0), [0, 1]],
        MixedConfig(
            n_pop=10,
            n_gen=100,
            n_breed=10,
            n_mutate=10,
            eliminate_duplicates=True,
            max_evals=20,
            max_time=0.5,
            seed=1,
        ),
    ).fit_multi(objectives_expr=[genes[0], genes[1]])


def test_pareto_indicators_and_mcdm():
    # 2D maximization front: (1, 3), (2, 2), (3, 1) with ref (0, 0) -> HV = 1*3 + 1*2 + 1*1 = 6.0
    pr = ParetoResult(
        population=[[1], [2], [3], [0]],
        objectives=[[1.0, 3.0], [2.0, 2.0], [3.0, 1.0], [0.5, 0.5]],
        ranks=[0, 0, 0, 1],
    )
    assert pr.hypervolume([0.0, 0.0]) == pytest.approx(6.0)
    assert pr.igd([[1.0, 3.0], [3.0, 1.0]]) == pytest.approx(0.0)
    ind, obj = pr.pseudo_weights([1.0, 0.0])
    assert ind == [3] and obj == [3.0, 1.0]

    # 1D and 3D hypervolume
    pr1 = ParetoResult(population=[[1], [2]], objectives=[[2.0], [5.0]], ranks=[0, 0])
    assert pr1.hypervolume([1.0]) == pytest.approx(4.0)
    pr3 = ParetoResult(
        population=[[1], [2]],
        objectives=[[2.0, 2.0, 2.0], [3.0, 1.0, 3.0]],
        ranks=[0, 0],
    )
    assert pr3.hypervolume([0.0, 0.0, 0.0]) == pytest.approx(13.0)

    # Minimization mode
    pr_min = ParetoResult(
        population=[[1], [2]],
        objectives=[[1.0, 2.0], [2.0, 1.0]],
        ranks=[0, 0],
        minimize=True,
    )
    assert pr_min.hypervolume([3.0, 3.0]) == pytest.approx(3.0)
    ind_m, _ = pr_min.pseudo_weights([0.9, 0.1])
    assert ind_m == [1]

    # Degenerate identical span in pseudo_weights
    pr_same = ParetoResult(
        population=[[1], [2]],
        objectives=[[1.0, 2.0], [1.0, 2.0]],
        ranks=[0, 0],
    )
    assert pr_same.pseudo_weights([1.0, 1.0])[0] == [1]

    # Empty front and validation errors
    pr_empty: ParetoResult[int] = ParetoResult(
        population=[[0]], objectives=[[1.0, 1.0]], ranks=[1]
    )
    assert pr_empty.hypervolume([0.0, 0.0]) == 0.0
    assert (
        ParetoResult(population=[[0]], objectives=[[0.0, 0.0]], ranks=[0]).hypervolume(
            [1.0, 1.0]
        )
        == 0.0
    )

    with pytest.raises(ValueError, match="ref_point length"):
        pr.hypervolume([0.0])
    with pytest.raises(ValueError, match="must be non-empty"):
        pr_empty.igd([[0.0, 0.0]])
    with pytest.raises(ValueError, match="Pareto front is empty"):
        pr_empty.pseudo_weights([1.0, 1.0])
    with pytest.raises(ValueError, match="weights length"):
        pr.pseudo_weights([1.0])
    with pytest.raises(ValueError, match="non-negative with positive sum"):
        pr.pseudo_weights([0.0, 0.0])


def test_lbest_pso_sep_cmaes_moead_and_session_population():
    # MixedConfig rejects non-GA algorithm
    with pytest.raises(ValueError, match="MixedGA only supports algorithm='ga'"):
        MixedConfig(algorithm="cmaes")
    with pytest.raises(ValueError, match="Unsupported pso_topology"):
        ContinuousConfig(pso_topology="ring")

    # lbest PSO on 3D sphere
    res_lbest = ContinuousGA(
        uniform_bounds(3, -3.0, 3.0),
        ContinuousConfig(
            n_pop=24,
            n_gen=40,
            n_compound=1,
            algorithm="pso",
            pso_topology="lbest",
            minimize=True,
            seed=42,
        ),
    ).fit(fitness_expr=genes[0] ** 2 + genes[1] ** 2 + genes[2] ** 2)
    assert res_lbest.best_score < 0.1

    # sep-CMA-ES on 30D sphere
    res_sep = ContinuousGA(
        uniform_bounds(30, -3.0, 3.0),
        ContinuousConfig(
            n_pop=20,
            n_gen=120,
            n_compound=1,
            mutation_sigma=0.3,
            algorithm="sep-cmaes",
            minimize=True,
            seed=7,
        ),
    ).fit(fitness_expr=sum(genes[i] ** 2 for i in range(30)))
    assert res_sep.best_score < 0.5

    # MOEA/D on DiscreteGA, ContinuousGA (with constraints + minimize + on_generation), MixedGA
    res_mo_d = DiscreteGA(
        uniform_slots(3, 0, 5),
        DiscreteConfig(n_pop=20, n_gen=10, seed=1),
    ).fit_multi(
        objectives_expr=[genes[0] + genes[1], genes[2]],
        algorithm="moead",
    )
    assert len(res_mo_d.pareto_front[0]) >= 1

    gens_m = []
    res_mo_c = ContinuousGA(
        uniform_bounds(3, 0.0, 1.0),
        ContinuousConfig(n_pop=20, n_gen=15, minimize=True, seed=2),
    ).fit_multi(
        objectives_expr=[genes[0], (genes[1] - 0.5) ** 2 + genes[2] ** 2],
        constraints_expr=[genes[0] + genes[1] - 1.5],
        on_generation=lambda g, fs: gens_m.append((g, fs)) or True,
        algorithm="moead",
    )
    assert len(gens_m) == 15
    assert res_mo_c.hypervolume([1.5, 2.0]) > 0.0

    res_mo_mix = MixedGA(
        [(0.0, 1.0), [0, 1, 2]],
        MixedConfig(n_pop=16, n_gen=10, minimize=True, seed=3),
    ).fit_multi(
        objectives_expr=[genes[0], genes[1] + (1.0 - genes[0])],
        algorithm="moead",
    )
    assert len(res_mo_mix.pareto_front[0]) >= 1

    # Two-layer Das-Dennis (6 objectives, n_partitions=6) on NSGA-III
    res_6obj = ContinuousGA(
        uniform_bounds(6, 0.0, 1.0),
        ContinuousConfig(n_pop=40, n_gen=4, n_breed=20, n_mutate=20, seed=5),
    ).fit_multi(
        objectives_expr=[genes[i] for i in range(6)],
        algorithm="nsga3",
        n_partitions=6,
    )
    assert len(res_6obj.pareto_front[0]) >= 1

    # Writable session.population across all three sessions
    sd = DiscreteGA([[0, 1], [0, 1]], DiscreteConfig(n_pop=4, seed=1)).session(
        fitness_expr=genes.sum()
    )
    sd.population = [[1, 1], [0, 1], [1, 0]]
    sd.evaluate()
    assert sd.best_score == 2.0

    sc = ContinuousGA(
        [(0.0, 1.0), (0.0, 1.0)], ContinuousConfig(n_pop=4, seed=1)
    ).session(fitness_expr=genes.sum())
    sc.population = [[0.9, 0.9], [0.2, 0.3]]
    sc.evaluate()
    assert sc.best_score == pytest.approx(1.8)

    sm = MixedGA([(0.0, 1.0), [0, 1]], MixedConfig(n_pop=4, seed=1)).session(
        fitness_expr=genes.sum()
    )
    sm.population = [[0.8, 1], [0.1, 0]]
    sm.evaluate()
    assert sm.best_score == pytest.approx(1.8)


def test_adversarial_memory_safety_deep_ast_and_capsules():
    # 1. Out-of-bounds lookup indices via initial_population, repair, and session.population
    dga = DiscreteGA([[0, 1], [0, 1]], DiscreteConfig(n_pop=4, n_gen=1, n_compound=1))
    lu_expr = (
        genes.sum_lookup([10.0, 20.0])
        + genes.tour_lookup([[0.0, 1.0], [2.0, 0.0]])
        + pair.lookup_genes([[0.0, 3.0], [4.0, 0.0]]).pairwise_sum()
    )
    with pytest.raises(ValueError, match="not in slots"):
        dga.fit(fitness_expr=lu_expr, initial_population=[[-1, 0]])
    with pytest.raises(ValueError, match="not in slots"):
        dga.fit(fitness_expr=lu_expr, initial_population=[[999999, 0]])
    with pytest.raises(ValueError, match="not in slots"):
        dga.fit(fitness_expr=lu_expr, repair=lambda _ind: [-1, 0])

    sess = dga.session(fitness_expr=lu_expr)
    with pytest.raises(ValueError, match="not in slots"):
        sess.population = [[-1, 0]]
    with pytest.raises(ValueError, match="has length"):
        sess.population = [[0]]

    # 2. Null function pointer in ctypes CapsuleScorer rejected cleanly
    class NullCapsuleScorer(ctypes.Structure):
        _fields_ = [("func", ctypes.c_void_p), ("user_data", ctypes.c_size_t)]

    null_scorer = NullCapsuleScorer(func=0, user_data=0)
    pycapsule_new = ctypes.pythonapi.PyCapsule_New
    pycapsule_new.restype = ctypes.py_object
    pycapsule_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    null_cap = pycapsule_new(ctypes.byref(null_scorer), b"gars.batch_scorer", None)
    with pytest.raises(ValueError, match="func cannot be null"):
        dga.fit(fitness_capsule=null_cap)

    # 3. Deep 3000-node left-deep and right-deep Expr and PairExpr (stack spill > 32 + Rayon)
    left_deep = genes[0]
    for _ in range(3000):
        left_deep = left_deep + 1.0
    right_deep = lit(0.0)
    for _ in range(60):
        right_deep = genes[0] + (genes[1] + right_deep)
    pair_deep = pair.gi
    for _ in range(1000):
        pair_deep = pair_deep + 1.0
    deep_where = (
        when(left_deep > 0.0).then(right_deep + pair_deep.pairwise_sum()).otherwise(0.0)
    )

    res_deep = ContinuousGA(
        uniform_bounds(2, 0.0, 1.0),
        ContinuousConfig(
            n_pop=64,
            n_gen=2,
            n_breed=8,
            n_mutate=8,
            n_compound=1,
            parallel_threshold=16,
            seed=1,
        ),
    ).fit(fitness_expr=deep_where)
    assert res_deep.best_score > 1000.0

    res_deep_d = DiscreteGA(
        [[1, 2], [3, 4]],
        DiscreteConfig(
            n_pop=32,
            n_gen=1,
            n_breed=4,
            n_mutate=4,
            n_compound=1,
            parallel_threshold=8,
            seed=1,
        ),
    ).fit(fitness_expr=deep_where)
    assert res_deep_d.best_score > 1000.0


def test_adversarial_determinism_domains_and_operators():
    # 4. Parallel seed determinism (n_pop >= parallel_threshold) across all 3 solvers
    d_cfg = DiscreteConfig(n_pop=128, n_gen=3, parallel_threshold=16, seed=99)
    r1 = DiscreteGA(uniform_slots(5, 0, 10), d_cfg).fit(fitness_expr=genes.sum())
    r2 = DiscreteGA(uniform_slots(5, 0, 10), d_cfg).fit(fitness_expr=genes.sum())
    assert r1.population == r2.population and r1.scores == r2.scores

    c_cfg = ContinuousConfig(n_pop=128, n_gen=3, parallel_threshold=16, seed=99)
    c1 = ContinuousGA(uniform_bounds(4, -2.0, 2.0), c_cfg).fit(fitness_expr=genes.sum())
    c2 = ContinuousGA(uniform_bounds(4, -2.0, 2.0), c_cfg).fit(fitness_expr=genes.sum())
    assert c1.population == c2.population and c1.scores == c2.scores

    m_cfg = MixedConfig(n_pop=128, n_gen=3, parallel_threshold=16, seed=99)
    m1 = MixedGA([[0, 1, 2], (-1.0, 1.0)], m_cfg).fit(fitness_expr=genes.sum())
    m2 = MixedGA([[0, 1, 2], (-1.0, 1.0)], m_cfg).fit(fitness_expr=genes.sum())
    assert m1.population == m2.population and m1.scores == m2.scores

    # 5. Domain validation on MixedGA and unique=True on DiscreteGA
    mga = MixedGA([[0, 10], (0.0, 1.0)], MixedConfig(n_pop=4, n_gen=1, n_compound=1))
    with pytest.raises(ValueError, match="not in allowed choices"):
        mga.fit(fitness_expr=genes.sum(), initial_population=[[5, 0.5]])
    with pytest.raises(ValueError, match="must be an integer"):
        mga.fit(fitness_expr=genes.sum(), initial_population=[[0.4, 0.5]])
    with pytest.raises(ValueError, match="not in allowed choices"):
        mga.fit(fitness_expr=genes.sum(), repair=lambda _ind: [99, 0.5])
    ms = mga.session(fitness_expr=genes.sum())
    with pytest.raises(ValueError, match="not in allowed choices"):
        ms.population = [[7, 0.5]]
    with pytest.raises(ValueError, match="non-finite"):
        ms.population = [[0, float("nan")]]
    with pytest.raises(ValueError, match="has length"):
        ms.population = [[0]]

    cs = ContinuousGA([(0.0, 1.0), (0.0, 1.0)], ContinuousConfig(n_pop=4)).session(
        fitness_expr=genes.sum()
    )
    with pytest.raises(ValueError, match="must be finite"):
        cs.population = [[float("nan"), 0.5]]
    with pytest.raises(ValueError, match="has length"):
        cs.population = [[0.5]]

    uga = DiscreteGA([[0, 1], [1, 2]], DiscreteConfig(n_pop=4, n_gen=1, unique=True))
    with pytest.raises(ValueError, match="duplicate gene"):
        uga.fit(fitness_expr=genes.sum(), repair=lambda _ind: [1, 1])
    us = uga.session(fitness_expr=genes.sum())
    with pytest.raises(ValueError, match="duplicate gene"):
        us.population = [[1, 1]]

    # 6. Heterogeneous unique=True in MOEA/D and rigid-slot mutate_pop
    het_slots = [[0, 1], [1, 2], [2, 3], [4]]
    mo_het = DiscreteGA(
        het_slots,
        DiscreteConfig(
            n_pop=20, n_gen=12, n_breed=10, n_mutate=10, unique=True, seed=7
        ),
    ).fit_multi(
        objectives_expr=[genes[0] + genes[1], genes[2] + genes[3]], algorithm="moead"
    )
    for ind in mo_het.population:
        assert len(set(ind)) == 4
        assert all(ind[j] in het_slots[j] for j in range(4))

    rigid_slots = [[0, 1], [0, 1], [2, 3], [2, 3]]
    res_rigid = DiscreteGA(
        rigid_slots,
        DiscreteConfig(
            n_pop=20, n_gen=10, n_breed=10, n_mutate=10, unique=True, seed=3
        ),
    ).fit(fitness_expr=genes[0] + 2.0 * genes[2])
    for ind in res_rigid.population:
        assert len(set(ind)) == 4
        assert all(ind[j] in rigid_slots[j] for j in range(4))

    # 7. Genuine DE crossover in MixedGA (fit + fit_multi) and ContinuousGA.fit_multi
    res_m_de = MixedGA(
        [[0, 1, 2], (-2.0, 2.0), (-2.0, 2.0)],
        MixedConfig(n_pop=24, n_gen=10, n_breed=12, n_mutate=6, crossover="de", seed=1),
    ).fit(fitness_expr=genes[0] - (genes[1] ** 2 + genes[2] ** 2))
    assert res_m_de.best_score > 1.8

    for alg in ("nsga2", "moead"):
        mo_c_de = ContinuousGA(
            uniform_bounds(3, 0.0, 1.0),
            ContinuousConfig(
                n_pop=16, n_gen=6, n_breed=8, n_mutate=4, crossover="de", seed=2
            ),
        ).fit_multi(
            objectives_expr=[genes[0], 1.0 - genes[0] - genes[1] ** 2], algorithm=alg
        )
        assert len(mo_c_de.pareto_front[0]) >= 1

        mo_m_de = MixedGA(
            [[0, 1], (0.0, 1.0), (0.0, 1.0)],
            MixedConfig(
                n_pop=16, n_gen=6, n_breed=8, n_mutate=4, crossover="de", seed=2
            ),
        ).fit_multi(
            objectives_expr=[genes[0] + genes[1], 1.0 - genes[2]], algorithm=alg
        )
        assert len(mo_m_de.pareto_front[0]) >= 1

    # 16. MixedGA 2-choice discrete mutation never no-ops (even with duplicate choice entries)
    ms_flip = MixedGA(
        [[10, 10, 20]], MixedConfig(n_pop=1, n_mutate=20, seed=5)
    ).session(fitness_expr=genes[0], initial_population=[[10]])
    ms_flip.mutate()
    mutated_vals = [row[0] for row in ms_flip.population[1:]]
    assert all(v == 20 for v in mutated_vals)


def test_adversarial_cmaes_multiobjective_patience_and_nan():
    # 9. Ragged and empty multi-objective returns + compute_hypervolume validation
    with pytest.raises(ValueError, match="at least 1 objective"):
        DiscreteGA([[0, 1]], DiscreteConfig(n_pop=4, n_gen=1)).fit_multi(
            objectives=lambda _ind: []
        )
    with pytest.raises(ValueError, match="row 1 has length 1, expected 2"):
        ContinuousGA([(0.0, 1.0)], ContinuousConfig(n_pop=4, n_gen=1)).fit_multi(
            objectives_batch=lambda pop: [[1.0, 2.0]] + [[1.0]] * (len(pop) - 1)
        )
    gen_step = 0

    def changing_dim(pop):
        nonlocal gen_step
        gen_step += 1
        return [[1.0, 2.0] if gen_step == 1 else [1.0, 2.0, 3.0] for _ in pop]

    with pytest.raises(ValueError, match="expected 2"):
        MixedGA([[0, 1], (0.0, 1.0)], MixedConfig(n_pop=4, n_gen=2)).fit_multi(
            objectives_batch=changing_dim
        )

    from gars._core import compute_hypervolume

    with pytest.raises(ValueError, match="at least 1 objective"):
        compute_hypervolume([[]], [], False)
    with pytest.raises(ValueError, match="must be finite"):
        compute_hypervolume([[1.0, 2.0]], [float("nan"), 0.0], False)
    with pytest.raises(ValueError, match="row 1 has length 1, expected 2"):
        compute_hypervolume([[1.0, 2.0], [1.0]], [0.0, 0.0], False)

    # 10. CMA-ES zero-gen in-bounds evaluation, warm-start retention, and constrained IPOP
    res_cma0 = ContinuousGA(
        [(5.0, 10.0), (5.0, 10.0)],
        ContinuousConfig(
            n_pop=6, n_gen=0, n_compound=1, algorithm="cmaes", minimize=True, seed=1
        ),
    ).fit(fitness_expr=genes[0] + genes[1])
    assert all(5.0 <= x <= 10.0 for ind in res_cma0.population for x in ind)
    assert 10.0 <= res_cma0.best_score <= 20.0

    res_cma_warm = ContinuousGA(
        [(5.0, 10.0), (5.0, 10.0)],
        ContinuousConfig(
            n_pop=6, n_gen=0, n_compound=0, algorithm="cmaes", minimize=True, seed=1
        ),
    ).fit(fitness_expr=genes[0] + genes[1], initial_population=[[5.0, 5.0]])
    assert res_cma_warm.best_individual == [5.0, 5.0]
    assert res_cma_warm.best_score == pytest.approx(10.0)

    res_cma_ipop = ContinuousGA(
        uniform_bounds(2, -3.0, 3.0),
        ContinuousConfig(
            n_pop=8,
            n_gen=60,
            n_compound=3,
            patience=5,
            algorithm="cmaes",
            minimize=True,
            seed=4,
        ),
    ).fit(
        fitness_expr=(genes[0] - 1.0) ** 2 + (genes[1] - 1.0) ** 2,
        constraints_expr=[1.5 - (genes[0] + genes[1])],
    )
    assert res_cma_ipop.is_feasible
    assert all(
        res_cma_ipop.history[i + 1] <= res_cma_ipop.history[i] + 1e-12
        for i in range(len(res_cma_ipop.history) - 1)
    )

    # 12. Patience stops current round and still runs remaining n_compound restarts
    rounds_seen: list[int] = []
    DiscreteGA(
        [[1, 1]],
        DiscreteConfig(
            n_pop=6, n_gen=20, n_breed=2, n_mutate=2, n_compound=3, patience=2, seed=1
        ),
    ).fit(
        fitness_expr=genes[0],
        on_generation=lambda g, _b: rounds_seen.append(g) is None or True,
    )
    # Each of the 3 rounds runs gens 0, 1, 2 before patience=2 ends that round -> 9 total gens
    assert rounds_seen == [0, 1, 2, 0, 1, 2, 0, 1, 2]

    # 13 & 14. NaN fitness/objective poisoning, Log(x<=0), lookup_genes on continuous/mixed
    res_nan = ContinuousGA(
        [(-2.0, 2.0)],
        ContinuousConfig(
            n_pop=10, n_gen=5, n_breed=4, n_mutate=4, n_compound=1, seed=1
        ),
    ).fit(
        fitness=lambda ind: float("nan") if ind[0] < 0.0 else ind[0],
        initial_population=[[-1.0], [0.5]],
    )
    assert not np.isnan(res_nan.best_score)
    assert res_nan.best_score >= 0.5

    res_nan_c = ContinuousResult(
        population=[[0.0], [1.0], [2.0]],
        scores=[float("nan"), 5.0, 3.0],
        constraint_violations=[0.0, float("nan"), 0.0],
        minimize=True,
    )
    assert res_nan_c.is_feasible is True
    assert res_nan_c.best_individual == [2.0]
    assert res_nan_c.best_score == 3.0

    all_nan_cv = ContinuousResult(
        population=[[0.0]],
        scores=[1.0],
        constraint_violations=[float("nan")],
    )
    assert all_nan_cv.is_feasible is False

    # Log(x) on [0.0, 0.5] must maximize near 0.5 (not alias x<=0 to 0.0!)
    res_log = ContinuousGA(
        [(0.0, 0.5)],
        ContinuousConfig(
            n_pop=30, n_gen=15, n_breed=12, n_mutate=12, n_compound=1, seed=1
        ),
    ).fit(fitness_expr=Log(genes[0]), initial_population=[[0.0], [0.4]])
    assert res_log.best_individual[0] >= 0.4
    assert res_log.best_score < 0.0

    with pytest.raises(ValueError, match="lookup_genes"):
        ContinuousGA([(0.0, 1.0), (0.0, 1.0)]).fit(
            fitness_expr=pair.lookup_genes([[1.0, 2.0], [3.0, 4.0]]).pairwise_sum()
        )
    with pytest.raises(ValueError, match="lookup_genes"):
        MixedGA([[0, 1], (0.0, 1.0)]).fit(
            fitness_expr=pair.lookup_genes([[1.0, 2.0], [3.0, 4.0]]).pairwise_sum()
        )

    # Multi-objective NaN handling + ParetoResult NaN guards
    mo_nan = ContinuousGA(
        [(-1.0, 1.0), (0.0, 1.0)],
        ContinuousConfig(n_pop=12, n_gen=4, n_breed=6, n_mutate=6, seed=1),
    ).fit_multi(
        objectives=lambda ind: (
            [float("nan"), 0.0] if ind[0] < 0.0 else [ind[0], ind[1]]
        ),
        initial_population=[[-0.5, 0.5], [0.5, 0.5]],
    )
    pf_inds, pf_objs = mo_nan.pareto_front
    assert len(pf_inds) >= 1
    assert not any(np.isnan(v) for row in pf_objs for v in row)

    pr_w = ParetoResult(population=[[1]], objectives=[[1.0, 2.0]], ranks=[0])
    with pytest.raises(ValueError, match="non-negative with positive sum"):
        pr_w.pseudo_weights([float("nan"), 1.0])

    # 19. Constrained NSGA-III with extreme infeasible outlier & MOEA/D eliminate_duplicates
    mo_n3_c = ContinuousGA(
        uniform_bounds(3, 0.0, 2.0),
        ContinuousConfig(
            n_pop=20, n_gen=6, n_breed=10, n_mutate=10, minimize=True, seed=3
        ),
    ).fit_multi(
        objectives=lambda ind: (
            [-1e12, -1e12, -1e12]
            if ind[0] > 1.0
            else [ind[0], ind[1], (1.0 - ind[0] * 0.5) + ind[2]]
        ),
        constraints=lambda ind: [ind[0] - 1.0],
        algorithm="nsga3",
        n_partitions=3,
    )
    assert all(ind[0] <= 1.0 + 1e-9 for ind in mo_n3_c.pareto_front[0])

    mo_moead_dedup = DiscreteGA(
        uniform_slots(3, 0, 3),
        DiscreteConfig(n_pop=12, n_gen=6, eliminate_duplicates=True, seed=2),
    ).fit_multi(
        objectives_expr=[genes[0] + genes[1], genes[2]],
        initial_population=[[0, 0, 0]] * 6,
        algorithm="moead",
    )
    assert len({tuple(r) for r in mo_moead_dedup.population}) == len(
        mo_moead_dedup.population
    )


def test_adversarial_python_api_contracts():
    # 11. DiscreteResult.top_n on permutations, binary vectors, and by_set=True
    from gars.solver import DiscreteResult

    perm_res = DiscreteResult(
        population=[[0, 1, 2, 3], [0, 1, 2, 3], [0, 2, 1, 3], [3, 2, 1, 0]],
        scores=[10.0, 10.0, 9.0, 8.0],
    )
    p_inds, p_scores = perm_res.top_n(3, min_diff=1)
    assert p_inds == [[0, 1, 2, 3], [0, 2, 1, 3], [3, 2, 1, 0]]
    assert p_scores == [10.0, 9.0, 8.0]

    bin_res = DiscreteResult(
        population=[[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]],
        scores=[5.0, 4.0, 3.0],
    )
    b_inds, _ = bin_res.top_n(3, min_diff=2)
    assert len(b_inds) == 3

    sub_res = DiscreteResult(
        population=[[1, 2, 4], [2, 1, 4], [1, 3, 4]],
        scores=[10.0, 9.5, 9.0],
    )
    s_inds, _ = sub_res.top_n(2, min_diff=1, by_set=True)
    assert s_inds == [[1, 2, 4], [1, 3, 4]]

    # 14a. Expr.__bool__ rejects ambiguous truthiness / chained comparisons
    with pytest.raises(TypeError, match="Truth value of an Expr is ambiguous"):
        bool(genes[0] == 1)
    with pytest.raises(TypeError, match="Truth value of an Expr is ambiguous"):
        _ = 0 < genes[0] < 1

    # 15. session.population setter clears stale scores/cvs and guards breed()
    for sess, new_pop in [
        (
            DiscreteGA([[0, 1], [0, 1]], DiscreteConfig(n_pop=4, seed=1)).session(
                fitness_expr=genes.sum(), constraints_expr=[genes.sum() - 1.0]
            ),
            [[0, 0], [1, 0]],
        ),
        (
            ContinuousGA(
                [(0.0, 1.0), (0.0, 1.0)], ContinuousConfig(n_pop=4, seed=1)
            ).session(fitness_expr=genes.sum(), constraints_expr=[genes.sum() - 1.0]),
            [[0.1, 0.2], [0.3, 0.4]],
        ),
        (
            MixedGA([[0, 1], (0.0, 1.0)], MixedConfig(n_pop=4, seed=1)).session(
                fitness_expr=genes.sum(), constraints_expr=[genes.sum() - 1.0]
            ),
            [[0, 0.2], [1, 0.4]],
        ),
    ]:
        sess.population = new_pop
        assert sess.scores == []
        assert sess.best_score is None
        assert sess.best_individual is None
        assert sess.constraint_violations is None
        with pytest.raises(ValueError, match="call evaluate\\(\\) before breed\\(\\)"):
            sess.breed()
        sess.step()
        assert sess.best_score is not None
        assert sess.best_individual is not None
        assert sess.constraint_violations is not None

    # 17. _adapt_evaluate_args defensive copy on in-place mutation + generator materialization
    batch_calls = 0

    def mutating_gen_batch(pop):
        nonlocal batch_calls
        batch_calls += 1
        assert pop[0] == pop.tolist()[0]
        assert pop[-1] == pop.tolist()[-1]
        assert len(pop[:2]) == 2
        assert pop == pop.tolist()
        assert repr(pop).startswith("[")
        scores = (float(sum(r)) for r in list(pop))
        g = ((float(sum(r) - 2) for _ in (0,)) for r in list(pop))
        h = ((0.0,) for _ in list(pop))
        pop.clear()
        assert len(pop) == 0
        assert np.asarray(pop).shape == (0, 2)
        return scores, g, h

    res_eb = DiscreteGA(
        [[0, 1], [0, 1]],
        DiscreteConfig(n_pop=6, n_gen=2, n_breed=2, n_mutate=2, n_compound=1, seed=1),
    ).fit(evaluate_batch=mutating_gen_batch)
    assert res_eb.is_feasible
    assert batch_calls == 3

    # Direct numpy ndarray returns (1D/2D float64, int64, float32, Fortran-ordered) + dimension checks
    def np_eval_batch(pop):
        assert memoryview(pop).ndim == 2
        assert pop[0] == pop.tolist()[0]
        assert pop[-1] == pop.tolist()[-1]
        assert len(pop[:2]) == 2
        assert pop == pop.tolist()
        assert repr(pop).startswith("[")
        arr = np.asarray(pop)
        scores = arr.sum(axis=1).astype(np.float32)
        g = np.column_stack([arr[:, 0] - 0.8, arr[:, 1] - 0.8])
        return scores, g

    res_np_eb = ContinuousGA(
        uniform_bounds(2, 0.0, 1.0),
        ContinuousConfig(n_pop=8, n_gen=2, n_breed=4, n_mutate=4, n_compound=1, seed=1),
    ).fit(evaluate_batch=np_eval_batch)
    assert res_np_eb.is_feasible

    res_np_int = DiscreteGA(
        uniform_slots(2, 0, 4),
        DiscreteConfig(n_pop=8, n_gen=2, n_breed=4, n_mutate=4, n_compound=1, seed=1),
    ).fit(fitness_batch=lambda pop: np.asarray(pop).sum(axis=1))
    assert res_np_int.best_score <= 6.0

    res_np_mo = ContinuousGA(
        uniform_bounds(2, 0.0, 1.0),
        ContinuousConfig(n_pop=8, n_gen=2, n_breed=4, n_mutate=4, seed=1),
    ).fit_multi(
        objectives_batch=lambda pop: np.column_stack(
            [np.asarray(pop)[:, 0], np.asarray(pop)[:, 1]]
        )
    )
    assert len(res_np_mo.pareto_front[0]) >= 1

    with pytest.raises(TypeError, match="Expected 1D"):
        DiscreteGA([[0, 1]], DiscreteConfig(n_pop=4, n_gen=1, n_compound=1)).fit(
            fitness_batch=lambda pop: np.zeros((len(pop), 2))
        )
    with pytest.raises(TypeError, match="Expected 2D"):
        DiscreteGA([[0, 1]], DiscreteConfig(n_pop=4, n_gen=1, n_compound=1)).fit_multi(
            objectives_batch=lambda pop: np.zeros(len(pop))
        )
    with pytest.raises(TypeError, match="Expected 2D"):
        DiscreteGA([[0, 1]], DiscreteConfig(n_pop=4, n_gen=1, n_compound=1)).fit(
            fitness_batch=lambda pop: np.zeros(len(pop)),
            constraints_batch=lambda pop: np.zeros(len(pop)),
        )

    # Multi-scale CMA-ES & sep-CMA-ES scale invariance across 1e8 bound-span ratio
    ms_bounds = [(1e-5, 1e-4), (1e3, 1e4)]
    ms_expr = ((genes[0] - 4.2e-5) / 1e-5) ** 2 + ((genes[1] - 7300.0) / 1e3) ** 2
    for cma_alg in ("cmaes", "sep-cmaes"):
        res_ms = ContinuousGA(
            ms_bounds,
            ContinuousConfig(
                n_pop=16,
                n_gen=80,
                n_compound=1,
                algorithm=cma_alg,
                minimize=True,
                seed=7,
            ),
        ).fit(fitness_expr=ms_expr)
        assert res_ms.best_score < 1e-8

    # Constant scalar fitness_expr (e.g. degenerated sum() -> 0) works cleanly
    res_const = DiscreteGA(
        [[0, 1]], DiscreteConfig(n_pop=4, n_gen=1, n_compound=1)
    ).fit(fitness_expr=2.5)
    assert res_const.best_score == 2.5

    res_es = DiscreteGA(
        [[0, 1], [0, 1]],
        DiscreteConfig(n_pop=6, n_gen=2, n_breed=2, n_mutate=2, n_compound=1, seed=1),
    ).fit(evaluate=lambda ind: (float(sum(ind)), (float(sum(ind) - 1),), (0.0,)))
    assert res_es.is_feasible
    assert res_es.best_score == 1.0

    # 18. Config validation against NaN / Inf floats and negative integers
    for bad_kwargs, pat in [
        ({"n_gen": -1}, "n_gen must be >= 0"),
        ({"n_breed": -1}, "n_breed must be >= 0"),
        ({"n_mutate": -1}, "n_mutate must be >= 0"),
        ({"n_compound": -1}, "n_compound must be >= 0"),
        ({"tournament_k": 0}, "tournament_k must be >= 1"),
        ({"parallel_threshold": -1}, "parallel_threshold must be >= 0"),
        ({"seed": -1}, "seed must be in"),
        ({"seed": 1 << 64}, "seed must be in"),
        ({"tol": float("nan")}, "tol must be >= 0"),
        ({"eq_tol": float("nan")}, "eq_tol must be >= 0"),
        ({"target_score": float("nan")}, "target_score cannot be NaN"),
        ({"max_time": float("nan")}, "max_time must be > 0"),
        ({"max_time": float("inf")}, "max_time must be > 0"),
    ]:
        with pytest.raises(ValueError, match=pat):
            DiscreteConfig(**bad_kwargs)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="mutation_sigma must be > 0"):
        ContinuousConfig(mutation_sigma=float("nan"))
    with pytest.raises(ValueError, match="low must be strictly less than high"):
        uniform_bounds(2, float("nan"), 1.0)


def test_expr_simd_i64_select_and_const_ops():
    rng = np.random.default_rng(123)
    pop = rng.integers(0, 3, size=(70, 4)).tolist()
    slots = uniform_slots(4, 0, 3)
    w0 = [1.5, 2.0, 0.5, 3.0]
    w1 = [0.5, 1.0, 2.5, 1.5]
    w2 = [2.0, 0.5, 1.5, 2.0]
    w3 = [1.0, 3.0, 1.0, 0.5]
    tbl0 = [10.0, 20.0, 30.0]
    tbl1 = [1.0, 4.0, 9.0]
    tour_m = [[0.0, 2.0, 5.0], [3.0, 0.0, 4.0], [6.0, 1.0, 0.0]]

    d0, d1, d2, d3 = (
        genes.dot_nz(w0),
        genes.dot_nz(w1),
        genes.dot_nz(w2),
        genes.dot_nz(w3),
    )
    cond = ((d0 <= 4.0) & (d1 <= 4.0)) | ~(d2 > 3.5)
    fit_e = (
        when(cond)
        .then((genes[0] + 1.0) ** 2 + d3 / 2.0)
        .otherwise(10.0 - d0 - genes[1] / 0.0)
    )
    con_e = [
        genes.sum_lookup(tbl0) + genes.sum_lookup(tbl1) - 85.0,
        genes.tour_lookup(tour_m) + genes.dot(w0) - 20.0,
    ]

    def py_fit(ind: list[int]) -> float:
        v0 = sum(w for g, w in zip(ind, w0) if g != 0)
        v1 = sum(w for g, w in zip(ind, w1) if g != 0)
        v2 = sum(w for g, w in zip(ind, w2) if g != 0)
        v3 = sum(w for g, w in zip(ind, w3) if g != 0)
        if ((v0 <= 4.0) and (v1 <= 4.0)) or not (v2 > 3.5):
            return float((ind[0] + 1.0) ** 2 + v3 / 2.0)
        return float(10.0 - v0)

    def py_con(ind: list[int]) -> list[float]:
        s_lu = sum(tbl0[g] + tbl1[g] for g in ind) - 85.0
        t_lu = sum(tour_m[ind[j]][ind[(j + 1) % 4]] for j in range(4))
        dot0 = sum(g * w for g, w in zip(ind, w0))
        return [float(s_lu), float(t_lu + dot0 - 20.0)]

    cfg0 = DiscreteConfig(n_pop=70, n_gen=0, n_compound=1)
    r_expr = DiscreteGA(slots, cfg0).fit(
        fitness_expr=fit_e, constraints_expr=con_e, initial_population=pop
    )
    r_py = DiscreteGA(slots, cfg0).fit(
        fitness=py_fit, constraints=py_con, initial_population=pop
    )
    assert r_expr.scores == pytest.approx(r_py.scores)
    assert r_expr.constraint_violations == pytest.approx(r_py.constraint_violations)

    # Multi-objective 3-way DotNz + PairExpr Select + 1-gene TourLookup
    mo_e = DiscreteGA(slots, cfg0).fit_multi(
        objectives_expr=[
            d0 + d1 + d2,
            when((pair.gi == pair.gj) | (pair.i + 1 == pair.j))
            .then(pair.gj - pair.gi + 2.0)
            .otherwise(0.5)
            .pairwise_sum(),
        ],
        initial_population=pop,
    )
    for ind, obj_row in zip(mo_e.population, mo_e.objectives):
        exp0 = sum((w0[j] + w1[j] + w2[j]) for j, g in enumerate(ind) if g != 0)
        exp1 = 0.0
        for i in range(4):
            for j in range(i + 1, 4):
                exp1 += (
                    float(ind[j] - ind[i] + 2.0)
                    if (ind[i] == ind[j] or i + 1 == j)
                    else 0.5
                )
        assert obj_row == pytest.approx([exp0, exp1])

    r_1g = DiscreteGA([[1]], DiscreteConfig(n_pop=4, n_gen=0, n_compound=1)).fit(
        fitness_expr=genes.tour_lookup([[7.0, 8.0], [9.0, 11.0]]),
        initial_population=[[1], [1], [1], [1]],
    )
    assert r_1g.scores == [11.0, 11.0, 11.0, 11.0]
