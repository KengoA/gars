"""Benchmark gars against DEAP, PyGAD, pymoo, and radiate on classic GA problems."""

import argparse
import random
import time

import numpy as np
from gars import (
    GA,
    ContinuousConfig,
    ContinuousGA,
    GAConfig,
    genes,
    pair,
    uniform_bounds,
    uniform_slots,
    when,
)
from gars_bench_capsules import (
    make_fantasy_scorer_capsule,
    make_knapsack_scorer_capsule,
    make_mkp_scorer_capsule,
    make_nqueens_scorer_capsule,
    make_sum_scorer_capsule,
    make_tsp_scorer_capsule,
)

# Problem 1: Integer Sum
SUM_GENES = 16
SUM_LOW = 0
SUM_HIGH = 100

# Problem 2: 0/1 Knapsack (50 items)
_KP_RNG = random.Random(42)
KP_ITEMS = 50
KP_WEIGHTS = np.array([_KP_RNG.randint(5, 50) for _ in range(KP_ITEMS)], dtype=float)
KP_VALUES = np.array([_KP_RNG.randint(10, 100) for _ in range(KP_ITEMS)], dtype=float)
KP_CAP = float(int(KP_WEIGHTS.sum() * 0.4))

# Problem 3: N-Queens (N=16)
NQ_N = 16

# Problem 4: Multi-dimensional Knapsack (50 items, 3 constraints)
_MKP_RNG = random.Random(123)
MKP_ITEMS = 50
MKP_WEIGHTS = np.array(
    [[_MKP_RNG.randint(5, 50) for _ in range(MKP_ITEMS)] for _ in range(3)],
    dtype=float,
)
MKP_VALUES = np.array(
    [_MKP_RNG.randint(10, 100) for _ in range(MKP_ITEMS)], dtype=float
)
MKP_CAPS = [float(int(row.sum() * 0.4)) for row in MKP_WEIGHTS]

# Problem 5: Traveling Salesman (N=20 cities)
_TSP_RNG = random.Random(99)
TSP_N = 20
_TSP_COORDS = [
    (_TSP_RNG.uniform(0, 100), _TSP_RNG.uniform(0, 100)) for _ in range(TSP_N)
]
TSP_DIST = np.array(
    [
        [((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5 for x2, y2 in _TSP_COORDS]
        for x1, y1 in _TSP_COORDS
    ],
    dtype=float,
)

# Problem 6: Fantasy NBA Lineup (60 players, 8 heterogeneous slots, $50,000 cap)
_FAN_RNG = random.Random(77)
_FAN_ROLES = ["PG", "SG", "SF", "PF", "C", "G", "F", "UTIL"]
_BASE_POS = ["PG", "SG", "SF", "PF", "C"]
_FAN_PLAYERS = []
for _i in range(60):
    _p = _BASE_POS[_i % 5]
    _elig = {_p, "UTIL"}
    if _p in ("PG", "SG"):
        _elig.add("G")
    if _p in ("SF", "PF"):
        _elig.add("F")
    _sal = _FAN_RNG.randint(35, 118) * 100
    _fpts = round(_sal / 200.0 + _FAN_RNG.uniform(-5.0, 12.0), 1)
    _FAN_PLAYERS.append((_elig, float(_sal), _fpts))
FAN_SLOTS = [
    [idx for idx, (elig, _, _) in enumerate(_FAN_PLAYERS) if role in elig]
    for role in _FAN_ROLES
]
FAN_SALARIES = np.array([p[1] for p in _FAN_PLAYERS], dtype=float)
FAN_FPTS = np.array([p[2] for p in _FAN_PLAYERS], dtype=float)
FAN_CAP = 50000.0


def _bench_loop(warmup_fn, run_fn, runs: int) -> tuple[list[float], list[float]]:
    warmup_fn()
    times, scores = [], []
    for _ in range(runs):
        t0 = time.perf_counter()
        best = run_fn()
        times.append((time.perf_counter() - t0) * 1000)
        scores.append(float(best))
    return times, scores


# --- Problem 1: Integer Sum ---
def run_sum_suite(n_pop: int, n_gen: int, runs: int) -> None:
    slots = uniform_slots(SUM_GENES, SUM_LOW, SUM_HIGH)
    mc = GAConfig(
        n_pop=n_pop, n_gen=n_gen, n_breed=n_pop // 2, n_mutate=n_pop // 2, n_compound=1
    )
    w_mc = GAConfig(n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1)
    cap = make_sum_scorer_capsule()

    def _gars_cap():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_capsule=cap),
            lambda: GA(slots, mc).fit(fitness_capsule=cap).best_score,
            runs,
        )

    def _gars_expr():
        expr = genes.sum()
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_expr=expr),
            lambda: GA(slots, mc).fit(fitness_expr=expr).best_score,
            runs,
        )

    def _gars_batch():
        fn = lambda pop: np.asarray(pop, dtype=float).sum(axis=1).tolist()  # noqa: E731
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_batch=fn),
            lambda: GA(slots, mc).fit(fitness_batch=fn).best_score,
            runs,
        )

    def _gars_py():
        fn = lambda ind: float(sum(ind))  # noqa: E731
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness=fn),
            lambda: GA(slots, mc).fit(fitness=fn).best_score,
            runs,
        )

    def _deap():
        from deap import base, creator, tools

        if not hasattr(creator, "SumFit"):
            creator.create("SumFit", base.Fitness, weights=(1.0,))
            creator.create("SumInd", list, fitness=creator.SumFit)
        tb = base.Toolbox()
        tb.register("attr", random.randint, SUM_LOW, SUM_HIGH - 1)
        tb.register("ind", tools.initRepeat, creator.SumInd, tb.attr, SUM_GENES)
        tb.register("pop", tools.initRepeat, list, tb.ind)
        tb.register("eval", lambda ind: (float(sum(ind)),))
        tb.register("mate", tools.cxUniform, indpb=0.5)
        tb.register(
            "mut",
            tools.mutUniformInt,
            low=SUM_LOW,
            up=SUM_HIGH - 1,
            indpb=1 / SUM_GENES,
        )
        tb.register("sel", tools.selTournament, tournsize=3)

        def _once(pn, gn):
            pop = tb.pop(n=pn)
            for i in pop:
                i.fitness.values = tb.eval(i)
            for _ in range(gn):
                off = [tb.clone(i) for i in tb.sel(pop, len(pop))]
                for c1, c2 in zip(off[::2], off[1::2]):
                    if random.random() < 0.7:
                        tb.mate(c1, c2)
                        del c1.fitness.values, c2.fitness.values
                for m in off:
                    if random.random() < 0.3:
                        tb.mut(m)
                        del m.fitness.values
                for i in off:
                    if not i.fitness.valid:
                        i.fitness.values = tb.eval(i)
                pop = off
            return max(i.fitness.values[0] for i in pop)

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    def _pygad():
        import pygad

        def _once(pn, gn):
            g = pygad.GA(
                num_generations=gn,
                num_parents_mating=max(2, pn // 4),
                fitness_func=lambda _g, sol, _idx: float(np.sum(sol)),
                sol_per_pop=pn,
                num_genes=SUM_GENES,
                gene_type=int,
                init_range_low=SUM_LOW,
                init_range_high=SUM_HIGH,
                random_mutation_min_val=SUM_LOW,
                random_mutation_max_val=SUM_HIGH,
                mutation_by_replacement=True,
                suppress_warnings=True,
            )
            g.run()
            return float(g.best_solution()[1])

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    def _pymoo():
        from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA
        from pymoo.core.problem import Problem
        from pymoo.operators.crossover.ux import UniformCrossover
        from pymoo.operators.mutation.pm import PolynomialMutation
        from pymoo.operators.repair.rounding import RoundingRepair
        from pymoo.operators.sampling.rnd import IntegerRandomSampling
        from pymoo.optimize import minimize

        class SumProb(Problem):
            def __init__(self):
                super().__init__(
                    n_var=SUM_GENES, n_obj=1, xl=SUM_LOW, xu=SUM_HIGH - 1, vtype=int
                )

            def _evaluate(self, x, out, *args, **kwargs):
                out["F"] = -np.sum(x, axis=1)

        def _once(pn, gn):
            algo = PymooGA(
                pop_size=pn,
                sampling=IntegerRandomSampling(),
                crossover=UniformCrossover(),
                mutation=PolynomialMutation(repair=RoundingRepair()),
                eliminate_duplicates=False,
            )
            return float(-minimize(SumProb(), algo, ("n_gen", gn), verbose=False).F[0])

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    def _radiate():
        import radiate as rd

        def _once(pn, gn):
            eng = (
                rd.Engine.int(
                    SUM_GENES,
                    init_range=(SUM_LOW, SUM_HIGH),
                    bounds=(SUM_LOW, SUM_HIGH),
                )
                .fitness(lambda ind: float(sum(ind)))
                .size(pn)
                .limit(rd.Limit.generations(gn))
            )
            return float(eng.run().score[0])

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    _print_table(
        f"Integer Sum ({SUM_GENES} ints in [{SUM_LOW}, {SUM_HIGH}) | n_pop={n_pop}, n_gen={n_gen}, runs={runs})",
        [
            ("gars (capsule)", _gars_cap),
            ("gars (expr)", _gars_expr),
            ("gars (python)", _gars_py),
            ("gars (batch)", _gars_batch),
            ("radiate", _radiate),
            ("deap", _deap),
            ("pygad", _pygad),
            ("pymoo", _pymoo),
        ],
    )


# --- Problem 2: 0/1 Knapsack ---
def run_knapsack_suite(n_pop: int, n_gen: int, runs: int) -> None:
    slots = uniform_slots(KP_ITEMS, 0, 2)
    mc = GAConfig(
        n_pop=n_pop, n_gen=n_gen, n_breed=n_pop // 2, n_mutate=n_pop // 2, n_compound=1
    )
    w_mc = GAConfig(n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1)
    w_list = KP_WEIGHTS.tolist()
    v_list = KP_VALUES.tolist()

    def _kp_single(ind):
        wt = sum(w for g, w in zip(ind, w_list) if g)
        if wt > KP_CAP:
            return KP_CAP - wt
        return sum(v for g, v in zip(ind, v_list) if g)

    def _kp_batch(pop):
        arr = np.asarray(pop, dtype=float)
        wts = arr @ KP_WEIGHTS
        vals = arr @ KP_VALUES
        return np.where(wts <= KP_CAP, vals, KP_CAP - wts).tolist()

    def _gars_cap():
        cap = make_knapsack_scorer_capsule(w_list, v_list, KP_CAP)
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_capsule=cap),
            lambda: GA(slots, mc).fit(fitness_capsule=cap).best_score,
            runs,
        )

    def _gars_expr():
        wt = genes.dot_nz(w_list)
        val = genes.dot_nz(v_list)
        expr = when(wt <= KP_CAP).then(val).otherwise(KP_CAP - wt)
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_expr=expr),
            lambda: GA(slots, mc).fit(fitness_expr=expr).best_score,
            runs,
        )

    def _gars_batch():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_batch=_kp_batch),
            lambda: GA(slots, mc).fit(fitness_batch=_kp_batch).best_score,
            runs,
        )

    def _gars_py():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness=_kp_single),
            lambda: GA(slots, mc).fit(fitness=_kp_single).best_score,
            runs,
        )

    def _deap():
        from deap import base, creator, tools

        if not hasattr(creator, "KpFit"):
            creator.create("KpFit", base.Fitness, weights=(1.0,))
            creator.create("KpInd", list, fitness=creator.KpFit)
        tb = base.Toolbox()
        tb.register("attr", random.randint, 0, 1)
        tb.register("ind", tools.initRepeat, creator.KpInd, tb.attr, KP_ITEMS)
        tb.register("pop", tools.initRepeat, list, tb.ind)
        tb.register("eval", lambda ind: (_kp_single(ind),))
        tb.register("mate", tools.cxUniform, indpb=0.5)
        tb.register("mut", tools.mutFlipBit, indpb=1 / KP_ITEMS)
        tb.register("sel", tools.selTournament, tournsize=3)

        def _once(pn, gn):
            pop = tb.pop(n=pn)
            for i in pop:
                i.fitness.values = tb.eval(i)
            for _ in range(gn):
                off = [tb.clone(i) for i in tb.sel(pop, len(pop))]
                for c1, c2 in zip(off[::2], off[1::2]):
                    if random.random() < 0.7:
                        tb.mate(c1, c2)
                        del c1.fitness.values, c2.fitness.values
                for m in off:
                    if random.random() < 0.3:
                        tb.mut(m)
                        del m.fitness.values
                for i in off:
                    if not i.fitness.valid:
                        i.fitness.values = tb.eval(i)
                pop = off
            return max(i.fitness.values[0] for i in pop)

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    def _pygad():
        import pygad

        def _once(pn, gn):
            g = pygad.GA(
                num_generations=gn,
                num_parents_mating=max(2, pn // 4),
                fitness_func=lambda _g, sol, _idx: _kp_single(sol),
                sol_per_pop=pn,
                num_genes=KP_ITEMS,
                gene_type=int,
                init_range_low=0,
                init_range_high=2,
                random_mutation_min_val=0,
                random_mutation_max_val=2,
                mutation_by_replacement=True,
                suppress_warnings=True,
            )
            g.run()
            return float(g.best_solution()[1])

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    def _pymoo():
        from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA
        from pymoo.core.problem import Problem
        from pymoo.operators.crossover.ux import UniformCrossover
        from pymoo.operators.mutation.bitflip import BitflipMutation
        from pymoo.operators.sampling.rnd import BinaryRandomSampling
        from pymoo.optimize import minimize

        class KpProb(Problem):
            def __init__(self):
                super().__init__(n_var=KP_ITEMS, n_obj=1, xl=0, xu=1, vtype=bool)

            def _evaluate(self, x, out, *args, **kwargs):
                arr = x.astype(float)
                wts = arr @ KP_WEIGHTS
                vals = arr @ KP_VALUES
                out["F"] = -np.where(wts <= KP_CAP, vals, KP_CAP - wts)

        def _once(pn, gn):
            algo = PymooGA(
                pop_size=pn,
                sampling=BinaryRandomSampling(),
                crossover=UniformCrossover(),
                mutation=BitflipMutation(),
                eliminate_duplicates=False,
            )
            return float(-minimize(KpProb(), algo, ("n_gen", gn), verbose=False).F[0])

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    def _radiate():
        import radiate as rd

        def _once(pn, gn):
            eng = (
                rd.Engine.int(KP_ITEMS, init_range=(0, 2), bounds=(0, 2))
                .fitness(_kp_single)
                .size(pn)
                .limit(rd.Limit.generations(gn))
            )
            return float(eng.run().score[0])

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    _print_table(
        f"0/1 Knapsack ({KP_ITEMS} items, cap={int(KP_CAP)} | n_pop={n_pop}, n_gen={n_gen}, runs={runs})",
        [
            ("gars (capsule)", _gars_cap),
            ("gars (expr)", _gars_expr),
            ("gars (batch)", _gars_batch),
            ("gars (python)", _gars_py),
            ("radiate", _radiate),
            ("deap", _deap),
            ("pygad", _pygad),
            ("pymoo", _pymoo),
        ],
    )


# --- Problem 3: N-Queens (N=16) ---
def run_nqueens_suite(n_pop: int, n_gen: int, runs: int) -> None:
    slots = uniform_slots(NQ_N, 0, NQ_N)
    mc = GAConfig(
        n_pop=n_pop,
        n_gen=n_gen,
        n_breed=n_pop // 2,
        n_mutate=n_pop // 2,
        n_compound=1,
        unique=True,
    )
    w_mc = GAConfig(
        n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1, unique=True
    )

    def _nq_single(ind):
        conflicts = 0
        for i in range(NQ_N):
            for j in range(i + 1, NQ_N):
                if abs(ind[i] - ind[j]) == j - i:
                    conflicts += 1
        return float(-conflicts)

    def _nq_batch(pop):
        arr = np.asarray(pop, dtype=int)
        cols = np.arange(NQ_N)
        d1 = arr - cols
        d2 = arr + cols
        scores = []
        for r in range(arr.shape[0]):
            c = (NQ_N - len(np.unique(d1[r]))) + (NQ_N - len(np.unique(d2[r])))
            scores.append(float(-c))
        return scores

    def _gars_cap():
        cap = make_nqueens_scorer_capsule()
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_capsule=cap),
            lambda: GA(slots, mc).fit(fitness_capsule=cap).best_score,
            runs,
        )

    def _gars_expr():
        expr = -((pair.gi - pair.gj).abs() == (pair.j - pair.i)).pairwise_sum()
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_expr=expr),
            lambda: GA(slots, mc).fit(fitness_expr=expr).best_score,
            runs,
        )

    def _gars_py():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness=_nq_single),
            lambda: GA(slots, mc).fit(fitness=_nq_single).best_score,
            runs,
        )

    def _gars_batch():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_batch=_nq_batch),
            lambda: GA(slots, mc).fit(fitness_batch=_nq_batch).best_score,
            runs,
        )

    def _deap():
        from deap import base, creator, tools

        if not hasattr(creator, "NqFit"):
            creator.create("NqFit", base.Fitness, weights=(1.0,))
            creator.create("NqInd", list, fitness=creator.NqFit)
        tb = base.Toolbox()
        tb.register("indices", random.sample, range(NQ_N), NQ_N)
        tb.register("ind", tools.initIterate, creator.NqInd, tb.indices)
        tb.register("pop", tools.initRepeat, list, tb.ind)
        tb.register("eval", lambda ind: (_nq_single(ind),))
        tb.register("mate", tools.cxPartialyMatched)
        tb.register("mut", tools.mutShuffleIndexes, indpb=1 / NQ_N)
        tb.register("sel", tools.selTournament, tournsize=3)

        def _once(pn, gn):
            pop = tb.pop(n=pn)
            for i in pop:
                i.fitness.values = tb.eval(i)
            for _ in range(gn):
                off = [tb.clone(i) for i in tb.sel(pop, len(pop))]
                for c1, c2 in zip(off[::2], off[1::2]):
                    if random.random() < 0.7:
                        tb.mate(c1, c2)
                        del c1.fitness.values, c2.fitness.values
                for m in off:
                    if random.random() < 0.3:
                        tb.mut(m)
                        del m.fitness.values
                for i in off:
                    if not i.fitness.valid:
                        i.fitness.values = tb.eval(i)
                pop = off
            return max(i.fitness.values[0] for i in pop)

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    def _pymoo():
        from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA
        from pymoo.core.problem import Problem
        from pymoo.operators.crossover.ox import OrderCrossover
        from pymoo.operators.mutation.inversion import InversionMutation
        from pymoo.operators.sampling.rnd import PermutationRandomSampling
        from pymoo.optimize import minimize

        class NqProb(Problem):
            def __init__(self):
                super().__init__(n_var=NQ_N, n_obj=1, xl=0, xu=NQ_N - 1, vtype=int)

            def _evaluate(self, x, out, *args, **kwargs):
                out["F"] = -np.asarray(_nq_batch(x), dtype=float)

        def _once(pn, gn):
            algo = PymooGA(
                pop_size=pn,
                sampling=PermutationRandomSampling(),
                crossover=OrderCrossover(),
                mutation=InversionMutation(),
                eliminate_duplicates=False,
            )
            return float(-minimize(NqProb(), algo, ("n_gen", gn), verbose=False).F[0])

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    def _radiate():
        import radiate as rd

        def _once(pn, gn):
            eng = (
                rd.Engine.permutation(list(range(NQ_N)))
                .fitness(_nq_single)
                .size(pn)
                .limit(rd.Limit.generations(gn))
            )
            return float(eng.run().score[0])

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    _print_table(
        f"N-Queens (N={NQ_N}, unique=True, optimal=0 | n_pop={n_pop}, n_gen={n_gen}, runs={runs})",
        [
            ("gars (capsule)", _gars_cap),
            ("gars (expr)", _gars_expr),
            ("gars (python)", _gars_py),
            ("gars (batch)", _gars_batch),
            ("radiate", _radiate),
            ("deap", _deap),
            ("pymoo", _pymoo),
        ],
    )


def run_mkp_suite(n_pop: int, n_gen: int, runs: int) -> None:
    slots = uniform_slots(MKP_ITEMS, 0, 2)
    mc = GAConfig(
        n_pop=n_pop, n_gen=n_gen, n_breed=n_pop // 2, n_mutate=n_pop // 2, n_compound=1
    )
    w_mc = GAConfig(n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1)
    w_lists = MKP_WEIGHTS.tolist()
    v_list = MKP_VALUES.tolist()
    caps = MKP_CAPS

    def _mkp_single(ind):
        excess = 0.0
        for row, cap in zip(w_lists, caps):
            wt = sum(w for g, w in zip(ind, row) if g)
            if wt > cap:
                excess += wt - cap
        if excess > 0.0:
            return -excess
        return sum(v for g, v in zip(ind, v_list) if g)

    def _mkp_batch(pop):
        arr = np.asarray(pop, dtype=float)
        wts = arr @ MKP_WEIGHTS.T
        vals = arr @ MKP_VALUES
        excess = np.maximum(wts - np.asarray(caps), 0.0).sum(axis=1)
        return np.where(excess == 0.0, vals, -excess).tolist()

    def _gars_cap():
        cap = make_mkp_scorer_capsule(w_lists, v_list, caps)
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_capsule=cap),
            lambda: GA(slots, mc).fit(fitness_capsule=cap).best_score,
            runs,
        )

    def _gars_expr():
        w0 = genes.dot_nz(w_lists[0])
        w1 = genes.dot_nz(w_lists[1])
        w2 = genes.dot_nz(w_lists[2])
        val = genes.dot_nz(v_list)
        excess = (
            (w0 - caps[0]).max(0.0) + (w1 - caps[1]).max(0.0) + (w2 - caps[2]).max(0.0)
        )
        expr = (
            when((w0 <= caps[0]) & (w1 <= caps[1]) & (w2 <= caps[2]))
            .then(val)
            .otherwise(-excess)
        )
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_expr=expr),
            lambda: GA(slots, mc).fit(fitness_expr=expr).best_score,
            runs,
        )

    def _gars_batch():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_batch=_mkp_batch),
            lambda: GA(slots, mc).fit(fitness_batch=_mkp_batch).best_score,
            runs,
        )

    def _gars_py():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness=_mkp_single),
            lambda: GA(slots, mc).fit(fitness=_mkp_single).best_score,
            runs,
        )

    def _deap():
        from deap import base, creator, tools

        if not hasattr(creator, "MkpFit"):
            creator.create("MkpFit", base.Fitness, weights=(1.0,))
            creator.create("MkpInd", list, fitness=creator.MkpFit)
        tb = base.Toolbox()
        tb.register("attr", random.randint, 0, 1)
        tb.register("ind", tools.initRepeat, creator.MkpInd, tb.attr, MKP_ITEMS)
        tb.register("pop", tools.initRepeat, list, tb.ind)
        tb.register("eval", lambda ind: (_mkp_single(ind),))
        tb.register("mate", tools.cxUniform, indpb=0.5)
        tb.register("mut", tools.mutFlipBit, indpb=1 / MKP_ITEMS)
        tb.register("sel", tools.selTournament, tournsize=3)

        def _once(pn, gn):
            pop = tb.pop(n=pn)
            for i in pop:
                i.fitness.values = tb.eval(i)
            for _ in range(gn):
                off = [tb.clone(i) for i in tb.sel(pop, len(pop))]
                for c1, c2 in zip(off[::2], off[1::2]):
                    if random.random() < 0.7:
                        tb.mate(c1, c2)
                        del c1.fitness.values, c2.fitness.values
                for m in off:
                    if random.random() < 0.3:
                        tb.mut(m)
                        del m.fitness.values
                for i in off:
                    if not i.fitness.valid:
                        i.fitness.values = tb.eval(i)
                pop = off
            return max(i.fitness.values[0] for i in pop)

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    def _pygad():
        import pygad

        def _once(pn, gn):
            inst = pygad.GA(
                num_generations=gn,
                num_parents_mating=pn // 2,
                fitness_func=lambda g, sol, idx: _mkp_single(sol),
                sol_per_pop=pn,
                num_genes=MKP_ITEMS,
                gene_type=int,
                gene_space=[0, 1],
                suppress_warnings=True,
            )
            inst.run()
            return float(inst.best_solution()[1])

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    def _pymoo():
        from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA
        from pymoo.core.problem import Problem
        from pymoo.operators.crossover.ux import UniformCrossover
        from pymoo.operators.mutation.bitflip import BitflipMutation
        from pymoo.operators.sampling.rnd import BinaryRandomSampling
        from pymoo.optimize import minimize

        class MkpProb(Problem):
            def __init__(self):
                super().__init__(n_var=MKP_ITEMS, n_obj=1, xl=0, xu=1, vtype=bool)

            def _evaluate(self, x, out, *args, **kwargs):
                out["F"] = -np.asarray(_mkp_batch(x), dtype=float)

        def _once(pn, gn):
            algo = PymooGA(
                pop_size=pn,
                sampling=BinaryRandomSampling(),
                crossover=UniformCrossover(),
                mutation=BitflipMutation(),
                eliminate_duplicates=False,
            )
            return float(-minimize(MkpProb(), algo, ("n_gen", gn), verbose=False).F[0])

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    def _radiate():
        import radiate as rd

        def _once(pn, gn):
            eng = (
                rd.Engine.int(MKP_ITEMS, init_range=(0, 2), bounds=(0, 2))
                .fitness(_mkp_single)
                .size(pn)
                .limit(rd.Limit.generations(gn))
            )
            return float(eng.run().score[0])

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    _print_table(
        f"Multi-dim Knapsack ({MKP_ITEMS} items, 3 constraints | n_pop={n_pop}, n_gen={n_gen}, runs={runs})",
        [
            ("gars (capsule)", _gars_cap),
            ("gars (expr)", _gars_expr),
            ("gars (batch)", _gars_batch),
            ("gars (python)", _gars_py),
            ("radiate", _radiate),
            ("deap", _deap),
            ("pygad", _pygad),
            ("pymoo", _pymoo),
        ],
    )


def run_tsp_suite(n_pop: int, n_gen: int, runs: int) -> None:
    slots = uniform_slots(TSP_N, 0, TSP_N)
    mc = GAConfig(
        n_pop=n_pop,
        n_gen=n_gen,
        n_breed=n_pop // 2,
        n_mutate=n_pop // 2,
        n_compound=1,
        unique=True,
    )
    w_mc = GAConfig(
        n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1, unique=True
    )
    dist_list = TSP_DIST.tolist()

    def _tsp_single(ind):
        total = 0.0
        for i in range(TSP_N):
            total += dist_list[ind[i]][ind[(i + 1) % TSP_N]]
        return -total

    def _tsp_batch(pop):
        arr = np.asarray(pop, dtype=int)
        nxt = np.roll(arr, -1, axis=1)
        return (-TSP_DIST[arr, nxt].sum(axis=1)).tolist()

    def _gars_cap():
        cap = make_tsp_scorer_capsule(dist_list)
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_capsule=cap),
            lambda: GA(slots, mc).fit(fitness_capsule=cap).best_score,
            runs,
        )

    def _gars_expr():
        expr = -genes.tour_lookup(dist_list)
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_expr=expr),
            lambda: GA(slots, mc).fit(fitness_expr=expr).best_score,
            runs,
        )

    def _gars_batch():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_batch=_tsp_batch),
            lambda: GA(slots, mc).fit(fitness_batch=_tsp_batch).best_score,
            runs,
        )

    def _gars_py():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness=_tsp_single),
            lambda: GA(slots, mc).fit(fitness=_tsp_single).best_score,
            runs,
        )

    def _deap():
        from deap import base, creator, tools

        if not hasattr(creator, "TspFit"):
            creator.create("TspFit", base.Fitness, weights=(1.0,))
            creator.create("TspInd", list, fitness=creator.TspFit)
        tb = base.Toolbox()
        tb.register("indices", random.sample, range(TSP_N), TSP_N)
        tb.register("ind", tools.initIterate, creator.TspInd, tb.indices)
        tb.register("pop", tools.initRepeat, list, tb.ind)
        tb.register("eval", lambda ind: (_tsp_single(ind),))
        tb.register("mate", tools.cxPartialyMatched)
        tb.register("mut", tools.mutShuffleIndexes, indpb=1 / TSP_N)
        tb.register("sel", tools.selTournament, tournsize=3)

        def _once(pn, gn):
            pop = tb.pop(n=pn)
            for i in pop:
                i.fitness.values = tb.eval(i)
            for _ in range(gn):
                off = [tb.clone(i) for i in tb.sel(pop, len(pop))]
                for c1, c2 in zip(off[::2], off[1::2]):
                    if random.random() < 0.7:
                        tb.mate(c1, c2)
                        del c1.fitness.values, c2.fitness.values
                for m in off:
                    if random.random() < 0.3:
                        tb.mut(m)
                        del m.fitness.values
                for i in off:
                    if not i.fitness.valid:
                        i.fitness.values = tb.eval(i)
                pop = off
            return max(i.fitness.values[0] for i in pop)

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    def _pymoo():
        from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA
        from pymoo.core.problem import Problem
        from pymoo.operators.crossover.ox import OrderCrossover
        from pymoo.operators.mutation.inversion import InversionMutation
        from pymoo.operators.sampling.rnd import PermutationRandomSampling
        from pymoo.optimize import minimize

        class TspProb(Problem):
            def __init__(self):
                super().__init__(n_var=TSP_N, n_obj=1, xl=0, xu=TSP_N - 1, vtype=int)

            def _evaluate(self, x, out, *args, **kwargs):
                out["F"] = -np.asarray(_tsp_batch(x), dtype=float)

        def _once(pn, gn):
            algo = PymooGA(
                pop_size=pn,
                sampling=PermutationRandomSampling(),
                crossover=OrderCrossover(),
                mutation=InversionMutation(),
                eliminate_duplicates=False,
            )
            return float(-minimize(TspProb(), algo, ("n_gen", gn), verbose=False).F[0])

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    def _radiate():
        import radiate as rd

        def _once(pn, gn):
            eng = (
                rd.Engine.permutation(list(range(TSP_N)))
                .fitness(_tsp_single)
                .size(pn)
                .limit(rd.Limit.generations(gn))
            )
            return float(eng.run().score[0])

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    _print_table(
        f"TSP (N={TSP_N} cities, unique=True | n_pop={n_pop}, n_gen={n_gen}, runs={runs})",
        [
            ("gars (capsule)", _gars_cap),
            ("gars (expr)", _gars_expr),
            ("gars (batch)", _gars_batch),
            ("gars (python)", _gars_py),
            ("radiate", _radiate),
            ("deap", _deap),
            ("pymoo", _pymoo),
        ],
    )


def run_fantasy_suite(n_pop: int, n_gen: int, runs: int) -> None:
    slots = FAN_SLOTS
    n_slots = len(slots)
    mc = GAConfig(
        n_pop=n_pop,
        n_gen=n_gen,
        n_breed=n_pop // 2,
        n_mutate=n_pop // 2,
        n_compound=1,
        unique=True,
    )
    w_mc = GAConfig(
        n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1, unique=True
    )
    sal_list = FAN_SALARIES.tolist()
    fpts_list = FAN_FPTS.tolist()

    def _fan_single(ind):
        if len(set(ind)) < n_slots:
            return -1e6
        sal = sum(sal_list[p] for p in ind)
        if sal > FAN_CAP:
            return FAN_CAP - sal
        return sum(fpts_list[p] for p in ind)

    def _fan_batch(pop):
        arr = np.asarray(pop, dtype=int)
        sal = FAN_SALARIES[arr].sum(axis=1)
        pts = FAN_FPTS[arr].sum(axis=1)
        scores = np.where(sal <= FAN_CAP, pts, FAN_CAP - sal)
        for r in range(arr.shape[0]):
            if len(set(arr[r].tolist())) < n_slots:
                scores[r] = -1e6
        return scores.tolist()

    def _gars_cap():
        cap = make_fantasy_scorer_capsule(sal_list, fpts_list, FAN_CAP)
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_capsule=cap),
            lambda: GA(slots, mc).fit(fitness_capsule=cap).best_score,
            runs,
        )

    def _gars_expr():
        sal = genes.sum_lookup(sal_list)
        pts = genes.sum_lookup(fpts_list)
        expr = when(sal <= FAN_CAP).then(pts).otherwise(FAN_CAP - sal)
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_expr=expr),
            lambda: GA(slots, mc).fit(fitness_expr=expr).best_score,
            runs,
        )

    def _gars_batch():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_batch=_fan_batch),
            lambda: GA(slots, mc).fit(fitness_batch=_fan_batch).best_score,
            runs,
        )

    def _gars_py():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness=_fan_single),
            lambda: GA(slots, mc).fit(fitness=_fan_single).best_score,
            runs,
        )

    def _deap():
        from deap import base, creator, tools

        if not hasattr(creator, "FanFit"):
            creator.create("FanFit", base.Fitness, weights=(1.0,))
            creator.create("FanInd", list, fitness=creator.FanFit)
        tb = base.Toolbox()

        def _init_ind():
            while True:
                cand = [random.choice(s) for s in slots]
                if len(set(cand)) == n_slots:
                    return creator.FanInd(cand)

        def _mut_ind(ind):
            for j in range(n_slots):
                if random.random() < 1 / n_slots:
                    ind[j] = random.choice(slots[j])
            return (ind,)

        tb.register("ind", _init_ind)
        tb.register("pop", tools.initRepeat, list, tb.ind)
        tb.register("eval", lambda ind: (_fan_single(ind),))
        tb.register("mate", tools.cxUniform, indpb=0.5)
        tb.register("mut", _mut_ind)
        tb.register("sel", tools.selTournament, tournsize=3)

        def _once(pn, gn):
            pop = tb.pop(n=pn)
            for i in pop:
                i.fitness.values = tb.eval(i)
            for _ in range(gn):
                off = [tb.clone(i) for i in tb.sel(pop, len(pop))]
                for c1, c2 in zip(off[::2], off[1::2]):
                    if random.random() < 0.7:
                        tb.mate(c1, c2)
                        del c1.fitness.values, c2.fitness.values
                for m in off:
                    if random.random() < 0.3:
                        tb.mut(m)
                        del m.fitness.values
                for i in off:
                    if not i.fitness.valid:
                        i.fitness.values = tb.eval(i)
                pop = off
            return max(i.fitness.values[0] for i in pop)

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    def _pygad():
        import pygad

        def _once(pn, gn):
            g = pygad.GA(
                num_generations=gn,
                num_parents_mating=max(2, pn // 4),
                fitness_func=lambda _g, sol, _idx: _fan_single([int(x) for x in sol]),
                sol_per_pop=pn,
                num_genes=n_slots,
                gene_type=int,
                gene_space=slots,
                suppress_warnings=True,
            )
            g.run()
            return float(g.best_solution()[1])

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    def _pymoo():
        from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA
        from pymoo.core.problem import Problem
        from pymoo.operators.crossover.ux import UniformCrossover
        from pymoo.operators.mutation.pm import PolynomialMutation
        from pymoo.operators.repair.rounding import RoundingRepair
        from pymoo.operators.sampling.rnd import IntegerRandomSampling
        from pymoo.optimize import minimize

        xu = np.array([len(s) - 1 for s in slots], dtype=int)

        class FanProb(Problem):
            def __init__(self):
                super().__init__(n_var=n_slots, n_obj=1, xl=0, xu=xu, vtype=int)

            def _evaluate(self, x, out, *args, **kwargs):
                mapped = [
                    [slots[j][int(x[r, j])] for j in range(n_slots)]
                    for r in range(len(x))
                ]
                out["F"] = -np.asarray(_fan_batch(mapped), dtype=float)

        def _once(pn, gn):
            algo = PymooGA(
                pop_size=pn,
                sampling=IntegerRandomSampling(),
                crossover=UniformCrossover(),
                mutation=PolynomialMutation(repair=RoundingRepair()),
                eliminate_duplicates=False,
            )
            return float(-minimize(FanProb(), algo, ("n_gen", gn), verbose=False).F[0])

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    _print_table(
        f"Fantasy NBA Lineup (60 players, 8 slots, unique=True | n_pop={n_pop}, n_gen={n_gen}, runs={runs})",
        [
            ("gars (capsule)", _gars_cap),
            ("gars (expr)", _gars_expr),
            ("gars (batch)", _gars_batch),
            ("gars (python)", _gars_py),
            ("deap", _deap),
            ("pygad", _pygad),
            ("pymoo", _pymoo),
        ],
    )


def run_rastrigin_suite(n_pop: int, n_gen: int, runs: int) -> None:
    n_dim = 10
    bounds = uniform_bounds(n_dim, -5.12, 5.12)
    rc = ContinuousConfig(
        n_pop=n_pop,
        n_gen=n_gen,
        n_breed=n_pop // 2,
        n_mutate=n_pop // 2,
        n_compound=1,
        crossover="sbx",
        mutation_sigma=0.05,
    )
    w_rc = ContinuousConfig(n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1)

    def _rastrigin_batch(pop):
        arr = np.asarray(pop, dtype=float)
        vals = 10.0 * n_dim + np.sum(arr**2 - 10.0 * np.cos(2.0 * np.pi * arr), axis=1)
        return (-vals).tolist()

    def _gars_batch():
        return _bench_loop(
            lambda: ContinuousGA(bounds, w_rc).fit(fitness_batch=_rastrigin_batch),
            lambda: (
                ContinuousGA(bounds, rc).fit(fitness_batch=_rastrigin_batch).best_score
            ),
            runs,
        )

    def _deap():
        from deap import base, creator, tools

        if not hasattr(creator, "RastFit"):
            creator.create("RastFit", base.Fitness, weights=(1.0,))
            creator.create("RastInd", list, fitness=creator.RastFit)
        tb = base.Toolbox()
        tb.register("attr", random.uniform, -5.12, 5.12)
        tb.register("ind", tools.initRepeat, creator.RastInd, tb.attr, n_dim)
        tb.register("pop", tools.initRepeat, list, tb.ind)
        tb.register("eval", lambda ind: (float(_rastrigin_batch([ind])[0]),))
        tb.register(
            "mate", tools.cxSimulatedBinaryBounded, low=-5.12, up=5.12, eta=15.0
        )
        tb.register("mut", tools.mutGaussian, mu=0.0, sigma=0.512, indpb=1 / n_dim)
        tb.register("sel", tools.selTournament, tournsize=3)

        def _once(pn, gn):
            pop = tb.pop(n=pn)
            for i in pop:
                i.fitness.values = tb.eval(i)
            for _ in range(gn):
                off = [tb.clone(i) for i in tb.sel(pop, len(pop))]
                for c1, c2 in zip(off[::2], off[1::2]):
                    if random.random() < 0.7:
                        tb.mate(c1, c2)
                        del c1.fitness.values, c2.fitness.values
                for m in off:
                    if random.random() < 0.3:
                        tb.mut(m)
                        del m.fitness.values
                for i in off:
                    if not i.fitness.valid:
                        i.fitness.values = tb.eval(i)
                pop = off
            return max(i.fitness.values[0] for i in pop)

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    def _pymoo():
        from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA
        from pymoo.core.problem import Problem
        from pymoo.optimize import minimize

        class RastProb(Problem):
            def __init__(self):
                super().__init__(n_var=n_dim, n_obj=1, xl=-5.12, xu=5.12)

            def _evaluate(self, x, out, *args, **kwargs):
                out["F"] = -np.asarray(_rastrigin_batch(x), dtype=float)

        def _once(pn, gn):
            algo = PymooGA(pop_size=pn, eliminate_duplicates=False)
            return float(-minimize(RastProb(), algo, ("n_gen", gn), verbose=False).F[0])

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    _print_table(
        f"10D Rastrigin (continuous, optimal=0 | n_pop={n_pop}, n_gen={n_gen}, runs={runs})",
        [
            ("gars (batch)", _gars_batch),
            ("deap", _deap),
            ("pymoo", _pymoo),
        ],
    )


def run_zdt1_suite(n_pop: int, n_gen: int, runs: int) -> None:
    n_dim = 10
    bounds = uniform_bounds(n_dim, 0.0, 1.0)
    rc = ContinuousConfig(
        n_pop=n_pop,
        n_gen=n_gen,
        n_breed=n_pop // 2,
        n_mutate=n_pop // 2,
        crossover="sbx",
        mutation_sigma=0.05,
    )
    w_rc = ContinuousConfig(n_pop=20, n_gen=2, n_breed=10, n_mutate=10)

    def _zdt1_batch(pop):
        arr = np.asarray(pop, dtype=float)
        f1 = arr[:, 0]
        g = 1.0 + 9.0 * np.mean(arr[:, 1:], axis=1)
        f2 = g * (1.0 - np.sqrt(f1 / g))
        return np.column_stack([-f1, -f2]).tolist()

    def _gars_batch():
        return _bench_loop(
            lambda: ContinuousGA(bounds, w_rc).fit_multi(objectives_batch=_zdt1_batch),
            lambda: float(
                len(
                    ContinuousGA(bounds, rc)
                    .fit_multi(objectives_batch=_zdt1_batch)
                    .pareto_front[0]
                )
            ),
            runs,
        )

    def _deap():
        from deap import base, creator, tools

        if not hasattr(creator, "ZdtFit"):
            creator.create("ZdtFit", base.Fitness, weights=(1.0, 1.0))
            creator.create("ZdtInd", list, fitness=creator.ZdtFit)
        tb = base.Toolbox()
        tb.register("attr", random.uniform, 0.0, 1.0)
        tb.register("ind", tools.initRepeat, creator.ZdtInd, tb.attr, n_dim)
        tb.register("pop", tools.initRepeat, list, tb.ind)
        tb.register("eval", lambda ind: tuple(_zdt1_batch([ind])[0]))
        tb.register("mate", tools.cxSimulatedBinaryBounded, low=0.0, up=1.0, eta=15.0)
        tb.register(
            "mut",
            tools.mutPolynomialBounded,
            low=0.0,
            up=1.0,
            eta=20.0,
            indpb=1 / n_dim,
        )
        tb.register("sel", tools.selNSGA2)

        def _once(pn, gn):
            pop = tb.pop(n=pn)
            for i in pop:
                i.fitness.values = tb.eval(i)
            pop = tb.sel(pop, pn)
            for _ in range(gn):
                off = tools.selTournamentDCD(pop, len(pop))
                off = [tb.clone(i) for i in off]
                for c1, c2 in zip(off[::2], off[1::2]):
                    if random.random() < 0.7:
                        tb.mate(c1, c2)
                        del c1.fitness.values, c2.fitness.values
                for m in off:
                    if random.random() < 0.3:
                        tb.mut(m)
                        del m.fitness.values
                for i in off:
                    if not i.fitness.valid:
                        i.fitness.values = tb.eval(i)
                pop = tb.sel(pop + off, pn)
            return float(len(tools.sortNondominated(pop, pn, first_front_only=True)[0]))

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    def _pymoo():
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.problem import Problem
        from pymoo.optimize import minimize

        class Zdt1Prob(Problem):
            def __init__(self):
                super().__init__(n_var=n_dim, n_obj=2, xl=0.0, xu=1.0)

            def _evaluate(self, x, out, *args, **kwargs):
                out["F"] = -np.asarray(_zdt1_batch(x), dtype=float)

        def _once(pn, gn):
            algo = NSGA2(pop_size=pn, eliminate_duplicates=False)
            res = minimize(Zdt1Prob(), algo, ("n_gen", gn), verbose=False)
            return float(len(res.F))

        return _bench_loop(lambda: _once(20, 2), lambda: _once(n_pop, n_gen), runs)

    _print_table(
        f"10D ZDT1 NSGA-II (Avg Score = Pareto Front Size | n_pop={n_pop}, n_gen={n_gen}, runs={runs})",
        [
            ("gars (batch)", _gars_batch),
            ("deap", _deap),
            ("pymoo", _pymoo),
        ],
    )


def _print_table(title: str, entries: list[tuple[str, object]]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"{'Solver':<18} {'Avg (ms)':>10} {'Min (ms)':>10} {'Max (ms)':>10} {'Avg Score':>11}"
    )
    print("-" * 64)
    for name, fn in entries:
        try:
            times, scores = fn()
        except ImportError as exc:
            print(f"{name:<18} skipped ({exc})")
            continue
        avg_t = sum(times) / len(times)
        avg_s = sum(scores) / len(scores)
        print(
            f"{name:<18} {avg_t:>10.2f} {min(times):>10.2f} {max(times):>10.2f} {avg_s:>11.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark gars vs Python GA solvers")
    parser.add_argument(
        "--problem",
        choices=[
            "sum",
            "knapsack",
            "nqueens",
            "mkp",
            "tsp",
            "fantasy",
            "rastrigin",
            "zdt1",
            "all",
        ],
        default="all",
    )
    parser.add_argument("--n-pop", type=int, default=1000)
    parser.add_argument("--n-gen", type=int, default=32)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()

    if args.problem in ("sum", "all"):
        run_sum_suite(args.n_pop, args.n_gen, args.runs)
    if args.problem in ("knapsack", "all"):
        run_knapsack_suite(args.n_pop, args.n_gen, args.runs)
    if args.problem in ("nqueens", "all"):
        run_nqueens_suite(args.n_pop, args.n_gen, args.runs)
    if args.problem in ("mkp", "all"):
        run_mkp_suite(args.n_pop, args.n_gen, args.runs)
    if args.problem in ("tsp", "all"):
        run_tsp_suite(args.n_pop, args.n_gen, args.runs)
    if args.problem in ("fantasy", "all"):
        run_fantasy_suite(args.n_pop, args.n_gen, args.runs)
    if args.problem in ("rastrigin", "all"):
        run_rastrigin_suite(args.n_pop, args.n_gen, args.runs)
    if args.problem in ("zdt1", "all"):
        run_zdt1_suite(args.n_pop, args.n_gen, args.runs)


if __name__ == "__main__":
    main()
