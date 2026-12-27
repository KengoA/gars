"""Benchmark gars against DEAP, PyGAD, pymoo, and radiate on classic GA problems."""

import argparse
import math
import random
import time
from dataclasses import replace
from typing import TypeVar

import numpy as np
from gars import (
    GA,
    ContinuousConfig,
    ContinuousGA,
    Cos,
    GAConfig,
    MixedConfig,
    MixedGA,
    ParetoResult,
    Sin,
    genes,
    pair,
    uniform_bounds,
    uniform_slots,
    when,
)

try:
    from gars_bench_capsules import (
        make_fantasy_scorer_capsule,
        make_knapsack_scorer_capsule,
        make_mkp_scorer_capsule,
        make_nqueens_scorer_capsule,
        make_sum_scorer_capsule,
        make_tsp_scorer_capsule,
    )
except ImportError:
    _CAPSULE_ERR = (
        "gars_bench_capsules not built; run "
        "`uv run maturin develop --release -m scripts/bench_capsules/Cargo.toml`"
    )

    def _missing_capsule(*_args: object, **_kwargs: object) -> object:
        raise ImportError(_CAPSULE_ERR)

    make_fantasy_scorer_capsule = _missing_capsule
    make_knapsack_scorer_capsule = _missing_capsule
    make_mkp_scorer_capsule = _missing_capsule
    make_nqueens_scorer_capsule = _missing_capsule
    make_sum_scorer_capsule = _missing_capsule
    make_tsp_scorer_capsule = _missing_capsule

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


_CfgT = TypeVar("_CfgT", GAConfig, ContinuousConfig, MixedConfig)


def _seeded(cfg: _CfgT, runs: int) -> dict[int, _CfgT]:
    return {100 + r: replace(cfg, seed=100 + r) for r in range(runs)}


def _bench_loop(warmup_fn, run_fn, runs: int) -> tuple[list[float], list[float]]:
    try:
        import radiate as _rd_mod
    except ImportError:
        _rd_mod = None
    warmup_fn()
    times, scores = [], []
    for run_idx in range(runs):
        seed = 100 + run_idx
        random.seed(seed)
        np.random.seed(seed)
        if _rd_mod is not None:
            _rd_mod.random.seed(seed)
        t0 = time.perf_counter()
        best = run_fn(seed)
        times.append((time.perf_counter() - t0) * 1000)
        scores.append(float(best))
    return times, scores


# --- Problem 1: Integer Sum ---
def run_sum_suite(n_pop: int, n_gen: int, runs: int) -> None:
    slots = uniform_slots(SUM_GENES, SUM_LOW, SUM_HIGH)
    mc = GAConfig(
        n_pop=n_pop, n_gen=n_gen, n_breed=n_pop // 2, n_mutate=n_pop // 2, n_compound=1
    )
    mc_s = _seeded(mc, runs)
    w_mc = GAConfig(n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1, seed=0)
    cap = make_sum_scorer_capsule()

    def _gars_cap():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_capsule=cap),
            lambda s: GA(slots, mc_s[s]).fit(fitness_capsule=cap).best_score,
            runs,
        )

    def _gars_expr():
        expr = genes.sum()
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_expr=expr),
            lambda s: GA(slots, mc_s[s]).fit(fitness_expr=expr).best_score,
            runs,
        )

    def _gars_batch():
        fn = lambda pop: np.asarray(pop, dtype=float).sum(axis=1)  # noqa: E731
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_batch=fn),
            lambda s: GA(slots, mc_s[s]).fit(fitness_batch=fn).best_score,
            runs,
        )

    def _gars_py():
        fn = lambda ind: float(sum(ind))  # noqa: E731
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness=fn),
            lambda s: GA(slots, mc_s[s]).fit(fitness=fn).best_score,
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

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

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

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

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

        def _once(pn, gn, s):
            algo = PymooGA(
                pop_size=pn,
                sampling=IntegerRandomSampling(),
                crossover=UniformCrossover(),
                mutation=PolynomialMutation(repair=RoundingRepair()),
                eliminate_duplicates=False,
            )
            return float(
                -minimize(SumProb(), algo, ("n_gen", gn), seed=s, verbose=False).F[0]
            )

        return _bench_loop(
            lambda: _once(20, 2, 0), lambda s: _once(n_pop, n_gen, s), runs
        )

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

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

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
    mc_s = _seeded(mc, runs)
    w_mc = GAConfig(n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1, seed=0)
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
        return np.where(wts <= KP_CAP, vals, KP_CAP - wts)

    def _gars_cap():
        cap = make_knapsack_scorer_capsule(w_list, v_list, KP_CAP)
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_capsule=cap),
            lambda s: GA(slots, mc_s[s]).fit(fitness_capsule=cap).best_score,
            runs,
        )

    def _gars_expr():
        wt = genes.dot_nz(w_list)
        val = genes.dot_nz(v_list)
        expr = when(wt <= KP_CAP).then(val).otherwise(KP_CAP - wt)
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_expr=expr),
            lambda s: GA(slots, mc_s[s]).fit(fitness_expr=expr).best_score,
            runs,
        )

    def _gars_batch():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_batch=_kp_batch),
            lambda s: GA(slots, mc_s[s]).fit(fitness_batch=_kp_batch).best_score,
            runs,
        )

    def _gars_py():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness=_kp_single),
            lambda s: GA(slots, mc_s[s]).fit(fitness=_kp_single).best_score,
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

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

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

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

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

        def _once(pn, gn, s):
            algo = PymooGA(
                pop_size=pn,
                sampling=BinaryRandomSampling(),
                crossover=UniformCrossover(),
                mutation=BitflipMutation(),
                eliminate_duplicates=False,
            )
            return float(
                -minimize(KpProb(), algo, ("n_gen", gn), seed=s, verbose=False).F[0]
            )

        return _bench_loop(
            lambda: _once(20, 2, 0), lambda s: _once(n_pop, n_gen, s), runs
        )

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

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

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
    mc_s = _seeded(mc, runs)
    w_mc = GAConfig(
        n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1, unique=True, seed=0
    )
    iu0, iu1 = np.triu_indices(NQ_N, k=1)
    col_diff = iu1 - iu0

    def _nq_single(ind):
        conflicts = 0
        for i in range(NQ_N):
            for j in range(i + 1, NQ_N):
                if abs(ind[i] - ind[j]) == j - i:
                    conflicts += 1
        return float(-conflicts)

    def _nq_batch(pop):
        arr = np.asarray(pop, dtype=int)
        conflicts = (np.abs(arr[:, iu0] - arr[:, iu1]) == col_diff).sum(
            axis=1, dtype=float
        )
        return -conflicts

    def _gars_cap():
        cap = make_nqueens_scorer_capsule()
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_capsule=cap),
            lambda s: GA(slots, mc_s[s]).fit(fitness_capsule=cap).best_score,
            runs,
        )

    def _gars_expr():
        expr = -((pair.gi - pair.gj).abs() == (pair.j - pair.i)).pairwise_sum()
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_expr=expr),
            lambda s: GA(slots, mc_s[s]).fit(fitness_expr=expr).best_score,
            runs,
        )

    def _gars_py():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness=_nq_single),
            lambda s: GA(slots, mc_s[s]).fit(fitness=_nq_single).best_score,
            runs,
        )

    def _gars_batch():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_batch=_nq_batch),
            lambda s: GA(slots, mc_s[s]).fit(fitness_batch=_nq_batch).best_score,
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

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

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

        def _once(pn, gn, s):
            algo = PymooGA(
                pop_size=pn,
                sampling=PermutationRandomSampling(),
                crossover=OrderCrossover(),
                mutation=InversionMutation(),
                eliminate_duplicates=False,
            )
            return float(
                -minimize(NqProb(), algo, ("n_gen", gn), seed=s, verbose=False).F[0]
            )

        return _bench_loop(
            lambda: _once(20, 2, 0), lambda s: _once(n_pop, n_gen, s), runs
        )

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

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

    _print_table(
        f"N-Queens (N={NQ_N}, unique=True, optimal=0 | n_pop={n_pop}, n_gen={n_gen}, runs={runs})",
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


def run_mkp_suite(n_pop: int, n_gen: int, runs: int) -> None:
    slots = uniform_slots(MKP_ITEMS, 0, 2)
    mc = GAConfig(
        n_pop=n_pop, n_gen=n_gen, n_breed=n_pop // 2, n_mutate=n_pop // 2, n_compound=1
    )
    mc_s = _seeded(mc, runs)
    w_mc = GAConfig(n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1, seed=0)
    w_lists = MKP_WEIGHTS.tolist()
    v_list = MKP_VALUES.tolist()
    caps = MKP_CAPS
    caps_arr = np.asarray(caps, dtype=float)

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
        excess = np.maximum(wts - caps_arr, 0.0).sum(axis=1)
        return np.where(excess == 0.0, vals, -excess)

    def _gars_cap():
        cap = make_mkp_scorer_capsule(w_lists, v_list, caps)
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_capsule=cap),
            lambda s: GA(slots, mc_s[s]).fit(fitness_capsule=cap).best_score,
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
            lambda s: GA(slots, mc_s[s]).fit(fitness_expr=expr).best_score,
            runs,
        )

    def _gars_batch():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_batch=_mkp_batch),
            lambda s: GA(slots, mc_s[s]).fit(fitness_batch=_mkp_batch).best_score,
            runs,
        )

    def _gars_py():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness=_mkp_single),
            lambda s: GA(slots, mc_s[s]).fit(fitness=_mkp_single).best_score,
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

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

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

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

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

        def _once(pn, gn, s):
            algo = PymooGA(
                pop_size=pn,
                sampling=BinaryRandomSampling(),
                crossover=UniformCrossover(),
                mutation=BitflipMutation(),
                eliminate_duplicates=False,
            )
            return float(
                -minimize(MkpProb(), algo, ("n_gen", gn), seed=s, verbose=False).F[0]
            )

        return _bench_loop(
            lambda: _once(20, 2, 0), lambda s: _once(n_pop, n_gen, s), runs
        )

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

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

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
    mc_s = _seeded(mc, runs)
    w_mc = GAConfig(
        n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1, unique=True, seed=0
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
        return -TSP_DIST[arr, nxt].sum(axis=1)

    def _gars_cap():
        cap = make_tsp_scorer_capsule(dist_list)
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_capsule=cap),
            lambda s: GA(slots, mc_s[s]).fit(fitness_capsule=cap).best_score,
            runs,
        )

    def _gars_expr():
        expr = -genes.tour_lookup(dist_list)
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_expr=expr),
            lambda s: GA(slots, mc_s[s]).fit(fitness_expr=expr).best_score,
            runs,
        )

    def _gars_batch():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_batch=_tsp_batch),
            lambda s: GA(slots, mc_s[s]).fit(fitness_batch=_tsp_batch).best_score,
            runs,
        )

    def _gars_py():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness=_tsp_single),
            lambda s: GA(slots, mc_s[s]).fit(fitness=_tsp_single).best_score,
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

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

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

        def _once(pn, gn, s):
            algo = PymooGA(
                pop_size=pn,
                sampling=PermutationRandomSampling(),
                crossover=OrderCrossover(),
                mutation=InversionMutation(),
                eliminate_duplicates=False,
            )
            return float(
                -minimize(TspProb(), algo, ("n_gen", gn), seed=s, verbose=False).F[0]
            )

        return _bench_loop(
            lambda: _once(20, 2, 0), lambda s: _once(n_pop, n_gen, s), runs
        )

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

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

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
    mc_s = _seeded(mc, runs)
    w_mc = GAConfig(
        n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1, unique=True, seed=0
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
        s_arr = np.sort(arr, axis=1)
        has_dup = (s_arr[:, 1:] == s_arr[:, :-1]).any(axis=1)
        return np.where(has_dup, -1e6, scores)

    def _gars_cap():
        cap = make_fantasy_scorer_capsule(sal_list, fpts_list, FAN_CAP)
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_capsule=cap),
            lambda s: GA(slots, mc_s[s]).fit(fitness_capsule=cap).best_score,
            runs,
        )

    def _gars_expr():
        sal = genes.sum_lookup(sal_list)
        pts = genes.sum_lookup(fpts_list)
        expr = when(sal <= FAN_CAP).then(pts).otherwise(FAN_CAP - sal)
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_expr=expr),
            lambda s: GA(slots, mc_s[s]).fit(fitness_expr=expr).best_score,
            runs,
        )

    def _gars_batch():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness_batch=_fan_batch),
            lambda s: GA(slots, mc_s[s]).fit(fitness_batch=_fan_batch).best_score,
            runs,
        )

    def _gars_py():
        return _bench_loop(
            lambda: GA(slots, w_mc).fit(fitness=_fan_single),
            lambda s: GA(slots, mc_s[s]).fit(fitness=_fan_single).best_score,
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

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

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

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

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

        def _once(pn, gn, s):
            algo = PymooGA(
                pop_size=pn,
                sampling=IntegerRandomSampling(),
                crossover=UniformCrossover(),
                mutation=PolynomialMutation(repair=RoundingRepair()),
                eliminate_duplicates=False,
            )
            return float(
                -minimize(FanProb(), algo, ("n_gen", gn), seed=s, verbose=False).F[0]
            )

        return _bench_loop(
            lambda: _once(20, 2, 0), lambda s: _once(n_pop, n_gen, s), runs
        )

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
    rc_s = _seeded(rc, runs)
    w_rc = ContinuousConfig(
        n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1, seed=0
    )

    def _rastrigin_batch(pop):
        arr = np.asarray(pop, dtype=float)
        vals = 10.0 * n_dim + np.sum(arr**2 - 10.0 * np.cos(2.0 * np.pi * arr), axis=1)
        return -vals

    def _gars_expr():
        rast_expr = (
            -sum(
                (genes[i] ** 2 - 10.0 * Cos(2.0 * math.pi * genes[i]))
                for i in range(n_dim)
            )
            - 10.0 * n_dim
        )
        return _bench_loop(
            lambda: ContinuousGA(bounds, w_rc).fit(fitness_expr=rast_expr),
            lambda s: (
                ContinuousGA(bounds, rc_s[s]).fit(fitness_expr=rast_expr).best_score
            ),
            runs,
        )

    def _gars_batch():
        return _bench_loop(
            lambda: ContinuousGA(bounds, w_rc).fit(fitness_batch=_rastrigin_batch),
            lambda s: (
                ContinuousGA(bounds, rc_s[s])
                .fit(fitness_batch=_rastrigin_batch)
                .best_score
            ),
            runs,
        )

    def _gars_pso():
        pso_cfg = ContinuousConfig(
            n_pop=n_pop, n_gen=n_gen, n_compound=1, algorithm="pso"
        )
        pso_s = _seeded(pso_cfg, runs)
        w_pso = ContinuousConfig(
            n_pop=20, n_gen=2, n_compound=1, algorithm="pso", seed=0
        )
        rast_expr = (
            -sum(
                (genes[i] ** 2 - 10.0 * Cos(2.0 * math.pi * genes[i]))
                for i in range(n_dim)
            )
            - 10.0 * n_dim
        )
        return _bench_loop(
            lambda: ContinuousGA(bounds, w_pso).fit(fitness_expr=rast_expr),
            lambda s: (
                ContinuousGA(bounds, pso_s[s]).fit(fitness_expr=rast_expr).best_score
            ),
            runs,
        )

    def _gars_cmaes():
        cma_cfg = ContinuousConfig(
            n_pop=n_pop,
            n_gen=n_gen,
            n_compound=1,
            mutation_sigma=0.3,
            algorithm="cmaes",
        )
        cma_s = _seeded(cma_cfg, runs)
        w_cma = ContinuousConfig(
            n_pop=20, n_gen=2, n_compound=1, algorithm="cmaes", seed=0
        )
        rast_expr = (
            -sum(
                (genes[i] ** 2 - 10.0 * Cos(2.0 * math.pi * genes[i]))
                for i in range(n_dim)
            )
            - 10.0 * n_dim
        )
        return _bench_loop(
            lambda: ContinuousGA(bounds, w_cma).fit(fitness_expr=rast_expr),
            lambda s: (
                ContinuousGA(bounds, cma_s[s]).fit(fitness_expr=rast_expr).best_score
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

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

    def _pymoo():
        from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA
        from pymoo.core.problem import Problem
        from pymoo.optimize import minimize

        class RastProb(Problem):
            def __init__(self):
                super().__init__(n_var=n_dim, n_obj=1, xl=-5.12, xu=5.12)

            def _evaluate(self, x, out, *args, **kwargs):
                out["F"] = -np.asarray(_rastrigin_batch(x), dtype=float)

        def _once(pn, gn, s):
            algo = PymooGA(pop_size=pn, eliminate_duplicates=False)
            return float(
                -minimize(RastProb(), algo, ("n_gen", gn), seed=s, verbose=False).F[0]
            )

        return _bench_loop(
            lambda: _once(20, 2, 0), lambda s: _once(n_pop, n_gen, s), runs
        )

    def _radiate():
        import radiate as rd

        def _once(pn, gn):
            eng = (
                rd.Engine.float(n_dim, init_range=(-5.12, 5.12), bounds=(-5.12, 5.12))
                .fitness(
                    lambda ind: float(
                        -(
                            10.0 * n_dim
                            + sum(
                                x * x - 10.0 * math.cos(2.0 * math.pi * x) for x in ind
                            )
                        )
                    )
                )
                .size(pn)
                .limit(rd.Limit.generations(gn))
            )
            return float(eng.run().score[0])

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

    def _pygad():
        import pygad

        def _once(pn, gn):
            g = pygad.GA(
                num_generations=gn,
                num_parents_mating=max(2, pn // 4),
                fitness_func=lambda _g, sol, _idx: float(
                    -(10.0 * n_dim + np.sum(sol**2 - 10.0 * np.cos(2.0 * np.pi * sol)))
                ),
                sol_per_pop=pn,
                num_genes=n_dim,
                gene_type=float,
                gene_space={"low": -5.12, "high": 5.12},
                suppress_warnings=True,
            )
            g.run()
            return float(g.best_solution()[1])

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

    _print_table(
        f"10D Rastrigin (continuous, optimal=0 | n_pop={n_pop}, n_gen={n_gen}, runs={runs})",
        [
            ("gars (expr)", _gars_expr),
            ("gars (batch)", _gars_batch),
            ("gars (pso)", _gars_pso),
            ("gars (cmaes)", _gars_cmaes),
            ("radiate", _radiate),
            ("deap", _deap),
            ("pygad", _pygad),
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
    rc_s = _seeded(rc, runs)
    w_rc = ContinuousConfig(n_pop=20, n_gen=2, n_breed=10, n_mutate=10, seed=0)

    def _zdt1_batch(pop):
        arr = np.asarray(pop, dtype=float)
        f1 = arr[:, 0]
        g = 1.0 + 9.0 * np.mean(arr[:, 1:], axis=1)
        f2 = g * (1.0 - np.sqrt(f1 / g))
        return np.column_stack([-f1, -f2])

    def _gars_expr():
        f1 = genes[0]
        g = 1.0 + 9.0 * (genes.sum() - genes[0]) / float(n_dim - 1)
        f2 = g * (1.0 - (f1 / g).sqrt())
        zdt1_expr = [-f1, -f2]
        return _bench_loop(
            lambda: ContinuousGA(bounds, w_rc).fit_multi(objectives_expr=zdt1_expr),
            lambda s: (
                ContinuousGA(bounds, rc_s[s])
                .fit_multi(objectives_expr=zdt1_expr)
                .hypervolume([-1.1, -1.1])
            ),
            runs,
        )

    def _gars_batch():
        return _bench_loop(
            lambda: ContinuousGA(bounds, w_rc).fit_multi(objectives_batch=_zdt1_batch),
            lambda s: (
                ContinuousGA(bounds, rc_s[s])
                .fit_multi(objectives_batch=_zdt1_batch)
                .hypervolume([-1.1, -1.1])
            ),
            runs,
        )

    def _gars_moead():
        f1 = genes[0]
        g = 1.0 + 9.0 * (genes.sum() - genes[0]) / float(n_dim - 1)
        f2 = g * (1.0 - (f1 / g).sqrt())
        zdt1_expr = [-f1, -f2]
        return _bench_loop(
            lambda: ContinuousGA(bounds, w_rc).fit_multi(
                objectives_expr=zdt1_expr, algorithm="moead"
            ),
            lambda s: (
                ContinuousGA(bounds, rc_s[s])
                .fit_multi(objectives_expr=zdt1_expr, algorithm="moead")
                .hypervolume([-1.1, -1.1])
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
        tb.register("eval", lambda ind: tuple(_zdt1_batch([ind])[0].tolist()))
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
            front = tools.sortNondominated(pop, pn, first_front_only=True)[0]
            return ParetoResult(
                population=[[0.0]] * len(front),
                objectives=[list(i.fitness.values) for i in front],
                ranks=[0] * len(front),
            ).hypervolume([-1.1, -1.1])

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

    def _pymoo():
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.problem import Problem
        from pymoo.optimize import minimize

        class Zdt1Prob(Problem):
            def __init__(self):
                super().__init__(n_var=n_dim, n_obj=2, xl=0.0, xu=1.0)

            def _evaluate(self, x, out, *args, **kwargs):
                out["F"] = -np.asarray(_zdt1_batch(x), dtype=float)

        def _once(pn, gn, s):
            algo = NSGA2(pop_size=pn, eliminate_duplicates=False)
            res = minimize(Zdt1Prob(), algo, ("n_gen", gn), seed=s, verbose=False)
            return ParetoResult(
                population=res.X.tolist(),
                objectives=res.F.tolist(),
                ranks=[0] * len(res.F),
                minimize=True,
            ).hypervolume([1.1, 1.1])

        return _bench_loop(
            lambda: _once(20, 2, 0), lambda s: _once(n_pop, n_gen, s), runs
        )

    def _pymoo_moead():
        from pymoo.algorithms.moo.moead import MOEAD
        from pymoo.core.problem import Problem
        from pymoo.optimize import minimize
        from pymoo.util.ref_dirs import get_reference_directions

        class Zdt1Prob(Problem):
            def __init__(self):
                super().__init__(n_var=n_dim, n_obj=2, xl=0.0, xu=1.0)

            def _evaluate(self, x, out, *args, **kwargs):
                out["F"] = -np.asarray(_zdt1_batch(x), dtype=float)

        def _once(pn, gn, s):
            ref_dirs = get_reference_directions(
                "uniform", 2, n_partitions=max(1, pn - 1)
            )
            algo = MOEAD(ref_dirs)
            res = minimize(Zdt1Prob(), algo, ("n_gen", gn), seed=s, verbose=False)
            return ParetoResult(
                population=res.X.tolist(),
                objectives=res.F.tolist(),
                ranks=[0] * len(res.F),
                minimize=True,
            ).hypervolume([1.1, 1.1])

        return _bench_loop(
            lambda: _once(20, 2, 0), lambda s: _once(n_pop, n_gen, s), runs
        )

    def _radiate():
        import radiate as rd

        def _zdt1_single(ind):
            f1 = ind[0]
            g = 1.0 + 9.0 * (sum(ind[1:]) / (n_dim - 1))
            f2 = g * (1.0 - math.sqrt(f1 / g))
            return [-f1, -f2]

        def _once(pn, gn):
            eng = (
                rd.Engine.float(n_dim, init_range=(0.0, 1.0), bounds=(0.0, 1.0))
                .fitness(_zdt1_single)
                .objective("max", "max")
                .size(pn)
                .limit(rd.Limit.generations(gn))
            )
            front = eng.run().front
            objs = [list(f.score) for f in front]
            return ParetoResult(
                population=[[0.0]] * len(objs),
                objectives=objs,
                ranks=[0] * len(objs),
            ).hypervolume([-1.1, -1.1])

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

    _print_table(
        f"10D ZDT1 NSGA-II (Avg Score = Hypervolume ref=[1.1, 1.1] | n_pop={n_pop}, n_gen={n_gen}, runs={runs})",
        [
            ("gars (expr)", _gars_expr),
            ("gars (batch)", _gars_batch),
            ("gars (moead)", _gars_moead),
            ("radiate", _radiate),
            ("deap", _deap),
            ("pymoo (nsga2)", _pymoo),
            ("pymoo (moead)", _pymoo_moead),
        ],
    )


def run_constrained_suite(n_pop: int, n_gen: int, runs: int) -> None:
    n_dim = 10
    bounds = uniform_bounds(n_dim, -2.0, 2.0)
    rc = ContinuousConfig(
        n_pop=n_pop,
        n_gen=n_gen,
        n_breed=n_pop // 2,
        n_mutate=n_pop // 2,
        n_compound=1,
        crossover="sbx",
        mutation_sigma=0.05,
    )
    rc_s = _seeded(rc, runs)
    w_rc = ContinuousConfig(
        n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1, seed=0
    )

    def _fit_batch(pop):
        arr = np.asarray(pop, dtype=float)
        return arr.sum(axis=1)

    def _con_batch(pop):
        arr = np.asarray(pop, dtype=float)
        return (np.sum(arr**2, axis=1) - 1.0)[:, None]

    def _gars_expr():
        fit_e = genes.sum()
        con_e = [sum(genes[i] ** 2 for i in range(n_dim)) - 1.0]
        return _bench_loop(
            lambda: ContinuousGA(bounds, w_rc).fit(
                fitness_expr=fit_e, constraints_expr=con_e
            ),
            lambda s: (
                ContinuousGA(bounds, rc_s[s])
                .fit(fitness_expr=fit_e, constraints_expr=con_e)
                .best_score
            ),
            runs,
        )

    def _gars_batch():
        return _bench_loop(
            lambda: ContinuousGA(bounds, w_rc).fit(
                fitness_batch=_fit_batch, constraints_batch=_con_batch
            ),
            lambda s: (
                ContinuousGA(bounds, rc_s[s])
                .fit(fitness_batch=_fit_batch, constraints_batch=_con_batch)
                .best_score
            ),
            runs,
        )

    def _deap():
        from deap import base, creator, tools

        if not hasattr(creator, "ConFit"):
            creator.create("ConFit", base.Fitness, weights=(1.0,))
            creator.create("ConInd", list, fitness=creator.ConFit)
        tb = base.Toolbox()
        tb.register("attr", random.uniform, -2.0, 2.0)
        tb.register("ind", tools.initRepeat, creator.ConInd, tb.attr, n_dim)
        tb.register("pop", tools.initRepeat, list, tb.ind)

        def _eval(ind):
            return (float(sum(ind)),)

        tb.register("eval", _eval)
        tb.decorate(
            "eval",
            tools.DeltaPenalty(
                lambda ind: sum(x * x for x in ind) <= 1.0,
                -1e6,
                lambda ind: sum(x * x for x in ind) - 1.0,
            ),
        )
        tb.register("mate", tools.cxSimulatedBinaryBounded, low=-2.0, up=2.0, eta=15.0)
        tb.register("mut", tools.mutGaussian, mu=0.0, sigma=0.2, indpb=1 / n_dim)
        tb.register("sel", tools.selTournament, tournsize=3)

        def _once(pn, gn):
            pop = tb.pop(n=pn)
            for i in pop:
                i.fitness.values = tb.eval(i)
            for _ in range(gn):
                off = list(map(tb.clone, tb.sel(pop, pn)))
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
                pop[:] = off
            feas = [i for i in pop if sum(x * x for x in i) <= 1.0]
            pool = feas or pop
            return max(i.fitness.values[0] for i in pool)

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

    def _pymoo():
        from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA
        from pymoo.core.problem import Problem
        from pymoo.optimize import minimize

        class ConProb(Problem):
            def __init__(self):
                super().__init__(n_var=n_dim, n_obj=1, n_ieq_constr=1, xl=-2.0, xu=2.0)

            def _evaluate(self, x, out, *args, **kwargs):
                out["F"] = -np.sum(x, axis=1)
                out["G"] = np.sum(x**2, axis=1) - 1.0

        def _once(pn, gn, s):
            algo = PymooGA(pop_size=pn, eliminate_duplicates=False)
            res = minimize(ConProb(), algo, ("n_gen", gn), seed=s, verbose=False)
            return float(-res.F[0]) if res.F is not None else 0.0

        return _bench_loop(
            lambda: _once(20, 2, 0), lambda s: _once(n_pop, n_gen, s), runs
        )

    def _radiate():
        import radiate as rd

        def _con_single(ind):
            norm2 = sum(x * x for x in ind)
            return float(sum(ind)) if norm2 <= 1.0 else -1e6 - (norm2 - 1.0)

        def _once(pn, gn):
            eng = (
                rd.Engine.float(n_dim, init_range=(-2.0, 2.0), bounds=(-2.0, 2.0))
                .fitness(_con_single)
                .size(pn)
                .limit(rd.Limit.generations(gn))
            )
            return float(eng.run().score[0])

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

    def _pygad():
        import pygad

        def _fit(_g, sol, _idx):
            norm2 = float(np.sum(sol**2))
            return float(np.sum(sol)) if norm2 <= 1.0 else -1e6 - (norm2 - 1.0)

        def _once(pn, gn):
            g = pygad.GA(
                num_generations=gn,
                num_parents_mating=max(2, pn // 4),
                fitness_func=_fit,
                sol_per_pop=pn,
                num_genes=n_dim,
                gene_type=float,
                gene_space={"low": -2.0, "high": 2.0},
                suppress_warnings=True,
            )
            g.run()
            return float(g.best_solution()[1])

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

    _print_table(
        f"10D Unit-Ball Constrained (optimal={math.sqrt(n_dim):.2f} | n_pop={n_pop}, n_gen={n_gen}, runs={runs})",
        [
            ("gars (expr)", _gars_expr),
            ("gars (batch)", _gars_batch),
            ("radiate", _radiate),
            ("deap", _deap),
            ("pygad", _pygad),
            ("pymoo", _pymoo),
        ],
    )


def run_mixed_suite(n_pop: int, n_gen: int, runs: int) -> None:
    variables = [[0, 1, 2], (0.1, 5.0), [1, 2, 3, 4], (0.0, 2.0)]
    mc = MixedConfig(
        n_pop=n_pop,
        n_gen=n_gen,
        n_breed=n_pop // 2,
        n_mutate=n_pop // 2,
        n_compound=1,
        crossover="sbx",
        mutation_sigma=0.05,
    )
    mc_s = _seeded(mc, runs)
    w_mc = MixedConfig(n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1, seed=0)

    def _fit_batch(pop):
        return [r[0] * 4.0 + r[1] * 2.5 + r[2] * 1.5 + r[3] * 3.0 for r in pop]

    def _con_batch(pop):
        return [[r[1] * 1.8 + r[2] * 0.9 + r[3] * 1.5 - 12.0] for r in pop]

    def _gars_expr():
        fit_e = genes[0] * 4.0 + genes[1] * 2.5 + genes[2] * 1.5 + genes[3] * 3.0
        con_e = [genes[1] * 1.8 + genes[2] * 0.9 + genes[3] * 1.5 - 12.0]
        return _bench_loop(
            lambda: MixedGA(variables, w_mc).fit(
                fitness_expr=fit_e, constraints_expr=con_e
            ),
            lambda s: (
                MixedGA(variables, mc_s[s])
                .fit(fitness_expr=fit_e, constraints_expr=con_e)
                .best_score
            ),
            runs,
        )

    def _gars_batch():
        return _bench_loop(
            lambda: MixedGA(variables, w_mc).fit(
                fitness_batch=_fit_batch, constraints_batch=_con_batch
            ),
            lambda s: (
                MixedGA(variables, mc_s[s])
                .fit(fitness_batch=_fit_batch, constraints_batch=_con_batch)
                .best_score
            ),
            runs,
        )

    def _pymoo():
        from pymoo.core.mixed import MixedVariableGA
        from pymoo.core.problem import ElementwiseProblem
        from pymoo.core.variable import Choice, Integer, Real
        from pymoo.optimize import minimize

        class MixedProb(ElementwiseProblem):
            def __init__(self):
                vars_spec = {
                    "x0": Choice(options=[0, 1, 2]),
                    "x1": Real(bounds=(0.1, 5.0)),
                    "x2": Integer(bounds=(1, 4)),
                    "x3": Real(bounds=(0.0, 2.0)),
                }
                super().__init__(vars=vars_spec, n_obj=1, n_ieq_constr=1)

            def _evaluate(self, x, out, *args, **kwargs):
                out["F"] = -(
                    x["x0"] * 4.0 + x["x1"] * 2.5 + x["x2"] * 1.5 + x["x3"] * 3.0
                )
                out["G"] = x["x1"] * 1.8 + x["x2"] * 0.9 + x["x3"] * 1.5 - 12.0

        def _once(pn, gn, s):
            algo = MixedVariableGA(pop_size=pn)
            res = minimize(MixedProb(), algo, ("n_gen", gn), seed=s, verbose=False)
            return float(-res.F[0]) if res.F is not None else 0.0

        return _bench_loop(
            lambda: _once(20, 2, 0), lambda s: _once(n_pop, n_gen, s), runs
        )

    def _pygad():
        import pygad

        def _fit(_g, sol, _idx):
            f = _fit_batch([sol])[0]
            viol = max(0.0, _con_batch([sol])[0][0])
            return float(f) if viol <= 0.0 else -1e6 - viol

        def _once(pn, gn):
            g = pygad.GA(
                num_generations=gn,
                num_parents_mating=max(2, pn // 4),
                fitness_func=_fit,
                sol_per_pop=pn,
                num_genes=4,
                gene_type=[int, float, int, float],
                gene_space=[
                    [0, 1, 2],
                    {"low": 0.1, "high": 5.0},
                    [1, 2, 3, 4],
                    {"low": 0.0, "high": 2.0},
                ],
                suppress_warnings=True,
            )
            g.run()
            return float(g.best_solution()[1])

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

    _print_table(
        f"Mixed-Variable Constrained (n_pop={n_pop}, n_gen={n_gen}, runs={runs})",
        [
            ("gars (expr)", _gars_expr),
            ("gars (batch)", _gars_batch),
            ("pygad", _pygad),
            ("pymoo", _pymoo),
        ],
    )


def run_rosenbrock_suite(n_pop: int, n_gen: int, runs: int) -> None:
    n_dim = 10
    bounds = uniform_bounds(n_dim, -5.0, 10.0)
    rc = ContinuousConfig(
        n_pop=n_pop,
        n_gen=n_gen,
        n_breed=n_pop // 2,
        n_mutate=n_pop // 2,
        n_compound=1,
        crossover="sbx",
        mutation="polynomial",
    )
    rc_s = _seeded(rc, runs)
    w_rc = ContinuousConfig(
        n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1, seed=0
    )

    def _rosen_batch(pop):
        arr = np.asarray(pop, dtype=float)
        vals = np.sum(
            100.0 * (arr[:, 1:] - arr[:, :-1] ** 2) ** 2 + (1.0 - arr[:, :-1]) ** 2,
            axis=1,
        )
        return -vals

    def _gars_expr():
        rosen_expr = -sum(
            100.0 * (genes[i + 1] - genes[i] ** 2) ** 2 + (1.0 - genes[i]) ** 2
            for i in range(n_dim - 1)
        )
        return _bench_loop(
            lambda: ContinuousGA(bounds, w_rc).fit(fitness_expr=rosen_expr),
            lambda s: (
                ContinuousGA(bounds, rc_s[s]).fit(fitness_expr=rosen_expr).best_score
            ),
            runs,
        )

    def _gars_batch():
        return _bench_loop(
            lambda: ContinuousGA(bounds, w_rc).fit(fitness_batch=_rosen_batch),
            lambda s: (
                ContinuousGA(bounds, rc_s[s]).fit(fitness_batch=_rosen_batch).best_score
            ),
            runs,
        )

    def _gars_pso():
        pso_cfg = ContinuousConfig(
            n_pop=n_pop, n_gen=n_gen, n_compound=1, algorithm="pso"
        )
        pso_s = _seeded(pso_cfg, runs)
        w_pso = ContinuousConfig(
            n_pop=20, n_gen=2, n_compound=1, algorithm="pso", seed=0
        )
        rosen_expr = -sum(
            100.0 * (genes[i + 1] - genes[i] ** 2) ** 2 + (1.0 - genes[i]) ** 2
            for i in range(n_dim - 1)
        )
        return _bench_loop(
            lambda: ContinuousGA(bounds, w_pso).fit(fitness_expr=rosen_expr),
            lambda s: (
                ContinuousGA(bounds, pso_s[s]).fit(fitness_expr=rosen_expr).best_score
            ),
            runs,
        )

    def _gars_cmaes():
        cma_cfg = ContinuousConfig(
            n_pop=n_pop,
            n_gen=n_gen,
            n_compound=1,
            mutation_sigma=0.2,
            algorithm="cmaes",
        )
        cma_s = _seeded(cma_cfg, runs)
        w_cma = ContinuousConfig(
            n_pop=20, n_gen=2, n_compound=1, algorithm="cmaes", seed=0
        )
        rosen_expr = -sum(
            100.0 * (genes[i + 1] - genes[i] ** 2) ** 2 + (1.0 - genes[i]) ** 2
            for i in range(n_dim - 1)
        )
        return _bench_loop(
            lambda: ContinuousGA(bounds, w_cma).fit(fitness_expr=rosen_expr),
            lambda s: (
                ContinuousGA(bounds, cma_s[s]).fit(fitness_expr=rosen_expr).best_score
            ),
            runs,
        )

    def _radiate():
        import radiate as rd

        def _rosen_single(ind):
            return float(
                -sum(
                    100.0 * (ind[i + 1] - ind[i] ** 2) ** 2 + (1.0 - ind[i]) ** 2
                    for i in range(n_dim - 1)
                )
            )

        def _once(pn, gn):
            eng = (
                rd.Engine.float(n_dim, init_range=(-5.0, 10.0), bounds=(-5.0, 10.0))
                .fitness(_rosen_single)
                .size(pn)
                .limit(rd.Limit.generations(gn))
            )
            return float(eng.run().score[0])

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

    def _deap():
        from deap import base, creator, tools

        if not hasattr(creator, "RosenFit"):
            creator.create("RosenFit", base.Fitness, weights=(1.0,))
            creator.create("RosenInd", list, fitness=creator.RosenFit)
        tb = base.Toolbox()
        tb.register("attr", random.uniform, -5.0, 10.0)
        tb.register("ind", tools.initRepeat, creator.RosenInd, tb.attr, n_dim)
        tb.register("pop", tools.initRepeat, list, tb.ind)
        tb.register("eval", lambda ind: (float(_rosen_batch([ind])[0]),))
        tb.register("mate", tools.cxSimulatedBinaryBounded, low=-5.0, up=10.0, eta=15.0)
        tb.register(
            "mut",
            tools.mutPolynomialBounded,
            low=-5.0,
            up=10.0,
            eta=20.0,
            indpb=1 / n_dim,
        )
        tb.register("sel", tools.selTournament, tournsize=3)

        def _once(pn, gn):
            pop = tb.pop(n=pn)
            for i in pop:
                i.fitness.values = tb.eval(i)
            for _ in range(gn):
                off = list(map(tb.clone, tb.sel(pop, pn)))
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
                pop[:] = off
            return max(i.fitness.values[0] for i in pop)

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

    def _pymoo():
        from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA
        from pymoo.core.problem import Problem
        from pymoo.optimize import minimize

        class RosenProb(Problem):
            def __init__(self):
                super().__init__(n_var=n_dim, n_obj=1, xl=-5.0, xu=10.0)

            def _evaluate(self, x, out, *args, **kwargs):
                out["F"] = -np.asarray(_rosen_batch(x), dtype=float)

        def _once(pn, gn, s):
            algo = PymooGA(pop_size=pn, eliminate_duplicates=False)
            return float(
                -minimize(RosenProb(), algo, ("n_gen", gn), seed=s, verbose=False).F[0]
            )

        return _bench_loop(
            lambda: _once(20, 2, 0), lambda s: _once(n_pop, n_gen, s), runs
        )

    def _pygad():
        import pygad

        def _once(pn, gn):
            g = pygad.GA(
                num_generations=gn,
                num_parents_mating=max(2, pn // 4),
                fitness_func=lambda _g, sol, _idx: float(
                    -np.sum(
                        100.0 * (sol[1:] - sol[:-1] ** 2) ** 2 + (1.0 - sol[:-1]) ** 2
                    )
                ),
                sol_per_pop=pn,
                num_genes=n_dim,
                gene_type=float,
                gene_space={"low": -5.0, "high": 10.0},
                suppress_warnings=True,
            )
            g.run()
            return float(g.best_solution()[1])

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

    _print_table(
        f"10D Rosenbrock (continuous, optimal=0 | n_pop={n_pop}, n_gen={n_gen}, runs={runs})",
        [
            ("gars (expr)", _gars_expr),
            ("gars (batch)", _gars_batch),
            ("gars (pso)", _gars_pso),
            ("gars (cmaes)", _gars_cmaes),
            ("radiate", _radiate),
            ("deap", _deap),
            ("pygad", _pygad),
            ("pymoo", _pymoo),
        ],
    )


def run_spring_suite(n_pop: int, n_gen: int, runs: int) -> None:
    bounds = [(0.05, 2.0), (0.25, 1.3), (2.0, 15.0)]
    rc = ContinuousConfig(
        n_pop=n_pop,
        n_gen=n_gen,
        n_breed=n_pop // 2,
        n_mutate=n_pop // 2,
        n_compound=1,
        crossover="sbx",
        mutation="polynomial",
    )
    rc_s = _seeded(rc, runs)
    w_rc = ContinuousConfig(
        n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1, seed=0
    )

    def _spring_fit_batch(pop):
        arr = np.asarray(pop, dtype=float)
        d, cap_d, n_c = arr[:, 0], arr[:, 1], arr[:, 2]
        return -((n_c + 2.0) * cap_d * (d**2))

    def _spring_con_batch(pop):
        arr = np.asarray(pop, dtype=float)
        d, cap_d, n_c = arr[:, 0], arr[:, 1], arr[:, 2]
        g1 = 1.0 - ((cap_d**3) * n_c) / (71785.0 * (d**4))
        g2 = (
            (4.0 * (cap_d**2) - d * cap_d) / (12566.0 * (cap_d * (d**3) - (d**4)))
            + 1.0 / (5108.0 * (d**2))
            - 1.0
        )
        g3 = 1.0 - (140.45 * d) / ((cap_d**2) * n_c)
        g4 = (cap_d + d) / 1.5 - 1.0
        return np.column_stack([g1, g2, g3, g4])

    def _spring_eval_batch(pop):
        arr = np.asarray(pop, dtype=float)
        d, cap_d, n_c = arr[:, 0], arr[:, 1], arr[:, 2]
        d2 = d * d
        d3 = d2 * d
        d4 = d2 * d2
        cd2 = cap_d * cap_d
        scores = -((n_c + 2.0) * cap_d * d2)
        g1 = 1.0 - (cd2 * cap_d * n_c) / (71785.0 * d4)
        g2 = (
            (4.0 * cd2 - d * cap_d) / (12566.0 * (cap_d * d3 - d4))
            + 1.0 / (5108.0 * d2)
            - 1.0
        )
        g3 = 1.0 - (140.45 * d) / (cd2 * n_c)
        g4 = (cap_d + d) / 1.5 - 1.0
        return scores, np.column_stack([g1, g2, g3, g4])

    def _gars_eval_batch():
        return _bench_loop(
            lambda: ContinuousGA(bounds, w_rc).fit(evaluate_batch=_spring_eval_batch),
            lambda s: (
                ContinuousGA(bounds, rc_s[s])
                .fit(evaluate_batch=_spring_eval_batch)
                .best_score
            ),
            runs,
        )

    def _gars_expr():
        d, cap_d, n_c = genes[0], genes[1], genes[2]
        fit_e = -((n_c + 2.0) * cap_d * (d**2))
        con_e = [
            1.0 - ((cap_d**3) * n_c) / (71785.0 * (d**4)),
            (4.0 * (cap_d**2) - d * cap_d) / (12566.0 * (cap_d * (d**3) - (d**4)))
            + 1.0 / (5108.0 * (d**2))
            - 1.0,
            1.0 - (140.45 * d) / ((cap_d**2) * n_c),
            (cap_d + d) / 1.5 - 1.0,
        ]
        return _bench_loop(
            lambda: ContinuousGA(bounds, w_rc).fit(
                fitness_expr=fit_e, constraints_expr=con_e
            ),
            lambda s: (
                ContinuousGA(bounds, rc_s[s])
                .fit(fitness_expr=fit_e, constraints_expr=con_e)
                .best_score
            ),
            runs,
        )

    def _gars_batch():
        return _bench_loop(
            lambda: ContinuousGA(bounds, w_rc).fit(
                fitness_batch=_spring_fit_batch, constraints_batch=_spring_con_batch
            ),
            lambda s: (
                ContinuousGA(bounds, rc_s[s])
                .fit(
                    fitness_batch=_spring_fit_batch,
                    constraints_batch=_spring_con_batch,
                )
                .best_score
            ),
            runs,
        )

    def _radiate():
        import radiate as rd

        def _spring_single(u):
            ind = [0.05 + u[0] * 1.95, 0.25 + u[1] * 1.05, 2.0 + u[2] * 13.0]
            f = float(_spring_fit_batch([ind])[0])
            gs = _spring_con_batch([ind])[0]
            viol = sum(max(0.0, float(g)) for g in gs)
            return f if viol <= 0.0 else -1e6 - viol

        def _once(pn, gn):
            eng = (
                rd.Engine.float(3, init_range=(0.0, 1.0), bounds=(0.0, 1.0))
                .fitness(_spring_single)
                .size(pn)
                .limit(rd.Limit.generations(gn))
            )
            return float(eng.run().score[0])

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

    def _pymoo():
        from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA
        from pymoo.core.problem import Problem
        from pymoo.optimize import minimize

        class SpringProb(Problem):
            def __init__(self):
                super().__init__(
                    n_var=3,
                    n_obj=1,
                    n_ieq_constr=4,
                    xl=np.array([0.05, 0.25, 2.0]),
                    xu=np.array([2.0, 1.3, 15.0]),
                )

            def _evaluate(self, x, out, *args, **kwargs):
                out["F"] = -np.asarray(_spring_fit_batch(x), dtype=float)
                out["G"] = np.asarray(_spring_con_batch(x), dtype=float)

        def _once(pn, gn, s):
            algo = PymooGA(pop_size=pn, eliminate_duplicates=False)
            res = minimize(SpringProb(), algo, ("n_gen", gn), seed=s, verbose=False)
            return float(-res.F[0]) if res.F is not None else -1.0

        return _bench_loop(
            lambda: _once(20, 2, 0), lambda s: _once(n_pop, n_gen, s), runs
        )

    def _pygad():
        import pygad

        def _fit(_g, sol, _idx):
            f = float(_spring_fit_batch([sol])[0])
            gs = _spring_con_batch([sol])[0]
            viol = sum(max(0.0, float(g_val)) for g_val in gs)
            return f if viol <= 0.0 else -1e6 - viol

        def _once(pn, gn):
            g = pygad.GA(
                num_generations=gn,
                num_parents_mating=max(2, pn // 4),
                fitness_func=_fit,
                sol_per_pop=pn,
                num_genes=3,
                gene_type=float,
                gene_space=[
                    {"low": 0.05, "high": 2.0},
                    {"low": 0.25, "high": 1.3},
                    {"low": 2.0, "high": 15.0},
                ],
                suppress_warnings=True,
            )
            g.run()
            return float(g.best_solution()[1])

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

    _print_table(
        f"Tension/Compression Spring (3D, 4 constraints | n_pop={n_pop}, n_gen={n_gen}, runs={runs})",
        [
            ("gars (expr)", _gars_expr),
            ("gars (batch)", _gars_batch),
            ("gars (eval_batch)", _gars_eval_batch),
            ("radiate", _radiate),
            ("pygad", _pygad),
            ("pymoo", _pymoo),
        ],
    )


def run_pressure_vessel_suite(n_pop: int, n_gen: int, runs: int) -> None:
    variables = [list(range(1, 100)), list(range(1, 100)), (10.0, 200.0), (10.0, 200.0)]
    mc = MixedConfig(
        n_pop=n_pop,
        n_gen=n_gen,
        n_breed=n_pop // 2,
        n_mutate=n_pop // 2,
        n_compound=1,
        crossover="sbx",
        mutation="polynomial",
    )
    mc_s = _seeded(mc, runs)
    w_mc = MixedConfig(n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1, seed=0)

    def _pv_fit_batch(pop):
        out = []
        for x0, x1, r, l_len in pop:
            ts = 0.0625 * x0
            th = 0.0625 * x1
            cost = (
                0.6224 * ts * r * l_len
                + 1.7781 * th * (r**2)
                + 3.1661 * (ts**2) * l_len
                + 19.84 * (ts**2) * r
            )
            out.append(-cost)
        return out

    def _pv_con_batch(pop):
        out = []
        for x0, x1, r, l_len in pop:
            ts = 0.0625 * x0
            th = 0.0625 * x1
            g1 = -ts + 0.0193 * r
            g2 = -th + 0.00954 * r
            g3 = -math.pi * (r**2) * l_len - (4.0 / 3.0) * math.pi * (r**3) + 1296000.0
            out.append([g1, g2, g3])
        return out

    def _gars_expr():
        ts = 0.0625 * genes[0]
        th = 0.0625 * genes[1]
        r, l_len = genes[2], genes[3]
        fit_e = -(
            0.6224 * ts * r * l_len
            + 1.7781 * th * (r**2)
            + 3.1661 * (ts**2) * l_len
            + 19.84 * (ts**2) * r
        )
        con_e = [
            -ts + 0.0193 * r,
            -th + 0.00954 * r,
            -math.pi * (r**2) * l_len - (4.0 / 3.0) * math.pi * (r**3) + 1296000.0,
        ]
        return _bench_loop(
            lambda: MixedGA(variables, w_mc).fit(
                fitness_expr=fit_e, constraints_expr=con_e
            ),
            lambda s: (
                MixedGA(variables, mc_s[s])
                .fit(fitness_expr=fit_e, constraints_expr=con_e)
                .best_score
            ),
            runs,
        )

    def _gars_batch():
        return _bench_loop(
            lambda: MixedGA(variables, w_mc).fit(
                fitness_batch=_pv_fit_batch, constraints_batch=_pv_con_batch
            ),
            lambda s: (
                MixedGA(variables, mc_s[s])
                .fit(fitness_batch=_pv_fit_batch, constraints_batch=_pv_con_batch)
                .best_score
            ),
            runs,
        )

    def _pymoo():
        from pymoo.core.mixed import MixedVariableGA
        from pymoo.core.problem import ElementwiseProblem
        from pymoo.core.variable import Integer, Real
        from pymoo.optimize import minimize

        class PvProb(ElementwiseProblem):
            def __init__(self):
                vars_spec = {
                    "x0": Integer(bounds=(1, 99)),
                    "x1": Integer(bounds=(1, 99)),
                    "r": Real(bounds=(10.0, 200.0)),
                    "l": Real(bounds=(10.0, 200.0)),
                }
                super().__init__(vars=vars_spec, n_obj=1, n_ieq_constr=3)

            def _evaluate(self, x, out, *args, **kwargs):
                row = [x["x0"], x["x1"], x["r"], x["l"]]
                out["F"] = -_pv_fit_batch([row])[0]
                out["G"] = np.asarray(_pv_con_batch([row])[0], dtype=float)

        def _once(pn, gn, s):
            algo = MixedVariableGA(pop_size=pn)
            res = minimize(PvProb(), algo, ("n_gen", gn), seed=s, verbose=False)
            return float(-res.F[0]) if res.F is not None else -1e9

        return _bench_loop(
            lambda: _once(20, 2, 0), lambda s: _once(n_pop, n_gen, s), runs
        )

    def _pygad():
        import pygad

        def _fit(_g, sol, _idx):
            f = _pv_fit_batch([sol])[0]
            gs = _pv_con_batch([sol])[0]
            viol = sum(max(0.0, g_val) for g_val in gs)
            return float(f) if viol <= 0.0 else -1e9 - viol

        def _once(pn, gn):
            g = pygad.GA(
                num_generations=gn,
                num_parents_mating=max(2, pn // 4),
                fitness_func=_fit,
                sol_per_pop=pn,
                num_genes=4,
                gene_type=[int, int, float, float],
                gene_space=[
                    list(range(1, 100)),
                    list(range(1, 100)),
                    {"low": 10.0, "high": 200.0},
                    {"low": 10.0, "high": 200.0},
                ],
                suppress_warnings=True,
            )
            g.run()
            return float(g.best_solution()[1])

        return _bench_loop(lambda: _once(20, 2), lambda _s: _once(n_pop, n_gen), runs)

    _print_table(
        f"Pressure Vessel (Mixed 4D, 3 constraints | n_pop={n_pop}, n_gen={n_gen}, runs={runs})",
        [
            ("gars (expr)", _gars_expr),
            ("gars (batch)", _gars_batch),
            ("pygad", _pygad),
            ("pymoo", _pymoo),
        ],
    )


def run_dtlz2_suite(n_pop: int, n_gen: int, runs: int) -> None:
    n_var, n_obj = 7, 4
    bounds = uniform_bounds(n_var, 0.0, 1.0)
    rc = ContinuousConfig(
        n_pop=n_pop,
        n_gen=n_gen,
        n_breed=n_pop // 2,
        n_mutate=n_pop // 2,
        crossover="sbx",
        mutation="polynomial",
        minimize=True,
    )
    rc_s = _seeded(rc, runs)
    w_rc = ContinuousConfig(
        n_pop=20, n_gen=2, n_breed=10, n_mutate=10, minimize=True, seed=0
    )

    def _dtlz2_batch(pop):
        arr = np.asarray(pop, dtype=float)
        g = np.sum((arr[:, n_obj - 1 :] - 0.5) ** 2, axis=1)
        cols = []
        for m in range(n_obj):
            val = 1.0 + g
            for k in range(n_obj - 1 - m):
                val = val * np.cos(0.5 * math.pi * arr[:, k])
            if m > 0:
                val = val * np.sin(0.5 * math.pi * arr[:, n_obj - 1 - m])
            cols.append(val)
        return np.column_stack(cols)

    def _gars_expr():
        g_e = sum((genes[i] - 0.5) ** 2 for i in range(n_obj - 1, n_var))
        objs = []
        for m in range(n_obj):
            prod = 1.0 + g_e
            for k in range(n_obj - 1 - m):
                prod = prod * Cos(0.5 * math.pi * genes[k])
            if m > 0:
                prod = prod * Sin(0.5 * math.pi * genes[n_obj - 1 - m])
            objs.append(prod)
        return _bench_loop(
            lambda: ContinuousGA(bounds, w_rc).fit_multi(
                objectives_expr=objs, algorithm="nsga3", n_partitions=6
            ),
            lambda s: (
                ContinuousGA(bounds, rc_s[s])
                .fit_multi(objectives_expr=objs, algorithm="nsga3", n_partitions=6)
                .hypervolume([1.2, 1.2, 1.2, 1.2])
            ),
            runs,
        )

    def _gars_batch():
        return _bench_loop(
            lambda: ContinuousGA(bounds, w_rc).fit_multi(
                objectives_batch=_dtlz2_batch, algorithm="nsga3", n_partitions=6
            ),
            lambda s: (
                ContinuousGA(bounds, rc_s[s])
                .fit_multi(
                    objectives_batch=_dtlz2_batch,
                    algorithm="nsga3",
                    n_partitions=6,
                )
                .hypervolume([1.2, 1.2, 1.2, 1.2])
            ),
            runs,
        )

    def _pymoo():
        from pymoo.algorithms.moo.nsga3 import NSGA3
        from pymoo.optimize import minimize
        from pymoo.problems import get_problem
        from pymoo.util.ref_dirs import get_reference_directions

        prob = get_problem("dtlz2", n_var=n_var, n_obj=n_obj)
        ref_dirs = get_reference_directions("das-dennis", n_obj, n_partitions=6)

        def _once(pn, gn, s):
            algo = NSGA3(ref_dirs=ref_dirs, pop_size=max(pn, len(ref_dirs)))
            res = minimize(prob, algo, ("n_gen", gn), seed=s, verbose=False)
            return ParetoResult(
                population=res.X.tolist(),
                objectives=res.F.tolist(),
                ranks=[0] * len(res.F),
                minimize=True,
            ).hypervolume([1.2, 1.2, 1.2, 1.2])

        return _bench_loop(
            lambda: _once(20, 2, 0), lambda s: _once(n_pop, n_gen, s), runs
        )

    _print_table(
        f"4-Obj DTLZ2 NSGA-III (Avg Score = Hypervolume ref=1.2 | n_pop={n_pop}, n_gen={n_gen}, runs={runs})",
        [
            ("gars (expr)", _gars_expr),
            ("gars (batch)", _gars_batch),
            ("pymoo", _pymoo),
        ],
    )


def run_budget_suite(max_evals: int, runs: int) -> None:
    """Compare quality & speed at a fixed evaluation budget (max_evals)."""
    n_dim = 10
    for prob_name, bounds, expr_fn, batch_fn, title in [
        (
            "rastrigin",
            uniform_bounds(n_dim, -5.12, 5.12),
            lambda: (
                10.0 * n_dim
                + sum(
                    genes[i] ** 2 - 10.0 * Cos(2.0 * math.pi * genes[i])
                    for i in range(n_dim)
                )
            ),
            lambda x: (
                10.0 * n_dim + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x), axis=1)
            ),
            f"10D Rastrigin Fixed Budget (min, opt=0 | max_evals={max_evals}, runs={runs})",
        ),
        (
            "rosenbrock",
            uniform_bounds(n_dim, -5.0, 10.0),
            lambda: sum(
                100.0 * (genes[i + 1] - genes[i] ** 2) ** 2 + (1.0 - genes[i]) ** 2
                for i in range(n_dim - 1)
            ),
            lambda x: np.sum(
                100.0 * (x[:, 1:] - x[:, :-1] ** 2) ** 2 + (1.0 - x[:, :-1]) ** 2,
                axis=1,
            ),
            f"10D Rosenbrock Fixed Budget (min, opt=0 | max_evals={max_evals}, runs={runs})",
        ),
    ]:
        _ = prob_name
        obj_expr = expr_fn()

        def _gars_ga(b=bounds, e=obj_expr):
            cfg = ContinuousConfig(
                n_pop=200,
                n_gen=max(1, max_evals // 200),
                n_breed=100,
                n_mutate=100,
                n_compound=1,
                crossover="sbx",
                mutation="polynomial",
                minimize=True,
                max_evals=max_evals,
            )
            cfg_s = _seeded(cfg, runs)
            w = ContinuousConfig(
                n_pop=20, n_gen=2, n_breed=10, n_mutate=10, minimize=True, seed=0
            )
            return _bench_loop(
                lambda: ContinuousGA(b, w).fit(fitness_expr=e),
                lambda s: ContinuousGA(b, cfg_s[s]).fit(fitness_expr=e).best_score,
                runs,
            )

        def _gars_pso(b=bounds, e=obj_expr):
            cfg = ContinuousConfig(
                n_pop=40,
                n_gen=max(1, max_evals // 40),
                n_compound=1,
                algorithm="pso",
                minimize=True,
                max_evals=max_evals,
            )
            cfg_s = _seeded(cfg, runs)
            w = ContinuousConfig(
                n_pop=20, n_gen=2, algorithm="pso", minimize=True, seed=0
            )
            return _bench_loop(
                lambda: ContinuousGA(b, w).fit(fitness_expr=e),
                lambda s: ContinuousGA(b, cfg_s[s]).fit(fitness_expr=e).best_score,
                runs,
            )

        def _gars_lbest_pso(b=bounds, e=obj_expr):
            cfg = ContinuousConfig(
                n_pop=40,
                n_gen=max(1, max_evals // 40),
                n_compound=1,
                algorithm="pso",
                pso_topology="lbest",
                minimize=True,
                max_evals=max_evals,
            )
            cfg_s = _seeded(cfg, runs)
            w = ContinuousConfig(
                n_pop=20,
                n_gen=2,
                algorithm="pso",
                pso_topology="lbest",
                minimize=True,
                seed=0,
            )
            return _bench_loop(
                lambda: ContinuousGA(b, w).fit(fitness_expr=e),
                lambda s: ContinuousGA(b, cfg_s[s]).fit(fitness_expr=e).best_score,
                runs,
            )

        def _gars_ipop_cmaes(b=bounds, e=obj_expr):
            cfg = ContinuousConfig(
                n_pop=20,
                n_gen=800,
                n_compound=10,
                mutation_sigma=0.3,
                algorithm="cmaes",
                minimize=True,
                max_evals=max_evals,
            )
            cfg_s = _seeded(cfg, runs)
            w = ContinuousConfig(
                n_pop=10, n_gen=2, algorithm="cmaes", minimize=True, seed=0
            )
            return _bench_loop(
                lambda: ContinuousGA(b, w).fit(fitness_expr=e),
                lambda s: ContinuousGA(b, cfg_s[s]).fit(fitness_expr=e).best_score,
                runs,
            )

        def _pymoo_ga(b=bounds, fn=batch_fn):
            from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA
            from pymoo.core.problem import Problem
            from pymoo.optimize import minimize

            lo = np.array([p[0] for p in b])
            hi = np.array([p[1] for p in b])

            class Prob(Problem):
                def __init__(self):
                    super().__init__(n_var=n_dim, n_obj=1, xl=lo, xu=hi)

                def _evaluate(self, x, out, *args, **kwargs):
                    out["F"] = fn(x)

            def _once(pn, ev, s):
                res = minimize(
                    Prob(), PymooGA(pop_size=pn), ("n_eval", ev), seed=s, verbose=False
                )
                return float(res.F[0])

            return _bench_loop(
                lambda: _once(20, 40, 0), lambda s: _once(200, max_evals, s), runs
            )

        def _pymoo_cmaes(b=bounds, fn=batch_fn):
            from pymoo.algorithms.soo.nonconvex.cmaes import CMAES
            from pymoo.core.problem import Problem
            from pymoo.optimize import minimize

            lo = np.array([p[0] for p in b])
            hi = np.array([p[1] for p in b])

            class Prob(Problem):
                def __init__(self):
                    super().__init__(n_var=n_dim, n_obj=1, xl=lo, xu=hi)

                def _evaluate(self, x, out, *args, **kwargs):
                    out["F"] = fn(x)

            def _once(ev, s):
                res = minimize(
                    Prob(), CMAES(restarts=5), ("n_eval", ev), seed=s, verbose=False
                )
                return float(res.F[0])

            return _bench_loop(
                lambda: _once(40, 0), lambda s: _once(max_evals, s), runs
            )

        _print_table(
            title,
            [
                ("gars (ga)", _gars_ga),
                ("gars (pso)", _gars_pso),
                ("gars (lbest-pso)", _gars_lbest_pso),
                ("gars (ipop-cmaes)", _gars_ipop_cmaes),
                ("pymoo (ga)", _pymoo_ga),
                ("pymoo (cmaes)", _pymoo_cmaes),
            ],
        )


def run_scipy_suite(max_evals: int, runs: int) -> None:
    """Compare gars scipy_minimize_method against SciPy global and constrained solvers."""
    from gars.integrations import scipy_minimize_method

    n_dim = 10

    def _rastrigin_batch(pop):
        arr = np.asarray(pop, dtype=float)
        return 10.0 * n_dim + np.sum(arr**2 - 10.0 * np.cos(2.0 * np.pi * arr), axis=1)

    def _rastrigin_vec(x):
        # SciPy vectorized=True passes shape (n_dim, n_samples)
        return 10.0 * n_dim + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x), axis=0)

    def _rastrigin_scalar(x):
        arr = np.asarray(x, dtype=float)
        return float(10.0 * n_dim + np.sum(arr**2 - 10.0 * np.cos(2.0 * np.pi * arr)))

    def _rosen_batch(pop):
        arr = np.asarray(pop, dtype=float)
        return np.sum(
            100.0 * (arr[:, 1:] - arr[:, :-1] ** 2) ** 2 + (1.0 - arr[:, :-1]) ** 2,
            axis=1,
        )

    def _rosen_vec(x):
        return np.sum(
            100.0 * (x[1:, :] - x[:-1, :] ** 2) ** 2 + (1.0 - x[:-1, :]) ** 2,
            axis=0,
        )

    def _rosen_scalar(x):
        arr = np.asarray(x, dtype=float)
        return float(
            np.sum(100.0 * (arr[1:] - arr[:-1] ** 2) ** 2 + (1.0 - arr[:-1]) ** 2)
        )

    for (
        bounds,
        batch_fn,
        vec_fn,
        scalar_fn,
        cma_sigma,
        title,
    ) in [
        (
            uniform_bounds(n_dim, -5.12, 5.12),
            _rastrigin_batch,
            _rastrigin_vec,
            _rastrigin_scalar,
            1.5,
            f"SciPy Minimize: 10D Rastrigin (min, opt=0 | max_evals={max_evals}, runs={runs})",
        ),
        (
            uniform_bounds(n_dim, -5.0, 10.0),
            _rosen_batch,
            _rosen_vec,
            _rosen_scalar,
            0.3,
            f"SciPy Minimize: 10D Rosenbrock (min, opt=0 | max_evals={max_evals}, runs={runs})",
        ),
    ]:
        lo = np.array([b[0] for b in bounds], dtype=float)
        hi = np.array([b[1] for b in bounds], dtype=float)

        def _x0_for(s: int, lo_a=lo, hi_a=hi) -> np.ndarray:
            return np.random.RandomState(s).uniform(lo_a, hi_a)

        def _gars_ga_batch(b=bounds, bfn=batch_fn):
            from scipy.optimize import minimize

            def _once(ev: int, s: int) -> float:
                m = scipy_minimize_method(
                    algorithm="ga",
                    n_pop=200,
                    n_gen=max(1, ev // 200),
                    n_compound=1,
                    crossover="sbx",
                    mutation="polynomial",
                    max_evals=ev,
                    batch=True,
                    seed=s,
                )
                return float(minimize(bfn, _x0_for(s), method=m, bounds=b).fun)

            return _bench_loop(
                lambda: _once(400, 0), lambda s: _once(max_evals, s), runs
            )

        def _gars_cma_batch(b=bounds, bfn=batch_fn, sig=cma_sigma):
            from scipy.optimize import minimize

            def _once(ev: int, s: int) -> float:
                m = scipy_minimize_method(
                    algorithm="cmaes",
                    n_pop=20,
                    n_gen=800,
                    n_compound=10,
                    mutation_sigma=sig,
                    max_evals=ev,
                    batch=True,
                    seed=s,
                )
                return float(minimize(bfn, _x0_for(s), method=m, bounds=b).fun)

            return _bench_loop(
                lambda: _once(100, 0), lambda s: _once(max_evals, s), runs
            )

        def _gars_cma_scalar(b=bounds, sfn=scalar_fn, sig=cma_sigma):
            from scipy.optimize import minimize

            def _once(ev: int, s: int) -> float:
                m = scipy_minimize_method(
                    algorithm="cmaes",
                    n_pop=20,
                    n_gen=800,
                    n_compound=10,
                    mutation_sigma=sig,
                    max_evals=ev,
                    batch=False,
                    seed=s,
                )
                return float(minimize(sfn, _x0_for(s), method=m, bounds=b).fun)

            return _bench_loop(
                lambda: _once(100, 0), lambda s: _once(max_evals, s), runs
            )

        def _gars_pso_batch(b=bounds, bfn=batch_fn):
            from scipy.optimize import minimize

            def _once(ev: int, s: int) -> float:
                m = scipy_minimize_method(
                    algorithm="pso",
                    pso_topology="lbest",
                    n_pop=40,
                    n_gen=max(1, ev // 40),
                    n_compound=1,
                    max_evals=ev,
                    batch=True,
                    seed=s,
                )
                return float(minimize(bfn, _x0_for(s), method=m, bounds=b).fun)

            return _bench_loop(
                lambda: _once(120, 0), lambda s: _once(max_evals, s), runs
            )

        def _scipy_de_vec(b=bounds, vfn=vec_fn):
            from scipy.optimize import differential_evolution

            def _once(ev: int, s: int) -> float:
                popsize = 15
                maxiter = max(1, ev // (popsize * n_dim) - 1)
                res = differential_evolution(
                    vfn,
                    b,
                    maxiter=maxiter,
                    popsize=popsize,
                    seed=s,
                    polish=False,
                    updating="deferred",
                    vectorized=True,
                )
                return float(res.fun)

            return _bench_loop(
                lambda: _once(300, 0), lambda s: _once(max_evals, s), runs
            )

        def _scipy_de_scalar(b=bounds, sfn=scalar_fn):
            from scipy.optimize import differential_evolution

            def _once(ev: int, s: int) -> float:
                popsize = 15
                maxiter = max(1, ev // (popsize * n_dim) - 1)
                res = differential_evolution(
                    sfn,
                    b,
                    maxiter=maxiter,
                    popsize=popsize,
                    seed=s,
                    polish=False,
                )
                return float(res.fun)

            return _bench_loop(
                lambda: _once(300, 0), lambda s: _once(max_evals, s), runs
            )

        def _scipy_da(b=bounds, sfn=scalar_fn):
            from scipy.optimize import dual_annealing

            def _once(ev: int, s: int) -> float:
                res = dual_annealing(sfn, b, maxfun=ev, no_local_search=True, seed=s)
                return float(res.fun)

            return _bench_loop(
                lambda: _once(200, 0), lambda s: _once(max_evals, s), runs
            )

        def _scipy_powell(b=bounds, sfn=scalar_fn):
            from scipy.optimize import minimize

            def _once(ev: int, s: int) -> float:
                res = minimize(
                    sfn,
                    _x0_for(s),
                    method="Powell",
                    bounds=b,
                    options={"maxfev": ev},
                )
                return float(res.fun)

            return _bench_loop(
                lambda: _once(200, 0), lambda s: _once(max_evals, s), runs
            )

        _print_table(
            title,
            [
                ("gars (ga-batch)", _gars_ga_batch),
                ("gars (cmaes-bat)", _gars_cma_batch),
                ("gars (cmaes-scl)", _gars_cma_scalar),
                ("gars (lbest-pso)", _gars_pso_batch),
                ("scipy (de-vec)", _scipy_de_vec),
                ("scipy (diff_evol)", _scipy_de_scalar),
                ("scipy (dual_ann)", _scipy_da),
                ("scipy (Powell)", _scipy_powell),
            ],
        )

    # Constrained 3D Tension/Compression Spring via NonlinearConstraint
    sp_bounds = [(0.05, 2.0), (0.25, 1.3), (2.0, 15.0)]
    sp_lo = np.array([b[0] for b in sp_bounds], dtype=float)
    sp_hi = np.array([b[1] for b in sp_bounds], dtype=float)

    def _sp_fun_batch(pop):
        arr = np.asarray(pop, dtype=float)
        d, cap_d, n_c = arr[:, 0], arr[:, 1], arr[:, 2]
        return (n_c + 2.0) * cap_d * (d**2)

    def _sp_fun_scalar(x) -> float:
        d, cap_d, n_c = float(x[0]), float(x[1]), float(x[2])
        return (n_c + 2.0) * cap_d * (d * d)

    def _sp_g_scalar(x) -> list[float]:
        d, cap_d, n_c = float(x[0]), float(x[1]), float(x[2])
        d2 = d * d
        d3 = d2 * d
        d4 = d2 * d2
        cd2 = cap_d * cap_d
        denom = 12566.0 * (cap_d * d3 - d4)
        if abs(denom) < 1e-15:
            denom = 1e-15 if denom >= 0.0 else -1e-15
        g1 = 1.0 - (cd2 * cap_d * n_c) / (71785.0 * d4)
        g2 = (4.0 * cd2 - d * cap_d) / denom + 1.0 / (5108.0 * d2) - 1.0
        g3 = 1.0 - (140.45 * d) / (cd2 * n_c)
        g4 = (cap_d + d) / 1.5 - 1.0
        return [g1, g2, g3, g4]

    def _gars_sp_ga():
        from scipy.optimize import NonlinearConstraint, minimize

        nlc = NonlinearConstraint(_sp_g_scalar, -np.inf, 0.0)

        def _once(ev: int, s: int) -> float:
            x0 = np.random.RandomState(s).uniform(sp_lo, sp_hi)
            m = scipy_minimize_method(
                algorithm="ga",
                n_pop=200,
                n_gen=max(1, ev // 200),
                n_compound=1,
                crossover="sbx",
                mutation="polynomial",
                max_evals=ev,
                batch=True,
                seed=s,
            )
            res = minimize(
                _sp_fun_batch, x0, method=m, bounds=sp_bounds, constraints=nlc
            )
            return float(res.fun)

        return _bench_loop(lambda: _once(400, 0), lambda s: _once(max_evals, s), runs)

    def _gars_sp_cma():
        from scipy.optimize import NonlinearConstraint, minimize

        nlc = NonlinearConstraint(_sp_g_scalar, -np.inf, 0.0)

        def _once(ev: int, s: int) -> float:
            x0 = np.random.RandomState(s).uniform(sp_lo, sp_hi)
            m = scipy_minimize_method(
                algorithm="cmaes",
                n_pop=32,
                n_gen=max(1, ev // 32),
                n_compound=4,
                mutation_sigma=0.3,
                max_evals=ev,
                batch=True,
                seed=s,
            )
            res = minimize(
                _sp_fun_batch, x0, method=m, bounds=sp_bounds, constraints=nlc
            )
            return float(res.fun)

        return _bench_loop(lambda: _once(128, 0), lambda s: _once(max_evals, s), runs)

    def _scipy_sp_de():
        from scipy.optimize import NonlinearConstraint, differential_evolution

        nlc = NonlinearConstraint(_sp_g_scalar, -np.inf, 0.0)

        def _once(ev: int, s: int) -> float:
            popsize = 20
            maxiter = max(1, ev // (popsize * 3) - 1)
            res = differential_evolution(
                _sp_fun_scalar,
                sp_bounds,
                constraints=nlc,
                maxiter=maxiter,
                popsize=popsize,
                seed=s,
                polish=False,
            )
            return float(res.fun)

        return _bench_loop(lambda: _once(300, 0), lambda s: _once(max_evals, s), runs)

    def _scipy_sp_cobyla():
        from scipy.optimize import NonlinearConstraint, minimize

        nlc = NonlinearConstraint(_sp_g_scalar, -np.inf, 0.0)

        def _once(ev: int, s: int) -> float:
            x0 = np.random.RandomState(s).uniform(sp_lo, sp_hi)
            res = minimize(
                _sp_fun_scalar,
                x0,
                method="COBYLA",
                bounds=sp_bounds,
                constraints=nlc,
                options={"maxiter": min(ev, 500)},
            )
            x_clamped = np.clip(res.x, sp_lo, sp_hi)
            f_val = _sp_fun_scalar(x_clamped)
            viol = sum(max(0.0, g) for g in _sp_g_scalar(x_clamped))
            return f_val if viol <= 1e-4 else f_val + 100.0 * viol

        return _bench_loop(lambda: _once(100, 0), lambda s: _once(max_evals, s), runs)

    _print_table(
        f"SciPy Minimize: Constrained Spring (min, opt=0.013 | max_evals={max_evals}, runs={runs})",
        [
            ("gars (ga-batch)", _gars_sp_ga),
            ("gars (cmaes-bat)", _gars_sp_cma),
            ("scipy (diff_evol)", _scipy_sp_de),
            ("scipy (COBYLA)", _scipy_sp_cobyla),
        ],
    )


def run_optuna_suite(n_trials: int, runs: int) -> None:
    """Compare gars GarsSampler against Optuna built-in samplers."""
    import warnings

    import optuna
    from gars import compute_hypervolume
    from gars.integrations import GarsSampler

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    # 1. 10D Continuous Rosenbrock
    n_dim = 10

    def _rosen_trial(trial: optuna.Trial) -> float:
        xs = [trial.suggest_float(f"x{i}", -5.0, 10.0) for i in range(n_dim)]
        return sum(
            100.0 * (xs[i + 1] - xs[i] ** 2) ** 2 + (1.0 - xs[i]) ** 2
            for i in range(n_dim - 1)
        )

    def _run_optuna_soo(make_sampler, obj_fn, nt: int, s: int) -> float:
        study = optuna.create_study(direction="minimize", sampler=make_sampler(s))
        study.optimize(obj_fn, n_trials=nt)
        return float(study.best_value)

    def _opt_gars_cma():
        def _mk(s: int):
            return GarsSampler(algorithm="cmaes", n_pop=10, mutation_sigma=0.2, seed=s)

        return _bench_loop(
            lambda: _run_optuna_soo(_mk, _rosen_trial, 30, 0),
            lambda s: _run_optuna_soo(_mk, _rosen_trial, n_trials, s),
            runs,
        )

    def _opt_gars_pso():
        def _mk(s: int):
            return GarsSampler(algorithm="pso", pso_topology="lbest", n_pop=20, seed=s)

        return _bench_loop(
            lambda: _run_optuna_soo(_mk, _rosen_trial, 30, 0),
            lambda s: _run_optuna_soo(_mk, _rosen_trial, n_trials, s),
            runs,
        )

    def _opt_gars_ga():
        def _mk(s: int):
            return GarsSampler(
                algorithm="ga",
                crossover="sbx",
                mutation="polynomial",
                n_pop=25,
                seed=s,
            )

        return _bench_loop(
            lambda: _run_optuna_soo(_mk, _rosen_trial, 30, 0),
            lambda s: _run_optuna_soo(_mk, _rosen_trial, n_trials, s),
            runs,
        )

    def _opt_cmaes():
        import cmaes  # noqa: F401

        def _mk(s: int):
            return optuna.samplers.CmaEsSampler(seed=s)

        return _bench_loop(
            lambda: _run_optuna_soo(_mk, _rosen_trial, 30, 0),
            lambda s: _run_optuna_soo(_mk, _rosen_trial, n_trials, s),
            runs,
        )

    def _opt_tpe():
        def _mk(s: int):
            return optuna.samplers.TPESampler(seed=s)

        return _bench_loop(
            lambda: _run_optuna_soo(_mk, _rosen_trial, 30, 0),
            lambda s: _run_optuna_soo(_mk, _rosen_trial, n_trials, s),
            runs,
        )

    def _opt_nsga2():
        def _mk(s: int):
            return optuna.samplers.NSGAIISampler(population_size=25, seed=s)

        return _bench_loop(
            lambda: _run_optuna_soo(_mk, _rosen_trial, 30, 0),
            lambda s: _run_optuna_soo(_mk, _rosen_trial, n_trials, s),
            runs,
        )

    _print_table(
        f"Optuna Study: 10D Rosenbrock (min, opt=0 | n_trials={n_trials}, runs={runs})",
        [
            ("gars (cmaes)", _opt_gars_cma),
            ("gars (lbest-pso)", _opt_gars_pso),
            ("gars (ga)", _opt_gars_ga),
            ("optuna (CmaEs)", _opt_cmaes),
            ("optuna (TPE)", _opt_tpe),
            ("optuna (NSGAII)", _opt_nsga2),
        ],
    )

    # 2. Mixed-Variable Constrained Pressure Vessel (2 int + 2 float, 3 constraints)
    def _pv_constraints_params(params: dict[str, float]) -> list[float]:
        ts = 0.0625 * float(params["x0"])
        th = 0.0625 * float(params["x1"])
        r = float(params["r"])
        l_len = float(params["l"])
        g1 = -ts + 0.0193 * r
        g2 = -th + 0.00954 * r
        g3 = -math.pi * (r**2) * l_len - (4.0 / 3.0) * math.pi * (r**3) + 1296000.0
        return [g1, g2, g3]

    def _pv_constraints(trial: optuna.trial.FrozenTrial) -> list[float]:
        return _pv_constraints_params(trial.params)

    def _pv_trial(trial: optuna.Trial) -> float:
        x0 = trial.suggest_int("x0", 1, 99)
        x1 = trial.suggest_int("x1", 1, 99)
        r = trial.suggest_float("r", 10.0, 200.0)
        l_len = trial.suggest_float("l", 10.0, 200.0)
        ts = 0.0625 * x0
        th = 0.0625 * x1
        return (
            0.6224 * ts * r * l_len
            + 1.7781 * th * (r**2)
            + 3.1661 * (ts**2) * l_len
            + 19.84 * (ts**2) * r
        )

    def _run_pv(make_sampler, nt: int, s: int) -> float:
        study = optuna.create_study(direction="minimize", sampler=make_sampler(s))
        study.optimize(_pv_trial, n_trials=nt)
        feas = [
            float(t.value)
            for t in study.trials
            if t.value is not None
            and all(g <= 0.0 for g in _pv_constraints_params(t.params))
        ]
        return min(feas) if feas else float(study.best_value)

    def _pv_gars():
        def _mk(s: int):
            return GarsSampler(
                n_pop=30,
                crossover="sbx",
                mutation="polynomial",
                constraints_func=_pv_constraints,
                seed=s,
            )

        return _bench_loop(
            lambda: _run_pv(_mk, 30, 0),
            lambda s: _run_pv(_mk, n_trials, s),
            runs,
        )

    def _pv_nsga2():
        def _mk(s: int):
            return optuna.samplers.NSGAIISampler(
                population_size=30, constraints_func=_pv_constraints, seed=s
            )

        return _bench_loop(
            lambda: _run_pv(_mk, 30, 0),
            lambda s: _run_pv(_mk, n_trials, s),
            runs,
        )

    def _pv_tpe():
        def _mk(s: int):
            return optuna.samplers.TPESampler(constraints_func=_pv_constraints, seed=s)

        return _bench_loop(
            lambda: _run_pv(_mk, 30, 0),
            lambda s: _run_pv(_mk, n_trials, s),
            runs,
        )

    _print_table(
        f"Optuna Study: Mixed Pressure Vessel (min, 3 constr | n_trials={n_trials}, runs={runs})",
        [
            ("gars (mixed)", _pv_gars),
            ("optuna (NSGAII)", _pv_nsga2),
            ("optuna (TPE)", _pv_tpe),
        ],
    )

    # 3. 2-Objective 10D ZDT1 (Hypervolume ref=[1.1, 5.0] for 300-trial budget)
    def _zdt1_trial(trial: optuna.Trial) -> tuple[float, float]:
        xs = [trial.suggest_float(f"x{i}", 0.0, 1.0) for i in range(n_dim)]
        f1 = xs[0]
        g = 1.0 + 9.0 * sum(xs[1:]) / (n_dim - 1)
        f2 = g * (1.0 - math.sqrt(f1 / g))
        return f1, f2

    def _run_zdt1(make_sampler, nt: int, s: int) -> float:
        study = optuna.create_study(
            directions=["minimize", "minimize"], sampler=make_sampler(s)
        )
        study.optimize(_zdt1_trial, n_trials=nt)
        front = [
            [float(t.values[0]), float(t.values[1])]
            for t in study.best_trials
            if t.values is not None
        ]
        return (
            float(compute_hypervolume(front, [1.1, 5.0], minimize=True))
            if front
            else 0.0
        )

    def _zdt1_gars_nsga2():
        def _mk(s: int):
            return GarsSampler(
                moo_algorithm="nsga2",
                n_pop=25,
                crossover="sbx",
                mutation="polynomial",
                seed=s,
            )

        return _bench_loop(
            lambda: _run_zdt1(_mk, 30, 0),
            lambda s: _run_zdt1(_mk, n_trials, s),
            runs,
        )

    def _zdt1_gars_moead():
        def _mk(s: int):
            return GarsSampler(
                moo_algorithm="moead",
                n_pop=25,
                crossover="sbx",
                mutation="polynomial",
                seed=s,
            )

        return _bench_loop(
            lambda: _run_zdt1(_mk, 30, 0),
            lambda s: _run_zdt1(_mk, n_trials, s),
            runs,
        )

    def _zdt1_gars_nsga3():
        def _mk(s: int):
            return GarsSampler(
                moo_algorithm="nsga3",
                n_partitions=24,
                n_pop=25,
                crossover="sbx",
                mutation="polynomial",
                seed=s,
            )

        return _bench_loop(
            lambda: _run_zdt1(_mk, 30, 0),
            lambda s: _run_zdt1(_mk, n_trials, s),
            runs,
        )

    def _zdt1_opt_nsga2():
        def _mk(s: int):
            return optuna.samplers.NSGAIISampler(population_size=25, seed=s)

        return _bench_loop(
            lambda: _run_zdt1(_mk, 30, 0),
            lambda s: _run_zdt1(_mk, n_trials, s),
            runs,
        )

    def _zdt1_opt_nsga3():
        def _mk(s: int):
            return optuna.samplers.NSGAIIISampler(population_size=25, seed=s)

        return _bench_loop(
            lambda: _run_zdt1(_mk, 30, 0),
            lambda s: _run_zdt1(_mk, n_trials, s),
            runs,
        )

    def _zdt1_opt_motpe():
        def _mk(s: int):
            return optuna.samplers.TPESampler(seed=s)

        return _bench_loop(
            lambda: _run_zdt1(_mk, 30, 0),
            lambda s: _run_zdt1(_mk, n_trials, s),
            runs,
        )

    _print_table(
        f"Optuna Study: 10D ZDT1 MOO (Hypervolume ref=[1.1, 5.0] | n_trials={n_trials}, runs={runs})",
        [
            ("gars (nsga2)", _zdt1_gars_nsga2),
            ("gars (moead)", _zdt1_gars_moead),
            ("gars (nsga3)", _zdt1_gars_nsga3),
            ("optuna (NSGAII)", _zdt1_opt_nsga2),
            ("optuna (NSGAIII)", _zdt1_opt_nsga3),
            ("optuna (MOTPE)", _zdt1_opt_motpe),
        ],
    )


def _print_table(title: str, entries: list[tuple[str, object]]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"{'Solver':<18} {'Avg (ms)':>10} {'Min (ms)':>10} {'Max (ms)':>10} {'Avg Score':>11} {'Std':>9}"
    )
    print("-" * 74)
    for name, fn in entries:
        try:
            times, scores = fn()
        except ImportError as exc:
            print(f"{name:<18} skipped ({exc})")
            continue
        avg_t = sum(times) / len(times)
        avg_s = sum(scores) / len(scores)
        var_s = sum((s - avg_s) ** 2 for s in scores) / len(scores)
        std_s = math.sqrt(var_s)
        score_str = f"{avg_s:>11.3f}" if abs(avg_s) < 10.0 else f"{avg_s:>11.1f}"
        std_str = f"{std_s:>9.3f}" if abs(avg_s) < 10.0 else f"{std_s:>9.1f}"
        print(
            f"{name:<18} {avg_t:>10.2f} {min(times):>10.2f} {max(times):>10.2f} {score_str} {std_str}"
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
            "constrained",
            "mixed",
            "rosenbrock",
            "spring",
            "pressure_vessel",
            "dtlz2",
            "budget",
            "scipy",
            "optuna",
            "all",
        ],
        default="all",
    )
    parser.add_argument("--n-pop", type=int, default=1000)
    parser.add_argument("--n-gen", type=int, default=32)
    parser.add_argument("--n-trials", type=int, default=300)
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
    if args.problem in ("constrained", "all"):
        run_constrained_suite(args.n_pop, args.n_gen, args.runs)
    if args.problem in ("mixed", "all"):
        run_mixed_suite(args.n_pop, args.n_gen, args.runs)
    if args.problem in ("rosenbrock", "all"):
        run_rosenbrock_suite(args.n_pop, args.n_gen, args.runs)
    if args.problem in ("spring", "all"):
        run_spring_suite(args.n_pop, args.n_gen, args.runs)
    if args.problem in ("pressure_vessel", "all"):
        run_pressure_vessel_suite(args.n_pop, args.n_gen, args.runs)
    if args.problem in ("dtlz2", "all"):
        run_dtlz2_suite(args.n_pop, args.n_gen, args.runs)
    if args.problem in ("budget", "all"):
        run_budget_suite(args.n_pop * args.n_gen, args.runs)
    if args.problem in ("scipy", "all"):
        run_scipy_suite(args.n_pop * args.n_gen, args.runs)
    if args.problem in ("optuna", "all"):
        run_optuna_suite(args.n_trials, args.runs)


if __name__ == "__main__":
    main()
