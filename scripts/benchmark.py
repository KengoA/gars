"""Benchmark gars against DEAP, PyGAD, pymoo, and radiate on classic GA problems."""

import argparse
import random
import time

import numpy as np
from gars import (
    GA,
    GAConfig,
    make_knapsack_scorer_capsule,
    make_nqueens_scorer_capsule,
    make_sum_scorer_capsule,
    uniform_slots,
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
            ("gars (python)", _gars_py),
            ("gars (batch)", _gars_batch),
            ("radiate", _radiate),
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
        choices=["sum", "knapsack", "nqueens", "all"],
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


if __name__ == "__main__":
    main()
