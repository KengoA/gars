"""Benchmark gars (Rust PyCapsule, batched, Python) against DEAP, PyGAD, and pymoo."""

import argparse
import random
import time

import numpy as np
from gars import GA, GAConfig, make_sum_scorer_capsule, uniform_slots

N_GENES = 16
LOW = 0
HIGH = 100


def _score_single(ind: list[int]) -> float:
    return float(sum(ind))


def _score_batch(pop: list[list[int]]) -> list[float]:
    return np.asarray(pop, dtype=float).sum(axis=1).tolist()


def bench_gars_capsule(
    n_pop: int, n_gen: int, runs: int
) -> tuple[list[float], list[float]]:
    slots = uniform_slots(N_GENES, LOW, HIGH)
    cap = make_sum_scorer_capsule()
    GA(slots, GAConfig(n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1)).fit(
        fitness_capsule=cap
    )
    times, scores = [], []
    mc = GAConfig(
        n_pop=n_pop, n_gen=n_gen, n_breed=n_pop // 2, n_mutate=n_pop // 2, n_compound=1
    )
    for _ in range(runs):
        t0 = time.perf_counter()
        res = GA(slots, mc).fit(fitness_capsule=cap)
        times.append((time.perf_counter() - t0) * 1000)
        scores.append(res.best_score)
    return times, scores


def bench_gars_batch(
    n_pop: int, n_gen: int, runs: int
) -> tuple[list[float], list[float]]:
    slots = uniform_slots(N_GENES, LOW, HIGH)
    GA(slots, GAConfig(n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1)).fit(
        fitness_batch=_score_batch
    )
    times, scores = [], []
    mc = GAConfig(
        n_pop=n_pop, n_gen=n_gen, n_breed=n_pop // 2, n_mutate=n_pop // 2, n_compound=1
    )
    for _ in range(runs):
        t0 = time.perf_counter()
        res = GA(slots, mc).fit(fitness_batch=_score_batch)
        times.append((time.perf_counter() - t0) * 1000)
        scores.append(res.best_score)
    return times, scores


def bench_gars_python(
    n_pop: int, n_gen: int, runs: int
) -> tuple[list[float], list[float]]:
    slots = uniform_slots(N_GENES, LOW, HIGH)
    GA(slots, GAConfig(n_pop=20, n_gen=2, n_breed=10, n_mutate=10, n_compound=1)).fit(
        fitness=_score_single
    )
    times, scores = [], []
    mc = GAConfig(
        n_pop=n_pop, n_gen=n_gen, n_breed=n_pop // 2, n_mutate=n_pop // 2, n_compound=1
    )
    for _ in range(runs):
        t0 = time.perf_counter()
        res = GA(slots, mc).fit(fitness=_score_single)
        times.append((time.perf_counter() - t0) * 1000)
        scores.append(res.best_score)
    return times, scores


def bench_deap(n_pop: int, n_gen: int, runs: int) -> tuple[list[float], list[float]]:
    from deap import base, creator, tools

    if not hasattr(creator, "BenchFitnessMax"):
        creator.create("BenchFitnessMax", base.Fitness, weights=(1.0,))
        creator.create("BenchIndividual", list, fitness=creator.BenchFitnessMax)

    toolbox = base.Toolbox()
    toolbox.register("attr_int", random.randint, LOW, HIGH - 1)
    toolbox.register(
        "individual",
        tools.initRepeat,
        creator.BenchIndividual,
        toolbox.attr_int,
        N_GENES,
    )
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", lambda ind: (float(sum(ind)),))
    toolbox.register("mate", tools.cxUniform, indpb=0.5)
    toolbox.register(
        "mutate", tools.mutUniformInt, low=LOW, up=HIGH - 1, indpb=1.0 / N_GENES
    )
    toolbox.register("select", tools.selTournament, tournsize=3)

    def _run(pop_n: int, gens: int) -> float:
        pop = toolbox.population(n=pop_n)
        for ind in pop:
            ind.fitness.values = toolbox.evaluate(ind)
        for _ in range(gens):
            offspring = [toolbox.clone(i) for i in toolbox.select(pop, len(pop))]
            for c1, c2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < 0.7:
                    toolbox.mate(c1, c2)
                    del c1.fitness.values, c2.fitness.values
            for mu in offspring:
                if random.random() < 0.3:
                    toolbox.mutate(mu)
                    del mu.fitness.values
            for ind in offspring:
                if not ind.fitness.valid:
                    ind.fitness.values = toolbox.evaluate(ind)
            pop = offspring
        return max(ind.fitness.values[0] for ind in pop)

    _run(20, 2)
    times, scores = [], []
    for _ in range(runs):
        t0 = time.perf_counter()
        best = _run(n_pop, n_gen)
        times.append((time.perf_counter() - t0) * 1000)
        scores.append(best)
    return times, scores


def bench_pygad(n_pop: int, n_gen: int, runs: int) -> tuple[list[float], list[float]]:
    import pygad

    def fitness_func(ga_instance, solution, solution_idx):
        return float(np.sum(solution))

    def _run(pop_n: int, gens: int) -> float:
        ga_inst = pygad.GA(
            num_generations=gens,
            num_parents_mating=max(2, pop_n // 4),
            fitness_func=fitness_func,
            sol_per_pop=pop_n,
            num_genes=N_GENES,
            gene_type=int,
            init_range_low=LOW,
            init_range_high=HIGH,
            random_mutation_min_val=LOW,
            random_mutation_max_val=HIGH,
            mutation_by_replacement=True,
            suppress_warnings=True,
        )
        ga_inst.run()
        _, best_fit, _ = ga_inst.best_solution()
        return float(best_fit)

    _run(20, 2)
    times, scores = [], []
    for _ in range(runs):
        t0 = time.perf_counter()
        best = _run(n_pop, n_gen)
        times.append((time.perf_counter() - t0) * 1000)
        scores.append(best)
    return times, scores


def bench_radiate(n_pop: int, n_gen: int, runs: int) -> tuple[list[float], list[float]]:
    import radiate as rd

    def _run(pop_n: int, gens: int) -> float:
        engine = (
            rd.Engine.int(N_GENES, init_range=(LOW, HIGH), bounds=(LOW, HIGH))
            .fitness(lambda ind: float(sum(ind)))
            .size(pop_n)
            .limit(rd.Limit.generations(gens))
        )
        return float(engine.run().score[0])

    _run(20, 2)
    times, scores = [], []
    for _ in range(runs):
        t0 = time.perf_counter()
        best = _run(n_pop, n_gen)
        times.append((time.perf_counter() - t0) * 1000)
        scores.append(best)
    return times, scores


def bench_pymoo(n_pop: int, n_gen: int, runs: int) -> tuple[list[float], list[float]]:
    from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA
    from pymoo.core.problem import Problem
    from pymoo.operators.crossover.ux import UniformCrossover
    from pymoo.operators.mutation.pm import PolynomialMutation
    from pymoo.operators.repair.rounding import RoundingRepair
    from pymoo.operators.sampling.rnd import IntegerRandomSampling
    from pymoo.optimize import minimize

    class SumProblem(Problem):
        def __init__(self):
            super().__init__(n_var=N_GENES, n_obj=1, xl=LOW, xu=HIGH - 1, vtype=int)

        def _evaluate(self, x, out, *args, **kwargs):
            out["F"] = -np.sum(x, axis=1)

    def _run(pop_n: int, gens: int) -> float:
        algo = PymooGA(
            pop_size=pop_n,
            sampling=IntegerRandomSampling(),
            crossover=UniformCrossover(),
            mutation=PolynomialMutation(repair=RoundingRepair()),
            eliminate_duplicates=False,
        )
        res = minimize(SumProblem(), algo, ("n_gen", gens), verbose=False)
        return float(-res.F[0])

    _run(20, 2)
    times, scores = [], []
    for _ in range(runs):
        t0 = time.perf_counter()
        best = _run(n_pop, n_gen)
        times.append((time.perf_counter() - t0) * 1000)
        scores.append(best)
    return times, scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark gars vs Python GA solvers")
    parser.add_argument("--n-pop", type=int, default=1000)
    parser.add_argument("--n-gen", type=int, default=32)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()

    solvers = [
        ("gars (capsule)", bench_gars_capsule),
        ("gars (batch)", bench_gars_batch),
        ("gars (python)", bench_gars_python),
        ("deap", bench_deap),
        ("pygad", bench_pygad),
        ("pymoo", bench_pymoo),
        ("radiate", bench_radiate),
    ]

    print(
        f"Problem: maximize sum of {N_GENES} ints in [{LOW}, {HIGH}) | "
        f"n_pop={args.n_pop}, n_gen={args.n_gen}, runs={args.runs}"
    )
    print(
        f"{'Solver':<18} {'Avg (ms)':>10} {'Min (ms)':>10} {'Max (ms)':>10} {'Avg Score':>11}"
    )
    print("-" * 64)
    for name, fn in solvers:
        try:
            times, scores = fn(args.n_pop, args.n_gen, args.runs)
        except ImportError as exc:
            print(f"{name:<18} skipped ({exc})")
            continue
        avg_t = sum(times) / len(times)
        avg_s = sum(scores) / len(scores)
        print(
            f"{name:<18} {avg_t:>10.2f} {min(times):>10.2f} {max(times):>10.2f} {avg_s:>11.1f}"
        )


if __name__ == "__main__":
    main()
