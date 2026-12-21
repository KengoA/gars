"""CMA-ES, combined evaluate_batch, budget limits, and Pareto indicators."""

from gars import (
    ContinuousConfig,
    ContinuousGA,
    genes,
    uniform_bounds,
)


def main() -> None:
    # 1. Minimize 5D Rosenbrock using native CMA-ES with an evaluation budget
    rosen5 = sum(
        100.0 * (genes[i + 1] - genes[i] ** 2) ** 2 + (1.0 - genes[i]) ** 2
        for i in range(4)
    )
    res_cma = ContinuousGA(
        uniform_bounds(5, -3.0, 3.0),
        ContinuousConfig(
            n_pop=30,
            n_gen=100,
            n_compound=1,
            mutation_sigma=0.2,
            algorithm="cmaes",
            minimize=True,
            max_evals=2500,
            seed=42,
        ),
    ).fit(fitness_expr=rosen5, initial_population=[[0.0] * 5])
    print("CMA-ES Rosenbrock:", round(res_cma.best_score, 6), res_cma.best_individual)

    # 2. Combined evaluate_batch returning (scores, g_constraints, h_constraints)
    #    in one pass, with duplicate elimination enabled.
    def eval_batch(
        pop: list[list[float]],
    ) -> tuple[list[float], list[list[float]], list[list[float]]]:
        scores = [-(x[0] ** 2 + x[1] ** 2) for x in pop]
        g = [[-x[0]] for x in pop]  # x0 >= 0
        h = [[x[0] + x[1] - 1.0] for x in pop]  # x0 + x1 == 1
        return scores, g, h

    res_eq = ContinuousGA(
        uniform_bounds(2, -2.0, 2.0),
        ContinuousConfig(
            n_pop=60,
            n_gen=40,
            n_breed=30,
            n_mutate=30,
            n_compound=1,
            eliminate_duplicates=True,
            eq_tol=1e-2,
            seed=7,
        ),
    ).fit(evaluate_batch=eval_batch)
    print(
        "Constrained single-pass:",
        round(res_eq.best_score, 4),
        res_eq.best_individual,
        res_eq.is_feasible,
    )

    # 3. Multi-objective indicators: hypervolume & pseudo_weights
    pareto = ContinuousGA(
        uniform_bounds(2, 0.0, 2.0),
        ContinuousConfig(n_pop=60, n_gen=40, n_breed=30, n_mutate=30, seed=42),
    ).fit_multi(objectives_expr=[-genes[0], -((genes[0] - 2.0) ** 2 + genes[1] ** 2)])
    print("Pareto HV:", round(pareto.hypervolume([-3.0, -5.0]), 4))
    best_ind, best_objs = pareto.pseudo_weights([0.5, 0.5])
    print("Compromise solution:", best_ind, best_objs)


if __name__ == "__main__":
    main()
