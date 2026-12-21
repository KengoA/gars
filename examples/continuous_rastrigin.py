"""Continuous optimization example: 10D Rastrigin minimization with gars Expression IR."""

import math

from gars import ContinuousConfig, ContinuousGA, genes, uniform_bounds


def main() -> None:
    n_dim = 10
    rastrigin = -(
        10.0 * n_dim
        + sum(
            genes[i] ** 2 - 10.0 * (2.0 * math.pi * genes[i]).cos()
            for i in range(n_dim)
        )
    )
    ga = ContinuousGA(
        uniform_bounds(n_dim, -5.12, 5.12),
        ContinuousConfig(
            n_pop=1000,
            n_gen=60,
            n_breed=400,
            n_mutate=400,
            n_compound=3,
            crossover="sbx",
            mutation_sigma=0.05,
            seed=42,
        ),
    )
    res = ga.fit(fitness_expr=rastrigin)
    print(f"Best Rastrigin value: {-res.best_score:.4f} (global min: 0.0)")
    print(f"Best point: {[round(x, 4) for x in res.best_individual]}")


if __name__ == "__main__":
    main()
