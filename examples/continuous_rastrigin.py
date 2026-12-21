"""Continuous optimization example: 10D Rastrigin minimization with ContinuousGA."""

import numpy as np
from gars import ContinuousConfig, ContinuousGA, uniform_bounds


def rastrigin_batch(pop: list[list[float]]) -> list[float]:
    arr = np.asarray(pop, dtype=float)
    n = arr.shape[1]
    vals = 10.0 * n + np.sum(arr**2 - 10.0 * np.cos(2.0 * np.pi * arr), axis=1)
    return (-vals).tolist()


def main() -> None:
    ga = ContinuousGA(
        uniform_bounds(10, -5.12, 5.12),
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
    res = ga.fit(fitness_batch=rastrigin_batch)
    print(f"Best Rastrigin value: {-res.best_score:.4f} (global min: 0.0)")
    print(f"Best point: {[round(x, 4) for x in res.best_individual]}")


if __name__ == "__main__":
    main()
