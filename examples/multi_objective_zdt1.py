"""Multi-objective NSGA-II example: 10D ZDT1 Pareto front with ContinuousGA."""

import numpy as np
from gars import ContinuousConfig, ContinuousGA, uniform_bounds


def zdt1_batch(pop: list[list[float]]) -> list[list[float]]:
    arr = np.asarray(pop, dtype=float)
    f1 = arr[:, 0]
    g = 1.0 + 9.0 * np.mean(arr[:, 1:], axis=1)
    f2 = g * (1.0 - np.sqrt(f1 / g))
    # gars maximizes objectives, so negate (f1, f2) to minimize both
    return np.column_stack([-f1, -f2]).tolist()


def main() -> None:
    ga = ContinuousGA(
        uniform_bounds(10, 0.0, 1.0),
        ContinuousConfig(
            n_pop=200,
            n_gen=80,
            n_breed=100,
            n_mutate=100,
            crossover="sbx",
            mutation_sigma=0.05,
            seed=42,
        ),
    )
    res = ga.fit_multi(objectives_batch=zdt1_batch)
    front_pop, front_objs = res.pareto_front
    pairs = sorted((-o[0], -o[1]) for o in front_objs)
    print(f"Pareto front size: {len(front_pop)}")
    print(f"Extreme min f1: {pairs[0][0]:.4f}, f2: {pairs[0][1]:.4f}")
    print(
        f"Midpoint   f1: {pairs[len(pairs) // 2][0]:.4f}, f2: {pairs[len(pairs) // 2][1]:.4f}"
    )
    print(f"Extreme max f1: {pairs[-1][0]:.4f}, f2: {pairs[-1][1]:.4f}")


if __name__ == "__main__":
    main()
