"""Multi-dimensional Knapsack example using the Polars-style Expression IR."""

import random

from gars import DiscreteConfig, DiscreteGA, genes, uniform_slots, when


def main() -> None:
    rng = random.Random(123)
    n_items = 50
    weights = [[float(rng.randint(5, 50)) for _ in range(n_items)] for _ in range(3)]
    values = [float(rng.randint(10, 100)) for _ in range(n_items)]
    caps = [float(int(sum(row) * 0.4)) for row in weights]

    w0 = genes.dot_nz(weights[0])
    w1 = genes.dot_nz(weights[1])
    w2 = genes.dot_nz(weights[2])
    val = genes.dot_nz(values)
    excess = (w0 - caps[0]).max(0.0) + (w1 - caps[1]).max(0.0) + (w2 - caps[2]).max(0.0)
    expr = (
        when((w0 <= caps[0]) & (w1 <= caps[1]) & (w2 <= caps[2]))
        .then(val)
        .otherwise(-excess)
    )

    ga = DiscreteGA(
        uniform_slots(n_items, 0, 2),
        DiscreteConfig(
            n_pop=1000, n_gen=32, n_breed=500, n_mutate=500, n_compound=1, seed=42
        ),
    )
    res = ga.fit(fitness_expr=expr)

    chosen = res.best_individual
    used = [sum(w for g, w in zip(chosen, row) if g) for row in weights]
    print(f"Best value: {res.best_score:.1f} | Usage: {used} / {caps}")


if __name__ == "__main__":
    main()
