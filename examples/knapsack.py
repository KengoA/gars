"""0/1 Knapsack example using the Polars-style Expression IR."""

import random

from gars import DiscreteConfig, DiscreteGA, genes, uniform_slots, when


def main() -> None:
    rng = random.Random(42)
    n_items = 50
    weights = [float(rng.randint(5, 50)) for _ in range(n_items)]
    values = [float(rng.randint(10, 100)) for _ in range(n_items)]
    capacity = float(int(sum(weights) * 0.4))

    wt = genes.dot_nz(weights)
    val = genes.dot_nz(values)
    expr = when(wt <= capacity).then(val).otherwise(capacity - wt)

    ga = DiscreteGA(
        uniform_slots(n_items, 0, 2),
        DiscreteConfig(
            n_pop=1000, n_gen=32, n_breed=500, n_mutate=500, n_compound=1, seed=42
        ),
    )
    res = ga.fit(fitness_expr=expr)

    chosen = res.best_individual
    used_wt = sum(w for g, w in zip(chosen, weights) if g)
    print(f"Best value: {res.best_score:.1f} | Weight: {used_wt:.0f} / {capacity:.0f}")


if __name__ == "__main__":
    main()
