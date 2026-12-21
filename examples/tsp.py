"""Traveling Salesman Problem (TSP) example using gars Expression IR (no NumPy needed)."""

import random

from gars import DiscreteConfig, DiscreteGA, genes, uniform_slots


def main() -> None:
    rng = random.Random(99)
    n_cities = 20
    coords = [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(n_cities)]
    dist = [
        [((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5 for x2, y2 in coords]
        for x1, y1 in coords
    ]

    ga = DiscreteGA(
        uniform_slots(n_cities, 0, n_cities),
        DiscreteConfig(
            n_pop=1000,
            n_gen=32,
            n_breed=500,
            n_mutate=500,
            n_compound=1,
            unique=True,
            seed=42,
        ),
    )
    res = ga.fit(fitness_expr=-genes.tour_lookup(dist))
    print(f"Best tour length ({n_cities} cities): {-res.best_score:.2f}")
    print(f"Tour: {res.best_individual}")


if __name__ == "__main__":
    main()
