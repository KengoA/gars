"""Integer sum maximization example using a Python fitness callback."""

from gars import DiscreteConfig, DiscreteGA, uniform_slots


def main() -> None:
    slots = uniform_slots(16, 0, 100)
    ga = DiscreteGA(
        slots,
        DiscreteConfig(
            n_pop=1000, n_gen=32, n_breed=500, n_mutate=500, n_compound=1, seed=42
        ),
    )
    res = ga.fit(fitness=lambda ind: float(sum(ind)))
    print(f"Best score: {res.best_score:.1f} (theoretical max: 1584.0)")
    print(f"Best individual: {res.best_individual}")


if __name__ == "__main__":
    main()
