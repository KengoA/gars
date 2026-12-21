"""N-Queens example using the Polars-style pairwise Expression IR."""

from gars import DiscreteConfig, DiscreteGA, pair, uniform_slots


def main() -> None:
    n = 16
    expr = -((pair.gi - pair.gj).abs() == (pair.j - pair.i)).pairwise_sum()

    ga = DiscreteGA(
        uniform_slots(n, 0, n),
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
    res = ga.fit(fitness_expr=expr)
    print(f"N={n} Queens conflicts: {-res.best_score:.0f}")
    print(f"Board (row per column): {res.best_individual}")


if __name__ == "__main__":
    main()
