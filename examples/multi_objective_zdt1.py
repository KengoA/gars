"""Multi-objective NSGA-II example: 10D ZDT1 Pareto front with gars Expression IR."""

from gars import ContinuousConfig, ContinuousGA, genes, uniform_bounds


def main() -> None:
    n_dim = 10
    f1 = genes[0]
    g = 1.0 + 9.0 * sum(genes[i] for i in range(1, n_dim)) / (n_dim - 1)
    f2 = g * (1.0 - (f1 / g).sqrt())

    ga = ContinuousGA(
        uniform_bounds(n_dim, 0.0, 1.0),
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
    res = ga.fit_multi(objectives_expr=[-f1, -f2])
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
