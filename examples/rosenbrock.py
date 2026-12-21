"""10D Rosenbrock Valley optimization using ContinuousGA + Expression IR."""

from gars import ContinuousConfig, ContinuousGA, genes, uniform_bounds

n_dim = 10
rosenbrock_expr = -sum(
    100.0 * (genes[i + 1] - genes[i] ** 2) ** 2 + (1.0 - genes[i]) ** 2
    for i in range(n_dim - 1)
)

result = ContinuousGA(
    uniform_bounds(n_dim, -5.0, 10.0),
    ContinuousConfig(
        n_pop=500,
        n_gen=60,
        n_breed=250,
        n_mutate=250,
        crossover="sbx",
        mutation="polynomial",
        seed=42,
    ),
).fit(fitness_expr=rosenbrock_expr)

print(f"Best Rosenbrock value: {-result.best_score:.4f} (global min: 0.0)")
print("Best point:", [round(x, 3) for x in result.best_individual])
