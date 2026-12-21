"""Constrained optimization example using Deb's feasibility rules (g(x) <= 0).

Maximizes x + y subject to x^2 + y^2 <= 1 (unit disk).
Optimal solution: (1/sqrt(2), 1/sqrt(2)) ~= (0.7071, 0.7071), score ~= 1.4142.
"""

from gars import ContinuousConfig, ContinuousGA, genes, uniform_bounds

result = ContinuousGA(
    uniform_bounds(2, -2.0, 2.0),
    ContinuousConfig(n_pop=100, n_gen=50, n_breed=40, n_mutate=40, seed=42),
).fit(
    fitness_expr=genes[0] + genes[1],
    constraints_expr=[genes[0] ** 2 + genes[1] ** 2 - 1.0],
)

x, y = result.best_individual
assert result.constraint_violations is not None
print(f"Best feasible point: ({x:.4f}, {y:.4f})")
print(f"Best score:          {result.best_score:.4f} (exact: {2**0.5:.4f})")
print(f"x^2 + y^2:           {x**2 + y**2:.6f} (limit: 1.0)")
