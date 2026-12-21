"""Mixed-variable optimization example using MixedGA.

Optimizes a discrete material choice (0, 1, 2), a continuous thickness (0.1, 5.0),
and a discrete rib count (1..4) subject to a weight constraint.
"""

from gars import MixedConfig, MixedGA, genes

variables = [
    [0, 1, 2],  # discrete material ID
    (0.1, 5.0),  # continuous thickness
    range(1, 5),  # discrete rib count (1, 2, 3, 4)
]

result = MixedGA(
    variables,
    MixedConfig(n_pop=80, n_gen=40, n_breed=32, n_mutate=32, seed=42),
).fit(
    fitness_expr=genes[0] * 4.0 + genes[1] * 2.5 + genes[2] * 1.5,
    constraints_expr=[genes[1] * 1.8 + genes[2] * 0.9 - 10.0],
)

mat, thickness, ribs = result.best_individual
print(
    f"Best material={mat} (type={type(mat).__name__}), "
    f"thickness={thickness:.4f} (type={type(thickness).__name__}), "
    f"ribs={ribs} (type={type(ribs).__name__})"
)
print(f"Best score: {result.best_score:.4f}")
