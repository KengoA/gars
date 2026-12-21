"""4-objective DTLZ2 many-objective optimization using ContinuousGA + NSGA-III."""

import math

from gars import ContinuousConfig, ContinuousGA, Cos, Sin, genes, uniform_bounds

n_var = 7
n_obj = 4

g_expr = sum((genes[i] - 0.5) ** 2 for i in range(n_obj - 1, n_var))
objectives = []
for m in range(n_obj):
    prod = 1.0 + g_expr
    for k in range(n_obj - 1 - m):
        prod = prod * Cos(0.5 * math.pi * genes[k])
    if m > 0:
        prod = prod * Sin(0.5 * math.pi * genes[n_obj - 1 - m])
    objectives.append(prod)

pareto = ContinuousGA(
    uniform_bounds(n_var, 0.0, 1.0),
    ContinuousConfig(
        n_pop=120,
        n_gen=60,
        n_breed=60,
        n_mutate=60,
        crossover="sbx",
        mutation="polynomial",
        minimize=True,
        seed=42,
    ),
).fit_multi(objectives_expr=objectives, algorithm="nsga3", n_partitions=6)

front_inds, front_objs = pareto.pareto_front
mean_radius = sum(math.sqrt(sum(v * v for v in row)) for row in front_objs) / len(
    front_objs
)
print(f"NSGA-III Pareto front size: {len(front_inds)}")
print(f"Mean radius on unit sphere: {mean_radius:.4f} (exact: 1.0000)")
