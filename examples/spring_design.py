"""Tension/Compression Spring Design (3D continuous, 4 nonlinear constraints).

Minimizes spring weight (N + 2) * D * d^2 subject to shear stress, surge
frequency, minimum deflection, and outer diameter constraints.
"""

from gars import ContinuousConfig, ContinuousGA, genes

# Variables: [wire_diameter d, coil_diameter D, active_coils N]
bounds = [(0.05, 2.0), (0.25, 1.3), (2.0, 15.0)]
d, cap_d, n_c = genes[0], genes[1], genes[2]

constraints = [
    1.0 - ((cap_d**3) * n_c) / (71785.0 * (d**4)),
    (4.0 * (cap_d**2) - d * cap_d) / (12566.0 * (cap_d * (d**3) - (d**4)))
    + 1.0 / (5108.0 * (d**2))
    - 1.0,
    1.0 - (140.45 * d) / ((cap_d**2) * n_c),
    (cap_d + d) / 1.5 - 1.0,
]

result = ContinuousGA(
    bounds,
    ContinuousConfig(
        n_pop=400,
        n_gen=50,
        n_breed=200,
        n_mutate=200,
        crossover="sbx",
        mutation="polynomial",
        seed=42,
    ),
).fit(
    fitness_expr=-((n_c + 2.0) * cap_d * (d**2)),
    constraints_expr=constraints,
)

print(f"Feasible: {result.is_feasible}")
print(f"Best weight: {-result.best_score:.6f}")
print("Design [d, D, N]:", [round(x, 4) for x in result.best_individual])
