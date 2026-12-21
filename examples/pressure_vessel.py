"""Pressure Vessel Design (Mixed 4D, 3 nonlinear constraints) using MixedGA.

Minimizes fabrication cost over discrete shell/head thicknesses (multiples of
0.0625 in) and continuous inner radius R and cylindrical length L.
"""

import math

from gars import MixedConfig, MixedGA, genes

variables = [
    range(1, 100),  # x0: Ts = 0.0625 * x0 (discrete)
    range(1, 100),  # x1: Th = 0.0625 * x1 (discrete)
    (10.0, 200.0),  # x2: inner radius R (continuous)
    (10.0, 200.0),  # x3: cylindrical length L (continuous)
]

ts = 0.0625 * genes[0]
th = 0.0625 * genes[1]
r, l_len = genes[2], genes[3]

cost = (
    0.6224 * ts * r * l_len
    + 1.7781 * th * (r**2)
    + 3.1661 * (ts**2) * l_len
    + 19.84 * (ts**2) * r
)
constraints = [
    -ts + 0.0193 * r,
    -th + 0.00954 * r,
    -math.pi * (r**2) * l_len - (4.0 / 3.0) * math.pi * (r**3) + 1296000.0,
]

result = MixedGA(
    variables,
    MixedConfig(
        n_pop=400,
        n_gen=50,
        n_breed=200,
        n_mutate=200,
        crossover="sbx",
        mutation="polynomial",
        seed=42,
    ),
).fit(fitness_expr=-cost, constraints_expr=constraints)

x0, x1, r_val, l_val = result.best_individual
print(f"Feasible: {result.is_feasible}")
print(f"Best cost: {-result.best_score:.2f}")
print(f"Ts={0.0625 * x0:.4f}, Th={0.0625 * x1:.4f}, R={r_val:.2f}, L={l_val:.2f}")
