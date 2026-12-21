# gars

Fast generic genetic algorithm solver for Python backed by Rust (PyO3 + Rayon).

- **Three solvers**: `DiscreteGA`, `ContinuousGA`, and `MixedGA` (combined discrete + continuous genomes)
- **Single- & multi-objective**: `.fit()` and NSGA-II `.fit_multi()`
- **First-class constraints (`g(x) <= 0`)**: Deb's feasibility rules across single- and multi-objective runs
- **Four evaluation modes**: Python callbacks (`fitness`), batched NumPy/PyTorch/JAX (`fitness_batch`), native Rust Expression IR (`fitness_expr`), and zero-FFI Rust `PyCapsule` (`fitness_capsule`)
- **Ergonomic controls**: `initial_population` warm-starting, `patience` / `target_score` early stopping, and zero-copy `.session()` loops

> All `gars` solvers **maximize** `fitness` and `objectives`. To minimize `f(x)`, pass `-f(x)`.

## Installation

```bash
uv add gars
```

Or with `pip`:

```bash
pip install gars
```

## Quick Start

### Discrete optimization (`DiscreteGA`)

```python
from gars import DiscreteConfig, DiscreteGA, genes, uniform_slots, when

weights = [2.0, 3.0, 4.0, 5.0]
values = [10.0, 14.0, 18.0, 22.0]
capacity = 7.0

wt = genes.dot_nz(weights)
val = genes.dot_nz(values)

res = DiscreteGA(
    uniform_slots(4, 0, 2),
    DiscreteConfig(n_pop=200, n_gen=20, seed=42),
).fit(fitness_expr=when(wt <= capacity).then(val).otherwise(capacity - wt))

print(res.best_individual, res.best_score)
```

### Continuous & constrained optimization (`ContinuousGA`)

```python
from gars import ContinuousConfig, ContinuousGA, genes, uniform_bounds

# Maximize x + y subject to x^2 + y^2 <= 1
res = ContinuousGA(
    uniform_bounds(2, -2.0, 2.0),
    ContinuousConfig(n_pop=100, n_gen=50, n_breed=40, n_mutate=40, seed=42),
).fit(
    fitness_expr=genes[0] + genes[1],
    constraints_expr=[genes[0] ** 2 + genes[1] ** 2 - 1.0],
)
print(res.best_individual, res.best_score, res.is_feasible)
```

### Mixed-variable optimization (`MixedGA`)

Use `(low, high)` tuples for continuous genes and `list[int]` / `range(...)` for discrete genes:

```python
from gars import MixedConfig, MixedGA, genes

variables = [
    [0, 1, 2],  # discrete choice
    (0.1, 5.0),  # continuous interval
    range(1, 5),  # discrete integer in {1, 2, 3, 4}
]

res = MixedGA(variables, MixedConfig(n_pop=80, n_gen=40, seed=42)).fit(
    fitness_expr=genes[0] * 4.0 + genes[1] * 2.5 + genes[2] * 1.5,
    constraints_expr=[genes[1] * 1.8 + genes[2] * 0.9 - 10.0],
)
print(res.best_individual, res.best_score)
```

### Multi-objective NSGA-II (`fit_multi`)

```python
from gars import ContinuousConfig, ContinuousGA, genes, uniform_bounds

pareto = ContinuousGA(
    uniform_bounds(10, 0.0, 1.0),
    ContinuousConfig(n_pop=100, n_gen=60, n_breed=50, n_mutate=50, seed=42),
).fit_multi(
    objectives_expr=[
        -genes[0],
        -(1.0 + 9.0 * (genes.sum() - genes[0]) / 9.0)
        * (1.0 - (genes[0] / (1.0 + 9.0 * (genes.sum() - genes[0]) / 9.0)).sqrt()),
    ]
)
front_inds, front_objs = pareto.pareto_front
```

### Batched Python (NumPy / PyTorch / JAX)

```python
import numpy as np
from gars import DiscreteConfig, DiscreteGA, uniform_slots

weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
res = DiscreteGA(uniform_slots(5, 0, 10), DiscreteConfig()).fit(
    fitness_batch=lambda pop: (np.asarray(pop) * weights).sum(axis=1).tolist()
)
```

## Documentation & Examples

- **Full Reference** (configs, constraints, Expression DSL, `.session()`, `PyCapsule`): [python/gars/README.md](python/gars/README.md)
- **Runnable Examples** (Knapsack, N-Queens, TSP, Fantasy Lineup, Rastrigin, Rosenbrock, Spring, Pressure Vessel, ZDT1, Mixed): [examples/README.md](examples/README.md)
- **Benchmarks** (14 problems vs. `radiate`, `deap`, `pygad`, `pymoo`): [BENCHMARKS.md](BENCHMARKS.md)
