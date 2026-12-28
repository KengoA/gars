# gars

Genetic algorithm and evolutionary optimization solver for Python backed by Rust (PyO3 + Rayon).

| Solver | Search Space | Single-Objective (`.fit`) | Multi-Objective (`.fit_multi`) | Evaluation |
| --- | --- | --- | --- | --- |
| `DiscreteGA` | `int` slots / permutations (`unique=True`) | `ga` (`uniform`, `one_point`, `two_point`) | `nsga2`, `nsga3`, `moead` | `fitness`, `fitness_batch`, `evaluate`, `evaluate_batch`, `fitness_expr`, `fitness_capsule`, `objectives_capsule` |
| `ContinuousGA` | `float` bounds | `ga` (`sbx`, `blend`, `uniform`, `de`), `pso` (`gbest`, `lbest`), `cmaes`, `sep-cmaes` | `nsga2`, `nsga3`, `moead` | `fitness`, `fitness_batch`, `evaluate`, `evaluate_batch`, `fitness_expr`, `fitness_capsule`, `objectives_capsule` |
| `MixedGA` | `int` + `float` variables | `ga` | `nsga2`, `nsga3`, `moead` | `fitness`, `fitness_batch`, `evaluate`, `evaluate_batch`, `fitness_expr` |

Supports inequality (`g(x) <= 0`) and equality (`h(x) = 0`) constraints, `minimize=True`, `max_time` / `max_evals` / `patience` stopping, `eliminate_duplicates`, `initial_population`, stateful `.session()` loops, callback-free `.ask_tell()` / `.ask_tell_multi()` engines with `pickle` checkpointing, standalone `Expr.eval_batch()` / MOO kernels, and zero-dependency SciPy & Optuna integrations.

> By default, solvers maximize `fitness` and `objectives`. Set `minimize=True` on the config (or pass `-f(x)`) to minimize.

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
    fitness_batch=lambda pop: (np.asarray(pop) * weights).sum(axis=1)
)
```

### Using `gars` as an Optimization Runtime

Callback-free `.ask_tell()` / `.ask_tell_multi()` (with `pickle` checkpointing), standalone Rust kernels, and optional SciPy / Optuna integrations let external libraries drive `gars` directly:

```python
import pickle
from gars import (
    ContinuousConfig,
    ContinuousGA,
    crowding_distance,
    genes,
    non_dominated_sort,
    uniform_bounds,
)
from gars.integrations import GarsSampler, scipy_minimize_method

# 1. Picklable ask-and-tell loop (GA, PSO, CMA-ES, NSGA-II/III, MOEA/D)
opt = ContinuousGA(
    uniform_bounds(3, -5.0, 5.0),
    ContinuousConfig(n_pop=24, algorithm="cmaes", minimize=True, seed=42),
).ask_tell()
for _ in range(20):
    xs = opt.ask()
    opt.tell([sum(v * v for v in x) for x in xs])
opt = pickle.loads(pickle.dumps(opt))

# 2. Standalone expression VM & MOO kernels (no solver instantiation needed)
scores = (genes[0] ** 2 + genes[1] ** 2).eval_batch([[1.0, 2.0], [3.0, 4.0]])
fronts, ranks = non_dominated_sort([[1.0, 3.0], [3.0, 1.0], [0.5, 0.5]])
crowd = crowding_distance([[1.0, 3.0], [3.0, 1.0]], front=fronts[0])

# 3. Optional SciPy minimize(method=...) and Optuna GarsSampler integrations
method = scipy_minimize_method(algorithm="cmaes", n_pop=48, seed=42)
sampler = GarsSampler(n_pop=24, algorithm="cmaes", seed=42)
```

## Documentation & Examples

- **Guides & Tutorials** (why `gars`, solver tutorials, algorithms): [docs/README.md](https://github.com/KengoA/gars/blob/main/docs/README.md)
- **Full Reference** (configs, constraints, Expression DSL, `.session()`, `.ask_tell()`, `PyCapsule`, SciPy/Optuna): [python/gars/README.md](https://github.com/KengoA/gars/blob/main/python/gars/README.md)
- **Runnable Examples**: [examples/README.md](https://github.com/KengoA/gars/blob/main/examples/README.md)
- **Ecosystem Integrations** (`gars.integrations` for SciPy and Optuna): [python/gars/integrations](https://github.com/KengoA/gars/tree/main/python/gars/integrations)
- **Benchmarks** (vs. `radiate`, `deap`, `pygad`, `pymoo`, `scipy`, `optuna`): [BENCHMARKS.md](https://github.com/KengoA/gars/blob/main/BENCHMARKS.md)
