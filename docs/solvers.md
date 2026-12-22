# Solvers & Algorithms

All solvers maximize by default. Set `minimize=True` on the config (or negate your objective) to minimize.

## 1. Discrete (`DiscreteGA`)

Use `DiscreteGA` for integer choices or permutations (`unique=True`).

```python
from gars import DiscreteConfig, DiscreteGA, genes, uniform_slots

# Permutation TSP / assignment with unique=True (order crossover)
res = DiscreteGA(
    uniform_slots(5, 0, 5),
    DiscreteConfig(n_pop=200, n_gen=40, unique=True, seed=42),
).fit(fitness_expr=-genes.sum())
```

Options: `crossover` (`"uniform"`, `"one_point"`, `"two_point"`), `max_swaps` (`1` or `2`), `unique` (`bool`).

## 2. Continuous (`ContinuousGA`)

Pick the solver via `ContinuousConfig(algorithm=...)`:

| `algorithm` | Best For | Key Options |
| --- | --- | --- |
| `"ga"` (default) | General bounded search | `crossover` (`"sbx"`, `"blend"`, `"uniform"`, `"de"`), `mutation` (`"gaussian"`, `"polynomial"`) |
| `"pso"` | Fast continuous search | `pso_topology="gbest"` (fast) or `"lbest"` (ring, better on multimodal) |
| `"cmaes"` | Non-separable valleys (e.g. Rosenbrock), $D \lesssim 50$ | `mutation_sigma` (initial step), `n_compound > 1` (IPOP restarts) |
| `"sep-cmaes"` | High-dimensional problems ($D \ge 50$) | Diagonal covariance ($O(D)$ per generation) |

```python
from gars import ContinuousConfig, ContinuousGA, genes, uniform_bounds

res = ContinuousGA(
    uniform_bounds(5, -3.0, 3.0),
    ContinuousConfig(
        n_pop=20,
        n_gen=400,
        n_compound=4,
        algorithm="cmaes",
        minimize=True,
        max_evals=5000,
        seed=42,
    ),
).fit(
    fitness_expr=sum(
        100.0 * (genes[i + 1] - genes[i] ** 2) ** 2 + (1.0 - genes[i]) ** 2
        for i in range(4)
    )
)
```

## 3. Mixed-Variable (`MixedGA`)

Mix `(low, high)` continuous intervals with `list[int]` / `range(...)` discrete domains:

```python
from gars import MixedConfig, MixedGA, genes

res = MixedGA(
    [[0, 1, 2], (0.1, 5.0), range(1, 5)],
    MixedConfig(n_pop=80, n_gen=40, seed=42),
).fit(fitness_expr=genes[0] * 4.0 + genes[1] * 2.5 + genes[2] * 1.5)
```

## 4. Multi-Objective (`.fit_multi()`)

| `algorithm` | Best For |
| --- | --- |
| `"nsga2"` (default) | 2–3 objectives |
| `"nsga3"` | Many-objective ($M \ge 4$); uses two-layer Das-Dennis automatically for $M > 5$ |
| `"moead"` | Fast decomposition (Tchebycheff) on 2+ objectives |

```python
from gars import ContinuousConfig, ContinuousGA, genes, uniform_bounds

pareto = ContinuousGA(
    uniform_bounds(10, 0.0, 1.0),
    ContinuousConfig(n_pop=200, n_gen=40, minimize=True, seed=42),
).fit_multi(
    objectives_expr=[
        genes[0],
        (1.0 + 9.0 * (genes.sum() - genes[0]) / 9.0)
        * (1.0 - (genes[0] / (1.0 + 9.0 * (genes.sum() - genes[0]) / 9.0)).sqrt()),
    ],
    algorithm="moead",
)

hv = pareto.hypervolume([1.1, 1.1])
best_ind, best_obj = pareto.pseudo_weights([0.5, 0.5])
```

## 5. Single-Pass Constraints (`evaluate_batch`) & Custom Loops (`.session()`)

Use `evaluate` / `evaluate_batch` when computing fitness and constraints in one simulation pass. On `DiscreteGA` and `ContinuousGA`, `pop` exposes a zero-copy 2D PEP 3118 buffer for `np.asarray(pop)` and accepts 1D/2D NumPy `ndarray` returns directly:

```python
import numpy as np


def eval_batch(pop):
    x = np.asarray(pop)
    scores = -(x[:, 0] ** 2 + x[:, 1] ** 2)
    g = -x[:, 0:1]  # g(x) <= 0
    h = (x[:, 0] + x[:, 1] - 1.0)[:, None]  # |h(x)| <= eq_tol
    return scores, g, h
```

For custom Python operators, use `.session(...)` where `sess.population` is readable and writable:

```python
sess = ContinuousGA(uniform_bounds(2, -1.0, 1.0)).session(fitness_expr=genes.sum())
pop = sess.population
# ... modify pop ...
sess.population = pop
sess.evaluate()
```
