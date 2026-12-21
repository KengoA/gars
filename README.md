# gars

Generic genetic algorithm solver for Python with a Rust (PyO3 + Rayon) backend.

Supports discrete integer (`DiscreteGA` / `GA`) and continuous floating-point (`ContinuousGA`) genomes, heterogeneous per-slot domains (`slots`), uniqueness constraints (`unique=True`), multi-objective NSGA-II (`fit_multi`), and four fitness interfaces: per-individual Python, batched Python (NumPy/PyTorch/JAX), Polars-style Expression IR, and zero-FFI Rust (`PyCapsule`).

## Installation

```bash
uv add gars
```

Or with `pip`:

```bash
pip install gars
```

## Usage

### Python callback

```python
from gars import GA, GAConfig

slots = [[1, 2], [2, 3, 4], [4, 5]]
ga = GA(slots, GAConfig(n_pop=100, n_gen=20, unique=True, seed=42))
res = ga.fit(fitness=lambda ind: float(sum(ind)))
print(res.best_individual, res.best_score)  # [2, 4, 5] 11.0
```

### Batched callback (NumPy / PyTorch / JAX)

Evaluates the entire population in one call per generation:

```python
import numpy as np
from gars import GA, GAConfig, uniform_slots

weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
ga = GA(uniform_slots(5, 0, 10), GAConfig(n_pop=1000, n_gen=32))
res = ga.fit(fitness_batch=lambda pop: (np.asarray(pop) * weights).sum(axis=1).tolist())
print(res.best_individual, res.best_score)
```

Works the same way with PyTorch or JAX:

```python
# PyTorch
res = ga.fit(
    fitness_batch=lambda pop: (
        model(torch.tensor(pop, dtype=torch.float32)).squeeze(-1).tolist()
    )
)


# JAX
@jax.jit
def score_batch(x):
    return (x * weights).sum(axis=1)


res = ga.fit(fitness_batch=lambda pop: score_batch(jnp.asarray(pop)).tolist())
```

### Expression IR (`fitness_expr`)

Evaluates generic math and constraint expressions natively in Rust + Rayon without writing any Rust code, with a Polars-style chained DSL:

```python
from gars import (
    ContinuousConfig,
    ContinuousGA,
    DiscreteGA,
    DiscreteConfig,
    genes,
    pair,
    uniform_bounds,
    uniform_slots,
    when,
)

# 0/1 Knapsack
wt = genes.dot_nz(weights)
val = genes.dot_nz(values)
expr = when(wt <= capacity).then(val).otherwise(capacity - wt)
res = DiscreteGA(uniform_slots(50, 0, 2), DiscreteConfig(n_pop=1000, n_gen=32)).fit(
    fitness_expr=expr
)

# N-Queens
nq = -((pair.gi - pair.gj).abs() == (pair.j - pair.i)).pairwise_sum()
res = DiscreteGA(uniform_slots(16, 0, 16), DiscreteConfig(unique=True)).fit(
    fitness_expr=nq
)

# TSP (2D distance matrix)
tsp = -genes.tour_lookup(dist_matrix)
res = DiscreteGA(uniform_slots(20, 0, 20), DiscreteConfig(unique=True)).fit(
    fitness_expr=tsp
)

# Continuous 10D optimization + early stopping
res_real = ContinuousGA(
    uniform_bounds(10, -5.12, 5.12), ContinuousConfig(crossover="sbx")
).fit(
    fitness_batch=rastrigin_batch,
    on_generation=lambda gen, best: best < -1e-6,
)

# Multi-objective NSGA-II (Pareto front)
pareto = ContinuousGA(uniform_bounds(10, 0.0, 1.0)).fit_multi(
    objectives_batch=zdt1_batch
)
front_pop, front_objs = pareto.pareto_front
```

### Rust `PyCapsule` callback

Evaluates custom Rust logic natively with zero FFI overhead per generation. Use the `gars-capsule` crate (`crates/gars-capsule`) to wrap safe Rust closures without any `unsafe` or raw pointers (see `scripts/bench_capsules/` for a complete example):

```rust
#[pyfunction]
fn make_knapsack(py: Python<'_>, weights: Vec<f64>, values: Vec<f64>, cap: f64) -> PyResult<Py<PyCapsule>> {
    gars_capsule::stateful(py, (weights, values, cap), |(w, v, cap), ind| {
        let (mut wt, mut val) = (0.0, 0.0);
        for (j, &g) in ind.iter().enumerate() {
            if g != 0 { wt += w[j]; val += v[j]; }
        }
        if wt <= *cap { val } else { cap - wt }
    })
}
```

## Configuration

`GAConfig` options:
- `n_pop` (`1000`): initial population size
- `n_gen` (`32`): generations per compound round
- `n_breed` (`100`): children generated per generation
- `n_mutate` (`100`): mutations applied per generation
- `n_compound` (`5`): compound restart rounds
- `unique` (`False`): enforce unique genes within each individual
- `crossover` (`"uniform"`): `"uniform"` or `"one_point"`
- `selection` (`"elitism"`): `"elitism"` or `"tournament"` (`tournament_k=3`)
- `max_swaps` (`2`): `1` or `2` gene swaps per mutation
- `seed` (`None`): optional RNG seed
- `parallel_threshold` (`4096`): population size threshold for `rayon` parallelism

`res.top_n(n, min_diff=1)` returns up to `n` individuals differing by at least `min_diff` genes.

### Common config patterns

```python
# Permutation / assignment (no duplicate genes)
GAConfig(n_pop=1000, n_gen=64, unique=True)

# Single-round high-throughput run
GAConfig(n_pop=2000, n_gen=50, n_breed=1000, n_mutate=1000, n_compound=1)

# Harder / multimodal landscapes (more restarts + tournament selection)
GAConfig(n_pop=1000, n_gen=32, n_compound=10, selection="tournament", tournament_k=4)

# Reproducible run + diverse top-k results
res = GA(slots, GAConfig(seed=42)).fit(fitness_expr=expr)
top_individuals, top_scores = res.top_n(5, min_diff=2)
```

## Development

```bash
uv sync
make build
make lint
make test
```
