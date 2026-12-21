# gars

Generic genetic algorithm solver for Python with a Rust (PyO3 + Rayon) backend.

Supports heterogeneous per-slot integer domains (`slots`), optional uniqueness constraints (`unique=True`), and three fitness callback interfaces: per-individual Python, batched Python/NumPy, and zero-FFI Rust (`PyCapsule`).

## Installation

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

### Batched Python / NumPy callback

Evaluates the entire population in one call per generation:

```python
import numpy as np
from gars import GA, GAConfig, uniform_slots

weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
ga = GA(uniform_slots(5, 0, 10), GAConfig(n_pop=1000, n_gen=32))
res = ga.fit(fitness_batch=lambda pop: (np.asarray(pop) * weights).sum(axis=1).tolist())
print(res.best_individual, res.best_score)
```

### Rust `PyCapsule` callback

Evaluates the population natively in Rust with zero FFI overhead per generation:

```python
from gars import GA, GAConfig, make_sum_scorer_capsule, uniform_slots

ga = GA(uniform_slots(8, 0, 100), GAConfig(n_pop=5000, n_gen=64))
res = ga.fit(fitness_capsule=make_sum_scorer_capsule())
print(res.best_individual, res.best_score)
```

Custom PyO3 crates can expose a `PyCapsule` named `"gars.batch_scorer"` wrapping `CapsuleScorer`:

```rust
#[repr(C)]
pub struct CapsuleScorer {
    pub func: unsafe extern "C" fn(
        rows: *const i64,
        n_pop: usize,
        n_genes: usize,
        out_scores: *mut f64,
        user_data: usize,
    ),
    pub user_data: usize,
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

## Development

```bash
uv sync
make build
make lint
make test
```
