# fast-ga

A generic genetic algorithm solver for Python backed by a PyO3 + Rayon Rust engine, supporting flexible **Rust (`PyCapsule`)**, **batched Python/NumPy**, and **per-individual Python** fitness callbacks.

## Features

- **Heterogeneous per-slot domains** (`slots: list[list[int]]`) — each gene slot can have its own non-contiguous set of allowed values (e.g., DFS roster slots, scheduling, routing), or use `uniform_slots(n_genes, low, high)`.
- **Three fitness callback modes**:
  1. **`fitness_capsule`** (Zero-FFI C-ABI `PyCapsule`): Native Rust-to-Rust scoring inside `rayon`.
  2. **`fitness_batch`** (1 FFI call/generation): Ideal for vectorized NumPy or batched PyTorch inference.
  3. **`fitness`** (per-individual Python callback): Quick prototyping fallback.
- **Built-in fast Rust operators**: `uniform` and `one_point` crossover, 1- & 2-gene position-valid mutation, `elitism` and `tournament` selection, optional `unique=True` constraint, compound restarts, and `top_n(n, min_diff=...)` diversity filtering.

## Installation

```bash
pip install fast-ga
```

## Quickstart

### 1. Per-individual Python callback
```python
from fast_ga import GA, GAConfig

slots = [[1, 2], [2, 3, 4], [4, 5]]
ga = GA(slots, GAConfig(n_pop=100, n_gen=20, unique=True, seed=42))
res = ga.fit(fitness=lambda ind: float(sum(ind)))
print(res.best_individual, res.best_score)  # [2, 4, 5] 11.0
```

### 2. Batched Python / NumPy callback (1 FFI call per generation)
```python
import numpy as np
from fast_ga import GA, GAConfig, uniform_slots

weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
ga = GA(uniform_slots(5, 0, 10), GAConfig(n_pop=1000, n_gen=32))
res = ga.fit(fitness_batch=lambda pop: (np.asarray(pop) * weights).sum(axis=1).tolist())
print(res.best_individual, res.best_score)
```

### 3. Zero-FFI Rust `PyCapsule` callback
```python
from fast_ga import GA, GAConfig, make_sum_scorer_capsule, uniform_slots

ga = GA(uniform_slots(8, 0, 100), GAConfig(n_pop=5000, n_gen=64))
res = ga.fit(fitness_capsule=make_sum_scorer_capsule())
print(res.best_individual, res.best_score)
```

To expose your own Rust scorer from another PyO3 crate, return a `PyCapsule` named `"fast_ga.batch_scorer"` wrapping `CapsuleScorer { func, user_data }`:

```rust
#[repr(C)]
pub struct CapsuleScorer {
    pub func: unsafe extern "C" fn(
        rows: *const i64,
        n_pop: usize,
        n_genes: usize,
        out_scores: *mut f64,
        user_data: *const std::ffi::c_void,
    ),
    pub user_data: usize,
}
```

## Development

```bash
uv sync
make build
make lint
make test
```
