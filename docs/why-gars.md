# Why `gars` (and When Not to Use It)

`gars` is a fixed-length vector optimization solver with a Rust (PyO3 + Rayon) backend.

## Why `gars`

- **Low evaluation overhead**: When objectives are written in `gars.expr`, batched NumPy/PyTorch/JAX (zero-copy 2D PEP 3118 buffers), or a Rust `PyCapsule`, `gars` eliminates per-individual Python loop overhead—running 4x–80x faster than Rust-backed `radiate`, 10x–3,000x faster than `pymoo`, and 40x–800x faster than pure-Python GA libraries ([BENCHMARKS.md](https://github.com/KengoA/gars/blob/main/BENCHMARKS.md)).
- **One consistent API across problem types**: `DiscreteGA`, `ContinuousGA`, and `MixedGA` share `.fit()`, `.fit_multi()`, `.session()`, Deb's constraint handling (`g(x) <= 0`, `h(x) = 0`), `minimize=True`, `max_evals` / `max_time`, and `evaluate_batch`.
- **Built-in modern solvers**: Single-objective (`ga`, `de`, `pso`, `cmaes`, `sep-cmaes`) and multi-objective (`nsga2`, `nsga3`, `moead`) with exact Rust `hypervolume()`.

## When Not to Use `gars`

Use `DEAP`, `pymoo`, or `radiate` instead if you need:

- **Non-vector representations**: Genetic Programming (trees/ASTs), neural architecture evolution (NEAT), graphs, or variable-length genomes.
- **Parallel slow Python simulators**: Non-vectorizable Python callbacks (e.g. legacy external binaries or single-core ODEs) that must be fanned out across processes via `multiprocessing`, `Dask`, or `Ray`. `gars` parallelizes Rust `Expr` and `PyCapsule` via Rayon, not Python `fitness` callbacks across OS processes.
- **Specialized evolutionary frameworks**: Deep `pymoo` customization (arbitrary Python crossover/mutation subclasses inside `minimize()`, `AGE-MOEA`, `R-NSGA-II`) or `PyGAD`'s `torchga` / `kerasga` wrappers and built-in matplotlib plots.
