# Benchmarks

Full benchmark tables are maintained in [BENCHMARKS.md](https://github.com/KengoA/gars/blob/main/BENCHMARKS.md).

## What Is Measured

1. **Equal-generation suites** (`n_pop=500, n_gen=32, runs=5`): measures wall-clock time and solution quality across discrete, continuous, constrained, mixed-variable, and multi-objective problems using deterministic per-run seeds (`100..104`) across all frameworks.
2. **Evaluation backends**: compares `gars (capsule)`, `gars (expr)` (SIMD bytecode), `gars (batch)` / `gars (eval_batch)` (zero-copy 2D PEP 3118 buffer to NumPy), and scalar `gars (python)`.
3. **Fixed evaluation budget** (`max_evals=16,000`): compares convergence quality when every solver (`ga`, `pso`, `lbest-pso`, `ipop-cmaes`, `pymoo`) gets the exact same number of function evaluations.
4. **Multi-objective quality (Hypervolume)**: ZDT1 (`ref=[1.1, 1.1]`) and 4-objective DTLZ2 (`ref=[1.2, 1.2, 1.2, 1.2]`) are scored by exact Hypervolume (`ParetoResult.hypervolume()`), not front size.

## Reproducing Locally

From a fresh clone:

```bash
uv sync
make bench
```

Or run a single suite (e.g. `zdt1`, `dtlz2`, `budget`, `spring`, `knapsack`):

```bash
uv sync && uv run maturin develop --release
uv run --no-sync --with pymoo python scripts/benchmark.py --problem budget --n-pop 500 --n-gen 32 --runs 5
```
