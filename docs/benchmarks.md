# Benchmarks

Full benchmark tables are maintained in [BENCHMARKS.md](../BENCHMARKS.md).

## What Is Measured

1. **Equal-generation suites** (`n_pop=500, n_gen=32, runs=3`): measures wall-clock time and solution quality across discrete, continuous, constrained, mixed-variable, and multi-objective problems.
2. **Fixed evaluation budget** (`max_evals=16,000`): compares convergence quality when every solver (`ga`, `pso`, `lbest-pso`, `ipop-cmaes`, `pymoo`) gets the exact same number of function evaluations.
3. **Multi-objective quality (Hypervolume)**: ZDT1 (`ref=[1.1, 1.1]`) and 4-objective DTLZ2 (`ref=[1.2, 1.2, 1.2, 1.2]`) are scored by exact Hypervolume (`ParetoResult.hypervolume()`), not front size.

## Reproducing Locally

```bash
uv run --no-sync --with deap --with pymoo --with radiate --with pygad \
  python scripts/benchmark.py --problem all --n-pop 500 --n-gen 32 --runs 3
```

Run a single suite (e.g. `zdt1`, `dtlz2`, `budget`, `spring`, `knapsack`):

```bash
uv run --no-sync --with pymoo python scripts/benchmark.py --problem budget --n-pop 500 --n-gen 32 --runs 3
```
