# Benchmark Harness

Unified benchmark suite ([benchmark.py](benchmark.py)) and native Rust `PyCapsule` scorers ([bench_capsules/](bench_capsules/)) comparing `gars` against `radiate`, `deap`, `pygad`, and `pymoo`.

Current benchmark tables are maintained in [../BENCHMARKS.md](../BENCHMARKS.md).

## Running Benchmarks

From the repository root:

```bash
uv sync
make bench
```

Or run an individual problem suite (`sum`, `knapsack`, `nqueens`, `mkp`, `tsp`, `fantasy`, `rastrigin`, `zdt1`, `constrained`, `mixed`, `rosenbrock`, `spring`, `pressure_vessel`, `dtlz2`, `budget`, or `all`):

```bash
uv run maturin develop --release
uv run maturin develop --release -m scripts/bench_capsules/Cargo.toml
uv run --no-sync --with deap --with pymoo --with radiate --with pygad python scripts/benchmark.py --problem all --n-pop 500 --n-gen 32 --runs 5
```

## Methodology

- **Warmup & Seeding**: Each solver runs 1 untimed warmup (`n_pop=20, n_gen=2`), followed by `--runs` timed runs using deterministic per-run seeds (`100 .. 100 + runs - 1`) applied outside the timer across `gars`, `radiate`, `deap`, `pygad`, and `pymoo`.
- **Evaluation Modes**:
  - `gars (capsule)`: Native Rust `PyCapsule` via `crates/gars-capsule`.
  - `gars (expr)`: Declarative `gars.expr` compiled to 64-wide SIMD Rust bytecode.
  - `gars (batch)` / `gars (eval_batch)`: Vectorized NumPy callbacks over zero-copy 2D PEP 3118 population buffers.
  - `gars (python)`: Unvectorized per-individual Python callbacks.
- **Fixed Evaluation Budget (`--problem budget`)**: Compares `ga`, `pso`, `lbest-pso`, `ipop-cmaes`, and `pymoo` (`GA`, `CMAES`) at an equal function-evaluation budget (`max_evals = n_pop * n_gen`).
