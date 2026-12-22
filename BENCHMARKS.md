# Benchmarks

Unified benchmark across **14 problems** comparing `gars` against `radiate`, `deap`, `pygad`, and `pymoo` (`n_pop=500, n_gen=32, runs=5`, deterministic seeds `100..104` unless noted).

Reproduce locally from a fresh clone:

```bash
uv sync
make bench
```

Or run a specific suite (without building capsules, `gars (capsule)` is skipped automatically):

```bash
uv sync && uv run maturin develop --release
uv run --no-sync --with deap --with pymoo --with radiate --with pygad python scripts/benchmark.py --problem budget --n-pop 500 --n-gen 32 --runs 5
```

## Discrete Problems

| Problem | `gars (capsule)` | `gars (expr)` | `gars (batch)` | `gars (python)` | `radiate` | `deap` | `pygad` | `pymoo` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Integer Sum** (16 ints) | `2.12 ms` (`1579.6`) | `3.03 ms` (`1579.6`) | `2.63 ms` (`1579.6`) | `8.00 ms` (`1579.6`) | `16.44 ms` (`1525.6`) | `220.14 ms` (`1570.6`) | `374.35 ms` (`1558.0`) | `421.44 ms` (`1583.8`) |
| **0/1 Knapsack** (50 items) | `4.97 ms` (`1966.0`) | `6.36 ms` (`1966.0`) | `5.67 ms` (`1966.0`) | `78.62 ms` (`1966.0`) | `77.14 ms` (`1888.8`) | `438.54 ms` (`1965.0`) | `1215.56 ms` (`1931.6`) | `407.92 ms` (`1963.6`) |
| **N-Queens** (N=16) | `3.84 ms` (`0.0`) | `7.20 ms` (`0.0`) | `12.12 ms` (`0.0`) | `170.60 ms` (`0.0`) | `174.69 ms` (`-1.8`) | `424.24 ms` (`-0.8`) | — | `787.99 ms` (`-1.0`) |
| **Multi-dim Knapsack** (3 constr) | `5.57 ms` (`1669.6`) | `7.71 ms` (`1669.6`) | `6.32 ms` (`1669.6`) | `153.35 ms` (`1669.6`) | `136.02 ms` (`1564.6`) | `497.13 ms` (`1671.2`) | `1247.54 ms` (`1471.6`) | `409.72 ms` (`1673.6`) |
| **TSP** (20 cities) | `3.23 ms` (`-353.4`) | `4.63 ms` (`-353.4`) | `6.28 ms` (`-353.4`) | `28.50 ms` (`-353.4`) | `36.89 ms` (`-623.6`) | `275.98 ms` (`-472.3`) | — | `743.94 ms` (`-419.0`) |
| **Fantasy NBA Lineup** (8 slots) | `1.90 ms` (`330.0`) | `2.46 ms` (`330.0`) | `4.16 ms` (`330.1`) | `23.02 ms` (`328.7`) | — | `186.98 ms` (`330.2`) | `385.77 ms` (`329.3`) | `439.91 ms` (`330.7`) |

## Continuous, Multi-Objective & Mixed-Variable Problems

| Problem | `gars (expr)` | `gars (batch)` | `radiate` | `deap` | `pygad` | `pymoo` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **10D Rastrigin** (opt `0.0`) | `4.96 ms` (`-0.009`) | `4.82 ms` (`-0.009`) | `30.22 ms` (`-7.5`) | `333.67 ms` (`-0.9`) | `534.96 ms` (`-5.9`) | `416.43 ms` (`-0.9`) |
| **10D Rosenbrock** (opt `0.0`) | `5.04 ms` (`-15.1`) | `4.14 ms` (`-15.1`) | `47.93 ms` (`-263.4`) | `342.75 ms` (`-27.4`) | `550.23 ms` (`-109.0`) | `411.93 ms` (`-17.7`) |
| **10D Unit-Ball Constrained** (opt `3.16`) | `5.39 ms` (`3.150`) | `4.68 ms` (`3.150`) | `20.71 ms` (`2.824`) | `255.06 ms` (`3.115`) | `494.71 ms` (`2.872`) | `461.41 ms` (`3.127`) |
| **Tension/Compression Spring** (4 constr)\* | `3.99 ms` (`-0.013`) | `4.39 ms` (`-0.013`) | `287.67 ms` (`-0.016`) | — | `926.45 ms` (`-0.015`) | `462.76 ms` (`-0.013`) |
| **10D ZDT1 NSGA-II** (Hypervolume `ref=[1.1, 1.1]`) | `12.31 ms` (`0.874±0.001`) | `10.22 ms` (`0.874±0.001`) | `76.36 ms` (`0.469±0.038`) | `7911.38 ms` (`0.843±0.005`) | — | `397.91 ms` (`0.855±0.004`) |
| **10D ZDT1 MOEA/D** (Hypervolume `ref=[1.1, 1.1]`) | `16.16 ms` (`0.872±0.000`) | — | — | — | — | `5753.72 ms` (`0.872±0.000`) |
| **4-Obj DTLZ2 NSGA-III** (`n_pop=200`, HV `ref=1.2`) | `22.04 ms` (`1.622±0.004`) | `22.17 ms` (`1.622±0.004`) | — | — | — | `278.32 ms` (`1.580±0.004`) |
| **Mixed-Variable Constrained** | `2.22 ms` (`27.5`) | `12.36 ms` (`27.5`) | — | — | `398.58 ms` (`27.5`) | `7029.84 ms` (`27.5`) |
| **Pressure Vessel** (Mixed 4D, 3 constr) | `4.27 ms` (`-6561.4`) | `19.87 ms` (`-6561.4`) | — | — | `553.83 ms` (`-7075.3`) | `6180.76 ms` (`-6509.8`) |

\*Single-pass `evaluate_batch` on **Tension/Compression Spring** runs in `3.56 ms` (`-0.013`).

### Continuous Solvers (`ga`, `pso`, `cmaes` on `expr`)

Fixing `n_pop=500, n_gen=32` measures per-generation throughput; sequential adaptation methods (`PSO` velocity updates and `CMA-ES` rank-one covariance updates with $c_1 \approx 2 / (d^2 + \mu_{\text{eff}})$) require smaller populations and more generations, as shown in the fixed-budget table below.

| Problem (`n_pop=500, n_gen=32`) | `gars (ga)` | `gars (pso)` | `gars (cmaes)` |
| --- | ---: | ---: | ---: |
| **10D Rastrigin** (opt `0.0`) | `4.96 ms` (`-0.009`) | `3.32 ms` (`-13.1`) | `12.13 ms` (`-12.7`) |
| **10D Rosenbrock** (opt `0.0`) | `5.04 ms` (`-15.1`) | `2.98 ms` (`-48.3`) | `11.64 ms` (`-6.4`) |

### Fixed Evaluation Budget (`max_evals=16,000`, `minimize=True`, opt `0.0`, `runs=5`)

| Problem | `gars (ga)` | `gars (pso)` | `gars (lbest-pso)` | `gars (ipop-cmaes)` | `pymoo (ga)` | `pymoo (cmaes)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **10D Rastrigin** | `5.80 ms` (`0.006±0.003`) | `2.80 ms` (`6.170±3.899`) | `3.36 ms` (`5.442±0.996`) | `20.66 ms` (`2.413±1.336`) | `579.33 ms` (`0.016±0.006`) | `1004.99 ms` (`4.179±0.398`) |
| **10D Rosenbrock** | `5.77 ms` (`7.004±7.949`) | `1.82 ms` (`20.1±29.9`) | `2.11 ms` (`1.971±1.756`) | `23.72 ms` (`0.000±0.000`) | `578.49 ms` (`4.495±3.289`) | `1155.32 ms` (`0.000±0.000`) |
