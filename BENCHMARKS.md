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
| **Integer Sum** (16 ints) | `2.11 ms` (`1579.6`) | `1.98 ms` (`1579.6`) | `2.60 ms` (`1579.6`) | `7.96 ms` (`1579.6`) | `16.64 ms` (`1525.6`) | `221.69 ms` (`1570.6`) | `372.52 ms` (`1558.4`) | `425.18 ms` (`1583.8`) |
| **0/1 Knapsack** (50 items) | `5.06 ms` (`1966.0`) | `4.66 ms` (`1966.0`) | `5.74 ms` (`1966.0`) | `78.40 ms` (`1966.0`) | `77.36 ms` (`1888.8`) | `452.94 ms` (`1965.0`) | `1217.81 ms` (`1925.4`) | `419.66 ms` (`1963.6`) |
| **N-Queens** (N=16) | `3.88 ms` (`0.0`) | `7.62 ms` (`0.0`) | `10.42 ms` (`0.0`) | `172.70 ms` (`0.0`) | `148.73 ms` (`-1.4`) | `424.84 ms` (`-0.8`) | — | `795.52 ms` (`-1.0`) |
| **Multi-dim Knapsack** (3 constr) | `5.39 ms` (`1669.6`) | `5.21 ms` (`1669.6`) | `6.28 ms` (`1669.6`) | `153.20 ms` (`1669.6`) | `137.20 ms` (`1564.6`) | `505.42 ms` (`1671.2`) | `1209.96 ms` (`1474.8`) | `412.14 ms` (`1673.6`) |
| **TSP** (20 cities) | `3.25 ms` (`-353.4`) | `3.36 ms` (`-353.4`) | `5.88 ms` (`-353.4`) | `28.82 ms` (`-353.4`) | `37.19 ms` (`-641.0`) | `276.39 ms` (`-472.3`) | — | `750.21 ms` (`-419.0`) |
| **Fantasy NBA Lineup** (8 slots) | `1.93 ms` (`330.0`) | `1.98 ms` (`330.0`) | `4.16 ms` (`330.1`) | `23.29 ms` (`328.7`) | — | `188.44 ms` (`330.2`) | `388.13 ms` (`330.3`) | `443.97 ms` (`330.7`) |

## Continuous, Multi-Objective & Mixed-Variable Problems

| Problem | `gars (expr)` | `gars (batch)` | `radiate` | `deap` | `pygad` | `pymoo` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **10D Rastrigin** (opt `0.0`) | `4.47 ms` (`-0.009`) | `4.82 ms` (`-0.009`) | `30.20 ms` (`-7.5`) | `333.45 ms` (`-0.9`) | `532.45 ms` (`-6.5`) | `414.88 ms` (`-0.9`) |
| **10D Rosenbrock** (opt `0.0`) | `3.53 ms` (`-15.1`) | `4.13 ms` (`-15.1`) | `48.20 ms` (`-263.4`) | `343.90 ms` (`-27.4`) | `553.76 ms` (`-106.6`) | `413.77 ms` (`-17.7`) |
| **10D Unit-Ball Constrained** (opt `3.16`) | `3.51 ms` (`3.150`) | `4.04 ms` (`3.150`) | `21.09 ms` (`2.818`) | `254.08 ms` (`3.115`) | `496.95 ms` (`2.858`) | `462.30 ms` (`3.127`) |
| **Tension/Compression Spring** (4 constr)\* | `2.94 ms` (`-0.013`) | `4.41 ms` (`-0.013`) | `290.22 ms` (`-0.016`) | — | `933.15 ms` (`-0.017`) | `452.58 ms` (`-0.013`) |
| **10D ZDT1 NSGA-II** (Hypervolume `ref=[1.1, 1.1]`) | `10.02 ms` (`0.874±0.001`) | `10.35 ms` (`0.874±0.001`) | `77.04 ms` (`0.469±0.038`) | `7982.17 ms` (`0.843±0.005`) | — | `395.28 ms` (`0.855±0.004`) |
| **10D ZDT1 MOEA/D** (Hypervolume `ref=[1.1, 1.1]`) | `15.70 ms` (`0.872±0.000`) | — | — | — | — | `5758.01 ms` (`0.872±0.000`) |
| **4-Obj DTLZ2 NSGA-III** (`n_pop=200`, HV `ref=1.2`) | `21.41 ms` (`1.622±0.004`) | `22.46 ms` (`1.622±0.004`) | — | — | — | `280.24 ms` (`1.580±0.004`) |
| **Mixed-Variable Constrained** | `2.28 ms` (`27.5`) | `12.51 ms` (`27.5`) | — | — | `400.06 ms` (`27.5`) | `7059.95 ms` (`27.5`) |
| **Pressure Vessel** (Mixed 4D, 3 constr) | `2.69 ms` (`-6561.4`) | `19.78 ms` (`-6561.4`) | — | — | `547.62 ms` (`-7180.3`) | `6139.08 ms` (`-6509.8`) |

\*Single-pass `evaluate_batch` on **Tension/Compression Spring** runs in `3.65 ms` (`-0.013`).

### Continuous Solvers (`ga`, `pso`, `cmaes` on `expr`)

Fixing `n_pop=500, n_gen=32` measures per-generation throughput; sequential adaptation methods (`PSO` velocity updates and `CMA-ES` rank-one covariance updates with $c_1 \approx 2 / (d^2 + \mu_{\text{eff}})$) require smaller populations and more generations, as shown in the fixed-budget table below.

| Problem (`n_pop=500, n_gen=32`) | `gars (ga)` | `gars (pso)` | `gars (cmaes)` |
| --- | ---: | ---: | ---: |
| **10D Rastrigin** (opt `0.0`) | `4.47 ms` (`-0.009`) | `3.95 ms` (`-13.1`) | `11.88 ms` (`-12.7`) |
| **10D Rosenbrock** (opt `0.0`) | `3.53 ms` (`-15.1`) | `2.07 ms` (`-48.3`) | `10.01 ms` (`-6.4`) |

### Fixed Evaluation Budget (`max_evals=16,000`, `minimize=True`, opt `0.0`, `runs=5`)

| Problem | `gars (ga)` | `gars (pso)` | `gars (lbest-pso)` | `gars (ipop-cmaes)` | `pymoo (ga)` | `pymoo (cmaes)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **10D Rastrigin** | `5.96 ms` (`0.006±0.003`) | `2.78 ms` (`6.170±3.899`) | `3.33 ms` (`5.442±0.996`) | `18.68 ms` (`2.413±1.336`) | `583.43 ms` (`0.016±0.006`) | `1019.86 ms` (`4.179±0.398`) |
| **10D Rosenbrock** | `3.23 ms` (`7.004±7.949`) | `1.85 ms` (`20.1±29.9`) | `2.17 ms` (`1.971±1.756`) | `23.77 ms` (`0.000±0.000`) | `590.46 ms` (`4.495±3.289`) | `1164.23 ms` (`0.000±0.000`) |

## Ecosystem Runtime Integrations (`scipy` & `optuna`)

Reproduce the SciPy and Optuna runtime integration benchmarks:

```bash
uv run --no-sync --with scipy python scripts/benchmark.py --problem scipy --n-pop 500 --n-gen 32 --runs 5
uv run --no-sync --with optuna --with cmaes python scripts/benchmark.py --problem optuna --n-trials 300 --runs 5
```

### SciPy `minimize(..., method=scipy_minimize_method(...))` (`max_evals=16,000`, `runs=5`)

All solvers evaluate pure Python / NumPy objective and `NonlinearConstraint` callables through `scipy.optimize`:

| Problem | `gars (ga-batch)` | `gars (cmaes-bat)` | `gars (cmaes-scl)` | `gars (lbest-pso)` | `scipy (de-vec)` | `scipy (diff_evol)` | `scipy (dual_ann)` | `scipy (Powell / COBYLA)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **10D Rastrigin** (opt `0.0`) | `18.89 ms` (`0.003±0.002`) | `46.18 ms` (`2.391±2.854`) | `224.21 ms` (`2.391±2.854`) | `24.52 ms` (`6.226±1.939`) | `204.53 ms` (`23.7±8.7`) | `1136.39 ms` (`24.8±2.6`) | `838.52 ms` (`0.000±0.000`) | `6.07 ms` (`0.000±0.000`) |
| **10D Rosenbrock** (opt `0.0`) | `18.34 ms` (`18.7±27.4`) | `61.52 ms` (`0.215±0.430`) | `268.94 ms` (`0.215±0.430`) | `24.18 ms` (`2.191±1.203`) | `202.13 ms` (`4.332±0.840`) | `1187.46 ms` (`3.099±1.429`) | `868.16 ms` (`1.427±0.899`) | `116.86 ms` (`299.7±599.4`) |
| **Constrained Spring** (opt `0.013`) | `92.91 ms` (`0.013±0.001`) | `97.23 ms` (`0.013±0.000`) | — | — | — | `376.50 ms` (`0.013±0.000`) | — | `1512.63 ms` (`0.014±0.002`) |

### Optuna `GarsSampler` vs Built-in Optuna Samplers (`n_trials=300`, `runs=5`)

Full `optuna.create_study(...).optimize(..., n_trials=300)` wall-clock time (including Optuna `InMemoryStorage` trial creation and parameter recording):

| Study Workload | `gars` (`GarsSampler`) | `optuna (CmaEs)` | `optuna (NSGAII)` | `optuna (NSGAIII)` | `optuna (TPE / MOTPE)` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **10D Rosenbrock** (min, opt `0.0`) | `110.87 ms` (`191.4±80.0`, `cmaes`) | `527.49 ms` (`144.4±82.9`) | `315.59 ms` (`4974.0±3051.8`) | — | `2764.67 ms` (`142.9±123.3`) |
| **Mixed Pressure Vessel** (2 int + 2 float, 3 constr) | `91.53 ms` (`9447.4±2216.4`, `mixed`) | — | `282.56 ms` (`12671.7±2516.7`) | — | `2514.82 ms` (`7969.8±818.0`) |
| **10D ZDT1 2-Obj MOO** (HV `ref=[1.1, 5.0]`) | `164.10 ms` (`3.915±0.222`, `nsga2`) / `161.23 ms` (`3.800±0.284`, `nsga3`) | — | `373.48 ms` (`4.087±0.136`) | `378.36 ms` (`4.021±0.130`) | `9626.55 ms` (`4.074±0.056`) |
