# Benchmarks

Unified benchmark across **14 problems** comparing `gars` against `radiate`, `deap`, `pygad`, and `pymoo` (`n_pop=500, n_gen=32, runs=5` unless noted).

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
| **Integer Sum** (16 ints) | `3.04 ms` (`1580.8`) | `3.21 ms` (`1579.0`) | `16.83 ms` (`1580.8`) | `7.85 ms` (`1579.2`) | `16.43 ms` (`1519.6`) | `222.94 ms` (`1574.4`) | `382.92 ms` (`1561.4`) | `428.85 ms` (`1584.0`) |
| **0/1 Knapsack** (50 items) | `5.63 ms` (`1961.2`) | `6.47 ms` (`1962.4`) | `42.27 ms` (`1965.6`) | `79.57 ms` (`1966.8`) | `77.20 ms` (`1874.0`) | `443.34 ms` (`1967.6`) | `1262.33 ms` (`1932.2`) | `409.19 ms` (`1967.8`) |
| **N-Queens** (N=16) | `3.96 ms` (`0.0`) | `7.64 ms` (`0.0`) | `119.29 ms` (`-0.2`) | `173.42 ms` (`-0.2`) | `150.52 ms` (`-2.2`) | `426.81 ms` (`-1.2`) | — | `883.13 ms` (`-1.0`) |
| **Multi-dim Knapsack** (3 constr) | `10.43 ms` (`1673.6`) | `7.76 ms` (`1675.6`) | `43.03 ms` (`1679.2`) | `154.50 ms` (`1673.2`) | `136.84 ms` (`1554.8`) | `504.89 ms` (`1680.8`) | `1195.56 ms` (`1496.0`) | `409.81 ms` (`1667.8`) |
| **TSP** (20 cities) | `3.50 ms` (`-357.4`) | `4.65 ms` (`-363.1`) | `21.01 ms` (`-356.4`) | `28.56 ms` (`-353.4`) | `37.60 ms` (`-649.3`) | `277.51 ms` (`-494.0`) | — | `743.95 ms` (`-428.1`) |
| **Fantasy NBA Lineup** (8 slots) | `1.91 ms` (`331.3`) | `2.44 ms` (`330.6`) | `19.59 ms` (`330.3`) | `23.41 ms` (`330.7`) | — | `188.06 ms` (`330.7`) | `384.25 ms` (`328.9`) | `453.28 ms` (`330.8`) |

## Continuous, Multi-Objective & Mixed-Variable Problems

| Problem | `gars (expr)` | `gars (batch)` | `radiate` | `deap` | `pygad` | `pymoo` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **10D Rastrigin** (opt `0.0`) | `5.12 ms` (`-0.02`) | `16.46 ms` (`-0.01`) | `30.19 ms` (`-7.0`) | `340.71 ms` (`-0.8`) | `529.65 ms` (`-6.1`) | `414.04 ms` (`-1.2`) |
| **10D Rosenbrock** (opt `0.0`) | `4.68 ms` (`-8.1`) | `17.62 ms` (`-28.3`) | `48.90 ms` (`-252.9`) | `344.26 ms` (`-36.8`) | `557.77 ms` (`-106.8`) | `415.92 ms` (`-14.2`) |
| **10D Unit-Ball Constrained** (opt `3.16`) | `5.72 ms` (`3.15`) | `28.65 ms` (`3.15`) | `20.76 ms` (`2.82`) | `256.90 ms` (`3.11`) | `494.64 ms` (`2.82`) | `461.88 ms` (`3.12`) |
| **Tension/Compression Spring** (4 constr) | `4.06 ms` (`-0.015`) | `19.39 ms` (`-0.014`) | `280.14 ms` (`-0.026`) | — | `911.26 ms` (`-0.015`) | `456.86 ms` (`-0.013`) |
| **10D ZDT1 NSGA-II** (Hypervolume `ref=[1.1, 1.1]`) | `12.05 ms` (`0.874±0.000`) | `23.66 ms` (`0.875±0.000`) | `75.84 ms` (`0.430±0.068`) | `7997.28 ms` (`0.845±0.003`) | — | `401.05 ms` (`0.854±0.003`) |
| **10D ZDT1 MOEA/D** (Hypervolume `ref=[1.1, 1.1]`) | `16.53 ms` (`0.864±0.002`) | — | — | — | — | `5783.74 ms` (`0.873±0.000`) |
| **4-Obj DTLZ2 NSGA-III** (`n_pop=200`, HV `ref=1.2`) | `24.72 ms` (`1.621±0.005`) | `29.99 ms` (`1.618±0.006`) | — | — | — | `280.88 ms` (`1.576±0.003`) |
| **Mixed-Variable Constrained** | `2.32 ms` (`27.5`) | `12.85 ms` (`27.5`) | — | — | `397.91 ms` (`27.5`) | `7054.54 ms` (`27.5`) |
| **Pressure Vessel** (Mixed 4D, 3 constr) | `4.25 ms` (`-6480.3`) | `20.42 ms` (`-6630.1`) | — | — | `538.48 ms` (`-7150.0`) | `6162.57 ms` (`-6626.3`) |

### Continuous Solvers (`ga`, `pso`, `cmaes` on `expr`)

Fixing `n_pop=500, n_gen=32` measures per-generation throughput; sequential adaptation methods (`PSO` velocity updates and `CMA-ES` rank-one covariance updates with $c_1 \approx 2 / (d^2 + \mu_{\text{eff}})$) require smaller populations and more generations, as shown in the fixed-budget table below.

| Problem (`n_pop=500, n_gen=32`) | `gars (ga)` | `gars (pso)` | `gars (cmaes)` |
| --- | ---: | ---: | ---: |
| **10D Rastrigin** (opt `0.0`) | `5.12 ms` (`-0.02`) | `3.30 ms` (`-25.9`) | `11.72 ms` (`-11.6`) |
| **10D Rosenbrock** (opt `0.0`) | `4.68 ms` (`-8.1`) | `2.86 ms` (`-12.8`) | `11.92 ms` (`-6.0`) |

### Fixed Evaluation Budget (`max_evals=16,000`, `minimize=True`, opt `0.0`, `runs=5`)

| Problem | `gars (ga)` | `gars (pso)` | `gars (lbest-pso)` | `gars (ipop-cmaes)` | `pymoo (ga)` | `pymoo (cmaes)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **10D Rastrigin** | `5.66 ms` (`0.007±0.005`) | `2.77 ms` (`5.373±3.245`) | `3.34 ms` (`7.861±2.236`) | `19.98 ms` (`11.9±11.0`) | `581.70 ms` (`0.013±0.005`) | `993.22 ms` (`3.184±1.160`) |
| **10D Rosenbrock** | `5.28 ms` (`3.936±2.514`) | `1.82 ms` (`63.6±120.3`) | `2.08 ms` (`3.439±2.509`) | `23.25 ms` (`0.000±0.000`) | `578.58 ms` (`16.8±18.4`) | `1098.50 ms` (`0.000±0.000`) |
