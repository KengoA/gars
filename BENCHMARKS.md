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
| **Integer Sum** (16 ints) | `4.67 ms` (`1579.4`) | `3.04 ms` (`1582.2`) | `19.36 ms` (`1580.0`) | `8.52 ms` (`1581.2`) | `16.18 ms` (`1517.4`) | `144.36 ms` (`1574.0`) | `339.98 ms` (`1562.0`) | `402.99 ms` (`1583.8`) |
| **0/1 Knapsack** (50 items) | `7.00 ms` (`1963.4`) | `6.64 ms` (`1962.0`) | `48.52 ms` (`1960.6`) | `89.66 ms` (`1964.4`) | `76.41 ms` (`1870.2`) | `260.07 ms` (`1966.4`) | `1099.67 ms` (`1933.6`) | `388.26 ms` (`1965.2`) |
| **N-Queens** (N=16) | `10.00 ms` (`0.0`) | `22.00 ms` (`-0.2`) | `131.68 ms` (`-0.2`) | `161.65 ms` (`0.0`) | `128.17 ms` (`-2.0`) | `277.88 ms` (`-0.8`) | — | `835.66 ms` (`-0.4`) |
| **Multi-dim Knapsack** (3 constr) | `8.41 ms` (`1681.2`) | `12.42 ms` (`1676.4`) | `49.24 ms` (`1671.0`) | `172.79 ms` (`1683.6`) | `136.05 ms` (`1550.0`) | `319.48 ms` (`1675.4`) | `1086.17 ms` (`1475.2`) | `389.20 ms` (`1671.6`) |
| **TSP** (20 cities) | `12.02 ms` (`-356.2`) | `11.11 ms` (`-353.4`) | `29.58 ms` (`-361.8`) | `39.13 ms` (`-360.1`) | `38.03 ms` (`-624.0`) | `175.78 ms` (`-492.0`) | — | `708.92 ms` (`-409.9`) |
| **Fantasy NBA Lineup** (8 slots) | `5.48 ms` (`330.5`) | `3.74 ms` (`329.9`) | `22.35 ms` (`329.9`) | `27.13 ms` (`330.6`) | — | `136.96 ms` (`329.9`) | `358.93 ms` (`328.5`) | `434.89 ms` (`330.8`) |

## Continuous, Multi-Objective & Mixed-Variable Problems

| Problem | `gars (expr)` | `gars (batch)` | `radiate` | `deap` | `pygad` | `pymoo` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **10D Rastrigin** (opt `0.0`) | `18.14 ms` (`-0.07`) | `18.62 ms` (`-0.09`) | `31.96 ms` (`-7.5`) | `268.77 ms` (`-1.1`) | `503.02 ms` (`-5.9`) | `393.77 ms` (`-1.8`) |
| **10D Rosenbrock** (opt `0.0`) | `27.76 ms` (`-8.3`) | `19.05 ms` (`-5.7`) | `51.71 ms` (`-373.5`) | `292.50 ms` (`-25.3`) | `525.02 ms` (`-82.6`) | `395.29 ms` (`-20.5`) |
| **10D Unit-Ball Constrained** (opt `3.16`) | `10.27 ms` (`3.15`) | `33.72 ms` (`3.15`) | `20.39 ms` (`2.75`) | `198.96 ms` (`3.11`) | `461.23 ms` (`2.81`) | `440.08 ms` (`3.12`) |
| **Tension/Compression Spring** (4 constr) | `13.01 ms` (`-0.014`) | `23.59 ms` (`-0.013`) | `264.70 ms` (`-0.024`) | — | `863.37 ms` (`-0.015`) | `437.24 ms` (`-0.013`) |
| **10D ZDT1 NSGA-II** (Hypervolume `ref=[1.1, 1.1]`) | `16.38 ms` (`0.874±0.001`) | `39.68 ms` (`0.875±0.000`) | `75.45 ms` (`0.403±0.056`) | `6487.74 ms` (`0.843±0.005`) | — | `381.02 ms` (`0.853±0.005`) |
| **10D ZDT1 MOEA/D** (Hypervolume `ref=[1.1, 1.1]`) | `18.05 ms` (`0.865±0.001`) | — | — | — | — | `5601.36 ms` (`0.872±0.001`) |
| **4-Obj DTLZ2 NSGA-III** (`n_pop=200`, HV `ref=1.2`) | `68.20 ms` (`1.623±0.006`) | `66.76 ms` (`1.623±0.002`) | — | — | — | `280.00 ms` (`1.578±0.005`) |
| **Mixed-Variable Constrained** | `4.68 ms` (`27.5`) | `14.54 ms` (`27.5`) | — | — | `374.97 ms` (`27.4`) | `6471.76 ms` (`27.5`) |
| **Pressure Vessel** (Mixed 4D, 3 constr) | `10.07 ms` (`-6617.9`) | `26.44 ms` (`-6490.8`) | — | — | `517.58 ms` (`-7104.2`) | `5858.85 ms` (`-6530.0`) |

### Continuous Solvers (`ga`, `pso`, `cmaes` on `expr`)

Fixing `n_pop=500, n_gen=32` measures per-generation throughput; sequential adaptation methods (`PSO` velocity updates and `CMA-ES` rank-one covariance updates with $c_1 \approx 2 / (d^2 + \mu_{\text{eff}})$) require smaller populations and more generations, as shown in the fixed-budget table below.

| Problem (`n_pop=500, n_gen=32`) | `gars (ga)` | `gars (pso)` | `gars (cmaes)` |
| --- | ---: | ---: | ---: |
| **10D Rastrigin** (opt `0.0`) | `18.14 ms` (`-0.07`) | `15.53 ms` (`-28.2`) | `23.88 ms` (`-10.0`) |
| **10D Rosenbrock** (opt `0.0`) | `27.76 ms` (`-8.3`) | `29.66 ms` (`-30.1`) | `42.78 ms` (`-6.1`) |

### Fixed Evaluation Budget (`max_evals=16,000`, `minimize=True`, opt `0.0`, `runs=5`)

| Problem | `gars (ga)` | `gars (pso)` | `gars (lbest-pso)` | `gars (ipop-cmaes)` | `pymoo (ga)` | `pymoo (cmaes)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **10D Rastrigin** | `15.45 ms` (`0.007±0.003`) | `13.81 ms` (`6.169±0.745`) | `14.70 ms` (`7.720±3.496`) | `31.85 ms` (`4.378±4.776`) | `560.70 ms` (`0.013±0.013`) | `945.85 ms` (`3.197±1.710`) |
| **10D Rosenbrock** | `23.20 ms` (`11.9±8.0`) | `21.86 ms` (`3.441±0.307`) | `22.02 ms` (`3.016±2.305`) | `46.01 ms` (`0.000±0.000`) | `565.74 ms` (`16.0±17.8`) | `1068.60 ms` (`0.000±0.000`) |
