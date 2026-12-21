# Benchmarks

Unified benchmark across **14 problems** comparing `gars` against `radiate`, `deap`, `pygad`, and `pymoo` (`n_pop=500, n_gen=32, runs=3` unless noted).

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
| **Integer Sum** (16 ints) | `3.73 ms` (`1580.7`) | `2.94 ms` (`1579.0`) | `20.19 ms` (`1579.3`) | `8.76 ms` (`1578.3`) | `15.86 ms` (`1520.7`) | `143.19 ms` (`1570.0`) | `337.56 ms` (`1562.3`) | `399.01 ms` (`1584.0`) |
| **0/1 Knapsack** (50 items) | `7.61 ms` (`1964.7`) | `7.13 ms` (`1964.7`) | `50.91 ms` (`1960.0`) | `93.00 ms` (`1963.3`) | `76.06 ms` (`1872.0`) | `259.47 ms` (`1964.0`) | `1095.97 ms` (`1935.7`) | `386.72 ms` (`1966.3`) |
| **N-Queens** (N=16) | `9.66 ms` (`-0.3`) | `89.31 ms` (`0.0`) | `141.36 ms` (`-0.3`) | `169.72 ms` (`-0.7`) | `128.11 ms` (`-1.7`) | `278.79 ms` (`-1.0`) | — | `840.17 ms` (`-0.7`) |
| **Multi-dim Knapsack** (3 constr) | `9.44 ms` (`1677.3`) | `12.83 ms` (`1679.7`) | `51.94 ms` (`1681.7`) | `181.60 ms` (`1674.0`) | `136.33 ms` (`1547.0`) | `320.39 ms` (`1667.7`) | `1077.03 ms` (`1487.0`) | `386.24 ms` (`1674.3`) |
| **TSP** (20 cities) | `13.07 ms` (`-353.4`) | `11.35 ms` (`-357.8`) | `31.39 ms` (`-365.4`) | `41.44 ms` (`-361.6`) | `38.12 ms` (`-651.4`) | `175.56 ms` (`-489.7`) | — | `706.56 ms` (`-413.4`) |
| **Fantasy NBA Lineup** (8 slots) | `5.49 ms` (`329.8`) | `3.40 ms` (`329.1`) | `23.63 ms` (`331.4`) | `28.64 ms` (`329.4`) | — | `137.02 ms` (`328.7`) | `356.96 ms` (`330.3`) | `426.57 ms` (`330.1`) |

## Continuous, Multi-Objective & Mixed-Variable Problems

| Problem | `gars (expr)` | `gars (batch)` | `radiate` | `deap` | `pygad` | `pymoo` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **10D Rastrigin** (opt `0.0`) | `30.43 ms` (`-0.0`) | `19.71 ms` (`-0.0`) | `32.51 ms` (`-7.6`) | `268.27 ms` (`-0.7`) | `495.40 ms` (`-6.7`) | `394.19 ms` (`-1.5`) |
| **10D Rosenbrock** (opt `0.0`) | `44.87 ms` (`-32.4`) | `19.06 ms` (`-22.3`) | `51.60 ms` (`-262.9`) | `277.18 ms` (`-71.4`) | `513.41 ms` (`-109.8`) | `394.02 ms` (`-19.6`) |
| **10D Unit-Ball Constrained** (opt `3.16`) | `18.35 ms` (`3.1`) | `38.97 ms` (`3.2`) | `26.33 ms` (`2.8`) | `197.66 ms` (`3.1`) | `457.08 ms` (`2.9`) | `436.60 ms` (`3.1`) |
| **Tension/Compression Spring** (4 constr) | `17.16 ms` (`-0.013`) | `25.04 ms` (`-0.013`) | `265.81 ms` (`-0.024`) | — | `847.63 ms` (`-0.015`) | `435.80 ms` (`-0.013`) |
| **10D ZDT1 NSGA-II** (Hypervolume `ref=[1.1, 1.1]`) | `166.22 ms` (`0.874±0.000`) | `189.43 ms` (`0.874±0.000`) | `74.87 ms` (`0.404±0.125`) | `6483.39 ms` (`0.845±0.007`) | — | `384.74 ms` (`0.854±0.004`) |
| **10D ZDT1 MOEA/D** (Hypervolume `ref=[1.1, 1.1]`) | `18.48 ms` (`0.865±0.001`) | — | — | — | — | `5621.01 ms` (`0.872±0.002`) |
| **4-Obj DTLZ2 NSGA-III** (`n_pop=200`, HV `ref=1.2`) | `106.01 ms` (`1.616`) | `94.63 ms` (`1.617`) | — | — | — | `269.86 ms` (`1.579`) |
| **Mixed-Variable Constrained** | `4.64 ms` (`27.5`) | `15.07 ms` (`27.5`) | — | — | `371.26 ms` (`27.4`) | `6228.39 ms` (`27.5`) |
| **Pressure Vessel** (Mixed 4D, 3 constr) | `13.53 ms` (`-6337.9`) | `27.56 ms` (`-6773.5`) | — | — | `517.18 ms` (`-6921.6`) | `5653.69 ms` (`-6580.0`) |

### Continuous Solvers (`ga`, `pso`, `cmaes` on `expr`)

| Problem (`n_pop=500, n_gen=32`) | `gars (ga)` | `gars (pso)` | `gars (cmaes)` |
| --- | ---: | ---: | ---: |
| **10D Rastrigin** (opt `0.0`) | `30.43 ms` (`-0.0`) | `25.86 ms` (`-23.5`) | `34.01 ms` (`-4.7`) |
| **10D Rosenbrock** (opt `0.0`) | `44.87 ms` (`-32.4`) | `36.95 ms` (`-25.5`) | `44.03 ms` (`-5.8`) |

### Fixed Evaluation Budget (`max_evals=16,000`, `minimize=True`, opt `0.0`, `runs=5`)

| Problem | `gars (ga)` | `gars (pso)` | `gars (lbest-pso)` | `gars (ipop-cmaes)` | `pymoo (ga)` | `pymoo (cmaes)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **10D Rastrigin** | `24.91 ms` (`0.017±0.007`) | `33.03 ms` (`6.169±1.712`) | `29.36 ms` (`6.656±2.190`) | `49.20 ms` (`3.782±0.975`) | `573.03 ms` (`0.012±0.002`) | `931.94 ms` (`3.782±1.710`) |
| **10D Rosenbrock** | `36.32 ms` (`4.730±2.275`) | `34.58 ms` (`1.786±1.572`) | `35.03 ms` (`2.558±2.794`) | `59.04 ms` (`0.000±0.000`) | `552.91 ms` (`3.200±2.899`) | `1073.37 ms` (`0.000±0.000`) |
