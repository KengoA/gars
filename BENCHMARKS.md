# Benchmarks

Unified benchmark across **14 problems** comparing `gars` against `radiate`, `deap`, `pygad`, and `pymoo` (`n_pop=500, n_gen=32, runs=3` unless noted).

Reproduce any suite locally:

```bash
uv run --no-sync --with deap --with pymoo --with radiate --with pygad python scripts/benchmark.py --problem all --n-pop 500 --n-gen 32 --runs 3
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
| **10D Rastrigin** (opt `0.0`) | `30.21 ms` (`-0.0`) | `19.58 ms` (`-0.0`) | `32.20 ms` (`-8.3`) | `269.55 ms` (`-1.1`) | `491.64 ms` (`-4.6`) | `394.50 ms` (`-1.1`) |
| **10D Rosenbrock** (opt `0.0`) | `44.56 ms` (`-9.5`) | `18.64 ms` (`-17.0`) | `51.18 ms` (`-346.4`) | `280.19 ms` (`-45.3`) | `510.84 ms` (`-113.4`) | `399.47 ms` (`-23.0`) |
| **10D Unit-Ball Constrained** (opt `3.16`) | `18.35 ms` (`3.1`) | `38.97 ms` (`3.2`) | `26.33 ms` (`2.8`) | `197.66 ms` (`3.1`) | `457.08 ms` (`2.9`) | `436.60 ms` (`3.1`) |
| **Tension/Compression Spring** (4 constr) | `17.50 ms` (`-0.0`) | `24.77 ms` (`-0.0`) | `267.82 ms` (`-0.0`) | — | `851.38 ms` (`-0.0`) | `434.25 ms` (`-0.0`) |
| **10D ZDT1 NSGA-II** (front size) | `154.17 ms` (`500.0`) | `176.19 ms` (`465.7`) | `74.56 ms` (`11.3`) | `6510.21 ms` (`200.7`) | — | `386.14 ms` (`210.0`) |
| **4-Obj DTLZ2 NSGA-III** (`n_pop=200`, front size) | `81.05 ms` (`200.0`) | `68.65 ms` (`200.0`) | — | — | — | `272.44 ms` (`84.0`) |
| **Mixed-Variable Constrained** | `4.64 ms` (`27.5`) | `15.07 ms` (`27.5`) | — | — | `371.26 ms` (`27.4`) | `6228.39 ms` (`27.5`) |
| **Pressure Vessel** (Mixed 4D, 3 constr) | `13.53 ms` (`-6337.9`) | `27.56 ms` (`-6773.5`) | — | — | `517.18 ms` (`-6921.6`) | `5653.69 ms` (`-6580.0`) |
