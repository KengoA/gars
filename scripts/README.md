# Benchmarks

Run all eight benchmark suites (`sum`, `knapsack`, `nqueens`, `mkp`, `tsp`, `fantasy`, `rastrigin`, `zdt1`) against `deap`, `pygad`, `pymoo`, and `radiate`:

```bash
uv run maturin develop --release -m scripts/bench_capsules/Cargo.toml
uv run --with deap --with pygad --with pymoo --with radiate python scripts/benchmark.py --problem all
```

## Solver Configurations

All solvers run with `n_pop=1000`, `n_gen=32`, and 5 timed runs after 1 warmup run (`n_pop=20, n_gen=2`):

| Solver | Selection | Crossover | Mutation | Notes |
|---|---|---|---|---|
| `gars` | Elitism (`GAConfig` default) | Uniform / Order (`unique=True`) | Swap (`max_swaps=2`, 2-position swap for `unique=True`) | `n_breed=500`, `n_mutate=500`, `n_compound=1`, `unique=True` for N-Queens & TSP |
| `radiate` | Default (`Engine.int` / `Engine.permutation`) | Default | Default | `.size(1000).limit(Limit.generations(32))` |
| `deap` | `selTournament(tournsize=3)` | `cxUniform` (`0.7`) / `cxPartialyMatched` (perm) | `mutUniformInt` / `mutFlipBit` / `mutShuffleIndexes` (`0.3`) | Standard generational loop |
| `pygad` | Default steady-state | Default | Replacement / `[0, 1]` space | `num_parents_mating=250` (Sum / Knapsack) or `500` (MKP); skipped on permutation problems |
| `pymoo` | Default (`GA`) | `UniformCrossover` / `OrderCrossover` (perm) | `PolynomialMutation` + `RoundingRepair` / `BitflipMutation` / `InversionMutation` | `eliminate_duplicates=False`, vectorized `_evaluate` |

## Results

Measured with `n_pop=1000, n_gen=32`, 5 runs with warmup:

### 1. Integer Sum (16 ints in `[0, 100)`, theoretical max `1584.0`)

| Solver | Avg (ms) | Min (ms) | Max (ms) | Avg Score |
|---|---:|---:|---:|---:|
| `gars` (`expr`) | **2.28** | 2.14 | 2.51 | 1583.2 |
| `gars` (`capsule`) | **3.98** | 3.69 | 4.10 | 1583.2 |
| `gars` (`python`) | **16.05** | 15.95 | 16.14 | 1583.4 |
| `radiate` (`0.0.17`) | 32.51 | 32.27 | 32.75 | 1527.6 |
| `gars` (`batch`) | 39.50 | 39.11 | 40.68 | 1583.8 |
| `deap` (`1.4.4`) | 295.78 | 294.26 | 297.18 | 1579.4 |
| `pygad` (`3.9.2`) | 685.09 | 682.57 | 689.57 | 1565.6 |
| `pymoo` (`0.6.2`) | 805.23 | 803.38 | 808.15 | 1584.0 |

### 2. 0/1 Knapsack (50 items, capacity `498`)

| Solver | Avg (ms) | Min (ms) | Max (ms) | Avg Score |
|---|---:|---:|---:|---:|
| `gars` (`capsule`) | **7.88** | 7.43 | 8.38 | 1965.6 |
| `gars` (`expr`) | **11.27** | 11.06 | 11.53 | 1967.2 |
| `gars` (`batch`) | **99.10** | 98.40 | 99.94 | 1967.6 |
| `radiate` (`0.0.17`) | 154.46 | 152.66 | 158.58 | 1891.0 |
| `gars` (`python`) | 182.68 | 179.43 | 187.20 | 1968.0 |
| `deap` (`1.4.4`) | 534.98 | 528.97 | 539.55 | 1967.6 |
| `pymoo` (`0.6.2`) | 801.36 | 782.31 | 840.16 | 1967.6 |
| `pygad` (`3.9.2`) | 2253.81 | 2231.19 | 2275.52 | 1937.4 |

### 3. N-Queens (`N=16`, `unique=True`, optimal `0.0`)

| Solver | Avg (ms) | Min (ms) | Max (ms) | Avg Score |
|---|---:|---:|---:|---:|
| `gars` (`capsule`) | **16.38** | 16.20 | 16.50 | **0.0** |
| `gars` (`expr`) | **181.52** | 181.26 | 181.91 | **0.0** |
| `radiate` (`0.0.17`) | 257.35 | 255.41 | 260.14 | -1.6 |
| `gars` (`batch`) | 281.43 | 279.29 | 283.08 | **0.0** |
| `gars` (`python`) | 346.75 | 336.58 | 352.30 | **0.0** |
| `deap` (`1.4.4`) | 571.12 | 558.67 | 586.76 | -0.8 |
| `pymoo` (`0.6.2`) | 1710.06 | 1687.08 | 1748.28 | -0.4 |

### 4. Multi-dimensional Knapsack (50 items, 3 constraints)

| Solver | Avg (ms) | Min (ms) | Max (ms) | Avg Score |
|---|---:|---:|---:|---:|
| `gars` (`capsule`) | **10.01** | 9.48 | 11.01 | 1690.6 |
| `gars` (`expr`) | **25.04** | 24.90 | 25.16 | 1685.0 |
| `gars` (`batch`) | **100.80** | 99.88 | 102.63 | 1688.4 |
| `radiate` (`0.0.17`) | 276.25 | 274.50 | 278.31 | 1565.8 |
| `gars` (`python`) | 362.40 | 358.02 | 365.31 | 1687.2 |
| `deap` (`1.4.4`) | 666.48 | 645.74 | 699.27 | 1672.8 |
| `pymoo` (`0.6.2`) | 825.21 | 789.38 | 942.50 | 1687.2 |
| `pygad` (`3.9.2`) | 2218.45 | 2197.49 | 2269.85 | 1529.2 |

### 5. Traveling Salesman (`N=20` cities, `unique=True`)

| Solver | Avg (ms) | Min (ms) | Max (ms) | Avg Score |
|---|---:|---:|---:|---:|
| `gars` (`capsule`) | **22.95** | 22.73 | 23.07 | **-353.4** |
| `gars` (`batch`) | **63.04** | 62.61 | 63.72 | **-353.4** |
| `radiate` (`0.0.17`) | 76.76 | 76.31 | 77.56 | -613.4 |
| `gars` (`python`) | 83.51 | 82.83 | 83.80 | **-353.4** |
| `deap` (`1.4.4`) | 362.07 | 359.92 | 365.57 | -510.1 |
| `pymoo` (`0.6.2`) | 1515.00 | 1422.30 | 1635.45 | -401.9 |

### 6. Fantasy NBA Lineup (60 players, 8 heterogeneous slots, `unique=True`, `$50,000` cap)

| Solver | Avg (ms) | Min (ms) | Max (ms) | Avg Score |
|---|---:|---:|---:|---:|
| `gars` (`capsule`) | **9.14** | 8.58 | 11.07 | **331.4** |
| `gars` (`batch`) | **47.03** | 46.43 | 48.81 | 331.0 |
| `gars` (`python`) | **58.07** | 56.75 | 60.16 | 330.4 |
| `deap` (`1.4.4`) | 281.82 | 278.93 | 283.38 | 331.1 |
| `pygad` (`3.9.2`) | 730.52 | 719.28 | 762.73 | 329.5 |
| `pymoo` (`0.6.2`) | 945.16 | 872.82 | 1094.33 | 331.2 |

### 7. 10D Rastrigin (continuous, optimal `0.0`, 3 runs)

| Solver | Avg (ms) | Min (ms) | Max (ms) | Avg Score |
|---|---:|---:|---:|---:|
| `gars` (`batch`) | **38.72** | 38.32 | 39.03 | **-0.0** |
| `deap` (`1.4.4`) | 542.56 | 540.37 | 544.40 | -0.4 |
| `pymoo` (`0.6.2`) | 794.30 | 782.28 | 808.00 | -1.0 |

### 8. 10D ZDT1 NSGA-II (multi-objective, Avg Score = Pareto Front Size, 3 runs)

| Solver | Avg (ms) | Min (ms) | Max (ms) | Avg Score |
|---|---:|---:|---:|---:|
| `gars` (`batch`) | **716.01** | 601.87 | 859.43 | **998.7** |
| `pymoo` (`0.6.2`) | 770.97 | 766.86 | 777.88 | 292.0 |
| `deap` (`1.4.4`) | 26262.52 | 25741.86 | 27023.62 | 264.0 |
