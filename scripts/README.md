# Benchmarks

Run all three benchmark suites (`sum`, `knapsack`, `nqueens`) against `deap`, `pygad`, `pymoo`, and `radiate`:

```bash
uv run --with deap --with pygad --with pymoo --with radiate python scripts/benchmark.py --problem all
```

## Results

Measured with `n_pop=1000, n_gen=32`, 5 runs with warmup:

### 1. Integer Sum (16 ints in `[0, 100)`, theoretical max `1584.0`)

| Solver | Avg (ms) | Min (ms) | Max (ms) | Avg Score |
|---|---:|---:|---:|---:|
| `gars` (`capsule`) | **4.16** | 3.78 | 4.50 | 1584.0 |
| `gars` (`python`) | **16.14** | 16.05 | 16.26 | 1583.2 |
| `radiate` (`0.0.17`) | 33.59 | 33.38 | 33.85 | 1526.0 |
| `gars` (`batch`) | 39.43 | 38.88 | 40.50 | 1583.6 |
| `deap` (`1.4.4`) | 294.54 | 292.82 | 298.02 | 1580.0 |
| `pygad` (`3.9.2`) | 693.19 | 683.56 | 714.13 | 1563.6 |
| `pymoo` (`0.6.2`) | 858.07 | 807.30 | 967.47 | 1584.0 |

### 2. 0/1 Knapsack (50 items, capacity `498`)

| Solver | Avg (ms) | Min (ms) | Max (ms) | Avg Score |
|---|---:|---:|---:|---:|
| `gars` (`capsule`) | **7.91** | 7.75 | 7.99 | 1967.4 |
| `gars` (`batch`) | **98.56** | 98.26 | 98.96 | 1967.6 |
| `radiate` (`0.0.17`) | 154.92 | 154.46 | 155.92 | 1871.8 |
| `gars` (`python`) | 183.42 | 181.18 | 184.79 | 1967.6 |
| `deap` (`1.4.4`) | 534.54 | 529.23 | 543.99 | 1967.4 |
| `pymoo` (`0.6.2`) | 777.78 | 773.86 | 783.13 | 1967.0 |
| `pygad` (`3.9.2`) | 2223.36 | 2179.23 | 2250.31 | 1941.2 |

### 3. N-Queens (`N=16`, `unique=True`, optimal `0.0`)

| Solver | Avg (ms) | Min (ms) | Max (ms) | Avg Score |
|---|---:|---:|---:|---:|
| `gars` (`capsule`) | **11.42** | 11.09 | 11.68 | -1.4 |
| `radiate` (`0.0.17`) | 263.88 | 254.94 | 293.77 | -1.2 |
| `gars` (`batch`) | 280.98 | 270.91 | 308.85 | -2.0 |
| `gars` (`python`) | 338.78 | 329.79 | 346.14 | -2.2 |
| `deap` (`1.4.4`) | 563.74 | 558.36 | 568.24 | -1.4 |
| `pymoo` (`0.6.2`) | 1723.20 | 1693.25 | 1750.24 | -0.6 |
