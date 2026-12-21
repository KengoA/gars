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
| `gars` (`capsule`) | **4.27** | 4.02 | 4.80 | 1583.6 |
| `gars` (`python`) | **16.32** | 16.22 | 16.45 | 1583.2 |
| `radiate` (`0.0.17`) | 31.91 | 31.66 | 32.14 | 1536.4 |
| `gars` (`batch`) | 39.56 | 39.16 | 40.61 | 1583.2 |
| `deap` (`1.4.4`) | 293.34 | 292.72 | 295.19 | 1581.8 |
| `pygad` (`3.9.2`) | 683.37 | 680.90 | 685.21 | 1564.0 |
| `pymoo` (`0.6.2`) | 807.74 | 803.54 | 816.31 | 1584.0 |

### 2. 0/1 Knapsack (50 items, capacity `498`)

| Solver | Avg (ms) | Min (ms) | Max (ms) | Avg Score |
|---|---:|---:|---:|---:|
| `gars` (`batch`) | **99.36** | 98.95 | 100.10 | 1966.0 |
| `radiate` (`0.0.17`) | 163.19 | 152.78 | 192.73 | 1893.4 |
| `gars` (`python`) | 181.06 | 180.15 | 182.08 | 1966.2 |
| `deap` (`1.4.4`) | 531.62 | 526.48 | 535.04 | 1967.6 |
| `pymoo` (`0.6.2`) | 800.79 | 788.20 | 809.19 | 1968.0 |
| `pygad` (`3.9.2`) | 2241.69 | 2229.68 | 2261.16 | 1940.2 |

### 3. N-Queens (`N=16`, `unique=True`, optimal `0.0`)

| Solver | Avg (ms) | Min (ms) | Max (ms) | Avg Score |
|---|---:|---:|---:|---:|
| `radiate` (`0.0.17`) | **255.07** | 254.66 | 255.53 | -1.6 |
| `gars` (`batch`) | 268.76 | 266.40 | 273.20 | -2.2 |
| `gars` (`python`) | 382.05 | 342.27 | 533.30 | -2.4 |
| `deap` (`1.4.4`) | 561.71 | 559.43 | 564.04 | -1.4 |
| `pymoo` (`0.6.2`) | 1706.20 | 1681.80 | 1764.48 | -0.4 |
