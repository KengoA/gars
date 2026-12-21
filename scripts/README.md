# Benchmarks

Run the comparison benchmark against `deap`, `pygad`, and `pymoo`:

```bash
uv run --with deap --with pygad --with pymoo python scripts/benchmark.py
```

## Results

Problem: maximize the sum of 16 integers in `[0, 100)` (`n_pop=1000, n_gen=32`, 5 runs with warmup; theoretical max `1584.0`):

| Solver | Avg (ms) | Min (ms) | Max (ms) | Avg Score | Speedup vs DEAP |
|---|---:|---:|---:|---:|---:|
| `gars` (`capsule`) | 3.75 | 3.61 | 3.91 | 1583.6 | ~82x |
| `gars` (`python`) | 16.11 | 15.73 | 17.12 | 1583.6 | ~19x |
| `gars` (`batch`) | 39.17 | 38.98 | 39.46 | 1583.6 | ~7.8x |
| `deap` (`1.4.4`) | 306.82 | 293.74 | 334.78 | 1579.8 | 1.0x |
| `pygad` (`3.9.2`) | 684.98 | 675.11 | 712.10 | 1562.4 | 0.45x |
| `pymoo` (`0.6.2`) | 813.23 | 801.41 | 846.50 | 1584.0 | 0.38x |
