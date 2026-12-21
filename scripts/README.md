# Benchmarks

Run the comparison benchmark against `deap`, `pygad`, `pymoo`, and `radiate`:

```bash
uv run --with deap --with pygad --with pymoo --with radiate python scripts/benchmark.py
```

## Results

Problem: maximize the sum of 16 integers in `[0, 100)` (`n_pop=1000, n_gen=32`, 5 runs with warmup; theoretical max `1584.0`):

| Solver | Avg (ms) | Min (ms) | Max (ms) | Avg Score | Speedup vs DEAP |
|---|---:|---:|---:|---:|---:|
| `gars` (`capsule`) | 3.70 | 3.35 | 3.96 | 1583.4 | ~82x |
| `gars` (`python`) | 16.11 | 15.77 | 17.08 | 1583.6 | ~19x |
| `radiate` (`0.0.17`) | 32.33 | 31.95 | 32.73 | 1525.6 | ~9.4x |
| `gars` (`batch`) | 38.67 | 38.57 | 38.73 | 1583.6 | ~7.8x |
| `deap` (`1.4.4`) | 302.78 | 292.62 | 327.60 | 1580.6 | 1.0x |
| `pygad` (`3.9.2`) | 680.80 | 677.40 | 685.58 | 1562.2 | 0.44x |
| `pymoo` (`0.6.2`) | 819.65 | 810.53 | 842.04 | 1584.0 | 0.37x |
