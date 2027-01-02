# gars

Fast generic evolutionary optimization in Python with a zero-dependency Rust (`PyO3` / `Rayon`) backend.

## Install

```bash
pip install gars
```

With optional SciPy integration:

```bash
pip install "gars[scipy]"
```

Requires Python `>= 3.11`. Prebuilt wheels are published on PyPI for Linux `x86_64`, macOS `arm64`, and Windows `amd64`.

## Quick Start

```python3
from gars import ContinuousConfig, ContinuousGA, uniform_bounds

def sphere(x: list[float]) -> float:
    return sum(v * v for v in x)

solver = ContinuousGA(
    uniform_bounds(10, -5.0, 5.0),
    ContinuousConfig(algorithm="cmaes", minimize=True, seed=42),
)
result = solver.fit(sphere)
print(result.best_score, result.best_individual[:3])
```

## Explore

- **[Why `gars`](why-gars.md)** — Strengths, trade-offs, and when to reach for another tool.
- **[Solvers & Algorithms Tutorial](solvers.md)** — `DiscreteGA`, `ContinuousGA`, `MixedGA`, CMA-ES, PSO, NSGA-II/III, and MOEA/D.
- **[Benchmarks](benchmarks.md)** — Methodology, reproduction steps, and link to the full tables.
- **[Reference Guide](reference.md)** — Configuration, constraints, expression IR, sessions, and ask-tell interfaces.
- **[API Reference](api-reference/index.md)** — Auto-generated documentation for `gars` modules.
