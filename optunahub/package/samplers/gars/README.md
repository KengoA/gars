---
author: Kengo Arao
title: GARS Evolutionary and Swarm Sampler
description: Rust-accelerated CMA-ES, SEP-CMA-ES, PSO, GA, NSGA-II, NSGA-III, and MOEA/D sampler for discrete, continuous, mixed, constrained, and multi-objective optimization.
tags: [sampler, Evolutionary algorithms, CMA-ES, Multi-objective optimization, Mixed-variable optimization]
optuna_versions: [4.0.0, 5.0.0]
license: MIT License
---

## Abstract

`samplers/gars` provides `GarsSampler`, an Optuna sampler backed by the Rust optimization runtime [`gars`](https://github.com/KengoA/gars). It automatically dispatches across compiled Rust ask-tell engines based on your study's parameter distributions and objective directions:

- **Continuous single-objective**: IPOP `cmaes` (default), diagonal `sep-cmaes`, `pso` (`gbest` or `lbest` ring topology), and real-coded `ga` (SBX / BLX-alpha crossover, Gaussian / polynomial mutation).
- **Discrete and categorical**: slot-constrained integer genetic algorithm with tournament or roulette selection.
- **Mixed-variable spaces**: native joint `MixedAskTell` evolution across categorical, integer, log-scale, stepped, and continuous parameters without one-hot encoding overhead.
- **Multi-objective optimization**: `nsga2` (default), reference-point `nsga3`, and decomposition-based `moead` across discrete, continuous, and mixed search spaces.
- **Constrained optimization**: feasibility-first (Deb's rule) constraint handling via `constraints_func` or trial constraint attributes (`<= 0` feasible).

## Class or Function Names

- `GarsSampler`

## APIs

- `GarsSampler(*, search_space=None, n_pop=24, n_breed=None, n_mutate=None, algorithm="cmaes", moo_algorithm="nsga2", n_partitions=12, crossover=None, mutation="gaussian", mutation_sigma=0.2, pso_topology="gbest", seed=None, constraints_func=None, eliminate_duplicates=False)`
  - `search_space`: Optional dictionary mapping parameter names to Optuna distributions. When omitted, the fixed intersection search space is inferred incrementally in `O(1)` per trial.
  - `n_pop`: Population / batch size per generation (`>= 2`, default `24`). For 10D CMA-ES with modest trial budgets (`200-500` trials), `n_pop=10` to `16` allows more covariance adaptation steps.
  - `algorithm`: Single-objective continuous engine: `"cmaes"`, `"sep-cmaes"`, `"pso"`, or `"ga"`.
  - `moo_algorithm`: Multi-objective engine when optimizing 2+ directions: `"nsga2"`, `"nsga3"`, or `"moead"`.
  - `n_partitions`: Das-Dennis reference-direction partitions for `"nsga3"`.
  - `crossover`: Crossover operator (`"sbx"`, `"blx_alpha"`, `"uniform"`, `"one_point"`, `"two_point"`).
  - `mutation`: Continuous mutation operator (`"gaussian"` or `"polynomial"`).
  - `mutation_sigma`: Normalized step-size / initial CMA-ES sigma on `[0, 1]^d` (default `0.2`).
  - `pso_topology`: Particle Swarm neighborhood topology (`"gbest"` or `"lbest"`).
  - `seed`: Optional integer RNG seed for deterministic reproducibility.
  - `constraints_func`: Optional callable `trial -> Sequence[float]` where values `<= 0.0` indicate feasibility.
  - `eliminate_duplicates`: Resample duplicate offspring within each generation when `True`.

## Installation

```bash
pip install "gars>=0.12.0" optuna optunahub
```

Once published on OptunaHub, dependencies can also be installed from the registry URL:

```bash
pip install -r https://hub.optuna.org/samplers/gars/requirements.txt
```

## Example

```python
import optuna
import optunahub


def objective(trial: optuna.Trial) -> float:
    xs = [trial.suggest_float(f"x{i}", -5.0, 10.0) for i in range(6)]
    return sum(
        100.0 * (xs[i + 1] - xs[i] ** 2) ** 2 + (1.0 - xs[i]) ** 2 for i in range(5)
    )


mod = optunahub.load_module(package="samplers/gars")
sampler = mod.GarsSampler(algorithm="cmaes", n_pop=10, mutation_sigma=0.2, seed=42)
study = optuna.create_study(direction="minimize", sampler=sampler)
study.optimize(objective, n_trials=200)
print(study.best_value, study.best_params)
```

## Others

### Reference

- Repository: [https://github.com/KengoA/gars](https://github.com/KengoA/gars)
- PyPI package: [https://pypi.org/project/gars/](https://pypi.org/project/gars/)
