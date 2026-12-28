# Examples

Run any example from the repository root with:

```bash
uv run python examples/<name>.py
```

| Example | Solver | Features Demonstrated |
| --- | --- | --- |
| [integer_sum.py](integer_sum.py) | `DiscreteGA` | Basic discrete optimization with `fitness` callback |
| [knapsack.py](knapsack.py) | `DiscreteGA` | 0/1 Knapsack using `genes.dot_nz()` + `when().then().otherwise()` |
| [multidim_knapsack.py](multidim_knapsack.py) | `DiscreteGA` | Multi-constraint discrete optimization via `fitness_expr` |
| [nqueens.py](nqueens.py) | `DiscreteGA` | Permutation (`unique=True`) + `pair.pairwise_sum()` |
| [tsp.py](tsp.py) | `DiscreteGA` | 2D distance matrix tour via `genes.tour_lookup()` |
| [fantasy_lineup.py](fantasy_lineup.py) | `DiscreteGA` | Heterogeneous `slots`, `count_distinct()`, `group_count_max()`, `Expr.eval_batch()`, `top_n(by_set=True)` |
| [continuous_rastrigin.py](continuous_rastrigin.py) | `ContinuousGA` | 10D Rastrigin via `fitness_expr` (`Cos`) + SBX crossover |
| [rosenbrock.py](rosenbrock.py) | `ContinuousGA` | 10D Rosenbrock via `fitness_expr` + polynomial mutation |
| [multi_objective_zdt1.py](multi_objective_zdt1.py) | `ContinuousGA` | NSGA-II `fit_multi()` + `objectives_expr` (`Sqrt`) + `pareto_front` |
| [many_objective_dtlz2.py](many_objective_dtlz2.py) | `ContinuousGA` | 4-objective DTLZ2 via NSGA-III (`algorithm="nsga3"`, `minimize=True`) |
| [constrained_optimization.py](constrained_optimization.py) | `ContinuousGA` | First-class constraints (`constraints_expr`, `g(x) <= 0`) |
| [spring_design.py](spring_design.py) | `ContinuousGA` | Tension/Compression Spring (3D, 4 nonlinear constraints) |
| [mixed_optimization.py](mixed_optimization.py) | `MixedGA` | Mixed discrete + continuous `variables` with `constraints_expr` |
| [pressure_vessel.py](pressure_vessel.py) | `MixedGA` | Pressure Vessel engineering design (mixed 4D, 3 constraints) |
| [cmaes_and_evaluate.py](cmaes_and_evaluate.py) | `ContinuousGA` | `CMA-ES`, `evaluate_batch`, `max_evals`, `eliminate_duplicates`, `hypervolume`, `pseudo_weights` |
| [runtime_integrations.py](runtime_integrations.py) | Runtime / Integrations | `eval_expr_batch`, `quad_form`, `non_dominated_sort`, `.ask_tell()` + `pickle`, `sess.tell()`, `gars_minimize` |
