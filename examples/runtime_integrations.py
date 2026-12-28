"""Showcase using gars as an optimization runtime: standalone kernels, ask-tell + pickle, and SciPy integration."""

import pickle

from gars import (
    ContinuousConfig,
    ContinuousGA,
    DiscreteConfig,
    DiscreteGA,
    crowding_distance,
    eval_expr_batch,
    genes,
    non_dominated_sort,
    uniform_bounds,
    uniform_slots,
)
from gars.integrations import gars_minimize


def main() -> None:
    # 1. Standalone expression VM (quad_form + dot) & MOO ranking kernels
    expected_returns = [0.12, 0.09, 0.06]
    cov_matrix = [
        [0.04, 0.01, 0.00],
        [0.01, 0.02, 0.00],
        [0.00, 0.00, 0.01],
    ]
    ret_expr = genes.dot(expected_returns)
    risk_expr = genes.quad_form(cov_matrix)

    portfolios = [
        [0.7, 0.2, 0.1],
        [0.4, 0.4, 0.2],
        [0.1, 0.3, 0.6],
        [0.2, 0.2, 0.6],
    ]
    # Evaluate [-return, variance] in a single fused Rust VM pass
    objs = eval_expr_batch([-ret_expr, risk_expr], portfolios)
    fronts, _ranks = non_dominated_sort(objs, minimize=True)
    crowd = crowding_distance(objs, front=fronts[0])
    print(f"1. Pareto front portfolio indices: {fronts[0]} | crowding: {crowd}")

    # 2. Callback-free CMA-ES ask-tell loop with mid-run pickle checkpointing
    cga = ContinuousGA(
        uniform_bounds(4, -5.0, 5.0),
        ContinuousConfig(n_pop=24, algorithm="cmaes", minimize=True, seed=42),
    )
    opt = cga.ask_tell()
    for gen in range(30):
        if gen == 15:
            # Snapshot and restore full covariance + RNG state via standard pickle
            opt = pickle.loads(pickle.dumps(opt))
        candidates = opt.ask()
        losses = [
            sum(
                100.0 * (x[i + 1] - x[i] ** 2) ** 2 + (1.0 - x[i]) ** 2
                for i in range(3)
            )
            for x in candidates
        ]
        opt.tell(losses)
    cma_res = opt.result()
    print(f"2. Checkpointed CMA-ES ask-tell best loss: {cma_res.best_score:.6f}")

    # 3. External score injection on GASession without re-evaluating in Rust
    dga = DiscreteGA(
        uniform_slots(5, 0, 10),
        DiscreteConfig(n_pop=16, n_breed=8, n_mutate=6, unique=True, seed=7),
    )
    sess = dga.session(fitness_expr=genes.sum(), init_pop=False)
    sess.population = [list(range(i, i + 5)) for i in range(6)]
    sess.tell([float(sum(ind)) for ind in sess.population])
    sess.breed()
    sess.mutate()
    print(f"3. External session tell -> bred {len(sess.population)} offspring")

    # 4. SciPy-compatible constrained minimization (also pluggable into scipy.optimize.minimize)
    sci_res = gars_minimize(
        lambda x: (x[0] - 2.0) ** 2 + (x[1] - 2.0) ** 2,
        [0.5, 0.5],
        bounds=[(0.0, 4.0), (0.0, 4.0)],
        constraints=[{"type": "ineq", "fun": lambda x: 3.0 - (x[0] + x[1])}],
        algorithm="cmaes",
        n_pop=32,
        n_gen=50,
        seed=42,
    )
    print(
        f"4. SciPy integration x={[round(v, 4) for v in sci_res.x]} "
        f"fun={sci_res.fun:.6f} nfev={sci_res.nfev}"
    )


if __name__ == "__main__":
    main()
