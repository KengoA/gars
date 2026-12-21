import numpy as np
import pytest
from gars import (
    GA,
    GAConfig,
    make_knapsack_scorer_capsule,
    make_nqueens_scorer_capsule,
    make_sum_scorer_capsule,
    uniform_slots,
)


def test_single_python_fitness_with_heterogeneous_slots():
    # Slot 0: [1, 2], Slot 1: [2, 3, 4], Slot 2: [4, 5], unique=True
    slots = [[1, 2], [2, 3, 4], [4, 5]]
    ga = GA(
        slots,
        GAConfig(
            n_pop=40,
            n_gen=10,
            n_breed=12,
            n_mutate=12,
            n_compound=2,
            unique=True,
            seed=42,
        ),
    )
    res = ga.fit(fitness=lambda ind: float(sum(ind)))
    # Best unique valid combination is [2, 4, 5] -> 11.0
    assert res.best_score == 11.0
    assert res.best_individual == [2, 4, 5]
    top2, scores2 = res.top_n(2, min_diff=1)
    assert len(top2) == 2
    assert scores2[0] == 11.0
    assert len(set(top2[0]) - set(top2[1])) >= 1


def test_batched_numpy_fitness_and_tournament():
    slots = uniform_slots(5, 0, 10)
    weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    def batch_fn(pop):
        arr = np.asarray(pop, dtype=float)
        return (arr * weights).sum(axis=1).tolist()

    ga = GA(
        slots,
        GAConfig(
            n_pop=80,
            n_gen=15,
            n_breed=20,
            n_mutate=20,
            n_compound=2,
            crossover="one_point",
            selection="tournament",
            tournament_k=4,
            max_swaps=1,
            seed=7,
        ),
    )
    res = ga.fit(fitness_batch=batch_fn)
    assert res.best_score == 9.0 * weights.sum()
    assert res.best_individual == [9, 9, 9, 9, 9]


def test_rust_pycapsule_zero_ffi_and_parallel():
    slots = uniform_slots(6, 0, 10)
    ga = GA(
        slots,
        GAConfig(
            n_pop=64,
            n_gen=15,
            n_breed=20,
            n_mutate=20,
            n_compound=2,
            parallel_threshold=32,
            seed=123,
        ),
    )
    res = ga.fit(fitness_capsule=make_sum_scorer_capsule())
    assert res.best_score == 54.0
    assert res.best_individual == [9, 9, 9, 9, 9, 9]

    kp_cap = make_knapsack_scorer_capsule([2.0, 3.0], [10.0, 20.0], 3.0)
    kp_res = GA(uniform_slots(2, 0, 2), GAConfig(n_pop=20, n_gen=5, seed=1)).fit(
        fitness_capsule=kp_cap
    )
    assert kp_res.best_score == 20.0

    nq_cap = make_nqueens_scorer_capsule()
    nq_res = GA(
        uniform_slots(4, 0, 4), GAConfig(n_pop=30, n_gen=10, unique=True, seed=1)
    ).fit(fitness_capsule=nq_cap)
    assert nq_res.best_score == 0.0


def test_validation_errors():
    with pytest.raises(ValueError, match="n_genes must be positive"):
        uniform_slots(0, 0, 5)
    with pytest.raises(ValueError, match="low must be strictly less than high"):
        uniform_slots(3, 5, 5)

    with pytest.raises(ValueError, match="Unsupported crossover"):
        GAConfig(crossover="bad")
    with pytest.raises(ValueError, match="Unsupported selection"):
        GAConfig(selection="bad")
    with pytest.raises(ValueError, match="max_swaps must be >= 1"):
        GAConfig(max_swaps=0)

    ga = GA(uniform_slots(3, 0, 5))
    with pytest.raises(ValueError, match="Provide exactly one"):
        ga.fit()
    with pytest.raises(ValueError, match="Provide exactly one"):
        ga.fit(fitness=sum, fitness_batch=lambda p: [0.0] * len(p))

    with pytest.raises(ValueError, match="slots cannot be empty"):
        GA([]).fit(fitness=sum)
    with pytest.raises(ValueError, match="slot 1 cannot be empty"):
        GA([[1, 2], []]).fit(fitness=sum)
    with pytest.raises(ValueError, match="fitness_batch returned 1 scores, expected 5"):
        GA(uniform_slots(2, 0, 3), GAConfig(n_pop=5, n_gen=1, n_compound=1)).fit(
            fitness_batch=lambda p: [1.0]
        )
