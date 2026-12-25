import math

import numpy as np
import pytest
from gars import (
    compute_hypervolume,
    crowding_distance,
    eval_expr_batch,
    genes,
    non_dominated_sort,
    when,
)


def test_standalone_expr_eval_batch_and_eval_one():
    salaries = [3000.0, 4500.0, 6200.0, 8100.0]
    fpts = [15.0, 24.0, 35.0, 48.0]
    sal = genes.sum_lookup(salaries)
    pts = genes.sum_lookup(fpts)
    lineup_expr = when(sal <= 14000.0).then(pts).otherwise(14000.0 - sal)

    pop_list = [[0, 1, 2], [1, 2, 3], [0, 2, 3]]
    scores = lineup_expr.eval_batch(pop_list)
    assert scores == pytest.approx([74.0, -4800.0, -3300.0])
    assert lineup_expr.eval_one([0, 1, 2]) == pytest.approx(74.0)

    # Zero-copy 2D NumPy integer buffer & parallel dispatch
    pop_np_i32 = np.array(pop_list * 30, dtype=np.int32)
    scores_np = lineup_expr.eval_batch(pop_np_i32, parallel_threshold=16)
    assert scores_np == pytest.approx([74.0, -4800.0, -3300.0] * 30)

    # Out-of-bounds discrete lookup yields NaN safely without panicking
    oob_scores = lineup_expr.eval_batch([[0, 1, 99]])
    assert math.isnan(oob_scores[0])

    # Continuous auto-detection on float lists and float NumPy arrays
    cont_expr = genes[0] ** 2 + genes[1] * 2.5
    assert cont_expr.eval_batch([[2.0, 1.0], [3.0, -2.0]]) == pytest.approx([6.5, 4.0])
    assert cont_expr.eval_one([2.0, 1.0], discrete=False) == pytest.approx(6.5)

    pop_f32 = np.array([[2.0, 1.0], [3.0, -2.0]] * 40, dtype=np.float32)
    assert cont_expr.eval_batch(pop_f32, parallel_threshold=16) == pytest.approx(
        [6.5, 4.0] * 40
    )
    # Explicit discrete=False on integer buffer converts to continuous evaluation
    assert cont_expr.eval_batch(
        np.array([[2, 1], [3, -2]], dtype=np.int64), discrete=False
    ) == pytest.approx([6.5, 4.0])

    # Empty population
    assert cont_expr.eval_batch([]) == []
    assert cont_expr.eval_batch(np.zeros((0, 2), dtype=np.float64)) == []


def test_standalone_eval_multi_expr_batch_and_validation():
    e0 = genes[0] + genes[1]
    e1 = genes[0] * genes[1]
    rows = [[2, 3], [4, 5]]
    np.testing.assert_allclose(
        eval_expr_batch([e0, e1, 10.0], rows),
        [[5.0, 6.0, 10.0], [9.0, 20.0, 10.0]],
    )
    # Parallel discrete & continuous multi-expr
    np.testing.assert_allclose(
        eval_expr_batch([e0, e1], rows * 40, parallel_threshold=16),
        [[5.0, 6.0], [9.0, 20.0]] * 40,
    )
    f_rows = np.array([[1.5, 2.0], [3.0, 4.0]] * 40, dtype=np.float64)
    np.testing.assert_allclose(
        eval_expr_batch([e0, e1], f_rows, parallel_threshold=16),
        [[3.5, 3.0], [7.0, 12.0]] * 40,
    )
    assert eval_expr_batch([e0, e1], []) == []

    # Validation errors
    with pytest.raises(ValueError, match="exprs cannot be empty"):
        eval_expr_batch([], rows)
    with pytest.raises(ValueError, match="population rows cannot be empty"):
        e0.eval_batch([[]])
    with pytest.raises(ValueError, match="population row 1 has length"):
        e0.eval_batch([[1, 2], [3]])
    with pytest.raises(TypeError, match="Expected 2D population array"):
        e0.eval_batch(np.array([1.0, 2.0]))
    with pytest.raises(TypeError, match="Expected integer 2D array when discrete=True"):
        e0.eval_batch(np.array([[1.0, 2.0]]), discrete=True)
    with pytest.raises(
        TypeError, match="Expected integer gene values when discrete=True"
    ):
        e0.eval_batch([[1.5, 2.0]], discrete=True)
    with pytest.raises(ValueError, match="only supported on integer GA"):
        genes.sum_lookup([1.0, 2.0]).eval_batch([[0.0, 1.0]])


def test_standalone_moo_kernels():
    # Maximization non-dominated sort
    objs = np.array(
        [
            [3.0, 1.0],
            [1.0, 3.0],
            [2.0, 2.0],
            [1.0, 1.0],
        ],
        dtype=np.float64,
    )
    fronts, ranks = non_dominated_sort(objs)
    assert fronts == [[0, 1, 2], [3]]
    assert ranks == [0, 0, 0, 1]

    # Minimization non-dominated sort
    fronts_min, ranks_min = non_dominated_sort(objs, minimize=True)
    assert fronts_min == [[3], [0, 1, 2]]
    assert ranks_min == [1, 1, 1, 0]

    # Constrained non-dominated sort (Deb's rules)
    cvs = np.array([2.0, 0.0, 0.5, 0.0], dtype=np.float64)
    fronts_c, ranks_c = non_dominated_sort(objs, constraint_violations=cvs)
    assert fronts_c == [[1], [3], [2], [0]]
    assert ranks_c == [3, 0, 2, 1]

    assert non_dominated_sort([]) == ([], [])

    # Crowding distance (all vs explicit front subset)
    cd_front = crowding_distance(objs, front=[0, 1, 2])
    assert math.isinf(cd_front[0])
    assert math.isinf(cd_front[1])
    assert cd_front[2] == pytest.approx(2.0)

    cd_all = crowding_distance([[0.0, 4.0], [2.0, 2.0], [4.0, 0.0]])
    assert math.isinf(cd_all[0])
    assert cd_all[1] == pytest.approx(2.0)
    assert math.isinf(cd_all[2])
    assert crowding_distance([]) == []
    assert crowding_distance(objs, front=[]) == []

    # Buffer-aware compute_hypervolume: 3*1 + 2*(2-1) + 1*(3-2) = 6.0
    hv = compute_hypervolume(objs[:3], np.array([0.0, 0.0]))
    assert hv == pytest.approx(6.0)

    with pytest.raises(ValueError, match="constraint_violations length"):
        non_dominated_sort(objs, constraint_violations=[0.0])
    with pytest.raises(ValueError, match="front index 9 out of bounds"):
        crowding_distance(objs, front=[0, 9])
    with pytest.raises(ValueError, match="front index out of bounds"):
        crowding_distance([], front=[0])


def test_domain_expr_aggregations():
    from gars import (
        BinLoadMax,
        ContinuousConfig,
        ContinuousGA,
        CountDistinct,
        DiscreteConfig,
        DiscreteGA,
        GroupCountMax,
        GroupSumMax,
        QuadForm,
        pair,
        uniform_bounds,
        uniform_slots,
    )

    # 1. count_distinct (raw & team lookup with negative sentinels, <=32 and >32 genes)
    assert genes.count_distinct().eval_batch([[1, 2, 1, 3], [5, 5, 5, 5]]) == [
        3.0,
        1.0,
    ]
    assert CountDistinct().eval_batch([[1.0, -0.0, 0.0, 2.5]]) == [3.0]
    assert genes.count_distinct().eval_one(list(range(35)) + [0, 1]) == 35.0
    assert CountDistinct().eval_one([float(i % 10) for i in range(40)]) == 10.0

    # Team lookup: player 4 has sentinel -1 (ignored)
    player_teams = [10, 10, 20, 30, -1]
    assert genes.count_distinct(player_teams).eval_batch(
        [[0, 1, 4], [0, 2, 3], [0, 1, 99]]
    )[:2] == [1.0, 3.0]
    assert math.isnan(genes.count_distinct(player_teams).eval_one([0, 1, 99]))
    long_teams = [i % 6 for i in range(40)] + [-1]
    assert CountDistinct(long_teams).eval_one(list(range(41))) == 6.0

    # 2. group_count_max (direct machine IDs & DFS max-players-per-team lookup)
    assert genes.group_count_max().eval_batch([[0, 1, 0, 0], [-1, -1, -1, -1]]) == [
        3.0,
        0.0,
    ]
    assert GroupCountMax().eval_one([i % 5 for i in range(36)]) == 8.0
    assert genes.group_count_max(player_teams).eval_batch([[0, 1, 2], [0, 2, 3]]) == [
        2.0,
        1.0,
    ]
    assert GroupCountMax(long_teams).eval_one(list(range(41))) == 7.0

    # End-to-end DFS constraints: >= 3 distinct teams and <= 2 players per team
    fpts = [20.0, 19.0, 18.0, 17.0, 16.0, 15.0]
    teams = [0, 0, 0, 1, 2, 3]
    res_dfs = DiscreteGA(
        uniform_slots(4, 0, 6),
        DiscreteConfig(n_pop=120, n_gen=20, unique=True, seed=42),
    ).fit(
        fitness_expr=genes.sum_lookup(fpts),
        constraints_expr=[
            genes.group_count_max(teams) - 2.0,
            3.0 - genes.count_distinct(teams),
        ],
    )
    assert res_dfs.is_feasible
    chosen_teams = [teams[p] for p in res_dfs.best_individual]
    assert len(set(chosen_teams)) >= 3
    assert max(chosen_teams.count(t) for t in set(chosen_teams)) <= 2
    assert res_dfs.best_score == pytest.approx(20.0 + 19.0 + 17.0 + 16.0)

    # 3. group_sum_max (portfolio sector caps & >32 groups + non-batch-vec fallback)
    sectors = [0, 0, 1, 1, -1]
    weights = [1.0, 2.0, 1.0, 3.0, 10.0]
    assert genes.group_sum_max(sectors, weights).eval_batch(
        [[0.2, 0.1, 0.1, 0.2, 0.9]]
    ) == pytest.approx([0.7])
    assert GroupSumMax([-1, -1]).eval_batch([[1.0, 2.0]]) == [0.0]
    assert GroupSumMax([0, 1, 0]).eval_batch([[2, 5, 4]]) == [6.0]
    many_groups = list(range(35))
    assert genes.group_sum_max(many_groups).eval_one([1.0] * 35) == 1.0
    assert genes.group_sum_max(many_groups).eval_one(list(range(1, 36))) == 35.0

    # Force scalar row VM path by combining with PairwiseSum
    non_vec = genes.group_sum_max([0, 1, 0]) + (pair.gi * 0.0).pairwise_sum()
    assert non_vec.eval_batch([[2.0, 5.0, 4.0]]) == pytest.approx([6.0])
    non_vec_i = (
        genes.count_distinct(player_teams)
        + genes.group_count_max(player_teams)
        + genes.bin_load_max([2.0, 3.0, 5.0])
        + genes.quad_form([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
        + (pair.gi * 0.0).pairwise_sum()
    )
    assert non_vec_i.eval_batch([[0, 1, 2]]) == pytest.approx([2.0 + 2.0 + 5.0 + 14.0])

    # 4. bin_load_max (parallel-machine scheduling makespan)
    job_durations = [4.0, 7.0, 3.0, 5.0]
    assert genes.bin_load_max(job_durations).eval_batch(
        [[0, 1, 0, 1], [0, 0, 0, 0], [-1, -1, -1, -1]]
    ) == pytest.approx([12.0, 19.0, 0.0])
    assert BinLoadMax([1.0] * 36).eval_one([i % 4 for i in range(36)]) == pytest.approx(
        9.0
    )

    res_sched = DiscreteGA(
        uniform_slots(4, 0, 2),
        DiscreteConfig(n_pop=80, n_gen=20, minimize=True, seed=7),
    ).fit(fitness_expr=genes.bin_load_max(job_durations))
    # Optimal partition of [4, 7, 3, 5] across 2 machines is {7, 3}=10 and {4, 5}=9 -> makespan 10
    assert res_sched.best_score == pytest.approx(10.0)

    # 5. quad_form (portfolio variance w^T Sigma w & discrete QUBO)
    cov = [[2.0, 0.5], [0.5, 1.0]]
    qf = QuadForm(cov)
    assert qf.eval_batch([[1.0, 0.0], [0.5, 0.5]]) == pytest.approx([2.0, 1.0])
    assert genes.quad_form(cov).eval_batch([[1, 0], [1, 1]]) == pytest.approx(
        [2.0, 4.0]
    )

    res_port = ContinuousGA(
        uniform_bounds(2, 0.0, 1.0),
        ContinuousConfig(
            n_pop=40,
            n_gen=60,
            n_compound=2,
            algorithm="cmaes",
            minimize=True,
            eq_tol=1e-2,
            seed=42,
        ),
    ).fit(
        fitness_expr=genes.quad_form(cov),
        eq_constraints_expr=[genes.sum() - 1.0],
    )
    assert res_port.is_feasible
    # Min of 2 w0^2 + w0 w1 + w1^2 s.t. w0 + w1 = 1 is at w0 = 0.25, w1 = 0.75 -> val 0.875
    assert res_port.best_score == pytest.approx(0.875, abs=2e-2)

    # Validation errors on domain reductions
    with pytest.raises(ValueError, match="only supported on integer GA"):
        genes.count_distinct([0, 1]).eval_batch([[0.1, 0.2]])
    with pytest.raises(ValueError, match="only supported on integer GA"):
        genes.group_count_max().eval_batch([[0.1, 0.2]])
    with pytest.raises(ValueError, match="only supported on integer GA"):
        genes.bin_load_max([1.0, 2.0]).eval_batch([[0.1, 0.2]])
    with pytest.raises(ValueError, match="slot_groups length"):
        genes.group_sum_max([0]).eval_batch([[1.0, 2.0]])
    with pytest.raises(ValueError, match="weights length"):
        genes.group_sum_max([0, 1], [1.0]).eval_batch([[1.0, 2.0]])
    with pytest.raises(ValueError, match="bin_load_max weights length"):
        genes.bin_load_max([1.0]).eval_batch([[0, 1]])
    with pytest.raises(ValueError, match="quad_form matrix size"):
        genes.quad_form([[1.0]]).eval_batch([[1.0, 2.0]])
    with pytest.raises(ValueError, match="out of bounds for table length"):
        DiscreteGA([[0, 5]]).fit(fitness_expr=genes.group_count_max([0, 1]))
