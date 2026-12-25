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
