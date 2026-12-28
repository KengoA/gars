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


def test_session_external_scores_constraints_and_tell():
    from gars import (
        ContinuousConfig,
        ContinuousGA,
        DiscreteConfig,
        DiscreteGA,
        MixedConfig,
        MixedGA,
        uniform_bounds,
        uniform_slots,
    )

    # 1. Discrete GASession: external score injection avoids redundant Python evaluation
    eval_calls = 0

    def counting_fn(ind: list[int]) -> float:
        nonlocal eval_calls
        eval_calls += 1
        return float(sum(ind))

    ga = DiscreteGA(
        uniform_slots(4, 0, 10),
        DiscreteConfig(n_pop=6, n_breed=4, n_mutate=2, unique=True, seed=11),
    )
    sess = ga.session(fitness=counting_fn, init_pop=False)
    custom_pop = [
        [0, 1, 2, 3],
        [6, 7, 8, 9],
        [1, 2, 3, 4],
        [2, 3, 4, 5],
        [3, 4, 5, 6],
        [4, 5, 6, 7],
    ]
    sess.population = custom_pop
    sess.scores = np.array([6.0, 30.0, 10.0, 14.0, 18.0, 22.0])
    # Mark [6, 7, 8, 9] infeasible via 2D g(x) <= 0 matrix so [4, 5, 6, 7] (22.0) wins
    sess.constraint_violations = [
        [-1.0, 0.0],
        [5.0, 2.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [-2.0, -1.0],
    ]
    assert sess.constraint_violations == pytest.approx([0.0, 7.0, 0.0, 0.0, 0.0, 0.0])
    assert sess.best_individual == [4, 5, 6, 7]
    assert sess.best_score == pytest.approx(22.0)
    sess.breed()
    assert eval_calls == 0  # Zero callback invocations needed for breeding!
    assert sess.constraint_violations is None

    # Clear & use sess.tell(...) then step() and add_random_pop()
    sess.population = custom_pop
    sess.tell([6.0, 30.0, 10.0, 14.0, 18.0, 22.0], [0.0, 4.0, 0.0, 0.0, 0.0, 0.0])
    sess.constraint_violations = None
    assert sess.constraint_violations is None
    assert sess.best_score == pytest.approx(30.0)
    sess.tell([6.0, 30.0, 10.0, 14.0, 18.0, 22.0], [0.0, 4.0, 0.0, 0.0, 0.0, 0.0])
    sess.add_random_pop()
    sess.step()
    assert sess.best_score is not None

    with pytest.raises(ValueError, match="scores length"):
        sess.scores = [1.0]

    # 2. ContinuousSession with minimize=True & external tell()
    cga = ContinuousGA(
        uniform_bounds(2, -5.0, 5.0),
        ContinuousConfig(n_pop=4, n_breed=2, n_mutate=2, minimize=True, seed=5),
    )
    csess = cga.session(fitness_expr=genes[0] ** 2 + genes[1] ** 2, init_pop=False)
    csess.population = [[3.0, 4.0], [0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
    # Minimize, but [0.0, 0.0] has cv = 1.5 > 0, so [1.0, 1.0] (score 2.0) is best
    csess.tell([25.0, 0.0, 2.0, 8.0], [0.0, 1.5, 0.0, 0.0])
    assert csess.scores == pytest.approx([25.0, 0.0, 2.0, 8.0])
    assert csess.best_individual == pytest.approx([1.0, 1.0])
    assert csess.best_score == pytest.approx(2.0)
    csess.breed()
    csess.mutate()

    # 3. MixedSession with external scores & constraint_violations setters
    mga = MixedGA(
        [[0, 1, 2], (-1.0, 1.0)],
        MixedConfig(n_pop=3, n_breed=2, n_mutate=1, minimize=True, seed=9),
    )
    msess = mga.session(fitness_expr=genes[0] + genes[1], init_pop=False)
    msess.population = [[0, 0.5], [2, -0.5], [1, 0.25]]
    msess.constraint_violations = [2.0, 0.0, 0.0]
    msess.scores = [0.5, 1.5, 1.25]
    assert msess.best_individual == [1, pytest.approx(0.25)]
    assert msess.best_score == pytest.approx(1.25)
    msess.tell([0.5, 1.5, 1.25])
    assert msess.constraint_violations is None
    assert msess.best_score == pytest.approx(0.5)
    msess.breed()


def test_single_objective_ask_tell_and_serialization():
    import copy
    import pickle

    from gars import (
        ContinuousAskTell,
        ContinuousConfig,
        ContinuousGA,
        DiscreteAskTell,
        DiscreteConfig,
        DiscreteGA,
        MixedAskTell,
        MixedConfig,
        MixedGA,
        uniform_bounds,
        uniform_slots,
    )

    # 1. DiscreteAskTell (unique=True, eliminate_duplicates=True, repair override, pickle)
    dga = DiscreteGA(
        uniform_slots(5, 0, 12),
        DiscreteConfig(
            n_pop=30,
            n_breed=16,
            n_mutate=12,
            unique=True,
            eliminate_duplicates=True,
            seed=42,
        ),
    )
    dopt = dga.ask_tell(initial_population=[[0, 1, 2, 3, 4]])
    with pytest.raises(ValueError, match="No evaluations recorded yet"):
        dopt.result()

    for step in range(12):
        if step == 5:
            # Mid-run pickle & raw bytes round-trip determinism check
            raw = dopt.to_bytes()
            restored = DiscreteAskTell.from_bytes(raw)
            pickled = pickle.loads(pickle.dumps(dopt))
            cloned = copy.deepcopy(dopt)
            cands = dopt.ask()
            assert restored.ask() == cands
            assert pickled.ask() == cands
            assert cloned.ask() == cands
            dopt = pickled
        else:
            cands = dopt.ask()

        scores = [float(sum(ind)) for ind in cands]
        # Constraint: sum(ind) <= 42 -> g(x) = sum(ind) - 42 <= 0
        cvs = [[s - 42.0] for s in scores]
        if step == 0:
            dopt.tell(scores, cvs, candidates=cands)
        else:
            dopt.tell(np.asarray(scores), np.asarray(cvs))

    dres = dopt.result()
    assert dres.is_feasible
    assert dres.best_score <= 42.0
    assert dres.best_score >= 35.0
    assert dopt.generation == 12
    assert len(dopt.history) == 12

    # Also exercise initial_population=None branch
    dopt2 = dga.ask_tell()
    c2 = dopt2.ask()
    dopt2.tell([float(sum(r)) for r in c2])
    assert dopt2.best_score is not None

    # 2. ContinuousAskTell across ga, pso (gbest & lbest), cmaes, sep-cmaes
    for algo, topo in [
        ("ga", "gbest"),
        ("pso", "gbest"),
        ("pso", "lbest"),
        ("cmaes", "gbest"),
        ("sep-cmaes", "gbest"),
    ]:
        cga = ContinuousGA(
            uniform_bounds(3, -4.0, 4.0),
            ContinuousConfig(
                n_pop=24,
                n_breed=12,
                n_mutate=12,
                algorithm=algo,
                pso_topology=topo,
                minimize=True,
                seed=123,
            ),
        )
        copt = (
            cga.ask_tell(initial_population=[[2.0, -2.0, 1.0]])
            if algo == "cmaes"
            else cga.ask_tell()
        )
        for step in range(25):
            if step == 10:
                clone_bytes = pickle.dumps(copt)
                unpickled = pickle.loads(clone_bytes)
                xs = copt.ask()
                assert unpickled.ask() == xs
                copt = unpickled
            else:
                xs = copt.ask()
            # Minimize shifted sphere (x0 - 1)^2 + (x1 + 0.5)^2 + x2^2
            vals = [(x[0] - 1.0) ** 2 + (x[1] + 0.5) ** 2 + x[2] ** 2 for x in xs]
            if step == 0:
                copt.tell(vals, candidates=xs)
            else:
                copt.tell(vals)

        cres = copt.result()
        assert cres.best_score < 0.25
        assert copt.eval_count > 0

    # 3. MixedAskTell preserving int/float gene types + constraints + pickle
    mga = MixedGA(
        [[0, 1, 2, 3], (-2.0, 2.0), [10, 20]],
        MixedConfig(n_pop=20, n_breed=10, n_mutate=10, minimize=True, seed=77),
    )
    mopt = mga.ask_tell(initial_population=[[2, 1.5, 20]])
    _ = mga.ask_tell()
    for step in range(15):
        if step == 6:
            mopt = MixedAskTell.from_bytes(mopt.to_bytes())
        xs = mopt.ask()
        assert isinstance(xs[0][0], int)
        assert isinstance(xs[0][1], float)
        assert isinstance(xs[0][2], int)
        vals = [float(x[0]) + (float(x[1]) - 0.5) ** 2 + float(x[2]) * 0.1 for x in xs]
        # Require x[0] >= 1 -> g(x) = 1 - x[0] <= 0
        cvs = [max(0.0, 1.0 - float(x[0])) for x in xs]
        if step == 0:
            mopt.tell(vals, cvs, candidates=xs)
        else:
            mopt.tell(vals, cvs)

    mres = mopt.result()
    assert mres.is_feasible
    assert mres.best_individual[0] == 1
    assert mres.best_individual[2] == 10
    assert mres.best_individual[1] == pytest.approx(0.5, abs=0.15)

    # Error handling & corrupted bytes checks
    bad_opt = dga.ask_tell()
    first_batch = bad_opt.ask()
    with pytest.raises(ValueError, match="expected .* scores"):
        bad_opt.tell([1.0])
    bad_opt.tell([1.0] * len(first_batch))
    with pytest.raises(ValueError, match="Call ask\\(\\) before tell\\(\\)"):
        bad_opt.tell([1.0] * len(first_batch))
    with pytest.raises(ValueError, match="bad header"):
        DiscreteAskTell.from_bytes(b"not_gars")
    with pytest.raises(ValueError, match="different optimizer class"):
        ContinuousAskTell.from_bytes(dopt.to_bytes())
    with pytest.raises(ValueError, match="Invalid or truncated"):
        DiscreteAskTell.from_bytes(dopt.to_bytes()[:-5])
    with pytest.raises(ValueError, match="Trailing bytes"):
        DiscreteAskTell.from_bytes(dopt.to_bytes() + b"\x00")


def test_multi_objective_ask_tell_and_serialization():
    import pickle

    from gars import (
        ContinuousConfig,
        ContinuousGA,
        DiscreteConfig,
        DiscreteGA,
        MixedConfig,
        MixedGA,
        uniform_bounds,
        uniform_slots,
    )

    # 1. DiscreteMultiAskTell (nsga2, minimize=False, constraints + pickle)
    dga = DiscreteGA(
        uniform_slots(4, 0, 8),
        DiscreteConfig(
            n_pop=24, n_breed=12, n_mutate=12, eliminate_duplicates=True, seed=31
        ),
    )
    dm = dga.ask_tell_multi(algorithm="nsga2", initial_population=[[1, 2, 3, 4]])
    _ = dga.ask_tell_multi(algorithm="nsga2")
    with pytest.raises(ValueError, match="No evaluations recorded yet"):
        dm.result()
    for step in range(8):
        if step == 4:
            dm = pickle.loads(pickle.dumps(dm))
        cands = dm.ask()
        objs = [[float(sum(r)), float(-sum((v - 4) ** 2 for v in r))] for r in cands]
        cvs = [max(0.0, float(sum(r)) - 24.0) for r in cands]
        if step == 0:
            dm.tell(objs, cvs, candidates=cands)
        else:
            dm.tell(objs, cvs)
    d_pareto = dm.result()
    front_inds, front_objs = dm.pareto_front
    assert len(front_inds) >= 1
    assert len(front_inds) == len(front_objs)
    assert d_pareto.hypervolume([0.0, -70.0]) > 0.0

    # 2. ContinuousMultiAskTell across nsga2, nsga3, moead (including crossover="de")
    for algo, xover in [("nsga2", "sbx"), ("nsga3", "sbx"), ("moead", "de")]:
        cga = ContinuousGA(
            uniform_bounds(2, 0.0, 1.0),
            ContinuousConfig(
                n_pop=20,
                n_breed=10,
                n_mutate=10,
                crossover=xover,
                minimize=True,
                seed=55,
            ),
        )
        cm = (
            cga.ask_tell_multi(
                algorithm=algo, n_partitions=8, initial_population=[[0.5, 0.5]]
            )
            if algo == "nsga3"
            else cga.ask_tell_multi(algorithm=algo, n_partitions=8)
        )
        for step in range(10):
            if step == 5:
                cm_copy = pickle.loads(pickle.dumps(cm))
                xs = cm.ask()
                assert cm_copy.ask() == xs
                cm = cm_copy
            else:
                xs = cm.ask()
            objs = [[x[0], (1.0 - x[0]) ** 2 + x[1] ** 2] for x in xs]
            if step == 0:
                cm.tell(objs, candidates=xs)
            else:
                cm.tell(np.asarray(objs, dtype=np.float64))
        cres = cm.result()
        assert cres.hypervolume([2.0, 3.0]) > 0.3

    # 3. MixedMultiAskTell (nsga3 & moead + pickle)
    for algo in ("nsga3", "moead"):
        mga = MixedGA(
            [[0, 1, 2], (0.0, 1.0)],
            MixedConfig(n_pop=16, n_breed=8, n_mutate=8, minimize=True, seed=88),
        )
        mm = (
            mga.ask_tell_multi(
                algorithm=algo, n_partitions=6, initial_population=[[1, 0.4]]
            )
            if algo == "nsga3"
            else mga.ask_tell_multi(algorithm=algo, n_partitions=6)
        )
        for step in range(6):
            if step == 3:
                mm = pickle.loads(pickle.dumps(mm))
            xs = mm.ask()
            assert isinstance(xs[0][0], int)
            objs = [
                [float(x[0]) + float(x[1]), (2.0 - float(x[0])) + (1.0 - float(x[1]))]
                for x in xs
            ]
            if step == 0:
                mm.tell(objs, candidates=xs)
            else:
                mm.tell(objs)
        mfront_inds, _ = mm.pareto_front
        assert len(mfront_inds) >= 1
        assert isinstance(mfront_inds[0][0], int)
        assert mm.result().hypervolume([5.0, 5.0]) > 0.0


def test_continuous_and_multi_objective_pycapsules():
    import ctypes

    from gars import (
        ContinuousConfig,
        ContinuousGA,
        DiscreteConfig,
        DiscreteGA,
        uniform_bounds,
        uniform_slots,
    )

    pycapsule_new = ctypes.pythonapi.PyCapsule_New
    pycapsule_new.restype = ctypes.py_object
    pycapsule_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]

    # 1. Continuous single-objective capsule ("gars.real_batch_scorer")
    real_cb_type = ctypes.CFUNCTYPE(
        None,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_void_p,
    )

    class RealCapsuleScorer(ctypes.Structure):
        _fields_ = [
            ("func", real_cb_type),
            ("user_data", ctypes.c_size_t),
        ]

    @real_cb_type
    def sphere_scorer(rows, n_pop, n_genes, out_scores, _user_data):
        for i in range(n_pop):
            base = i * n_genes
            out_scores[i] = sum((rows[base + j] - 1.0) ** 2 for j in range(n_genes))

    real_struct = RealCapsuleScorer(func=sphere_scorer, user_data=0)
    real_cap = pycapsule_new(ctypes.byref(real_struct), b"gars.real_batch_scorer", None)

    for algo in ("ga", "pso", "cmaes"):
        cga = ContinuousGA(
            uniform_bounds(3, -3.0, 3.0),
            ContinuousConfig(
                n_pop=24,
                n_gen=20,
                n_compound=2,
                algorithm=algo,
                minimize=True,
                seed=42,
            ),
        )
        res = cga.fit(fitness_capsule=real_cap)
        assert res.best_score < 0.2

    csess = ContinuousGA(
        uniform_bounds(2, -2.0, 2.0),
        ContinuousConfig(n_pop=12, n_breed=6, n_mutate=4, minimize=True, seed=7),
    ).session(fitness_capsule=real_cap)
    csess.step()
    assert csess.best_score is not None

    # 2. Discrete multi-objective capsule ("gars.multi_batch_scorer")
    disc_multi_cb_type = ctypes.CFUNCTYPE(
        None,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_void_p,
    )

    class MultiCapsuleScorer(ctypes.Structure):
        _fields_ = [
            ("func", disc_multi_cb_type),
            ("user_data", ctypes.c_size_t),
            ("n_obj", ctypes.c_size_t),
        ]

    @disc_multi_cb_type
    def disc_biobj(rows, n_pop, n_genes, n_obj, out_objs, _user_data):
        for i in range(n_pop):
            base_in = i * n_genes
            base_out = i * n_obj
            s = sum(rows[base_in + j] for j in range(n_genes))
            out_objs[base_out] = float(s)
            out_objs[base_out + 1] = float(n_genes * 5 - s)

    disc_multi_struct = MultiCapsuleScorer(func=disc_biobj, user_data=0, n_obj=2)
    disc_multi_cap = pycapsule_new(
        ctypes.byref(disc_multi_struct), b"gars.multi_batch_scorer", None
    )

    for algo in ("nsga2", "moead"):
        d_res = DiscreteGA(
            uniform_slots(4, 0, 6),
            DiscreteConfig(n_pop=20, n_gen=8, n_breed=10, n_mutate=10, seed=19),
        ).fit_multi(objectives_capsule=disc_multi_cap, algorithm=algo)
        assert d_res.hypervolume([0.0, 0.0]) > 100.0

    # 3. Continuous multi-objective capsule ("gars.real_multi_batch_scorer")
    real_multi_cb_type = ctypes.CFUNCTYPE(
        None,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_void_p,
    )

    class RealMultiCapsuleScorer(ctypes.Structure):
        _fields_ = [
            ("func", real_multi_cb_type),
            ("user_data", ctypes.c_size_t),
            ("n_obj", ctypes.c_size_t),
        ]

    @real_multi_cb_type
    def real_biobj(rows, n_pop, n_genes, n_obj, out_objs, _user_data):
        for i in range(n_pop):
            x0 = rows[i * n_genes]
            x1 = rows[i * n_genes + 1]
            out_objs[i * n_obj] = x0
            out_objs[i * n_obj + 1] = (1.0 - x0) ** 2 + x1 * x1

    real_multi_struct = RealMultiCapsuleScorer(func=real_biobj, user_data=0, n_obj=2)
    real_multi_cap = pycapsule_new(
        ctypes.byref(real_multi_struct), b"gars.real_multi_batch_scorer", None
    )

    for algo in ("nsga2", "nsga3", "moead"):
        cm_res = ContinuousGA(
            uniform_bounds(2, 0.0, 1.0),
            ContinuousConfig(
                n_pop=20,
                n_gen=10,
                n_breed=10,
                n_mutate=10,
                minimize=True,
                seed=23,
            ),
        ).fit_multi(objectives_capsule=real_multi_cap, algorithm=algo, n_partitions=8)
        assert cm_res.hypervolume([2.0, 3.0]) > 0.3

    # Validation checks: null func, zero n_obj, wrong capsule name
    null_real = RealCapsuleScorer(func=real_cb_type(), user_data=0)
    null_real_cap = pycapsule_new(
        ctypes.byref(null_real), b"gars.real_batch_scorer", None
    )
    with pytest.raises(ValueError, match="func cannot be null"):
        ContinuousGA(uniform_bounds(2, 0.0, 1.0)).fit(fitness_capsule=null_real_cap)

    zero_m = RealMultiCapsuleScorer(func=real_biobj, user_data=0, n_obj=0)
    zero_m_cap = pycapsule_new(
        ctypes.byref(zero_m), b"gars.real_multi_batch_scorer", None
    )
    with pytest.raises(ValueError, match="n_obj must be >= 1"):
        ContinuousGA(uniform_bounds(2, 0.0, 1.0)).fit_multi(
            objectives_capsule=zero_m_cap
        )


def test_scipy_minimize_integration_adapter():
    from dataclasses import dataclass
    from typing import Any

    from gars.integrations import (
        GarsOptimizeResult,
        gars_minimize,
        scipy_minimize_method,
    )
    from gars.integrations.scipy import _eval_linear_matrix

    # GarsOptimizeResult dict/attribute protocol
    r0 = GarsOptimizeResult(x=[1.0], fun=2.0)
    assert r0.x == [1.0]
    r0.extra = 99
    assert r0["extra"] == 99
    del r0.extra
    with pytest.raises(AttributeError):
        _ = r0.missing_attr
    with pytest.raises(AttributeError):
        del r0.missing_attr

    assert _eval_linear_matrix([], [1.0, 2.0]) == []
    assert _eval_linear_matrix([2.0, 3.0], [1.0, 2.0]) == pytest.approx([8.0])

    # 1. Unconstrained Rosenbrock via scipy_minimize_method(algorithm="cmaes") with x0 box synthesis
    method = scipy_minimize_method(
        algorithm="cmaes", n_pop=36, n_gen=80, n_compound=2, seed=42
    )
    res = method(
        lambda x, a, b: (a - x[0]) ** 2 + b * (x[1] - x[0] ** 2) ** 2,
        [0.0, 0.0],
        args=(1.0, 50.0),
    )
    assert res.success
    assert res.status == 0
    assert res.fun < 1e-4
    assert res.x == pytest.approx([1.0, 1.0], abs=2e-2)
    assert res.nfev > 0
    assert res.nit > 0

    # 2. Duck-typed Bounds (including infinite ends) + dict & Nonlinear/Linear constraints
    @dataclass
    class DummyBounds:
        lb: list[float | None]
        ub: list[float | None]

    @dataclass
    class DummyNonlinearConstraint:
        fun: Any
        lb: Any
        ub: Any

    @dataclass
    class DummyLinearConstraint:
        A: Any
        lb: Any
        ub: Any

    # Minimize (x0 - 2)^2 + (x1 - 2)^2 subject to:
    #   ineq dict: x0 + x1 <= 3 -> 3 - (x0 + x1) >= 0
    #   eq dict: x0 - x1 == 0
    #   NonlinearConstraint: 0.5 <= [x0, x1] <= 2.5 (broadcast scalar lb/ub)
    #   LinearConstraint: A @ x == 3.0 -> optimum at x = [1.5, 1.5], fun = 0.5
    c_res = gars_minimize(
        lambda x: (x[0] - 2.0) ** 2 + (x[1] - 2.0) ** 2,
        [0.8, 0.8],
        bounds=DummyBounds([None, -math.inf], [5.0, math.inf]),
        constraints=[
            {"type": "ineq", "fun": lambda x, lim: lim - (x[0] + x[1]), "args": (3.0,)},
            {"type": "eq", "fun": lambda x: x[0] - x[1]},
            DummyNonlinearConstraint(lambda x: [x[0], x[1]], 0.5, 2.5),
            DummyLinearConstraint(np.array([[1.0, 1.0]]), [3.0], [3.0]),
        ],
        algorithm="cmaes",
        n_pop=40,
        n_gen=70,
        n_compound=2,
        eq_tol=1e-2,
        ftol=1e-9,
        n_breed=20,
        n_mutate=20,
        initial_population=[[1.0, 1.0]],
        seed=7,
    )
    assert c_res.success
    assert c_res.x == pytest.approx([1.5, 1.5], abs=3e-2)
    assert c_res.maxcv == 0.0

    # Also cover single-sided lower-finite / upper-infinite bound + empty constraint list
    b_res = gars_minimize(
        lambda pop: np.sum((np.asarray(pop) - 0.5) ** 2, axis=1),
        None,
        bounds=[(0.0, None), (-1.0, 2.0)],
        constraints=(),
        batch=True,
        n_pop=20,
        n_gen=25,
        maxfev=2000,
        tol=1e-8,
        seed=9,
    )
    assert b_res.fun < 1e-2

    # Single dict constraint (non-sequence) + infeasible constraint -> status=2
    infeas = gars_minimize(
        lambda x: x[0] ** 2,
        [0.5],
        bounds=[(0.0, 1.0)],
        constraints={"type": "ineq", "fun": lambda x: x[0] - 5.0},
        n_pop=10,
        n_gen=5,
        n_compound=1,
        seed=3,
    )
    assert not infeas.success
    assert infeas.status == 2
    assert infeas.maxcv > 0.0

    # Modern OptimizeResult callback returning True vs classic callback(xk) raising StopIteration
    seen_inter: list[float] = []

    def modern_cb(intermediate_result: GarsOptimizeResult) -> bool:
        seen_inter.append(intermediate_result.fun)
        return len(seen_inter) >= 2

    cb_res1 = gars_minimize(
        lambda x: x[0] ** 2 + x[1] ** 2,
        [1.0, 1.0],
        bounds=[(-2.0, 2.0), (-2.0, 2.0)],
        callback=modern_cb,
        n_pop=12,
        n_gen=20,
        seed=1,
    )
    assert cb_res1.status == 1

    calls = 0

    def classic_xk_cb(xk: list[float]) -> None:
        nonlocal calls
        if not isinstance(xk, list):
            raise TypeError("classic callback expects xk list")
        calls += 1
        if calls >= 2:
            raise StopIteration

    cb_res2 = gars_minimize(
        lambda x: x[0] ** 2,
        [1.0],
        bounds=[(-2.0, 2.0)],
        callback=classic_xk_cb,
        n_pop=10,
        n_gen=15,
        seed=2,
    )
    assert cb_res2.status == 1

    # Validation errors
    with pytest.raises(ValueError, match="default_half_width"):
        scipy_minimize_method(default_half_width=0.0)(lambda x: x[0], [1.0])
    with pytest.raises(ValueError, match="Provide non-empty x0 or bounds"):
        gars_minimize(lambda x: 0.0, None)
    with pytest.raises(ValueError, match="bounds cannot be empty"):
        gars_minimize(lambda x: 0.0, None, bounds=[])
    with pytest.raises(ValueError, match="x0 length"):
        gars_minimize(lambda x: 0.0, [1.0, 2.0], bounds=[(0.0, 1.0)])
    with pytest.raises(ValueError, match="invalid bounds"):
        gars_minimize(lambda x: 0.0, [0.5], bounds=[(2.0, 1.0)])
    with pytest.raises(ValueError, match="Unsupported SciPy constraint type"):
        gars_minimize(
            lambda x: x[0],
            [0.5],
            bounds=[(0.0, 1.0)],
            constraints={"type": "bad", "fun": lambda x: 0.0},
        )
    with pytest.raises(TypeError, match="Unsupported SciPy constraint"):
        gars_minimize(
            lambda x: x[0], [0.5], bounds=[(0.0, 1.0)], constraints=[object()]
        )


def test_optuna_gars_sampler_integration_adapter():
    import sys
    import types
    from dataclasses import dataclass, field
    from typing import Any

    from gars.integrations import GarsSampler
    from gars.integrations.optuna import _resolve_base_sampler

    # Verify _resolve_base_sampler dynamic import paths (both missing & present)
    assert _resolve_base_sampler("gars._nonexistent_optuna_pkg") is object
    dummy_mod = types.ModuleType("_dummy_optuna_samplers")
    dummy_base = type("BaseSampler", (), {})
    dummy_mod.BaseSampler = dummy_base  # type: ignore[attr-defined]
    sys.modules["_dummy_optuna_samplers"] = dummy_mod
    try:
        assert _resolve_base_sampler("_dummy_optuna_samplers") is dummy_base
    finally:
        del sys.modules["_dummy_optuna_samplers"]

    with pytest.raises(ValueError, match="n_pop must be >= 2"):
        GarsSampler(n_pop=1)

    @dataclass(frozen=True)
    class FloatDist:
        low: float
        high: float
        log: bool = False
        step: float | None = None

    @dataclass(frozen=True)
    class IntDist:
        low: int
        high: int
        log: bool = False
        step: int | None = None

    @dataclass(frozen=True)
    class CatDist:
        choices: tuple[Any, ...]

    @dataclass
    class MockTrial:
        number: int
        state: str = "RUNNING"
        params: dict[str, Any] = field(default_factory=dict)
        distributions: dict[str, Any] = field(default_factory=dict)
        values: list[float] | None = None
        system_attrs: dict[str, Any] = field(default_factory=dict)
        constraints: dict[str, float] = field(default_factory=dict)
        _trial_id: int = 0

        def __post_init__(self) -> None:
            self._trial_id = self.number

    class MockStorage:
        def __init__(self, trials: list[MockTrial]) -> None:
            self._trials = trials

        def set_trial_system_attr(self, trial_id: int, key: str, val: Any) -> None:
            self._trials[trial_id].system_attrs[key] = val

    class MockStudy:
        def __init__(self, directions: list[str] | None = None) -> None:
            self.trials: list[MockTrial] = []
            self._storage = MockStorage(self.trials)
            if directions is None:
                self.direction = "MINIMIZE"
            else:
                self.directions = directions

        def get_trials(self, deepcopy: bool = False) -> list[MockTrial]:
            del deepcopy
            return list(self.trials)

    def run_study(
        study: MockStudy,
        sampler: GarsSampler,
        space: dict[str, Any],
        n_trials: int,
        eval_fn: Any,
    ) -> None:
        for i in range(n_trials):
            t = MockTrial(number=i)
            study.trials.append(t)
            rel_space = sampler.infer_relative_search_space(study, t)
            rel_params = sampler.sample_relative(study, t, rel_space)
            for name, dist in space.items():
                val = (
                    rel_params[name]
                    if name in rel_params
                    else sampler.sample_independent(study, t, name, dist)
                )
                t.params[name] = val
                t.distributions[name] = dist
            res = eval_fn(i, t)
            if res is None:
                t.state = "PRUNED"
                sampler.after_trial(study, t, "PRUNED", None)
            else:
                t.state = "COMPLETE"
                vals = res if isinstance(res, list) else [float(res)]
                t.values = vals
                sampler.after_trial(study, t, "COMPLETE", vals)

    # 1. Mixed search space (float, log-float, step-float, int, log-int, wide-int, fixed, cat)
    #    with constraints_func + pruned trial + intersection search space discovery
    mixed_space = {
        "x": FloatDist(-3.0, 3.0),
        "lr": FloatDist(1e-3, 1.0, log=True),
        "q": FloatDist(0.0, 1.0, step=0.25),
        "k": IntDist(0, 6, step=2),
        "m_log": IntDist(1, 16, log=True),
        "big_i": IntDist(0, 100_000, step=5),
        "const_i": IntDist(7, 7),
        "const_f": FloatDist(1.5, 1.5),
        "op": CatDist(("add", "sub")),
    }
    study_m = MockStudy()
    # Pre-insert a FAIL trial and an empty-dist COMPLETE trial to exercise filtering
    study_m.trials.append(MockTrial(number=0, state="FAIL", distributions=mixed_space))
    study_m.trials.append(MockTrial(number=1, state="COMPLETE", distributions={}))

    sampler_m = GarsSampler(
        n_pop=8,
        seed=42,
        constraints_func=lambda tr: [float(tr.params["k"]) - 4.0],
    )
    # Calling after_trial before runtime exists is a safe no-op
    sampler_m.after_trial(study_m, study_m.trials[0], "FAIL", None)

    for idx in range(2, 24):
        t = MockTrial(number=idx)
        study_m.trials.append(t)
        rel_sp = sampler_m.infer_relative_search_space(study_m, t)
        rel_p = sampler_m.sample_relative(study_m, t, rel_sp)
        for name, dist in mixed_space.items():
            t.params[name] = (
                rel_p[name]
                if name in rel_p
                else sampler_m.sample_independent(study_m, t, name, dist)
            )
            t.distributions[name] = dist
        assert t.params["const_i"] == 7
        assert t.params["const_f"] == 1.5
        assert t.params["op"] in ("add", "sub")
        if idx == 5:
            t.state = "PRUNED"
            sampler_m.after_trial(study_m, t, "PRUNED", None)
        else:
            t.state = "COMPLETE"
            score = (t.params["x"] - 1.0) ** 2 + float(t.params["k"])
            t.values = [score]
            sampler_m.after_trial(study_m, t, "COMPLETE", [score])
            assert "constraints" in t.system_attrs

    # Also test parallel overflow cursor (> n_pop concurrent asks before after_trial)
    # and duplicate/stale record_result safety + reseed_rng()
    assert sampler_m._runtime is not None
    rt = sampler_m._runtime
    first_slot_trial = 1000
    for extra in range(12):
        _ = rt.next_params(first_slot_trial + extra, sampler_m._rng)
    rt.pending_map[first_slot_trial + 1] = (rt.gen_id, 0)
    rt.record_result(first_slot_trial, [1.0], None)
    rt.record_result(first_slot_trial + 1, [2.0], None)  # duplicate slot ignored
    rt.record_result(999999, [1.0], None)  # unknown trial ignored
    sampler_m.reseed_rng()
    assert sampler_m._runtime is None

    # 2. Pure continuous single-objective (CMA-ES) & multi-objective (NSGA-II with MIN/MAX)
    cont_space = {"x0": FloatDist(-4.0, 4.0), "x1": FloatDist(-4.0, 4.0)}
    study_c = MockStudy()
    # Default n_pop=None auto-scales CMA-ES to Hansen's 4 + floor(3 * ln(2)) = 6
    sampler_c = GarsSampler(algorithm="cmaes", seed=7)
    run_study(
        study_c,
        sampler_c,
        cont_space,
        60,
        lambda _i, tr: (tr.params["x0"] - 1.2) ** 2 + (tr.params["x1"] + 0.8) ** 2,
    )
    assert sampler_c._runtime is not None
    assert len(sampler_c._runtime.batch_candidates) == 6
    best_c = min(t.values[0] for t in study_c.trials if t.values is not None)
    assert best_c < 0.15
    # Attaching a new GarsSampler to an already-populated study warm-starts up to n_pop rows
    warm_sampler = GarsSampler(search_space=cont_space, n_pop=6, seed=99)
    warm_params = warm_sampler.sample_relative(study_c, MockTrial(999), cont_space)
    assert set(warm_params.keys()) == {"x0", "x1"}

    study_c_moo = MockStudy(directions=["MINIMIZE", "MAXIMIZE"])
    sampler_c_moo = GarsSampler(
        search_space=cont_space, n_pop=10, moo_algorithm="nsga2", seed=11
    )

    def eval_c_moo(i: int, tr: MockTrial) -> list[float] | None:
        if i == 2:
            return None
        cval = float(tr.params["x0"] - 2.0)
        if i % 4 == 0:
            tr.system_attrs["constraints"] = [cval]
        elif i % 4 == 1:
            tr.constraints["c0"] = cval
        elif i % 4 == 2:
            tr.system_attrs["constraints:c0"] = cval
        return [tr.params["x0"] ** 2, -(tr.params["x1"] ** 2)]

    run_study(study_c_moo, sampler_c_moo, cont_space, 25, eval_c_moo)

    # 3. Pure discrete single-objective (default n_pop=None -> 24) & multi-objective + Mixed multi-objective
    disc_space = {"a": IntDist(0, 5), "b": CatDist((10, 20, 30))}
    for dirs in (None, ["MINIMIZE", "MINIMIZE"]):
        st_d = MockStudy(directions=dirs)
        sp_d = GarsSampler(
            search_space=disc_space,
            n_pop=None if dirs is None else 8,
            crossover="uniform",
            seed=19,
        )
        run_study(
            st_d,
            sp_d,
            disc_space,
            20,
            lambda _i, tr, multi=(dirs is not None): (
                [float(tr.params["a"]), float(tr.params["b"])]
                if multi
                else float(tr.params["a"] + tr.params["b"])
            ),
        )

    mix_moo_space = {"a": IntDist(0, 3), "x": FloatDist(0.0, 1.0)}
    st_mm = MockStudy(directions=["MINIMIZE", "MINIMIZE"])
    sp_mm = GarsSampler(search_space=mix_moo_space, n_pop=8, seed=29)
    run_study(
        st_mm,
        sp_mm,
        mix_moo_space,
        20,
        lambda _i, tr: [float(tr.params["a"]) + tr.params["x"], 1.0 - tr.params["x"]],
    )

    # Distribution validation errors
    bad_s = GarsSampler(n_pop=4, seed=1)
    with pytest.raises(ValueError, match="empty choices"):
        bad_s.sample_independent(study_c, MockTrial(0), "c", CatDist(()))
    with pytest.raises(ValueError, match="empty choices"):
        bad_s.sample_relative(study_c, MockTrial(0), {"c": CatDist(())})
    with pytest.raises(TypeError, match="Unsupported Optuna distribution"):
        bad_s.sample_independent(study_c, MockTrial(0), "u", object())
    with pytest.raises(TypeError, match="Unsupported Optuna distribution"):
        bad_s.sample_relative(study_c, MockTrial(0), {"u": object()})


def test_integration_layer_isolation_and_lazy_loading():
    import subprocess
    import sys

    import gars
    import gars.integrations as integrations

    # 1. Fresh interpreter check: importing core gars loads no integration or third-party modules,
    #    and importing the SciPy adapter never loads the Optuna adapter.
    code = (
        "import sys, gars; "
        "assert 'gars.integrations' not in sys.modules; "
        "assert 'optuna' not in sys.modules; "
        "from gars.integrations import scipy_minimize_method; "
        "assert 'gars.integrations.scipy' in sys.modules; "
        "assert 'gars.integrations.optuna' not in sys.modules; "
        "assert 'optuna' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # 2. Core __all__ excludes third-party adapter names, while gars.integrations.__all__ exports them.
    assert "GarsSampler" not in gars.__all__
    assert "scipy_minimize_method" not in gars.__all__
    assert set(integrations.__all__) <= set(dir(integrations))

    # 3. Exercise lazy __getattr__ resolution and AttributeError paths on both modules.
    integrations.__dict__.pop("GarsSampler", None)
    gars.__dict__.pop("GarsSampler", None)
    cls_from_top = gars.GarsSampler
    assert cls_from_top is integrations.GarsSampler

    with pytest.raises(AttributeError, match="has no attribute"):
        _ = gars._nonexistent_symbol  # type: ignore[attr-defined]
    with pytest.raises(AttributeError, match="has no attribute"):
        _ = integrations._nonexistent_symbol  # type: ignore[attr-defined]


def test_base_solver_abc_and_engine_protocols():
    from typing import Any

    from gars import (
        AskTell,
        BaseConfig,
        BaseResult,
        BaseSolver,
        ContinuousConfig,
        ContinuousGA,
        DiscreteConfig,
        DiscreteGA,
        MixedConfig,
        MixedGA,
        MultiAskTell,
        Session,
        uniform_bounds,
        uniform_slots,
    )

    # 1. BaseSolver is an ABC and rejects direct or incomplete instantiation.
    with pytest.raises(TypeError):
        BaseSolver()  # type: ignore[abstract]

    class IncompleteSolver(BaseSolver[int]):
        pass

    with pytest.raises(TypeError):
        IncompleteSolver()  # type: ignore[abstract]

    # 2. Polymorphic helper typed over BaseSolver[Any] -> BaseResult[Any] + engine Protocols.
    def verify_solver(solver: BaseSolver[Any]) -> None:
        assert isinstance(solver, BaseSolver)
        sess = solver.session(fitness_expr=genes.sum())
        assert isinstance(sess, Session)
        res = solver.fit(fitness_expr=genes.sum())
        assert isinstance(res, BaseResult)
        at = solver.ask_tell()
        assert isinstance(at, AskTell)
        mat = solver.ask_tell_multi()
        assert isinstance(mat, MultiAskTell)

    d_cfg = DiscreteConfig(n_pop=12, n_gen=3, n_breed=4, n_mutate=4, seed=1)
    c_cfg = ContinuousConfig(n_pop=12, n_gen=3, n_breed=4, n_mutate=4, seed=1)
    m_cfg = MixedConfig(n_pop=12, n_gen=3, n_breed=4, n_mutate=4, seed=1)
    for cfg in (d_cfg, c_cfg, m_cfg):
        assert isinstance(cfg, BaseConfig)

    verify_solver(DiscreteGA(uniform_slots(3, 0, 5), d_cfg))
    verify_solver(ContinuousGA(uniform_bounds(3, -2.0, 2.0), c_cfg))
    verify_solver(MixedGA([[0, 1, 2], (-1.0, 1.0), range(4)], m_cfg))
