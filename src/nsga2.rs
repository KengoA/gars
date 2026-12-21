use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::constraints::ConstraintScorer;
use crate::expr::CompiledExpr;

enum MultiScorer {
    Expr {
        exprs: Vec<CompiledExpr>,
        par_threshold: usize,
    },
    Batch(Py<PyAny>),
    Single(Py<PyAny>),
}

impl MultiScorer {
    fn from_py_discrete(
        slots: &[Vec<i64>],
        parallel_threshold: usize,
        objectives_expr: Option<Vec<Bound<'_, PyAny>>>,
        objectives_batch: Option<Bound<'_, PyAny>>,
        objectives_fn: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if let Some(expr_objs) = objectives_expr {
            if expr_objs.is_empty() {
                return Err(PyValueError::new_err("objectives_expr cannot be empty"));
            }
            let mut exprs = Vec::with_capacity(expr_objs.len());
            for obj in expr_objs {
                exprs.push(CompiledExpr::from_py(&obj, slots)?);
            }
            Ok(Self::Expr {
                exprs,
                par_threshold: parallel_threshold,
            })
        } else if let Some(cb) = objectives_batch {
            Ok(Self::Batch(cb.unbind()))
        } else if let Some(cb) = objectives_fn {
            Ok(Self::Single(cb.unbind()))
        } else {
            Err(PyValueError::new_err(
                "Provide one of objectives_expr, objectives_batch, or objectives",
            ))
        }
    }

    fn from_py_real(
        n_genes: usize,
        parallel_threshold: usize,
        objectives_expr: Option<Vec<Bound<'_, PyAny>>>,
        objectives_batch: Option<Bound<'_, PyAny>>,
        objectives_fn: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if let Some(expr_objs) = objectives_expr {
            if expr_objs.is_empty() {
                return Err(PyValueError::new_err("objectives_expr cannot be empty"));
            }
            let mut exprs = Vec::with_capacity(expr_objs.len());
            for obj in expr_objs {
                exprs.push(CompiledExpr::from_py_real(&obj, n_genes)?);
            }
            Ok(Self::Expr {
                exprs,
                par_threshold: parallel_threshold,
            })
        } else if let Some(cb) = objectives_batch {
            Ok(Self::Batch(cb.unbind()))
        } else if let Some(cb) = objectives_fn {
            Ok(Self::Single(cb.unbind()))
        } else {
            Err(PyValueError::new_err(
                "Provide one of objectives_expr, objectives_batch, or objectives",
            ))
        }
    }

    fn eval_discrete(
        &self,
        py: Python<'_>,
        pop: &[i64],
        n_genes: usize,
        unique: bool,
    ) -> PyResult<Vec<Vec<f64>>> {
        if pop.is_empty() || n_genes == 0 {
            return Ok(vec![]);
        }
        let n_pop = pop.len() / n_genes;
        let mut objs = match self {
            Self::Expr {
                exprs,
                par_threshold,
            } => {
                if n_pop >= *par_threshold {
                    let mut out = vec![Vec::new(); n_pop];
                    out.par_iter_mut()
                        .zip(pop.par_chunks_exact(n_genes))
                        .for_each(|(slot, ind)| {
                            *slot = exprs.iter().map(|e| e.eval(ind)).collect();
                        });
                    out
                } else {
                    pop.chunks_exact(n_genes)
                        .map(|ind| exprs.iter().map(|e| e.eval(ind)).collect())
                        .collect()
                }
            }
            Self::Batch(cb) => {
                let py_pop: Vec<Vec<i64>> = pop.chunks_exact(n_genes).map(|c| c.to_vec()).collect();
                let res = cb.bind(py).call1((py_pop,))?.extract::<Vec<Vec<f64>>>()?;
                if res.len() != n_pop {
                    return Err(PyValueError::new_err(format!(
                        "objectives_batch returned {} rows, expected {n_pop}",
                        res.len()
                    )));
                }
                res
            }
            Self::Single(cb) => {
                let bound = cb.bind(py);
                let mut out = Vec::with_capacity(n_pop);
                for chunk in pop.chunks_exact(n_genes) {
                    out.push(bound.call1((chunk.to_vec(),))?.extract::<Vec<f64>>()?);
                }
                out
            }
        };

        if unique {
            for (idx, chunk) in pop.chunks_exact(n_genes).enumerate() {
                if crate::has_duplicates(chunk) {
                    for v in &mut objs[idx] {
                        *v = f64::NEG_INFINITY;
                    }
                }
            }
        }
        Ok(objs)
    }

    fn eval_real(&self, py: Python<'_>, pop: &[f64], n_genes: usize) -> PyResult<Vec<Vec<f64>>> {
        if pop.is_empty() || n_genes == 0 {
            return Ok(vec![]);
        }
        let n_pop = pop.len() / n_genes;
        match self {
            Self::Expr {
                exprs,
                par_threshold,
            } => {
                if n_pop >= *par_threshold {
                    let mut out = vec![Vec::new(); n_pop];
                    out.par_iter_mut()
                        .zip(pop.par_chunks_exact(n_genes))
                        .for_each(|(slot, ind)| {
                            *slot = exprs.iter().map(|e| e.eval_f64(ind)).collect();
                        });
                    Ok(out)
                } else {
                    Ok(pop
                        .chunks_exact(n_genes)
                        .map(|ind| exprs.iter().map(|e| e.eval_f64(ind)).collect())
                        .collect())
                }
            }
            Self::Batch(cb) => {
                let py_pop: Vec<Vec<f64>> = pop.chunks_exact(n_genes).map(|c| c.to_vec()).collect();
                let res = cb.bind(py).call1((py_pop,))?.extract::<Vec<Vec<f64>>>()?;
                if res.len() != n_pop {
                    return Err(PyValueError::new_err(format!(
                        "objectives_batch returned {} rows, expected {n_pop}",
                        res.len()
                    )));
                }
                Ok(res)
            }
            Self::Single(cb) => {
                let bound = cb.bind(py);
                let mut out = Vec::with_capacity(n_pop);
                for chunk in pop.chunks_exact(n_genes) {
                    out.push(bound.call1((chunk.to_vec(),))?.extract::<Vec<f64>>()?);
                }
                Ok(out)
            }
        }
    }
}

#[inline]
fn dominates(a: &[f64], b: &[f64]) -> bool {
    let mut strictly_better = false;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x < y {
            return false;
        }
        if x > y {
            strictly_better = true;
        }
    }
    strictly_better
}

#[inline]
fn constrained_dominates(a: &[f64], cv_a: f64, b: &[f64], cv_b: f64) -> bool {
    let feas_a = cv_a <= 0.0;
    let feas_b = cv_b <= 0.0;
    match (feas_a, feas_b) {
        (true, false) => true,
        (false, true) => false,
        (false, false) => cv_a < cv_b,
        (true, true) => dominates(a, b),
    }
}

pub(crate) fn non_dominated_sort(
    objs: &[Vec<f64>],
    cvs: Option<&[f64]>,
) -> (Vec<Vec<usize>>, Vec<usize>) {
    let n = objs.len();
    let mut dom_count = vec![0usize; n];
    let mut dom_list = vec![Vec::<usize>::new(); n];
    let mut ranks = vec![0usize; n];
    let mut fronts = vec![Vec::<usize>::new()];

    for p in 0..n {
        for q in (p + 1)..n {
            let (p_dom_q, q_dom_p) = match cvs {
                Some(cv) => (
                    constrained_dominates(&objs[p], cv[p], &objs[q], cv[q]),
                    constrained_dominates(&objs[q], cv[q], &objs[p], cv[p]),
                ),
                None => (dominates(&objs[p], &objs[q]), dominates(&objs[q], &objs[p])),
            };
            if p_dom_q {
                dom_list[p].push(q);
                dom_count[q] += 1;
            } else if q_dom_p {
                dom_list[q].push(p);
                dom_count[p] += 1;
            }
        }
        if dom_count[p] == 0 {
            ranks[p] = 0;
            fronts[0].push(p);
        }
    }

    let mut i = 0;
    while i < fronts.len() && !fronts[i].is_empty() {
        let mut next = Vec::new();
        for &p in &fronts[i] {
            for &q in &dom_list[p] {
                dom_count[q] -= 1;
                if dom_count[q] == 0 {
                    ranks[q] = i + 1;
                    next.push(q);
                }
            }
        }
        if next.is_empty() {
            break;
        }
        fronts.push(next);
        i += 1;
    }

    (fronts, ranks)
}

fn crowding_distance(front: &[usize], objs: &[Vec<f64>]) -> Vec<f64> {
    let k = front.len();
    let mut dist = vec![0.0f64; k];
    if k <= 2 {
        dist.fill(f64::INFINITY);
        return dist;
    }
    let n_obj = objs[front[0]].len();
    let mut order: Vec<usize> = (0..k).collect();
    #[allow(clippy::needless_range_loop)]
    for m in 0..n_obj {
        order.sort_by(|&a, &b| {
            objs[front[a]][m]
                .partial_cmp(&objs[front[b]][m])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        dist[order[0]] = f64::INFINITY;
        dist[order[k - 1]] = f64::INFINITY;
        let span = objs[front[order[k - 1]]][m] - objs[front[order[0]]][m];
        if span <= 0.0 || !span.is_finite() {
            continue;
        }
        for pos in 1..(k - 1) {
            dist[order[pos]] +=
                (objs[front[order[pos + 1]]][m] - objs[front[order[pos - 1]]][m]) / span;
        }
    }
    dist
}

pub(crate) fn nsga2_select_survivors(
    objs: &[Vec<f64>],
    cvs: Option<&[f64]>,
    n_keep: usize,
) -> (Vec<usize>, Vec<usize>) {
    let (fronts, _) = non_dominated_sort(objs, cvs);
    let mut kept = Vec::with_capacity(n_keep);
    let mut kept_ranks = Vec::with_capacity(n_keep);
    for (rank, front) in fronts.iter().enumerate() {
        if kept.len() + front.len() <= n_keep {
            for &idx in front {
                kept.push(idx);
                kept_ranks.push(rank);
            }
        } else {
            let need = n_keep - kept.len();
            if need > 0 {
                let dists = crowding_distance(front, objs);
                let mut local: Vec<usize> = (0..front.len()).collect();
                local.sort_by(|&a, &b| {
                    dists[b]
                        .partial_cmp(&dists[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                for &li in local.iter().take(need) {
                    kept.push(front[li]);
                    kept_ranks.push(rank);
                }
            }
            break;
        }
    }
    (kept, kept_ranks)
}

pub(crate) fn build_ref_points(
    algorithm: &str,
    n_obj: usize,
    n_partitions: usize,
) -> PyResult<Option<Vec<Vec<f64>>>> {
    if algorithm == "nsga3" {
        if n_partitions == 0 {
            return Err(PyValueError::new_err("n_partitions must be >= 1"));
        }
        Ok(Some(crate::nsga3::das_dennis(n_obj, n_partitions)))
    } else if algorithm == "nsga2" || algorithm == "moead" {
        Ok(None)
    } else {
        Err(PyValueError::new_err(format!(
            "Unsupported multi-objective algorithm: {algorithm:?}"
        )))
    }
}

pub(crate) fn moead_weights_and_neighbors(
    rng: &mut fastrand::Rng,
    n_pop: usize,
    n_obj: usize,
) -> (Vec<Vec<f64>>, Vec<Vec<usize>>) {
    let mut weights = Vec::with_capacity(n_pop);
    if n_obj == 2 {
        for i in 0..n_pop {
            let t = if n_pop > 1 {
                i as f64 / (n_pop - 1) as f64
            } else {
                0.5
            };
            weights.push(vec![t, 1.0 - t]);
        }
    } else {
        let mut h = 1usize;
        loop {
            let cand = crate::nsga3::das_dennis(n_obj, h);
            if cand.len() >= n_pop || h >= 20 {
                for w in cand.into_iter().take(n_pop) {
                    weights.push(w);
                }
                break;
            }
            h += 1;
        }
        while weights.len() < n_pop {
            let mut w: Vec<f64> = (0..n_obj).map(|_| rng.f64().max(1e-6)).collect();
            let s: f64 = w.iter().sum();
            for v in &mut w {
                *v /= s;
            }
            weights.push(w);
        }
    }
    let t_nb = (n_pop / 5).clamp(2, 20).min(n_pop);
    let mut neighbors = Vec::with_capacity(n_pop);
    for i in 0..n_pop {
        let mut dists: Vec<(f64, usize)> = (0..n_pop)
            .map(|j| {
                let d: f64 = weights[i]
                    .iter()
                    .zip(&weights[j])
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum();
                (d, j)
            })
            .collect();
        dists.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        neighbors.push(dists.into_iter().take(t_nb).map(|(_, idx)| idx).collect());
    }
    (weights, neighbors)
}

#[inline]
fn moead_tchebycheff(obj: &[f64], w: &[f64], ideal: &[f64]) -> f64 {
    w.iter()
        .enumerate()
        .map(|(k, &wk)| wk.max(1e-6) * (ideal[k] - obj[k]).max(0.0))
        .fold(0.0_f64, f64::max)
}

#[inline]
fn moead_better(
    obj_a: &[f64],
    cv_a: f64,
    obj_b: &[f64],
    cv_b: f64,
    w: &[f64],
    ideal: &[f64],
) -> bool {
    match (cv_a <= 0.0, cv_b <= 0.0) {
        (true, false) => true,
        (false, true) => false,
        (false, false) => cv_a < cv_b,
        (true, true) => moead_tchebycheff(obj_a, w, ideal) < moead_tchebycheff(obj_b, w, ideal),
    }
}

pub(crate) fn moead_init_ideal(objs: &[Vec<f64>], cvs: &[f64], n_obj: usize) -> Vec<f64> {
    let mut ideal = vec![f64::NEG_INFINITY; n_obj];
    let has_feas = !cvs.is_empty() && cvs.iter().any(|&c| c <= 0.0);
    for (i, row) in objs.iter().enumerate() {
        if has_feas && cvs[i] > 0.0 {
            continue;
        }
        for (k, &v) in row.iter().enumerate() {
            if v > ideal[k] {
                ideal[k] = v;
            }
        }
    }
    ideal
}

pub(crate) fn moead_update_ideal(ideal: &mut [f64], objs: &[Vec<f64>], cvs: &[f64]) {
    let has_feas = cvs.is_empty() || cvs.iter().any(|&c| c <= 0.0);
    for (i, row) in objs.iter().enumerate() {
        if has_feas && !cvs.is_empty() && cvs[i] > 0.0 {
            continue;
        }
        for (k, &v) in row.iter().enumerate() {
            if v > ideal[k] {
                ideal[k] = v;
            }
        }
    }
}

pub(crate) fn moead_pick_parents(
    rng: &mut fastrand::Rng,
    nb: &[usize],
    n_pop: usize,
) -> (usize, usize) {
    if rng.f64() < 0.9 && !nb.is_empty() {
        (nb[rng.usize(..nb.len())], nb[rng.usize(..nb.len())])
    } else {
        (rng.usize(..n_pop), rng.usize(..n_pop))
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn moead_replace_neighbors<T: Copy>(
    rng: &mut fastrand::Rng,
    pop: &mut [T],
    objs: &mut [Vec<f64>],
    cvs: &mut [f64],
    off: &[T],
    off_objs: &[Vec<f64>],
    off_cvs: &[f64],
    n_genes: usize,
    weights: &[Vec<f64>],
    neighbors: &[Vec<usize>],
    ideal: &mut [f64],
    has_c: bool,
) {
    moead_update_ideal(ideal, off_objs, off_cvs);
    let n_children = off_objs.len();
    for i in 0..n_children {
        let nb = &neighbors[i % neighbors.len()];
        let mut order = nb.to_vec();
        rng.shuffle(&mut order);
        let c_cv = if has_c { off_cvs[i] } else { 0.0 };
        let mut replaced = 0usize;
        for j in order {
            let p_cv = if has_c { cvs[j] } else { 0.0 };
            if moead_better(&off_objs[i], c_cv, &objs[j], p_cv, &weights[j], ideal) {
                pop[j * n_genes..(j + 1) * n_genes]
                    .copy_from_slice(&off[i * n_genes..(i + 1) * n_genes]);
                objs[j] = off_objs[i].clone();
                if has_c {
                    cvs[j] = c_cv;
                }
                replaced += 1;
                if replaced >= 2 {
                    break;
                }
            }
        }
    }
}

pub(crate) fn select_nsga_survivors(
    rng: &mut fastrand::Rng,
    objs: &[Vec<f64>],
    cvs: Option<&[f64]>,
    n_keep: usize,
    ref_points: Option<&[Vec<f64>]>,
) -> (Vec<usize>, Vec<usize>) {
    match ref_points {
        Some(rp) => crate::nsga3::nsga3_select_survivors(rng, objs, cvs, n_keep, rp),
        None => nsga2_select_survivors(objs, cvs, n_keep),
    }
}

#[inline]
pub(crate) fn nsga2_tournament(rng: &mut fastrand::Rng, ranks: &[usize], crowd: &[f64]) -> usize {
    let n = ranks.len();
    let a = rng.usize(..n);
    let b = rng.usize(..n);
    if ranks[a] < ranks[b] {
        a
    } else if ranks[b] < ranks[a] {
        b
    } else if crowd[a] >= crowd[b] {
        a
    } else {
        b
    }
}

pub(crate) fn compute_ranks_and_crowd(
    objs: &[Vec<f64>],
    cvs: Option<&[f64]>,
) -> (Vec<usize>, Vec<f64>) {
    let (fronts, ranks) = non_dominated_sort(objs, cvs);
    let mut crowd = vec![0.0f64; objs.len()];
    for front in fronts {
        let d = crowding_distance(&front, objs);
        for (idx, val) in front.into_iter().zip(d) {
            crowd[idx] = val;
        }
    }
    (ranks, crowd)
}

type Nsga2Result<T> = (Vec<Vec<T>>, Vec<Vec<f64>>, Vec<usize>, Option<Vec<f64>>);

#[inline]
pub(crate) fn negate_objs(objs: &mut [Vec<f64>]) {
    for row in objs {
        for v in row.iter_mut() {
            *v = -*v;
        }
    }
}

#[pyfunction]
#[pyo3(signature = (
    slots,
    n_pop,
    n_gen,
    n_breed,
    n_mutate,
    unique,
    crossover,
    max_swaps,
    seed,
    parallel_threshold,
    objectives_expr,
    objectives_batch,
    objectives_fn,
    on_generation=None,
    constraints_expr=None,
    constraints_batch=None,
    constraints_fn=None,
    initial_population=None,
    minimize=false,
    eq_constraints_expr=None,
    eq_constraints_batch=None,
    eq_constraints_fn=None,
    eq_tol=1e-6,
    repair=None,
    algorithm="nsga2".to_string(),
    n_partitions=12,
    max_time=None,
    max_evals=None,
    eliminate_duplicates=false,
))]
#[allow(clippy::too_many_arguments)]
pub fn run_discrete_nsga2(
    py: Python<'_>,
    slots: Vec<Vec<i64>>,
    n_pop: usize,
    n_gen: usize,
    n_breed: usize,
    n_mutate: usize,
    unique: bool,
    crossover: String,
    max_swaps: usize,
    seed: Option<u64>,
    parallel_threshold: usize,
    objectives_expr: Option<Vec<Bound<'_, PyAny>>>,
    objectives_batch: Option<Bound<'_, PyAny>>,
    objectives_fn: Option<Bound<'_, PyAny>>,
    on_generation: Option<Bound<'_, PyAny>>,
    constraints_expr: Option<Vec<Bound<'_, PyAny>>>,
    constraints_batch: Option<Bound<'_, PyAny>>,
    constraints_fn: Option<Bound<'_, PyAny>>,
    initial_population: Option<Vec<Vec<i64>>>,
    minimize: bool,
    eq_constraints_expr: Option<Vec<Bound<'_, PyAny>>>,
    eq_constraints_batch: Option<Bound<'_, PyAny>>,
    eq_constraints_fn: Option<Bound<'_, PyAny>>,
    eq_tol: f64,
    repair: Option<Bound<'_, PyAny>>,
    algorithm: String,
    n_partitions: usize,
    max_time: Option<f64>,
    max_evals: Option<usize>,
    eliminate_duplicates: bool,
) -> PyResult<Nsga2Result<i64>> {
    if n_pop == 0 {
        return Err(PyValueError::new_err("n_pop must be >= 1"));
    }
    if slots.is_empty() {
        return Err(PyValueError::new_err("slots cannot be empty"));
    }
    for (j, s) in slots.iter().enumerate() {
        if s.is_empty() {
            return Err(PyValueError::new_err(format!("slot {j} cannot be empty")));
        }
    }
    let scorer = MultiScorer::from_py_discrete(
        &slots,
        parallel_threshold,
        objectives_expr,
        objectives_batch,
        objectives_fn,
    )?;
    let constraint_scorer = ConstraintScorer::from_py_discrete(
        &slots,
        parallel_threshold,
        constraints_expr,
        constraints_batch,
        constraints_fn,
        eq_constraints_expr,
        eq_constraints_batch,
        eq_constraints_fn,
        eq_tol,
    )?;
    let repair_py = repair.map(|r| r.unbind());
    let n_genes = slots.len();
    let mut rng = crate::make_rng(seed);
    let mut pop = crate::seed_discrete_pop(
        &mut rng,
        &slots,
        n_pop,
        unique,
        parallel_threshold,
        initial_population,
    )?;
    crate::repair_discrete_pop(py, repair_py.as_ref(), &mut pop, n_genes)?;
    let mut objs = scorer.eval_discrete(py, &pop, n_genes, unique)?;
    let n_obj = objs.first().map(|r| r.len()).unwrap_or(0);
    let ref_points = build_ref_points(&algorithm, n_obj, n_partitions)?;
    if minimize {
        negate_objs(&mut objs);
    }
    let mut cvs = match &constraint_scorer {
        Some(cs) => cs.eval_discrete(py, &pop, n_genes)?,
        None => vec![],
    };
    let start_time = std::time::Instant::now();
    let mut eval_count = pop.len() / n_genes;
    let is_moead = algorithm == "moead";
    let (weights, neighbors) = if is_moead {
        moead_weights_and_neighbors(&mut rng, n_pop, n_obj)
    } else {
        (vec![], vec![])
    };
    let mut ideal = if is_moead {
        moead_init_ideal(&objs, &cvs, n_obj)
    } else {
        vec![]
    };
    let (mut ranks, mut crowd) =
        compute_ranks_and_crowd(&objs, constraint_scorer.as_ref().map(|_| cvs.as_slice()));

    let mut child = vec![0i64; n_genes];
    for g in 0..n_gen {
        if let Some(limit) = max_evals {
            if eval_count >= limit {
                break;
            }
        }
        if let Some(limit) = max_time {
            if start_time.elapsed().as_secs_f64() >= limit {
                break;
            }
        }
        if is_moead {
            let cur_n = pop.len() / n_genes;
            let mut off = Vec::with_capacity(cur_n * n_genes);
            for i in 0..cur_n {
                let (i1, i2) = moead_pick_parents(&mut rng, &neighbors[i % neighbors.len()], cur_n);
                let p1 = &pop[i1 * n_genes..(i1 + 1) * n_genes];
                let p2 = &pop[i2 * n_genes..(i2 + 1) * n_genes];
                let before = off.len();
                crate::crossover_discrete_pair(
                    &mut rng, p1, p2, &slots, unique, &crossover, &mut child, &mut off,
                );
                off.truncate(before + n_genes);
                if rng.f64() < 0.5 && n_genes > 0 {
                    let pos = rng.usize(..n_genes);
                    if unique {
                        if n_genes >= 2 {
                            let pos2 = rng.usize(..n_genes);
                            off.swap(before + pos, before + pos2);
                        }
                    } else {
                        let slot = &slots[pos];
                        off[before + pos] = slot[rng.usize(..slot.len())];
                    }
                }
            }
            crate::repair_discrete_pop(py, repair_py.as_ref(), &mut off, n_genes)?;
            eval_count += off.len() / n_genes;
            let mut off_objs = scorer.eval_discrete(py, &off, n_genes, unique)?;
            if minimize {
                negate_objs(&mut off_objs);
            }
            let off_cvs = match &constraint_scorer {
                Some(cs) => cs.eval_discrete(py, &off, n_genes)?,
                None => vec![],
            };
            moead_replace_neighbors(
                &mut rng,
                &mut pop,
                &mut objs,
                &mut cvs,
                &off,
                &off_objs,
                &off_cvs,
                n_genes,
                &weights,
                &neighbors,
                &mut ideal,
                constraint_scorer.is_some(),
            );
            if on_generation.is_some() || g + 1 == n_gen {
                (ranks, crowd) = compute_ranks_and_crowd(
                    &objs,
                    constraint_scorer.as_ref().map(|_| cvs.as_slice()),
                );
            }
            if let Some(ref cb) = on_generation {
                let front_size = ranks.iter().filter(|&&r| r == 0).count();
                if cb.call1((g, front_size))?.is_truthy().ok() == Some(false) {
                    break;
                }
            }
            continue;
        }
        let cur_n = pop.len() / n_genes;
        let mut combined = Vec::with_capacity((cur_n + n_breed + n_mutate) * n_genes);
        combined.extend_from_slice(&pop);

        for _ in 0..n_breed {
            let i1 = nsga2_tournament(&mut rng, &ranks, &crowd);
            let i2 = nsga2_tournament(&mut rng, &ranks, &crowd);
            let p1 = &pop[i1 * n_genes..(i1 + 1) * n_genes];
            let p2 = &pop[i2 * n_genes..(i2 + 1) * n_genes];
            crate::crossover_discrete_pair(
                &mut rng,
                p1,
                p2,
                &slots,
                unique,
                &crossover,
                &mut child,
                &mut combined,
            );
        }
        crate::mutate_pop(&mut rng, &mut combined, &slots, n_mutate, max_swaps, unique);
        crate::repair_discrete_pop(py, repair_py.as_ref(), &mut combined, n_genes)?;
        if eliminate_duplicates {
            crate::dedup_flat_slice(&mut combined, n_genes, |c| c.to_vec());
        }
        eval_count += combined.len() / n_genes;

        let mut all_objs = scorer.eval_discrete(py, &combined, n_genes, unique)?;
        if minimize {
            negate_objs(&mut all_objs);
        }
        let all_cvs = match &constraint_scorer {
            Some(cs) => cs.eval_discrete(py, &combined, n_genes)?,
            None => vec![],
        };
        let (kept, _) = select_nsga_survivors(
            &mut rng,
            &all_objs,
            constraint_scorer.as_ref().map(|_| all_cvs.as_slice()),
            n_pop,
            ref_points.as_deref(),
        );
        let mut next_pop = Vec::with_capacity(kept.len() * n_genes);
        let mut next_objs = Vec::with_capacity(kept.len());
        let mut next_cvs = Vec::with_capacity(if constraint_scorer.is_some() {
            kept.len()
        } else {
            0
        });
        for idx in kept {
            next_pop.extend_from_slice(&combined[idx * n_genes..(idx + 1) * n_genes]);
            next_objs.push(all_objs[idx].clone());
            if constraint_scorer.is_some() {
                next_cvs.push(all_cvs[idx]);
            }
        }
        pop = next_pop;
        objs = next_objs;
        cvs = next_cvs;
        (ranks, crowd) =
            compute_ranks_and_crowd(&objs, constraint_scorer.as_ref().map(|_| cvs.as_slice()));
        if let Some(ref cb) = on_generation {
            let front_size = ranks.iter().filter(|&&r| r == 0).count();
            if cb.call1((g, front_size))?.is_truthy().ok() == Some(false) {
                break;
            }
        }
    }

    if minimize {
        negate_objs(&mut objs);
    }
    let individuals: Vec<Vec<i64>> = pop.chunks_exact(n_genes).map(|c| c.to_vec()).collect();
    Ok((individuals, objs, ranks, constraint_scorer.map(|_| cvs)))
}

#[pyfunction]
#[pyo3(signature = (
    bounds,
    n_pop,
    n_gen,
    n_breed,
    n_mutate,
    crossover,
    mutation_sigma,
    seed,
    parallel_threshold,
    objectives_expr,
    objectives_batch,
    objectives_fn,
    on_generation=None,
    constraints_expr=None,
    constraints_batch=None,
    constraints_fn=None,
    mutation="gaussian".to_string(),
    initial_population=None,
    minimize=false,
    eq_constraints_expr=None,
    eq_constraints_batch=None,
    eq_constraints_fn=None,
    eq_tol=1e-6,
    repair=None,
    algorithm="nsga2".to_string(),
    n_partitions=12,
    max_time=None,
    max_evals=None,
    eliminate_duplicates=false,
))]
#[allow(clippy::too_many_arguments)]
pub fn run_continuous_nsga2(
    py: Python<'_>,
    bounds: Vec<(f64, f64)>,
    n_pop: usize,
    n_gen: usize,
    n_breed: usize,
    n_mutate: usize,
    crossover: String,
    mutation_sigma: f64,
    seed: Option<u64>,
    parallel_threshold: usize,
    objectives_expr: Option<Vec<Bound<'_, PyAny>>>,
    objectives_batch: Option<Bound<'_, PyAny>>,
    objectives_fn: Option<Bound<'_, PyAny>>,
    on_generation: Option<Bound<'_, PyAny>>,
    constraints_expr: Option<Vec<Bound<'_, PyAny>>>,
    constraints_batch: Option<Bound<'_, PyAny>>,
    constraints_fn: Option<Bound<'_, PyAny>>,
    mutation: String,
    initial_population: Option<Vec<Vec<f64>>>,
    minimize: bool,
    eq_constraints_expr: Option<Vec<Bound<'_, PyAny>>>,
    eq_constraints_batch: Option<Bound<'_, PyAny>>,
    eq_constraints_fn: Option<Bound<'_, PyAny>>,
    eq_tol: f64,
    repair: Option<Bound<'_, PyAny>>,
    algorithm: String,
    n_partitions: usize,
    max_time: Option<f64>,
    max_evals: Option<usize>,
    eliminate_duplicates: bool,
) -> PyResult<Nsga2Result<f64>> {
    if n_pop == 0 {
        return Err(PyValueError::new_err("n_pop must be >= 1"));
    }
    if bounds.is_empty() {
        return Err(PyValueError::new_err("bounds cannot be empty"));
    }
    for (j, &(lo, hi)) in bounds.iter().enumerate() {
        if !lo.is_finite() || !hi.is_finite() || lo >= hi {
            return Err(PyValueError::new_err(format!(
                "invalid bounds at index {j}: ({lo}, {hi})"
            )));
        }
    }
    let n_genes = bounds.len();
    let scorer = MultiScorer::from_py_real(
        n_genes,
        parallel_threshold,
        objectives_expr,
        objectives_batch,
        objectives_fn,
    )?;
    let constraint_scorer = ConstraintScorer::from_py_real(
        n_genes,
        parallel_threshold,
        constraints_expr,
        constraints_batch,
        constraints_fn,
        eq_constraints_expr,
        eq_constraints_batch,
        eq_constraints_fn,
        eq_tol,
    )?;
    let repair_py = repair.map(|r| r.unbind());
    let mut rng = crate::make_rng(seed);
    let mut pop = crate::real::seed_real_pop(
        &mut rng,
        &bounds,
        n_pop,
        parallel_threshold,
        initial_population,
    )?;
    crate::repair_real_pop(py, repair_py.as_ref(), &mut pop, &bounds)?;
    let mut objs = scorer.eval_real(py, &pop, n_genes)?;
    let n_obj = objs.first().map(|r| r.len()).unwrap_or(0);
    let ref_points = build_ref_points(&algorithm, n_obj, n_partitions)?;
    if minimize {
        negate_objs(&mut objs);
    }
    let mut cvs = match &constraint_scorer {
        Some(cs) => cs.eval_real(py, &pop, n_genes)?,
        None => vec![],
    };
    let start_time = std::time::Instant::now();
    let mut eval_count = pop.len() / n_genes;
    let is_moead = algorithm == "moead";
    let (weights, neighbors) = if is_moead {
        moead_weights_and_neighbors(&mut rng, n_pop, n_obj)
    } else {
        (vec![], vec![])
    };
    let mut ideal = if is_moead {
        moead_init_ideal(&objs, &cvs, n_obj)
    } else {
        vec![]
    };
    let (mut ranks, mut crowd) =
        compute_ranks_and_crowd(&objs, constraint_scorer.as_ref().map(|_| cvs.as_slice()));

    for g in 0..n_gen {
        if let Some(limit) = max_evals {
            if eval_count >= limit {
                break;
            }
        }
        if let Some(limit) = max_time {
            if start_time.elapsed().as_secs_f64() >= limit {
                break;
            }
        }
        if is_moead {
            let cur_n = pop.len() / n_genes;
            let mut off = Vec::with_capacity(cur_n * n_genes);
            for i in 0..cur_n {
                let (i1, i2) = moead_pick_parents(&mut rng, &neighbors[i % neighbors.len()], cur_n);
                let p1 = &pop[i1 * n_genes..(i1 + 1) * n_genes];
                let p2 = &pop[i2 * n_genes..(i2 + 1) * n_genes];
                let before = off.len();
                crate::real::crossover_real_pair(&mut rng, p1, p2, &bounds, &crossover, &mut off);
                off.truncate(before + n_genes);
                for (j, &(lo, hi)) in bounds.iter().enumerate() {
                    if rng.f64() < 1.0 / (n_genes as f64).max(1.0) {
                        let span = hi - lo;
                        let u = rng.f64();
                        let delta = if u < 0.5 {
                            (2.0 * u).powf(1.0 / 21.0) - 1.0
                        } else {
                            1.0 - (2.0 * (1.0 - u)).powf(1.0 / 21.0)
                        };
                        off[before + j] = (off[before + j] + delta * span).clamp(lo, hi);
                    }
                }
            }
            crate::repair_real_pop(py, repair_py.as_ref(), &mut off, &bounds)?;
            eval_count += off.len() / n_genes;
            let mut off_objs = scorer.eval_real(py, &off, n_genes)?;
            if minimize {
                negate_objs(&mut off_objs);
            }
            let off_cvs = match &constraint_scorer {
                Some(cs) => cs.eval_real(py, &off, n_genes)?,
                None => vec![],
            };
            moead_replace_neighbors(
                &mut rng,
                &mut pop,
                &mut objs,
                &mut cvs,
                &off,
                &off_objs,
                &off_cvs,
                n_genes,
                &weights,
                &neighbors,
                &mut ideal,
                constraint_scorer.is_some(),
            );
            if on_generation.is_some() || g + 1 == n_gen {
                (ranks, crowd) = compute_ranks_and_crowd(
                    &objs,
                    constraint_scorer.as_ref().map(|_| cvs.as_slice()),
                );
            }
            if let Some(ref cb) = on_generation {
                let front_size = ranks.iter().filter(|&&r| r == 0).count();
                if cb.call1((g, front_size))?.is_truthy().ok() == Some(false) {
                    break;
                }
            }
            continue;
        }
        let cur_n = pop.len() / n_genes;
        let mut combined = Vec::with_capacity((cur_n + n_breed + n_mutate) * n_genes);
        combined.extend_from_slice(&pop);

        for _ in 0..n_breed {
            let i1 = nsga2_tournament(&mut rng, &ranks, &crowd);
            let i2 = nsga2_tournament(&mut rng, &ranks, &crowd);
            let p1 = &pop[i1 * n_genes..(i1 + 1) * n_genes];
            let p2 = &pop[i2 * n_genes..(i2 + 1) * n_genes];
            crate::real::crossover_real_pair(&mut rng, p1, p2, &bounds, &crossover, &mut combined);
        }
        crate::real::mutate_real_pop(
            &mut rng,
            &mut combined,
            &bounds,
            n_mutate,
            mutation_sigma,
            &mutation,
        );
        crate::repair_real_pop(py, repair_py.as_ref(), &mut combined, &bounds)?;
        if eliminate_duplicates {
            crate::dedup_flat_slice(&mut combined, n_genes, |c| {
                c.iter().map(|v| v.to_bits()).collect::<Vec<u64>>()
            });
        }
        eval_count += combined.len() / n_genes;

        let mut all_objs = scorer.eval_real(py, &combined, n_genes)?;
        if minimize {
            negate_objs(&mut all_objs);
        }
        let all_cvs = match &constraint_scorer {
            Some(cs) => cs.eval_real(py, &combined, n_genes)?,
            None => vec![],
        };
        let (kept, _) = select_nsga_survivors(
            &mut rng,
            &all_objs,
            constraint_scorer.as_ref().map(|_| all_cvs.as_slice()),
            n_pop,
            ref_points.as_deref(),
        );
        let mut next_pop = Vec::with_capacity(kept.len() * n_genes);
        let mut next_objs = Vec::with_capacity(kept.len());
        let mut next_cvs = Vec::with_capacity(if constraint_scorer.is_some() {
            kept.len()
        } else {
            0
        });
        for idx in kept {
            next_pop.extend_from_slice(&combined[idx * n_genes..(idx + 1) * n_genes]);
            next_objs.push(all_objs[idx].clone());
            if constraint_scorer.is_some() {
                next_cvs.push(all_cvs[idx]);
            }
        }
        pop = next_pop;
        objs = next_objs;
        cvs = next_cvs;
        (ranks, crowd) =
            compute_ranks_and_crowd(&objs, constraint_scorer.as_ref().map(|_| cvs.as_slice()));
        if let Some(ref cb) = on_generation {
            let front_size = ranks.iter().filter(|&&r| r == 0).count();
            if cb.call1((g, front_size))?.is_truthy().ok() == Some(false) {
                break;
            }
        }
    }

    if minimize {
        negate_objs(&mut objs);
    }
    let individuals: Vec<Vec<f64>> = pop.chunks_exact(n_genes).map(|c| c.to_vec()).collect();
    Ok((individuals, objs, ranks, constraint_scorer.map(|_| cvs)))
}

fn hv_recursive(pts: &mut [&[f64]], m: usize) -> f64 {
    if pts.is_empty() {
        return 0.0;
    }
    if m == 1 {
        return pts.iter().map(|p| p[0]).fold(0.0_f64, f64::max);
    }
    if m == 2 {
        pts.sort_unstable_by(|a, b| b[0].total_cmp(&a[0]));
        let mut hv = 0.0;
        let mut max_y = 0.0;
        for p in pts.iter() {
            if p[1] > max_y {
                hv += p[0] * (p[1] - max_y);
                max_y = p[1];
            }
        }
        return hv;
    }
    pts.sort_unstable_by(|a, b| a[m - 1].total_cmp(&b[m - 1]));
    let mut hv = 0.0;
    let mut prev_z = 0.0;
    for i in 0..pts.len() {
        let z = pts[i][m - 1];
        let dz = z - prev_z;
        if dz > 0.0 {
            let mut sub: Vec<&[f64]> = pts[i..].to_vec();
            hv += dz * hv_recursive(&mut sub, m - 1);
            prev_z = z;
        }
    }
    hv
}

#[pyfunction]
pub fn compute_hypervolume(
    objs: Vec<Vec<f64>>,
    ref_point: Vec<f64>,
    minimize: bool,
) -> PyResult<f64> {
    if objs.is_empty() {
        return Ok(0.0);
    }
    let m = objs[0].len();
    if ref_point.len() != m {
        return Err(PyValueError::new_err(format!(
            "ref_point length ({}) must match objective count ({m})",
            ref_point.len()
        )));
    }
    let r: Vec<f64> = ref_point
        .iter()
        .map(|&v| if minimize { -v } else { v })
        .collect();
    let shifted: Vec<Vec<f64>> = objs
        .iter()
        .filter_map(|row| {
            let s: Vec<f64> = row
                .iter()
                .enumerate()
                .map(|(k, &v)| (if minimize { -v } else { v }) - r[k])
                .collect();
            if s.iter().all(|&v| v > 0.0) {
                Some(s)
            } else {
                None
            }
        })
        .collect();
    let mut refs: Vec<&[f64]> = shifted.iter().map(|v| v.as_slice()).collect();
    Ok(hv_recursive(&mut refs, m))
}
