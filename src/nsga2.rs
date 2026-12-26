use std::ffi::c_void;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyCapsule;
use rayon::prelude::*;

use crate::constraints::ConstraintScorer;
use crate::expr::CompiledMultiExpr;

const MULTI_CAPSULE_NAME: &[u8] = b"gars.multi_batch_scorer\0";
const REAL_MULTI_CAPSULE_NAME: &[u8] = b"gars.real_multi_batch_scorer\0";

type DiscreteMultiScorerFn = unsafe extern "C" fn(
    rows: *const i64,
    n_pop: usize,
    n_genes: usize,
    n_obj: usize,
    out_objs: *mut f64,
    user_data: *const c_void,
);

type RealMultiScorerFn = unsafe extern "C" fn(
    rows: *const f64,
    n_pop: usize,
    n_genes: usize,
    n_obj: usize,
    out_objs: *mut f64,
    user_data: *const c_void,
);

#[repr(C)]
struct RawDiscreteMultiCapsule {
    func: Option<DiscreteMultiScorerFn>,
    user_data: usize,
    n_obj: usize,
}

#[repr(C)]
struct RawRealMultiCapsule {
    func: Option<RealMultiScorerFn>,
    user_data: usize,
    n_obj: usize,
}

enum MultiScorer {
    DiscreteCapsule {
        func: DiscreteMultiScorerFn,
        user_data: usize,
        n_obj: usize,
        _keepalive: Py<PyAny>,
    },
    RealCapsule {
        func: RealMultiScorerFn,
        user_data: usize,
        n_obj: usize,
        _keepalive: Py<PyAny>,
    },
    Expr {
        multi: CompiledMultiExpr,
        par_threshold: usize,
    },
    Batch(Py<PyAny>),
    Single(Py<PyAny>),
}

impl MultiScorer {
    fn from_py_discrete(
        slots: &[Vec<i64>],
        parallel_threshold: usize,
        objectives_capsule: Option<Bound<'_, PyAny>>,
        objectives_expr: Option<Vec<Bound<'_, PyAny>>>,
        objectives_batch: Option<Bound<'_, PyAny>>,
        objectives_fn: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if let Some(cap_obj) = objectives_capsule {
            let cap = cap_obj.cast::<PyCapsule>()?;
            let ptr = cap
                .pointer_checked(Some(unsafe {
                    std::ffi::CStr::from_bytes_with_nul_unchecked(MULTI_CAPSULE_NAME)
                }))?
                .as_ptr() as *const RawDiscreteMultiCapsule;
            let cs = unsafe { &*ptr };
            let Some(func) = cs.func else {
                return Err(PyValueError::new_err(
                    "MultiCapsuleScorer.func cannot be null",
                ));
            };
            if cs.n_obj == 0 {
                return Err(PyValueError::new_err(
                    "MultiCapsuleScorer.n_obj must be >= 1",
                ));
            }
            Ok(Self::DiscreteCapsule {
                func,
                user_data: cs.user_data,
                n_obj: cs.n_obj,
                _keepalive: cap_obj.unbind(),
            })
        } else if let Some(expr_objs) = objectives_expr {
            if expr_objs.is_empty() {
                return Err(PyValueError::new_err("objectives_expr cannot be empty"));
            }
            let multi = CompiledMultiExpr::from_py(expr_objs, slots)?;
            Ok(Self::Expr {
                multi,
                par_threshold: parallel_threshold,
            })
        } else if let Some(cb) = objectives_batch {
            Ok(Self::Batch(cb.unbind()))
        } else if let Some(cb) = objectives_fn {
            Ok(Self::Single(cb.unbind()))
        } else {
            Err(PyValueError::new_err(
                "Provide one of objectives_capsule, objectives_expr, objectives_batch, or objectives",
            ))
        }
    }

    fn from_py_real(
        n_genes: usize,
        parallel_threshold: usize,
        objectives_capsule: Option<Bound<'_, PyAny>>,
        objectives_expr: Option<Vec<Bound<'_, PyAny>>>,
        objectives_batch: Option<Bound<'_, PyAny>>,
        objectives_fn: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if let Some(cap_obj) = objectives_capsule {
            let cap = cap_obj.cast::<PyCapsule>()?;
            let ptr = cap
                .pointer_checked(Some(unsafe {
                    std::ffi::CStr::from_bytes_with_nul_unchecked(REAL_MULTI_CAPSULE_NAME)
                }))?
                .as_ptr() as *const RawRealMultiCapsule;
            let cs = unsafe { &*ptr };
            let Some(func) = cs.func else {
                return Err(PyValueError::new_err(
                    "RealMultiCapsuleScorer.func cannot be null",
                ));
            };
            if cs.n_obj == 0 {
                return Err(PyValueError::new_err(
                    "RealMultiCapsuleScorer.n_obj must be >= 1",
                ));
            }
            Ok(Self::RealCapsule {
                func,
                user_data: cs.user_data,
                n_obj: cs.n_obj,
                _keepalive: cap_obj.unbind(),
            })
        } else if let Some(expr_objs) = objectives_expr {
            if expr_objs.is_empty() {
                return Err(PyValueError::new_err("objectives_expr cannot be empty"));
            }
            let multi = CompiledMultiExpr::from_py_real(expr_objs, n_genes)?;
            Ok(Self::Expr {
                multi,
                par_threshold: parallel_threshold,
            })
        } else if let Some(cb) = objectives_batch {
            Ok(Self::Batch(cb.unbind()))
        } else if let Some(cb) = objectives_fn {
            Ok(Self::Single(cb.unbind()))
        } else {
            Err(PyValueError::new_err(
                "Provide one of objectives_capsule, objectives_expr, objectives_batch, or objectives",
            ))
        }
    }

    fn is_expr(&self) -> bool {
        matches!(
            self,
            Self::DiscreteCapsule { .. } | Self::RealCapsule { .. } | Self::Expr { .. }
        )
    }

    fn eval_discrete(
        &self,
        py: Python<'_>,
        pop: &[i64],
        n_genes: usize,
    ) -> PyResult<Vec<Vec<f64>>> {
        if pop.is_empty() || n_genes == 0 {
            return Ok(vec![]);
        }
        let n_pop = pop.len() / n_genes;
        let objs = match self {
            Self::DiscreteCapsule {
                func,
                user_data,
                n_obj,
                ..
            } => {
                let mut flat_out = vec![0.0f64; n_pop * (*n_obj)];
                let ptr = pop.as_ptr();
                let out_ptr = flat_out.as_mut_ptr();
                let ud = *user_data as *const c_void;
                let f = *func;
                unsafe {
                    f(ptr, n_pop, n_genes, *n_obj, out_ptr, ud);
                }
                flat_out.chunks_exact(*n_obj).map(|c| c.to_vec()).collect()
            }
            Self::RealCapsule { .. } => {
                return Err(PyValueError::new_err(
                    "RealMultiCapsuleScorer cannot evaluate discrete populations",
                ));
            }
            Self::Expr {
                multi,
                par_threshold,
            } => {
                let mut out = vec![Vec::new(); n_pop];
                if multi.should_parallelize(n_pop, n_genes, *par_threshold) {
                    out.par_chunks_mut(64)
                        .zip(pop.par_chunks(64 * n_genes))
                        .for_each(|(rows_chunk, pop_chunk)| {
                            multi.eval_rows_i64(pop_chunk, n_genes, rows_chunk);
                        });
                } else {
                    multi.eval_rows_i64(pop, n_genes, &mut out);
                }
                out
            }
            Self::Batch(cb) => {
                let py_pop = crate::flat_i64_to_py_batch(py, pop, n_genes)?;
                let res_obj = cb.bind(py).call1((py_pop,))?;
                let res = crate::extract_f64_matrix(&res_obj)?;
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
                    out.push(
                        bound
                            .call1((pyo3::types::PyList::new(py, chunk)?,))?
                            .extract::<Vec<f64>>()?,
                    );
                }
                out
            }
        };

        Ok(objs)
    }

    fn eval_real(&self, py: Python<'_>, pop: &[f64], n_genes: usize) -> PyResult<Vec<Vec<f64>>> {
        if pop.is_empty() || n_genes == 0 {
            return Ok(vec![]);
        }
        let n_pop = pop.len() / n_genes;
        match self {
            Self::RealCapsule {
                func,
                user_data,
                n_obj,
                ..
            } => {
                let mut flat_out = vec![0.0f64; n_pop * (*n_obj)];
                let ptr = pop.as_ptr();
                let out_ptr = flat_out.as_mut_ptr();
                let ud = *user_data as *const c_void;
                let f = *func;
                unsafe {
                    f(ptr, n_pop, n_genes, *n_obj, out_ptr, ud);
                }
                Ok(flat_out.chunks_exact(*n_obj).map(|c| c.to_vec()).collect())
            }
            Self::DiscreteCapsule { .. } => Err(PyValueError::new_err(
                "MultiCapsuleScorer cannot evaluate continuous populations",
            )),
            Self::Expr {
                multi,
                par_threshold,
            } => {
                let mut out = vec![Vec::new(); n_pop];
                if multi.should_parallelize(n_pop, n_genes, *par_threshold) {
                    out.par_chunks_mut(64)
                        .zip(pop.par_chunks(64 * n_genes))
                        .for_each(|(rows_chunk, pop_chunk)| {
                            multi.eval_rows_f64(pop_chunk, n_genes, rows_chunk);
                        });
                } else {
                    multi.eval_rows_f64(pop, n_genes, &mut out);
                }
                Ok(out)
            }
            Self::Batch(cb) => {
                let py_pop = crate::flat_f64_to_py_batch(py, pop, n_genes)?;
                let res_obj = cb.bind(py).call1((py_pop,))?;
                let res = crate::extract_f64_matrix(&res_obj)?;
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
                    out.push(
                        bound
                            .call1((pyo3::types::PyList::new(py, chunk)?,))?
                            .extract::<Vec<f64>>()?,
                    );
                }
                Ok(out)
            }
        }
    }
}

pub(crate) fn validate_objectives(objs: &[Vec<f64>], expected_m: Option<usize>) -> PyResult<usize> {
    if objs.is_empty() {
        return Ok(expected_m.unwrap_or(0));
    }
    let m = expected_m.unwrap_or_else(|| objs[0].len());
    if m == 0 {
        return Err(PyValueError::new_err(
            "objectives must return at least 1 objective value",
        ));
    }
    for (i, row) in objs.iter().enumerate() {
        if row.len() != m {
            return Err(PyValueError::new_err(format!(
                "objectives row {i} has length {}, expected {m}",
                row.len()
            )));
        }
    }
    Ok(m)
}

#[inline]
fn norm_f64(v: f64) -> f64 {
    v + 0.0
}

#[inline]
fn front_dominates_ens(front: &[usize], q_obj: &[f64], flat: &[f64], m: usize) -> bool {
    for &s in front.iter().rev() {
        let p_obj = &flat[s * m..(s + 1) * m];
        if (1..m).all(|k| p_obj[k] >= q_obj[k]) {
            return true;
        }
    }
    false
}

pub(crate) fn non_dominated_sort(
    objs: &[Vec<f64>],
    cvs: Option<&[f64]>,
) -> (Vec<Vec<usize>>, Vec<usize>) {
    let n = objs.len();
    if n == 0 {
        return (vec![], vec![]);
    }
    let m = objs[0].len();
    let mut feas_valid: Vec<usize> = Vec::with_capacity(n);
    let mut feas_nan: Vec<usize> = Vec::new();
    let mut infeas: Vec<(f64, usize)> = Vec::new();

    for (p, row) in objs.iter().enumerate() {
        if let Some(cv_slice) = cvs {
            let raw_cv = cv_slice[p];
            let clean_cv = if raw_cv.is_nan() {
                f64::INFINITY
            } else {
                raw_cv
            };
            if clean_cv > 0.0 {
                infeas.push((clean_cv, p));
                continue;
            }
        }
        if row.iter().any(|v| v.is_nan()) {
            feas_nan.push(p);
        } else {
            feas_valid.push(p);
        }
    }

    let mut fronts: Vec<Vec<usize>> = Vec::new();
    if !feas_valid.is_empty() {
        if m == 0 {
            fronts.push(feas_valid);
        } else if m == 1 {
            feas_valid.sort_unstable_by(|&a, &b| {
                norm_f64(objs[b][0])
                    .total_cmp(&norm_f64(objs[a][0]))
                    .then_with(|| a.cmp(&b))
            });
            let mut prev_f0 = norm_f64(objs[feas_valid[0]][0]);
            fronts.push(vec![feas_valid[0]]);
            for &p in &feas_valid[1..] {
                let f0 = norm_f64(objs[p][0]);
                if f0 == prev_f0 {
                    fronts.last_mut().unwrap().push(p);
                } else {
                    prev_f0 = f0;
                    fronts.push(vec![p]);
                }
            }
        } else if m == 2 {
            let mut pts: Vec<(f64, f64, usize)> = feas_valid
                .iter()
                .map(|&p| (norm_f64(objs[p][0]), norm_f64(objs[p][1]), p))
                .collect();
            pts.sort_unstable_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| b.1.total_cmp(&a.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            let mut front_max_f2: Vec<f64> = Vec::new();
            let (mut prev_f0, mut prev_f1, first_p) = pts[0];
            let mut prev_rank = 0usize;
            fronts.push(vec![first_p]);
            front_max_f2.push(prev_f1);

            for &(f0, f1, p) in &pts[1..] {
                if f0 == prev_f0 && f1 == prev_f1 {
                    fronts[prev_rank].push(p);
                    continue;
                }
                let k = front_max_f2.partition_point(|&m2| m2 >= f1);
                if k == fronts.len() {
                    fronts.push(vec![p]);
                    front_max_f2.push(f1);
                } else {
                    fronts[k].push(p);
                    front_max_f2[k] = f1;
                }
                prev_f0 = f0;
                prev_f1 = f1;
                prev_rank = k;
            }
        } else {
            feas_valid.sort_unstable_by(|&a, &b| {
                for (&vb, &va) in objs[b].iter().zip(&objs[a]) {
                    let ord = norm_f64(vb).total_cmp(&norm_f64(va));
                    if ord != std::cmp::Ordering::Equal {
                        return ord;
                    }
                }
                a.cmp(&b)
            });
            let nv = feas_valid.len();
            let mut flat = Vec::with_capacity(nv * m);
            for &p in &feas_valid {
                for &v in &objs[p] {
                    flat.push(norm_f64(v));
                }
            }
            let mut slot_fronts: Vec<Vec<usize>> = vec![vec![0usize]];
            let mut prev_rank = 0usize;
            for s in 1..nv {
                let q_obj = &flat[s * m..(s + 1) * m];
                let prev_obj = &flat[(s - 1) * m..s * m];
                if q_obj == prev_obj {
                    slot_fronts[prev_rank].push(s);
                    continue;
                }
                let k = if !front_dominates_ens(&slot_fronts[0], q_obj, &flat, m) {
                    0
                } else {
                    let mut lo = 1usize;
                    let mut hi = slot_fronts.len();
                    while lo < hi {
                        let mid = lo + (hi - lo) / 2;
                        if front_dominates_ens(&slot_fronts[mid], q_obj, &flat, m) {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }
                    lo
                };
                if k == slot_fronts.len() {
                    slot_fronts.push(vec![s]);
                } else {
                    slot_fronts[k].push(s);
                }
                prev_rank = k;
            }
            for sf in slot_fronts {
                fronts.push(sf.into_iter().map(|s| feas_valid[s]).collect());
            }
        }
    }

    if !feas_nan.is_empty() {
        fronts.push(feas_nan);
    }

    if !infeas.is_empty() {
        infeas.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut prev_cv = infeas[0].0;
        fronts.push(vec![infeas[0].1]);
        for &(cv, p) in &infeas[1..] {
            if cv == prev_cv {
                fronts.last_mut().unwrap().push(p);
            } else {
                prev_cv = cv;
                fronts.push(vec![p]);
            }
        }
    }

    let mut ranks = vec![0usize; n];
    for (rank, front) in fronts.iter_mut().enumerate() {
        front.sort_unstable();
        for &p in front.iter() {
            ranks[p] = rank;
        }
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
            let va = objs[front[a]][m];
            let vb = objs[front[b]][m];
            match (va.is_nan(), vb.is_nan()) {
                (true, true) => std::cmp::Ordering::Equal,
                (true, false) => std::cmp::Ordering::Less,
                (false, true) => std::cmp::Ordering::Greater,
                (false, false) => va.partial_cmp(&vb).unwrap_or(std::cmp::Ordering::Equal),
            }
        });
        let valid_lo = order.iter().position(|&idx| !objs[front[idx]][m].is_nan());
        let Some(lo_pos) = valid_lo else {
            continue;
        };
        dist[order[lo_pos]] = f64::INFINITY;
        dist[order[k - 1]] = f64::INFINITY;
        let span = objs[front[order[k - 1]]][m] - objs[front[order[lo_pos]]][m];
        if span <= 0.0 || !span.is_finite() {
            continue;
        }
        for pos in (lo_pos + 1)..(k - 1) {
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
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let (fronts, _) = non_dominated_sort(objs, cvs);
    let mut kept = Vec::with_capacity(n_keep);
    let mut kept_ranks = Vec::with_capacity(n_keep);
    let mut kept_crowd = Vec::with_capacity(n_keep);
    for (rank, front) in fronts.iter().enumerate() {
        if kept.len() + front.len() <= n_keep {
            let dists = crowding_distance(front, objs);
            for (&idx, d) in front.iter().zip(dists) {
                kept.push(idx);
                kept_ranks.push(rank);
                kept_crowd.push(d);
            }
            if kept.len() == n_keep {
                break;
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
                let sub_front: Vec<usize> =
                    local.into_iter().take(need).map(|li| front[li]).collect();
                let sub_dists = crowding_distance(&sub_front, objs);
                for (idx, d) in sub_front.into_iter().zip(sub_dists) {
                    kept.push(idx);
                    kept_ranks.push(rank);
                    kept_crowd.push(d);
                }
            }
            break;
        }
    }
    (kept, kept_ranks, kept_crowd)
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
    let ca = if cv_a.is_nan() { f64::INFINITY } else { cv_a };
    let cb = if cv_b.is_nan() { f64::INFINITY } else { cv_b };
    let a_nan = obj_a.iter().any(|v| v.is_nan());
    let b_nan = obj_b.iter().any(|v| v.is_nan());
    match (ca <= 0.0, cb <= 0.0) {
        (true, false) => !a_nan || b_nan,
        (false, true) => false,
        (false, false) => ca < cb,
        (true, true) => match (a_nan, b_nan) {
            (true, _) => false,
            (false, true) => true,
            (false, false) => {
                moead_tchebycheff(obj_a, w, ideal) < moead_tchebycheff(obj_b, w, ideal)
            }
        },
    }
}

pub(crate) fn moead_init_ideal(objs: &[Vec<f64>], cvs: &[f64], n_obj: usize) -> Vec<f64> {
    let mut ideal = vec![f64::NEG_INFINITY; n_obj];
    let has_feas = !cvs.is_empty() && cvs.iter().any(|&c| c <= 0.0);
    for (i, row) in objs.iter().enumerate() {
        if has_feas && (cvs[i] > 0.0 || cvs[i].is_nan()) {
            continue;
        }
        for (k, &v) in row.iter().enumerate() {
            if !v.is_nan() && v > ideal[k] {
                ideal[k] = v;
            }
        }
    }
    for v in &mut ideal {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    ideal
}

pub(crate) fn moead_update_ideal(ideal: &mut [f64], objs: &[Vec<f64>], cvs: &[f64]) {
    let has_feas = cvs.is_empty() || cvs.iter().any(|&c| c <= 0.0);
    for (i, row) in objs.iter().enumerate() {
        if has_feas && !cvs.is_empty() && (cvs[i] > 0.0 || cvs[i].is_nan()) {
            continue;
        }
        for (k, &v) in row.iter().enumerate() {
            if !v.is_nan() && v > ideal[k] {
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

pub(crate) fn moead_pick_3_parents(
    rng: &mut fastrand::Rng,
    nb: &[usize],
    n_pop: usize,
) -> (usize, usize, usize) {
    if rng.f64() < 0.9 && !nb.is_empty() {
        (
            nb[rng.usize(..nb.len())],
            nb[rng.usize(..nb.len())],
            nb[rng.usize(..nb.len())],
        )
    } else {
        (rng.usize(..n_pop), rng.usize(..n_pop), rng.usize(..n_pop))
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn moead_replace_neighbors<T: Copy, F: Fn(&[T], &[T]) -> bool>(
    rng: &mut fastrand::Rng,
    pop: &mut [T],
    objs: &mut [Vec<f64>],
    cvs: &mut [f64],
    off: &[T],
    off_objs: &[Vec<f64>],
    off_cvs: &[f64],
    sub_indices: &[usize],
    n_genes: usize,
    weights: &[Vec<f64>],
    neighbors: &[Vec<usize>],
    ideal: &mut [f64],
    has_c: bool,
    eliminate_duplicates: bool,
    eq_ind: F,
) {
    moead_update_ideal(ideal, off_objs, off_cvs);
    let n_pop = objs.len();
    let n_children = off_objs.len();
    let mut order = Vec::new();
    for i in 0..n_children {
        let cand_slice = &off[i * n_genes..(i + 1) * n_genes];
        if eliminate_duplicates
            && (0..n_pop).any(|k| eq_ind(&pop[k * n_genes..(k + 1) * n_genes], cand_slice))
        {
            continue;
        }
        let sub_idx = sub_indices[i];
        let nb = &neighbors[sub_idx % neighbors.len()];
        let max_replace = if eliminate_duplicates {
            1
        } else {
            (nb.len() / 4).max(2)
        };
        order.clear();
        order.extend_from_slice(nb);
        rng.shuffle(&mut order);
        let c_cv = if has_c { off_cvs[i] } else { 0.0 };
        let mut replaced = 0usize;
        for &j in &order {
            if j >= n_pop {
                continue;
            }
            let p_cv = if has_c { cvs[j] } else { 0.0 };
            if moead_better(&off_objs[i], c_cv, &objs[j], p_cv, &weights[j], ideal) {
                pop[j * n_genes..(j + 1) * n_genes].copy_from_slice(cand_slice);
                objs[j] = off_objs[i].clone();
                if has_c {
                    cvs[j] = c_cv;
                }
                replaced += 1;
                if replaced >= max_replace {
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
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    match ref_points {
        Some(rp) => crate::nsga3::nsga3_select_survivors(rng, objs, cvs, n_keep, rp),
        None => nsga2_select_survivors(objs, cvs, n_keep),
    }
}

#[inline]
pub(crate) fn nsga2_tournament(rng: &mut fastrand::Rng, ranks: &[usize], crowd: &[f64]) -> usize {
    let n = ranks.len();
    if n == 0 {
        return 0;
    }
    let a = rng.usize(..n);
    let b = rng.usize(..n);
    if ranks[a] < ranks[b] {
        a
    } else if ranks[b] < ranks[a] {
        b
    } else if crowd[a] > crowd[b] {
        a
    } else if crowd[b] > crowd[a] {
        b
    } else if rng.bool() {
        a
    } else {
        b
    }
}

pub(crate) fn compute_ranks_and_crowd(
    objs: &[Vec<f64>],
    cvs: Option<&[f64]>,
    need_crowd: bool,
) -> (Vec<usize>, Vec<f64>) {
    let (fronts, ranks) = non_dominated_sort(objs, cvs);
    let mut crowd = vec![0.0f64; objs.len()];
    if need_crowd {
        for front in fronts {
            let d = crowding_distance(&front, objs);
            for (idx, val) in front.into_iter().zip(d) {
                crowd[idx] = val;
            }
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
    objectives_capsule=None,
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
    objectives_capsule: Option<Bound<'_, PyAny>>,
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
        objectives_capsule,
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
    let domain = crate::SlotDomain::new(&slots);
    let n_genes = slots.len();
    let mut rng = crate::make_rng(seed);
    let mut pop = crate::seed_discrete_pop(
        &mut rng,
        &slots,
        &domain,
        n_pop,
        unique,
        parallel_threshold,
        initial_population,
    )?;
    crate::repair_discrete_pop(py, repair_py.as_ref(), &mut pop, &slots, unique)?;
    if eliminate_duplicates {
        crate::dedup_flat_slice(&mut pop, n_genes, |c| c.to_vec());
    }
    let mut objs = scorer.eval_discrete(py, &pop, n_genes)?;
    let n_obj = validate_objectives(&objs, None)?;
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
    let init_n = pop.len() / n_genes;
    let (weights, neighbors) = if is_moead {
        moead_weights_and_neighbors(&mut rng, init_n.max(1), n_obj)
    } else {
        (vec![], vec![])
    };
    let mut ideal = if is_moead {
        moead_init_ideal(&objs, &cvs, n_obj)
    } else {
        vec![]
    };
    let (mut ranks, mut crowd) = compute_ranks_and_crowd(
        &objs,
        constraint_scorer.as_ref().map(|_| cvs.as_slice()),
        algorithm == "nsga2",
    );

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
            let chunk_sz = if scorer.is_expr()
                && constraint_scorer.as_ref().is_none_or(|cs| cs.is_expr())
                && repair_py.is_none()
            {
                64
            } else {
                cur_n.max(1)
            };
            let mut sub_order: Vec<usize> = (0..cur_n).collect();
            rng.shuffle(&mut sub_order);
            let mut off = Vec::with_capacity(chunk_sz.min(cur_n) * n_genes);
            for sub_chunk in sub_order.chunks(chunk_sz) {
                off.clear();
                for &i in sub_chunk {
                    let (i1, i2) =
                        moead_pick_parents(&mut rng, &neighbors[i % neighbors.len()], cur_n);
                    let p1 = &pop[i1 * n_genes..(i1 + 1) * n_genes];
                    let p2 = &pop[i2 * n_genes..(i2 + 1) * n_genes];
                    let before = off.len();
                    crate::crossover_discrete_pair(
                        &mut rng, p1, p2, &slots, &domain, unique, &crossover, &mut child, &mut off,
                    );
                    off.truncate(before + n_genes);
                    if rng.f64() < 0.5 && n_genes > 0 {
                        let pos = rng.usize(..n_genes);
                        if unique {
                            crate::mutate_unique_gene(
                                &mut rng,
                                &mut off[before..before + n_genes],
                                &slots,
                                &domain,
                                pos,
                            );
                        } else {
                            let slot = &slots[pos];
                            off[before + pos] = slot[rng.usize(..slot.len())];
                        }
                    }
                }
                crate::repair_discrete_pop(py, repair_py.as_ref(), &mut off, &slots, unique)?;
                eval_count += off.len() / n_genes;
                let mut off_objs = scorer.eval_discrete(py, &off, n_genes)?;
                validate_objectives(&off_objs, Some(n_obj))?;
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
                    sub_chunk,
                    n_genes,
                    &weights,
                    &neighbors,
                    &mut ideal,
                    constraint_scorer.is_some(),
                    eliminate_duplicates,
                    |a, b| a == b,
                );
            }
            if on_generation.is_some() || g + 1 == n_gen {
                (ranks, crowd) = compute_ranks_and_crowd(
                    &objs,
                    constraint_scorer.as_ref().map(|_| cvs.as_slice()),
                    false,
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
                &domain,
                unique,
                &crossover,
                &mut child,
                &mut combined,
            );
        }
        crate::mutate_pop(
            &mut rng,
            &mut combined,
            &slots,
            &domain,
            n_mutate,
            max_swaps,
            unique,
        );
        crate::repair_discrete_pop(
            py,
            repair_py.as_ref(),
            &mut combined[cur_n * n_genes..],
            &slots,
            unique,
        )?;
        if eliminate_duplicates {
            crate::dedup_flat_slice(&mut combined, n_genes, |c| c.to_vec());
        }
        let off_slice = &combined[cur_n * n_genes..];
        let n_off = off_slice.len() / n_genes;
        eval_count += n_off;

        let mut all_objs = Vec::with_capacity(cur_n + n_off);
        all_objs.extend_from_slice(&objs);
        if n_off > 0 {
            let mut off_objs = scorer.eval_discrete(py, off_slice, n_genes)?;
            validate_objectives(&off_objs, Some(n_obj))?;
            if minimize {
                negate_objs(&mut off_objs);
            }
            all_objs.extend(off_objs);
        }
        let all_cvs = match &constraint_scorer {
            Some(cs) => {
                let mut c = Vec::with_capacity(cur_n + n_off);
                c.extend_from_slice(&cvs);
                if n_off > 0 {
                    c.extend(cs.eval_discrete(py, off_slice, n_genes)?);
                }
                c
            }
            None => vec![],
        };
        let (kept, next_ranks, next_crowd) = select_nsga_survivors(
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
            next_objs.push(std::mem::take(&mut all_objs[idx]));
            if constraint_scorer.is_some() {
                next_cvs.push(all_cvs[idx]);
            }
        }
        pop = next_pop;
        objs = next_objs;
        cvs = next_cvs;
        ranks = next_ranks;
        crowd = next_crowd;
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
    objectives_capsule=None,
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
    objectives_capsule: Option<Bound<'_, PyAny>>,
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
        objectives_capsule,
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
    if eliminate_duplicates {
        crate::dedup_flat_slice(&mut pop, n_genes, |c| {
            c.iter().map(|v| v.to_bits()).collect::<Vec<u64>>()
        });
    }
    let mut objs = scorer.eval_real(py, &pop, n_genes)?;
    let n_obj = validate_objectives(&objs, None)?;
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
    let init_n = pop.len() / n_genes;
    let (weights, neighbors) = if is_moead {
        moead_weights_and_neighbors(&mut rng, init_n.max(1), n_obj)
    } else {
        (vec![], vec![])
    };
    let mut ideal = if is_moead {
        moead_init_ideal(&objs, &cvs, n_obj)
    } else {
        vec![]
    };
    let (mut ranks, mut crowd) = compute_ranks_and_crowd(
        &objs,
        constraint_scorer.as_ref().map(|_| cvs.as_slice()),
        algorithm == "nsga2",
    );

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
            let chunk_sz = if scorer.is_expr()
                && constraint_scorer.as_ref().is_none_or(|cs| cs.is_expr())
                && repair_py.is_none()
            {
                64
            } else {
                cur_n.max(1)
            };
            let mut sub_order: Vec<usize> = (0..cur_n).collect();
            rng.shuffle(&mut sub_order);
            let mut off = Vec::with_capacity(chunk_sz.min(cur_n) * n_genes);
            let mut_prob = 1.0 / (n_genes as f64).max(1.0);
            for sub_chunk in sub_order.chunks(chunk_sz) {
                off.clear();
                for &i in sub_chunk {
                    let before = off.len();
                    if crossover == "de" {
                        let (i1, i2, i3) =
                            moead_pick_3_parents(&mut rng, &neighbors[i % neighbors.len()], cur_n);
                        let p0 = &pop[i * n_genes..(i + 1) * n_genes];
                        let p1 = &pop[i1 * n_genes..(i1 + 1) * n_genes];
                        let p2 = &pop[i2 * n_genes..(i2 + 1) * n_genes];
                        let p3 = &pop[i3 * n_genes..(i3 + 1) * n_genes];
                        let j_rand = rng.usize(..n_genes);
                        for (j, &(lo, hi)) in bounds.iter().enumerate() {
                            let val = if j == j_rand || rng.f64() < 0.9 {
                                (p1[j] + 0.5 * (p2[j] - p3[j])).clamp(lo, hi)
                            } else {
                                p0[j]
                            };
                            off.push(val);
                        }
                    } else {
                        let (i1, i2) =
                            moead_pick_parents(&mut rng, &neighbors[i % neighbors.len()], cur_n);
                        let p1 = &pop[i1 * n_genes..(i1 + 1) * n_genes];
                        let p2 = &pop[i2 * n_genes..(i2 + 1) * n_genes];
                        crate::real::crossover_real_pair(
                            &mut rng, p1, p2, &bounds, &crossover, &mut off,
                        );
                        off.truncate(before + n_genes);
                    }
                    for (j, &(lo, hi)) in bounds.iter().enumerate() {
                        if rng.f64() < mut_prob {
                            off[before + j] =
                                crate::real::poly_mutate_gene(&mut rng, off[before + j], lo, hi);
                        }
                    }
                }
                crate::repair_real_pop(py, repair_py.as_ref(), &mut off, &bounds)?;
                eval_count += off.len() / n_genes;
                let mut off_objs = scorer.eval_real(py, &off, n_genes)?;
                validate_objectives(&off_objs, Some(n_obj))?;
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
                    sub_chunk,
                    n_genes,
                    &weights,
                    &neighbors,
                    &mut ideal,
                    constraint_scorer.is_some(),
                    eliminate_duplicates,
                    |a, b| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                );
            }
            if on_generation.is_some() || g + 1 == n_gen {
                (ranks, crowd) = compute_ranks_and_crowd(
                    &objs,
                    constraint_scorer.as_ref().map(|_| cvs.as_slice()),
                    false,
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

        if crossover == "de" && cur_n > 0 {
            for _ in 0..n_breed {
                let i0 = nsga2_tournament(&mut rng, &ranks, &crowd);
                let ib = nsga2_tournament(&mut rng, &ranks, &crowd);
                let r1 = rng.usize(..cur_n);
                let r2 = rng.usize(..cur_n);
                let p0 = &pop[i0 * n_genes..(i0 + 1) * n_genes];
                let pb = &pop[ib * n_genes..(ib + 1) * n_genes];
                let pr1 = &pop[r1 * n_genes..(r1 + 1) * n_genes];
                let pr2 = &pop[r2 * n_genes..(r2 + 1) * n_genes];
                let j_rand = rng.usize(..n_genes);
                for (j, &(lo, hi)) in bounds.iter().enumerate() {
                    let val = if j == j_rand || rng.f64() < 0.9 {
                        (p0[j] + 0.5 * (pb[j] - p0[j]) + 0.5 * (pr1[j] - pr2[j])).clamp(lo, hi)
                    } else {
                        p0[j]
                    };
                    combined.push(val);
                }
            }
        } else {
            for _ in 0..n_breed {
                let i1 = nsga2_tournament(&mut rng, &ranks, &crowd);
                let i2 = nsga2_tournament(&mut rng, &ranks, &crowd);
                let p1 = &pop[i1 * n_genes..(i1 + 1) * n_genes];
                let p2 = &pop[i2 * n_genes..(i2 + 1) * n_genes];
                crate::real::crossover_real_pair(
                    &mut rng,
                    p1,
                    p2,
                    &bounds,
                    &crossover,
                    &mut combined,
                );
            }
        }
        crate::real::mutate_real_pop(
            &mut rng,
            &mut combined,
            &bounds,
            n_mutate,
            mutation_sigma,
            &mutation,
        );
        crate::repair_real_pop(
            py,
            repair_py.as_ref(),
            &mut combined[cur_n * n_genes..],
            &bounds,
        )?;
        if eliminate_duplicates {
            crate::dedup_flat_slice(&mut combined, n_genes, |c| {
                c.iter().map(|v| v.to_bits()).collect::<Vec<u64>>()
            });
        }
        let off_slice = &combined[cur_n * n_genes..];
        let n_off = off_slice.len() / n_genes;
        eval_count += n_off;

        let mut all_objs = Vec::with_capacity(cur_n + n_off);
        all_objs.extend_from_slice(&objs);
        if n_off > 0 {
            let mut off_objs = scorer.eval_real(py, off_slice, n_genes)?;
            validate_objectives(&off_objs, Some(n_obj))?;
            if minimize {
                negate_objs(&mut off_objs);
            }
            all_objs.extend(off_objs);
        }
        let all_cvs = match &constraint_scorer {
            Some(cs) => {
                let mut c = Vec::with_capacity(cur_n + n_off);
                c.extend_from_slice(&cvs);
                if n_off > 0 {
                    c.extend(cs.eval_real(py, off_slice, n_genes)?);
                }
                c
            }
            None => vec![],
        };
        let (kept, next_ranks, next_crowd) = select_nsga_survivors(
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
            next_objs.push(std::mem::take(&mut all_objs[idx]));
            if constraint_scorer.is_some() {
                next_cvs.push(all_cvs[idx]);
            }
        }
        pop = next_pop;
        objs = next_objs;
        cvs = next_cvs;
        ranks = next_ranks;
        crowd = next_crowd;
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

#[derive(Clone, Copy, PartialEq)]
struct OrdPosF64(f64);

impl Eq for OrdPosF64 {}

impl PartialOrd for OrdPosF64 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdPosF64 {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

fn hv_3d_sweep(pts: &mut [&[f64]]) -> f64 {
    use std::collections::BTreeMap;
    use std::ops::Bound::{Excluded, Unbounded};

    pts.sort_unstable_by(|a, b| b[2].total_cmp(&a[2]));
    let mut skyline: BTreeMap<OrdPosF64, f64> = BTreeMap::new();
    let mut area_2d = 0.0f64;
    let mut hv = 0.0f64;

    for i in 0..pts.len() {
        let x = pts[i][0] + 0.0;
        let y = pts[i][1] + 0.0;
        let z = pts[i][2];
        let next_z = if i + 1 < pts.len() {
            pts[i + 1][2]
        } else {
            0.0
        };

        let dominated = skyline
            .range(OrdPosF64(x)..)
            .next()
            .is_some_and(|(_, &yv)| yv >= y);
        if !dominated {
            let x_key = OrdPosF64(x);
            let right_neighbor = skyline
                .range((Excluded(x_key), Unbounded))
                .next()
                .map(|(&rk, &ry)| (rk, ry));
            if let Some((rk, ry)) = right_neighbor {
                let r_pred = skyline
                    .range(..rk)
                    .next_back()
                    .map(|(pk, _)| pk.0)
                    .unwrap_or(0.0);
                area_2d -= (rk.0 - r_pred) * ry;
            }

            while let Some((&lk, &ly)) = skyline.range(..=x_key).next_back() {
                if ly <= y {
                    let l_pred = skyline
                        .range(..lk)
                        .next_back()
                        .map(|(pk, _)| pk.0)
                        .unwrap_or(0.0);
                    area_2d -= (lk.0 - l_pred) * ly;
                    skyline.remove(&lk);
                } else {
                    break;
                }
            }

            let new_pred = skyline
                .range(..x_key)
                .next_back()
                .map(|(pk, _)| pk.0)
                .unwrap_or(0.0);
            skyline.insert(x_key, y);
            area_2d += (x - new_pred) * y;

            if let Some((rk, ry)) = right_neighbor {
                area_2d += (rk.0 - x) * ry;
            }
        }

        let dz = z - next_z;
        if dz > 0.0 {
            hv += area_2d * dz;
        }
    }
    hv
}

#[inline]
fn dominates_prefix(a: &[f64], b: &[f64], m_sub: usize) -> bool {
    a[..m_sub].iter().zip(&b[..m_sub]).all(|(&x, &y)| x >= y)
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
    if m == 3 {
        return hv_3d_sweep(pts);
    }
    pts.sort_unstable_by(|a, b| b[m - 1].total_cmp(&a[m - 1]));
    let m_sub = m - 1;
    let mut active: Vec<&[f64]> = Vec::with_capacity(pts.len());
    let mut scratch: Vec<&[f64]> = Vec::with_capacity(pts.len());
    let mut area_sub = 0.0f64;
    let mut dirty = false;
    let mut hv = 0.0f64;

    for i in 0..pts.len() {
        let p = pts[i];
        if !active.iter().any(|q| dominates_prefix(q, p, m_sub)) {
            active.retain(|q| !dominates_prefix(p, q, m_sub));
            active.push(p);
            dirty = true;
        }
        let z = p[m - 1];
        let next_z = if i + 1 < pts.len() {
            pts[i + 1][m - 1]
        } else {
            0.0
        };
        let dz = z - next_z;
        if dz > 0.0 {
            if dirty {
                scratch.clear();
                scratch.extend_from_slice(&active);
                area_sub = hv_recursive(&mut scratch, m_sub);
                dirty = false;
            }
            hv += area_sub * dz;
        }
    }
    hv
}

#[pyfunction]
#[pyo3(signature = (objs, ref_point, minimize=false))]
pub fn compute_hypervolume(
    objs: &Bound<'_, PyAny>,
    ref_point: &Bound<'_, PyAny>,
    minimize: bool,
) -> PyResult<f64> {
    let objs = crate::extract_f64_matrix(objs)?;
    let ref_point = crate::extract_f64_vec(ref_point)?;
    if objs.is_empty() {
        return Ok(0.0);
    }
    let m = objs[0].len();
    if m == 0 {
        return Err(PyValueError::new_err(
            "objectives must have at least 1 objective dimension",
        ));
    }
    if ref_point.len() != m {
        return Err(PyValueError::new_err(format!(
            "ref_point length ({}) must match objective count ({m})",
            ref_point.len()
        )));
    }
    if !ref_point.iter().all(|v| v.is_finite()) {
        return Err(PyValueError::new_err("ref_point values must be finite"));
    }
    let r: Vec<f64> = ref_point
        .iter()
        .map(|&v| if minimize { -v } else { v })
        .collect();
    let mut shifted: Vec<Vec<f64>> = Vec::with_capacity(objs.len());
    for (i, row) in objs.iter().enumerate() {
        if row.len() != m {
            return Err(PyValueError::new_err(format!(
                "objectives row {i} has length {}, expected {m}",
                row.len()
            )));
        }
        let s: Vec<f64> = row
            .iter()
            .enumerate()
            .map(|(k, &v)| (if minimize { -v } else { v }) - r[k])
            .collect();
        if s.iter().all(|&v| v.is_finite() && v > 0.0) {
            shifted.push(s);
        }
    }
    let mut refs: Vec<&[f64]> = shifted.iter().map(|v| v.as_slice()).collect();
    Ok(hv_recursive(&mut refs, m))
}

#[pyfunction(name = "non_dominated_sort")]
#[pyo3(signature = (objs, constraint_violations=None, minimize=false))]
pub fn py_non_dominated_sort(
    objs: &Bound<'_, PyAny>,
    constraint_violations: Option<&Bound<'_, PyAny>>,
    minimize: bool,
) -> PyResult<(Vec<Vec<usize>>, Vec<usize>)> {
    let mut mat = crate::extract_f64_matrix(objs)?;
    let cvs_vec = match constraint_violations {
        Some(cv_obj) => Some(crate::extract_f64_vec(cv_obj)?),
        None => None,
    };
    if let Some(ref cv) = cvs_vec {
        if cv.len() != mat.len() {
            return Err(PyValueError::new_err(format!(
                "constraint_violations length ({}) must match objectives row count ({})",
                cv.len(),
                mat.len()
            )));
        }
    }
    if mat.is_empty() {
        return Ok((vec![], vec![]));
    }
    validate_objectives(&mat, None)?;
    if minimize {
        negate_objs(&mut mat);
    }
    Ok(non_dominated_sort(&mat, cvs_vec.as_deref()))
}

#[pyfunction(name = "crowding_distance")]
#[pyo3(signature = (objs, front=None))]
pub fn py_crowding_distance(
    objs: &Bound<'_, PyAny>,
    front: Option<Vec<usize>>,
) -> PyResult<Vec<f64>> {
    let mat = crate::extract_f64_matrix(objs)?;
    if mat.is_empty() {
        if let Some(ref f) = front {
            if !f.is_empty() {
                return Err(PyValueError::new_err(
                    "front index out of bounds for empty objectives",
                ));
            }
        }
        return Ok(vec![]);
    }
    validate_objectives(&mat, None)?;
    let indices = match front {
        Some(f) => {
            let n = mat.len();
            for &idx in &f {
                if idx >= n {
                    return Err(PyValueError::new_err(format!(
                        "front index {idx} out of bounds for {n} rows"
                    )));
                }
            }
            f
        }
        None => (0..mat.len()).collect(),
    };
    if indices.is_empty() {
        return Ok(vec![]);
    }
    Ok(crowding_distance(&indices, &mat))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_dominates(a: &[f64], b: &[f64]) -> bool {
        let a_nan = a.iter().any(|v| v.is_nan());
        let b_nan = b.iter().any(|v| v.is_nan());
        match (a_nan, b_nan) {
            (true, _) => false,
            (false, true) => true,
            (false, false) => {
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
        }
    }

    fn reference_constrained_dominates(a: &[f64], cv_a: f64, b: &[f64], cv_b: f64) -> bool {
        let ca = if cv_a.is_nan() { f64::INFINITY } else { cv_a };
        let cb = if cv_b.is_nan() { f64::INFINITY } else { cv_b };
        match (ca <= 0.0, cb <= 0.0) {
            (true, false) => true,
            (false, true) => false,
            (false, false) => ca < cb,
            (true, true) => reference_dominates(a, b),
        }
    }

    fn reference_nds(objs: &[Vec<f64>], cvs: Option<&[f64]>) -> (Vec<Vec<usize>>, Vec<usize>) {
        let n = objs.len();
        if n == 0 {
            return (vec![], vec![]);
        }
        let mut dom_count = vec![0usize; n];
        let mut dom_list = vec![Vec::<usize>::new(); n];
        let mut ranks = vec![0usize; n];
        let mut fronts = vec![Vec::<usize>::new()];
        for p in 0..n {
            for q in (p + 1)..n {
                let (pq, qp) = match cvs {
                    Some(cv) => (
                        reference_constrained_dominates(&objs[p], cv[p], &objs[q], cv[q]),
                        reference_constrained_dominates(&objs[q], cv[q], &objs[p], cv[p]),
                    ),
                    None => (
                        reference_dominates(&objs[p], &objs[q]),
                        reference_dominates(&objs[q], &objs[p]),
                    ),
                };
                if pq {
                    dom_list[p].push(q);
                    dom_count[q] += 1;
                } else if qp {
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
            next.sort_unstable();
            fronts.push(next);
            i += 1;
        }
        (fronts, ranks)
    }

    #[test]
    fn test_non_dominated_sort_matches_reference_across_dimensions_and_edge_cases() {
        let mut rng = fastrand::Rng::with_seed(0xDEC0DE42);
        let special = [
            -2.0,
            -1.0,
            -0.0,
            0.0,
            1.0,
            2.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        assert_eq!(non_dominated_sort(&[], None), (vec![], vec![]));

        for m in [1usize, 2, 3, 4, 6] {
            for trial in 0..80 {
                let n = rng.usize(1..=60);
                let use_grid = trial % 2 == 0;
                let objs: Vec<Vec<f64>> = (0..n)
                    .map(|_| {
                        (0..m)
                            .map(|_| {
                                if use_grid {
                                    special[rng.usize(..special.len())]
                                } else {
                                    (rng.i32(-4..=4) as f64) * 0.5
                                }
                            })
                            .collect()
                    })
                    .collect();
                let has_cv = trial % 3 != 0;
                let cv_vec: Vec<f64> = (0..n)
                    .map(|_| match rng.usize(..6) {
                        0 | 1 => 0.0,
                        2 => -0.0,
                        3 => 0.5,
                        4 => (rng.i32(1..=4) as f64) * 0.25,
                        _ => f64::NAN,
                    })
                    .collect();
                let cvs = if has_cv {
                    Some(cv_vec.as_slice())
                } else {
                    None
                };

                let (fronts, ranks) = non_dominated_sort(&objs, cvs);
                let (ref_fronts, ref_ranks) = reference_nds(&objs, cvs);
                assert_eq!(ranks, ref_ranks, "m={m} trial={trial}");
                assert_eq!(fronts, ref_fronts, "m={m} trial={trial}");

                // Also verify nsga2_select_survivors returns exact ranks & crowd
                let n_keep = rng.usize(1..=n);
                let (kept, k_ranks, k_crowd) = nsga2_select_survivors(&objs, cvs, n_keep);
                let sub_objs: Vec<Vec<f64>> = kept.iter().map(|&i| objs[i].clone()).collect();
                let sub_cvs: Option<Vec<f64>> = cvs.map(|c| kept.iter().map(|&i| c[i]).collect());
                let (exp_ranks, exp_crowd) =
                    compute_ranks_and_crowd(&sub_objs, sub_cvs.as_deref(), true);
                assert_eq!(k_ranks, exp_ranks, "survivor ranks m={m} trial={trial}");
                for (a, b) in k_crowd.iter().zip(exp_crowd.iter()) {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "survivor crowd m={m} trial={trial}"
                    );
                }
            }
        }
    }

    fn reference_hv_recursive(pts: &mut [&[f64]], m: usize) -> f64 {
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
                hv += dz * reference_hv_recursive(&mut sub, m - 1);
                prev_z = z;
            }
        }
        hv
    }

    #[test]
    fn test_hypervolume_matches_reference_across_1d_to_5d() {
        let mut rng = fastrand::Rng::with_seed(0x4856_2026);
        for m in 1..=5 {
            for trial in 0..30 {
                let n = rng.usize(1..=25);
                let use_ties = trial % 2 == 0;
                let pts_owned: Vec<Vec<f64>> = (0..n)
                    .map(|_| {
                        (0..m)
                            .map(|_| {
                                if use_ties {
                                    (rng.usize(1..=6) as f64) * 0.5
                                } else {
                                    0.1 + rng.f64() * 3.0
                                }
                            })
                            .collect()
                    })
                    .collect();
                let mut r1: Vec<&[f64]> = pts_owned.iter().map(|v| v.as_slice()).collect();
                let mut r2: Vec<&[f64]> = pts_owned.iter().map(|v| v.as_slice()).collect();
                let got = hv_recursive(&mut r1, m);
                let exp = reference_hv_recursive(&mut r2, m);
                let diff = (got - exp).abs();
                assert!(
                    diff <= 1e-10 * exp.abs().max(1.0),
                    "HV mismatch m={m} trial={trial}: got={got}, exp={exp}"
                );
            }
        }
    }
}
