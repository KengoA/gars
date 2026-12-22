use std::cmp::Ordering;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::expr::CompiledMultiExpr;

#[inline]
fn val_violation(v: f64, is_eq: bool, eq_tol: f64) -> f64 {
    if !v.is_finite() {
        return 1e30;
    }
    if is_eq {
        (v.abs() - eq_tol).max(0.0)
    } else {
        v.max(0.0)
    }
}

/// Total constraint violation for one individual.
#[inline]
pub fn sum_violation(vals: &[f64], is_eq: bool, eq_tol: f64) -> f64 {
    vals.iter().map(|&v| val_violation(v, is_eq, eq_tol)).sum()
}

#[inline]
fn score_better(a: f64, b: f64) -> bool {
    match (a.is_nan(), b.is_nan()) {
        (true, _) => false,
        (false, true) => true,
        (false, false) => a > b,
    }
}

#[inline]
fn score_cmp_desc(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b.partial_cmp(&a).unwrap_or(Ordering::Equal),
    }
}

#[inline]
fn clean_cv(cv: f64) -> f64 {
    if cv.is_nan() {
        f64::INFINITY
    } else {
        cv
    }
}

/// Returns `true` if individual `a` is strictly better than `b` under Deb's feasibility rules
/// (for maximization).
#[inline]
pub fn deb_better(score_a: f64, cv_a: f64, score_b: f64, cv_b: f64) -> bool {
    let ca = clean_cv(cv_a);
    let cb = clean_cv(cv_b);
    let feas_a = ca <= 0.0;
    let feas_b = cb <= 0.0;
    match (feas_a, feas_b) {
        (true, true) => score_better(score_a, score_b),
        (true, false) => !score_a.is_nan() || score_b.is_nan(),
        (false, true) => false,
        (false, false) => ca < cb,
    }
}

/// Like [`deb_better`], requiring improvement larger than `tol` when comparing two feasible scores
/// or two infeasible constraint violations.
#[inline]
pub fn deb_better_tol(score_a: f64, cv_a: f64, score_b: f64, cv_b: f64, tol: f64) -> bool {
    let ca = clean_cv(cv_a);
    let cb = clean_cv(cv_b);
    let feas_a = ca <= 0.0;
    let feas_b = cb <= 0.0;
    match (feas_a, feas_b) {
        (true, true) => match (score_a.is_nan(), score_b.is_nan()) {
            (true, _) => false,
            (false, true) => true,
            (false, false) => score_a > score_b + tol,
        },
        (true, false) => !score_a.is_nan(),
        (false, true) => false,
        (false, false) => ca + tol < cb,
    }
}

/// Descending ordering under Deb's feasibility rules (best individual sorts first).
#[inline]
pub fn deb_cmp_desc(score_a: f64, cv_a: f64, score_b: f64, cv_b: f64) -> Ordering {
    let ca = clean_cv(cv_a);
    let cb = clean_cv(cv_b);
    let feas_a = ca <= 0.0 && !score_a.is_nan();
    let feas_b = cb <= 0.0 && !score_b.is_nan();
    match (feas_a, feas_b) {
        (true, true) => score_cmp_desc(score_a, score_b),
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => match (score_a.is_nan(), score_b.is_nan()) {
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            _ => ca
                .partial_cmp(&cb)
                .unwrap_or(Ordering::Equal)
                .then_with(|| score_cmp_desc(score_a, score_b)),
        },
    }
}

/// Compare two individuals `a` and `b` for descending ranking, with optional constraint violations.
#[inline]
pub fn cmp_desc(scores: &[f64], cvs: Option<&[f64]>, a: usize, b: usize) -> Ordering {
    match cvs {
        Some(cv) => deb_cmp_desc(scores[a], cv[a], scores[b], cv[b]),
        None => score_cmp_desc(scores[a], scores[b]),
    }
}

/// Returns `true` if `a` is strictly better than `b`, with optional constraint violations.
#[inline]
pub fn is_better(scores: &[f64], cvs: Option<&[f64]>, a: usize, b: usize) -> bool {
    match cvs {
        Some(cv) => deb_better(scores[a], cv[a], scores[b], cv[b]),
        None => score_better(scores[a], scores[b]),
    }
}

/// Return the index of the best individual under `scores` and optional `cvs`.
pub fn best_index(scores: &[f64], cvs: Option<&[f64]>) -> Option<usize> {
    if scores.is_empty() {
        return None;
    }
    let mut best = 0usize;
    for i in 1..scores.len() {
        if is_better(scores, cvs, i, best) {
            best = i;
        }
    }
    Some(best)
}

fn extract_violations_batch(
    res: &Bound<'_, PyAny>,
    n_pop: usize,
    is_eq: bool,
    eq_tol: f64,
) -> PyResult<Vec<f64>> {
    let py = res.py();
    if is_eq && res.is(py.Ellipsis()) {
        return Ok(vec![0.0; n_pop]);
    }
    if let Some(buf_res) = crate::extract_f64_2d_flat(res) {
        let (flat, n_rows, n_cols) = buf_res?;
        if n_rows != n_pop {
            return Err(PyValueError::new_err(format!(
                "constraints_batch returned {n_rows} rows, expected {n_pop}"
            )));
        }
        if n_cols == 0 {
            return Ok(vec![0.0; n_pop]);
        }
        return Ok(flat
            .chunks_exact(n_cols)
            .map(|r| sum_violation(r, is_eq, eq_tol))
            .collect());
    }
    if let Ok(list) = res.cast::<pyo3::types::PyList>() {
        if list.len() != n_pop {
            return Err(PyValueError::new_err(format!(
                "constraints_batch returned {} rows, expected {n_pop}",
                list.len()
            )));
        }
        let mut out = Vec::with_capacity(n_pop);
        for row_obj in list.iter() {
            if let Ok(row_list) = row_obj.cast::<pyo3::types::PyList>() {
                let mut s = 0.0;
                for item in row_list.iter() {
                    s += val_violation(item.extract::<f64>()?, is_eq, eq_tol);
                }
                out.push(s);
            } else {
                let row = crate::extract_f64_vec(&row_obj)?;
                out.push(sum_violation(&row, is_eq, eq_tol));
            }
        }
        return Ok(out);
    }
    let rows = crate::extract_f64_matrix(res)?;
    if rows.len() != n_pop {
        return Err(PyValueError::new_err(format!(
            "constraints_batch returned {} rows, expected {n_pop}",
            rows.len()
        )));
    }
    Ok(rows
        .iter()
        .map(|r| sum_violation(r, is_eq, eq_tol))
        .collect())
}

enum ConstraintMode {
    Expr {
        multi: CompiledMultiExpr,
        par_threshold: usize,
    },
    Batch(Py<PyAny>),
    Single(Py<PyAny>),
}

impl ConstraintMode {
    fn from_py_discrete(
        slots: &[Vec<i64>],
        parallel_threshold: usize,
        expr_objs: Option<Vec<Bound<'_, PyAny>>>,
        batch_cb: Option<Bound<'_, PyAny>>,
        single_cb: Option<Bound<'_, PyAny>>,
        label: &str,
    ) -> PyResult<Option<Self>> {
        if let Some(objs) = expr_objs {
            if objs.is_empty() {
                return Err(PyValueError::new_err(format!(
                    "{label}_expr cannot be empty"
                )));
            }
            let multi = CompiledMultiExpr::from_py(objs, slots)?;
            Ok(Some(Self::Expr {
                multi,
                par_threshold: parallel_threshold,
            }))
        } else if let Some(cb) = batch_cb {
            Ok(Some(Self::Batch(cb.unbind())))
        } else if let Some(cb) = single_cb {
            Ok(Some(Self::Single(cb.unbind())))
        } else {
            Ok(None)
        }
    }

    fn from_py_real(
        n_genes: usize,
        parallel_threshold: usize,
        expr_objs: Option<Vec<Bound<'_, PyAny>>>,
        batch_cb: Option<Bound<'_, PyAny>>,
        single_cb: Option<Bound<'_, PyAny>>,
        label: &str,
    ) -> PyResult<Option<Self>> {
        if let Some(objs) = expr_objs {
            if objs.is_empty() {
                return Err(PyValueError::new_err(format!(
                    "{label}_expr cannot be empty"
                )));
            }
            let multi = CompiledMultiExpr::from_py_real(objs, n_genes)?;
            Ok(Some(Self::Expr {
                multi,
                par_threshold: parallel_threshold,
            }))
        } else if let Some(cb) = batch_cb {
            Ok(Some(Self::Batch(cb.unbind())))
        } else if let Some(cb) = single_cb {
            Ok(Some(Self::Single(cb.unbind())))
        } else {
            Ok(None)
        }
    }

    fn eval_discrete(
        &self,
        py: Python<'_>,
        pop: &[i64],
        n_genes: usize,
        is_eq: bool,
        eq_tol: f64,
    ) -> PyResult<Vec<f64>> {
        let n_pop = pop.len() / n_genes;
        match self {
            Self::Expr {
                multi,
                par_threshold,
            } => {
                let mut out = vec![0.0f64; n_pop];
                if multi.should_parallelize(n_pop, n_genes, *par_threshold) {
                    out.par_chunks_mut(64)
                        .zip(pop.par_chunks(64 * n_genes))
                        .for_each(|(out_chunk, pop_chunk)| {
                            multi.eval_violations_i64(
                                pop_chunk,
                                n_genes,
                                |v| val_violation(v, is_eq, eq_tol),
                                out_chunk,
                            );
                        });
                } else {
                    multi.eval_violations_i64(
                        pop,
                        n_genes,
                        |v| val_violation(v, is_eq, eq_tol),
                        &mut out,
                    );
                }
                Ok(out)
            }
            Self::Batch(cb) => {
                let pop_batch = crate::flat_i64_to_py_batch(py, pop, n_genes)?;
                let res = cb.bind(py).call1((pop_batch,))?;
                extract_violations_batch(&res, n_pop, is_eq, eq_tol)
            }
            Self::Single(cb) => {
                let bound = cb.bind(py);
                let mut out = Vec::with_capacity(n_pop);
                for chunk in pop.chunks_exact(n_genes) {
                    let row = bound.call1((chunk.to_vec(),))?.extract::<Vec<f64>>()?;
                    out.push(sum_violation(&row, is_eq, eq_tol));
                }
                Ok(out)
            }
        }
    }

    fn eval_real(
        &self,
        py: Python<'_>,
        pop: &[f64],
        n_genes: usize,
        is_eq: bool,
        eq_tol: f64,
    ) -> PyResult<Vec<f64>> {
        let n_pop = pop.len() / n_genes;
        match self {
            Self::Expr {
                multi,
                par_threshold,
            } => {
                let mut out = vec![0.0f64; n_pop];
                if multi.should_parallelize(n_pop, n_genes, *par_threshold) {
                    out.par_chunks_mut(64)
                        .zip(pop.par_chunks(64 * n_genes))
                        .for_each(|(out_chunk, pop_chunk)| {
                            multi.eval_violations_f64(
                                pop_chunk,
                                n_genes,
                                |v| val_violation(v, is_eq, eq_tol),
                                out_chunk,
                            );
                        });
                } else {
                    multi.eval_violations_f64(
                        pop,
                        n_genes,
                        |v| val_violation(v, is_eq, eq_tol),
                        &mut out,
                    );
                }
                Ok(out)
            }
            Self::Batch(cb) => {
                let pop_batch = crate::flat_f64_to_py_batch(py, pop, n_genes)?;
                let res = cb.bind(py).call1((pop_batch,))?;
                extract_violations_batch(&res, n_pop, is_eq, eq_tol)
            }
            Self::Single(cb) => {
                let bound = cb.bind(py);
                let mut out = Vec::with_capacity(n_pop);
                for chunk in pop.chunks_exact(n_genes) {
                    let row = bound.call1((chunk.to_vec(),))?.extract::<Vec<f64>>()?;
                    out.push(sum_violation(&row, is_eq, eq_tol));
                }
                Ok(out)
            }
        }
    }

    fn eval_mixed(
        &self,
        py: Python<'_>,
        pop: &[f64],
        vars: &[crate::mixed::VarKind],
        is_eq: bool,
        eq_tol: f64,
    ) -> PyResult<Vec<f64>> {
        let n_genes = vars.len();
        let n_pop = pop.len() / n_genes;
        match self {
            Self::Expr { .. } => self.eval_real(py, pop, n_genes, is_eq, eq_tol),
            Self::Batch(cb) => {
                let py_pop = crate::mixed::pop_to_py(py, vars, pop)?;
                let res = cb.bind(py).call1((py_pop,))?;
                extract_violations_batch(&res, n_pop, is_eq, eq_tol)
            }
            Self::Single(cb) => {
                let bound = cb.bind(py);
                let mut out = Vec::with_capacity(n_pop);
                for chunk in pop.chunks_exact(n_genes) {
                    let py_ind = crate::mixed::ind_to_py(py, vars, chunk)?;
                    let row = bound.call1((py_ind,))?.extract::<Vec<f64>>()?;
                    out.push(sum_violation(&row, is_eq, eq_tol));
                }
                Ok(out)
            }
        }
    }
}

pub struct ConstraintScorer {
    ineq: Option<ConstraintMode>,
    eq: Option<ConstraintMode>,
    eq_tol: f64,
}

fn combine_cvs(a: Option<Vec<f64>>, b: Option<Vec<f64>>, n: usize) -> Vec<f64> {
    match (a, b) {
        (Some(mut va), Some(vb)) => {
            for (dst, &src) in va.iter_mut().zip(vb.iter()) {
                *dst += src;
            }
            va
        }
        (Some(va), None) => va,
        (None, Some(vb)) => vb,
        (None, None) => vec![0.0; n],
    }
}

impl ConstraintScorer {
    pub(crate) fn is_expr(&self) -> bool {
        self.ineq
            .as_ref()
            .is_none_or(|m| matches!(m, ConstraintMode::Expr { .. }))
            && self
                .eq
                .as_ref()
                .is_none_or(|m| matches!(m, ConstraintMode::Expr { .. }))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_py_discrete(
        slots: &[Vec<i64>],
        parallel_threshold: usize,
        constraints_expr: Option<Vec<Bound<'_, PyAny>>>,
        constraints_batch: Option<Bound<'_, PyAny>>,
        constraints_fn: Option<Bound<'_, PyAny>>,
        eq_constraints_expr: Option<Vec<Bound<'_, PyAny>>>,
        eq_constraints_batch: Option<Bound<'_, PyAny>>,
        eq_constraints_fn: Option<Bound<'_, PyAny>>,
        eq_tol: f64,
    ) -> PyResult<Option<Self>> {
        let ineq = ConstraintMode::from_py_discrete(
            slots,
            parallel_threshold,
            constraints_expr,
            constraints_batch,
            constraints_fn,
            "constraints",
        )?;
        let eq = ConstraintMode::from_py_discrete(
            slots,
            parallel_threshold,
            eq_constraints_expr,
            eq_constraints_batch,
            eq_constraints_fn,
            "eq_constraints",
        )?;
        if ineq.is_none() && eq.is_none() {
            Ok(None)
        } else {
            Ok(Some(Self { ineq, eq, eq_tol }))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_py_real(
        n_genes: usize,
        parallel_threshold: usize,
        constraints_expr: Option<Vec<Bound<'_, PyAny>>>,
        constraints_batch: Option<Bound<'_, PyAny>>,
        constraints_fn: Option<Bound<'_, PyAny>>,
        eq_constraints_expr: Option<Vec<Bound<'_, PyAny>>>,
        eq_constraints_batch: Option<Bound<'_, PyAny>>,
        eq_constraints_fn: Option<Bound<'_, PyAny>>,
        eq_tol: f64,
    ) -> PyResult<Option<Self>> {
        let ineq = ConstraintMode::from_py_real(
            n_genes,
            parallel_threshold,
            constraints_expr,
            constraints_batch,
            constraints_fn,
            "constraints",
        )?;
        let eq = ConstraintMode::from_py_real(
            n_genes,
            parallel_threshold,
            eq_constraints_expr,
            eq_constraints_batch,
            eq_constraints_fn,
            "eq_constraints",
        )?;
        if ineq.is_none() && eq.is_none() {
            Ok(None)
        } else {
            Ok(Some(Self { ineq, eq, eq_tol }))
        }
    }

    pub fn eval_discrete(&self, py: Python<'_>, pop: &[i64], n_genes: usize) -> PyResult<Vec<f64>> {
        if pop.is_empty() || n_genes == 0 {
            return Ok(vec![]);
        }
        let n_pop = pop.len() / n_genes;
        let a = self
            .ineq
            .as_ref()
            .map(|m| m.eval_discrete(py, pop, n_genes, false, self.eq_tol))
            .transpose()?;
        let b = self
            .eq
            .as_ref()
            .map(|m| m.eval_discrete(py, pop, n_genes, true, self.eq_tol))
            .transpose()?;
        Ok(combine_cvs(a, b, n_pop))
    }

    pub fn eval_real(&self, py: Python<'_>, pop: &[f64], n_genes: usize) -> PyResult<Vec<f64>> {
        if pop.is_empty() || n_genes == 0 {
            return Ok(vec![]);
        }
        let n_pop = pop.len() / n_genes;
        let a = self
            .ineq
            .as_ref()
            .map(|m| m.eval_real(py, pop, n_genes, false, self.eq_tol))
            .transpose()?;
        let b = self
            .eq
            .as_ref()
            .map(|m| m.eval_real(py, pop, n_genes, true, self.eq_tol))
            .transpose()?;
        Ok(combine_cvs(a, b, n_pop))
    }

    pub(crate) fn eval_mixed(
        &self,
        py: Python<'_>,
        pop: &[f64],
        vars: &[crate::mixed::VarKind],
    ) -> PyResult<Vec<f64>> {
        let n_genes = vars.len();
        if pop.is_empty() || n_genes == 0 {
            return Ok(vec![]);
        }
        let n_pop = pop.len() / n_genes;
        let a = self
            .ineq
            .as_ref()
            .map(|m| m.eval_mixed(py, pop, vars, false, self.eq_tol))
            .transpose()?;
        let b = self
            .eq
            .as_ref()
            .map(|m| m.eval_mixed(py, pop, vars, true, self.eq_tol))
            .transpose()?;
        Ok(combine_cvs(a, b, n_pop))
    }
}
