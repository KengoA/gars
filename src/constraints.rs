use std::cmp::Ordering;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::expr::CompiledExpr;

/// Total constraint violation for one individual under `g(x) <= 0`.
#[inline]
pub fn sum_violation(vals: &[f64]) -> f64 {
    vals.iter()
        .map(|&v| if v.is_finite() { v.max(0.0) } else { 1e30 })
        .sum()
}

/// Returns `true` if individual `a` is strictly better than `b` under Deb's feasibility rules
/// (for maximization).
#[inline]
pub fn deb_better(score_a: f64, cv_a: f64, score_b: f64, cv_b: f64) -> bool {
    let feas_a = cv_a <= 0.0;
    let feas_b = cv_b <= 0.0;
    match (feas_a, feas_b) {
        (true, true) => score_a > score_b,
        (true, false) => true,
        (false, true) => false,
        (false, false) => cv_a < cv_b,
    }
}

/// Descending ordering under Deb's feasibility rules (best individual sorts first).
#[inline]
pub fn deb_cmp_desc(score_a: f64, cv_a: f64, score_b: f64, cv_b: f64) -> Ordering {
    let feas_a = cv_a <= 0.0;
    let feas_b = cv_b <= 0.0;
    match (feas_a, feas_b) {
        (true, true) => score_b.partial_cmp(&score_a).unwrap_or(Ordering::Equal),
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => cv_a.partial_cmp(&cv_b).unwrap_or(Ordering::Equal),
    }
}

/// Compare two individuals `a` and `b` for descending ranking, with optional constraint violations.
#[inline]
pub fn cmp_desc(scores: &[f64], cvs: Option<&[f64]>, a: usize, b: usize) -> Ordering {
    match cvs {
        Some(cv) => deb_cmp_desc(scores[a], cv[a], scores[b], cv[b]),
        None => scores[b].partial_cmp(&scores[a]).unwrap_or(Ordering::Equal),
    }
}

/// Returns `true` if `a` is strictly better than `b`, with optional constraint violations.
#[inline]
pub fn is_better(scores: &[f64], cvs: Option<&[f64]>, a: usize, b: usize) -> bool {
    match cvs {
        Some(cv) => deb_better(scores[a], cv[a], scores[b], cv[b]),
        None => scores[a] > scores[b],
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

pub enum ConstraintScorer {
    Expr {
        exprs: Vec<CompiledExpr>,
        par_threshold: usize,
    },
    Batch(Py<PyAny>),
    Single(Py<PyAny>),
}

impl ConstraintScorer {
    pub fn from_py_discrete(
        slots: &[Vec<i64>],
        parallel_threshold: usize,
        constraints_expr: Option<Vec<Bound<'_, PyAny>>>,
        constraints_batch: Option<Bound<'_, PyAny>>,
        constraints_fn: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Option<Self>> {
        if let Some(expr_objs) = constraints_expr {
            if expr_objs.is_empty() {
                return Err(PyValueError::new_err("constraints_expr cannot be empty"));
            }
            let mut exprs = Vec::with_capacity(expr_objs.len());
            for obj in expr_objs {
                exprs.push(CompiledExpr::from_py(&obj, slots)?);
            }
            Ok(Some(Self::Expr {
                exprs,
                par_threshold: parallel_threshold,
            }))
        } else if let Some(cb) = constraints_batch {
            Ok(Some(Self::Batch(cb.unbind())))
        } else if let Some(cb) = constraints_fn {
            Ok(Some(Self::Single(cb.unbind())))
        } else {
            Ok(None)
        }
    }

    pub fn from_py_real(
        n_genes: usize,
        parallel_threshold: usize,
        constraints_expr: Option<Vec<Bound<'_, PyAny>>>,
        constraints_batch: Option<Bound<'_, PyAny>>,
        constraints_fn: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Option<Self>> {
        if let Some(expr_objs) = constraints_expr {
            if expr_objs.is_empty() {
                return Err(PyValueError::new_err("constraints_expr cannot be empty"));
            }
            let mut exprs = Vec::with_capacity(expr_objs.len());
            for obj in expr_objs {
                exprs.push(CompiledExpr::from_py_real(&obj, n_genes)?);
            }
            Ok(Some(Self::Expr {
                exprs,
                par_threshold: parallel_threshold,
            }))
        } else if let Some(cb) = constraints_batch {
            Ok(Some(Self::Batch(cb.unbind())))
        } else if let Some(cb) = constraints_fn {
            Ok(Some(Self::Single(cb.unbind())))
        } else {
            Ok(None)
        }
    }

    pub fn eval_discrete(&self, py: Python<'_>, pop: &[i64], n_genes: usize) -> PyResult<Vec<f64>> {
        if pop.is_empty() || n_genes == 0 {
            return Ok(vec![]);
        }
        let n_pop = pop.len() / n_genes;
        match self {
            Self::Expr {
                exprs,
                par_threshold,
            } => {
                let eval_one = |ind: &[i64]| -> f64 {
                    exprs
                        .iter()
                        .map(|e| {
                            let v = e.eval(ind);
                            if v.is_finite() {
                                v.max(0.0)
                            } else {
                                1e30
                            }
                        })
                        .sum()
                };
                if n_pop >= *par_threshold {
                    Ok(pop.par_chunks_exact(n_genes).map(eval_one).collect())
                } else {
                    Ok(pop.chunks_exact(n_genes).map(eval_one).collect())
                }
            }
            Self::Batch(cb) => {
                let pop_list: Vec<Vec<i64>> =
                    pop.chunks_exact(n_genes).map(|c| c.to_vec()).collect();
                let res = cb.bind(py).call1((pop_list,))?;
                let rows = res.extract::<Vec<Vec<f64>>>()?;
                if rows.len() != n_pop {
                    return Err(PyValueError::new_err(format!(
                        "constraints_batch returned {} rows, expected {n_pop}",
                        rows.len()
                    )));
                }
                Ok(rows.iter().map(|r| sum_violation(r)).collect())
            }
            Self::Single(cb) => {
                let bound = cb.bind(py);
                let mut out = Vec::with_capacity(n_pop);
                for chunk in pop.chunks_exact(n_genes) {
                    let row = bound.call1((chunk.to_vec(),))?.extract::<Vec<f64>>()?;
                    out.push(sum_violation(&row));
                }
                Ok(out)
            }
        }
    }

    pub fn eval_real(&self, py: Python<'_>, pop: &[f64], n_genes: usize) -> PyResult<Vec<f64>> {
        if pop.is_empty() || n_genes == 0 {
            return Ok(vec![]);
        }
        let n_pop = pop.len() / n_genes;
        match self {
            Self::Expr {
                exprs,
                par_threshold,
            } => {
                let eval_one = |ind: &[f64]| -> f64 {
                    exprs
                        .iter()
                        .map(|e| {
                            let v = e.eval_f64(ind);
                            if v.is_finite() {
                                v.max(0.0)
                            } else {
                                1e30
                            }
                        })
                        .sum()
                };
                if n_pop >= *par_threshold {
                    Ok(pop.par_chunks_exact(n_genes).map(eval_one).collect())
                } else {
                    Ok(pop.chunks_exact(n_genes).map(eval_one).collect())
                }
            }
            Self::Batch(cb) => {
                let pop_list: Vec<Vec<f64>> =
                    pop.chunks_exact(n_genes).map(|c| c.to_vec()).collect();
                let res = cb.bind(py).call1((pop_list,))?;
                let rows = res.extract::<Vec<Vec<f64>>>()?;
                if rows.len() != n_pop {
                    return Err(PyValueError::new_err(format!(
                        "constraints_batch returned {} rows, expected {n_pop}",
                        rows.len()
                    )));
                }
                Ok(rows.iter().map(|r| sum_violation(r)).collect())
            }
            Self::Single(cb) => {
                let bound = cb.bind(py);
                let mut out = Vec::with_capacity(n_pop);
                for chunk in pop.chunks_exact(n_genes) {
                    let row = bound.call1((chunk.to_vec(),))?.extract::<Vec<f64>>()?;
                    out.push(sum_violation(&row));
                }
                Ok(out)
            }
        }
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
        match self {
            Self::Expr { .. } => self.eval_real(py, pop, n_genes),
            Self::Batch(cb) => {
                let py_pop = crate::mixed::pop_to_py(py, vars, pop)?;
                let res = cb.bind(py).call1((py_pop,))?;
                let rows = res.extract::<Vec<Vec<f64>>>()?;
                if rows.len() != n_pop {
                    return Err(PyValueError::new_err(format!(
                        "constraints_batch returned {} rows, expected {n_pop}",
                        rows.len()
                    )));
                }
                Ok(rows.iter().map(|r| sum_violation(r)).collect())
            }
            Self::Single(cb) => {
                let bound = cb.bind(py);
                let mut out = Vec::with_capacity(n_pop);
                for chunk in pop.chunks_exact(n_genes) {
                    let py_ind = crate::mixed::ind_to_py(py, vars, chunk)?;
                    let row = bound.call1((py_ind,))?.extract::<Vec<f64>>()?;
                    out.push(sum_violation(&row));
                }
                Ok(out)
            }
        }
    }
}
