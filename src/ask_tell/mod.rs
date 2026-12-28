mod codec;
mod continuous;
mod discrete;
mod mixed;
mod multi;

pub use continuous::ContinuousAskTell;
pub use discrete::DiscreteAskTell;
pub use mixed::MixedAskTell;
pub use multi::{ContinuousMultiAskTell, DiscreteMultiAskTell, MixedMultiAskTell};

use std::collections::HashSet;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyFloat;

use crate::{constraints, extract_f64_2d_flat, extract_f64_matrix, extract_f64_vec};
use codec::{
    KIND_CONTINUOUS, KIND_CONTINUOUS_MULTI, KIND_DISCRETE, KIND_DISCRETE_MULTI, KIND_MIXED,
    KIND_MIXED_MULTI, MAGIC,
};

#[inline]
fn normalize_scalar_cv(v: f64) -> f64 {
    if v.is_nan() {
        f64::NAN
    } else if !v.is_finite() {
        if v > 0.0 {
            1e30
        } else {
            0.0
        }
    } else {
        v.max(0.0)
    }
}

pub(crate) fn extract_tell_cvs(
    cv_obj: Option<&Bound<'_, PyAny>>,
    expected_n: usize,
) -> PyResult<Option<Vec<f64>>> {
    let Some(obj) = cv_obj else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    if let Some(buf_res) = extract_f64_2d_flat(obj) {
        let (flat, n_rows, n_cols) = buf_res?;
        if n_rows != expected_n {
            return Err(PyValueError::new_err(format!(
                "constraint_violations has {n_rows} rows, expected {expected_n}"
            )));
        }
        if n_cols == 0 {
            return Ok(Some(vec![0.0; expected_n]));
        }
        return Ok(Some(
            flat.chunks_exact(n_cols)
                .map(|r| constraints::sum_violation(r, false, 0.0))
                .collect(),
        ));
    }
    if let Ok(mut it) = obj.try_iter() {
        if let Some(first_res) = it.next() {
            let first = first_res?;
            let is_2d = !first.is_instance_of::<PyFloat>() && first.try_iter().is_ok();
            if is_2d {
                let mat = extract_f64_matrix(obj)?;
                if mat.len() != expected_n {
                    return Err(PyValueError::new_err(format!(
                        "constraint_violations has {} rows, expected {expected_n}",
                        mat.len()
                    )));
                }
                return Ok(Some(
                    mat.iter()
                        .map(|r| constraints::sum_violation(r, false, 0.0))
                        .collect(),
                ));
            }
        }
    }
    let vec = extract_f64_vec(obj)?;
    if vec.len() != expected_n {
        return Err(PyValueError::new_err(format!(
            "constraint_violations length ({}) must match expected count ({expected_n})",
            vec.len()
        )));
    }
    Ok(Some(vec.into_iter().map(normalize_scalar_cv).collect()))
}

fn dedup_tail_i64(elites: &[i64], tail: &mut Vec<i64>, n_genes: usize) {
    if n_genes == 0 || tail.is_empty() {
        return;
    }
    let mut seen: HashSet<Vec<i64>> = elites.chunks_exact(n_genes).map(|c| c.to_vec()).collect();
    let mut out = Vec::with_capacity(tail.len());
    for chunk in tail.chunks_exact(n_genes) {
        if seen.insert(chunk.to_vec()) {
            out.extend_from_slice(chunk);
        }
    }
    *tail = out;
}

fn dedup_tail_f64(elites: &[f64], tail: &mut Vec<f64>, n_genes: usize) {
    if n_genes == 0 || tail.is_empty() {
        return;
    }
    let mut seen: HashSet<Vec<u64>> = elites
        .chunks_exact(n_genes)
        .map(|c| c.iter().map(|v| (v + 0.0).to_bits()).collect())
        .collect();
    let mut out = Vec::with_capacity(tail.len());
    for chunk in tail.chunks_exact(n_genes) {
        let key: Vec<u64> = chunk.iter().map(|v| (v + 0.0).to_bits()).collect();
        if seen.insert(key) {
            out.extend_from_slice(chunk);
        }
    }
    *tail = out;
}

#[pyfunction]
pub fn _unpickle_ask_tell(py: Python<'_>, data: &[u8]) -> PyResult<Py<PyAny>> {
    if data.len() < 9 || &data[..8] != MAGIC {
        return Err(PyValueError::new_err(
            "Invalid AskTell state bytes (bad header)",
        ));
    }
    match data[8] {
        KIND_DISCRETE => Ok(Py::new(py, DiscreteAskTell::decode_bytes(data)?)?.into_any()),
        KIND_CONTINUOUS => Ok(Py::new(py, ContinuousAskTell::decode_bytes(data)?)?.into_any()),
        KIND_MIXED => Ok(Py::new(py, MixedAskTell::decode_bytes(data)?)?.into_any()),
        KIND_DISCRETE_MULTI => {
            Ok(Py::new(py, DiscreteMultiAskTell::decode_bytes(data)?)?.into_any())
        }
        KIND_CONTINUOUS_MULTI => {
            Ok(Py::new(py, ContinuousMultiAskTell::decode_bytes(data)?)?.into_any())
        }
        KIND_MIXED_MULTI => Ok(Py::new(py, MixedMultiAskTell::decode_bytes(data)?)?.into_any()),
        _ => Err(PyValueError::new_err(
            "Unknown AskTell class tag in state bytes",
        )),
    }
}
