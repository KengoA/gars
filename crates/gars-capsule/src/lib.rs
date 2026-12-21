use std::ffi::c_void;

use pyo3::prelude::*;
use pyo3::types::PyCapsule;
use rayon::prelude::*;

pub const CAPSULE_NAME: &std::ffi::CStr = c"gars.batch_scorer";

#[repr(C)]
pub struct CapsuleScorer {
    pub func: unsafe extern "C" fn(
        rows: *const i64,
        n_pop: usize,
        n_genes: usize,
        out_scores: *mut f64,
        user_data: *const c_void,
    ),
    pub user_data: usize,
}

unsafe impl Send for CapsuleScorer {}

#[repr(C)]
struct OwnedCapsule<T> {
    scorer: CapsuleScorer,
    _owned: Box<T>,
}

unsafe impl<T: Send> Send for OwnedCapsule<T> {}

struct StatefulBox<S, F> {
    state: S,
    func: F,
}

unsafe extern "C" fn stateless_trampoline<F>(
    rows: *const i64,
    n_pop: usize,
    n_genes: usize,
    out_scores: *mut f64,
    user_data: *const c_void,
) where
    F: Fn(&[i64]) -> f64 + Send + Sync,
{
    let func = &*(user_data as *const F);
    let flat = std::slice::from_raw_parts(rows, n_pop * n_genes);
    let out = std::slice::from_raw_parts_mut(out_scores, n_pop);
    out.par_iter_mut()
        .zip(flat.par_chunks_exact(n_genes))
        .for_each(|(score, ind)| {
            *score = func(ind);
        });
}

unsafe extern "C" fn stateful_trampoline<S, F>(
    rows: *const i64,
    n_pop: usize,
    n_genes: usize,
    out_scores: *mut f64,
    user_data: *const c_void,
) where
    S: Send + Sync,
    F: Fn(&S, &[i64]) -> f64 + Send + Sync,
{
    let boxed = &*(user_data as *const StatefulBox<S, F>);
    let flat = std::slice::from_raw_parts(rows, n_pop * n_genes);
    let out = std::slice::from_raw_parts_mut(out_scores, n_pop);
    out.par_iter_mut()
        .zip(flat.par_chunks_exact(n_genes))
        .for_each(|(score, ind)| {
            *score = (boxed.func)(&boxed.state, ind);
        });
}

/// Wrap a stateless per-individual Rust closure into a `gars.batch_scorer` `PyCapsule`.
///
/// The closure is automatically parallelized across the population with `rayon`.
pub fn stateless<F>(py: Python<'_>, func: F) -> PyResult<Py<PyCapsule>>
where
    F: Fn(&[i64]) -> f64 + Send + Sync + 'static,
{
    let boxed = Box::new(func);
    let user_data = (&*boxed as *const F) as usize;
    let owned = OwnedCapsule {
        scorer: CapsuleScorer {
            func: stateless_trampoline::<F>,
            user_data,
        },
        _owned: boxed,
    };
    let cap = PyCapsule::new_with_value(py, owned, CAPSULE_NAME)?;
    Ok(cap.unbind())
}

/// Wrap shared immutable state and a per-individual Rust closure into a `gars.batch_scorer` `PyCapsule`.
///
/// Both `state` and `func` are kept alive for the lifetime of the `PyCapsule` and
/// evaluated in parallel across the population with `rayon`.
pub fn stateful<S, F>(py: Python<'_>, state: S, func: F) -> PyResult<Py<PyCapsule>>
where
    S: Send + Sync + 'static,
    F: Fn(&S, &[i64]) -> f64 + Send + Sync + 'static,
{
    let boxed = Box::new(StatefulBox { state, func });
    let user_data = (&*boxed as *const StatefulBox<S, F>) as usize;
    let owned = OwnedCapsule {
        scorer: CapsuleScorer {
            func: stateful_trampoline::<S, F>,
            user_data,
        },
        _owned: boxed,
    };
    let cap = PyCapsule::new_with_value(py, owned, CAPSULE_NAME)?;
    Ok(cap.unbind())
}
