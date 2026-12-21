use std::ffi::c_void;

use pyo3::prelude::*;
use pyo3::types::PyCapsule;
use rayon::prelude::*;

pub const CAPSULE_NAME: &std::ffi::CStr = c"gars.batch_scorer";
pub const DEFAULT_PAR_THRESHOLD: usize = 512;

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

struct StatelessBox<F> {
    func: F,
    par_threshold: usize,
}

struct StatefulBox<S, F> {
    state: S,
    func: F,
    par_threshold: usize,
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
    let boxed = &*(user_data as *const StatelessBox<F>);
    let flat = std::slice::from_raw_parts(rows, n_pop * n_genes);
    let out = std::slice::from_raw_parts_mut(out_scores, n_pop);
    if n_pop >= boxed.par_threshold {
        out.par_iter_mut()
            .zip(flat.par_chunks_exact(n_genes))
            .for_each(|(score, ind)| {
                *score = (boxed.func)(ind);
            });
    } else {
        for (score, ind) in out.iter_mut().zip(flat.chunks_exact(n_genes)) {
            *score = (boxed.func)(ind);
        }
    }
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
    if n_pop >= boxed.par_threshold {
        out.par_iter_mut()
            .zip(flat.par_chunks_exact(n_genes))
            .for_each(|(score, ind)| {
                *score = (boxed.func)(&boxed.state, ind);
            });
    } else {
        for (score, ind) in out.iter_mut().zip(flat.chunks_exact(n_genes)) {
            *score = (boxed.func)(&boxed.state, ind);
        }
    }
}

unsafe extern "C" fn stateless_batch_trampoline<F>(
    rows: *const i64,
    n_pop: usize,
    n_genes: usize,
    out_scores: *mut f64,
    user_data: *const c_void,
) where
    F: Fn(&[i64], usize, &mut [f64]) + Send + Sync,
{
    let func = &*(user_data as *const F);
    let flat = std::slice::from_raw_parts(rows, n_pop * n_genes);
    let out = std::slice::from_raw_parts_mut(out_scores, n_pop);
    func(flat, n_genes, out);
}

unsafe extern "C" fn stateful_batch_trampoline<S, F>(
    rows: *const i64,
    n_pop: usize,
    n_genes: usize,
    out_scores: *mut f64,
    user_data: *const c_void,
) where
    S: Send + Sync,
    F: Fn(&S, &[i64], usize, &mut [f64]) + Send + Sync,
{
    let boxed = &*(user_data as *const StatefulBox<S, F>);
    let flat = std::slice::from_raw_parts(rows, n_pop * n_genes);
    let out = std::slice::from_raw_parts_mut(out_scores, n_pop);
    (boxed.func)(&boxed.state, flat, n_genes, out);
}

/// Wrap a stateless per-individual Rust closure into a `gars.batch_scorer` `PyCapsule`.
///
/// Uses `rayon` parallelism when `n_pop >= DEFAULT_PAR_THRESHOLD` and a tight
/// sequential loop below it.
pub fn stateless<F>(py: Python<'_>, func: F) -> PyResult<Py<PyCapsule>>
where
    F: Fn(&[i64]) -> f64 + Send + Sync + 'static,
{
    stateless_with_threshold(py, DEFAULT_PAR_THRESHOLD, func)
}

/// Like [`stateless`], with an explicit `par_threshold` for `rayon` dispatch.
pub fn stateless_with_threshold<F>(
    py: Python<'_>,
    par_threshold: usize,
    func: F,
) -> PyResult<Py<PyCapsule>>
where
    F: Fn(&[i64]) -> f64 + Send + Sync + 'static,
{
    let boxed = Box::new(StatelessBox {
        func,
        par_threshold,
    });
    let user_data = (&*boxed as *const StatelessBox<F>) as usize;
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
/// Uses `rayon` parallelism when `n_pop >= DEFAULT_PAR_THRESHOLD` and a tight
/// sequential loop below it.
pub fn stateful<S, F>(py: Python<'_>, state: S, func: F) -> PyResult<Py<PyCapsule>>
where
    S: Send + Sync + 'static,
    F: Fn(&S, &[i64]) -> f64 + Send + Sync + 'static,
{
    stateful_with_threshold(py, DEFAULT_PAR_THRESHOLD, state, func)
}

/// Like [`stateful`], with an explicit `par_threshold` for `rayon` dispatch.
pub fn stateful_with_threshold<S, F>(
    py: Python<'_>,
    par_threshold: usize,
    state: S,
    func: F,
) -> PyResult<Py<PyCapsule>>
where
    S: Send + Sync + 'static,
    F: Fn(&S, &[i64]) -> f64 + Send + Sync + 'static,
{
    let boxed = Box::new(StatefulBox {
        state,
        func,
        par_threshold,
    });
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

/// Wrap a stateless batch/vectorized Rust closure `(flat_rows, n_genes, out_scores)`
/// into a `gars.batch_scorer` `PyCapsule`.
pub fn stateless_batch<F>(py: Python<'_>, func: F) -> PyResult<Py<PyCapsule>>
where
    F: Fn(&[i64], usize, &mut [f64]) + Send + Sync + 'static,
{
    let boxed = Box::new(func);
    let user_data = (&*boxed as *const F) as usize;
    let owned = OwnedCapsule {
        scorer: CapsuleScorer {
            func: stateless_batch_trampoline::<F>,
            user_data,
        },
        _owned: boxed,
    };
    let cap = PyCapsule::new_with_value(py, owned, CAPSULE_NAME)?;
    Ok(cap.unbind())
}

/// Wrap shared state and a batch/vectorized Rust closure `(state, flat_rows, n_genes, out_scores)`
/// into a `gars.batch_scorer` `PyCapsule`.
pub fn stateful_batch<S, F>(py: Python<'_>, state: S, func: F) -> PyResult<Py<PyCapsule>>
where
    S: Send + Sync + 'static,
    F: Fn(&S, &[i64], usize, &mut [f64]) + Send + Sync + 'static,
{
    let boxed = Box::new(StatefulBox {
        state,
        func,
        par_threshold: 0,
    });
    let user_data = (&*boxed as *const StatefulBox<S, F>) as usize;
    let owned = OwnedCapsule {
        scorer: CapsuleScorer {
            func: stateful_batch_trampoline::<S, F>,
            user_data,
        },
        _owned: boxed,
    };
    let cap = PyCapsule::new_with_value(py, owned, CAPSULE_NAME)?;
    Ok(cap.unbind())
}
