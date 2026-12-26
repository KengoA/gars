use std::ffi::{c_void, CStr};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyCapsule;
use rayon::prelude::*;

pub const CAPSULE_NAME: &CStr = c"gars.batch_scorer";
pub const REAL_CAPSULE_NAME: &CStr = c"gars.real_batch_scorer";
pub const MULTI_CAPSULE_NAME: &CStr = c"gars.multi_batch_scorer";
pub const REAL_MULTI_CAPSULE_NAME: &CStr = c"gars.real_multi_batch_scorer";
pub const DEFAULT_PAR_THRESHOLD: usize = 1024;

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
pub struct RealCapsuleScorer {
    pub func: unsafe extern "C" fn(
        rows: *const f64,
        n_pop: usize,
        n_genes: usize,
        out_scores: *mut f64,
        user_data: *const c_void,
    ),
    pub user_data: usize,
}

unsafe impl Send for RealCapsuleScorer {}

#[repr(C)]
pub struct MultiCapsuleScorer {
    pub func: unsafe extern "C" fn(
        rows: *const i64,
        n_pop: usize,
        n_genes: usize,
        n_obj: usize,
        out_objs: *mut f64,
        user_data: *const c_void,
    ),
    pub user_data: usize,
    pub n_obj: usize,
}

unsafe impl Send for MultiCapsuleScorer {}

#[repr(C)]
pub struct RealMultiCapsuleScorer {
    pub func: unsafe extern "C" fn(
        rows: *const f64,
        n_pop: usize,
        n_genes: usize,
        n_obj: usize,
        out_objs: *mut f64,
        user_data: *const c_void,
    ),
    pub user_data: usize,
    pub n_obj: usize,
}

unsafe impl Send for RealMultiCapsuleScorer {}

#[repr(C)]
struct OwnedCapsule<C, T> {
    scorer: C,
    _owned: Box<T>,
}

unsafe impl<C: Send, T: Send> Send for OwnedCapsule<C, T> {}

struct StatelessBox<F> {
    func: F,
    par_threshold: usize,
}

struct StatefulBox<S, F> {
    state: S,
    func: F,
    par_threshold: usize,
}

unsafe fn validate_slices<'a, T>(
    rows: *const T,
    n_pop: usize,
    n_genes: usize,
    out_scores: *mut f64,
    user_data: *const c_void,
) -> Option<(&'a [T], &'a mut [f64])> {
    if out_scores.is_null() || n_pop == 0 {
        return None;
    }
    let out = std::slice::from_raw_parts_mut(out_scores, n_pop);
    if rows.is_null() || user_data.is_null() || n_genes == 0 {
        out.fill(f64::NAN);
        return None;
    }
    let Some(total) = n_pop.checked_mul(n_genes) else {
        out.fill(f64::NAN);
        return None;
    };
    let flat = std::slice::from_raw_parts(rows, total);
    Some((flat, out))
}

unsafe fn validate_multi_slices<'a, T>(
    rows: *const T,
    n_pop: usize,
    n_genes: usize,
    n_obj: usize,
    out_objs: *mut f64,
    user_data: *const c_void,
) -> Option<(&'a [T], &'a mut [f64])> {
    if out_objs.is_null() || n_pop == 0 || n_obj == 0 {
        return None;
    }
    let total_out = n_pop.checked_mul(n_obj)?;
    let out = std::slice::from_raw_parts_mut(out_objs, total_out);
    if rows.is_null() || user_data.is_null() || n_genes == 0 {
        out.fill(f64::NAN);
        return None;
    }
    let Some(total_in) = n_pop.checked_mul(n_genes) else {
        out.fill(f64::NAN);
        return None;
    };
    let flat = std::slice::from_raw_parts(rows, total_in);
    Some((flat, out))
}

#[inline]
fn should_parallelize(n_pop: usize, n_genes: usize, par_threshold: usize) -> bool {
    n_pop >= par_threshold
        || (n_pop >= 64 && n_pop.saturating_mul(n_genes) >= par_threshold.saturating_mul(64))
}

unsafe extern "C" fn stateless_trampoline<T, F>(
    rows: *const T,
    n_pop: usize,
    n_genes: usize,
    out_scores: *mut f64,
    user_data: *const c_void,
) where
    T: Sync,
    F: Fn(&[T]) -> f64 + Send + Sync,
{
    let Some((flat, out)) = validate_slices(rows, n_pop, n_genes, out_scores, user_data) else {
        return;
    };
    let boxed = &*(user_data as *const StatelessBox<F>);
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if should_parallelize(n_pop, n_genes, boxed.par_threshold) {
            let chunk = (n_pop / 16).clamp(1, 64);
            out.par_chunks_mut(chunk)
                .zip(flat.par_chunks(chunk * n_genes))
                .for_each(|(out_chunk, pop_chunk)| {
                    for (score, ind) in out_chunk.iter_mut().zip(pop_chunk.chunks_exact(n_genes)) {
                        *score = (boxed.func)(ind);
                    }
                });
        } else {
            for (score, ind) in out.iter_mut().zip(flat.chunks_exact(n_genes)) {
                *score = (boxed.func)(ind);
            }
        }
    }));
    if res.is_err() {
        out.fill(f64::NAN);
    }
}

unsafe extern "C" fn stateful_trampoline<T, S, F>(
    rows: *const T,
    n_pop: usize,
    n_genes: usize,
    out_scores: *mut f64,
    user_data: *const c_void,
) where
    T: Sync,
    S: Send + Sync,
    F: Fn(&S, &[T]) -> f64 + Send + Sync,
{
    let Some((flat, out)) = validate_slices(rows, n_pop, n_genes, out_scores, user_data) else {
        return;
    };
    let boxed = &*(user_data as *const StatefulBox<S, F>);
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if should_parallelize(n_pop, n_genes, boxed.par_threshold) {
            let chunk = (n_pop / 16).clamp(1, 64);
            out.par_chunks_mut(chunk)
                .zip(flat.par_chunks(chunk * n_genes))
                .for_each(|(out_chunk, pop_chunk)| {
                    for (score, ind) in out_chunk.iter_mut().zip(pop_chunk.chunks_exact(n_genes)) {
                        *score = (boxed.func)(&boxed.state, ind);
                    }
                });
        } else {
            for (score, ind) in out.iter_mut().zip(flat.chunks_exact(n_genes)) {
                *score = (boxed.func)(&boxed.state, ind);
            }
        }
    }));
    if res.is_err() {
        out.fill(f64::NAN);
    }
}

unsafe extern "C" fn stateless_batch_trampoline<T, F>(
    rows: *const T,
    n_pop: usize,
    n_genes: usize,
    out_scores: *mut f64,
    user_data: *const c_void,
) where
    F: Fn(&[T], usize, &mut [f64]) + Send + Sync,
{
    let Some((flat, out)) = validate_slices(rows, n_pop, n_genes, out_scores, user_data) else {
        return;
    };
    let func = &*(user_data as *const F);
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        func(flat, n_genes, out);
    }));
    if res.is_err() {
        out.fill(f64::NAN);
    }
}

unsafe extern "C" fn stateful_batch_trampoline<T, S, F>(
    rows: *const T,
    n_pop: usize,
    n_genes: usize,
    out_scores: *mut f64,
    user_data: *const c_void,
) where
    S: Send + Sync,
    F: Fn(&S, &[T], usize, &mut [f64]) + Send + Sync,
{
    let Some((flat, out)) = validate_slices(rows, n_pop, n_genes, out_scores, user_data) else {
        return;
    };
    let boxed = &*(user_data as *const StatefulBox<S, F>);
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (boxed.func)(&boxed.state, flat, n_genes, out);
    }));
    if res.is_err() {
        out.fill(f64::NAN);
    }
}

unsafe extern "C" fn multi_stateless_trampoline<T, F>(
    rows: *const T,
    n_pop: usize,
    n_genes: usize,
    n_obj: usize,
    out_objs: *mut f64,
    user_data: *const c_void,
) where
    T: Sync,
    F: Fn(&[T], &mut [f64]) + Send + Sync,
{
    let Some((flat, out)) = validate_multi_slices(rows, n_pop, n_genes, n_obj, out_objs, user_data)
    else {
        return;
    };
    let boxed = &*(user_data as *const StatelessBox<F>);
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if should_parallelize(n_pop, n_genes, boxed.par_threshold) {
            let chunk = (n_pop / 16).clamp(1, 64);
            out.par_chunks_mut(chunk * n_obj)
                .zip(flat.par_chunks(chunk * n_genes))
                .for_each(|(out_chunk, pop_chunk)| {
                    for (obj_row, ind) in out_chunk
                        .chunks_exact_mut(n_obj)
                        .zip(pop_chunk.chunks_exact(n_genes))
                    {
                        (boxed.func)(ind, obj_row);
                    }
                });
        } else {
            for (obj_row, ind) in out.chunks_exact_mut(n_obj).zip(flat.chunks_exact(n_genes)) {
                (boxed.func)(ind, obj_row);
            }
        }
    }));
    if res.is_err() {
        out.fill(f64::NAN);
    }
}

unsafe extern "C" fn multi_stateful_trampoline<T, S, F>(
    rows: *const T,
    n_pop: usize,
    n_genes: usize,
    n_obj: usize,
    out_objs: *mut f64,
    user_data: *const c_void,
) where
    T: Sync,
    S: Send + Sync,
    F: Fn(&S, &[T], &mut [f64]) + Send + Sync,
{
    let Some((flat, out)) = validate_multi_slices(rows, n_pop, n_genes, n_obj, out_objs, user_data)
    else {
        return;
    };
    let boxed = &*(user_data as *const StatefulBox<S, F>);
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if should_parallelize(n_pop, n_genes, boxed.par_threshold) {
            let chunk = (n_pop / 16).clamp(1, 64);
            out.par_chunks_mut(chunk * n_obj)
                .zip(flat.par_chunks(chunk * n_genes))
                .for_each(|(out_chunk, pop_chunk)| {
                    for (obj_row, ind) in out_chunk
                        .chunks_exact_mut(n_obj)
                        .zip(pop_chunk.chunks_exact(n_genes))
                    {
                        (boxed.func)(&boxed.state, ind, obj_row);
                    }
                });
        } else {
            for (obj_row, ind) in out.chunks_exact_mut(n_obj).zip(flat.chunks_exact(n_genes)) {
                (boxed.func)(&boxed.state, ind, obj_row);
            }
        }
    }));
    if res.is_err() {
        out.fill(f64::NAN);
    }
}

unsafe extern "C" fn multi_stateless_batch_trampoline<T, F>(
    rows: *const T,
    n_pop: usize,
    n_genes: usize,
    n_obj: usize,
    out_objs: *mut f64,
    user_data: *const c_void,
) where
    F: Fn(&[T], usize, usize, &mut [f64]) + Send + Sync,
{
    let Some((flat, out)) = validate_multi_slices(rows, n_pop, n_genes, n_obj, out_objs, user_data)
    else {
        return;
    };
    let func = &*(user_data as *const F);
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        func(flat, n_genes, n_obj, out);
    }));
    if res.is_err() {
        out.fill(f64::NAN);
    }
}

unsafe extern "C" fn multi_stateful_batch_trampoline<T, S, F>(
    rows: *const T,
    n_pop: usize,
    n_genes: usize,
    n_obj: usize,
    out_objs: *mut f64,
    user_data: *const c_void,
) where
    S: Send + Sync,
    F: Fn(&S, &[T], usize, usize, &mut [f64]) + Send + Sync,
{
    let Some((flat, out)) = validate_multi_slices(rows, n_pop, n_genes, n_obj, out_objs, user_data)
    else {
        return;
    };
    let boxed = &*(user_data as *const StatefulBox<S, F>);
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (boxed.func)(&boxed.state, flat, n_genes, n_obj, out);
    }));
    if res.is_err() {
        out.fill(f64::NAN);
    }
}

fn check_n_obj(n_obj: usize) -> PyResult<()> {
    if n_obj == 0 {
        Err(PyValueError::new_err("n_obj must be >= 1"))
    } else {
        Ok(())
    }
}

/// Wrap a stateless per-individual discrete closure into a `gars.batch_scorer` `PyCapsule`.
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
            func: stateless_trampoline::<i64, F>,
            user_data,
        },
        _owned: boxed,
    };
    Ok(PyCapsule::new_with_value(py, owned, CAPSULE_NAME)?.unbind())
}

/// Wrap shared immutable state and a per-individual discrete closure into a `gars.batch_scorer` `PyCapsule`.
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
            func: stateful_trampoline::<i64, S, F>,
            user_data,
        },
        _owned: boxed,
    };
    Ok(PyCapsule::new_with_value(py, owned, CAPSULE_NAME)?.unbind())
}

/// Wrap a stateless batch discrete closure `(flat_rows, n_genes, out_scores)` into a `gars.batch_scorer` `PyCapsule`.
pub fn stateless_batch<F>(py: Python<'_>, func: F) -> PyResult<Py<PyCapsule>>
where
    F: Fn(&[i64], usize, &mut [f64]) + Send + Sync + 'static,
{
    let boxed = Box::new(func);
    let user_data = (&*boxed as *const F) as usize;
    let owned = OwnedCapsule {
        scorer: CapsuleScorer {
            func: stateless_batch_trampoline::<i64, F>,
            user_data,
        },
        _owned: boxed,
    };
    Ok(PyCapsule::new_with_value(py, owned, CAPSULE_NAME)?.unbind())
}

/// Wrap shared state and a batch discrete closure `(state, flat_rows, n_genes, out_scores)` into a `gars.batch_scorer` `PyCapsule`.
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
            func: stateful_batch_trampoline::<i64, S, F>,
            user_data,
        },
        _owned: boxed,
    };
    Ok(PyCapsule::new_with_value(py, owned, CAPSULE_NAME)?.unbind())
}

/// Wrap a stateless per-individual continuous (`&[f64]`) closure into a `gars.real_batch_scorer` `PyCapsule`.
pub fn real_stateless<F>(py: Python<'_>, func: F) -> PyResult<Py<PyCapsule>>
where
    F: Fn(&[f64]) -> f64 + Send + Sync + 'static,
{
    real_stateless_with_threshold(py, DEFAULT_PAR_THRESHOLD, func)
}

/// Like [`real_stateless`], with an explicit `par_threshold` for `rayon` dispatch.
pub fn real_stateless_with_threshold<F>(
    py: Python<'_>,
    par_threshold: usize,
    func: F,
) -> PyResult<Py<PyCapsule>>
where
    F: Fn(&[f64]) -> f64 + Send + Sync + 'static,
{
    let boxed = Box::new(StatelessBox {
        func,
        par_threshold,
    });
    let user_data = (&*boxed as *const StatelessBox<F>) as usize;
    let owned = OwnedCapsule {
        scorer: RealCapsuleScorer {
            func: stateless_trampoline::<f64, F>,
            user_data,
        },
        _owned: boxed,
    };
    Ok(PyCapsule::new_with_value(py, owned, REAL_CAPSULE_NAME)?.unbind())
}

/// Wrap shared immutable state and a per-individual continuous closure into a `gars.real_batch_scorer` `PyCapsule`.
pub fn real_stateful<S, F>(py: Python<'_>, state: S, func: F) -> PyResult<Py<PyCapsule>>
where
    S: Send + Sync + 'static,
    F: Fn(&S, &[f64]) -> f64 + Send + Sync + 'static,
{
    real_stateful_with_threshold(py, DEFAULT_PAR_THRESHOLD, state, func)
}

/// Like [`real_stateful`], with an explicit `par_threshold` for `rayon` dispatch.
pub fn real_stateful_with_threshold<S, F>(
    py: Python<'_>,
    par_threshold: usize,
    state: S,
    func: F,
) -> PyResult<Py<PyCapsule>>
where
    S: Send + Sync + 'static,
    F: Fn(&S, &[f64]) -> f64 + Send + Sync + 'static,
{
    let boxed = Box::new(StatefulBox {
        state,
        func,
        par_threshold,
    });
    let user_data = (&*boxed as *const StatefulBox<S, F>) as usize;
    let owned = OwnedCapsule {
        scorer: RealCapsuleScorer {
            func: stateful_trampoline::<f64, S, F>,
            user_data,
        },
        _owned: boxed,
    };
    Ok(PyCapsule::new_with_value(py, owned, REAL_CAPSULE_NAME)?.unbind())
}

/// Wrap a stateless batch continuous closure `(flat_rows, n_genes, out_scores)` into a `gars.real_batch_scorer` `PyCapsule`.
pub fn real_stateless_batch<F>(py: Python<'_>, func: F) -> PyResult<Py<PyCapsule>>
where
    F: Fn(&[f64], usize, &mut [f64]) + Send + Sync + 'static,
{
    let boxed = Box::new(func);
    let user_data = (&*boxed as *const F) as usize;
    let owned = OwnedCapsule {
        scorer: RealCapsuleScorer {
            func: stateless_batch_trampoline::<f64, F>,
            user_data,
        },
        _owned: boxed,
    };
    Ok(PyCapsule::new_with_value(py, owned, REAL_CAPSULE_NAME)?.unbind())
}

/// Wrap shared state and a batch continuous closure `(state, flat_rows, n_genes, out_scores)` into a `gars.real_batch_scorer` `PyCapsule`.
pub fn real_stateful_batch<S, F>(py: Python<'_>, state: S, func: F) -> PyResult<Py<PyCapsule>>
where
    S: Send + Sync + 'static,
    F: Fn(&S, &[f64], usize, &mut [f64]) + Send + Sync + 'static,
{
    let boxed = Box::new(StatefulBox {
        state,
        func,
        par_threshold: 0,
    });
    let user_data = (&*boxed as *const StatefulBox<S, F>) as usize;
    let owned = OwnedCapsule {
        scorer: RealCapsuleScorer {
            func: stateful_batch_trampoline::<f64, S, F>,
            user_data,
        },
        _owned: boxed,
    };
    Ok(PyCapsule::new_with_value(py, owned, REAL_CAPSULE_NAME)?.unbind())
}

/// Wrap a stateless per-individual discrete multi-objective closure `(|ind, out_objs|)`
/// into a `gars.multi_batch_scorer` `PyCapsule`.
pub fn multi_stateless<F>(py: Python<'_>, n_obj: usize, func: F) -> PyResult<Py<PyCapsule>>
where
    F: Fn(&[i64], &mut [f64]) + Send + Sync + 'static,
{
    multi_stateless_with_threshold(py, n_obj, DEFAULT_PAR_THRESHOLD, func)
}

/// Like [`multi_stateless`], with an explicit `par_threshold` for `rayon` dispatch.
pub fn multi_stateless_with_threshold<F>(
    py: Python<'_>,
    n_obj: usize,
    par_threshold: usize,
    func: F,
) -> PyResult<Py<PyCapsule>>
where
    F: Fn(&[i64], &mut [f64]) + Send + Sync + 'static,
{
    check_n_obj(n_obj)?;
    let boxed = Box::new(StatelessBox {
        func,
        par_threshold,
    });
    let user_data = (&*boxed as *const StatelessBox<F>) as usize;
    let owned = OwnedCapsule {
        scorer: MultiCapsuleScorer {
            func: multi_stateless_trampoline::<i64, F>,
            user_data,
            n_obj,
        },
        _owned: boxed,
    };
    Ok(PyCapsule::new_with_value(py, owned, MULTI_CAPSULE_NAME)?.unbind())
}

/// Wrap shared state and a per-individual discrete multi-objective closure `(|state, ind, out_objs|)`
/// into a `gars.multi_batch_scorer` `PyCapsule`.
pub fn multi_stateful<S, F>(
    py: Python<'_>,
    n_obj: usize,
    state: S,
    func: F,
) -> PyResult<Py<PyCapsule>>
where
    S: Send + Sync + 'static,
    F: Fn(&S, &[i64], &mut [f64]) + Send + Sync + 'static,
{
    multi_stateful_with_threshold(py, n_obj, DEFAULT_PAR_THRESHOLD, state, func)
}

/// Like [`multi_stateful`], with an explicit `par_threshold` for `rayon` dispatch.
pub fn multi_stateful_with_threshold<S, F>(
    py: Python<'_>,
    n_obj: usize,
    par_threshold: usize,
    state: S,
    func: F,
) -> PyResult<Py<PyCapsule>>
where
    S: Send + Sync + 'static,
    F: Fn(&S, &[i64], &mut [f64]) + Send + Sync + 'static,
{
    check_n_obj(n_obj)?;
    let boxed = Box::new(StatefulBox {
        state,
        func,
        par_threshold,
    });
    let user_data = (&*boxed as *const StatefulBox<S, F>) as usize;
    let owned = OwnedCapsule {
        scorer: MultiCapsuleScorer {
            func: multi_stateful_trampoline::<i64, S, F>,
            user_data,
            n_obj,
        },
        _owned: boxed,
    };
    Ok(PyCapsule::new_with_value(py, owned, MULTI_CAPSULE_NAME)?.unbind())
}

/// Wrap a stateless batch discrete multi-objective closure `(flat_rows, n_genes, n_obj, flat_out_objs)`
/// into a `gars.multi_batch_scorer` `PyCapsule`.
pub fn multi_stateless_batch<F>(py: Python<'_>, n_obj: usize, func: F) -> PyResult<Py<PyCapsule>>
where
    F: Fn(&[i64], usize, usize, &mut [f64]) + Send + Sync + 'static,
{
    check_n_obj(n_obj)?;
    let boxed = Box::new(func);
    let user_data = (&*boxed as *const F) as usize;
    let owned = OwnedCapsule {
        scorer: MultiCapsuleScorer {
            func: multi_stateless_batch_trampoline::<i64, F>,
            user_data,
            n_obj,
        },
        _owned: boxed,
    };
    Ok(PyCapsule::new_with_value(py, owned, MULTI_CAPSULE_NAME)?.unbind())
}

/// Wrap shared state and a batch discrete multi-objective closure `(state, flat_rows, n_genes, n_obj, flat_out_objs)`
/// into a `gars.multi_batch_scorer` `PyCapsule`.
pub fn multi_stateful_batch<S, F>(
    py: Python<'_>,
    n_obj: usize,
    state: S,
    func: F,
) -> PyResult<Py<PyCapsule>>
where
    S: Send + Sync + 'static,
    F: Fn(&S, &[i64], usize, usize, &mut [f64]) + Send + Sync + 'static,
{
    check_n_obj(n_obj)?;
    let boxed = Box::new(StatefulBox {
        state,
        func,
        par_threshold: 0,
    });
    let user_data = (&*boxed as *const StatefulBox<S, F>) as usize;
    let owned = OwnedCapsule {
        scorer: MultiCapsuleScorer {
            func: multi_stateful_batch_trampoline::<i64, S, F>,
            user_data,
            n_obj,
        },
        _owned: boxed,
    };
    Ok(PyCapsule::new_with_value(py, owned, MULTI_CAPSULE_NAME)?.unbind())
}

/// Wrap a stateless per-individual continuous multi-objective closure `(|ind, out_objs|)`
/// into a `gars.real_multi_batch_scorer` `PyCapsule`.
pub fn real_multi_stateless<F>(py: Python<'_>, n_obj: usize, func: F) -> PyResult<Py<PyCapsule>>
where
    F: Fn(&[f64], &mut [f64]) + Send + Sync + 'static,
{
    real_multi_stateless_with_threshold(py, n_obj, DEFAULT_PAR_THRESHOLD, func)
}

/// Like [`real_multi_stateless`], with an explicit `par_threshold` for `rayon` dispatch.
pub fn real_multi_stateless_with_threshold<F>(
    py: Python<'_>,
    n_obj: usize,
    par_threshold: usize,
    func: F,
) -> PyResult<Py<PyCapsule>>
where
    F: Fn(&[f64], &mut [f64]) + Send + Sync + 'static,
{
    check_n_obj(n_obj)?;
    let boxed = Box::new(StatelessBox {
        func,
        par_threshold,
    });
    let user_data = (&*boxed as *const StatelessBox<F>) as usize;
    let owned = OwnedCapsule {
        scorer: RealMultiCapsuleScorer {
            func: multi_stateless_trampoline::<f64, F>,
            user_data,
            n_obj,
        },
        _owned: boxed,
    };
    Ok(PyCapsule::new_with_value(py, owned, REAL_MULTI_CAPSULE_NAME)?.unbind())
}

/// Wrap shared state and a per-individual continuous multi-objective closure `(|state, ind, out_objs|)`
/// into a `gars.real_multi_batch_scorer` `PyCapsule`.
pub fn real_multi_stateful<S, F>(
    py: Python<'_>,
    n_obj: usize,
    state: S,
    func: F,
) -> PyResult<Py<PyCapsule>>
where
    S: Send + Sync + 'static,
    F: Fn(&S, &[f64], &mut [f64]) + Send + Sync + 'static,
{
    real_multi_stateful_with_threshold(py, n_obj, DEFAULT_PAR_THRESHOLD, state, func)
}

/// Like [`real_multi_stateful`], with an explicit `par_threshold` for `rayon` dispatch.
pub fn real_multi_stateful_with_threshold<S, F>(
    py: Python<'_>,
    n_obj: usize,
    par_threshold: usize,
    state: S,
    func: F,
) -> PyResult<Py<PyCapsule>>
where
    S: Send + Sync + 'static,
    F: Fn(&S, &[f64], &mut [f64]) + Send + Sync + 'static,
{
    check_n_obj(n_obj)?;
    let boxed = Box::new(StatefulBox {
        state,
        func,
        par_threshold,
    });
    let user_data = (&*boxed as *const StatefulBox<S, F>) as usize;
    let owned = OwnedCapsule {
        scorer: RealMultiCapsuleScorer {
            func: multi_stateful_trampoline::<f64, S, F>,
            user_data,
            n_obj,
        },
        _owned: boxed,
    };
    Ok(PyCapsule::new_with_value(py, owned, REAL_MULTI_CAPSULE_NAME)?.unbind())
}

/// Wrap a stateless batch continuous multi-objective closure `(flat_rows, n_genes, n_obj, flat_out_objs)`
/// into a `gars.real_multi_batch_scorer` `PyCapsule`.
pub fn real_multi_stateless_batch<F>(
    py: Python<'_>,
    n_obj: usize,
    func: F,
) -> PyResult<Py<PyCapsule>>
where
    F: Fn(&[f64], usize, usize, &mut [f64]) + Send + Sync + 'static,
{
    check_n_obj(n_obj)?;
    let boxed = Box::new(func);
    let user_data = (&*boxed as *const F) as usize;
    let owned = OwnedCapsule {
        scorer: RealMultiCapsuleScorer {
            func: multi_stateless_batch_trampoline::<f64, F>,
            user_data,
            n_obj,
        },
        _owned: boxed,
    };
    Ok(PyCapsule::new_with_value(py, owned, REAL_MULTI_CAPSULE_NAME)?.unbind())
}

/// Wrap shared state and a batch continuous multi-objective closure `(state, flat_rows, n_genes, n_obj, flat_out_objs)`
/// into a `gars.real_multi_batch_scorer` `PyCapsule`.
pub fn real_multi_stateful_batch<S, F>(
    py: Python<'_>,
    n_obj: usize,
    state: S,
    func: F,
) -> PyResult<Py<PyCapsule>>
where
    S: Send + Sync + 'static,
    F: Fn(&S, &[f64], usize, usize, &mut [f64]) + Send + Sync + 'static,
{
    check_n_obj(n_obj)?;
    let boxed = Box::new(StatefulBox {
        state,
        func,
        par_threshold: 0,
    });
    let user_data = (&*boxed as *const StatefulBox<S, F>) as usize;
    let owned = OwnedCapsule {
        scorer: RealMultiCapsuleScorer {
            func: multi_stateful_batch_trampoline::<f64, S, F>,
            user_data,
            n_obj,
        },
        _owned: boxed,
    };
    Ok(PyCapsule::new_with_value(py, owned, REAL_MULTI_CAPSULE_NAME)?.unbind())
}

#[cfg(test)]
mod tests {
    use super::*;

    type StatelessFn = fn(&[i64]) -> f64;
    type StatefulFn = fn(&i64, &[i64]) -> f64;
    type BatchFn = fn(&[i64], usize, &mut [f64]);
    type StatefulBatchFn = fn(&i64, &[i64], usize, &mut [f64]);
    type RealStatelessFn = fn(&[f64]) -> f64;
    type MultiStatelessFn = fn(&[f64], &mut [f64]);
    type MultiStatefulFn = fn(&f64, &[i64], &mut [f64]);
    type MultiBatchFn = fn(&[f64], usize, usize, &mut [f64]);
    type MultiStatefulBatchFn = fn(&f64, &[i64], usize, usize, &mut [f64]);

    #[test]
    fn trampolines_catch_panics_and_guard_invalid_slices() {
        let stateless_box: StatelessBox<StatelessFn> = StatelessBox {
            func: |ind: &[i64]| -> f64 {
                if ind[0] < 0 {
                    panic!("boom stateless");
                }
                ind[0] as f64
            },
            par_threshold: 2,
        };
        let ud = (&stateless_box as *const _) as *const c_void;

        let rows = [-1i64];
        let mut out = [0.0f64];
        unsafe {
            stateless_trampoline::<i64, StatelessFn>(rows.as_ptr(), 1, 1, out.as_mut_ptr(), ud);
        }
        assert!(out[0].is_nan());

        let rows_par = [1i64, -2i64, 3i64];
        let mut out_par = [0.0f64; 3];
        unsafe {
            stateless_trampoline::<i64, StatelessFn>(
                rows_par.as_ptr(),
                3,
                1,
                out_par.as_mut_ptr(),
                ud,
            );
        }
        assert!(out_par.iter().all(|v| v.is_nan()));

        let mut out_guard = [1.0f64; 2];
        unsafe {
            stateless_trampoline::<i64, StatelessFn>(
                rows_par.as_ptr(),
                2,
                0,
                out_guard.as_mut_ptr(),
                ud,
            );
        }
        assert!(out_guard.iter().all(|v| v.is_nan()));

        let mut out_ovf = [1.0f64; 2];
        unsafe {
            stateless_trampoline::<i64, StatelessFn>(
                rows_par.as_ptr(),
                2,
                usize::MAX,
                out_ovf.as_mut_ptr(),
                ud,
            );
        }
        assert!(out_ovf.iter().all(|v| v.is_nan()));

        unsafe {
            stateless_trampoline::<i64, StatelessFn>(
                rows_par.as_ptr(),
                0,
                1,
                out_ovf.as_mut_ptr(),
                ud,
            );
            stateless_trampoline::<i64, StatelessFn>(
                rows_par.as_ptr(),
                2,
                1,
                std::ptr::null_mut(),
                ud,
            );
        }

        let stateful_box: StatefulBox<i64, StatefulFn> = StatefulBox {
            state: 10i64,
            func: |_s: &i64, _ind: &[i64]| -> f64 { panic!("boom stateful") },
            par_threshold: 4,
        };
        let mut out_sf = [0.0f64];
        unsafe {
            stateful_trampoline::<i64, i64, StatefulFn>(
                rows.as_ptr(),
                1,
                1,
                out_sf.as_mut_ptr(),
                (&stateful_box as *const _) as *const c_void,
            );
        }
        assert!(out_sf[0].is_nan());

        let batch_fn: BatchFn = |_flat: &[i64], _ng: usize, _out: &mut [f64]| panic!("boom batch");
        let mut out_b = [0.0f64];
        unsafe {
            stateless_batch_trampoline::<i64, BatchFn>(
                rows.as_ptr(),
                1,
                1,
                out_b.as_mut_ptr(),
                (&batch_fn as *const _) as *const c_void,
            );
        }
        assert!(out_b[0].is_nan());

        let sb_box: StatefulBox<i64, StatefulBatchFn> = StatefulBox {
            state: 5i64,
            func: |_s: &i64, _flat: &[i64], _ng: usize, _out: &mut [f64]| {
                panic!("boom stateful batch")
            },
            par_threshold: 0,
        };
        let mut out_sb = [0.0f64];
        unsafe {
            stateful_batch_trampoline::<i64, i64, StatefulBatchFn>(
                rows.as_ptr(),
                1,
                1,
                out_sb.as_mut_ptr(),
                (&sb_box as *const _) as *const c_void,
            );
        }
        assert!(out_sb[0].is_nan());
    }

    #[test]
    fn real_and_multi_trampolines_evaluate_and_guard_panics() {
        let real_box: StatelessBox<RealStatelessFn> = StatelessBox {
            func: |ind: &[f64]| ind[0] * ind[0] + ind[1],
            par_threshold: 2,
        };
        let real_rows = [2.0f64, 3.0, 4.0, -1.0, 0.5, 1.0];
        let mut real_out = [0.0f64; 3];
        unsafe {
            stateless_trampoline::<f64, RealStatelessFn>(
                real_rows.as_ptr(),
                3,
                2,
                real_out.as_mut_ptr(),
                (&real_box as *const _) as *const c_void,
            );
        }
        assert_eq!(real_out, [7.0, 15.0, 1.25]);

        let multi_box: StatelessBox<MultiStatelessFn> = StatelessBox {
            func: |ind: &[f64], out: &mut [f64]| {
                if ind[0] < -10.0 {
                    panic!("boom multi");
                }
                out[0] = ind[0] + ind[1];
                out[1] = ind[0] - ind[1];
            },
            par_threshold: 2,
        };
        let ud_m = (&multi_box as *const _) as *const c_void;
        let mut multi_out = [0.0f64; 6];
        unsafe {
            multi_stateless_trampoline::<f64, MultiStatelessFn>(
                real_rows.as_ptr(),
                3,
                2,
                2,
                multi_out.as_mut_ptr(),
                ud_m,
            );
        }
        assert_eq!(multi_out, [5.0, -1.0, 3.0, 5.0, 1.5, -0.5]);

        // Panic in multi trampoline fills NaN
        let bad_rows = [-99.0f64, 1.0];
        let mut bad_out = [1.0f64; 2];
        unsafe {
            multi_stateless_trampoline::<f64, MultiStatelessFn>(
                bad_rows.as_ptr(),
                1,
                2,
                2,
                bad_out.as_mut_ptr(),
                ud_m,
            );
        }
        assert!(bad_out.iter().all(|v| v.is_nan()));

        // Guard checks on multi_trampoline (n_genes == 0, n_obj == 0, null)
        let mut guard_out = [1.0f64; 4];
        unsafe {
            multi_stateless_trampoline::<f64, MultiStatelessFn>(
                real_rows.as_ptr(),
                2,
                0,
                2,
                guard_out.as_mut_ptr(),
                ud_m,
            );
            assert!(guard_out.iter().all(|v| v.is_nan()));
            multi_stateless_trampoline::<f64, MultiStatelessFn>(
                real_rows.as_ptr(),
                2,
                2,
                0,
                guard_out.as_mut_ptr(),
                ud_m,
            );
        }

        // Stateful and batch multi trampolines
        let msf_box: StatefulBox<f64, MultiStatefulFn> = StatefulBox {
            state: 2.0,
            func: |scale: &f64, ind: &[i64], out: &mut [f64]| {
                out[0] = (ind[0] as f64) * (*scale);
                out[1] = (ind[1] as f64) + (*scale);
            },
            par_threshold: 2,
        };
        let i_rows = [3i64, 4, 5, 6];
        let mut msf_out = [0.0f64; 4];
        unsafe {
            multi_stateful_trampoline::<i64, f64, MultiStatefulFn>(
                i_rows.as_ptr(),
                2,
                2,
                2,
                msf_out.as_mut_ptr(),
                (&msf_box as *const _) as *const c_void,
            );
        }
        assert_eq!(msf_out, [6.0, 6.0, 10.0, 8.0]);

        let mb_fn: MultiBatchFn = |flat: &[f64], ng: usize, no: usize, out: &mut [f64]| {
            for (o_row, x) in out.chunks_exact_mut(no).zip(flat.chunks_exact(ng)) {
                o_row[0] = x[0];
                o_row[1] = x[1];
            }
        };
        let mut mb_out = [0.0f64; 4];
        unsafe {
            multi_stateless_batch_trampoline::<f64, MultiBatchFn>(
                real_rows.as_ptr(),
                2,
                2,
                2,
                mb_out.as_mut_ptr(),
                (&mb_fn as *const _) as *const c_void,
            );
        }
        assert_eq!(mb_out, [2.0, 3.0, 4.0, -1.0]);

        let msb_box: StatefulBox<f64, MultiStatefulBatchFn> = StatefulBox {
            state: 1.0,
            func: |_s: &f64, _flat: &[i64], _ng: usize, _no: usize, _out: &mut [f64]| {
                panic!("boom multi stateful batch")
            },
            par_threshold: 0,
        };
        let mut msb_out = [0.0f64; 2];
        unsafe {
            multi_stateful_batch_trampoline::<i64, f64, MultiStatefulBatchFn>(
                i_rows.as_ptr(),
                1,
                2,
                2,
                msb_out.as_mut_ptr(),
                (&msb_box as *const _) as *const c_void,
            );
        }
        assert!(msb_out.iter().all(|v| v.is_nan()));
    }
}
