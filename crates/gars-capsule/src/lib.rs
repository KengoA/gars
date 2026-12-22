use std::ffi::c_void;

use pyo3::prelude::*;
use pyo3::types::PyCapsule;
use rayon::prelude::*;

pub const CAPSULE_NAME: &std::ffi::CStr = c"gars.batch_scorer";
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

unsafe fn validate_slices<'a>(
    rows: *const i64,
    n_pop: usize,
    n_genes: usize,
    out_scores: *mut f64,
    user_data: *const c_void,
) -> Option<(&'a [i64], &'a mut [f64])> {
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

#[inline]
fn should_parallelize(n_pop: usize, n_genes: usize, par_threshold: usize) -> bool {
    n_pop >= par_threshold
        || (n_pop >= 64 && n_pop.saturating_mul(n_genes) >= par_threshold.saturating_mul(64))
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

unsafe extern "C" fn stateless_batch_trampoline<F>(
    rows: *const i64,
    n_pop: usize,
    n_genes: usize,
    out_scores: *mut f64,
    user_data: *const c_void,
) where
    F: Fn(&[i64], usize, &mut [f64]) + Send + Sync,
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

#[cfg(test)]
mod tests {
    use super::*;

    type StatelessFn = fn(&[i64]) -> f64;
    type StatefulFn = fn(&i64, &[i64]) -> f64;
    type BatchFn = fn(&[i64], usize, &mut [f64]);
    type StatefulBatchFn = fn(&i64, &[i64], usize, &mut [f64]);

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

        // Sequential panic caught -> NaN
        let rows = [-1i64];
        let mut out = [0.0f64];
        unsafe {
            stateless_trampoline::<StatelessFn>(rows.as_ptr(), 1, 1, out.as_mut_ptr(), ud);
        }
        assert!(out[0].is_nan());

        // Parallel panic caught -> NaN
        let rows_par = [1i64, -2i64, 3i64];
        let mut out_par = [0.0f64; 3];
        unsafe {
            stateless_trampoline::<StatelessFn>(rows_par.as_ptr(), 3, 1, out_par.as_mut_ptr(), ud);
        }
        assert!(out_par.iter().all(|v| v.is_nan()));

        // Null / zero n_genes / overflow guards
        let mut out_guard = [1.0f64; 2];
        unsafe {
            stateless_trampoline::<StatelessFn>(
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
            stateless_trampoline::<StatelessFn>(
                rows_par.as_ptr(),
                2,
                usize::MAX,
                out_ovf.as_mut_ptr(),
                ud,
            );
        }
        assert!(out_ovf.iter().all(|v| v.is_nan()));

        // Null out_scores or n_pop == 0 returns cleanly
        unsafe {
            stateless_trampoline::<StatelessFn>(rows_par.as_ptr(), 0, 1, out_ovf.as_mut_ptr(), ud);
            stateless_trampoline::<StatelessFn>(rows_par.as_ptr(), 2, 1, std::ptr::null_mut(), ud);
        }

        // Stateful and batch trampolines catch panics too
        let stateful_box: StatefulBox<i64, StatefulFn> = StatefulBox {
            state: 10i64,
            func: |_s: &i64, _ind: &[i64]| -> f64 { panic!("boom stateful") },
            par_threshold: 4,
        };
        let mut out_sf = [0.0f64];
        unsafe {
            stateful_trampoline::<i64, StatefulFn>(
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
            stateless_batch_trampoline::<BatchFn>(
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
            stateful_batch_trampoline::<i64, StatefulBatchFn>(
                rows.as_ptr(),
                1,
                1,
                out_sb.as_mut_ptr(),
                (&sb_box as *const _) as *const c_void,
            );
        }
        assert!(out_sb[0].is_nan());
    }
}
