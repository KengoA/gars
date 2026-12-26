mod ask_tell;
mod cmaes;
mod constraints;
mod expr;
mod mixed;
mod nsga2;
mod nsga3;
mod real;

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use pyo3::buffer::PyUntypedBuffer;
use pyo3::exceptions::{PyBufferError, PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyList, PySlice, PyTuple};
use rayon::prelude::*;

#[allow(clippy::too_many_arguments)]
unsafe fn fill_2d_buffer(
    view: *mut pyo3::ffi::Py_buffer,
    flags: std::ffi::c_int,
    owner: Bound<'_, PyAny>,
    buf_ptr: *mut c_void,
    byte_len: isize,
    itemsize: isize,
    format: &'static std::ffi::CStr,
    shape: &[isize; 2],
    strides: &[isize; 2],
) -> PyResult<()> {
    use pyo3::ffi;
    if view.is_null() {
        return Err(PyBufferError::new_err("Py_buffer view is null"));
    }
    if (flags & ffi::PyBUF_WRITABLE) == ffi::PyBUF_WRITABLE {
        return Err(PyBufferError::new_err("Population buffer is read-only"));
    }
    if (flags & ffi::PyBUF_F_CONTIGUOUS) == ffi::PyBUF_F_CONTIGUOUS && shape[0] > 1 && shape[1] > 1
    {
        return Err(PyBufferError::new_err(
            "Population buffer is C-contiguous, not Fortran-contiguous",
        ));
    }
    (*view).buf = buf_ptr;
    (*view).obj = owner.into_ptr();
    (*view).len = byte_len;
    (*view).readonly = 1;
    (*view).itemsize = itemsize;
    (*view).format = if (flags & ffi::PyBUF_FORMAT) == ffi::PyBUF_FORMAT {
        format.as_ptr() as *mut std::ffi::c_char
    } else {
        std::ptr::null_mut()
    };
    if (flags & ffi::PyBUF_ND) == ffi::PyBUF_ND {
        (*view).ndim = 2;
        (*view).shape = shape.as_ptr() as *mut isize;
        (*view).strides = if (flags & ffi::PyBUF_STRIDES) == ffi::PyBUF_STRIDES {
            strides.as_ptr() as *mut isize
        } else {
            std::ptr::null_mut()
        };
    } else {
        (*view).ndim = 1;
        (*view).shape = std::ptr::null_mut();
        (*view).strides = std::ptr::null_mut();
    }
    (*view).suboffsets = std::ptr::null_mut();
    (*view).internal = std::ptr::null_mut();
    Ok(())
}

#[pyclass(frozen)]
pub(crate) struct IntPopBatch {
    data: Vec<i64>,
    shape: [isize; 2],
    cleared_shape: [isize; 2],
    strides: [isize; 2],
    cleared: AtomicBool,
}

impl IntPopBatch {
    #[inline]
    fn active_rows(&self) -> usize {
        if self.cleared.load(AtomicOrdering::Relaxed) {
            0
        } else {
            self.shape[0] as usize
        }
    }
}

#[pyclass]
pub(crate) struct IntPopBatchIter {
    batch: Py<IntPopBatch>,
    idx: usize,
}

#[pymethods]
impl IntPopBatchIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyList>>> {
        let b = self.batch.bind(py).get();
        let n_rows = b.active_rows();
        if self.idx >= n_rows {
            return Ok(None);
        }
        let ng = b.shape[1] as usize;
        let row = &b.data[self.idx * ng..(self.idx + 1) * ng];
        self.idx += 1;
        Ok(Some(PyList::new(py, row)?))
    }
}

#[pymethods]
impl IntPopBatch {
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut pyo3::ffi::Py_buffer,
        flags: std::ffi::c_int,
    ) -> PyResult<()> {
        let s = slf.get();
        let is_clr = s.cleared.load(AtomicOrdering::Relaxed);
        let shp = if is_clr { &s.cleared_shape } else { &s.shape };
        let byte_len = if is_clr {
            0
        } else {
            (s.data.len() * std::mem::size_of::<i64>()) as isize
        };
        let ptr = s.data.as_ptr() as *mut c_void;
        let strides = &s.strides;
        fill_2d_buffer(
            view,
            flags,
            slf.clone().into_any(),
            ptr,
            byte_len,
            std::mem::size_of::<i64>() as isize,
            c"q",
            shp,
            strides,
        )
    }

    fn __len__(&self) -> usize {
        self.active_rows()
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        idx: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let n_rows = self.active_rows() as isize;
        let ng = self.shape[1] as usize;
        if let Ok(mut i) = idx.extract::<isize>() {
            if i < 0 {
                i += n_rows;
            }
            if i < 0 || i >= n_rows {
                return Err(PyIndexError::new_err("population index out of range"));
            }
            let r = i as usize;
            return Ok(PyList::new(py, &self.data[r * ng..(r + 1) * ng])?.into_any());
        }
        if let Ok(slice) = idx.cast::<PySlice>() {
            let indices = slice.indices(n_rows)?;
            let mut rows = Vec::with_capacity(indices.slicelength);
            let mut cur = indices.start;
            for _ in 0..indices.slicelength {
                let r = cur as usize;
                rows.push(PyList::new(py, &self.data[r * ng..(r + 1) * ng])?);
                cur += indices.step;
            }
            return Ok(PyList::new(py, rows)?.into_any());
        }
        Err(PyTypeError::new_err(
            "population indices must be integers or slices",
        ))
    }

    fn __iter__(slf: Bound<'_, Self>) -> IntPopBatchIter {
        IntPopBatchIter {
            batch: slf.unbind(),
            idx: 0,
        }
    }

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.tolist(py)?.eq(other)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.tolist(py)?.repr()?.to_str()?.to_owned())
    }

    fn clear(&self) {
        self.cleared.store(true, AtomicOrdering::Relaxed);
    }

    fn tolist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let n_rows = self.active_rows();
        let ng = self.shape[1] as usize;
        let mut rows = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            rows.push(PyList::new(py, &self.data[r * ng..(r + 1) * ng])?);
        }
        PyList::new(py, rows)
    }
}

#[pyclass(frozen)]
pub(crate) struct FloatPopBatch {
    data: Vec<f64>,
    shape: [isize; 2],
    cleared_shape: [isize; 2],
    strides: [isize; 2],
    cleared: AtomicBool,
}

impl FloatPopBatch {
    #[inline]
    fn active_rows(&self) -> usize {
        if self.cleared.load(AtomicOrdering::Relaxed) {
            0
        } else {
            self.shape[0] as usize
        }
    }
}

#[pyclass]
pub(crate) struct FloatPopBatchIter {
    batch: Py<FloatPopBatch>,
    idx: usize,
}

#[pymethods]
impl FloatPopBatchIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyList>>> {
        let b = self.batch.bind(py).get();
        let n_rows = b.active_rows();
        if self.idx >= n_rows {
            return Ok(None);
        }
        let ng = b.shape[1] as usize;
        let row = &b.data[self.idx * ng..(self.idx + 1) * ng];
        self.idx += 1;
        Ok(Some(PyList::new(py, row)?))
    }
}

#[pymethods]
impl FloatPopBatch {
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut pyo3::ffi::Py_buffer,
        flags: std::ffi::c_int,
    ) -> PyResult<()> {
        let s = slf.get();
        let is_clr = s.cleared.load(AtomicOrdering::Relaxed);
        let shp = if is_clr { &s.cleared_shape } else { &s.shape };
        let byte_len = if is_clr {
            0
        } else {
            (s.data.len() * std::mem::size_of::<f64>()) as isize
        };
        let ptr = s.data.as_ptr() as *mut c_void;
        let strides = &s.strides;
        fill_2d_buffer(
            view,
            flags,
            slf.clone().into_any(),
            ptr,
            byte_len,
            std::mem::size_of::<f64>() as isize,
            c"d",
            shp,
            strides,
        )
    }

    fn __len__(&self) -> usize {
        self.active_rows()
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        idx: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let n_rows = self.active_rows() as isize;
        let ng = self.shape[1] as usize;
        if let Ok(mut i) = idx.extract::<isize>() {
            if i < 0 {
                i += n_rows;
            }
            if i < 0 || i >= n_rows {
                return Err(PyIndexError::new_err("population index out of range"));
            }
            let r = i as usize;
            return Ok(PyList::new(py, &self.data[r * ng..(r + 1) * ng])?.into_any());
        }
        if let Ok(slice) = idx.cast::<PySlice>() {
            let indices = slice.indices(n_rows)?;
            let mut rows = Vec::with_capacity(indices.slicelength);
            let mut cur = indices.start;
            for _ in 0..indices.slicelength {
                let r = cur as usize;
                rows.push(PyList::new(py, &self.data[r * ng..(r + 1) * ng])?);
                cur += indices.step;
            }
            return Ok(PyList::new(py, rows)?.into_any());
        }
        Err(PyTypeError::new_err(
            "population indices must be integers or slices",
        ))
    }

    fn __iter__(slf: Bound<'_, Self>) -> FloatPopBatchIter {
        FloatPopBatchIter {
            batch: slf.unbind(),
            idx: 0,
        }
    }

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.tolist(py)?.eq(other)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.tolist(py)?.repr()?.to_str()?.to_owned())
    }

    fn clear(&self) {
        self.cleared.store(true, AtomicOrdering::Relaxed);
    }

    fn tolist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let n_rows = self.active_rows();
        let ng = self.shape[1] as usize;
        let mut rows = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            rows.push(PyList::new(py, &self.data[r * ng..(r + 1) * ng])?);
        }
        PyList::new(py, rows)
    }
}

pub(crate) fn flat_i64_to_py_batch(
    py: Python<'_>,
    pop: &[i64],
    n_genes: usize,
) -> PyResult<Py<IntPopBatch>> {
    let n_pop = pop.len() / n_genes;
    let item = std::mem::size_of::<i64>() as isize;
    Py::new(
        py,
        IntPopBatch {
            data: pop.to_vec(),
            shape: [n_pop as isize, n_genes as isize],
            cleared_shape: [0, n_genes as isize],
            strides: [(n_genes as isize) * item, item],
            cleared: AtomicBool::new(false),
        },
    )
}

pub(crate) fn flat_f64_to_py_batch(
    py: Python<'_>,
    pop: &[f64],
    n_genes: usize,
) -> PyResult<Py<FloatPopBatch>> {
    let n_pop = pop.len() / n_genes;
    let item = std::mem::size_of::<f64>() as isize;
    Py::new(
        py,
        FloatPopBatch {
            data: pop.to_vec(),
            shape: [n_pop as isize, n_genes as isize],
            cleared_shape: [0, n_genes as isize],
            strides: [(n_genes as isize) * item, item],
            cleared: AtomicBool::new(false),
        },
    )
}

fn buffer_to_f64_vec(py: Python<'_>, buf: &PyUntypedBuffer) -> Option<PyResult<Vec<f64>>> {
    if let Ok(b) = buf.as_typed::<f64>() {
        return Some(b.to_vec(py));
    }
    if let Ok(b) = buf.as_typed::<i64>() {
        return Some(
            b.to_vec(py)
                .map(|v| v.into_iter().map(|x| x as f64).collect()),
        );
    }
    if let Ok(b) = buf.as_typed::<f32>() {
        return Some(
            b.to_vec(py)
                .map(|v| v.into_iter().map(|x| x as f64).collect()),
        );
    }
    if let Ok(b) = buf.as_typed::<i32>() {
        return Some(
            b.to_vec(py)
                .map(|v| v.into_iter().map(|x| x as f64).collect()),
        );
    }
    None
}

pub(crate) fn extract_f64_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(list) = obj.cast::<PyList>() {
        let mut out = Vec::with_capacity(list.len());
        for item in list.iter() {
            out.push(item.extract::<f64>()?);
        }
        return Ok(out);
    }
    if !obj.is_instance_of::<PyTuple>() {
        if let Ok(buf) = PyUntypedBuffer::get(obj) {
            if let Some(res) = buffer_to_f64_vec(obj.py(), &buf) {
                if buf.dimensions() != 1 {
                    return Err(PyTypeError::new_err(format!(
                        "Expected 1D numeric array, got {}D",
                        buf.dimensions()
                    )));
                }
                return res;
            }
        }
    }
    obj.extract::<Vec<f64>>()
}

pub(crate) fn extract_f64_matrix(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    if let Ok(list) = obj.cast::<PyList>() {
        let mut out = Vec::with_capacity(list.len());
        for row in list.iter() {
            out.push(extract_f64_vec(&row)?);
        }
        return Ok(out);
    }
    if !obj.is_instance_of::<PyTuple>() {
        if let Ok(buf) = PyUntypedBuffer::get(obj) {
            if let Some(res) = buffer_to_f64_vec(obj.py(), &buf) {
                if buf.dimensions() != 2 {
                    return Err(PyTypeError::new_err(format!(
                        "Expected 2D numeric array, got {}D",
                        buf.dimensions()
                    )));
                }
                let shape = buf.shape();
                let (n_rows, n_cols) = (shape[0], shape[1]);
                let flat = res?;
                if n_cols == 0 {
                    return Ok(vec![Vec::new(); n_rows]);
                }
                return Ok(flat.chunks_exact(n_cols).map(|c| c.to_vec()).collect());
            }
        }
    }
    obj.extract::<Vec<Vec<f64>>>()
}

pub(crate) fn extract_f64_2d_flat(
    obj: &Bound<'_, PyAny>,
) -> Option<PyResult<(Vec<f64>, usize, usize)>> {
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        return None;
    }
    let buf = PyUntypedBuffer::get(obj).ok()?;
    let res = buffer_to_f64_vec(obj.py(), &buf)?;
    if buf.dimensions() != 2 {
        return Some(Err(PyTypeError::new_err(format!(
            "Expected 2D numeric array, got {}D",
            buf.dimensions()
        ))));
    }
    let shape = buf.shape();
    let (n_rows, n_cols) = (shape[0], shape[1]);
    Some(res.map(|flat| (flat, n_rows, n_cols)))
}

#[derive(Clone, Copy, Default)]
pub(crate) struct BitSet256([u64; 4]);

impl BitSet256 {
    #[inline]
    fn set(&mut self, bit: usize) {
        self.0[bit >> 6] |= 1u64 << (bit & 63);
    }

    #[inline]
    fn has(&self, bit: usize) -> bool {
        (self.0[bit >> 6] >> (bit & 63)) & 1 != 0
    }
}

pub(crate) struct SlotDomain {
    min_val: i64,
    fast_masks: Option<Vec<BitSet256>>,
    sorted_slots: Vec<Vec<i64>>,
}

impl SlotDomain {
    pub(crate) fn new(slots: &[Vec<i64>]) -> Self {
        let mut min_v = i64::MAX;
        let mut max_v = i64::MIN;
        let mut has_any = false;
        let mut sorted_slots = Vec::with_capacity(slots.len());
        for s in slots {
            let mut ss = s.clone();
            ss.sort_unstable();
            ss.dedup();
            if let (Some(&lo), Some(&hi)) = (ss.first(), ss.last()) {
                min_v = min_v.min(lo);
                max_v = max_v.max(hi);
                has_any = true;
            }
            sorted_slots.push(ss);
        }
        let fast_masks = if has_any && (max_v as i128) - (min_v as i128) < 256 {
            let mut masks = Vec::with_capacity(slots.len());
            for ss in &sorted_slots {
                let mut m = BitSet256::default();
                for &v in ss {
                    m.set(((v as i128) - (min_v as i128)) as usize);
                }
                masks.push(m);
            }
            Some(masks)
        } else {
            None
        };
        Self {
            min_val: if has_any { min_v } else { 0 },
            fast_masks,
            sorted_slots,
        }
    }

    #[inline]
    fn slot_contains(&self, pos: usize, val: i64) -> bool {
        if let Some(masks) = &self.fast_masks {
            let diff = (val as i128) - (self.min_val as i128);
            if (0..256).contains(&diff) {
                return masks[pos].has(diff as usize);
            }
            return false;
        }
        self.sorted_slots[pos].binary_search(&val).is_ok()
    }
}

const CAPSULE_NAME: &[u8] = b"gars.batch_scorer\0";

type BatchScorerFn = unsafe extern "C" fn(
    rows: *const i64,
    n_pop: usize,
    n_genes: usize,
    out_scores: *mut f64,
    user_data: *const c_void,
);

#[repr(C)]
struct RawCapsuleScorer {
    func: Option<BatchScorerFn>,
    user_data: usize,
}

enum OwnedScorer {
    Capsule {
        func: BatchScorerFn,
        user_data: usize,
        _keepalive: Py<PyAny>,
    },
    Expr {
        expr: expr::CompiledExpr,
        par_threshold: usize,
    },
    Batch(Py<PyAny>),
    Single(Py<PyAny>),
}

impl OwnedScorer {
    fn from_py(
        slots: &[Vec<i64>],
        parallel_threshold: usize,
        fitness_capsule: Option<Bound<'_, PyAny>>,
        fitness_expr: Option<Bound<'_, PyAny>>,
        fitness_batch: Option<Bound<'_, PyAny>>,
        fitness_fn: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if let Some(cap_obj) = fitness_capsule {
            let cap = cap_obj.cast::<PyCapsule>()?;
            let ptr = cap
                .pointer_checked(Some(unsafe {
                    std::ffi::CStr::from_bytes_with_nul_unchecked(CAPSULE_NAME)
                }))?
                .as_ptr() as *const RawCapsuleScorer;
            let cs = unsafe { &*ptr };
            let Some(func) = cs.func else {
                return Err(PyValueError::new_err("CapsuleScorer.func cannot be null"));
            };
            Ok(Self::Capsule {
                func,
                user_data: cs.user_data,
                _keepalive: cap_obj.unbind(),
            })
        } else if let Some(expr_obj) = fitness_expr {
            Ok(Self::Expr {
                expr: expr::CompiledExpr::from_py(&expr_obj, slots)?,
                par_threshold: parallel_threshold,
            })
        } else if let Some(batch_cb) = fitness_batch {
            Ok(Self::Batch(batch_cb.unbind()))
        } else if let Some(single_cb) = fitness_fn {
            Ok(Self::Single(single_cb.unbind()))
        } else {
            Err(PyValueError::new_err(
                "Provide one of fitness_capsule, fitness_expr, fitness_batch, or fitness",
            ))
        }
    }

    fn evaluate(&self, py: Python<'_>, pop: &[i64], n_genes: usize) -> PyResult<Vec<f64>> {
        if pop.is_empty() || n_genes == 0 {
            return Ok(vec![]);
        }
        let n_pop = pop.len() / n_genes;
        let scores = match self {
            Self::Capsule {
                func, user_data, ..
            } => {
                let mut out = vec![0.0f64; n_pop];
                let ptr = pop.as_ptr();
                let out_ptr = out.as_mut_ptr();
                let ud = *user_data as *const c_void;
                let f = *func;
                unsafe {
                    f(ptr, n_pop, n_genes, out_ptr, ud);
                }
                out
            }
            Self::Expr {
                expr,
                par_threshold,
            } => {
                let mut out = vec![0.0f64; n_pop];
                if expr.should_parallelize(n_pop, n_genes, *par_threshold) {
                    out.par_chunks_mut(64)
                        .zip(pop.par_chunks(64 * n_genes))
                        .for_each(|(out_chunk, pop_chunk)| {
                            expr.eval_slice_i64(pop_chunk, n_genes, out_chunk);
                        });
                } else {
                    expr.eval_slice_i64(pop, n_genes, &mut out);
                }
                out
            }
            Self::Batch(cb) => {
                let py_pop = flat_i64_to_py_batch(py, pop, n_genes)?;
                let res = cb.bind(py).call1((py_pop,))?;
                let scores = extract_f64_vec(&res)?;
                if scores.len() != n_pop {
                    return Err(PyValueError::new_err(format!(
                        "fitness_batch returned {} scores, expected {}",
                        scores.len(),
                        n_pop
                    )));
                }
                scores
            }
            Self::Single(cb) => {
                let bound = cb.bind(py);
                let mut scores = Vec::with_capacity(n_pop);
                for chunk in pop.chunks_exact(n_genes) {
                    let s = bound.call1((PyList::new(py, chunk)?,))?.extract::<f64>()?;
                    scores.push(s);
                }
                scores
            }
        };

        Ok(scores)
    }
}

pub(crate) fn has_duplicates(slice: &[i64]) -> bool {
    for (i, &v) in slice.iter().enumerate() {
        if slice[..i].contains(&v) {
            return true;
        }
    }
    false
}

pub(crate) fn make_rng(seed: Option<u64>) -> fastrand::Rng {
    match seed {
        Some(s) => fastrand::Rng::with_seed(s),
        None => fastrand::Rng::new(),
    }
}

#[inline]
pub(crate) fn indexed_rng(base_seed: u64, idx: usize) -> fastrand::Rng {
    let mut z = base_seed.wrapping_add(
        (idx as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9E3779B97F4A7C15),
    );
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    fastrand::Rng::with_seed(z ^ (z >> 31))
}

pub(crate) fn validate_discrete_row(
    row: &[i64],
    slots: &[Vec<i64>],
    unique: bool,
    ctx: &str,
) -> PyResult<()> {
    let n_genes = slots.len();
    if row.len() != n_genes {
        return Err(PyValueError::new_err(format!(
            "{ctx} has length {}, expected {n_genes}",
            row.len()
        )));
    }
    for (j, &val) in row.iter().enumerate() {
        if !slots[j].contains(&val) {
            return Err(PyValueError::new_err(format!(
                "{ctx} value {val} at index {j} is not in slots[{j}]"
            )));
        }
    }
    if unique {
        for (i, &val) in row.iter().enumerate() {
            if row[..i].contains(&val) {
                return Err(PyValueError::new_err(format!(
                    "{ctx} contains duplicate gene {val} with unique=True"
                )));
            }
        }
    }
    Ok(())
}

fn fill_random_individual(
    rng: &mut fastrand::Rng,
    slots: &[Vec<i64>],
    domain: Option<&SlotDomain>,
    unique: bool,
    slot: &mut [i64],
) -> bool {
    if !unique {
        for (j, cands) in slots.iter().enumerate() {
            slot[j] = cands[rng.usize(..cands.len())];
        }
        return true;
    }

    if let Some(masks_dom) = domain.filter(|d| d.fast_masks.is_some()) {
        let min_v = masks_dom.min_val;
        let mut avail = Vec::new();
        for _ in 0..256 {
            let mut used = BitSet256::default();
            let mut ok = true;
            for (j, cands) in slots.iter().enumerate() {
                let mut picked = cands[rng.usize(..cands.len())];
                let mut bit = ((picked as i128) - (min_v as i128)) as usize;
                if used.has(bit) {
                    avail.clear();
                    for &v in cands {
                        let b = ((v as i128) - (min_v as i128)) as usize;
                        if !used.has(b) {
                            avail.push((v, b));
                        }
                    }
                    if avail.is_empty() {
                        ok = false;
                        break;
                    }
                    let choice = avail[rng.usize(..avail.len())];
                    picked = choice.0;
                    bit = choice.1;
                }
                slot[j] = picked;
                used.set(bit);
            }
            if ok {
                return true;
            }
        }
        return false;
    }

    let mut avail = Vec::new();
    for _ in 0..256 {
        let mut ok = true;
        for (j, cands) in slots.iter().enumerate() {
            let mut picked = cands[rng.usize(..cands.len())];
            if slot[..j].contains(&picked) {
                avail.clear();
                for &v in cands {
                    if !slot[..j].contains(&v) {
                        avail.push(v);
                    }
                }
                if avail.is_empty() {
                    ok = false;
                    break;
                }
                picked = avail[rng.usize(..avail.len())];
            }
            slot[j] = picked;
        }
        if ok {
            return true;
        }
    }
    false
}

pub(crate) fn create_random_pop(
    rng: &mut fastrand::Rng,
    slots: &[Vec<i64>],
    domain: Option<&SlotDomain>,
    n_pop: usize,
    unique: bool,
    par_threshold: usize,
) -> PyResult<Vec<i64>> {
    let n_genes = slots.len();
    let mut pop = vec![0i64; n_pop * n_genes];
    let ok = if n_pop >= par_threshold {
        let base_seed = rng.u64(..);
        pop.par_chunks_exact_mut(n_genes)
            .enumerate()
            .map(|(i, slot)| {
                let mut trng = indexed_rng(base_seed, i);
                fill_random_individual(&mut trng, slots, domain, unique, slot)
            })
            .all(|x| x)
    } else {
        pop.chunks_exact_mut(n_genes)
            .all(|slot| fill_random_individual(rng, slots, domain, unique, slot))
    };
    if !ok {
        return Err(PyValueError::new_err(
            "Cannot satisfy unique=True constraint for the given slots",
        ));
    }
    Ok(pop)
}

pub(crate) fn select_parent(
    rng: &mut fastrand::Rng,
    scores: &[f64],
    cvs: Option<&[f64]>,
    elite_indices: &[usize],
    selection: &str,
    tournament_k: usize,
) -> usize {
    if selection == "tournament" {
        let k = tournament_k.max(1).min(scores.len());
        let mut best = rng.usize(..scores.len());
        for _ in 1..k {
            let cand = rng.usize(..scores.len());
            if constraints::is_better(scores, cvs, cand, best) {
                best = cand;
            }
        }
        best
    } else {
        elite_indices[rng.usize(..elite_indices.len())]
    }
}

pub(crate) fn order_crossover(
    rng: &mut fastrand::Rng,
    p1: &[i64],
    p2: &[i64],
    slots: &[Vec<i64>],
    domain: &SlotDomain,
    child: &mut [i64],
) {
    let n = p1.len();
    if n <= 1 {
        child.copy_from_slice(p1);
        return;
    }
    let mut a = rng.usize(..n);
    let mut b = rng.usize(..n);
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    child[a..=b].copy_from_slice(&p1[a..=b]);

    if let Some(masks) = &domain.fast_masks {
        let min_v = domain.min_val;
        let mut used = BitSet256::default();
        for &v in &child[a..=b] {
            used.set(((v as i128) - (min_v as i128)) as usize);
        }
        let mut p2_idx = (b + 1) % n;
        for offset in 1..=(n - (b - a + 1)) {
            let pos = (b + offset) % n;
            let slot_mask = &masks[pos];
            let mut chosen = None;
            for _ in 0..n {
                let cand = p2[p2_idx];
                p2_idx = (p2_idx + 1) % n;
                let bit = ((cand as i128) - (min_v as i128)) as usize;
                if !used.has(bit) && slot_mask.has(bit) {
                    chosen = Some((cand, bit));
                    break;
                }
            }
            if let Some((val, bit)) = chosen {
                child[pos] = val;
                used.set(bit);
            } else if let Some(&val) = slots[pos]
                .iter()
                .find(|&&v| !used.has(((v as i128) - (min_v as i128)) as usize))
            {
                child[pos] = val;
                used.set(((val as i128) - (min_v as i128)) as usize);
            } else {
                child.copy_from_slice(p1);
                return;
            }
        }
        return;
    }

    let mut p2_idx = (b + 1) % n;
    for offset in 1..=(n - (b - a + 1)) {
        let pos = (b + offset) % n;
        let mut chosen = None;
        for _ in 0..n {
            let cand = p2[p2_idx];
            p2_idx = (p2_idx + 1) % n;
            let in_slice = child[a..=b].contains(&cand)
                || (1..offset).any(|prev| child[(b + prev) % n] == cand);
            if !in_slice && domain.slot_contains(pos, cand) {
                chosen = Some(cand);
                break;
            }
        }
        child[pos] = chosen.unwrap_or_else(|| {
            slots[pos]
                .iter()
                .copied()
                .find(|v| {
                    !child[a..=b].contains(v)
                        && !(1..offset).any(|prev| child[(b + prev) % n] == *v)
                })
                .unwrap_or(p1[pos])
        });
    }
    if has_duplicates(child) {
        child.copy_from_slice(p1);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn crossover_discrete_pair(
    rng: &mut fastrand::Rng,
    p1: &[i64],
    p2: &[i64],
    slots: &[Vec<i64>],
    domain: &SlotDomain,
    unique: bool,
    crossover: &str,
    child: &mut [i64],
    out: &mut Vec<i64>,
) {
    let n_genes = p1.len();
    if unique {
        order_crossover(rng, p1, p2, slots, domain, child);
        out.extend_from_slice(child);
    } else if crossover == "one_point" && n_genes > 1 {
        let split = rng.usize(1..n_genes);
        out.extend_from_slice(&p1[..split]);
        out.extend_from_slice(&p2[split..]);
    } else if crossover == "two_point" && n_genes > 2 {
        let mut a = rng.usize(0..n_genes);
        let mut b = rng.usize(0..n_genes);
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        out.extend_from_slice(&p1[..a]);
        out.extend_from_slice(&p2[a..=b]);
        out.extend_from_slice(&p1[b + 1..]);
    } else {
        for j in 0..n_genes {
            out.push(if rng.bool() { p1[j] } else { p2[j] });
        }
    }
}

pub(crate) fn seed_discrete_pop(
    rng: &mut fastrand::Rng,
    slots: &[Vec<i64>],
    domain: &SlotDomain,
    n_pop: usize,
    unique: bool,
    par_threshold: usize,
    initial_population: Option<Vec<Vec<i64>>>,
) -> PyResult<Vec<i64>> {
    let Some(init) = initial_population else {
        return create_random_pop(rng, slots, Some(domain), n_pop, unique, par_threshold);
    };
    let n_genes = slots.len();
    let mut pop = Vec::with_capacity(init.len().max(n_pop) * n_genes);
    for (idx, row) in init.iter().enumerate() {
        validate_discrete_row(row, slots, unique, &format!("initial_population[{idx}]"))?;
        pop.extend_from_slice(row);
    }
    if init.len() < n_pop {
        let extra = create_random_pop(
            rng,
            slots,
            Some(domain),
            n_pop - init.len(),
            unique,
            par_threshold,
        )?;
        pop.extend_from_slice(&extra);
    }
    Ok(pop)
}

pub(crate) fn dedup_flat_slice<T: Copy, K: Eq + std::hash::Hash, F: Fn(&[T]) -> K>(
    pop: &mut Vec<T>,
    n_genes: usize,
    key_fn: F,
) {
    if n_genes == 0 || pop.is_empty() {
        return;
    }
    let mut seen = std::collections::HashSet::with_capacity(pop.len() / n_genes);
    let mut out = Vec::with_capacity(pop.len());
    for chunk in pop.chunks_exact(n_genes) {
        if seen.insert(key_fn(chunk)) {
            out.extend_from_slice(chunk);
        }
    }
    *pop = out;
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum StopReason {
    None,
    RoundPatience,
    Global,
}

pub(crate) struct EarlyStopper {
    patience: Option<usize>,
    tol: f64,
    target_score: Option<f64>,
    max_time: Option<f64>,
    max_evals: Option<usize>,
    start_time: std::time::Instant,
    best: Option<f64>,
    stale: usize,
}

impl EarlyStopper {
    pub(crate) fn new(
        patience: Option<usize>,
        tol: f64,
        target_score: Option<f64>,
        max_time: Option<f64>,
        max_evals: Option<usize>,
    ) -> Self {
        Self {
            patience,
            tol,
            target_score,
            max_time,
            max_evals,
            start_time: std::time::Instant::now(),
            best: None,
            stale: 0,
        }
    }

    pub(crate) fn reset_patience(&mut self) {
        self.best = None;
        self.stale = 0;
    }

    pub(crate) fn budget_exhausted(&self, evals: usize) -> bool {
        if let Some(limit) = self.max_evals {
            if evals >= limit {
                return true;
            }
        }
        if let Some(limit) = self.max_time {
            if self.start_time.elapsed().as_secs_f64() >= limit {
                return true;
            }
        }
        false
    }

    pub(crate) fn check(&mut self, current_best: Option<f64>, evals: usize) -> StopReason {
        if self.budget_exhausted(evals) {
            return StopReason::Global;
        }
        let Some(score) = current_best.filter(|s| !s.is_nan()) else {
            return StopReason::None;
        };
        if let Some(target) = self.target_score {
            if score >= target {
                return StopReason::Global;
            }
        }
        if let Some(patience) = self.patience {
            match self.best {
                None => {
                    self.best = Some(score);
                    self.stale = 0;
                }
                Some(prev) => {
                    if score > prev + self.tol {
                        self.best = Some(score);
                        self.stale = 0;
                    } else {
                        self.stale += 1;
                        if self.stale >= patience {
                            return StopReason::RoundPatience;
                        }
                    }
                }
            }
        }
        StopReason::None
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn breed_pop(
    rng: &mut fastrand::Rng,
    pop: &[i64],
    scores: &[f64],
    cvs: Option<&[f64]>,
    slots: &[Vec<i64>],
    domain: &SlotDomain,
    n_breed: usize,
    unique: bool,
    crossover: &str,
    selection: &str,
    tournament_k: usize,
) -> (Vec<i64>, Vec<f64>, Vec<f64>) {
    let n_genes = slots.len();
    let n = scores.len();
    if n == 0 {
        return (vec![], vec![], vec![]);
    }
    let n_elites = n.min((n_breed / 4).max(2));
    let mut order: Vec<usize> = (0..n).collect();
    order.select_nth_unstable_by(n_elites - 1, |&a, &b| {
        constraints::cmp_desc(scores, cvs, a, b)
    });
    let elite_indices = &order[..n_elites];

    let mut out = Vec::with_capacity((n_elites + n_breed) * n_genes);
    let mut elite_scores = Vec::with_capacity(n_elites + n_breed);
    let mut elite_cvs = Vec::with_capacity(if cvs.is_some() { n_elites + n_breed } else { 0 });
    for &idx in elite_indices {
        out.extend_from_slice(&pop[idx * n_genes..(idx + 1) * n_genes]);
        elite_scores.push(scores[idx]);
        if let Some(c) = cvs {
            elite_cvs.push(c[idx]);
        }
    }

    let mut child = vec![0i64; n_genes];
    for _ in 0..n_breed {
        let i1 = select_parent(rng, scores, cvs, elite_indices, selection, tournament_k);
        let i2 = select_parent(rng, scores, cvs, elite_indices, selection, tournament_k);
        let p1 = &pop[i1 * n_genes..(i1 + 1) * n_genes];
        let p2 = &pop[i2 * n_genes..(i2 + 1) * n_genes];

        crossover_discrete_pair(
            rng, p1, p2, slots, domain, unique, crossover, &mut child, &mut out,
        );
    }
    (out, elite_scores, elite_cvs)
}

pub(crate) fn mutate_unique_gene(
    rng: &mut fastrand::Rng,
    buf: &mut [i64],
    slots: &[Vec<i64>],
    domain: &SlotDomain,
    pos: usize,
) {
    let n_genes = slots.len();
    let cands = &slots[pos];
    if n_genes >= 2 && (cands.len() <= n_genes || rng.bool()) {
        let other = (pos + 1 + rng.usize(..(n_genes - 1))) % n_genes;
        if buf[pos] != buf[other]
            && domain.slot_contains(pos, buf[other])
            && domain.slot_contains(other, buf[pos])
        {
            buf.swap(pos, other);
            return;
        }
    }
    if let Some(_masks) = &domain.fast_masks {
        let min_v = domain.min_val;
        let mut used = BitSet256::default();
        for &g in buf.iter() {
            used.set(((g as i128) - (min_v as i128)) as usize);
        }
        let start = rng.usize(..cands.len());
        for k in 0..cands.len() {
            let v = cands[(start + k) % cands.len()];
            if !used.has(((v as i128) - (min_v as i128)) as usize) {
                buf[pos] = v;
                return;
            }
        }
    } else {
        let start = rng.usize(..cands.len());
        for k in 0..cands.len() {
            let v = cands[(start + k) % cands.len()];
            if !buf.contains(&v) {
                buf[pos] = v;
                return;
            }
        }
    }
    if n_genes >= 2 {
        let start_off = rng.usize(..(n_genes - 1));
        for k in 0..(n_genes - 1) {
            let other = (pos + 1 + (start_off + k) % (n_genes - 1)) % n_genes;
            if buf[pos] != buf[other]
                && domain.slot_contains(pos, buf[other])
                && domain.slot_contains(other, buf[pos])
            {
                buf.swap(pos, other);
                return;
            }
        }
    }
}

pub(crate) fn mutate_pop(
    rng: &mut fastrand::Rng,
    pop: &mut Vec<i64>,
    slots: &[Vec<i64>],
    domain: &SlotDomain,
    n_mutate: usize,
    max_swaps: usize,
    unique: bool,
) {
    let n_genes = slots.len();
    let n_pop = pop.len() / n_genes;
    if n_mutate == 0 || n_pop == 0 || n_genes == 0 {
        return;
    }
    let mut buf = vec![0i64; n_genes];
    for i in 0..n_mutate {
        let src = rng.usize(..n_pop);
        let start = src * n_genes;
        buf.copy_from_slice(&pop[start..start + n_genes]);

        let n_swaps = if max_swaps >= 2 && i % 2 == 1 && n_genes >= 2 {
            2
        } else {
            1
        };
        for _ in 0..n_swaps {
            let pos = rng.usize(..n_genes);
            if unique {
                mutate_unique_gene(rng, &mut buf, slots, domain, pos);
            } else {
                let cands = &slots[pos];
                buf[pos] = cands[rng.usize(..cands.len())];
            }
        }
        pop.extend_from_slice(&buf);
    }
}

pub(crate) fn repair_discrete_pop(
    py: Python<'_>,
    repair: Option<&Py<PyAny>>,
    pop: &mut [i64],
    slots: &[Vec<i64>],
    unique: bool,
) -> PyResult<()> {
    let Some(cb) = repair else {
        return Ok(());
    };
    let n_genes = slots.len();
    let bound = cb.bind(py);
    for chunk in pop.chunks_exact_mut(n_genes) {
        let repaired = bound.call1((chunk.to_vec(),))?.extract::<Vec<i64>>()?;
        if repaired.len() != n_genes {
            return Err(PyValueError::new_err(format!(
                "repair returned length {}, expected {n_genes}",
                repaired.len()
            )));
        }
        validate_discrete_row(&repaired, slots, unique, "repair")?;
        chunk.copy_from_slice(&repaired);
    }
    Ok(())
}

pub(crate) fn repair_real_pop(
    py: Python<'_>,
    repair: Option<&Py<PyAny>>,
    pop: &mut [f64],
    bounds: &[(f64, f64)],
) -> PyResult<()> {
    let Some(cb) = repair else {
        return Ok(());
    };
    let n_genes = bounds.len();
    let bound = cb.bind(py);
    for chunk in pop.chunks_exact_mut(n_genes) {
        let repaired = bound.call1((chunk.to_vec(),))?.extract::<Vec<f64>>()?;
        if repaired.len() != n_genes {
            return Err(PyValueError::new_err(format!(
                "repair returned length {}, expected {n_genes}",
                repaired.len()
            )));
        }
        for (dst, (&val, &(lo, hi))) in chunk.iter_mut().zip(repaired.iter().zip(bounds.iter())) {
            if !val.is_finite() {
                return Err(PyValueError::new_err("repair returned non-finite value"));
            }
            *dst = val.clamp(lo, hi);
        }
    }
    Ok(())
}

#[pyclass]
pub struct GASession {
    slots: Vec<Vec<i64>>,
    domain: SlotDomain,
    n_genes: usize,
    n_pop: usize,
    n_breed: usize,
    n_mutate: usize,
    unique: bool,
    crossover: String,
    selection: String,
    tournament_k: usize,
    max_swaps: usize,
    parallel_threshold: usize,
    minimize: bool,
    eliminate_duplicates: bool,
    rng: fastrand::Rng,
    scorer: OwnedScorer,
    constraint_scorer: Option<constraints::ConstraintScorer>,
    repair: Option<Py<PyAny>>,
    pop: Vec<i64>,
    scores: Vec<f64>,
    cvs: Vec<f64>,
    has_external_cvs: bool,
    eval_count: usize,
}

impl GASession {
    #[allow(clippy::too_many_arguments)]
    fn build(
        slots: Vec<Vec<i64>>,
        n_pop: usize,
        n_breed: usize,
        n_mutate: usize,
        unique: bool,
        crossover: String,
        selection: String,
        tournament_k: usize,
        max_swaps: usize,
        seed: Option<u64>,
        parallel_threshold: usize,
        minimize: bool,
        eliminate_duplicates: bool,
        fitness_capsule: Option<Bound<'_, PyAny>>,
        fitness_expr: Option<Bound<'_, PyAny>>,
        fitness_batch: Option<Bound<'_, PyAny>>,
        fitness_fn: Option<Bound<'_, PyAny>>,
        constraints_expr: Option<Vec<Bound<'_, PyAny>>>,
        constraints_batch: Option<Bound<'_, PyAny>>,
        constraints_fn: Option<Bound<'_, PyAny>>,
        eq_constraints_expr: Option<Vec<Bound<'_, PyAny>>>,
        eq_constraints_batch: Option<Bound<'_, PyAny>>,
        eq_constraints_fn: Option<Bound<'_, PyAny>>,
        eq_tol: f64,
        repair: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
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
        let scorer = OwnedScorer::from_py(
            &slots,
            parallel_threshold,
            fitness_capsule,
            fitness_expr,
            fitness_batch,
            fitness_fn,
        )?;
        let constraint_scorer = constraints::ConstraintScorer::from_py_discrete(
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
        let domain = SlotDomain::new(&slots);
        let n_genes = slots.len();
        Ok(Self {
            slots,
            domain,
            n_genes,
            n_pop,
            n_breed,
            n_mutate,
            unique,
            crossover,
            selection,
            tournament_k,
            max_swaps,
            parallel_threshold,
            minimize,
            eliminate_duplicates,
            rng: make_rng(seed),
            scorer,
            constraint_scorer,
            repair: repair.map(|r| r.unbind()),
            pop: vec![],
            scores: vec![],
            cvs: vec![],
            has_external_cvs: false,
            eval_count: 0,
        })
    }
}

#[pymethods]
impl GASession {
    #[new]
    #[pyo3(signature = (
        slots,
        n_pop=1000,
        n_breed=100,
        n_mutate=100,
        unique=false,
        crossover="uniform".to_string(),
        selection="elitism".to_string(),
        tournament_k=3,
        max_swaps=2,
        seed=None,
        parallel_threshold=4096,
        fitness_capsule=None,
        fitness_expr=None,
        fitness_batch=None,
        fitness_fn=None,
        init_pop=true,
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
        eliminate_duplicates=false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        py: Python<'_>,
        slots: Vec<Vec<i64>>,
        n_pop: usize,
        n_breed: usize,
        n_mutate: usize,
        unique: bool,
        crossover: String,
        selection: String,
        tournament_k: usize,
        max_swaps: usize,
        seed: Option<u64>,
        parallel_threshold: usize,
        fitness_capsule: Option<Bound<'_, PyAny>>,
        fitness_expr: Option<Bound<'_, PyAny>>,
        fitness_batch: Option<Bound<'_, PyAny>>,
        fitness_fn: Option<Bound<'_, PyAny>>,
        init_pop: bool,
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
        eliminate_duplicates: bool,
    ) -> PyResult<Self> {
        let mut session = Self::build(
            slots,
            n_pop,
            n_breed,
            n_mutate,
            unique,
            crossover,
            selection,
            tournament_k,
            max_swaps,
            seed,
            parallel_threshold,
            minimize,
            eliminate_duplicates,
            fitness_capsule,
            fitness_expr,
            fitness_batch,
            fitness_fn,
            constraints_expr,
            constraints_batch,
            constraints_fn,
            eq_constraints_expr,
            eq_constraints_batch,
            eq_constraints_fn,
            eq_tol,
            repair,
        )?;
        if let Some(init) = initial_population {
            session.pop = seed_discrete_pop(
                &mut session.rng,
                &session.slots,
                &session.domain,
                session.n_pop,
                session.unique,
                session.parallel_threshold,
                Some(init),
            )?;
            repair_discrete_pop(
                py,
                session.repair.as_ref(),
                &mut session.pop,
                &session.slots,
                session.unique,
            )?;
            session.evaluate(py)?;
        } else if init_pop {
            session.create_random_pop(py)?;
        }
        Ok(session)
    }

    pub(crate) fn create_random_pop(&mut self, py: Python<'_>) -> PyResult<()> {
        self.pop = create_random_pop(
            &mut self.rng,
            &self.slots,
            Some(&self.domain),
            self.n_pop,
            self.unique,
            self.parallel_threshold,
        )?;
        repair_discrete_pop(
            py,
            self.repair.as_ref(),
            &mut self.pop,
            &self.slots,
            self.unique,
        )?;
        self.evaluate(py)
    }

    fn evaluate(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.eliminate_duplicates {
            dedup_flat_slice(&mut self.pop, self.n_genes, |c| c.to_vec());
        }
        let mut scores = self.scorer.evaluate(py, &self.pop, self.n_genes)?;
        self.eval_count += self.pop.len() / self.n_genes;
        if self.minimize {
            for s in &mut scores {
                *s = -*s;
            }
        }
        self.scores = scores;
        self.has_external_cvs = false;
        self.cvs = match &self.constraint_scorer {
            Some(cs) => cs.eval_discrete(py, &self.pop, self.n_genes)?,
            None => vec![],
        };
        Ok(())
    }

    fn breed(&mut self) -> PyResult<()> {
        let cur_n = self.pop.len() / self.n_genes;
        if cur_n > 0 && self.scores.len() != cur_n {
            return Err(PyValueError::new_err(
                "Population has not been evaluated; call evaluate() before breed()",
            ));
        }
        let has_c = self.constraint_scorer.is_some() || self.has_external_cvs;
        let cvs = if has_c && self.cvs.len() == cur_n {
            Some(self.cvs.as_slice())
        } else {
            None
        };
        let (new_pop, _, _) = breed_pop(
            &mut self.rng,
            &self.pop,
            &self.scores,
            cvs,
            &self.slots,
            &self.domain,
            self.n_breed,
            self.unique,
            &self.crossover,
            &self.selection,
            self.tournament_k,
        );
        self.pop = new_pop;
        self.scores.clear();
        self.cvs.clear();
        self.has_external_cvs = false;
        Ok(())
    }

    fn mutate(&mut self) {
        mutate_pop(
            &mut self.rng,
            &mut self.pop,
            &self.slots,
            &self.domain,
            self.n_mutate,
            self.max_swaps,
            self.unique,
        );
        self.scores.clear();
        self.cvs.clear();
        self.has_external_cvs = false;
    }

    fn step(&mut self, py: Python<'_>) -> PyResult<()> {
        let cur_n = self.pop.len() / self.n_genes;
        if cur_n > 0 && self.scores.len() != cur_n {
            self.evaluate(py)?;
        }
        let has_c = self.constraint_scorer.is_some() || self.has_external_cvs;
        let cvs = if has_c && self.cvs.len() == cur_n {
            Some(self.cvs.as_slice())
        } else {
            None
        };
        let (new_pop, elite_scores, elite_cvs) = breed_pop(
            &mut self.rng,
            &self.pop,
            &self.scores,
            cvs,
            &self.slots,
            &self.domain,
            self.n_breed,
            self.unique,
            &self.crossover,
            &self.selection,
            self.tournament_k,
        );
        let n_elites = elite_scores.len();
        self.pop = new_pop;
        mutate_pop(
            &mut self.rng,
            &mut self.pop,
            &self.slots,
            &self.domain,
            self.n_mutate,
            self.max_swaps,
            self.unique,
        );
        repair_discrete_pop(
            py,
            self.repair.as_ref(),
            &mut self.pop[n_elites * self.n_genes..],
            &self.slots,
            self.unique,
        )?;
        self.evaluate_tail(py, n_elites, elite_scores, elite_cvs)
    }

    fn add_random_pop(&mut self, py: Python<'_>) -> PyResult<()> {
        let prev_n = self.pop.len() / self.n_genes;
        let mut extra = create_random_pop(
            &mut self.rng,
            &self.slots,
            Some(&self.domain),
            self.n_pop,
            self.unique,
            self.parallel_threshold,
        )?;
        repair_discrete_pop(
            py,
            self.repair.as_ref(),
            &mut extra,
            &self.slots,
            self.unique,
        )?;
        self.pop.extend_from_slice(&extra);
        if !self.eliminate_duplicates
            && self.scores.len() == prev_n
            && (!self.has_external_cvs || self.constraint_scorer.is_some())
        {
            let prev_scores = std::mem::take(&mut self.scores);
            let prev_cvs = std::mem::take(&mut self.cvs);
            self.evaluate_tail(py, prev_n, prev_scores, prev_cvs)
        } else {
            self.evaluate(py)
        }
    }

    #[getter]
    fn population(&self) -> Vec<Vec<i64>> {
        self.pop
            .chunks_exact(self.n_genes)
            .map(|c| c.to_vec())
            .collect()
    }

    #[setter]
    fn set_population(&mut self, pop: Vec<Vec<i64>>) -> PyResult<()> {
        let mut flat = Vec::with_capacity(pop.len() * self.n_genes);
        for (i, row) in pop.iter().enumerate() {
            validate_discrete_row(row, &self.slots, self.unique, &format!("population[{i}]"))?;
            flat.extend_from_slice(row);
        }
        self.pop = flat;
        self.scores.clear();
        self.cvs.clear();
        self.has_external_cvs = false;
        Ok(())
    }

    #[getter]
    fn scores(&self) -> Vec<f64> {
        if self.minimize {
            self.scores.iter().map(|&s| -s).collect()
        } else {
            self.scores.clone()
        }
    }

    #[setter]
    fn set_scores(&mut self, scores: &Bound<'_, PyAny>) -> PyResult<()> {
        let cur_n = self.pop.len() / self.n_genes;
        let mut vals = extract_f64_vec(scores)?;
        if vals.len() != cur_n {
            return Err(PyValueError::new_err(format!(
                "scores length ({}) must match population size ({cur_n})",
                vals.len()
            )));
        }
        if self.minimize {
            for s in &mut vals {
                *s = -*s;
            }
        }
        self.scores = vals;
        if (self.constraint_scorer.is_some() || self.has_external_cvs) && self.cvs.len() != cur_n {
            self.cvs = vec![0.0; cur_n];
        }
        Ok(())
    }

    #[getter]
    fn constraint_violations(&self) -> Option<Vec<f64>> {
        let cur_n = self.pop.len() / self.n_genes;
        if (self.constraint_scorer.is_some() || self.has_external_cvs) && self.cvs.len() == cur_n {
            Some(self.cvs.clone())
        } else {
            None
        }
    }

    #[setter]
    fn set_constraint_violations(&mut self, cvs: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let cur_n = self.pop.len() / self.n_genes;
        match ask_tell::extract_tell_cvs(cvs, cur_n)? {
            Some(c) => {
                self.cvs = c;
                self.has_external_cvs = true;
            }
            None => {
                self.has_external_cvs = false;
                if self.constraint_scorer.is_some() && self.scores.len() == cur_n {
                    self.cvs = vec![0.0; cur_n];
                } else {
                    self.cvs.clear();
                }
            }
        }
        Ok(())
    }

    #[pyo3(signature = (scores, constraint_violations=None))]
    fn tell(
        &mut self,
        scores: &Bound<'_, PyAny>,
        constraint_violations: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let cur_n = self.pop.len() / self.n_genes;
        let mut vals = extract_f64_vec(scores)?;
        if vals.len() != cur_n {
            return Err(PyValueError::new_err(format!(
                "scores length ({}) must match population size ({cur_n})",
                vals.len()
            )));
        }
        let parsed_cvs = ask_tell::extract_tell_cvs(constraint_violations, cur_n)?;
        if self.minimize {
            for s in &mut vals {
                *s = -*s;
            }
        }
        self.scores = vals;
        self.eval_count += cur_n;
        match parsed_cvs {
            Some(c) => {
                self.cvs = c;
                self.has_external_cvs = true;
            }
            None => {
                self.has_external_cvs = false;
                if self.constraint_scorer.is_some() {
                    self.cvs = vec![0.0; cur_n];
                } else {
                    self.cvs.clear();
                }
            }
        }
        Ok(())
    }

    #[getter]
    fn best_score(&self) -> Option<f64> {
        let cur_n = self.pop.len() / self.n_genes;
        if cur_n == 0 || self.scores.len() != cur_n {
            return None;
        }
        let has_c = self.constraint_scorer.is_some() || self.has_external_cvs;
        let cvs = if has_c && self.cvs.len() == cur_n {
            Some(self.cvs.as_slice())
        } else {
            None
        };
        let idx = constraints::best_index(&self.scores, cvs)?;
        let val = self.scores[idx];
        Some(if self.minimize { -val } else { val })
    }

    #[getter]
    fn best_individual(&self) -> Option<Vec<i64>> {
        let cur_n = self.pop.len() / self.n_genes;
        if cur_n == 0 || self.scores.len() != cur_n {
            return None;
        }
        let has_c = self.constraint_scorer.is_some() || self.has_external_cvs;
        let cvs = if has_c && self.cvs.len() == cur_n {
            Some(self.cvs.as_slice())
        } else {
            None
        };
        let idx = constraints::best_index(&self.scores, cvs)?;
        Some(self.pop[idx * self.n_genes..(idx + 1) * self.n_genes].to_vec())
    }
}

impl GASession {
    fn evaluate_tail(
        &mut self,
        py: Python<'_>,
        start_ind: usize,
        mut prefix_scores: Vec<f64>,
        mut prefix_cvs: Vec<f64>,
    ) -> PyResult<()> {
        if self.eliminate_duplicates {
            return self.evaluate(py);
        }
        let tail = &self.pop[start_ind * self.n_genes..];
        let n_tail = tail.len() / self.n_genes;
        if n_tail > 0 {
            let mut tail_scores = self.scorer.evaluate(py, tail, self.n_genes)?;
            self.eval_count += n_tail;
            if self.minimize {
                for s in &mut tail_scores {
                    *s = -*s;
                }
            }
            prefix_scores.extend(tail_scores);
            if let Some(cs) = &self.constraint_scorer {
                prefix_cvs.extend(cs.eval_discrete(py, tail, self.n_genes)?);
            } else {
                prefix_cvs.clear();
                self.has_external_cvs = false;
            }
        }
        self.scores = prefix_scores;
        self.cvs = prefix_cvs;
        Ok(())
    }

    pub(crate) fn best_feasible_score(&self) -> Option<f64> {
        let cur_n = self.pop.len() / self.n_genes;
        if cur_n == 0 || self.scores.len() != cur_n {
            return None;
        }
        let has_c = self.constraint_scorer.is_some() || self.has_external_cvs;
        let cvs = if has_c && self.cvs.len() == cur_n {
            Some(self.cvs.as_slice())
        } else {
            None
        };
        let idx = constraints::best_index(&self.scores, cvs)?;
        if let Some(cv) = cvs {
            if cv[idx] > 0.0 || cv[idx].is_nan() {
                return None;
            }
        }
        Some(self.scores[idx])
    }
}

#[pyfunction]
#[pyo3(signature = (
    slots,
    n_pop,
    n_gen,
    n_breed,
    n_mutate,
    n_compound,
    unique,
    crossover,
    selection,
    tournament_k,
    max_swaps,
    seed,
    parallel_threshold,
    fitness_capsule,
    fitness_expr,
    fitness_batch,
    fitness_fn,
    on_generation=None,
    constraints_expr=None,
    constraints_batch=None,
    constraints_fn=None,
    patience=None,
    tol=1e-9,
    target_score=None,
    initial_population=None,
    minimize=false,
    eq_constraints_expr=None,
    eq_constraints_batch=None,
    eq_constraints_fn=None,
    eq_tol=1e-6,
    repair=None,
    max_time=None,
    max_evals=None,
    eliminate_duplicates=false,
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_ga(
    py: Python<'_>,
    slots: Vec<Vec<i64>>,
    n_pop: usize,
    n_gen: usize,
    n_breed: usize,
    n_mutate: usize,
    n_compound: usize,
    unique: bool,
    crossover: String,
    selection: String,
    tournament_k: usize,
    max_swaps: usize,
    seed: Option<u64>,
    parallel_threshold: usize,
    fitness_capsule: Option<Bound<'_, PyAny>>,
    fitness_expr: Option<Bound<'_, PyAny>>,
    fitness_batch: Option<Bound<'_, PyAny>>,
    fitness_fn: Option<Bound<'_, PyAny>>,
    on_generation: Option<Bound<'_, PyAny>>,
    constraints_expr: Option<Vec<Bound<'_, PyAny>>>,
    constraints_batch: Option<Bound<'_, PyAny>>,
    constraints_fn: Option<Bound<'_, PyAny>>,
    patience: Option<usize>,
    tol: f64,
    target_score: Option<f64>,
    initial_population: Option<Vec<Vec<i64>>>,
    minimize: bool,
    eq_constraints_expr: Option<Vec<Bound<'_, PyAny>>>,
    eq_constraints_batch: Option<Bound<'_, PyAny>>,
    eq_constraints_fn: Option<Bound<'_, PyAny>>,
    eq_tol: f64,
    repair: Option<Bound<'_, PyAny>>,
    max_time: Option<f64>,
    max_evals: Option<usize>,
    eliminate_duplicates: bool,
) -> PyResult<(Vec<Vec<i64>>, Vec<f64>, Option<Vec<f64>>, Vec<f64>)> {
    let mut session = GASession::build(
        slots,
        n_pop,
        n_breed,
        n_mutate,
        unique,
        crossover,
        selection,
        tournament_k,
        max_swaps,
        seed,
        parallel_threshold,
        minimize,
        eliminate_duplicates,
        fitness_capsule,
        fitness_expr,
        fitness_batch,
        fitness_fn,
        constraints_expr,
        constraints_batch,
        constraints_fn,
        eq_constraints_expr,
        eq_constraints_batch,
        eq_constraints_fn,
        eq_tol,
        repair,
    )?;
    if initial_population.is_some() {
        session.pop = seed_discrete_pop(
            &mut session.rng,
            &session.slots,
            &session.domain,
            session.n_pop,
            session.unique,
            session.parallel_threshold,
            initial_population,
        )?;
        repair_discrete_pop(
            py,
            session.repair.as_ref(),
            &mut session.pop,
            &session.slots,
            session.unique,
        )?;
        session.evaluate(py)?;
    } else {
        session.create_random_pop(py)?;
    }

    let internal_target = target_score.map(|t| if minimize { -t } else { t });
    let mut stopper = EarlyStopper::new(patience, tol, internal_target, max_time, max_evals);
    let mut history = Vec::with_capacity(n_compound * n_gen);
    'outer: for round in 0..n_compound {
        if stopper.budget_exhausted(session.eval_count) {
            break;
        }
        stopper.reset_patience();
        for g in 0..n_gen {
            session.step(py)?;
            if let Some(best) = session.best_score() {
                history.push(best);
                if let Some(ref cb) = on_generation {
                    if cb.call1((g, best))?.is_truthy().ok() == Some(false) {
                        break 'outer;
                    }
                }
            }
            match stopper.check(session.best_feasible_score(), session.eval_count) {
                StopReason::None => {}
                StopReason::RoundPatience => break,
                StopReason::Global => break 'outer,
            }
        }
        if round + 1 < n_compound {
            session.add_random_pop(py)?;
        }
    }

    Ok((
        session.population(),
        session.scores(),
        session.constraint_violations(),
        history,
    ))
}

enum EvalPop {
    Empty,
    Discrete(Vec<i64>, usize),
    Real(Vec<f64>, usize),
}

fn buffer_to_i64_vec(py: Python<'_>, buf: &PyUntypedBuffer) -> Option<PyResult<Vec<i64>>> {
    if let Ok(b) = buf.as_typed::<i64>() {
        return Some(b.to_vec(py));
    }
    if let Ok(b) = buf.as_typed::<i32>() {
        return Some(b.to_vec(py).map(|v| v.into_iter().map(i64::from).collect()));
    }
    if let Ok(b) = buf.as_typed::<i16>() {
        return Some(b.to_vec(py).map(|v| v.into_iter().map(i64::from).collect()));
    }
    if let Ok(b) = buf.as_typed::<i8>() {
        return Some(b.to_vec(py).map(|v| v.into_iter().map(i64::from).collect()));
    }
    if let Ok(b) = buf.as_typed::<u32>() {
        return Some(b.to_vec(py).map(|v| v.into_iter().map(i64::from).collect()));
    }
    if let Ok(b) = buf.as_typed::<u16>() {
        return Some(b.to_vec(py).map(|v| v.into_iter().map(i64::from).collect()));
    }
    if let Ok(b) = buf.as_typed::<u8>() {
        return Some(b.to_vec(py).map(|v| v.into_iter().map(i64::from).collect()));
    }
    None
}

fn extract_eval_population(
    population: &Bound<'_, PyAny>,
    discrete: Option<bool>,
) -> PyResult<EvalPop> {
    if !population.is_instance_of::<PyList>() && !population.is_instance_of::<PyTuple>() {
        if let Ok(buf) = PyUntypedBuffer::get(population) {
            if buf.dimensions() != 2 {
                return Err(PyTypeError::new_err(format!(
                    "Expected 2D population array, got {}D",
                    buf.dimensions()
                )));
            }
            let shape = buf.shape();
            let (n_rows, n_genes) = (shape[0], shape[1]);
            if n_rows == 0 {
                return Ok(EvalPop::Empty);
            }
            if n_genes == 0 {
                return Err(PyValueError::new_err("population rows cannot be empty"));
            }
            let py = population.py();
            match discrete {
                Some(true) => {
                    if let Some(res) = buffer_to_i64_vec(py, &buf) {
                        return Ok(EvalPop::Discrete(res?, n_genes));
                    }
                    return Err(PyTypeError::new_err(
                        "Expected integer 2D array when discrete=True",
                    ));
                }
                Some(false) => {
                    if let Some(res) = buffer_to_f64_vec(py, &buf) {
                        return Ok(EvalPop::Real(res?, n_genes));
                    }
                }
                None => {
                    if let Some(res) = buffer_to_i64_vec(py, &buf) {
                        return Ok(EvalPop::Discrete(res?, n_genes));
                    }
                    if let Some(res) = buffer_to_f64_vec(py, &buf) {
                        return Ok(EvalPop::Real(res?, n_genes));
                    }
                }
            }
        }
    }

    let rows: Vec<Vec<Bound<'_, PyAny>>> = population
        .try_iter()?
        .map(|row_res| {
            let row = row_res?;
            row.try_iter()?.collect::<PyResult<Vec<Bound<'_, PyAny>>>>()
        })
        .collect::<PyResult<_>>()?;
    if rows.is_empty() {
        return Ok(EvalPop::Empty);
    }
    let n_genes = rows[0].len();
    if n_genes == 0 {
        return Err(PyValueError::new_err("population rows cannot be empty"));
    }
    for (i, r) in rows.iter().enumerate() {
        if r.len() != n_genes {
            return Err(PyValueError::new_err(format!(
                "population row {i} has length {}, expected {n_genes}",
                r.len()
            )));
        }
    }
    let use_discrete = match discrete {
        Some(flag) => flag,
        None => rows.iter().all(|r| {
            r.iter().all(|item| {
                !item.is_instance_of::<pyo3::types::PyFloat>() && item.extract::<i64>().is_ok()
            })
        }),
    };
    if use_discrete {
        let mut flat = Vec::with_capacity(rows.len() * n_genes);
        for r in &rows {
            for item in r {
                if item.is_instance_of::<pyo3::types::PyFloat>() {
                    return Err(PyTypeError::new_err(
                        "Expected integer gene values when discrete=True, got float",
                    ));
                }
                flat.push(item.extract::<i64>()?);
            }
        }
        Ok(EvalPop::Discrete(flat, n_genes))
    } else {
        let mut flat = Vec::with_capacity(rows.len() * n_genes);
        for r in &rows {
            for item in r {
                flat.push(item.extract::<f64>()?);
            }
        }
        Ok(EvalPop::Real(flat, n_genes))
    }
}

#[pyfunction]
#[pyo3(signature = (expr, population, discrete=None, parallel_threshold=4096))]
fn eval_expr_batch(
    expr: Bound<'_, PyAny>,
    population: Bound<'_, PyAny>,
    discrete: Option<bool>,
    parallel_threshold: usize,
) -> PyResult<Vec<f64>> {
    let t = expr.cast::<PyTuple>()?;
    if t.is_empty() {
        return Err(PyValueError::new_err("Empty Expr tuple"));
    }
    match extract_eval_population(&population, discrete)? {
        EvalPop::Empty => Ok(vec![]),
        EvalPop::Discrete(flat, n_genes) => {
            let compiled = expr::CompiledExpr::from_py_discrete_unbounded(&expr, n_genes)?;
            let n_pop = flat.len() / n_genes;
            let mut out = vec![0.0f64; n_pop];
            if compiled.should_parallelize(n_pop, n_genes, parallel_threshold) {
                out.par_chunks_mut(64)
                    .zip(flat.par_chunks(64 * n_genes))
                    .for_each(|(out_chunk, pop_chunk)| {
                        compiled.eval_slice_i64(pop_chunk, n_genes, out_chunk);
                    });
            } else {
                compiled.eval_slice_i64(&flat, n_genes, &mut out);
            }
            Ok(out)
        }
        EvalPop::Real(flat, n_genes) => {
            let compiled = expr::CompiledExpr::from_py_real(&expr, n_genes)?;
            let n_pop = flat.len() / n_genes;
            let mut out = vec![0.0f64; n_pop];
            if compiled.should_parallelize(n_pop, n_genes, parallel_threshold) {
                out.par_chunks_mut(64)
                    .zip(flat.par_chunks(64 * n_genes))
                    .for_each(|(out_chunk, pop_chunk)| {
                        compiled.eval_slice_f64(pop_chunk, n_genes, out_chunk);
                    });
            } else {
                compiled.eval_slice_f64(&flat, n_genes, &mut out);
            }
            Ok(out)
        }
    }
}

#[pyfunction]
#[pyo3(signature = (exprs, population, discrete=None, parallel_threshold=4096))]
fn eval_multi_expr_batch(
    exprs: Vec<Bound<'_, PyAny>>,
    population: Bound<'_, PyAny>,
    discrete: Option<bool>,
    parallel_threshold: usize,
) -> PyResult<Vec<Vec<f64>>> {
    if exprs.is_empty() {
        return Err(PyValueError::new_err("exprs cannot be empty"));
    }
    for e in &exprs {
        let t = e.cast::<PyTuple>()?;
        if t.is_empty() {
            return Err(PyValueError::new_err("Empty Expr tuple"));
        }
    }
    match extract_eval_population(&population, discrete)? {
        EvalPop::Empty => Ok(vec![]),
        EvalPop::Discrete(flat, n_genes) => {
            let compiled = expr::CompiledMultiExpr::from_py_discrete_unbounded(exprs, n_genes)?;
            let n_pop = flat.len() / n_genes;
            let mut out = vec![Vec::new(); n_pop];
            if compiled.should_parallelize(n_pop, n_genes, parallel_threshold) {
                out.par_chunks_mut(64)
                    .zip(flat.par_chunks(64 * n_genes))
                    .for_each(|(rows_chunk, pop_chunk)| {
                        compiled.eval_rows_i64(pop_chunk, n_genes, rows_chunk);
                    });
            } else {
                compiled.eval_rows_i64(&flat, n_genes, &mut out);
            }
            Ok(out)
        }
        EvalPop::Real(flat, n_genes) => {
            let compiled = expr::CompiledMultiExpr::from_py_real(exprs, n_genes)?;
            let n_pop = flat.len() / n_genes;
            let mut out = vec![Vec::new(); n_pop];
            if compiled.should_parallelize(n_pop, n_genes, parallel_threshold) {
                out.par_chunks_mut(64)
                    .zip(flat.par_chunks(64 * n_genes))
                    .for_each(|(rows_chunk, pop_chunk)| {
                        compiled.eval_rows_f64(pop_chunk, n_genes, rows_chunk);
                    });
            } else {
                compiled.eval_rows_f64(&flat, n_genes, &mut out);
            }
            Ok(out)
        }
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<GASession>()?;
    m.add_class::<real::ContinuousSession>()?;
    m.add_class::<mixed::MixedSession>()?;
    m.add_class::<ask_tell::DiscreteAskTell>()?;
    m.add_class::<ask_tell::ContinuousAskTell>()?;
    m.add_class::<ask_tell::MixedAskTell>()?;
    m.add_class::<ask_tell::DiscreteMultiAskTell>()?;
    m.add_class::<ask_tell::ContinuousMultiAskTell>()?;
    m.add_class::<ask_tell::MixedMultiAskTell>()?;
    m.add_function(wrap_pyfunction!(run_ga, m)?)?;
    m.add_function(wrap_pyfunction!(real::run_real_ga, m)?)?;
    m.add_function(wrap_pyfunction!(mixed::run_mixed_ga, m)?)?;
    m.add_function(wrap_pyfunction!(nsga2::run_discrete_nsga2, m)?)?;
    m.add_function(wrap_pyfunction!(nsga2::run_continuous_nsga2, m)?)?;
    m.add_function(wrap_pyfunction!(mixed::run_mixed_nsga2, m)?)?;
    m.add_function(wrap_pyfunction!(nsga2::compute_hypervolume, m)?)?;
    m.add_function(wrap_pyfunction!(nsga2::py_non_dominated_sort, m)?)?;
    m.add_function(wrap_pyfunction!(nsga2::py_crowding_distance, m)?)?;
    m.add_function(wrap_pyfunction!(eval_expr_batch, m)?)?;
    m.add_function(wrap_pyfunction!(eval_multi_expr_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ask_tell::_unpickle_ask_tell, m)?)?;
    Ok(())
}
