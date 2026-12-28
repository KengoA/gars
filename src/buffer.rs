use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use pyo3::buffer::PyUntypedBuffer;
use pyo3::exceptions::{PyBufferError, PyIndexError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PySlice, PyTuple};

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

pub(crate) fn buffer_to_f64_vec(
    py: Python<'_>,
    buf: &PyUntypedBuffer,
) -> Option<PyResult<Vec<f64>>> {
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

pub(crate) fn buffer_to_i64_vec(
    py: Python<'_>,
    buf: &PyUntypedBuffer,
) -> Option<PyResult<Vec<i64>>> {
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
