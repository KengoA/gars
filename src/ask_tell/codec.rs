use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::mixed::VarKind;

pub(super) const MAGIC: &[u8; 8] = b"GARSAT01";
pub(super) const KIND_DISCRETE: u8 = 1;
pub(super) const KIND_CONTINUOUS: u8 = 2;
pub(super) const KIND_MIXED: u8 = 3;
pub(super) const KIND_DISCRETE_MULTI: u8 = 4;
pub(super) const KIND_CONTINUOUS_MULTI: u8 = 5;
pub(super) const KIND_MIXED_MULTI: u8 = 6;

pub(super) struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    pub(super) fn new(kind: u8) -> Self {
        let mut buf = Vec::with_capacity(512);
        buf.extend_from_slice(MAGIC);
        buf.push(kind);
        Self { buf }
    }

    pub(super) fn finish(self) -> Vec<u8> {
        self.buf
    }

    pub(super) fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    pub(super) fn write_bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    pub(super) fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(super) fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }

    pub(super) fn write_i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(super) fn write_f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(super) fn write_str(&mut self, s: &str) {
        self.write_usize(s.len());
        self.buf.extend_from_slice(s.as_bytes());
    }

    pub(super) fn write_i64_slice(&mut self, xs: &[i64]) {
        self.write_usize(xs.len());
        for &x in xs {
            self.write_i64(x);
        }
    }

    pub(super) fn write_f64_slice(&mut self, xs: &[f64]) {
        self.write_usize(xs.len());
        for &x in xs {
            self.write_f64(x);
        }
    }

    pub(super) fn write_usize_slice(&mut self, xs: &[usize]) {
        self.write_usize(xs.len());
        for &x in xs {
            self.write_usize(x);
        }
    }

    pub(super) fn write_i64_mat(&mut self, mat: &[Vec<i64>]) {
        self.write_usize(mat.len());
        for row in mat {
            self.write_i64_slice(row);
        }
    }

    pub(super) fn write_f64_mat(&mut self, mat: &[Vec<f64>]) {
        self.write_usize(mat.len());
        for row in mat {
            self.write_f64_slice(row);
        }
    }

    pub(super) fn write_usize_mat(&mut self, mat: &[Vec<usize>]) {
        self.write_usize(mat.len());
        for row in mat {
            self.write_usize_slice(row);
        }
    }

    pub(super) fn write_bounds(&mut self, bounds: &[(f64, f64)]) {
        self.write_usize(bounds.len());
        for &(lo, hi) in bounds {
            self.write_f64(lo);
            self.write_f64(hi);
        }
    }

    pub(super) fn write_vars(&mut self, vars: &[VarKind]) {
        self.write_usize(vars.len());
        for v in vars {
            match v {
                VarKind::Discrete(choices) => {
                    self.write_u8(0);
                    self.write_i64_slice(choices);
                }
                VarKind::Continuous(lo, hi) => {
                    self.write_u8(1);
                    self.write_f64(*lo);
                    self.write_f64(*hi);
                }
            }
        }
    }
}

pub(super) struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    pub(super) fn new(data: &'a [u8], expected_kind: u8) -> PyResult<Self> {
        if data.len() < 9 || &data[..8] != MAGIC {
            return Err(PyValueError::new_err(
                "Invalid AskTell state bytes (bad header)",
            ));
        }
        if data[8] != expected_kind {
            return Err(PyValueError::new_err(
                "AskTell state bytes belong to a different optimizer class",
            ));
        }
        Ok(Self { data, pos: 9 })
    }

    pub(super) fn err<T>() -> PyResult<T> {
        Err(PyValueError::new_err(
            "Invalid or truncated AskTell state bytes",
        ))
    }

    pub(super) fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    pub(super) fn ensure_eof(&self) -> PyResult<()> {
        if self.pos != self.data.len() {
            return Err(PyValueError::new_err(
                "Trailing bytes in AskTell state payload",
            ));
        }
        Ok(())
    }

    pub(super) fn read_u8(&mut self) -> PyResult<u8> {
        if self.remaining() < 1 {
            return Self::err();
        }
        let b = self.data[self.pos];
        self.pos += 1;
        Ok(b)
    }

    pub(super) fn read_bool(&mut self) -> PyResult<bool> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Self::err(),
        }
    }

    pub(super) fn read_u64(&mut self) -> PyResult<u64> {
        if self.remaining() < 8 {
            return Self::err();
        }
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&self.data[self.pos..self.pos + 8]);
        self.pos += 8;
        Ok(u64::from_le_bytes(arr))
    }

    pub(super) fn read_usize(&mut self) -> PyResult<usize> {
        usize::try_from(self.read_u64()?)
            .map_err(|_| PyValueError::new_err("Overflow decoding usize from AskTell state bytes"))
    }

    pub(super) fn read_i64(&mut self) -> PyResult<i64> {
        if self.remaining() < 8 {
            return Self::err();
        }
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&self.data[self.pos..self.pos + 8]);
        self.pos += 8;
        Ok(i64::from_le_bytes(arr))
    }

    pub(super) fn read_f64(&mut self) -> PyResult<f64> {
        if self.remaining() < 8 {
            return Self::err();
        }
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&self.data[self.pos..self.pos + 8]);
        self.pos += 8;
        Ok(f64::from_le_bytes(arr))
    }

    pub(super) fn read_str(&mut self) -> PyResult<String> {
        let len = self.read_usize()?;
        if self.remaining() < len {
            return Self::err();
        }
        let s = std::str::from_utf8(&self.data[self.pos..self.pos + len])
            .map_err(|_| PyValueError::new_err("Invalid UTF-8 in AskTell state bytes"))?
            .to_owned();
        self.pos += len;
        Ok(s)
    }

    pub(super) fn read_i64_vec(&mut self) -> PyResult<Vec<i64>> {
        let len = self.read_usize()?;
        let Some(bytes) = len.checked_mul(8) else {
            return Self::err();
        };
        if self.remaining() < bytes {
            return Self::err();
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.read_i64()?);
        }
        Ok(out)
    }

    pub(super) fn read_f64_vec(&mut self) -> PyResult<Vec<f64>> {
        let len = self.read_usize()?;
        let Some(bytes) = len.checked_mul(8) else {
            return Self::err();
        };
        if self.remaining() < bytes {
            return Self::err();
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.read_f64()?);
        }
        Ok(out)
    }

    pub(super) fn read_usize_vec(&mut self) -> PyResult<Vec<usize>> {
        let len = self.read_usize()?;
        let Some(bytes) = len.checked_mul(8) else {
            return Self::err();
        };
        if self.remaining() < bytes {
            return Self::err();
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.read_usize()?);
        }
        Ok(out)
    }

    pub(super) fn read_i64_mat(&mut self) -> PyResult<Vec<Vec<i64>>> {
        let len = self.read_usize()?;
        if self.remaining() < len.saturating_mul(8) {
            return Self::err();
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.read_i64_vec()?);
        }
        Ok(out)
    }

    pub(super) fn read_f64_mat(&mut self) -> PyResult<Vec<Vec<f64>>> {
        let len = self.read_usize()?;
        if self.remaining() < len.saturating_mul(8) {
            return Self::err();
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.read_f64_vec()?);
        }
        Ok(out)
    }

    pub(super) fn read_usize_mat(&mut self) -> PyResult<Vec<Vec<usize>>> {
        let len = self.read_usize()?;
        if self.remaining() < len.saturating_mul(8) {
            return Self::err();
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.read_usize_vec()?);
        }
        Ok(out)
    }

    pub(super) fn read_bounds(&mut self) -> PyResult<Vec<(f64, f64)>> {
        let len = self.read_usize()?;
        let Some(bytes) = len.checked_mul(16) else {
            return Self::err();
        };
        if self.remaining() < bytes {
            return Self::err();
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            let lo = self.read_f64()?;
            let hi = self.read_f64()?;
            if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                return Self::err();
            }
            out.push((lo, hi));
        }
        Ok(out)
    }

    pub(super) fn read_vars(&mut self) -> PyResult<Vec<VarKind>> {
        let len = self.read_usize()?;
        if len == 0 || self.remaining() < len {
            return Self::err();
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            match self.read_u8()? {
                0 => {
                    let choices = self.read_i64_vec()?;
                    if choices.is_empty() {
                        return Self::err();
                    }
                    out.push(VarKind::Discrete(choices));
                }
                1 => {
                    let lo = self.read_f64()?;
                    let hi = self.read_f64()?;
                    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                        return Self::err();
                    }
                    out.push(VarKind::Continuous(lo, hi));
                }
                _ => return Self::err(),
            }
        }
        Ok(out)
    }
}
