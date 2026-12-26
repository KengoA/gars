use std::collections::HashSet;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyFloat, PyList};

use crate::cmaes::jacobi_eigen_flat;
use crate::constraints;
use crate::mixed::{
    breed_mixed_pop, coerce_mixed_gene, create_random_mixed_pop, crossover_mixed_pair, ind_to_py,
    mutate_mixed_pop, parse_variables, pop_to_py, seed_mixed_pop, VarKind,
};
use crate::nsga2::{
    build_ref_points, compute_ranks_and_crowd, moead_init_ideal, moead_pick_3_parents,
    moead_pick_parents, moead_replace_neighbors, moead_weights_and_neighbors, negate_objs,
    nsga2_tournament, select_nsga_survivors, validate_objectives,
};
use crate::real::{
    breed_real_pop, create_random_real_pop, crossover_real_pair, mutate_real_pop, normal_sample,
    poly_mutate_gene, seed_real_pop,
};
use crate::{
    breed_pop, create_random_pop, crossover_discrete_pair, dedup_flat_slice, extract_f64_2d_flat,
    extract_f64_matrix, extract_f64_vec, make_rng, mutate_pop, mutate_unique_gene,
    seed_discrete_pop, validate_discrete_row, SlotDomain,
};

const MAGIC: &[u8; 8] = b"GARSAT01";
const KIND_DISCRETE: u8 = 1;
const KIND_CONTINUOUS: u8 = 2;
const KIND_MIXED: u8 = 3;
const KIND_DISCRETE_MULTI: u8 = 4;
const KIND_CONTINUOUS_MULTI: u8 = 5;
const KIND_MIXED_MULTI: u8 = 6;

struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    fn new(kind: u8) -> Self {
        let mut buf = Vec::with_capacity(512);
        buf.extend_from_slice(MAGIC);
        buf.push(kind);
        Self { buf }
    }

    fn finish(self) -> Vec<u8> {
        self.buf
    }

    fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn write_bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }

    fn write_i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_str(&mut self, s: &str) {
        self.write_usize(s.len());
        self.buf.extend_from_slice(s.as_bytes());
    }

    fn write_i64_slice(&mut self, xs: &[i64]) {
        self.write_usize(xs.len());
        for &x in xs {
            self.write_i64(x);
        }
    }

    fn write_f64_slice(&mut self, xs: &[f64]) {
        self.write_usize(xs.len());
        for &x in xs {
            self.write_f64(x);
        }
    }

    fn write_usize_slice(&mut self, xs: &[usize]) {
        self.write_usize(xs.len());
        for &x in xs {
            self.write_usize(x);
        }
    }

    fn write_i64_mat(&mut self, mat: &[Vec<i64>]) {
        self.write_usize(mat.len());
        for row in mat {
            self.write_i64_slice(row);
        }
    }

    fn write_f64_mat(&mut self, mat: &[Vec<f64>]) {
        self.write_usize(mat.len());
        for row in mat {
            self.write_f64_slice(row);
        }
    }

    fn write_usize_mat(&mut self, mat: &[Vec<usize>]) {
        self.write_usize(mat.len());
        for row in mat {
            self.write_usize_slice(row);
        }
    }

    fn write_bounds(&mut self, bounds: &[(f64, f64)]) {
        self.write_usize(bounds.len());
        for &(lo, hi) in bounds {
            self.write_f64(lo);
            self.write_f64(hi);
        }
    }

    fn write_vars(&mut self, vars: &[VarKind]) {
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

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8], expected_kind: u8) -> PyResult<Self> {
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

    fn err<T>() -> PyResult<T> {
        Err(PyValueError::new_err(
            "Invalid or truncated AskTell state bytes",
        ))
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn ensure_eof(&self) -> PyResult<()> {
        if self.pos != self.data.len() {
            return Err(PyValueError::new_err(
                "Trailing bytes in AskTell state payload",
            ));
        }
        Ok(())
    }

    fn read_u8(&mut self) -> PyResult<u8> {
        if self.remaining() < 1 {
            return Self::err();
        }
        let b = self.data[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_bool(&mut self) -> PyResult<bool> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Self::err(),
        }
    }

    fn read_u64(&mut self) -> PyResult<u64> {
        if self.remaining() < 8 {
            return Self::err();
        }
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&self.data[self.pos..self.pos + 8]);
        self.pos += 8;
        Ok(u64::from_le_bytes(arr))
    }

    fn read_usize(&mut self) -> PyResult<usize> {
        usize::try_from(self.read_u64()?)
            .map_err(|_| PyValueError::new_err("Overflow decoding usize from AskTell state bytes"))
    }

    fn read_i64(&mut self) -> PyResult<i64> {
        if self.remaining() < 8 {
            return Self::err();
        }
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&self.data[self.pos..self.pos + 8]);
        self.pos += 8;
        Ok(i64::from_le_bytes(arr))
    }

    fn read_f64(&mut self) -> PyResult<f64> {
        if self.remaining() < 8 {
            return Self::err();
        }
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&self.data[self.pos..self.pos + 8]);
        self.pos += 8;
        Ok(f64::from_le_bytes(arr))
    }

    fn read_str(&mut self) -> PyResult<String> {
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

    fn read_i64_vec(&mut self) -> PyResult<Vec<i64>> {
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

    fn read_f64_vec(&mut self) -> PyResult<Vec<f64>> {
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

    fn read_usize_vec(&mut self) -> PyResult<Vec<usize>> {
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

    fn read_i64_mat(&mut self) -> PyResult<Vec<Vec<i64>>> {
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

    fn read_f64_mat(&mut self) -> PyResult<Vec<Vec<f64>>> {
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

    fn read_usize_mat(&mut self) -> PyResult<Vec<Vec<usize>>> {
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

    fn read_bounds(&mut self) -> PyResult<Vec<(f64, f64)>> {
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

    fn read_vars(&mut self) -> PyResult<Vec<VarKind>> {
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

#[pyclass(module = "gars._core")]
pub struct DiscreteAskTell {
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
    generation: usize,
    eval_count: usize,
    pop: Vec<i64>,
    scores: Vec<f64>,
    cvs: Vec<f64>,
    has_c: bool,
    elite_pop: Vec<i64>,
    elite_scores: Vec<f64>,
    elite_cvs: Vec<f64>,
    pending: Vec<i64>,
    has_pending: bool,
    best_ind: Vec<i64>,
    has_best: bool,
    best_score: f64,
    best_cv: f64,
    history: Vec<f64>,
}

impl DiscreteAskTell {
    fn encode_bytes(&self) -> Vec<u8> {
        let mut w = BinWriter::new(KIND_DISCRETE);
        w.write_i64_mat(&self.slots);
        w.write_usize(self.n_pop);
        w.write_usize(self.n_breed);
        w.write_usize(self.n_mutate);
        w.write_bool(self.unique);
        w.write_str(&self.crossover);
        w.write_str(&self.selection);
        w.write_usize(self.tournament_k);
        w.write_usize(self.max_swaps);
        w.write_usize(self.parallel_threshold);
        w.write_bool(self.minimize);
        w.write_bool(self.eliminate_duplicates);
        w.write_u64(self.rng.get_seed());
        w.write_usize(self.generation);
        w.write_usize(self.eval_count);
        w.write_i64_slice(&self.pop);
        w.write_f64_slice(&self.scores);
        w.write_f64_slice(&self.cvs);
        w.write_bool(self.has_c);
        w.write_i64_slice(&self.elite_pop);
        w.write_f64_slice(&self.elite_scores);
        w.write_f64_slice(&self.elite_cvs);
        w.write_i64_slice(&self.pending);
        w.write_bool(self.has_pending);
        w.write_i64_slice(&self.best_ind);
        w.write_bool(self.has_best);
        w.write_f64(self.best_score);
        w.write_f64(self.best_cv);
        w.write_f64_slice(&self.history);
        w.finish()
    }

    fn decode_bytes(data: &[u8]) -> PyResult<Self> {
        let mut r = BinReader::new(data, KIND_DISCRETE)?;
        let slots = r.read_i64_mat()?;
        if slots.is_empty() || slots.iter().any(|s| s.is_empty()) {
            return BinReader::err();
        }
        let n_genes = slots.len();
        let domain = SlotDomain::new(&slots);
        let n_pop = r.read_usize()?;
        let n_breed = r.read_usize()?;
        let n_mutate = r.read_usize()?;
        let unique = r.read_bool()?;
        let crossover = r.read_str()?;
        let selection = r.read_str()?;
        let tournament_k = r.read_usize()?;
        let max_swaps = r.read_usize()?;
        let parallel_threshold = r.read_usize()?;
        let minimize = r.read_bool()?;
        let eliminate_duplicates = r.read_bool()?;
        let rng = fastrand::Rng::with_seed(r.read_u64()?);
        let generation = r.read_usize()?;
        let eval_count = r.read_usize()?;
        let pop = r.read_i64_vec()?;
        let scores = r.read_f64_vec()?;
        let cvs = r.read_f64_vec()?;
        let has_c = r.read_bool()?;
        let elite_pop = r.read_i64_vec()?;
        let elite_scores = r.read_f64_vec()?;
        let elite_cvs = r.read_f64_vec()?;
        let pending = r.read_i64_vec()?;
        let has_pending = r.read_bool()?;
        let best_ind = r.read_i64_vec()?;
        let has_best = r.read_bool()?;
        let best_score = r.read_f64()?;
        let best_cv = r.read_f64()?;
        let history = r.read_f64_vec()?;
        r.ensure_eof()?;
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
            rng,
            generation,
            eval_count,
            pop,
            scores,
            cvs,
            has_c,
            elite_pop,
            elite_scores,
            elite_cvs,
            pending,
            has_pending,
            best_ind,
            has_best,
            best_score,
            best_cv,
            history,
        })
    }
}

#[pymethods]
impl DiscreteAskTell {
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
        minimize=false,
        eliminate_duplicates=false,
        initial_population=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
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
        initial_population: Option<Vec<Vec<i64>>>,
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
        let domain = SlotDomain::new(&slots);
        let n_genes = slots.len();
        let mut rng = make_rng(seed);
        let mut pending = seed_discrete_pop(
            &mut rng,
            &slots,
            &domain,
            n_pop,
            unique,
            parallel_threshold,
            initial_population,
        )?;
        if eliminate_duplicates {
            dedup_flat_slice(&mut pending, n_genes, |c| c.to_vec());
        }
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
            rng,
            generation: 0,
            eval_count: 0,
            pop: vec![],
            scores: vec![],
            cvs: vec![],
            has_c: false,
            elite_pop: vec![],
            elite_scores: vec![],
            elite_cvs: vec![],
            pending,
            has_pending: true,
            best_ind: vec![],
            has_best: false,
            best_score: f64::NEG_INFINITY,
            best_cv: 0.0,
            history: vec![],
        })
    }

    fn ask(&mut self) -> PyResult<Vec<Vec<i64>>> {
        if !self.has_pending {
            let cvs_opt = if self.has_c {
                Some(self.cvs.as_slice())
            } else {
                None
            };
            let (mut bred_pop, elite_scores, elite_cvs) = breed_pop(
                &mut self.rng,
                &self.pop,
                &self.scores,
                cvs_opt,
                &self.slots,
                &self.domain,
                self.n_breed,
                self.unique,
                &self.crossover,
                &self.selection,
                self.tournament_k,
            );
            let n_elites = elite_scores.len();
            mutate_pop(
                &mut self.rng,
                &mut bred_pop,
                &self.slots,
                &self.domain,
                self.n_mutate,
                self.max_swaps,
                self.unique,
            );
            let split = n_elites * self.n_genes;
            let mut tail = bred_pop[split..].to_vec();
            bred_pop.truncate(split);
            if self.eliminate_duplicates {
                dedup_tail_i64(&bred_pop, &mut tail, self.n_genes);
            }
            if tail.is_empty() {
                let mut fresh = create_random_pop(
                    &mut self.rng,
                    &self.slots,
                    Some(&self.domain),
                    self.n_pop.max(1),
                    self.unique,
                    self.parallel_threshold,
                )?;
                if self.eliminate_duplicates {
                    dedup_tail_i64(&bred_pop, &mut fresh, self.n_genes);
                }
                if fresh.is_empty() && !bred_pop.is_empty() {
                    fresh.extend_from_slice(&bred_pop[..self.n_genes]);
                }
                tail = fresh;
            }
            self.elite_pop = bred_pop;
            self.elite_scores = elite_scores;
            self.elite_cvs = elite_cvs;
            self.pending = tail;
            self.has_pending = true;
        }
        Ok(self
            .pending
            .chunks_exact(self.n_genes)
            .map(|c| c.to_vec())
            .collect())
    }

    #[pyo3(signature = (scores, constraint_violations=None, *, candidates=None))]
    fn tell(
        &mut self,
        scores: &Bound<'_, PyAny>,
        constraint_violations: Option<&Bound<'_, PyAny>>,
        candidates: Option<Vec<Vec<i64>>>,
    ) -> PyResult<()> {
        if !self.has_pending {
            return Err(PyValueError::new_err("Call ask() before tell()"));
        }
        let n_pending = self.pending.len() / self.n_genes;
        if let Some(cands) = candidates {
            if cands.len() != n_pending {
                return Err(PyValueError::new_err(format!(
                    "candidates length ({}) must match pending batch size ({n_pending})",
                    cands.len()
                )));
            }
            let mut flat = Vec::with_capacity(n_pending * self.n_genes);
            for (i, row) in cands.iter().enumerate() {
                validate_discrete_row(row, &self.slots, self.unique, &format!("candidates[{i}]"))?;
                flat.extend_from_slice(row);
            }
            self.pending = flat;
        }
        let mut sc = extract_f64_vec(scores)?;
        if sc.len() != n_pending {
            return Err(PyValueError::new_err(format!(
                "tell() expected {n_pending} scores, got {}",
                sc.len()
            )));
        }
        if self.minimize {
            for s in &mut sc {
                *s = -*s;
            }
        }
        let pend_cvs_opt = extract_tell_cvs(constraint_violations, n_pending)?;
        if pend_cvs_opt.is_some() && !self.has_c {
            self.has_c = true;
            let n_el = self.elite_scores.len();
            if self.elite_cvs.len() != n_el {
                self.elite_cvs = vec![0.0; n_el];
            }
        }
        let mut new_pop = std::mem::take(&mut self.elite_pop);
        new_pop.extend_from_slice(&self.pending);
        let mut new_scores = std::mem::take(&mut self.elite_scores);
        new_scores.extend_from_slice(&sc);
        let mut new_cvs = std::mem::take(&mut self.elite_cvs);
        if self.has_c {
            match pend_cvs_opt {
                Some(c) => new_cvs.extend_from_slice(&c),
                None => new_cvs.resize(new_scores.len(), 0.0),
            }
        } else {
            new_cvs.clear();
        }
        let cvs_ref = if self.has_c {
            Some(new_cvs.as_slice())
        } else {
            None
        };
        if let Some(idx) = constraints::best_index(&new_scores, cvs_ref) {
            let cand_s = new_scores[idx];
            let cand_cv = cvs_ref.map(|c| c[idx]).unwrap_or(0.0);
            if !self.has_best
                || constraints::deb_better(cand_s, cand_cv, self.best_score, self.best_cv)
            {
                self.best_score = cand_s;
                self.best_cv = cand_cv;
                self.best_ind = new_pop[idx * self.n_genes..(idx + 1) * self.n_genes].to_vec();
                self.has_best = true;
            }
        }
        if self.has_best {
            self.history.push(if self.minimize {
                -self.best_score
            } else {
                self.best_score
            });
        }
        self.pop = new_pop;
        self.scores = new_scores;
        self.cvs = new_cvs;
        self.pending.clear();
        self.has_pending = false;
        self.generation += 1;
        self.eval_count += n_pending;
        Ok(())
    }

    #[getter]
    fn generation(&self) -> usize {
        self.generation
    }

    #[getter]
    fn eval_count(&self) -> usize {
        self.eval_count
    }

    #[getter]
    fn population(&self) -> Vec<Vec<i64>> {
        self.pop
            .chunks_exact(self.n_genes)
            .map(|c| c.to_vec())
            .collect()
    }

    #[getter]
    fn scores(&self) -> Vec<f64> {
        if self.minimize {
            self.scores.iter().map(|&s| -s).collect()
        } else {
            self.scores.clone()
        }
    }

    #[getter]
    fn constraint_violations(&self) -> Option<Vec<f64>> {
        if self.has_c {
            Some(self.cvs.clone())
        } else {
            None
        }
    }

    #[getter]
    fn best_score(&self) -> Option<f64> {
        if !self.has_best {
            None
        } else {
            Some(if self.minimize {
                -self.best_score
            } else {
                self.best_score
            })
        }
    }

    #[getter]
    fn best_individual(&self) -> Option<Vec<i64>> {
        if !self.has_best {
            None
        } else {
            Some(self.best_ind.clone())
        }
    }

    #[getter]
    fn is_feasible(&self) -> bool {
        if !self.has_best {
            return false;
        }
        !self.has_c || (!self.best_cv.is_nan() && self.best_cv <= 0.0)
    }

    #[getter]
    fn history(&self) -> Vec<f64> {
        self.history.clone()
    }

    fn result(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if !self.has_best {
            return Err(PyValueError::new_err(
                "No evaluations recorded yet; call ask() and tell() before result()",
            ));
        }
        let cls = py.import("gars.solver")?.getattr("DiscreteResult")?;
        let obj = cls.call1((
            self.population(),
            self.scores(),
            self.constraint_violations(),
            self.history(),
            self.minimize,
        ))?;
        Ok(obj.unbind())
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.encode_bytes())
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Self::decode_bytes(data)
    }

    #[allow(clippy::type_complexity)]
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let py = slf.py();
        let from_bytes = py.import("gars._core")?.getattr("_unpickle_ask_tell")?;
        let bytes = PyBytes::new(py, &slf.borrow().encode_bytes());
        Ok((from_bytes, (bytes,)))
    }
}

struct GaRealState {
    elite_pop: Vec<f64>,
    elite_scores: Vec<f64>,
    elite_cvs: Vec<f64>,
}

struct PsoState {
    use_lbest: bool,
    vel: Vec<f64>,
    pbest_pos: Vec<f64>,
    pbest_scores: Vec<f64>,
    pbest_cvs: Vec<f64>,
    gbest_pos: Vec<f64>,
    gbest_score: f64,
    gbest_cv: f64,
    stag_best_score: f64,
    stag_best_cv: f64,
    stag_count: usize,
}

struct CmaState {
    diagonal: bool,
    base_lambda: usize,
    n_compound: usize,
    init_sigma: f64,
    round: usize,
    gen_in_round: usize,
    lambda: usize,
    mu: usize,
    weights: Vec<f64>,
    mu_eff: f64,
    c_sigma: f64,
    d_sigma: f64,
    c_c: f64,
    c_1: f64,
    c_mu: f64,
    mean: Vec<f64>,
    sigma: f64,
    p_sigma: Vec<f64>,
    p_c: Vec<f64>,
    c_diag: Vec<f64>,
    c_mat: Vec<f64>,
    b_mat: Vec<f64>,
    d_vec: Vec<f64>,
    inv_sqrt_c: Vec<f64>,
    u_pop: Vec<f64>,
    round_best_score: f64,
    round_best_cv: f64,
    round_has_best: bool,
    round_stale: usize,
}

impl CmaState {
    fn new_round(
        n: usize,
        base_lambda: usize,
        n_compound: usize,
        round: usize,
        init_sigma: f64,
        diagonal: bool,
        mean: Vec<f64>,
    ) -> Self {
        let nf = n as f64;
        let lambda = base_lambda.saturating_mul(1usize << round.min(6)).min(1024);
        let mu = (lambda / 2).max(1);
        let raw_w: Vec<f64> = (0..mu)
            .map(|i| ((mu as f64 + 0.5).ln() - ((i + 1) as f64).ln()).max(0.0))
            .collect();
        let w_sum: f64 = raw_w.iter().sum();
        let weights: Vec<f64> = raw_w.iter().map(|&w| w / w_sum).collect();
        let mu_eff = 1.0 / weights.iter().map(|&w| w * w).sum::<f64>();
        let c_sigma = (mu_eff + 2.0) / (nf + mu_eff + 5.0);
        let d_sigma = 1.0 + 2.0 * (((mu_eff - 1.0) / (nf + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
        let c_c = (4.0 + mu_eff / nf) / (nf + 4.0 + 2.0 * mu_eff / nf);
        let c_1 = 2.0 / ((nf + 1.3).powi(2) + mu_eff);
        let c_mu =
            (2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((nf + 2.0).powi(2) + mu_eff)).min(1.0 - c_1);
        let mat_len = if diagonal { 0 } else { n * n };
        let mut c_mat = vec![0.0f64; mat_len];
        if !diagonal {
            for i in 0..n {
                c_mat[i * n + i] = 1.0;
            }
        }
        Self {
            diagonal,
            base_lambda,
            n_compound,
            init_sigma,
            round,
            gen_in_round: 0,
            lambda,
            mu,
            weights,
            mu_eff,
            c_sigma,
            d_sigma,
            c_c,
            c_1,
            c_mu,
            mean,
            sigma: init_sigma,
            p_sigma: vec![0.0; n],
            p_c: vec![0.0; n],
            c_diag: vec![1.0; n],
            b_mat: c_mat.clone(),
            d_vec: vec![1.0; n],
            inv_sqrt_c: c_mat.clone(),
            c_mat,
            u_pop: Vec::with_capacity(lambda * n),
            round_best_score: f64::NEG_INFINITY,
            round_best_cv: f64::INFINITY,
            round_has_best: false,
            round_stale: 0,
        }
    }

    fn sample_candidates(&mut self, rng: &mut fastrand::Rng, bounds: &[(f64, f64)]) -> Vec<f64> {
        let n = bounds.len();
        self.u_pop.clear();
        let mut pop_buf = Vec::with_capacity(self.lambda * n);
        let mut z_buf = vec![0.0f64; n];
        for _ in 0..self.lambda {
            for zv in &mut z_buf {
                *zv = normal_sample(rng);
            }
            for (i, &(lo, hi)) in bounds.iter().enumerate() {
                let span = (hi - lo).max(1e-30);
                let step = if self.diagonal {
                    self.d_vec[i] * z_buf[i]
                } else {
                    let b_row = &self.b_mat[i * n..(i + 1) * n];
                    let mut s = 0.0;
                    for j in 0..n {
                        s += b_row[j] * self.d_vec[j] * z_buf[j];
                    }
                    s
                };
                let u_val = (self.mean[i] + self.sigma * step).clamp(0.0, 1.0);
                self.u_pop.push(u_val);
                pop_buf.push((lo + span * u_val).clamp(lo, hi));
            }
        }
        pop_buf
    }

    fn update_from_tell(
        &mut self,
        rng: &mut fastrand::Rng,
        bounds: &[(f64, f64)],
        scores: &[f64],
        cvs_opt: Option<&[f64]>,
    ) {
        let n = bounds.len();
        let nf = n as f64;
        let chi_n = nf.sqrt() * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf));
        let cur_lambda = scores.len();
        let mu = self.mu.min(cur_lambda).max(1);

        let mut order: Vec<usize> = (0..cur_lambda).collect();
        order.sort_by(|&a, &b| constraints::cmp_desc(scores, cvs_opt, a, b));
        let best_i = order[0];
        let best_cv = cvs_opt.map(|c| c[best_i]).unwrap_or(0.0);

        let stag_limit = (20 + (30 * n) / self.lambda.max(1)).max(25);
        let mut trigger_restart = false;
        if self.n_compound > 1 {
            if !self.round_has_best
                || constraints::deb_better_tol(
                    scores[best_i],
                    best_cv,
                    self.round_best_score,
                    self.round_best_cv,
                    1e-9,
                )
            {
                self.round_best_score = scores[best_i];
                self.round_best_cv = best_cv;
                self.round_has_best = true;
                self.round_stale = 0;
            } else {
                self.round_stale += 1;
                if self.round_stale >= stag_limit {
                    trigger_restart = true;
                }
            }
        }

        let old_mean = self.mean.clone();
        self.mean.fill(0.0);
        let w_used_sum: f64 = self.weights[..mu].iter().sum();
        for (rank_i, &idx) in order.iter().take(mu).enumerate() {
            let w = self.weights[rank_i] / w_used_sum;
            let row = &self.u_pop[idx * n..(idx + 1) * n];
            for j in 0..n {
                self.mean[j] += w * row[j];
            }
        }

        let mut y_mean = vec![0.0f64; n];
        for j in 0..n {
            y_mean[j] = (self.mean[j] - old_mean[j]) / self.sigma;
        }
        let ps_decay = (1.0 - self.c_sigma).max(0.0);
        let ps_scale = (self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff).sqrt();
        for i in 0..n {
            let inv_y = if self.diagonal {
                y_mean[i] / self.d_vec[i]
            } else {
                let inv_row = &self.inv_sqrt_c[i * n..(i + 1) * n];
                let mut s = 0.0;
                for (j, &ym) in y_mean.iter().enumerate() {
                    s += inv_row[j] * ym;
                }
                s
            };
            self.p_sigma[i] = ps_decay * self.p_sigma[i] + ps_scale * inv_y;
        }
        let ps_norm = self.p_sigma.iter().map(|&v| v * v).sum::<f64>().sqrt();
        let g = self.gen_in_round;
        let h_sig = if ps_norm
            / (1.0 - (1.0 - self.c_sigma).powi(2 * (g as i32 + 1).min(5000)))
                .max(1e-30)
                .sqrt()
            < (1.4 + 2.0 / (nf + 1.0)) * chi_n
        {
            1.0
        } else {
            0.0
        };
        let pc_scale = h_sig * (self.c_c * (2.0 - self.c_c) * self.mu_eff).sqrt();
        for i in 0..n {
            self.p_c[i] = (1.0 - self.c_c) * self.p_c[i] + pc_scale * y_mean[i];
        }

        let c1_corr = (1.0 - h_sig) * self.c_c * (2.0 - self.c_c);
        let c_base = 1.0 - self.c_1 - self.c_mu + self.c_1 * c1_corr;
        if self.diagonal {
            for i in 0..n {
                let mut rank_mu = 0.0;
                for (rank_i, &idx) in order.iter().take(mu).enumerate() {
                    let w = self.weights[rank_i] / w_used_sum;
                    let yi = (self.u_pop[idx * n + i] - old_mean[i]) / self.sigma;
                    rank_mu += w * yi * yi;
                }
                self.c_diag[i] = (c_base * self.c_diag[i]
                    + self.c_1 * self.p_c[i] * self.p_c[i]
                    + self.c_mu * rank_mu)
                    .max(1e-24);
                self.d_vec[i] = self.c_diag[i].sqrt();
            }
        } else {
            let inv_sigma = 1.0 / self.sigma;
            for i in 0..n {
                for j in 0..=i {
                    let mut rank_mu = 0.0;
                    for (rank_i, &idx) in order.iter().take(mu).enumerate() {
                        let w = self.weights[rank_i] / w_used_sum;
                        let base = idx * n;
                        let yi = (self.u_pop[base + i] - old_mean[i]) * inv_sigma;
                        let yj = (self.u_pop[base + j] - old_mean[j]) * inv_sigma;
                        rank_mu += w * yi * yj;
                    }
                    let val = c_base * self.c_mat[i * n + j]
                        + self.c_1 * self.p_c[i] * self.p_c[j]
                        + self.c_mu * rank_mu;
                    self.c_mat[i * n + j] = val;
                    self.c_mat[j * n + i] = val;
                }
            }
        }

        self.sigma = (self.sigma * ((self.c_sigma / self.d_sigma) * (ps_norm / chi_n - 1.0)).exp())
            .clamp(1e-15, 10.0);
        if self.sigma <= 1e-15 {
            trigger_restart = true;
        }

        if !self.diagonal {
            let eigen_freq = (n / 10).max(1);
            if g.is_multiple_of(eigen_freq) {
                let mut eigen_work = self.c_mat.clone();
                let mut evals_buf = vec![0.0f64; n];
                jacobi_eigen_flat(n, &mut eigen_work, &mut self.b_mat, &mut evals_buf);
                for (d, &e) in self.d_vec.iter_mut().zip(evals_buf.iter()) {
                    *d = e.sqrt();
                }
                for i in 0..n {
                    let bi = &self.b_mat[i * n..(i + 1) * n];
                    for j in 0..=i {
                        let bj = &self.b_mat[j * n..(j + 1) * n];
                        let mut s = 0.0;
                        for k in 0..n {
                            s += bi[k] * bj[k] / self.d_vec[k];
                        }
                        self.inv_sqrt_c[i * n + j] = s;
                        self.inv_sqrt_c[j * n + i] = s;
                    }
                }
            }
        }
        if self.n_compound > 1 {
            let max_d = self.d_vec.iter().copied().fold(0.0_f64, f64::max);
            if self.sigma * max_d < 1e-6 * self.init_sigma {
                trigger_restart = true;
            }
        }
        self.gen_in_round += 1;

        if trigger_restart {
            let next_round = if self.n_compound > 1 {
                (self.round + 1).min(self.n_compound - 1)
            } else {
                0
            };
            let new_mean: Vec<f64> = (0..n).map(|_| rng.f64()).collect();
            *self = Self::new_round(
                n,
                self.base_lambda,
                self.n_compound,
                next_round,
                self.init_sigma,
                self.diagonal,
                new_mean,
            );
        }
    }
}

enum ContEngine {
    Ga(GaRealState),
    Pso(PsoState),
    Cma(Box<CmaState>),
}

#[pyclass(module = "gars._core")]
pub struct ContinuousAskTell {
    bounds: Vec<(f64, f64)>,
    n_genes: usize,
    n_pop: usize,
    n_breed: usize,
    n_mutate: usize,
    crossover: String,
    selection: String,
    tournament_k: usize,
    mutation: String,
    mutation_sigma: f64,
    algorithm: String,
    pso_topology: String,
    parallel_threshold: usize,
    minimize: bool,
    eliminate_duplicates: bool,
    tol: f64,
    rng: fastrand::Rng,
    engine: ContEngine,
    generation: usize,
    eval_count: usize,
    pop: Vec<f64>,
    scores: Vec<f64>,
    cvs: Vec<f64>,
    has_c: bool,
    pending: Vec<f64>,
    has_pending: bool,
    best_ind: Vec<f64>,
    has_best: bool,
    best_score: f64,
    best_cv: f64,
    history: Vec<f64>,
}

impl ContinuousAskTell {
    fn validate_and_clamp_rows(&self, rows: &[Vec<f64>], ctx_prefix: &str) -> PyResult<Vec<f64>> {
        let mut flat = Vec::with_capacity(rows.len() * self.n_genes);
        for (i, row) in rows.iter().enumerate() {
            if row.len() != self.n_genes {
                return Err(PyValueError::new_err(format!(
                    "{ctx_prefix}[{i}] has length {}, expected {}",
                    row.len(),
                    self.n_genes
                )));
            }
            for (j, (&val, &(lo, hi))) in row.iter().zip(self.bounds.iter()).enumerate() {
                if !val.is_finite() {
                    return Err(PyValueError::new_err(format!(
                        "{ctx_prefix}[{i}][{j}] must be finite"
                    )));
                }
                flat.push(val.clamp(lo, hi));
            }
        }
        Ok(flat)
    }

    fn encode_bytes(&self) -> Vec<u8> {
        let mut w = BinWriter::new(KIND_CONTINUOUS);
        w.write_bounds(&self.bounds);
        w.write_usize(self.n_pop);
        w.write_usize(self.n_breed);
        w.write_usize(self.n_mutate);
        w.write_str(&self.crossover);
        w.write_str(&self.selection);
        w.write_usize(self.tournament_k);
        w.write_str(&self.mutation);
        w.write_f64(self.mutation_sigma);
        w.write_str(&self.algorithm);
        w.write_str(&self.pso_topology);
        w.write_usize(self.parallel_threshold);
        w.write_bool(self.minimize);
        w.write_bool(self.eliminate_duplicates);
        w.write_f64(self.tol);
        w.write_u64(self.rng.get_seed());
        w.write_usize(self.generation);
        w.write_usize(self.eval_count);
        w.write_f64_slice(&self.pop);
        w.write_f64_slice(&self.scores);
        w.write_f64_slice(&self.cvs);
        w.write_bool(self.has_c);
        w.write_f64_slice(&self.pending);
        w.write_bool(self.has_pending);
        w.write_f64_slice(&self.best_ind);
        w.write_bool(self.has_best);
        w.write_f64(self.best_score);
        w.write_f64(self.best_cv);
        w.write_f64_slice(&self.history);
        match &self.engine {
            ContEngine::Ga(st) => {
                w.write_u8(0);
                w.write_f64_slice(&st.elite_pop);
                w.write_f64_slice(&st.elite_scores);
                w.write_f64_slice(&st.elite_cvs);
            }
            ContEngine::Pso(st) => {
                w.write_u8(1);
                w.write_bool(st.use_lbest);
                w.write_f64_slice(&st.vel);
                w.write_f64_slice(&st.pbest_pos);
                w.write_f64_slice(&st.pbest_scores);
                w.write_f64_slice(&st.pbest_cvs);
                w.write_f64_slice(&st.gbest_pos);
                w.write_f64(st.gbest_score);
                w.write_f64(st.gbest_cv);
                w.write_f64(st.stag_best_score);
                w.write_f64(st.stag_best_cv);
                w.write_usize(st.stag_count);
            }
            ContEngine::Cma(st) => {
                w.write_u8(2);
                w.write_bool(st.diagonal);
                w.write_usize(st.base_lambda);
                w.write_usize(st.n_compound);
                w.write_f64(st.init_sigma);
                w.write_usize(st.round);
                w.write_usize(st.gen_in_round);
                w.write_usize(st.lambda);
                w.write_usize(st.mu);
                w.write_f64_slice(&st.weights);
                w.write_f64(st.mu_eff);
                w.write_f64(st.c_sigma);
                w.write_f64(st.d_sigma);
                w.write_f64(st.c_c);
                w.write_f64(st.c_1);
                w.write_f64(st.c_mu);
                w.write_f64_slice(&st.mean);
                w.write_f64(st.sigma);
                w.write_f64_slice(&st.p_sigma);
                w.write_f64_slice(&st.p_c);
                w.write_f64_slice(&st.c_diag);
                w.write_f64_slice(&st.c_mat);
                w.write_f64_slice(&st.b_mat);
                w.write_f64_slice(&st.d_vec);
                w.write_f64_slice(&st.inv_sqrt_c);
                w.write_f64_slice(&st.u_pop);
                w.write_f64(st.round_best_score);
                w.write_f64(st.round_best_cv);
                w.write_bool(st.round_has_best);
                w.write_usize(st.round_stale);
            }
        }
        w.finish()
    }

    fn decode_bytes(data: &[u8]) -> PyResult<Self> {
        let mut r = BinReader::new(data, KIND_CONTINUOUS)?;
        let bounds = r.read_bounds()?;
        if bounds.is_empty() {
            return BinReader::err();
        }
        let n_genes = bounds.len();
        let n_pop = r.read_usize()?;
        let n_breed = r.read_usize()?;
        let n_mutate = r.read_usize()?;
        let crossover = r.read_str()?;
        let selection = r.read_str()?;
        let tournament_k = r.read_usize()?;
        let mutation = r.read_str()?;
        let mutation_sigma = r.read_f64()?;
        let algorithm = r.read_str()?;
        let pso_topology = r.read_str()?;
        let parallel_threshold = r.read_usize()?;
        let minimize = r.read_bool()?;
        let eliminate_duplicates = r.read_bool()?;
        let tol = r.read_f64()?;
        let rng = fastrand::Rng::with_seed(r.read_u64()?);
        let generation = r.read_usize()?;
        let eval_count = r.read_usize()?;
        let pop = r.read_f64_vec()?;
        let scores = r.read_f64_vec()?;
        let cvs = r.read_f64_vec()?;
        let has_c = r.read_bool()?;
        let pending = r.read_f64_vec()?;
        let has_pending = r.read_bool()?;
        let best_ind = r.read_f64_vec()?;
        let has_best = r.read_bool()?;
        let best_score = r.read_f64()?;
        let best_cv = r.read_f64()?;
        let history = r.read_f64_vec()?;
        let engine = match r.read_u8()? {
            0 => ContEngine::Ga(GaRealState {
                elite_pop: r.read_f64_vec()?,
                elite_scores: r.read_f64_vec()?,
                elite_cvs: r.read_f64_vec()?,
            }),
            1 => ContEngine::Pso(PsoState {
                use_lbest: r.read_bool()?,
                vel: r.read_f64_vec()?,
                pbest_pos: r.read_f64_vec()?,
                pbest_scores: r.read_f64_vec()?,
                pbest_cvs: r.read_f64_vec()?,
                gbest_pos: r.read_f64_vec()?,
                gbest_score: r.read_f64()?,
                gbest_cv: r.read_f64()?,
                stag_best_score: r.read_f64()?,
                stag_best_cv: r.read_f64()?,
                stag_count: r.read_usize()?,
            }),
            2 => ContEngine::Cma(Box::new(CmaState {
                diagonal: r.read_bool()?,
                base_lambda: r.read_usize()?,
                n_compound: r.read_usize()?,
                init_sigma: r.read_f64()?,
                round: r.read_usize()?,
                gen_in_round: r.read_usize()?,
                lambda: r.read_usize()?,
                mu: r.read_usize()?,
                weights: r.read_f64_vec()?,
                mu_eff: r.read_f64()?,
                c_sigma: r.read_f64()?,
                d_sigma: r.read_f64()?,
                c_c: r.read_f64()?,
                c_1: r.read_f64()?,
                c_mu: r.read_f64()?,
                mean: r.read_f64_vec()?,
                sigma: r.read_f64()?,
                p_sigma: r.read_f64_vec()?,
                p_c: r.read_f64_vec()?,
                c_diag: r.read_f64_vec()?,
                c_mat: r.read_f64_vec()?,
                b_mat: r.read_f64_vec()?,
                d_vec: r.read_f64_vec()?,
                inv_sqrt_c: r.read_f64_vec()?,
                u_pop: r.read_f64_vec()?,
                round_best_score: r.read_f64()?,
                round_best_cv: r.read_f64()?,
                round_has_best: r.read_bool()?,
                round_stale: r.read_usize()?,
            })),
            _ => return BinReader::err(),
        };
        r.ensure_eof()?;
        Ok(Self {
            bounds,
            n_genes,
            n_pop,
            n_breed,
            n_mutate,
            crossover,
            selection,
            tournament_k,
            mutation,
            mutation_sigma,
            algorithm,
            pso_topology,
            parallel_threshold,
            minimize,
            eliminate_duplicates,
            tol,
            rng,
            engine,
            generation,
            eval_count,
            pop,
            scores,
            cvs,
            has_c,
            pending,
            has_pending,
            best_ind,
            has_best,
            best_score,
            best_cv,
            history,
        })
    }
}

#[pymethods]
impl ContinuousAskTell {
    #[new]
    #[pyo3(signature = (
        bounds,
        n_pop=1000,
        n_breed=100,
        n_mutate=100,
        n_compound=5,
        crossover="sbx".to_string(),
        selection="elitism".to_string(),
        tournament_k=3,
        mutation="gaussian".to_string(),
        mutation_sigma=0.1,
        algorithm="ga".to_string(),
        pso_topology="gbest".to_string(),
        seed=None,
        parallel_threshold=4096,
        minimize=false,
        eliminate_duplicates=false,
        tol=1e-9,
        initial_population=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        bounds: Vec<(f64, f64)>,
        n_pop: usize,
        n_breed: usize,
        n_mutate: usize,
        n_compound: usize,
        crossover: String,
        selection: String,
        tournament_k: usize,
        mutation: String,
        mutation_sigma: f64,
        algorithm: String,
        pso_topology: String,
        seed: Option<u64>,
        parallel_threshold: usize,
        minimize: bool,
        eliminate_duplicates: bool,
        tol: f64,
        initial_population: Option<Vec<Vec<f64>>>,
    ) -> PyResult<Self> {
        if n_pop == 0 {
            return Err(PyValueError::new_err("n_pop must be >= 1"));
        }
        if bounds.is_empty() {
            return Err(PyValueError::new_err("bounds cannot be empty"));
        }
        for (j, &(lo, hi)) in bounds.iter().enumerate() {
            if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                return Err(PyValueError::new_err(format!(
                    "invalid bounds at index {j}: ({lo}, {hi})"
                )));
            }
        }
        if !matches!(algorithm.as_str(), "ga" | "pso" | "cmaes" | "sep-cmaes") {
            return Err(PyValueError::new_err(format!(
                "Unsupported continuous algorithm: {algorithm:?}"
            )));
        }
        let n_genes = bounds.len();
        let mut rng = make_rng(seed);
        let (engine, pending) = match algorithm.as_str() {
            "cmaes" | "sep-cmaes" => {
                let diagonal = algorithm == "sep-cmaes";
                let base_lambda = n_pop.max(4);
                let init_sigma = mutation_sigma.max(1e-6);
                let has_init = initial_population
                    .as_ref()
                    .is_some_and(|rows| !rows.is_empty());
                let init_mean: Vec<f64> = if has_init {
                    vec![0.5; n_genes]
                } else {
                    (0..n_genes).map(|_| 0.2 + 0.6 * rng.f64()).collect()
                };
                let mut cma = CmaState::new_round(
                    n_genes,
                    base_lambda,
                    n_compound,
                    0,
                    init_sigma,
                    diagonal,
                    init_mean,
                );
                let pend = if has_init {
                    let seeded = seed_real_pop(
                        &mut rng,
                        &bounds,
                        base_lambda,
                        parallel_threshold,
                        initial_population,
                    )?;
                    cma.u_pop.clear();
                    for row in seeded.chunks_exact(n_genes) {
                        for (j, &x) in row.iter().enumerate() {
                            let (lo, hi) = bounds[j];
                            let span = (hi - lo).max(1e-30);
                            cma.u_pop.push(((x - lo) / span).clamp(0.0, 1.0));
                        }
                    }
                    seeded
                } else {
                    cma.sample_candidates(&mut rng, &bounds)
                };
                (ContEngine::Cma(Box::new(cma)), pend)
            }
            "pso" => {
                let pend = seed_real_pop(
                    &mut rng,
                    &bounds,
                    n_pop,
                    parallel_threshold,
                    initial_population,
                )?;
                let n_particles = pend.len() / n_genes;
                let mut vel = vec![0.0f64; n_particles * n_genes];
                for (j, &(lo, hi)) in bounds.iter().enumerate() {
                    let span = 0.2 * (hi - lo);
                    for p in 0..n_particles {
                        vel[p * n_genes + j] = (2.0 * rng.f64() - 1.0) * span;
                    }
                }
                let use_lbest = pso_topology == "lbest" && n_particles >= 3;
                (
                    ContEngine::Pso(PsoState {
                        use_lbest,
                        vel,
                        pbest_pos: vec![],
                        pbest_scores: vec![],
                        pbest_cvs: vec![],
                        gbest_pos: vec![],
                        gbest_score: f64::NEG_INFINITY,
                        gbest_cv: 0.0,
                        stag_best_score: f64::NEG_INFINITY,
                        stag_best_cv: 0.0,
                        stag_count: 0,
                    }),
                    pend,
                )
            }
            _ => {
                let mut pend = seed_real_pop(
                    &mut rng,
                    &bounds,
                    n_pop,
                    parallel_threshold,
                    initial_population,
                )?;
                if eliminate_duplicates {
                    dedup_flat_slice(&mut pend, n_genes, |c| {
                        c.iter().map(|v| (v + 0.0).to_bits()).collect::<Vec<u64>>()
                    });
                }
                (
                    ContEngine::Ga(GaRealState {
                        elite_pop: vec![],
                        elite_scores: vec![],
                        elite_cvs: vec![],
                    }),
                    pend,
                )
            }
        };

        Ok(Self {
            bounds,
            n_genes,
            n_pop,
            n_breed,
            n_mutate,
            crossover,
            selection,
            tournament_k,
            mutation,
            mutation_sigma,
            algorithm,
            pso_topology,
            parallel_threshold,
            minimize,
            eliminate_duplicates,
            tol,
            rng,
            engine,
            generation: 0,
            eval_count: 0,
            pop: vec![],
            scores: vec![],
            cvs: vec![],
            has_c: false,
            pending,
            has_pending: true,
            best_ind: vec![],
            has_best: false,
            best_score: f64::NEG_INFINITY,
            best_cv: 0.0,
            history: vec![],
        })
    }

    fn ask(&mut self) -> Vec<Vec<f64>> {
        if !self.has_pending {
            match &mut self.engine {
                ContEngine::Ga(st) => {
                    let cvs_opt = if self.has_c {
                        Some(self.cvs.as_slice())
                    } else {
                        None
                    };
                    let (mut bred_pop, elite_scores, elite_cvs) = breed_real_pop(
                        &mut self.rng,
                        &self.pop,
                        &self.scores,
                        cvs_opt,
                        &self.bounds,
                        self.n_breed,
                        &self.crossover,
                        &self.selection,
                        self.tournament_k,
                    );
                    let n_elites = elite_scores.len();
                    mutate_real_pop(
                        &mut self.rng,
                        &mut bred_pop,
                        &self.bounds,
                        self.n_mutate,
                        self.mutation_sigma,
                        &self.mutation,
                    );
                    let split = n_elites * self.n_genes;
                    let mut tail = bred_pop[split..].to_vec();
                    bred_pop.truncate(split);
                    if self.eliminate_duplicates {
                        dedup_tail_f64(&bred_pop, &mut tail, self.n_genes);
                    }
                    if tail.is_empty() {
                        tail = create_random_real_pop(
                            &mut self.rng,
                            &self.bounds,
                            self.n_pop.max(1),
                            self.parallel_threshold,
                        );
                    }
                    st.elite_pop = bred_pop;
                    st.elite_scores = elite_scores;
                    st.elite_cvs = elite_cvs;
                    self.pending = tail;
                }
                ContEngine::Pso(st) => {
                    let n_genes = self.n_genes;
                    let n_particles = self.pop.len() / n_genes;
                    let mut next_pos = self.pop.clone();
                    let stag_limit = (25 + 2 * n_genes).max(35);
                    if !st.use_lbest && st.stag_count >= stag_limit && n_particles >= 2 {
                        st.stag_count = 0;
                        next_pos[..n_genes].copy_from_slice(&st.gbest_pos);
                        st.vel[..n_genes].fill(0.0);
                        let half = (n_particles / 2).max(1);
                        for p in 1..n_particles {
                            let base = p * n_genes;
                            let global_explore = p <= half;
                            for (j, &(lo, hi)) in self.bounds.iter().enumerate() {
                                let span = hi - lo;
                                if global_explore {
                                    next_pos[base + j] = lo + self.rng.f64() * span;
                                    st.vel[base + j] = (2.0 * self.rng.f64() - 1.0) * 0.2 * span;
                                } else {
                                    let jitter = (2.0 * self.rng.f64() - 1.0) * 0.05 * span;
                                    next_pos[base + j] = (st.gbest_pos[j] + jitter).clamp(lo, hi);
                                    st.vel[base + j] = (2.0 * self.rng.f64() - 1.0) * 0.05 * span;
                                }
                            }
                        }
                    } else {
                        let w = 0.729;
                        let c1 = 1.49445;
                        let c2 = 1.49445;
                        for p in 0..n_particles {
                            let base = p * n_genes;
                            let best_neighbor = if st.use_lbest {
                                let left = (p + n_particles - 1) % n_particles;
                                let right = (p + 1) % n_particles;
                                let mut bn = left;
                                let bn_cv = if self.has_c { st.pbest_cvs[bn] } else { 0.0 };
                                let p_cv = if self.has_c { st.pbest_cvs[p] } else { 0.0 };
                                if constraints::deb_better(
                                    st.pbest_scores[p],
                                    p_cv,
                                    st.pbest_scores[bn],
                                    bn_cv,
                                ) {
                                    bn = p;
                                }
                                let bn2_cv = if self.has_c { st.pbest_cvs[bn] } else { 0.0 };
                                let r_cv = if self.has_c { st.pbest_cvs[right] } else { 0.0 };
                                if constraints::deb_better(
                                    st.pbest_scores[right],
                                    r_cv,
                                    st.pbest_scores[bn],
                                    bn2_cv,
                                ) {
                                    bn = right;
                                }
                                &st.pbest_pos[bn * n_genes..(bn + 1) * n_genes]
                            } else {
                                st.gbest_pos.as_slice()
                            };
                            for (j, &(lo, hi)) in self.bounds.iter().enumerate() {
                                let r1 = self.rng.f64();
                                let r2 = self.rng.f64();
                                let idx = base + j;
                                let span = hi - lo;
                                let vmax = 0.5 * span;
                                let v_new = (w * st.vel[idx]
                                    + c1 * r1 * (st.pbest_pos[idx] - next_pos[idx])
                                    + c2 * r2 * (best_neighbor[j] - next_pos[idx]))
                                    .clamp(-vmax, vmax);
                                let mut x_new = next_pos[idx] + v_new;
                                let mut v_final = v_new;
                                if x_new < lo {
                                    x_new = (2.0 * lo - x_new).clamp(lo, hi);
                                    v_final = -0.5 * v_new;
                                } else if x_new > hi {
                                    x_new = (2.0 * hi - x_new).clamp(lo, hi);
                                    v_final = -0.5 * v_new;
                                }
                                st.vel[idx] = v_final;
                                next_pos[idx] = x_new;
                            }
                        }
                    }
                    self.pending = next_pos;
                }
                ContEngine::Cma(cma) => {
                    self.pending = cma.sample_candidates(&mut self.rng, &self.bounds);
                }
            }
            self.has_pending = true;
        }
        self.pending
            .chunks_exact(self.n_genes)
            .map(|c| c.to_vec())
            .collect()
    }

    #[pyo3(signature = (scores, constraint_violations=None, *, candidates=None))]
    fn tell(
        &mut self,
        scores: &Bound<'_, PyAny>,
        constraint_violations: Option<&Bound<'_, PyAny>>,
        candidates: Option<Vec<Vec<f64>>>,
    ) -> PyResult<()> {
        if !self.has_pending {
            return Err(PyValueError::new_err("Call ask() before tell()"));
        }
        let n_pending = self.pending.len() / self.n_genes;
        if let Some(cands) = candidates {
            if cands.len() != n_pending {
                return Err(PyValueError::new_err(format!(
                    "candidates length ({}) must match pending batch size ({n_pending})",
                    cands.len()
                )));
            }
            self.pending = self.validate_and_clamp_rows(&cands, "candidates")?;
            if let ContEngine::Cma(cma) = &mut self.engine {
                cma.u_pop.clear();
                for row in self.pending.chunks_exact(self.n_genes) {
                    for (j, &x) in row.iter().enumerate() {
                        let (lo, hi) = self.bounds[j];
                        let span = (hi - lo).max(1e-30);
                        cma.u_pop.push(((x - lo) / span).clamp(0.0, 1.0));
                    }
                }
            }
        }
        let mut sc = extract_f64_vec(scores)?;
        if sc.len() != n_pending {
            return Err(PyValueError::new_err(format!(
                "tell() expected {n_pending} scores, got {}",
                sc.len()
            )));
        }
        if self.minimize {
            for s in &mut sc {
                *s = -*s;
            }
        }
        let pend_cvs_opt = extract_tell_cvs(constraint_violations, n_pending)?;
        let newly_constrained = pend_cvs_opt.is_some() && !self.has_c;
        if newly_constrained {
            self.has_c = true;
        }

        match &mut self.engine {
            ContEngine::Ga(st) => {
                if newly_constrained {
                    st.elite_cvs = vec![0.0; st.elite_scores.len()];
                }
                let mut new_pop = std::mem::take(&mut st.elite_pop);
                new_pop.extend_from_slice(&self.pending);
                let mut new_scores = std::mem::take(&mut st.elite_scores);
                new_scores.extend_from_slice(&sc);
                let mut new_cvs = std::mem::take(&mut st.elite_cvs);
                if self.has_c {
                    match pend_cvs_opt {
                        Some(c) => new_cvs.extend_from_slice(&c),
                        None => new_cvs.resize(new_scores.len(), 0.0),
                    }
                } else {
                    new_cvs.clear();
                }
                self.pop = new_pop;
                self.scores = new_scores;
                self.cvs = new_cvs;
            }
            ContEngine::Pso(st) => {
                let cur_cvs = if self.has_c {
                    pend_cvs_opt.unwrap_or_else(|| vec![0.0; n_pending])
                } else {
                    vec![]
                };
                if st.pbest_pos.is_empty() {
                    st.pbest_pos = self.pending.clone();
                    st.pbest_scores = sc.clone();
                    st.pbest_cvs = cur_cvs.clone();
                    let cvs_ref = if self.has_c {
                        Some(st.pbest_cvs.as_slice())
                    } else {
                        None
                    };
                    let gbest_idx = constraints::best_index(&st.pbest_scores, cvs_ref).unwrap_or(0);
                    st.gbest_pos = st.pbest_pos
                        [gbest_idx * self.n_genes..(gbest_idx + 1) * self.n_genes]
                        .to_vec();
                    st.gbest_score = st.pbest_scores[gbest_idx];
                    st.gbest_cv = if self.has_c {
                        st.pbest_cvs[gbest_idx]
                    } else {
                        0.0
                    };
                    st.stag_best_score = st.gbest_score;
                    st.stag_best_cv = st.gbest_cv;
                } else {
                    if newly_constrained && st.pbest_cvs.len() != n_pending {
                        st.pbest_cvs = vec![0.0; n_pending];
                    }
                    for p in 0..n_pending {
                        let cur_s = sc[p];
                        let cur_cv = if self.has_c { cur_cvs[p] } else { 0.0 };
                        let pb_cv = if self.has_c { st.pbest_cvs[p] } else { 0.0 };
                        if constraints::deb_better(cur_s, cur_cv, st.pbest_scores[p], pb_cv) {
                            st.pbest_scores[p] = cur_s;
                            let base = p * self.n_genes;
                            st.pbest_pos[base..base + self.n_genes]
                                .copy_from_slice(&self.pending[base..base + self.n_genes]);
                            if self.has_c {
                                st.pbest_cvs[p] = cur_cv;
                            }
                            if constraints::deb_better(cur_s, cur_cv, st.gbest_score, st.gbest_cv) {
                                st.gbest_score = cur_s;
                                st.gbest_cv = cur_cv;
                                st.gbest_pos
                                    .copy_from_slice(&self.pending[base..base + self.n_genes]);
                            }
                        }
                    }
                    let stag_tol = self.tol.max(1e-9);
                    if constraints::deb_better_tol(
                        st.gbest_score,
                        st.gbest_cv,
                        st.stag_best_score,
                        st.stag_best_cv,
                        stag_tol,
                    ) {
                        st.stag_best_score = st.gbest_score;
                        st.stag_best_cv = st.gbest_cv;
                        st.stag_count = 0;
                    } else {
                        st.stag_count += 1;
                    }
                }
                self.pop = st.pbest_pos.clone();
                self.scores = st.pbest_scores.clone();
                self.cvs = st.pbest_cvs.clone();
            }
            ContEngine::Cma(cma) => {
                let cur_cvs = if self.has_c {
                    pend_cvs_opt.unwrap_or_else(|| vec![0.0; n_pending])
                } else {
                    vec![]
                };
                let cvs_ref = if self.has_c {
                    Some(cur_cvs.as_slice())
                } else {
                    None
                };
                if self.generation == 0 && !self.pending.is_empty() {
                    if let Some(best_i) = constraints::best_index(&sc, cvs_ref) {
                        for (j, &(lo, hi)) in self.bounds.iter().enumerate() {
                            let span = (hi - lo).max(1e-30);
                            cma.mean[j] = ((self.pending[best_i * self.n_genes + j] - lo) / span)
                                .clamp(0.0, 1.0);
                        }
                    }
                }
                cma.update_from_tell(&mut self.rng, &self.bounds, &sc, cvs_ref);
                self.pop = self.pending.clone();
                self.scores = sc;
                self.cvs = cur_cvs;
            }
        }

        let cvs_ref = if self.has_c {
            Some(self.cvs.as_slice())
        } else {
            None
        };
        if let Some(idx) = constraints::best_index(&self.scores, cvs_ref) {
            let cand_s = self.scores[idx];
            let cand_cv = cvs_ref.map(|c| c[idx]).unwrap_or(0.0);
            if !self.has_best
                || constraints::deb_better(cand_s, cand_cv, self.best_score, self.best_cv)
            {
                self.best_score = cand_s;
                self.best_cv = cand_cv;
                self.best_ind = self.pop[idx * self.n_genes..(idx + 1) * self.n_genes].to_vec();
                self.has_best = true;
            }
        }
        if matches!(self.engine, ContEngine::Cma(_)) && self.has_best && !self.pop.is_empty() {
            self.pop[..self.n_genes].copy_from_slice(&self.best_ind);
            self.scores[0] = self.best_score;
            if self.has_c {
                self.cvs[0] = self.best_cv;
            }
        }
        if self.has_best {
            self.history.push(if self.minimize {
                -self.best_score
            } else {
                self.best_score
            });
        }
        self.pending.clear();
        self.has_pending = false;
        self.generation += 1;
        self.eval_count += n_pending;
        Ok(())
    }

    #[getter]
    fn generation(&self) -> usize {
        self.generation
    }

    #[getter]
    fn eval_count(&self) -> usize {
        self.eval_count
    }

    #[getter]
    fn population(&self) -> Vec<Vec<f64>> {
        self.pop
            .chunks_exact(self.n_genes)
            .map(|c| c.to_vec())
            .collect()
    }

    #[getter]
    fn scores(&self) -> Vec<f64> {
        if self.minimize {
            self.scores.iter().map(|&s| -s).collect()
        } else {
            self.scores.clone()
        }
    }

    #[getter]
    fn constraint_violations(&self) -> Option<Vec<f64>> {
        if self.has_c {
            Some(self.cvs.clone())
        } else {
            None
        }
    }

    #[getter]
    fn best_score(&self) -> Option<f64> {
        if !self.has_best {
            None
        } else {
            Some(if self.minimize {
                -self.best_score
            } else {
                self.best_score
            })
        }
    }

    #[getter]
    fn best_individual(&self) -> Option<Vec<f64>> {
        if !self.has_best {
            None
        } else {
            Some(self.best_ind.clone())
        }
    }

    #[getter]
    fn is_feasible(&self) -> bool {
        if !self.has_best {
            return false;
        }
        !self.has_c || (!self.best_cv.is_nan() && self.best_cv <= 0.0)
    }

    #[getter]
    fn history(&self) -> Vec<f64> {
        self.history.clone()
    }

    fn result(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if !self.has_best {
            return Err(PyValueError::new_err(
                "No evaluations recorded yet; call ask() and tell() before result()",
            ));
        }
        let cls = py.import("gars.solver")?.getattr("ContinuousResult")?;
        let obj = cls.call1((
            self.population(),
            self.scores(),
            self.constraint_violations(),
            self.history(),
            self.minimize,
        ))?;
        Ok(obj.unbind())
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.encode_bytes())
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Self::decode_bytes(data)
    }

    #[allow(clippy::type_complexity)]
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let py = slf.py();
        let from_bytes = py.import("gars._core")?.getattr("_unpickle_ask_tell")?;
        let bytes = PyBytes::new(py, &slf.borrow().encode_bytes());
        Ok((from_bytes, (bytes,)))
    }
}

#[pyclass(module = "gars._core")]
pub struct MixedAskTell {
    vars: Vec<VarKind>,
    n_genes: usize,
    n_pop: usize,
    n_breed: usize,
    n_mutate: usize,
    crossover: String,
    selection: String,
    tournament_k: usize,
    mutation: String,
    mutation_sigma: f64,
    parallel_threshold: usize,
    minimize: bool,
    eliminate_duplicates: bool,
    rng: fastrand::Rng,
    generation: usize,
    eval_count: usize,
    pop: Vec<f64>,
    scores: Vec<f64>,
    cvs: Vec<f64>,
    has_c: bool,
    elite_pop: Vec<f64>,
    elite_scores: Vec<f64>,
    elite_cvs: Vec<f64>,
    pending: Vec<f64>,
    has_pending: bool,
    best_ind: Vec<f64>,
    has_best: bool,
    best_score: f64,
    best_cv: f64,
    history: Vec<f64>,
}

impl MixedAskTell {
    fn encode_bytes(&self) -> Vec<u8> {
        let mut w = BinWriter::new(KIND_MIXED);
        w.write_vars(&self.vars);
        w.write_usize(self.n_pop);
        w.write_usize(self.n_breed);
        w.write_usize(self.n_mutate);
        w.write_str(&self.crossover);
        w.write_str(&self.selection);
        w.write_usize(self.tournament_k);
        w.write_str(&self.mutation);
        w.write_f64(self.mutation_sigma);
        w.write_usize(self.parallel_threshold);
        w.write_bool(self.minimize);
        w.write_bool(self.eliminate_duplicates);
        w.write_u64(self.rng.get_seed());
        w.write_usize(self.generation);
        w.write_usize(self.eval_count);
        w.write_f64_slice(&self.pop);
        w.write_f64_slice(&self.scores);
        w.write_f64_slice(&self.cvs);
        w.write_bool(self.has_c);
        w.write_f64_slice(&self.elite_pop);
        w.write_f64_slice(&self.elite_scores);
        w.write_f64_slice(&self.elite_cvs);
        w.write_f64_slice(&self.pending);
        w.write_bool(self.has_pending);
        w.write_f64_slice(&self.best_ind);
        w.write_bool(self.has_best);
        w.write_f64(self.best_score);
        w.write_f64(self.best_cv);
        w.write_f64_slice(&self.history);
        w.finish()
    }

    fn decode_bytes(data: &[u8]) -> PyResult<Self> {
        let mut r = BinReader::new(data, KIND_MIXED)?;
        let vars = r.read_vars()?;
        let n_genes = vars.len();
        let n_pop = r.read_usize()?;
        let n_breed = r.read_usize()?;
        let n_mutate = r.read_usize()?;
        let crossover = r.read_str()?;
        let selection = r.read_str()?;
        let tournament_k = r.read_usize()?;
        let mutation = r.read_str()?;
        let mutation_sigma = r.read_f64()?;
        let parallel_threshold = r.read_usize()?;
        let minimize = r.read_bool()?;
        let eliminate_duplicates = r.read_bool()?;
        let rng = fastrand::Rng::with_seed(r.read_u64()?);
        let generation = r.read_usize()?;
        let eval_count = r.read_usize()?;
        let pop = r.read_f64_vec()?;
        let scores = r.read_f64_vec()?;
        let cvs = r.read_f64_vec()?;
        let has_c = r.read_bool()?;
        let elite_pop = r.read_f64_vec()?;
        let elite_scores = r.read_f64_vec()?;
        let elite_cvs = r.read_f64_vec()?;
        let pending = r.read_f64_vec()?;
        let has_pending = r.read_bool()?;
        let best_ind = r.read_f64_vec()?;
        let has_best = r.read_bool()?;
        let best_score = r.read_f64()?;
        let best_cv = r.read_f64()?;
        let history = r.read_f64_vec()?;
        r.ensure_eof()?;
        Ok(Self {
            vars,
            n_genes,
            n_pop,
            n_breed,
            n_mutate,
            crossover,
            selection,
            tournament_k,
            mutation,
            mutation_sigma,
            parallel_threshold,
            minimize,
            eliminate_duplicates,
            rng,
            generation,
            eval_count,
            pop,
            scores,
            cvs,
            has_c,
            elite_pop,
            elite_scores,
            elite_cvs,
            pending,
            has_pending,
            best_ind,
            has_best,
            best_score,
            best_cv,
            history,
        })
    }
}

#[pymethods]
impl MixedAskTell {
    #[new]
    #[pyo3(signature = (
        variables,
        n_pop=1000,
        n_breed=100,
        n_mutate=100,
        crossover="sbx".to_string(),
        selection="elitism".to_string(),
        tournament_k=3,
        mutation="gaussian".to_string(),
        mutation_sigma=0.1,
        seed=None,
        parallel_threshold=4096,
        minimize=false,
        eliminate_duplicates=false,
        initial_population=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        variables: Vec<Bound<'_, PyAny>>,
        n_pop: usize,
        n_breed: usize,
        n_mutate: usize,
        crossover: String,
        selection: String,
        tournament_k: usize,
        mutation: String,
        mutation_sigma: f64,
        seed: Option<u64>,
        parallel_threshold: usize,
        minimize: bool,
        eliminate_duplicates: bool,
        initial_population: Option<Vec<Vec<f64>>>,
    ) -> PyResult<Self> {
        if n_pop == 0 {
            return Err(PyValueError::new_err("n_pop must be >= 1"));
        }
        let vars = parse_variables(variables)?;
        let n_genes = vars.len();
        let mut rng = make_rng(seed);
        let mut pending = seed_mixed_pop(
            &mut rng,
            &vars,
            n_pop,
            parallel_threshold,
            initial_population,
        )?;
        if eliminate_duplicates {
            dedup_flat_slice(&mut pending, n_genes, |c| {
                c.iter().map(|v| (v + 0.0).to_bits()).collect::<Vec<u64>>()
            });
        }
        Ok(Self {
            vars,
            n_genes,
            n_pop,
            n_breed,
            n_mutate,
            crossover,
            selection,
            tournament_k,
            mutation,
            mutation_sigma,
            parallel_threshold,
            minimize,
            eliminate_duplicates,
            rng,
            generation: 0,
            eval_count: 0,
            pop: vec![],
            scores: vec![],
            cvs: vec![],
            has_c: false,
            elite_pop: vec![],
            elite_scores: vec![],
            elite_cvs: vec![],
            pending,
            has_pending: true,
            best_ind: vec![],
            has_best: false,
            best_score: f64::NEG_INFINITY,
            best_cv: 0.0,
            history: vec![],
        })
    }

    fn ask(&mut self, py: Python<'_>) -> PyResult<Vec<Py<PyList>>> {
        if !self.has_pending {
            let cvs_opt = if self.has_c {
                Some(self.cvs.as_slice())
            } else {
                None
            };
            let (mut bred_pop, elite_scores, elite_cvs) = breed_mixed_pop(
                &mut self.rng,
                &self.pop,
                &self.scores,
                cvs_opt,
                &self.vars,
                self.n_breed,
                &self.crossover,
                &self.selection,
                self.tournament_k,
            );
            let n_elites = elite_scores.len();
            mutate_mixed_pop(
                &mut self.rng,
                &mut bred_pop,
                &self.vars,
                self.n_mutate,
                self.mutation_sigma,
                &self.mutation,
            );
            let split = n_elites * self.n_genes;
            let mut tail = bred_pop[split..].to_vec();
            bred_pop.truncate(split);
            if self.eliminate_duplicates {
                dedup_tail_f64(&bred_pop, &mut tail, self.n_genes);
            }
            if tail.is_empty() {
                tail = create_random_mixed_pop(
                    &mut self.rng,
                    &self.vars,
                    self.n_pop.max(1),
                    self.parallel_threshold,
                );
            }
            self.elite_pop = bred_pop;
            self.elite_scores = elite_scores;
            self.elite_cvs = elite_cvs;
            self.pending = tail;
            self.has_pending = true;
        }
        pop_to_py(py, &self.vars, &self.pending)
    }

    #[pyo3(signature = (scores, constraint_violations=None, *, candidates=None))]
    fn tell(
        &mut self,
        scores: &Bound<'_, PyAny>,
        constraint_violations: Option<&Bound<'_, PyAny>>,
        candidates: Option<Vec<Vec<f64>>>,
    ) -> PyResult<()> {
        if !self.has_pending {
            return Err(PyValueError::new_err("Call ask() before tell()"));
        }
        let n_pending = self.pending.len() / self.n_genes;
        if let Some(cands) = candidates {
            if cands.len() != n_pending {
                return Err(PyValueError::new_err(format!(
                    "candidates length ({}) must match pending batch size ({n_pending})",
                    cands.len()
                )));
            }
            let mut flat = Vec::with_capacity(n_pending * self.n_genes);
            for (i, row) in cands.iter().enumerate() {
                if row.len() != self.n_genes {
                    return Err(PyValueError::new_err(format!(
                        "candidates[{i}] has length {}, expected {}",
                        row.len(),
                        self.n_genes
                    )));
                }
                let ctx = format!("candidates[{i}]");
                for (j, &val) in row.iter().enumerate() {
                    flat.push(coerce_mixed_gene(val, &self.vars[j], &ctx, j)?);
                }
            }
            self.pending = flat;
        }
        let mut sc = extract_f64_vec(scores)?;
        if sc.len() != n_pending {
            return Err(PyValueError::new_err(format!(
                "tell() expected {n_pending} scores, got {}",
                sc.len()
            )));
        }
        if self.minimize {
            for s in &mut sc {
                *s = -*s;
            }
        }
        let pend_cvs_opt = extract_tell_cvs(constraint_violations, n_pending)?;
        if pend_cvs_opt.is_some() && !self.has_c {
            self.has_c = true;
            let n_el = self.elite_scores.len();
            if self.elite_cvs.len() != n_el {
                self.elite_cvs = vec![0.0; n_el];
            }
        }
        let mut new_pop = std::mem::take(&mut self.elite_pop);
        new_pop.extend_from_slice(&self.pending);
        let mut new_scores = std::mem::take(&mut self.elite_scores);
        new_scores.extend_from_slice(&sc);
        let mut new_cvs = std::mem::take(&mut self.elite_cvs);
        if self.has_c {
            match pend_cvs_opt {
                Some(c) => new_cvs.extend_from_slice(&c),
                None => new_cvs.resize(new_scores.len(), 0.0),
            }
        } else {
            new_cvs.clear();
        }
        let cvs_ref = if self.has_c {
            Some(new_cvs.as_slice())
        } else {
            None
        };
        if let Some(idx) = constraints::best_index(&new_scores, cvs_ref) {
            let cand_s = new_scores[idx];
            let cand_cv = cvs_ref.map(|c| c[idx]).unwrap_or(0.0);
            if !self.has_best
                || constraints::deb_better(cand_s, cand_cv, self.best_score, self.best_cv)
            {
                self.best_score = cand_s;
                self.best_cv = cand_cv;
                self.best_ind = new_pop[idx * self.n_genes..(idx + 1) * self.n_genes].to_vec();
                self.has_best = true;
            }
        }
        if self.has_best {
            self.history.push(if self.minimize {
                -self.best_score
            } else {
                self.best_score
            });
        }
        self.pop = new_pop;
        self.scores = new_scores;
        self.cvs = new_cvs;
        self.pending.clear();
        self.has_pending = false;
        self.generation += 1;
        self.eval_count += n_pending;
        Ok(())
    }

    #[getter]
    fn generation(&self) -> usize {
        self.generation
    }

    #[getter]
    fn eval_count(&self) -> usize {
        self.eval_count
    }

    #[getter]
    fn population(&self, py: Python<'_>) -> PyResult<Vec<Py<PyList>>> {
        pop_to_py(py, &self.vars, &self.pop)
    }

    #[getter]
    fn scores(&self) -> Vec<f64> {
        if self.minimize {
            self.scores.iter().map(|&s| -s).collect()
        } else {
            self.scores.clone()
        }
    }

    #[getter]
    fn constraint_violations(&self) -> Option<Vec<f64>> {
        if self.has_c {
            Some(self.cvs.clone())
        } else {
            None
        }
    }

    #[getter]
    fn best_score(&self) -> Option<f64> {
        if !self.has_best {
            None
        } else {
            Some(if self.minimize {
                -self.best_score
            } else {
                self.best_score
            })
        }
    }

    #[getter]
    fn best_individual(&self, py: Python<'_>) -> PyResult<Option<Py<PyList>>> {
        if !self.has_best {
            Ok(None)
        } else {
            Ok(Some(ind_to_py(py, &self.vars, &self.best_ind)?))
        }
    }

    #[getter]
    fn is_feasible(&self) -> bool {
        if !self.has_best {
            return false;
        }
        !self.has_c || (!self.best_cv.is_nan() && self.best_cv <= 0.0)
    }

    #[getter]
    fn history(&self) -> Vec<f64> {
        self.history.clone()
    }

    fn result(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if !self.has_best {
            return Err(PyValueError::new_err(
                "No evaluations recorded yet; call ask() and tell() before result()",
            ));
        }
        let cls = py.import("gars.solver")?.getattr("MixedResult")?;
        let obj = cls.call1((
            self.population(py)?,
            self.scores(),
            self.constraint_violations(),
            self.history(),
            self.minimize,
        ))?;
        Ok(obj.unbind())
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.encode_bytes())
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Self::decode_bytes(data)
    }

    #[allow(clippy::type_complexity)]
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let py = slf.py();
        let from_bytes = py.import("gars._core")?.getattr("_unpickle_ask_tell")?;
        let bytes = PyBytes::new(py, &slf.borrow().encode_bytes());
        Ok((from_bytes, (bytes,)))
    }
}

struct MultiCommon {
    algorithm: String,
    n_partitions: usize,
    n_pop: usize,
    n_breed: usize,
    n_mutate: usize,
    minimize: bool,
    eliminate_duplicates: bool,
    generation: usize,
    eval_count: usize,
    n_obj: usize,
    objs: Vec<Vec<f64>>,
    cvs: Vec<f64>,
    has_c: bool,
    ranks: Vec<usize>,
    crowd: Vec<f64>,
    ref_points: Option<Vec<Vec<f64>>>,
    weights: Vec<Vec<f64>>,
    neighbors: Vec<Vec<usize>>,
    ideal: Vec<f64>,
    sub_order: Vec<usize>,
}

impl MultiCommon {
    fn new(
        algorithm: String,
        n_partitions: usize,
        n_pop: usize,
        n_breed: usize,
        n_mutate: usize,
        minimize: bool,
        eliminate_duplicates: bool,
    ) -> PyResult<Self> {
        if !matches!(algorithm.as_str(), "nsga2" | "nsga3" | "moead") {
            return Err(PyValueError::new_err(format!(
                "Unsupported multi-objective algorithm: {algorithm:?}"
            )));
        }
        if n_partitions == 0 {
            return Err(PyValueError::new_err("n_partitions must be >= 1"));
        }
        Ok(Self {
            algorithm,
            n_partitions,
            n_pop,
            n_breed,
            n_mutate,
            minimize,
            eliminate_duplicates,
            generation: 0,
            eval_count: 0,
            n_obj: 0,
            objs: vec![],
            cvs: vec![],
            has_c: false,
            ranks: vec![],
            crowd: vec![],
            ref_points: None,
            weights: vec![],
            neighbors: vec![],
            ideal: vec![],
            sub_order: vec![],
        })
    }

    fn write_to(&self, w: &mut BinWriter) {
        w.write_str(&self.algorithm);
        w.write_usize(self.n_partitions);
        w.write_usize(self.n_pop);
        w.write_usize(self.n_breed);
        w.write_usize(self.n_mutate);
        w.write_bool(self.minimize);
        w.write_bool(self.eliminate_duplicates);
        w.write_usize(self.generation);
        w.write_usize(self.eval_count);
        w.write_usize(self.n_obj);
        w.write_f64_mat(&self.objs);
        w.write_f64_slice(&self.cvs);
        w.write_bool(self.has_c);
        w.write_usize_slice(&self.ranks);
        w.write_f64_slice(&self.crowd);
        match &self.ref_points {
            Some(rp) => {
                w.write_bool(true);
                w.write_f64_mat(rp);
            }
            None => w.write_bool(false),
        }
        w.write_f64_mat(&self.weights);
        w.write_usize_mat(&self.neighbors);
        w.write_f64_slice(&self.ideal);
        w.write_usize_slice(&self.sub_order);
    }

    fn read_from(r: &mut BinReader<'_>) -> PyResult<Self> {
        let algorithm = r.read_str()?;
        let n_partitions = r.read_usize()?;
        let n_pop = r.read_usize()?;
        let n_breed = r.read_usize()?;
        let n_mutate = r.read_usize()?;
        let minimize = r.read_bool()?;
        let eliminate_duplicates = r.read_bool()?;
        let generation = r.read_usize()?;
        let eval_count = r.read_usize()?;
        let n_obj = r.read_usize()?;
        let objs = r.read_f64_mat()?;
        let cvs = r.read_f64_vec()?;
        let has_c = r.read_bool()?;
        let ranks = r.read_usize_vec()?;
        let crowd = r.read_f64_vec()?;
        let ref_points = if r.read_bool()? {
            Some(r.read_f64_mat()?)
        } else {
            None
        };
        let weights = r.read_f64_mat()?;
        let neighbors = r.read_usize_mat()?;
        let ideal = r.read_f64_vec()?;
        let sub_order = r.read_usize_vec()?;
        Ok(Self {
            algorithm,
            n_partitions,
            n_pop,
            n_breed,
            n_mutate,
            minimize,
            eliminate_duplicates,
            generation,
            eval_count,
            n_obj,
            objs,
            cvs,
            has_c,
            ranks,
            crowd,
            ref_points,
            weights,
            neighbors,
            ideal,
            sub_order,
        })
    }

    fn external_objectives(&self) -> Vec<Vec<f64>> {
        if self.minimize {
            self.objs
                .iter()
                .map(|row| row.iter().map(|&v| -v).collect())
                .collect()
        } else {
            self.objs.clone()
        }
    }

    fn front_indices(&self) -> Vec<usize> {
        self.ranks
            .iter()
            .enumerate()
            .filter_map(|(i, &rk)| {
                let cv_ok = !self.has_c || (!self.cvs[i].is_nan() && self.cvs[i] <= 0.0);
                let obj_ok = !self.objs[i].iter().any(|v| v.is_nan());
                if rk == 0 && cv_ok && obj_ok {
                    Some(i)
                } else {
                    None
                }
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_tell<T: Copy, F: Fn(&[T], &[T]) -> bool>(
        &mut self,
        rng: &mut fastrand::Rng,
        pop: &mut Vec<T>,
        pending: &[T],
        n_genes: usize,
        mut off_objs: Vec<Vec<f64>>,
        pend_cvs_opt: Option<Vec<f64>>,
        eq_ind: F,
    ) -> PyResult<()> {
        let n_pending = pending.len() / n_genes;
        if off_objs.len() != n_pending {
            return Err(PyValueError::new_err(format!(
                "tell() expected {n_pending} objective rows, got {}",
                off_objs.len()
            )));
        }
        let expected_m = if self.generation == 0 {
            None
        } else {
            Some(self.n_obj)
        };
        let m = validate_objectives(&off_objs, expected_m)?;
        if self.minimize {
            negate_objs(&mut off_objs);
        }
        if pend_cvs_opt.is_some() && !self.has_c {
            self.has_c = true;
            if self.cvs.len() != self.objs.len() {
                self.cvs = vec![0.0; self.objs.len()];
            }
        }
        let off_cvs = if self.has_c {
            pend_cvs_opt.unwrap_or_else(|| vec![0.0; n_pending])
        } else {
            vec![]
        };

        if self.generation == 0 {
            self.n_obj = m;
            self.ref_points = build_ref_points(&self.algorithm, m, self.n_partitions)?;
            *pop = pending.to_vec();
            self.objs = off_objs;
            self.cvs = off_cvs;
            if self.algorithm == "moead" {
                let init_n = (pop.len() / n_genes).max(1);
                let (w, nb) = moead_weights_and_neighbors(rng, init_n, m);
                self.weights = w;
                self.neighbors = nb;
                self.ideal = moead_init_ideal(&self.objs, &self.cvs, m);
            }
            let cvs_ref = if self.has_c {
                Some(self.cvs.as_slice())
            } else {
                None
            };
            let (ranks, crowd) =
                compute_ranks_and_crowd(&self.objs, cvs_ref, self.algorithm == "nsga2");
            self.ranks = ranks;
            self.crowd = crowd;
        } else if self.algorithm == "moead" {
            moead_replace_neighbors(
                rng,
                pop,
                &mut self.objs,
                &mut self.cvs,
                pending,
                &off_objs,
                &off_cvs,
                &self.sub_order,
                n_genes,
                &self.weights,
                &self.neighbors,
                &mut self.ideal,
                self.has_c,
                self.eliminate_duplicates,
                eq_ind,
            );
            let cvs_ref = if self.has_c {
                Some(self.cvs.as_slice())
            } else {
                None
            };
            let (ranks, crowd) = compute_ranks_and_crowd(&self.objs, cvs_ref, false);
            self.ranks = ranks;
            self.crowd = crowd;
        } else {
            let mut combined_pop = pop.clone();
            combined_pop.extend_from_slice(pending);
            let mut combined_objs = self.objs.clone();
            combined_objs.extend(off_objs);
            let mut combined_cvs = if self.has_c {
                let mut c = self.cvs.clone();
                c.extend_from_slice(&off_cvs);
                c
            } else {
                vec![]
            };
            if self.eliminate_duplicates {
                let total = combined_objs.len();
                let mut keep_idx = Vec::with_capacity(total);
                for i in 0..total {
                    let cand = &combined_pop[i * n_genes..(i + 1) * n_genes];
                    if !keep_idx.iter().any(|&k: &usize| {
                        eq_ind(&combined_pop[k * n_genes..(k + 1) * n_genes], cand)
                    }) {
                        keep_idx.push(i);
                    }
                }
                let mut dp = Vec::with_capacity(keep_idx.len() * n_genes);
                let mut do_vec = Vec::with_capacity(keep_idx.len());
                let mut dc = Vec::with_capacity(if self.has_c { keep_idx.len() } else { 0 });
                for idx in keep_idx {
                    dp.extend_from_slice(&combined_pop[idx * n_genes..(idx + 1) * n_genes]);
                    do_vec.push(combined_objs[idx].clone());
                    if self.has_c {
                        dc.push(combined_cvs[idx]);
                    }
                }
                combined_pop = dp;
                combined_objs = do_vec;
                combined_cvs = dc;
            }
            let cvs_ref = if self.has_c {
                Some(combined_cvs.as_slice())
            } else {
                None
            };
            let n_keep = self.n_pop.min(combined_objs.len());
            let (kept, k_ranks, k_crowd) = select_nsga_survivors(
                rng,
                &combined_objs,
                cvs_ref,
                n_keep,
                self.ref_points.as_deref(),
            );
            let mut next_pop = Vec::with_capacity(kept.len() * n_genes);
            let mut next_objs = Vec::with_capacity(kept.len());
            let mut next_cvs = Vec::with_capacity(if self.has_c { kept.len() } else { 0 });
            for &idx in &kept {
                next_pop.extend_from_slice(&combined_pop[idx * n_genes..(idx + 1) * n_genes]);
                next_objs.push(combined_objs[idx].clone());
                if self.has_c {
                    next_cvs.push(combined_cvs[idx]);
                }
            }
            *pop = next_pop;
            self.objs = next_objs;
            self.cvs = next_cvs;
            self.ranks = k_ranks;
            self.crowd = k_crowd;
        }
        self.generation += 1;
        self.eval_count += n_pending;
        Ok(())
    }
}

#[pyclass(module = "gars._core")]
pub struct DiscreteMultiAskTell {
    slots: Vec<Vec<i64>>,
    domain: SlotDomain,
    n_genes: usize,
    unique: bool,
    crossover: String,
    max_swaps: usize,
    parallel_threshold: usize,
    rng: fastrand::Rng,
    pop: Vec<i64>,
    pending: Vec<i64>,
    has_pending: bool,
    common: MultiCommon,
}

impl DiscreteMultiAskTell {
    fn encode_bytes(&self) -> Vec<u8> {
        let mut w = BinWriter::new(KIND_DISCRETE_MULTI);
        w.write_i64_mat(&self.slots);
        w.write_bool(self.unique);
        w.write_str(&self.crossover);
        w.write_usize(self.max_swaps);
        w.write_usize(self.parallel_threshold);
        w.write_u64(self.rng.get_seed());
        w.write_i64_slice(&self.pop);
        w.write_i64_slice(&self.pending);
        w.write_bool(self.has_pending);
        self.common.write_to(&mut w);
        w.finish()
    }

    fn decode_bytes(data: &[u8]) -> PyResult<Self> {
        let mut r = BinReader::new(data, KIND_DISCRETE_MULTI)?;
        let slots = r.read_i64_mat()?;
        if slots.is_empty() || slots.iter().any(|s| s.is_empty()) {
            return BinReader::err();
        }
        let n_genes = slots.len();
        let domain = SlotDomain::new(&slots);
        let unique = r.read_bool()?;
        let crossover = r.read_str()?;
        let max_swaps = r.read_usize()?;
        let parallel_threshold = r.read_usize()?;
        let rng = fastrand::Rng::with_seed(r.read_u64()?);
        let pop = r.read_i64_vec()?;
        let pending = r.read_i64_vec()?;
        let has_pending = r.read_bool()?;
        let common = MultiCommon::read_from(&mut r)?;
        r.ensure_eof()?;
        Ok(Self {
            slots,
            domain,
            n_genes,
            unique,
            crossover,
            max_swaps,
            parallel_threshold,
            rng,
            pop,
            pending,
            has_pending,
            common,
        })
    }
}

#[pymethods]
impl DiscreteMultiAskTell {
    #[new]
    #[pyo3(signature = (
        slots,
        n_pop=100,
        n_breed=50,
        n_mutate=50,
        unique=false,
        crossover="uniform".to_string(),
        max_swaps=2,
        seed=None,
        parallel_threshold=4096,
        minimize=false,
        eliminate_duplicates=false,
        algorithm="nsga2".to_string(),
        n_partitions=12,
        initial_population=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        slots: Vec<Vec<i64>>,
        n_pop: usize,
        n_breed: usize,
        n_mutate: usize,
        unique: bool,
        crossover: String,
        max_swaps: usize,
        seed: Option<u64>,
        parallel_threshold: usize,
        minimize: bool,
        eliminate_duplicates: bool,
        algorithm: String,
        n_partitions: usize,
        initial_population: Option<Vec<Vec<i64>>>,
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
        let common = MultiCommon::new(
            algorithm,
            n_partitions,
            n_pop,
            n_breed,
            n_mutate,
            minimize,
            eliminate_duplicates,
        )?;
        let domain = SlotDomain::new(&slots);
        let n_genes = slots.len();
        let mut rng = make_rng(seed);
        let mut pending = seed_discrete_pop(
            &mut rng,
            &slots,
            &domain,
            n_pop,
            unique,
            parallel_threshold,
            initial_population,
        )?;
        if eliminate_duplicates {
            dedup_flat_slice(&mut pending, n_genes, |c| c.to_vec());
        }
        Ok(Self {
            slots,
            domain,
            n_genes,
            unique,
            crossover,
            max_swaps,
            parallel_threshold,
            rng,
            pop: vec![],
            pending,
            has_pending: true,
            common,
        })
    }

    fn ask(&mut self) -> PyResult<Vec<Vec<i64>>> {
        if !self.has_pending {
            let cur_n = self.pop.len() / self.n_genes;
            let mut child = vec![0i64; self.n_genes];
            if self.common.algorithm == "moead" {
                let mut sub_order: Vec<usize> = (0..cur_n).collect();
                self.rng.shuffle(&mut sub_order);
                let mut off = Vec::with_capacity(cur_n * self.n_genes);
                for &i in &sub_order {
                    let (i1, i2) = moead_pick_parents(
                        &mut self.rng,
                        &self.common.neighbors[i % self.common.neighbors.len()],
                        cur_n,
                    );
                    let p1 = &self.pop[i1 * self.n_genes..(i1 + 1) * self.n_genes];
                    let p2 = &self.pop[i2 * self.n_genes..(i2 + 1) * self.n_genes];
                    let before = off.len();
                    crossover_discrete_pair(
                        &mut self.rng,
                        p1,
                        p2,
                        &self.slots,
                        &self.domain,
                        self.unique,
                        &self.crossover,
                        &mut child,
                        &mut off,
                    );
                    off.truncate(before + self.n_genes);
                    if self.rng.f64() < 0.5 && self.n_genes > 0 {
                        let pos = self.rng.usize(..self.n_genes);
                        if self.unique {
                            mutate_unique_gene(
                                &mut self.rng,
                                &mut off[before..before + self.n_genes],
                                &self.slots,
                                &self.domain,
                                pos,
                            );
                        } else {
                            let slot = &self.slots[pos];
                            off[before + pos] = slot[self.rng.usize(..slot.len())];
                        }
                    }
                }
                self.common.sub_order = sub_order;
                self.pending = off;
            } else {
                let mut combined = Vec::with_capacity(
                    (cur_n + self.common.n_breed + self.common.n_mutate) * self.n_genes,
                );
                combined.extend_from_slice(&self.pop);
                let eff_breed = if self.common.n_breed == 0 && self.common.n_mutate == 0 {
                    cur_n.max(1)
                } else {
                    self.common.n_breed
                };
                for _ in 0..eff_breed {
                    let i1 =
                        nsga2_tournament(&mut self.rng, &self.common.ranks, &self.common.crowd);
                    let i2 =
                        nsga2_tournament(&mut self.rng, &self.common.ranks, &self.common.crowd);
                    let p1 = &self.pop[i1 * self.n_genes..(i1 + 1) * self.n_genes];
                    let p2 = &self.pop[i2 * self.n_genes..(i2 + 1) * self.n_genes];
                    crossover_discrete_pair(
                        &mut self.rng,
                        p1,
                        p2,
                        &self.slots,
                        &self.domain,
                        self.unique,
                        &self.crossover,
                        &mut child,
                        &mut combined,
                    );
                }
                mutate_pop(
                    &mut self.rng,
                    &mut combined,
                    &self.slots,
                    &self.domain,
                    self.common.n_mutate,
                    self.max_swaps,
                    self.unique,
                );
                let mut off = combined[cur_n * self.n_genes..].to_vec();
                if self.common.eliminate_duplicates {
                    dedup_tail_i64(&self.pop, &mut off, self.n_genes);
                    if off.is_empty() {
                        off = create_random_pop(
                            &mut self.rng,
                            &self.slots,
                            Some(&self.domain),
                            self.common.n_pop.max(1),
                            self.unique,
                            self.parallel_threshold,
                        )?;
                    }
                }
                self.pending = off;
            }
            self.has_pending = true;
        }
        Ok(self
            .pending
            .chunks_exact(self.n_genes)
            .map(|c| c.to_vec())
            .collect())
    }

    #[pyo3(signature = (objectives, constraint_violations=None, *, candidates=None))]
    fn tell(
        &mut self,
        objectives: &Bound<'_, PyAny>,
        constraint_violations: Option<&Bound<'_, PyAny>>,
        candidates: Option<Vec<Vec<i64>>>,
    ) -> PyResult<()> {
        if !self.has_pending {
            return Err(PyValueError::new_err("Call ask() before tell()"));
        }
        let n_pending = self.pending.len() / self.n_genes;
        if let Some(cands) = candidates {
            if cands.len() != n_pending {
                return Err(PyValueError::new_err(format!(
                    "candidates length ({}) must match pending batch size ({n_pending})",
                    cands.len()
                )));
            }
            let mut flat = Vec::with_capacity(n_pending * self.n_genes);
            for (i, row) in cands.iter().enumerate() {
                validate_discrete_row(row, &self.slots, self.unique, &format!("candidates[{i}]"))?;
                flat.extend_from_slice(row);
            }
            self.pending = flat;
        }
        let off_objs = extract_f64_matrix(objectives)?;
        let pend_cvs = extract_tell_cvs(constraint_violations, n_pending)?;
        self.common.finish_tell(
            &mut self.rng,
            &mut self.pop,
            &self.pending,
            self.n_genes,
            off_objs,
            pend_cvs,
            |a, b| a == b,
        )?;
        self.pending.clear();
        self.has_pending = false;
        Ok(())
    }

    #[getter]
    fn generation(&self) -> usize {
        self.common.generation
    }

    #[getter]
    fn eval_count(&self) -> usize {
        self.common.eval_count
    }

    #[getter]
    fn population(&self) -> Vec<Vec<i64>> {
        self.pop
            .chunks_exact(self.n_genes)
            .map(|c| c.to_vec())
            .collect()
    }

    #[getter]
    fn objectives(&self) -> Vec<Vec<f64>> {
        self.common.external_objectives()
    }

    #[getter]
    fn ranks(&self) -> Vec<usize> {
        self.common.ranks.clone()
    }

    #[getter]
    fn constraint_violations(&self) -> Option<Vec<f64>> {
        if self.common.has_c {
            Some(self.common.cvs.clone())
        } else {
            None
        }
    }

    #[getter]
    #[allow(clippy::type_complexity)]
    fn pareto_front(&self) -> (Vec<Vec<i64>>, Vec<Vec<f64>>) {
        let idx = self.common.front_indices();
        let ext = self.common.external_objectives();
        let inds = idx
            .iter()
            .map(|&i| self.pop[i * self.n_genes..(i + 1) * self.n_genes].to_vec())
            .collect();
        let objs = idx.iter().map(|&i| ext[i].clone()).collect();
        (inds, objs)
    }

    fn result(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if self.common.generation == 0 {
            return Err(PyValueError::new_err(
                "No evaluations recorded yet; call ask() and tell() before result()",
            ));
        }
        let cls = py.import("gars.solver")?.getattr("ParetoResult")?;
        let obj = cls.call1((
            self.population(),
            self.objectives(),
            self.ranks(),
            self.constraint_violations(),
            self.common.minimize,
        ))?;
        Ok(obj.unbind())
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.encode_bytes())
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Self::decode_bytes(data)
    }

    #[allow(clippy::type_complexity)]
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let py = slf.py();
        let from_bytes = py.import("gars._core")?.getattr("_unpickle_ask_tell")?;
        let bytes = PyBytes::new(py, &slf.borrow().encode_bytes());
        Ok((from_bytes, (bytes,)))
    }
}

#[pyclass(module = "gars._core")]
pub struct ContinuousMultiAskTell {
    bounds: Vec<(f64, f64)>,
    n_genes: usize,
    crossover: String,
    mutation: String,
    mutation_sigma: f64,
    parallel_threshold: usize,
    rng: fastrand::Rng,
    pop: Vec<f64>,
    pending: Vec<f64>,
    has_pending: bool,
    common: MultiCommon,
}

impl ContinuousMultiAskTell {
    fn encode_bytes(&self) -> Vec<u8> {
        let mut w = BinWriter::new(KIND_CONTINUOUS_MULTI);
        w.write_bounds(&self.bounds);
        w.write_str(&self.crossover);
        w.write_str(&self.mutation);
        w.write_f64(self.mutation_sigma);
        w.write_usize(self.parallel_threshold);
        w.write_u64(self.rng.get_seed());
        w.write_f64_slice(&self.pop);
        w.write_f64_slice(&self.pending);
        w.write_bool(self.has_pending);
        self.common.write_to(&mut w);
        w.finish()
    }

    fn decode_bytes(data: &[u8]) -> PyResult<Self> {
        let mut r = BinReader::new(data, KIND_CONTINUOUS_MULTI)?;
        let bounds = r.read_bounds()?;
        if bounds.is_empty() {
            return BinReader::err();
        }
        let n_genes = bounds.len();
        let crossover = r.read_str()?;
        let mutation = r.read_str()?;
        let mutation_sigma = r.read_f64()?;
        let parallel_threshold = r.read_usize()?;
        let rng = fastrand::Rng::with_seed(r.read_u64()?);
        let pop = r.read_f64_vec()?;
        let pending = r.read_f64_vec()?;
        let has_pending = r.read_bool()?;
        let common = MultiCommon::read_from(&mut r)?;
        r.ensure_eof()?;
        Ok(Self {
            bounds,
            n_genes,
            crossover,
            mutation,
            mutation_sigma,
            parallel_threshold,
            rng,
            pop,
            pending,
            has_pending,
            common,
        })
    }
}

#[pymethods]
impl ContinuousMultiAskTell {
    #[new]
    #[pyo3(signature = (
        bounds,
        n_pop=100,
        n_breed=50,
        n_mutate=50,
        crossover="sbx".to_string(),
        mutation="gaussian".to_string(),
        mutation_sigma=0.1,
        seed=None,
        parallel_threshold=4096,
        minimize=false,
        eliminate_duplicates=false,
        algorithm="nsga2".to_string(),
        n_partitions=12,
        initial_population=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        bounds: Vec<(f64, f64)>,
        n_pop: usize,
        n_breed: usize,
        n_mutate: usize,
        crossover: String,
        mutation: String,
        mutation_sigma: f64,
        seed: Option<u64>,
        parallel_threshold: usize,
        minimize: bool,
        eliminate_duplicates: bool,
        algorithm: String,
        n_partitions: usize,
        initial_population: Option<Vec<Vec<f64>>>,
    ) -> PyResult<Self> {
        if n_pop == 0 {
            return Err(PyValueError::new_err("n_pop must be >= 1"));
        }
        if bounds.is_empty() {
            return Err(PyValueError::new_err("bounds cannot be empty"));
        }
        for (j, &(lo, hi)) in bounds.iter().enumerate() {
            if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                return Err(PyValueError::new_err(format!(
                    "invalid bounds at index {j}: ({lo}, {hi})"
                )));
            }
        }
        let common = MultiCommon::new(
            algorithm,
            n_partitions,
            n_pop,
            n_breed,
            n_mutate,
            minimize,
            eliminate_duplicates,
        )?;
        let n_genes = bounds.len();
        let mut rng = make_rng(seed);
        let mut pending = seed_real_pop(
            &mut rng,
            &bounds,
            n_pop,
            parallel_threshold,
            initial_population,
        )?;
        if eliminate_duplicates {
            dedup_flat_slice(&mut pending, n_genes, |c| {
                c.iter().map(|v| (v + 0.0).to_bits()).collect::<Vec<u64>>()
            });
        }
        Ok(Self {
            bounds,
            n_genes,
            crossover,
            mutation,
            mutation_sigma,
            parallel_threshold,
            rng,
            pop: vec![],
            pending,
            has_pending: true,
            common,
        })
    }

    fn ask(&mut self) -> Vec<Vec<f64>> {
        if !self.has_pending {
            let cur_n = self.pop.len() / self.n_genes;
            if self.common.algorithm == "moead" {
                let mut sub_order: Vec<usize> = (0..cur_n).collect();
                self.rng.shuffle(&mut sub_order);
                let mut off = Vec::with_capacity(cur_n * self.n_genes);
                let mut_prob = 1.0 / (self.n_genes as f64).max(1.0);
                for &i in &sub_order {
                    let before = off.len();
                    if self.crossover == "de" {
                        let (i1, i2, i3) = moead_pick_3_parents(
                            &mut self.rng,
                            &self.common.neighbors[i % self.common.neighbors.len()],
                            cur_n,
                        );
                        let p0 = &self.pop[i * self.n_genes..(i + 1) * self.n_genes];
                        let p1 = &self.pop[i1 * self.n_genes..(i1 + 1) * self.n_genes];
                        let p2 = &self.pop[i2 * self.n_genes..(i2 + 1) * self.n_genes];
                        let p3 = &self.pop[i3 * self.n_genes..(i3 + 1) * self.n_genes];
                        let j_rand = self.rng.usize(..self.n_genes);
                        for (j, &(lo, hi)) in self.bounds.iter().enumerate() {
                            let val = if j == j_rand || self.rng.f64() < 0.9 {
                                (p1[j] + 0.5 * (p2[j] - p3[j])).clamp(lo, hi)
                            } else {
                                p0[j]
                            };
                            off.push(val);
                        }
                    } else {
                        let (i1, i2) = moead_pick_parents(
                            &mut self.rng,
                            &self.common.neighbors[i % self.common.neighbors.len()],
                            cur_n,
                        );
                        let p1 = &self.pop[i1 * self.n_genes..(i1 + 1) * self.n_genes];
                        let p2 = &self.pop[i2 * self.n_genes..(i2 + 1) * self.n_genes];
                        crossover_real_pair(
                            &mut self.rng,
                            p1,
                            p2,
                            &self.bounds,
                            &self.crossover,
                            &mut off,
                        );
                        off.truncate(before + self.n_genes);
                    }
                    for (j, &(lo, hi)) in self.bounds.iter().enumerate() {
                        if self.rng.f64() < mut_prob {
                            off[before + j] =
                                poly_mutate_gene(&mut self.rng, off[before + j], lo, hi);
                        }
                    }
                }
                self.common.sub_order = sub_order;
                self.pending = off;
            } else {
                let mut combined = Vec::with_capacity(
                    (cur_n + self.common.n_breed + self.common.n_mutate) * self.n_genes,
                );
                combined.extend_from_slice(&self.pop);
                let eff_breed = if self.common.n_breed == 0 && self.common.n_mutate == 0 {
                    cur_n.max(1)
                } else {
                    self.common.n_breed
                };
                if self.crossover == "de" && cur_n > 0 {
                    for _ in 0..eff_breed {
                        let i0 =
                            nsga2_tournament(&mut self.rng, &self.common.ranks, &self.common.crowd);
                        let ib =
                            nsga2_tournament(&mut self.rng, &self.common.ranks, &self.common.crowd);
                        let r1 = self.rng.usize(..cur_n);
                        let r2 = self.rng.usize(..cur_n);
                        let p0 = &self.pop[i0 * self.n_genes..(i0 + 1) * self.n_genes];
                        let pb = &self.pop[ib * self.n_genes..(ib + 1) * self.n_genes];
                        let pr1 = &self.pop[r1 * self.n_genes..(r1 + 1) * self.n_genes];
                        let pr2 = &self.pop[r2 * self.n_genes..(r2 + 1) * self.n_genes];
                        let j_rand = self.rng.usize(..self.n_genes);
                        for (j, &(lo, hi)) in self.bounds.iter().enumerate() {
                            let val = if j == j_rand || self.rng.f64() < 0.9 {
                                (p0[j] + 0.5 * (pb[j] - p0[j]) + 0.5 * (pr1[j] - pr2[j]))
                                    .clamp(lo, hi)
                            } else {
                                p0[j]
                            };
                            combined.push(val);
                        }
                    }
                } else {
                    for _ in 0..eff_breed {
                        let i1 =
                            nsga2_tournament(&mut self.rng, &self.common.ranks, &self.common.crowd);
                        let i2 =
                            nsga2_tournament(&mut self.rng, &self.common.ranks, &self.common.crowd);
                        let p1 = &self.pop[i1 * self.n_genes..(i1 + 1) * self.n_genes];
                        let p2 = &self.pop[i2 * self.n_genes..(i2 + 1) * self.n_genes];
                        crossover_real_pair(
                            &mut self.rng,
                            p1,
                            p2,
                            &self.bounds,
                            &self.crossover,
                            &mut combined,
                        );
                    }
                }
                mutate_real_pop(
                    &mut self.rng,
                    &mut combined,
                    &self.bounds,
                    self.common.n_mutate,
                    self.mutation_sigma,
                    &self.mutation,
                );
                let mut off = combined[cur_n * self.n_genes..].to_vec();
                if self.common.eliminate_duplicates {
                    dedup_tail_f64(&self.pop, &mut off, self.n_genes);
                    if off.is_empty() {
                        off = create_random_real_pop(
                            &mut self.rng,
                            &self.bounds,
                            self.common.n_pop.max(1),
                            self.parallel_threshold,
                        );
                    }
                }
                self.pending = off;
            }
            self.has_pending = true;
        }
        self.pending
            .chunks_exact(self.n_genes)
            .map(|c| c.to_vec())
            .collect()
    }

    #[pyo3(signature = (objectives, constraint_violations=None, *, candidates=None))]
    fn tell(
        &mut self,
        objectives: &Bound<'_, PyAny>,
        constraint_violations: Option<&Bound<'_, PyAny>>,
        candidates: Option<Vec<Vec<f64>>>,
    ) -> PyResult<()> {
        if !self.has_pending {
            return Err(PyValueError::new_err("Call ask() before tell()"));
        }
        let n_pending = self.pending.len() / self.n_genes;
        if let Some(cands) = candidates {
            if cands.len() != n_pending {
                return Err(PyValueError::new_err(format!(
                    "candidates length ({}) must match pending batch size ({n_pending})",
                    cands.len()
                )));
            }
            let mut flat = Vec::with_capacity(n_pending * self.n_genes);
            for (i, row) in cands.iter().enumerate() {
                if row.len() != self.n_genes {
                    return Err(PyValueError::new_err(format!(
                        "candidates[{i}] has length {}, expected {}",
                        row.len(),
                        self.n_genes
                    )));
                }
                for (j, (&val, &(lo, hi))) in row.iter().zip(self.bounds.iter()).enumerate() {
                    if !val.is_finite() {
                        return Err(PyValueError::new_err(format!(
                            "candidates[{i}][{j}] must be finite"
                        )));
                    }
                    flat.push(val.clamp(lo, hi));
                }
            }
            self.pending = flat;
        }
        let off_objs = extract_f64_matrix(objectives)?;
        let pend_cvs = extract_tell_cvs(constraint_violations, n_pending)?;
        self.common.finish_tell(
            &mut self.rng,
            &mut self.pop,
            &self.pending,
            self.n_genes,
            off_objs,
            pend_cvs,
            |a, b| {
                a.iter()
                    .zip(b)
                    .all(|(x, y)| (x + 0.0).to_bits() == (y + 0.0).to_bits())
            },
        )?;
        self.pending.clear();
        self.has_pending = false;
        Ok(())
    }

    #[getter]
    fn generation(&self) -> usize {
        self.common.generation
    }

    #[getter]
    fn eval_count(&self) -> usize {
        self.common.eval_count
    }

    #[getter]
    fn population(&self) -> Vec<Vec<f64>> {
        self.pop
            .chunks_exact(self.n_genes)
            .map(|c| c.to_vec())
            .collect()
    }

    #[getter]
    fn objectives(&self) -> Vec<Vec<f64>> {
        self.common.external_objectives()
    }

    #[getter]
    fn ranks(&self) -> Vec<usize> {
        self.common.ranks.clone()
    }

    #[getter]
    fn constraint_violations(&self) -> Option<Vec<f64>> {
        if self.common.has_c {
            Some(self.common.cvs.clone())
        } else {
            None
        }
    }

    #[getter]
    #[allow(clippy::type_complexity)]
    fn pareto_front(&self) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let idx = self.common.front_indices();
        let ext = self.common.external_objectives();
        let inds = idx
            .iter()
            .map(|&i| self.pop[i * self.n_genes..(i + 1) * self.n_genes].to_vec())
            .collect();
        let objs = idx.iter().map(|&i| ext[i].clone()).collect();
        (inds, objs)
    }

    fn result(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if self.common.generation == 0 {
            return Err(PyValueError::new_err(
                "No evaluations recorded yet; call ask() and tell() before result()",
            ));
        }
        let cls = py.import("gars.solver")?.getattr("ParetoResult")?;
        let obj = cls.call1((
            self.population(),
            self.objectives(),
            self.ranks(),
            self.constraint_violations(),
            self.common.minimize,
        ))?;
        Ok(obj.unbind())
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.encode_bytes())
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Self::decode_bytes(data)
    }

    #[allow(clippy::type_complexity)]
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let py = slf.py();
        let from_bytes = py.import("gars._core")?.getattr("_unpickle_ask_tell")?;
        let bytes = PyBytes::new(py, &slf.borrow().encode_bytes());
        Ok((from_bytes, (bytes,)))
    }
}

#[pyclass(module = "gars._core")]
pub struct MixedMultiAskTell {
    vars: Vec<VarKind>,
    n_genes: usize,
    crossover: String,
    mutation: String,
    mutation_sigma: f64,
    parallel_threshold: usize,
    rng: fastrand::Rng,
    pop: Vec<f64>,
    pending: Vec<f64>,
    has_pending: bool,
    common: MultiCommon,
}

impl MixedMultiAskTell {
    fn encode_bytes(&self) -> Vec<u8> {
        let mut w = BinWriter::new(KIND_MIXED_MULTI);
        w.write_vars(&self.vars);
        w.write_str(&self.crossover);
        w.write_str(&self.mutation);
        w.write_f64(self.mutation_sigma);
        w.write_usize(self.parallel_threshold);
        w.write_u64(self.rng.get_seed());
        w.write_f64_slice(&self.pop);
        w.write_f64_slice(&self.pending);
        w.write_bool(self.has_pending);
        self.common.write_to(&mut w);
        w.finish()
    }

    fn decode_bytes(data: &[u8]) -> PyResult<Self> {
        let mut r = BinReader::new(data, KIND_MIXED_MULTI)?;
        let vars = r.read_vars()?;
        let n_genes = vars.len();
        let crossover = r.read_str()?;
        let mutation = r.read_str()?;
        let mutation_sigma = r.read_f64()?;
        let parallel_threshold = r.read_usize()?;
        let rng = fastrand::Rng::with_seed(r.read_u64()?);
        let pop = r.read_f64_vec()?;
        let pending = r.read_f64_vec()?;
        let has_pending = r.read_bool()?;
        let common = MultiCommon::read_from(&mut r)?;
        r.ensure_eof()?;
        Ok(Self {
            vars,
            n_genes,
            crossover,
            mutation,
            mutation_sigma,
            parallel_threshold,
            rng,
            pop,
            pending,
            has_pending,
            common,
        })
    }
}

#[pymethods]
impl MixedMultiAskTell {
    #[new]
    #[pyo3(signature = (
        variables,
        n_pop=100,
        n_breed=50,
        n_mutate=50,
        crossover="sbx".to_string(),
        mutation="gaussian".to_string(),
        mutation_sigma=0.1,
        seed=None,
        parallel_threshold=4096,
        minimize=false,
        eliminate_duplicates=false,
        algorithm="nsga2".to_string(),
        n_partitions=12,
        initial_population=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        variables: Vec<Bound<'_, PyAny>>,
        n_pop: usize,
        n_breed: usize,
        n_mutate: usize,
        crossover: String,
        mutation: String,
        mutation_sigma: f64,
        seed: Option<u64>,
        parallel_threshold: usize,
        minimize: bool,
        eliminate_duplicates: bool,
        algorithm: String,
        n_partitions: usize,
        initial_population: Option<Vec<Vec<f64>>>,
    ) -> PyResult<Self> {
        if n_pop == 0 {
            return Err(PyValueError::new_err("n_pop must be >= 1"));
        }
        let vars = parse_variables(variables)?;
        let n_genes = vars.len();
        let common = MultiCommon::new(
            algorithm,
            n_partitions,
            n_pop,
            n_breed,
            n_mutate,
            minimize,
            eliminate_duplicates,
        )?;
        let mut rng = make_rng(seed);
        let mut pending = seed_mixed_pop(
            &mut rng,
            &vars,
            n_pop,
            parallel_threshold,
            initial_population,
        )?;
        if eliminate_duplicates {
            dedup_flat_slice(&mut pending, n_genes, |c| {
                c.iter().map(|v| (v + 0.0).to_bits()).collect::<Vec<u64>>()
            });
        }
        Ok(Self {
            vars,
            n_genes,
            crossover,
            mutation,
            mutation_sigma,
            parallel_threshold,
            rng,
            pop: vec![],
            pending,
            has_pending: true,
            common,
        })
    }

    fn ask(&mut self, py: Python<'_>) -> PyResult<Vec<Py<PyList>>> {
        if !self.has_pending {
            let cur_n = self.pop.len() / self.n_genes;
            if self.common.algorithm == "moead" {
                let mut sub_order: Vec<usize> = (0..cur_n).collect();
                self.rng.shuffle(&mut sub_order);
                let mut off = Vec::with_capacity(cur_n * self.n_genes);
                let mut_prob = 1.0 / (self.n_genes as f64).max(1.0);
                for &i in &sub_order {
                    let before = off.len();
                    if self.crossover == "de" {
                        let (i1, i2, i3) = moead_pick_3_parents(
                            &mut self.rng,
                            &self.common.neighbors[i % self.common.neighbors.len()],
                            cur_n,
                        );
                        let p0 = &self.pop[i * self.n_genes..(i + 1) * self.n_genes];
                        let p1 = &self.pop[i1 * self.n_genes..(i1 + 1) * self.n_genes];
                        let p2 = &self.pop[i2 * self.n_genes..(i2 + 1) * self.n_genes];
                        let p3 = &self.pop[i3 * self.n_genes..(i3 + 1) * self.n_genes];
                        let j_rand = self.rng.usize(..self.n_genes);
                        for (j, v) in self.vars.iter().enumerate() {
                            let val = match v {
                                VarKind::Discrete(_) => {
                                    if self.rng.bool() {
                                        p0[j]
                                    } else {
                                        p1[j]
                                    }
                                }
                                VarKind::Continuous(lo, hi) => {
                                    if j == j_rand || self.rng.f64() < 0.9 {
                                        (p1[j] + 0.5 * (p2[j] - p3[j])).clamp(*lo, *hi)
                                    } else {
                                        p0[j]
                                    }
                                }
                            };
                            off.push(val);
                        }
                    } else {
                        let (i1, i2) = moead_pick_parents(
                            &mut self.rng,
                            &self.common.neighbors[i % self.common.neighbors.len()],
                            cur_n,
                        );
                        let p1 = &self.pop[i1 * self.n_genes..(i1 + 1) * self.n_genes];
                        let p2 = &self.pop[i2 * self.n_genes..(i2 + 1) * self.n_genes];
                        crossover_mixed_pair(
                            &mut self.rng,
                            p1,
                            p2,
                            &self.vars,
                            &self.crossover,
                            &mut off,
                        );
                        off.truncate(before + self.n_genes);
                    }
                    for (j, v) in self.vars.iter().enumerate() {
                        if self.rng.f64() < mut_prob {
                            match v {
                                VarKind::Discrete(choices) => {
                                    off[before + j] =
                                        choices[self.rng.usize(..choices.len())] as f64;
                                }
                                VarKind::Continuous(lo, hi) => {
                                    off[before + j] =
                                        poly_mutate_gene(&mut self.rng, off[before + j], *lo, *hi);
                                }
                            }
                        }
                    }
                }
                self.common.sub_order = sub_order;
                self.pending = off;
            } else {
                let mut combined = Vec::with_capacity(
                    (cur_n + self.common.n_breed + self.common.n_mutate) * self.n_genes,
                );
                combined.extend_from_slice(&self.pop);
                let eff_breed = if self.common.n_breed == 0 && self.common.n_mutate == 0 {
                    cur_n.max(1)
                } else {
                    self.common.n_breed
                };
                for _ in 0..eff_breed {
                    let i1 =
                        nsga2_tournament(&mut self.rng, &self.common.ranks, &self.common.crowd);
                    let i2 =
                        nsga2_tournament(&mut self.rng, &self.common.ranks, &self.common.crowd);
                    let p1 = &self.pop[i1 * self.n_genes..(i1 + 1) * self.n_genes];
                    let p2 = &self.pop[i2 * self.n_genes..(i2 + 1) * self.n_genes];
                    crossover_mixed_pair(
                        &mut self.rng,
                        p1,
                        p2,
                        &self.vars,
                        &self.crossover,
                        &mut combined,
                    );
                }
                mutate_mixed_pop(
                    &mut self.rng,
                    &mut combined,
                    &self.vars,
                    self.common.n_mutate,
                    self.mutation_sigma,
                    &self.mutation,
                );
                let mut off = combined[cur_n * self.n_genes..].to_vec();
                if self.common.eliminate_duplicates {
                    dedup_tail_f64(&self.pop, &mut off, self.n_genes);
                    if off.is_empty() {
                        off = create_random_mixed_pop(
                            &mut self.rng,
                            &self.vars,
                            self.common.n_pop.max(1),
                            self.parallel_threshold,
                        );
                    }
                }
                self.pending = off;
            }
            self.has_pending = true;
        }
        pop_to_py(py, &self.vars, &self.pending)
    }

    #[pyo3(signature = (objectives, constraint_violations=None, *, candidates=None))]
    fn tell(
        &mut self,
        objectives: &Bound<'_, PyAny>,
        constraint_violations: Option<&Bound<'_, PyAny>>,
        candidates: Option<Vec<Vec<f64>>>,
    ) -> PyResult<()> {
        if !self.has_pending {
            return Err(PyValueError::new_err("Call ask() before tell()"));
        }
        let n_pending = self.pending.len() / self.n_genes;
        if let Some(cands) = candidates {
            if cands.len() != n_pending {
                return Err(PyValueError::new_err(format!(
                    "candidates length ({}) must match pending batch size ({n_pending})",
                    cands.len()
                )));
            }
            let mut flat = Vec::with_capacity(n_pending * self.n_genes);
            for (i, row) in cands.iter().enumerate() {
                if row.len() != self.n_genes {
                    return Err(PyValueError::new_err(format!(
                        "candidates[{i}] has length {}, expected {}",
                        row.len(),
                        self.n_genes
                    )));
                }
                let ctx = format!("candidates[{i}]");
                for (j, &val) in row.iter().enumerate() {
                    flat.push(coerce_mixed_gene(val, &self.vars[j], &ctx, j)?);
                }
            }
            self.pending = flat;
        }
        let off_objs = extract_f64_matrix(objectives)?;
        let pend_cvs = extract_tell_cvs(constraint_violations, n_pending)?;
        self.common.finish_tell(
            &mut self.rng,
            &mut self.pop,
            &self.pending,
            self.n_genes,
            off_objs,
            pend_cvs,
            |a, b| {
                a.iter()
                    .zip(b)
                    .all(|(x, y)| (x + 0.0).to_bits() == (y + 0.0).to_bits())
            },
        )?;
        self.pending.clear();
        self.has_pending = false;
        Ok(())
    }

    #[getter]
    fn generation(&self) -> usize {
        self.common.generation
    }

    #[getter]
    fn eval_count(&self) -> usize {
        self.common.eval_count
    }

    #[getter]
    fn population(&self, py: Python<'_>) -> PyResult<Vec<Py<PyList>>> {
        pop_to_py(py, &self.vars, &self.pop)
    }

    #[getter]
    fn objectives(&self) -> Vec<Vec<f64>> {
        self.common.external_objectives()
    }

    #[getter]
    fn ranks(&self) -> Vec<usize> {
        self.common.ranks.clone()
    }

    #[getter]
    fn constraint_violations(&self) -> Option<Vec<f64>> {
        if self.common.has_c {
            Some(self.common.cvs.clone())
        } else {
            None
        }
    }

    #[getter]
    #[allow(clippy::type_complexity)]
    fn pareto_front(&self, py: Python<'_>) -> PyResult<(Vec<Py<PyList>>, Vec<Vec<f64>>)> {
        let idx = self.common.front_indices();
        let ext = self.common.external_objectives();
        let mut inds = Vec::with_capacity(idx.len());
        let mut objs = Vec::with_capacity(idx.len());
        for &i in &idx {
            let slice = &self.pop[i * self.n_genes..(i + 1) * self.n_genes];
            inds.push(ind_to_py(py, &self.vars, slice)?);
            objs.push(ext[i].clone());
        }
        Ok((inds, objs))
    }

    fn result(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if self.common.generation == 0 {
            return Err(PyValueError::new_err(
                "No evaluations recorded yet; call ask() and tell() before result()",
            ));
        }
        let cls = py.import("gars.solver")?.getattr("ParetoResult")?;
        let obj = cls.call1((
            self.population(py)?,
            self.objectives(),
            self.ranks(),
            self.constraint_violations(),
            self.common.minimize,
        ))?;
        Ok(obj.unbind())
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.encode_bytes())
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Self::decode_bytes(data)
    }

    #[allow(clippy::type_complexity)]
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let py = slf.py();
        let from_bytes = py.import("gars._core")?.getattr("_unpickle_ask_tell")?;
        let bytes = PyBytes::new(py, &slf.borrow().encode_bytes());
        Ok((from_bytes, (bytes,)))
    }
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
