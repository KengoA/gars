use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use super::codec::{BinReader, BinWriter, KIND_DISCRETE};
use super::{dedup_tail_i64, extract_tell_cvs};
use crate::constraints;
use crate::{
    breed_pop, create_random_pop, dedup_flat_slice, extract_f64_vec, make_rng, mutate_pop,
    seed_discrete_pop, validate_discrete_row, SlotDomain,
};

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

    pub(super) fn decode_bytes(data: &[u8]) -> PyResult<Self> {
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
