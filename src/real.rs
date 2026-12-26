use std::ffi::c_void;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyCapsule;
use rayon::prelude::*;

use crate::expr::CompiledExpr;

const REAL_CAPSULE_NAME: &[u8] = b"gars.real_batch_scorer\0";

type RealBatchScorerFn = unsafe extern "C" fn(
    rows: *const f64,
    n_pop: usize,
    n_genes: usize,
    out_scores: *mut f64,
    user_data: *const c_void,
);

#[repr(C)]
struct RawRealCapsuleScorer {
    func: Option<RealBatchScorerFn>,
    user_data: usize,
}

pub(crate) enum RealScorer {
    Capsule {
        func: RealBatchScorerFn,
        user_data: usize,
        _keepalive: Py<PyAny>,
    },
    Expr {
        expr: CompiledExpr,
        par_threshold: usize,
    },
    Batch(Py<PyAny>),
    Single(Py<PyAny>),
}

impl RealScorer {
    pub(crate) fn from_py(
        n_genes: usize,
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
                    std::ffi::CStr::from_bytes_with_nul_unchecked(REAL_CAPSULE_NAME)
                }))?
                .as_ptr() as *const RawRealCapsuleScorer;
            let cs = unsafe { &*ptr };
            let Some(func) = cs.func else {
                return Err(PyValueError::new_err(
                    "RealCapsuleScorer.func cannot be null",
                ));
            };
            Ok(Self::Capsule {
                func,
                user_data: cs.user_data,
                _keepalive: cap_obj.unbind(),
            })
        } else if let Some(expr_obj) = fitness_expr {
            let expr = CompiledExpr::from_py_real(&expr_obj, n_genes)?;
            Ok(Self::Expr {
                expr,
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

    pub(crate) fn evaluate(
        &self,
        py: Python<'_>,
        pop: &[f64],
        n_genes: usize,
    ) -> PyResult<Vec<f64>> {
        if pop.is_empty() || n_genes == 0 {
            return Ok(vec![]);
        }
        let n_pop = pop.len() / n_genes;
        match self {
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
                Ok(out)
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
                            expr.eval_slice_f64(pop_chunk, n_genes, out_chunk);
                        });
                } else {
                    expr.eval_slice_f64(pop, n_genes, &mut out);
                }
                Ok(out)
            }
            Self::Batch(cb) => {
                let py_pop = crate::flat_f64_to_py_batch(py, pop, n_genes)?;
                let res = cb.bind(py).call1((py_pop,))?;
                let scores = crate::extract_f64_vec(&res)?;
                if scores.len() != n_pop {
                    return Err(PyValueError::new_err(format!(
                        "fitness_batch returned {} scores, expected {}",
                        scores.len(),
                        n_pop
                    )));
                }
                Ok(scores)
            }
            Self::Single(cb) => {
                let bound = cb.bind(py);
                let mut scores = Vec::with_capacity(n_pop);
                for chunk in pop.chunks_exact(n_genes) {
                    let s = bound
                        .call1((pyo3::types::PyList::new(py, chunk)?,))?
                        .extract::<f64>()?;
                    scores.push(s);
                }
                Ok(scores)
            }
        }
    }
}

fn fill_random_real(rng: &mut fastrand::Rng, bounds: &[(f64, f64)], slot: &mut [f64]) {
    for (j, &(lo, hi)) in bounds.iter().enumerate() {
        slot[j] = lo + rng.f64() * (hi - lo);
    }
}

pub(crate) fn create_random_real_pop(
    rng: &mut fastrand::Rng,
    bounds: &[(f64, f64)],
    n_pop: usize,
    par_threshold: usize,
) -> Vec<f64> {
    let n_genes = bounds.len();
    let mut pop = vec![0.0f64; n_pop * n_genes];
    if n_pop >= par_threshold {
        let base_seed = rng.u64(..);
        pop.par_chunks_exact_mut(n_genes)
            .enumerate()
            .for_each(|(i, slot)| {
                let mut trng = crate::indexed_rng(base_seed, i);
                fill_random_real(&mut trng, bounds, slot);
            });
    } else {
        for slot in pop.chunks_exact_mut(n_genes) {
            fill_random_real(rng, bounds, slot);
        }
    }
    pop
}

#[inline]
pub(crate) fn normal_sample(rng: &mut fastrand::Rng) -> f64 {
    let u1 = rng.f64().max(1e-12);
    let u2 = rng.f64();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

#[inline]
fn pow_1_16(x: f64) -> f64 {
    x.sqrt().sqrt().sqrt().sqrt()
}

#[inline]
pub(crate) fn sbx_gene(rng: &mut fastrand::Rng, x1: f64, x2: f64, lo: f64, hi: f64) -> f64 {
    if (x1 - x2).abs() <= 1e-14 || rng.bool() {
        return if rng.bool() { x1 } else { x2 };
    }
    let u = rng.f64().clamp(1e-12, 1.0 - 1e-12);
    let beta = if u <= 0.5 {
        pow_1_16(2.0 * u)
    } else {
        pow_1_16(1.0 / (2.0 * (1.0 - u)))
    };
    let child = if rng.bool() {
        0.5 * ((1.0 + beta) * x1 + (1.0 - beta) * x2)
    } else {
        0.5 * ((1.0 - beta) * x1 + (1.0 + beta) * x2)
    };
    child.clamp(lo, hi)
}

#[inline]
pub(crate) fn blend_gene(rng: &mut fastrand::Rng, x1: f64, x2: f64, lo: f64, hi: f64) -> f64 {
    let a = x1.min(x2);
    let b = x1.max(x2);
    let d = 0.5 * (b - a);
    let c_lo = (a - d).max(lo);
    let c_hi = (b + d).min(hi);
    c_lo + rng.f64() * (c_hi - c_lo)
}

#[inline]
pub(crate) fn poly_mutate_gene(rng: &mut fastrand::Rng, val: f64, lo: f64, hi: f64) -> f64 {
    let mut_pow = 1.0 / 21.0;
    let span = hi - lo;
    let delta_1 = (val - lo) / span;
    let delta_2 = (hi - val) / span;
    let u = rng.f64().clamp(1e-12, 1.0 - 1e-12);
    let delta_q = if u < 0.5 {
        let xy = 1.0 - delta_1;
        let v = 2.0 * u + (1.0 - 2.0 * u) * xy.powi(21);
        v.powf(mut_pow) - 1.0
    } else {
        let xy = 1.0 - delta_2;
        let v = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * xy.powi(21);
        1.0 - v.powf(mut_pow)
    };
    (val + delta_q * span).clamp(lo, hi)
}

#[inline]
pub(crate) fn crossover_real_pair(
    rng: &mut fastrand::Rng,
    p1: &[f64],
    p2: &[f64],
    bounds: &[(f64, f64)],
    crossover: &str,
    out: &mut Vec<f64>,
) {
    let n_genes = bounds.len();
    match crossover {
        "blend" => {
            for j in 0..n_genes {
                let (lo, hi) = bounds[j];
                out.push(blend_gene(rng, p1[j], p2[j], lo, hi));
            }
        }
        "uniform" => {
            for j in 0..n_genes {
                out.push(if rng.bool() { p1[j] } else { p2[j] });
            }
        }
        _ => {
            for j in 0..n_genes {
                let (lo, hi) = bounds[j];
                out.push(sbx_gene(rng, p1[j], p2[j], lo, hi));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn breed_real_pop(
    rng: &mut fastrand::Rng,
    pop: &[f64],
    scores: &[f64],
    cvs: Option<&[f64]>,
    bounds: &[(f64, f64)],
    n_breed: usize,
    crossover: &str,
    selection: &str,
    tournament_k: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n_genes = bounds.len();
    let n = scores.len();
    if n == 0 {
        return (vec![], vec![], vec![]);
    }
    let n_elites = n.min((n_breed / 4).max(2));
    let mut order: Vec<usize> = (0..n).collect();
    order.select_nth_unstable_by(n_elites - 1, |&a, &b| {
        crate::constraints::cmp_desc(scores, cvs, a, b)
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

    if crossover == "de" {
        let f_weight = 0.5;
        let cr = 0.9;
        for _ in 0..n_breed {
            let i0 = crate::select_parent(rng, scores, cvs, elite_indices, selection, tournament_k);
            let ib = elite_indices[rng.usize(..elite_indices.len())];
            let r1 = rng.usize(..n);
            let r2 = rng.usize(..n);
            let p0 = &pop[i0 * n_genes..(i0 + 1) * n_genes];
            let pb = &pop[ib * n_genes..(ib + 1) * n_genes];
            let pr1 = &pop[r1 * n_genes..(r1 + 1) * n_genes];
            let pr2 = &pop[r2 * n_genes..(r2 + 1) * n_genes];
            let j_rand = rng.usize(..n_genes);
            for j in 0..n_genes {
                let (lo, hi) = bounds[j];
                let val = if j == j_rand || rng.f64() < cr {
                    (p0[j] + f_weight * (pb[j] - p0[j]) + f_weight * (pr1[j] - pr2[j]))
                        .clamp(lo, hi)
                } else {
                    p0[j]
                };
                out.push(val);
            }
        }
        return (out, elite_scores, elite_cvs);
    }

    for _ in 0..n_breed {
        let i1 = crate::select_parent(rng, scores, cvs, elite_indices, selection, tournament_k);
        let i2 = crate::select_parent(rng, scores, cvs, elite_indices, selection, tournament_k);
        let p1 = &pop[i1 * n_genes..(i1 + 1) * n_genes];
        let p2 = &pop[i2 * n_genes..(i2 + 1) * n_genes];
        crossover_real_pair(rng, p1, p2, bounds, crossover, &mut out);
    }
    (out, elite_scores, elite_cvs)
}

pub(crate) fn seed_real_pop(
    rng: &mut fastrand::Rng,
    bounds: &[(f64, f64)],
    n_pop: usize,
    par_threshold: usize,
    initial_population: Option<Vec<Vec<f64>>>,
) -> PyResult<Vec<f64>> {
    let Some(init) = initial_population else {
        return Ok(create_random_real_pop(rng, bounds, n_pop, par_threshold));
    };
    let n_genes = bounds.len();
    let mut pop = Vec::with_capacity(init.len().max(n_pop) * n_genes);
    for (idx, row) in init.iter().enumerate() {
        if row.len() != n_genes {
            return Err(PyValueError::new_err(format!(
                "initial_population[{idx}] has length {}, expected {n_genes}",
                row.len()
            )));
        }
        for (j, &val) in row.iter().enumerate() {
            if !val.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "initial_population[{idx}][{j}] must be finite"
                )));
            }
            let (lo, hi) = bounds[j];
            pop.push(val.clamp(lo, hi));
        }
    }
    if init.len() < n_pop {
        let extra = create_random_real_pop(rng, bounds, n_pop - init.len(), par_threshold);
        pop.extend_from_slice(&extra);
    }
    Ok(pop)
}

pub(crate) fn mutate_real_pop(
    rng: &mut fastrand::Rng,
    pop: &mut Vec<f64>,
    bounds: &[(f64, f64)],
    n_mutate: usize,
    sigma: f64,
    mutation: &str,
) {
    let n_genes = bounds.len();
    let n_pop = pop.len() / n_genes;
    if n_mutate == 0 || n_pop == 0 || n_genes == 0 {
        return;
    }
    let mut buf = vec![0.0f64; n_genes];
    for _ in 0..n_mutate {
        let src = rng.usize(..n_pop);
        let start = src * n_genes;
        buf.copy_from_slice(&pop[start..start + n_genes]);

        let n_muts = if n_genes >= 2 { rng.usize(1..=2) } else { 1 };
        for _ in 0..n_muts {
            let pos = rng.usize(..n_genes);
            let (lo, hi) = bounds[pos];
            if mutation == "polynomial" {
                buf[pos] = poly_mutate_gene(rng, buf[pos], lo, hi);
            } else {
                let step = sigma * (hi - lo) * normal_sample(rng);
                buf[pos] = (buf[pos] + step).clamp(lo, hi);
            }
        }
        pop.extend_from_slice(&buf);
    }
}

#[pyclass]
pub struct ContinuousSession {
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
    parallel_threshold: usize,
    minimize: bool,
    rng: fastrand::Rng,
    scorer: RealScorer,
    constraint_scorer: Option<crate::constraints::ConstraintScorer>,
    repair: Option<Py<PyAny>>,
    eliminate_duplicates: bool,
    pop: Vec<f64>,
    scores: Vec<f64>,
    cvs: Vec<f64>,
    has_external_cvs: bool,
    eval_count: usize,
}

impl ContinuousSession {
    #[allow(clippy::too_many_arguments)]
    fn build(
        bounds: Vec<(f64, f64)>,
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
        eliminate_duplicates: bool,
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
        let n_genes = bounds.len();
        let scorer = RealScorer::from_py(
            n_genes,
            parallel_threshold,
            fitness_capsule,
            fitness_expr,
            fitness_batch,
            fitness_fn,
        )?;
        let constraint_scorer = crate::constraints::ConstraintScorer::from_py_real(
            n_genes,
            parallel_threshold,
            constraints_expr,
            constraints_batch,
            constraints_fn,
            eq_constraints_expr,
            eq_constraints_batch,
            eq_constraints_fn,
            eq_tol,
        )?;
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
            parallel_threshold,
            minimize,
            rng: crate::make_rng(seed),
            scorer,
            constraint_scorer,
            repair: repair.map(|r| r.unbind()),
            eliminate_duplicates,
            pop: vec![],
            scores: vec![],
            cvs: vec![],
            has_external_cvs: false,
            eval_count: 0,
        })
    }
}

#[pymethods]
impl ContinuousSession {
    #[new]
    #[pyo3(signature = (
        bounds,
        n_pop=1000,
        n_breed=100,
        n_mutate=100,
        crossover="sbx".to_string(),
        selection="elitism".to_string(),
        tournament_k=3,
        mutation_sigma=0.1,
        seed=None,
        parallel_threshold=4096,
        fitness_expr=None,
        fitness_batch=None,
        fitness_fn=None,
        init_pop=true,
        constraints_expr=None,
        constraints_batch=None,
        constraints_fn=None,
        mutation="gaussian".to_string(),
        initial_population=None,
        minimize=false,
        eq_constraints_expr=None,
        eq_constraints_batch=None,
        eq_constraints_fn=None,
        eq_tol=1e-6,
        repair=None,
        eliminate_duplicates=false,
        fitness_capsule=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        py: Python<'_>,
        bounds: Vec<(f64, f64)>,
        n_pop: usize,
        n_breed: usize,
        n_mutate: usize,
        crossover: String,
        selection: String,
        tournament_k: usize,
        mutation_sigma: f64,
        seed: Option<u64>,
        parallel_threshold: usize,
        fitness_expr: Option<Bound<'_, PyAny>>,
        fitness_batch: Option<Bound<'_, PyAny>>,
        fitness_fn: Option<Bound<'_, PyAny>>,
        init_pop: bool,
        constraints_expr: Option<Vec<Bound<'_, PyAny>>>,
        constraints_batch: Option<Bound<'_, PyAny>>,
        constraints_fn: Option<Bound<'_, PyAny>>,
        mutation: String,
        initial_population: Option<Vec<Vec<f64>>>,
        minimize: bool,
        eq_constraints_expr: Option<Vec<Bound<'_, PyAny>>>,
        eq_constraints_batch: Option<Bound<'_, PyAny>>,
        eq_constraints_fn: Option<Bound<'_, PyAny>>,
        eq_tol: f64,
        repair: Option<Bound<'_, PyAny>>,
        eliminate_duplicates: bool,
        fitness_capsule: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut session = Self::build(
            bounds,
            n_pop,
            n_breed,
            n_mutate,
            crossover,
            selection,
            tournament_k,
            mutation,
            mutation_sigma,
            seed,
            parallel_threshold,
            minimize,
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
            eliminate_duplicates,
        )?;
        if let Some(init) = initial_population {
            session.pop = seed_real_pop(
                &mut session.rng,
                &session.bounds,
                session.n_pop,
                session.parallel_threshold,
                Some(init),
            )?;
            crate::repair_real_pop(
                py,
                session.repair.as_ref(),
                &mut session.pop,
                &session.bounds,
            )?;
            session.evaluate(py)?;
        } else if init_pop {
            session.create_random_pop(py)?;
        }
        Ok(session)
    }

    fn create_random_pop(&mut self, py: Python<'_>) -> PyResult<()> {
        self.pop = create_random_real_pop(
            &mut self.rng,
            &self.bounds,
            self.n_pop,
            self.parallel_threshold,
        );
        crate::repair_real_pop(py, self.repair.as_ref(), &mut self.pop, &self.bounds)?;
        self.evaluate(py)
    }

    fn evaluate(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.eliminate_duplicates {
            crate::dedup_flat_slice(&mut self.pop, self.n_genes, |c| {
                c.iter().map(|v| v.to_bits()).collect::<Vec<u64>>()
            });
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
            Some(cs) => cs.eval_real(py, &self.pop, self.n_genes)?,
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
        let (new_pop, _, _) = breed_real_pop(
            &mut self.rng,
            &self.pop,
            &self.scores,
            cvs,
            &self.bounds,
            self.n_breed,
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
        mutate_real_pop(
            &mut self.rng,
            &mut self.pop,
            &self.bounds,
            self.n_mutate,
            self.mutation_sigma,
            &self.mutation,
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
        let (new_pop, elite_scores, elite_cvs) = breed_real_pop(
            &mut self.rng,
            &self.pop,
            &self.scores,
            cvs,
            &self.bounds,
            self.n_breed,
            &self.crossover,
            &self.selection,
            self.tournament_k,
        );
        let n_elites = elite_scores.len();
        self.pop = new_pop;
        mutate_real_pop(
            &mut self.rng,
            &mut self.pop,
            &self.bounds,
            self.n_mutate,
            self.mutation_sigma,
            &self.mutation,
        );
        crate::repair_real_pop(
            py,
            self.repair.as_ref(),
            &mut self.pop[n_elites * self.n_genes..],
            &self.bounds,
        )?;
        self.evaluate_tail(py, n_elites, elite_scores, elite_cvs)
    }

    fn add_random_pop(&mut self, py: Python<'_>) -> PyResult<()> {
        let prev_n = self.pop.len() / self.n_genes;
        let mut extra = create_random_real_pop(
            &mut self.rng,
            &self.bounds,
            self.n_pop,
            self.parallel_threshold,
        );
        crate::repair_real_pop(py, self.repair.as_ref(), &mut extra, &self.bounds)?;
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
    fn population(&self) -> Vec<Vec<f64>> {
        self.pop
            .chunks_exact(self.n_genes)
            .map(|c| c.to_vec())
            .collect()
    }

    #[setter]
    fn set_population(&mut self, pop: Vec<Vec<f64>>) -> PyResult<()> {
        let mut flat = Vec::with_capacity(pop.len() * self.n_genes);
        for (i, row) in pop.iter().enumerate() {
            if row.len() != self.n_genes {
                return Err(PyValueError::new_err(format!(
                    "population[{i}] has length {}, expected {}",
                    row.len(),
                    self.n_genes
                )));
            }
            for (j, (&val, &(lo, hi))) in row.iter().zip(self.bounds.iter()).enumerate() {
                if !val.is_finite() {
                    return Err(PyValueError::new_err(format!(
                        "population[{i}][{j}] must be finite"
                    )));
                }
                flat.push(val.clamp(lo, hi));
            }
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
        let mut vals = crate::extract_f64_vec(scores)?;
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
        match crate::ask_tell::extract_tell_cvs(cvs, cur_n)? {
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
        let mut vals = crate::extract_f64_vec(scores)?;
        if vals.len() != cur_n {
            return Err(PyValueError::new_err(format!(
                "scores length ({}) must match population size ({cur_n})",
                vals.len()
            )));
        }
        let parsed_cvs = crate::ask_tell::extract_tell_cvs(constraint_violations, cur_n)?;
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
        let idx = crate::constraints::best_index(&self.scores, cvs)?;
        let val = self.scores[idx];
        Some(if self.minimize { -val } else { val })
    }

    #[getter]
    fn best_individual(&self) -> Option<Vec<f64>> {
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
        let idx = crate::constraints::best_index(&self.scores, cvs)?;
        Some(self.pop[idx * self.n_genes..(idx + 1) * self.n_genes].to_vec())
    }
}

impl ContinuousSession {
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
                prefix_cvs.extend(cs.eval_real(py, tail, self.n_genes)?);
            } else {
                prefix_cvs.clear();
                self.has_external_cvs = false;
            }
        }
        self.scores = prefix_scores;
        self.cvs = prefix_cvs;
        Ok(())
    }

    fn best_feasible_score(&self) -> Option<f64> {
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
        let idx = crate::constraints::best_index(&self.scores, cvs)?;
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
    bounds,
    n_pop,
    n_gen,
    n_breed,
    n_mutate,
    n_compound,
    crossover,
    selection,
    tournament_k,
    mutation_sigma,
    seed,
    parallel_threshold,
    fitness_expr,
    fitness_batch,
    fitness_fn,
    on_generation=None,
    constraints_expr=None,
    constraints_batch=None,
    constraints_fn=None,
    mutation="gaussian".to_string(),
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
    algorithm="ga".to_string(),
    max_time=None,
    max_evals=None,
    eliminate_duplicates=false,
    pso_topology="gbest".to_string(),
    fitness_capsule=None,
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn run_real_ga(
    py: Python<'_>,
    bounds: Vec<(f64, f64)>,
    n_pop: usize,
    n_gen: usize,
    n_breed: usize,
    n_mutate: usize,
    n_compound: usize,
    crossover: String,
    selection: String,
    tournament_k: usize,
    mutation_sigma: f64,
    seed: Option<u64>,
    parallel_threshold: usize,
    fitness_expr: Option<Bound<'_, PyAny>>,
    fitness_batch: Option<Bound<'_, PyAny>>,
    fitness_fn: Option<Bound<'_, PyAny>>,
    on_generation: Option<Bound<'_, PyAny>>,
    constraints_expr: Option<Vec<Bound<'_, PyAny>>>,
    constraints_batch: Option<Bound<'_, PyAny>>,
    constraints_fn: Option<Bound<'_, PyAny>>,
    mutation: String,
    patience: Option<usize>,
    tol: f64,
    target_score: Option<f64>,
    initial_population: Option<Vec<Vec<f64>>>,
    minimize: bool,
    eq_constraints_expr: Option<Vec<Bound<'_, PyAny>>>,
    eq_constraints_batch: Option<Bound<'_, PyAny>>,
    eq_constraints_fn: Option<Bound<'_, PyAny>>,
    eq_tol: f64,
    repair: Option<Bound<'_, PyAny>>,
    algorithm: String,
    max_time: Option<f64>,
    max_evals: Option<usize>,
    eliminate_duplicates: bool,
    pso_topology: String,
    fitness_capsule: Option<Bound<'_, PyAny>>,
) -> PyResult<(Vec<Vec<f64>>, Vec<f64>, Option<Vec<f64>>, Vec<f64>)> {
    if algorithm == "cmaes" || algorithm == "sep-cmaes" {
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
        let n_genes = bounds.len();
        let scorer = RealScorer::from_py(
            n_genes,
            parallel_threshold,
            fitness_capsule,
            fitness_expr,
            fitness_batch,
            fitness_fn,
        )?;
        let constraint_scorer = crate::constraints::ConstraintScorer::from_py_real(
            n_genes,
            parallel_threshold,
            constraints_expr,
            constraints_batch,
            constraints_fn,
            eq_constraints_expr,
            eq_constraints_batch,
            eq_constraints_fn,
            eq_tol,
        )?;
        return crate::cmaes::run_cmaes(
            py,
            bounds,
            n_pop,
            n_gen,
            n_compound,
            mutation_sigma,
            seed,
            parallel_threshold,
            minimize,
            scorer,
            constraint_scorer,
            repair.map(|r| r.unbind()),
            on_generation,
            patience,
            tol,
            target_score,
            max_time,
            max_evals,
            algorithm == "sep-cmaes",
            initial_population,
        );
    }
    if algorithm == "pso" {
        let mut session = ContinuousSession::build(
            bounds,
            n_pop,
            n_breed,
            n_mutate,
            crossover,
            selection,
            tournament_k,
            mutation,
            mutation_sigma,
            seed,
            parallel_threshold,
            minimize,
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
            false,
        )?;
        return run_pso(
            py,
            &mut session,
            n_gen,
            n_compound,
            on_generation,
            patience,
            tol,
            target_score,
            max_time,
            max_evals,
            pso_topology,
            initial_population,
        );
    }
    let mut session = ContinuousSession::build(
        bounds,
        n_pop,
        n_breed,
        n_mutate,
        crossover,
        selection,
        tournament_k,
        mutation,
        mutation_sigma,
        seed,
        parallel_threshold,
        minimize,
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
        eliminate_duplicates,
    )?;
    if initial_population.is_some() {
        session.pop = seed_real_pop(
            &mut session.rng,
            &session.bounds,
            session.n_pop,
            session.parallel_threshold,
            initial_population,
        )?;
        crate::repair_real_pop(
            py,
            session.repair.as_ref(),
            &mut session.pop,
            &session.bounds,
        )?;
        session.evaluate(py)?;
    } else {
        session.create_random_pop(py)?;
    }

    let internal_target = target_score.map(|t| if minimize { -t } else { t });
    let mut stopper = crate::EarlyStopper::new(patience, tol, internal_target, max_time, max_evals);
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
                crate::StopReason::None => {}
                crate::StopReason::RoundPatience => break,
                crate::StopReason::Global => break 'outer,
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

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_pso(
    py: Python<'_>,
    session: &mut ContinuousSession,
    n_gen: usize,
    n_compound: usize,
    on_generation: Option<Bound<'_, PyAny>>,
    patience: Option<usize>,
    tol: f64,
    target_score: Option<f64>,
    max_time: Option<f64>,
    max_evals: Option<usize>,
    pso_topology: String,
    initial_population: Option<Vec<Vec<f64>>>,
) -> PyResult<(Vec<Vec<f64>>, Vec<f64>, Option<Vec<f64>>, Vec<f64>)> {
    if initial_population.is_some() {
        session.pop = seed_real_pop(
            &mut session.rng,
            &session.bounds,
            session.n_pop,
            session.parallel_threshold,
            initial_population,
        )?;
        crate::repair_real_pop(
            py,
            session.repair.as_ref(),
            &mut session.pop,
            &session.bounds,
        )?;
        session.evaluate(py)?;
    } else {
        session.create_random_pop(py)?;
    }

    let n_genes = session.n_genes;
    let n_particles = session.pop.len() / n_genes;
    let mut vel = vec![0.0f64; n_particles * n_genes];
    for (j, &(lo, hi)) in session.bounds.iter().enumerate() {
        let span = 0.2 * (hi - lo);
        for p in 0..n_particles {
            vel[p * n_genes + j] = (2.0 * session.rng.f64() - 1.0) * span;
        }
    }

    let mut pbest_pos = session.pop.clone();
    let mut pbest_scores = session.scores.clone();
    let mut pbest_cvs = session.cvs.clone();

    let has_c = session.constraint_scorer.is_some();
    let cvs_ref = if has_c {
        Some(pbest_cvs.as_slice())
    } else {
        None
    };
    let gbest_idx = crate::constraints::best_index(&pbest_scores, cvs_ref).unwrap_or(0);
    let mut gbest_pos = pbest_pos[gbest_idx * n_genes..(gbest_idx + 1) * n_genes].to_vec();
    let mut gbest_score = pbest_scores[gbest_idx];
    let mut gbest_cv = if has_c { pbest_cvs[gbest_idx] } else { 0.0 };

    let w = 0.729;
    let c1 = 1.49445;
    let c2 = 1.49445;
    let internal_target = target_score.map(|t| if session.minimize { -t } else { t });
    let mut stopper = crate::EarlyStopper::new(patience, tol, internal_target, max_time, max_evals);
    let mut history = Vec::with_capacity(n_compound * n_gen);

    let use_lbest = pso_topology == "lbest" && n_particles >= 3;
    let total_gens = n_compound * n_gen;
    let stag_limit = (25 + 2 * n_genes).max(35);
    let stag_tol = tol.max(1e-9);
    let mut stag_best_score = gbest_score;
    let mut stag_best_cv = gbest_cv;
    let mut stag_count = 0usize;

    for g in 0..total_gens {
        if stopper.budget_exhausted(session.eval_count) {
            break;
        }
        let redisperse =
            !use_lbest && stag_count >= stag_limit && n_particles >= 2 && g + 1 < total_gens;
        if redisperse {
            stag_count = 0;
            session.pop[..n_genes].copy_from_slice(&gbest_pos);
            vel[..n_genes].fill(0.0);
            let half = (n_particles / 2).max(1);
            for p in 1..n_particles {
                let base = p * n_genes;
                let global_explore = p <= half;
                for (j, &(lo, hi)) in session.bounds.iter().enumerate() {
                    let span = hi - lo;
                    if global_explore {
                        session.pop[base + j] = lo + session.rng.f64() * span;
                        vel[base + j] = (2.0 * session.rng.f64() - 1.0) * 0.2 * span;
                    } else {
                        let jitter = (2.0 * session.rng.f64() - 1.0) * 0.05 * span;
                        session.pop[base + j] = (gbest_pos[j] + jitter).clamp(lo, hi);
                        vel[base + j] = (2.0 * session.rng.f64() - 1.0) * 0.05 * span;
                    }
                }
            }
        } else {
            for p in 0..n_particles {
                let base = p * n_genes;
                let best_neighbor = if use_lbest {
                    let left = (p + n_particles - 1) % n_particles;
                    let right = (p + 1) % n_particles;
                    let mut bn = left;
                    let bn_cv = if has_c { pbest_cvs[bn] } else { 0.0 };
                    let p_cv = if has_c { pbest_cvs[p] } else { 0.0 };
                    if crate::constraints::deb_better(
                        pbest_scores[p],
                        p_cv,
                        pbest_scores[bn],
                        bn_cv,
                    ) {
                        bn = p;
                    }
                    let bn_cv2 = if has_c { pbest_cvs[bn] } else { 0.0 };
                    let r_cv = if has_c { pbest_cvs[right] } else { 0.0 };
                    if crate::constraints::deb_better(
                        pbest_scores[right],
                        r_cv,
                        pbest_scores[bn],
                        bn_cv2,
                    ) {
                        bn = right;
                    }
                    &pbest_pos[bn * n_genes..(bn + 1) * n_genes]
                } else {
                    gbest_pos.as_slice()
                };
                for j in 0..n_genes {
                    let (lo, hi) = session.bounds[j];
                    let r1 = session.rng.f64();
                    let r2 = session.rng.f64();
                    let v_new = w * vel[base + j]
                        + c1 * r1 * (pbest_pos[base + j] - session.pop[base + j])
                        + c2 * r2 * (best_neighbor[j] - session.pop[base + j]);
                    let v_max = 0.5 * (hi - lo);
                    let v_clamped = v_new.clamp(-v_max, v_max);
                    let raw_pos = session.pop[base + j] + v_clamped;
                    if raw_pos < lo {
                        session.pop[base + j] = lo;
                        vel[base + j] = -0.5 * v_clamped;
                    } else if raw_pos > hi {
                        session.pop[base + j] = hi;
                        vel[base + j] = -0.5 * v_clamped;
                    } else {
                        session.pop[base + j] = raw_pos;
                        vel[base + j] = v_clamped;
                    }
                }
            }
        }
        crate::repair_real_pop(
            py,
            session.repair.as_ref(),
            &mut session.pop,
            &session.bounds,
        )?;
        session.evaluate(py)?;

        for p in 0..n_particles {
            let sc = session.scores[p];
            let cv = if has_c { session.cvs[p] } else { 0.0 };
            let pb_cv = if has_c { pbest_cvs[p] } else { 0.0 };
            let accept_pbest = (redisperse && p > 0)
                || crate::constraints::deb_better(sc, cv, pbest_scores[p], pb_cv);
            if accept_pbest {
                let base = p * n_genes;
                pbest_pos[base..base + n_genes].copy_from_slice(&session.pop[base..base + n_genes]);
                pbest_scores[p] = sc;
                if has_c {
                    pbest_cvs[p] = cv;
                }
                if crate::constraints::deb_better(sc, cv, gbest_score, gbest_cv) {
                    gbest_score = sc;
                    gbest_cv = cv;
                    gbest_pos.copy_from_slice(&session.pop[base..base + n_genes]);
                }
            }
        }

        if crate::constraints::deb_better_tol(
            gbest_score,
            gbest_cv,
            stag_best_score,
            stag_best_cv,
            stag_tol,
        ) {
            stag_best_score = gbest_score;
            stag_best_cv = gbest_cv;
            stag_count = 0;
        } else {
            stag_count += 1;
        }

        let rep_score = if session.minimize {
            -gbest_score
        } else {
            gbest_score
        };
        history.push(rep_score);
        if let Some(ref cb) = on_generation {
            if cb.call1((g, rep_score))?.is_truthy().ok() == Some(false) {
                break;
            }
        }
        let feas_best = if gbest_cv <= 0.0 && !gbest_cv.is_nan() {
            Some(gbest_score)
        } else {
            None
        };
        if stopper.check(feas_best, session.eval_count) != crate::StopReason::None {
            break;
        }
    }

    // Ensure gbest is in slot 0 of final population.
    if n_particles > 0 {
        session.pop[..n_genes].copy_from_slice(&gbest_pos);
        session.scores[0] = gbest_score;
        if has_c {
            session.cvs[0] = gbest_cv;
        }
    }
    let _ = gbest_idx;
    Ok((
        session.population(),
        session.scores(),
        session.constraint_violations(),
        history,
    ))
}
