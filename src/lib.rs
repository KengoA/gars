mod expr;
mod nsga2;
mod real;

use std::ffi::c_void;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyCapsule;
use rayon::prelude::*;

const CAPSULE_NAME: &[u8] = b"gars.batch_scorer\0";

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

enum OwnedScorer {
    Capsule {
        func: unsafe extern "C" fn(
            rows: *const i64,
            n_pop: usize,
            n_genes: usize,
            out_scores: *mut f64,
            user_data: *const c_void,
        ),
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
                .as_ptr() as *const CapsuleScorer;
            let cs = unsafe { &*ptr };
            Ok(Self::Capsule {
                func: cs.func,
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

    fn evaluate(
        &self,
        py: Python<'_>,
        pop: &[i64],
        n_genes: usize,
        unique: bool,
    ) -> PyResult<Vec<f64>> {
        if pop.is_empty() || n_genes == 0 {
            return Ok(vec![]);
        }
        let n_pop = pop.len() / n_genes;
        let mut scores = match self {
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
                if n_pop >= *par_threshold {
                    let mut out = vec![0.0f64; n_pop];
                    out.par_iter_mut()
                        .zip(pop.par_chunks_exact(n_genes))
                        .for_each(|(score, ind)| {
                            *score = expr.eval(ind);
                        });
                    out
                } else {
                    pop.chunks_exact(n_genes)
                        .map(|ind| expr.eval(ind))
                        .collect()
                }
            }
            Self::Batch(cb) => {
                let py_pop: Vec<Vec<i64>> = pop.chunks_exact(n_genes).map(|c| c.to_vec()).collect();
                let res = cb.bind(py).call1((py_pop,))?;
                let scores = res.extract::<Vec<f64>>()?;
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
                    let s = bound.call1((chunk.to_vec(),))?.extract::<f64>()?;
                    scores.push(s);
                }
                scores
            }
        };

        if unique {
            for (idx, chunk) in pop.chunks_exact(n_genes).enumerate() {
                if has_duplicates(chunk) {
                    scores[idx] = f64::NEG_INFINITY;
                }
            }
        }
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

fn fill_random_individual(
    rng: &mut fastrand::Rng,
    slots: &[Vec<i64>],
    unique: bool,
    slot: &mut [i64],
) -> bool {
    if !unique {
        for (j, cands) in slots.iter().enumerate() {
            slot[j] = cands[rng.usize(..cands.len())];
        }
        return true;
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
    n_pop: usize,
    unique: bool,
    par_threshold: usize,
) -> PyResult<Vec<i64>> {
    let n_genes = slots.len();
    let mut pop = vec![0i64; n_pop * n_genes];
    let ok = if n_pop >= par_threshold {
        pop.par_chunks_exact_mut(n_genes)
            .map_init(fastrand::Rng::new, |trng, slot| {
                fill_random_individual(trng, slots, unique, slot)
            })
            .all(|x| x)
    } else {
        pop.chunks_exact_mut(n_genes)
            .all(|slot| fill_random_individual(rng, slots, unique, slot))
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
    elite_indices: &[usize],
    selection: &str,
    tournament_k: usize,
) -> usize {
    if selection == "tournament" {
        let k = tournament_k.max(1).min(scores.len());
        let mut best = rng.usize(..scores.len());
        for _ in 1..k {
            let cand = rng.usize(..scores.len());
            if scores[cand] > scores[best] {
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

    let mut p2_idx = (b + 1) % n;
    for offset in 1..=(n - (b - a + 1)) {
        let pos = (b + offset) % n;
        let mut chosen = None;
        for _ in 0..n {
            let cand = p2[p2_idx];
            p2_idx = (p2_idx + 1) % n;
            let in_slice = child[a..=b].contains(&cand)
                || (1..offset).any(|prev| child[(b + prev) % n] == cand);
            if !in_slice && slots[pos].contains(&cand) {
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
}

#[allow(clippy::too_many_arguments)]
fn breed_pop(
    rng: &mut fastrand::Rng,
    pop: &[i64],
    scores: &[f64],
    slots: &[Vec<i64>],
    n_breed: usize,
    unique: bool,
    crossover: &str,
    selection: &str,
    tournament_k: usize,
) -> Vec<i64> {
    let n_genes = slots.len();
    let n = scores.len();
    if n == 0 {
        return vec![];
    }
    let n_elites = n.min((n_breed / 4).max(2));
    let mut order: Vec<usize> = (0..n).collect();
    order.select_nth_unstable_by(n_elites - 1, |&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let elite_indices = &order[..n_elites];

    let mut out = Vec::with_capacity((n_elites + n_breed) * n_genes);
    for &idx in elite_indices {
        out.extend_from_slice(&pop[idx * n_genes..(idx + 1) * n_genes]);
    }

    let mut child = vec![0i64; n_genes];
    for _ in 0..n_breed {
        let i1 = select_parent(rng, scores, elite_indices, selection, tournament_k);
        let i2 = select_parent(rng, scores, elite_indices, selection, tournament_k);
        let p1 = &pop[i1 * n_genes..(i1 + 1) * n_genes];
        let p2 = &pop[i2 * n_genes..(i2 + 1) * n_genes];

        if unique {
            order_crossover(rng, p1, p2, slots, &mut child);
            out.extend_from_slice(&child);
        } else if crossover == "one_point" && n_genes > 1 {
            let split = rng.usize(1..n_genes);
            out.extend_from_slice(&p1[..split]);
            out.extend_from_slice(&p2[split..]);
        } else {
            for j in 0..n_genes {
                out.push(if rng.bool() { p1[j] } else { p2[j] });
            }
        }
    }
    out
}

pub(crate) fn mutate_pop(
    rng: &mut fastrand::Rng,
    pop: &mut Vec<i64>,
    slots: &[Vec<i64>],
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
            if unique && n_genes >= 2 {
                let other = (pos + 1 + rng.usize(..(n_genes - 1))) % n_genes;
                if slots[pos].contains(&buf[other]) && slots[other].contains(&buf[pos]) {
                    buf.swap(pos, other);
                    continue;
                }
                let cands = &slots[pos];
                let mut picked = cands[rng.usize(..cands.len())];
                if buf.contains(&picked) {
                    if let Some(&alt) = cands.iter().find(|v| !buf.contains(v)) {
                        picked = alt;
                    }
                }
                buf[pos] = picked;
            } else {
                let cands = &slots[pos];
                buf[pos] = cands[rng.usize(..cands.len())];
            }
        }
        pop.extend_from_slice(&buf);
    }
}

#[pyclass]
pub struct GASession {
    slots: Vec<Vec<i64>>,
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
    rng: fastrand::Rng,
    scorer: OwnedScorer,
    pop: Vec<i64>,
    scores: Vec<f64>,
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
        fitness_capsule: Option<Bound<'_, PyAny>>,
        fitness_expr: Option<Bound<'_, PyAny>>,
        fitness_batch: Option<Bound<'_, PyAny>>,
        fitness_fn: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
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
        let n_genes = slots.len();
        Ok(Self {
            slots,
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
            rng: make_rng(seed),
            scorer,
            pop: vec![],
            scores: vec![],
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
            fitness_capsule,
            fitness_expr,
            fitness_batch,
            fitness_fn,
        )?;
        if init_pop {
            session.create_random_pop(py)?;
        }
        Ok(session)
    }

    pub(crate) fn create_random_pop(&mut self, py: Python<'_>) -> PyResult<()> {
        self.pop = create_random_pop(
            &mut self.rng,
            &self.slots,
            self.n_pop,
            self.unique,
            self.parallel_threshold,
        )?;
        self.scores = self
            .scorer
            .evaluate(py, &self.pop, self.n_genes, self.unique)?;
        Ok(())
    }

    fn evaluate(&mut self, py: Python<'_>) -> PyResult<()> {
        self.scores = self
            .scorer
            .evaluate(py, &self.pop, self.n_genes, self.unique)?;
        Ok(())
    }

    fn breed(&mut self) {
        self.pop = breed_pop(
            &mut self.rng,
            &self.pop,
            &self.scores,
            &self.slots,
            self.n_breed,
            self.unique,
            &self.crossover,
            &self.selection,
            self.tournament_k,
        );
    }

    fn mutate(&mut self) {
        mutate_pop(
            &mut self.rng,
            &mut self.pop,
            &self.slots,
            self.n_mutate,
            self.max_swaps,
            self.unique,
        );
    }

    fn step(&mut self, py: Python<'_>) -> PyResult<()> {
        self.breed();
        self.mutate();
        self.evaluate(py)
    }

    fn add_random_pop(&mut self, py: Python<'_>) -> PyResult<()> {
        let extra = create_random_pop(
            &mut self.rng,
            &self.slots,
            self.n_pop,
            self.unique,
            self.parallel_threshold,
        )?;
        self.pop.extend_from_slice(&extra);
        self.evaluate(py)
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
        self.scores.clone()
    }

    #[getter]
    fn best_score(&self) -> Option<f64> {
        self.scores
            .iter()
            .copied()
            .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
    }

    #[getter]
    fn best_individual(&self) -> Option<Vec<i64>> {
        let (idx, _) = self
            .scores
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))?;
        Some(self.pop[idx * self.n_genes..(idx + 1) * self.n_genes].to_vec())
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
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
) -> PyResult<(Vec<Vec<i64>>, Vec<f64>)> {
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
        fitness_capsule,
        fitness_expr,
        fitness_batch,
        fitness_fn,
    )?;
    session.create_random_pop(py)?;

    for _ in 0..n_compound {
        session.evaluate(py)?;
        let mut stopped = false;
        for g in 0..n_gen {
            session.step(py)?;
            if let Some(ref cb) = on_generation {
                if let Some(best) = session.best_score() {
                    if cb.call1((g, best))?.is_truthy().ok() == Some(false) {
                        stopped = true;
                        break;
                    }
                }
            }
        }
        if stopped {
            break;
        }
        let extra = create_random_pop(
            &mut session.rng,
            &session.slots,
            n_pop,
            unique,
            parallel_threshold,
        )?;
        session.pop.extend_from_slice(&extra);
    }

    session.evaluate(py)?;
    Ok((session.population(), session.scores()))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<GASession>()?;
    m.add_function(wrap_pyfunction!(run_ga, m)?)?;
    m.add_function(wrap_pyfunction!(real::run_real_ga, m)?)?;
    m.add_function(wrap_pyfunction!(nsga2::run_discrete_nsga2, m)?)?;
    m.add_function(wrap_pyfunction!(nsga2::run_continuous_nsga2, m)?)?;
    Ok(())
}
