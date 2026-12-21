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

unsafe extern "C" fn default_sum_scorer(
    rows: *const i64,
    n_pop: usize,
    n_genes: usize,
    out_scores: *mut f64,
    _user_data: *const c_void,
) {
    let flat = std::slice::from_raw_parts(rows, n_pop * n_genes);
    let out = std::slice::from_raw_parts_mut(out_scores, n_pop);
    out.par_iter_mut()
        .zip(flat.par_chunks_exact(n_genes))
        .for_each(|(score, ind)| {
            *score = ind.iter().map(|&v| v as f64).sum();
        });
}

struct KnapsackData {
    weights: Vec<f64>,
    values: Vec<f64>,
    capacity: f64,
}

#[repr(C)]
struct OwnedKnapsackCapsule {
    scorer: CapsuleScorer,
    _data: Box<KnapsackData>,
}

unsafe impl Send for OwnedKnapsackCapsule {}

unsafe extern "C" fn knapsack_scorer(
    rows: *const i64,
    n_pop: usize,
    n_genes: usize,
    out_scores: *mut f64,
    user_data: *const c_void,
) {
    let data = &*(user_data as *const KnapsackData);
    let flat = std::slice::from_raw_parts(rows, n_pop * n_genes);
    let out = std::slice::from_raw_parts_mut(out_scores, n_pop);
    out.par_iter_mut()
        .zip(flat.par_chunks_exact(n_genes))
        .for_each(|(score, ind)| {
            let mut wt = 0.0;
            let mut val = 0.0;
            for (j, &g) in ind.iter().enumerate() {
                if g != 0 {
                    wt += data.weights[j];
                    val += data.values[j];
                }
            }
            *score = if wt <= data.capacity {
                val
            } else {
                data.capacity - wt
            };
        });
}

unsafe extern "C" fn nqueens_scorer(
    rows: *const i64,
    n_pop: usize,
    n_genes: usize,
    out_scores: *mut f64,
    _user_data: *const c_void,
) {
    let flat = std::slice::from_raw_parts(rows, n_pop * n_genes);
    let out = std::slice::from_raw_parts_mut(out_scores, n_pop);
    out.par_iter_mut()
        .zip(flat.par_chunks_exact(n_genes))
        .for_each(|(score, ind)| {
            let mut conflicts = 0usize;
            for i in 0..n_genes {
                for j in (i + 1)..n_genes {
                    if (ind[i] - ind[j]).abs() == (j - i) as i64 {
                        conflicts += 1;
                    }
                }
            }
            *score = -(conflicts as f64);
        });
}

#[pyfunction]
fn make_sum_scorer_capsule(py: Python<'_>) -> PyResult<Py<PyCapsule>> {
    let scorer = CapsuleScorer {
        func: default_sum_scorer,
        user_data: 0,
    };
    let cap = PyCapsule::new_with_value(py, scorer, c"gars.batch_scorer")?;
    Ok(cap.unbind())
}

#[pyfunction]
fn make_knapsack_scorer_capsule(
    py: Python<'_>,
    weights: Vec<f64>,
    values: Vec<f64>,
    capacity: f64,
) -> PyResult<Py<PyCapsule>> {
    if weights.len() != values.len() {
        return Err(PyValueError::new_err(
            "weights and values must have same length",
        ));
    }
    let data = Box::new(KnapsackData {
        weights,
        values,
        capacity,
    });
    let user_data = (&*data as *const KnapsackData) as usize;
    let owned = OwnedKnapsackCapsule {
        scorer: CapsuleScorer {
            func: knapsack_scorer,
            user_data,
        },
        _data: data,
    };
    let cap = PyCapsule::new_with_value(py, owned, c"gars.batch_scorer")?;
    Ok(cap.unbind())
}

#[pyfunction]
fn make_nqueens_scorer_capsule(py: Python<'_>) -> PyResult<Py<PyCapsule>> {
    let scorer = CapsuleScorer {
        func: nqueens_scorer,
        user_data: 0,
    };
    let cap = PyCapsule::new_with_value(py, scorer, c"gars.batch_scorer")?;
    Ok(cap.unbind())
}

enum Scorer<'py> {
    Capsule {
        func: unsafe extern "C" fn(
            rows: *const i64,
            n_pop: usize,
            n_genes: usize,
            out_scores: *mut f64,
            user_data: *const c_void,
        ),
        user_data: usize,
    },
    Batch(Bound<'py, PyAny>),
    Single(Bound<'py, PyAny>),
}

impl<'py> Scorer<'py> {
    fn evaluate(
        &self,
        _py: Python<'py>,
        pop: &[i64],
        n_genes: usize,
        unique: bool,
    ) -> PyResult<Vec<f64>> {
        if pop.is_empty() || n_genes == 0 {
            return Ok(vec![]);
        }
        let n_pop = pop.len() / n_genes;
        let mut scores = match self {
            Scorer::Capsule { func, user_data } => {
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
            Scorer::Batch(cb) => {
                let py_pop: Vec<Vec<i64>> = pop.chunks_exact(n_genes).map(|c| c.to_vec()).collect();
                let res = cb.call1((py_pop,))?;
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
            Scorer::Single(cb) => {
                let mut scores = Vec::with_capacity(n_pop);
                for chunk in pop.chunks_exact(n_genes) {
                    let s = cb.call1((chunk.to_vec(),))?.extract::<f64>()?;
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

fn has_duplicates(slice: &[i64]) -> bool {
    for (i, &v) in slice.iter().enumerate() {
        if slice[..i].contains(&v) {
            return true;
        }
    }
    false
}

fn make_rng(seed: Option<u64>) -> fastrand::Rng {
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
) {
    if !unique {
        for (j, cands) in slots.iter().enumerate() {
            slot[j] = cands[rng.usize(..cands.len())];
        }
        return;
    }

    let mut avail = Vec::new();
    loop {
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
            break;
        }
    }
}

fn create_random_pop(
    rng: &mut fastrand::Rng,
    slots: &[Vec<i64>],
    n_pop: usize,
    unique: bool,
    par_threshold: usize,
) -> Vec<i64> {
    let n_genes = slots.len();
    let mut pop = vec![0i64; n_pop * n_genes];
    if n_pop >= par_threshold {
        pop.par_chunks_exact_mut(n_genes)
            .for_each_init(fastrand::Rng::new, |trng, slot| {
                fill_random_individual(trng, slots, unique, slot);
            });
        return pop;
    }

    for slot in pop.chunks_exact_mut(n_genes) {
        fill_random_individual(rng, slots, unique, slot);
    }
    pop
}

fn select_parent(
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

fn breed_pop(
    rng: &mut fastrand::Rng,
    pop: &[i64],
    scores: &[f64],
    n_genes: usize,
    n_breed: usize,
    crossover: &str,
    selection: &str,
    tournament_k: usize,
) -> Vec<i64> {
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

    for _ in 0..n_breed {
        let i1 = select_parent(rng, scores, elite_indices, selection, tournament_k);
        let i2 = select_parent(rng, scores, elite_indices, selection, tournament_k);
        let p1 = &pop[i1 * n_genes..(i1 + 1) * n_genes];
        let p2 = &pop[i2 * n_genes..(i2 + 1) * n_genes];

        if crossover == "one_point" && n_genes > 1 {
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

fn mutate_pop(
    rng: &mut fastrand::Rng,
    pop: &mut Vec<i64>,
    slots: &[Vec<i64>],
    n_mutate: usize,
    max_swaps: usize,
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
            let cands = &slots[pos];
            buf[pos] = cands[rng.usize(..cands.len())];
        }
        pop.extend_from_slice(&buf);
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
    fitness_batch: Option<Bound<'_, PyAny>>,
    fitness_fn: Option<Bound<'_, PyAny>>,
) -> PyResult<(Vec<Vec<i64>>, Vec<f64>)> {
    if slots.is_empty() {
        return Err(PyValueError::new_err("slots cannot be empty"));
    }
    for (j, s) in slots.iter().enumerate() {
        if s.is_empty() {
            return Err(PyValueError::new_err(format!("slot {j} cannot be empty")));
        }
    }

    let scorer = if let Some(cap_obj) = fitness_capsule {
        let cap = cap_obj.cast::<PyCapsule>()?;
        let ptr = cap
            .pointer_checked(Some(unsafe {
                std::ffi::CStr::from_bytes_with_nul_unchecked(CAPSULE_NAME)
            }))?
            .as_ptr() as *const CapsuleScorer;
        let cs = unsafe { &*ptr };
        Scorer::Capsule {
            func: cs.func,
            user_data: cs.user_data,
        }
    } else if let Some(batch_cb) = fitness_batch {
        Scorer::Batch(batch_cb)
    } else if let Some(single_cb) = fitness_fn {
        Scorer::Single(single_cb)
    } else {
        return Err(PyValueError::new_err(
            "Provide one of fitness_capsule, fitness_batch, or fitness",
        ));
    };

    let n_genes = slots.len();
    let mut rng = make_rng(seed);
    let mut pop = create_random_pop(&mut rng, &slots, n_pop, unique, parallel_threshold);

    for _ in 0..n_compound {
        let mut scores = scorer.evaluate(py, &pop, n_genes, unique)?;
        for _ in 0..n_gen {
            pop = breed_pop(
                &mut rng,
                &pop,
                &scores,
                n_genes,
                n_breed,
                &crossover,
                &selection,
                tournament_k,
            );
            mutate_pop(&mut rng, &mut pop, &slots, n_mutate, max_swaps);
            scores = scorer.evaluate(py, &pop, n_genes, unique)?;
        }
        let extra = create_random_pop(&mut rng, &slots, n_pop, unique, parallel_threshold);
        pop.extend_from_slice(&extra);
    }

    let scores = scorer.evaluate(py, &pop, n_genes, unique)?;
    let individuals: Vec<Vec<i64>> = pop.chunks_exact(n_genes).map(|c| c.to_vec()).collect();
    Ok((individuals, scores))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_ga, m)?)?;
    m.add_function(wrap_pyfunction!(make_sum_scorer_capsule, m)?)?;
    m.add_function(wrap_pyfunction!(make_knapsack_scorer_capsule, m)?)?;
    m.add_function(wrap_pyfunction!(make_nqueens_scorer_capsule, m)?)?;
    Ok(())
}
