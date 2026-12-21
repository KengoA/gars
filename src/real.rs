use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::expr::CompiledExpr;

enum RealScorer {
    Expr {
        expr: CompiledExpr,
        par_threshold: usize,
    },
    Batch(Py<PyAny>),
    Single(Py<PyAny>),
}

impl RealScorer {
    fn from_py(
        n_genes: usize,
        parallel_threshold: usize,
        fitness_expr: Option<Bound<'_, PyAny>>,
        fitness_batch: Option<Bound<'_, PyAny>>,
        fitness_fn: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if let Some(expr_obj) = fitness_expr {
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
                "Provide one of fitness_expr, fitness_batch, or fitness",
            ))
        }
    }

    fn evaluate(&self, py: Python<'_>, pop: &[f64], n_genes: usize) -> PyResult<Vec<f64>> {
        if pop.is_empty() || n_genes == 0 {
            return Ok(vec![]);
        }
        let n_pop = pop.len() / n_genes;
        match self {
            Self::Expr {
                expr,
                par_threshold,
            } => {
                if n_pop >= *par_threshold {
                    let mut out = vec![0.0f64; n_pop];
                    out.par_iter_mut()
                        .zip(pop.par_chunks_exact(n_genes))
                        .for_each(|(score, ind)| {
                            *score = expr.eval_f64(ind);
                        });
                    Ok(out)
                } else {
                    Ok(pop
                        .chunks_exact(n_genes)
                        .map(|ind| expr.eval_f64(ind))
                        .collect())
                }
            }
            Self::Batch(cb) => {
                let py_pop: Vec<Vec<f64>> = pop.chunks_exact(n_genes).map(|c| c.to_vec()).collect();
                let res = cb.bind(py).call1((py_pop,))?;
                let scores = res.extract::<Vec<f64>>()?;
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
                    let s = bound.call1((chunk.to_vec(),))?.extract::<f64>()?;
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
        pop.par_chunks_exact_mut(n_genes)
            .for_each_init(fastrand::Rng::new, |trng, slot| {
                fill_random_real(trng, bounds, slot);
            });
    } else {
        for slot in pop.chunks_exact_mut(n_genes) {
            fill_random_real(rng, bounds, slot);
        }
    }
    pop
}

#[inline]
fn normal_sample(rng: &mut fastrand::Rng) -> f64 {
    let u1 = rng.f64().max(1e-12);
    let u2 = rng.f64();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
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
    let eta = 15.0;
    match crossover {
        "blend" => {
            for j in 0..n_genes {
                let (lo, hi) = bounds[j];
                let a = p1[j].min(p2[j]);
                let b = p1[j].max(p2[j]);
                let d = 0.5 * (b - a);
                let c_lo = (a - d).max(lo);
                let c_hi = (b + d).min(hi);
                out.push(c_lo + rng.f64() * (c_hi - c_lo));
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
                let x1 = p1[j];
                let x2 = p2[j];
                if (x1 - x2).abs() <= 1e-14 || rng.bool() {
                    out.push(if rng.bool() { x1 } else { x2 });
                    continue;
                }
                let u = rng.f64().clamp(1e-12, 1.0 - 1e-12);
                let beta = if u <= 0.5 {
                    (2.0 * u).powf(1.0 / (eta + 1.0))
                } else {
                    (1.0 / (2.0 * (1.0 - u))).powf(1.0 / (eta + 1.0))
                };
                let child = if rng.bool() {
                    0.5 * ((1.0 + beta) * x1 + (1.0 - beta) * x2)
                } else {
                    0.5 * ((1.0 - beta) * x1 + (1.0 + beta) * x2)
                };
                out.push(child.clamp(lo, hi));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn breed_real_pop(
    rng: &mut fastrand::Rng,
    pop: &[f64],
    scores: &[f64],
    bounds: &[(f64, f64)],
    n_breed: usize,
    crossover: &str,
    selection: &str,
    tournament_k: usize,
) -> Vec<f64> {
    let n_genes = bounds.len();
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
        let i1 = crate::select_parent(rng, scores, elite_indices, selection, tournament_k);
        let i2 = crate::select_parent(rng, scores, elite_indices, selection, tournament_k);
        let p1 = &pop[i1 * n_genes..(i1 + 1) * n_genes];
        let p2 = &pop[i2 * n_genes..(i2 + 1) * n_genes];
        crossover_real_pair(rng, p1, p2, bounds, crossover, &mut out);
    }
    out
}

pub(crate) fn mutate_real_pop(
    rng: &mut fastrand::Rng,
    pop: &mut Vec<f64>,
    bounds: &[(f64, f64)],
    n_mutate: usize,
    sigma: f64,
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
            let step = sigma * (hi - lo) * normal_sample(rng);
            buf[pos] = (buf[pos] + step).clamp(lo, hi);
        }
        pop.extend_from_slice(&buf);
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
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
) -> PyResult<(Vec<Vec<f64>>, Vec<f64>)> {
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
        fitness_expr,
        fitness_batch,
        fitness_fn,
    )?;

    let mut rng = crate::make_rng(seed);
    let mut pop = create_random_real_pop(&mut rng, &bounds, n_pop, parallel_threshold);

    for _ in 0..n_compound {
        let mut scores = scorer.evaluate(py, &pop, n_genes)?;
        let mut stopped = false;
        for g in 0..n_gen {
            pop = breed_real_pop(
                &mut rng,
                &pop,
                &scores,
                &bounds,
                n_breed,
                &crossover,
                &selection,
                tournament_k,
            );
            mutate_real_pop(&mut rng, &mut pop, &bounds, n_mutate, mutation_sigma);
            scores = scorer.evaluate(py, &pop, n_genes)?;
            if let Some(ref cb) = on_generation {
                if let Some(best) = scores
                    .iter()
                    .copied()
                    .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                {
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
        let extra = create_random_real_pop(&mut rng, &bounds, n_pop, parallel_threshold);
        pop.extend_from_slice(&extra);
    }

    let scores = scorer.evaluate(py, &pop, n_genes)?;
    let individuals: Vec<Vec<f64>> = pop.chunks_exact(n_genes).map(|c| c.to_vec()).collect();
    Ok((individuals, scores))
}
