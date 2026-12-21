use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::constraints::{self, ConstraintScorer};
use crate::real::{normal_sample, RealScorer};
use crate::{repair_real_pop, EarlyStopper};

/// Symmetric Jacobi eigendecomposition of an `n x n` matrix `a`.
/// Returns `(eigenvalues, eigenvectors_columns)` where `eigenvectors[row][col]` is component `row`
/// of eigenvector `col`.
fn jacobi_eigen(mut a: Vec<Vec<f64>>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    let mut v = vec![vec![0.0f64; n]; n];
    #[allow(clippy::needless_range_loop)]
    for i in 0..n {
        v[i][i] = 1.0;
    }
    let max_iter = 50 * n * n;
    for _ in 0..max_iter {
        let mut p = 0usize;
        let mut q = if n > 1 { 1 } else { 0 };
        let mut max_off = 0.0f64;
        for (i, row) in a.iter().enumerate() {
            for (j, &val) in row.iter().enumerate().skip(i + 1) {
                let av = val.abs();
                if av > max_off {
                    max_off = av;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-12 || n <= 1 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        #[allow(clippy::needless_range_loop)]
        for r in 0..n {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
        #[allow(clippy::needless_range_loop)]
        for r in 0..n {
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }
    let evals = (0..n).map(|i| a[i][i].max(1e-12)).collect();
    (evals, v)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn run_cmaes(
    py: Python<'_>,
    bounds: Vec<(f64, f64)>,
    n_pop: usize,
    n_gen: usize,
    n_compound: usize,
    mutation_sigma: f64,
    seed: Option<u64>,
    parallel_threshold: usize,
    minimize: bool,
    scorer: RealScorer,
    constraint_scorer: Option<ConstraintScorer>,
    repair: Option<Py<PyAny>>,
    on_generation: Option<Bound<'_, PyAny>>,
    patience: Option<usize>,
    tol: f64,
    target_score: Option<f64>,
    max_time: Option<f64>,
    max_evals: Option<usize>,
    diagonal: bool,
    initial_population: Option<Vec<Vec<f64>>>,
) -> PyResult<(Vec<Vec<f64>>, Vec<f64>, Option<Vec<f64>>, Vec<f64>)> {
    let n = bounds.len();
    let base_lambda = n_pop.max(4);
    let nf = n as f64;
    let chi_n = nf.sqrt() * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf));

    let mut rng = crate::make_rng(seed);
    let mut mean: Vec<f64> = if let Some(ref init) = initial_population {
        if init.is_empty() {
            bounds.iter().map(|&(lo, hi)| 0.5 * (lo + hi)).collect()
        } else {
            if init[0].len() != n {
                return Err(PyValueError::new_err(format!(
                    "initial_population[0] has length {}, expected {n}",
                    init[0].len()
                )));
            }
            init[0]
                .iter()
                .zip(bounds.iter())
                .map(|(&v, &(lo, hi))| v.clamp(lo, hi))
                .collect()
        }
    } else {
        bounds.iter().map(|&(lo, hi)| 0.5 * (lo + hi)).collect()
    };

    let spans: Vec<f64> = bounds.iter().map(|&(lo, hi)| hi - lo).collect();
    let init_sigma = (mutation_sigma * spans.iter().sum::<f64>() / nf).max(1e-6);

    let internal_target = target_score.map(|t| if minimize { -t } else { t });
    let mut stopper = EarlyStopper::new(patience, tol, internal_target, max_time, max_evals);
    let mut eval_count = 0usize;
    let mut history = Vec::with_capacity(n_compound * n_gen);

    let mut best_overall_ind = mean.clone();
    let mut best_overall_score = f64::NEG_INFINITY;
    let mut best_overall_cv = 0.0f64;

    let mut last_pop = vec![0.0f64; base_lambda * n];
    let mut last_scores = vec![0.0f64; base_lambda];
    let mut last_cvs = vec![0.0f64; base_lambda];

    let total_gens = n_compound * n_gen;
    let mut g_total = 0usize;

    'outer: for round in 0..n_compound {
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

        if round > 0 {
            for (j, &(lo, hi)) in bounds.iter().enumerate() {
                mean[j] = lo + rng.f64() * (hi - lo);
            }
        }
        let mut sigma = init_sigma;
        let mut p_sigma = vec![0.0f64; n];
        let mut p_c = vec![0.0f64; n];
        let mut c_diag = vec![1.0f64; n];
        let mut c_mat = if diagonal {
            vec![]
        } else {
            let mut m = vec![vec![0.0f64; n]; n];
            #[allow(clippy::needless_range_loop)]
            for i in 0..n {
                m[i][i] = 1.0;
            }
            m
        };
        let mut b_mat = if diagonal { vec![] } else { c_mat.clone() };
        let mut d_vec = vec![1.0f64; n];
        let mut inv_sqrt_c = if diagonal { vec![] } else { c_mat.clone() };
        let stag_limit = (20 + (30 * n) / lambda).max(25);
        let mut round_best = f64::NEG_INFINITY;
        let mut round_stale = 0usize;

        for g in 0..n_gen {
            // Sample lambda candidates.
            let mut pop = Vec::with_capacity(lambda * n);
            for _ in 0..lambda {
                let z: Vec<f64> = (0..n).map(|_| normal_sample(&mut rng)).collect();
                for i in 0..n {
                    let step = if diagonal {
                        d_vec[i] * z[i]
                    } else {
                        let mut s = 0.0;
                        for j in 0..n {
                            s += b_mat[i][j] * d_vec[j] * z[j];
                        }
                        s
                    };
                    let (lo, hi) = bounds[i];
                    pop.push((mean[i] + sigma * step).clamp(lo, hi));
                }
            }
            repair_real_pop(py, repair.as_ref(), &mut pop, &bounds)?;

            let mut scores = scorer.evaluate(py, &pop, n)?;
            if minimize {
                for s in &mut scores {
                    *s = -*s;
                }
            }
            let cvs = match &constraint_scorer {
                Some(cs) => cs.eval_real(py, &pop, n)?,
                None => vec![],
            };
            let cvs_opt = constraint_scorer.as_ref().map(|_| cvs.as_slice());

            let mut order: Vec<usize> = (0..lambda).collect();
            order.sort_by(|&a, &b| constraints::cmp_desc(&scores, cvs_opt, a, b));

            let best_i = order[0];
            let best_cv = cvs_opt.map(|c| c[best_i]).unwrap_or(0.0);
            if g_total == 0
                || constraints::deb_better(
                    scores[best_i],
                    best_cv,
                    best_overall_score,
                    best_overall_cv,
                )
            {
                best_overall_score = scores[best_i];
                best_overall_cv = best_cv;
                best_overall_ind = pop[best_i * n..(best_i + 1) * n].to_vec();
            }
            g_total += 1;

            let rep_score = if minimize {
                -scores[best_i]
            } else {
                scores[best_i]
            };
            history.push(rep_score);
            last_pop = pop;
            last_scores = scores;
            last_cvs = cvs;

            if let Some(ref cb) = on_generation {
                if cb.call1((g, rep_score))?.is_truthy().ok() == Some(false) {
                    break 'outer;
                }
            }
            let feas_best = if best_cv <= 0.0 {
                Some(best_overall_score)
            } else {
                None
            };
            eval_count += lambda;
            if stopper.should_stop(feas_best, eval_count) {
                break 'outer;
            }
            if n_compound > 1 {
                if last_scores[best_i] > round_best + 1e-9 {
                    round_best = last_scores[best_i];
                    round_stale = 0;
                } else {
                    round_stale += 1;
                    if round_stale >= stag_limit {
                        break;
                    }
                }
            }

            // Update mean.
            let old_mean = mean.clone();
            mean.fill(0.0);
            for (rank_i, &idx) in order.iter().take(mu).enumerate() {
                let w = weights[rank_i];
                for j in 0..n {
                    mean[j] += w * last_pop[idx * n + j];
                }
            }

            // Update evolution paths.
            let mut y_mean = vec![0.0f64; n];
            for j in 0..n {
                y_mean[j] = (mean[j] - old_mean[j]) / sigma;
            }
            let ps_decay = (1.0 - c_sigma).max(0.0);
            let ps_scale = (c_sigma * (2.0 - c_sigma) * mu_eff).sqrt();
            for i in 0..n {
                let inv_y = if diagonal {
                    y_mean[i] / d_vec[i]
                } else {
                    let mut s = 0.0;
                    for j in 0..n {
                        s += inv_sqrt_c[i][j] * y_mean[j];
                    }
                    s
                };
                p_sigma[i] = ps_decay * p_sigma[i] + ps_scale * inv_y;
            }
            let ps_norm = p_sigma.iter().map(|&v| v * v).sum::<f64>().sqrt();
            let h_sig = if ps_norm / (1.0 - (1.0 - c_sigma).powi(2 * (g as i32 + 1))).sqrt()
                < (1.4 + 2.0 / (nf + 1.0)) * chi_n
            {
                1.0
            } else {
                0.0
            };

            let pc_scale = h_sig * (c_c * (2.0 - c_c) * mu_eff).sqrt();
            for i in 0..n {
                p_c[i] = (1.0 - c_c) * p_c[i] + pc_scale * y_mean[i];
            }

            // Update covariance matrix C (diagonal for sep-CMA-ES, full otherwise).
            let c1_corr = (1.0 - h_sig) * c_c * (2.0 - c_c);
            let c_base = 1.0 - c_1 - c_mu + c_1 * c1_corr;
            if diagonal {
                for i in 0..n {
                    let mut rank_mu = 0.0;
                    for (rank_i, &idx) in order.iter().take(mu).enumerate() {
                        let yi = (last_pop[idx * n + i] - old_mean[i]) / sigma;
                        rank_mu += weights[rank_i] * yi * yi;
                    }
                    c_diag[i] =
                        (c_base * c_diag[i] + c_1 * p_c[i] * p_c[i] + c_mu * rank_mu).max(1e-24);
                    d_vec[i] = c_diag[i].sqrt();
                }
            } else {
                for i in 0..n {
                    for j in 0..=i {
                        let mut rank_mu = 0.0;
                        for (rank_i, &idx) in order.iter().take(mu).enumerate() {
                            let yi = (last_pop[idx * n + i] - old_mean[i]) / sigma;
                            let yj = (last_pop[idx * n + j] - old_mean[j]) / sigma;
                            rank_mu += weights[rank_i] * yi * yj;
                        }
                        let val = c_base * c_mat[i][j] + c_1 * p_c[i] * p_c[j] + c_mu * rank_mu;
                        c_mat[i][j] = val;
                        c_mat[j][i] = val;
                    }
                }
            }

            // Update step-size sigma.
            sigma =
                (sigma * ((c_sigma / d_sigma) * (ps_norm / chi_n - 1.0)).exp()).clamp(1e-12, 1e6);
            if sigma <= 1e-12 {
                break;
            }

            // Eigendecompose C periodically (every max(1, n/10) gens) for full CMA-ES.
            if !diagonal {
                let eigen_freq = (n / 10).max(1);
                if g % eigen_freq == 0 {
                    let (evals, evecs) = jacobi_eigen(c_mat.clone());
                    b_mat = evecs;
                    d_vec = evals.iter().map(|&e| e.sqrt()).collect();
                    for i in 0..n {
                        for j in 0..=i {
                            let mut s = 0.0;
                            for k in 0..n {
                                s += b_mat[i][k] * b_mat[j][k] / d_vec[k];
                            }
                            inv_sqrt_c[i][j] = s;
                            inv_sqrt_c[j][i] = s;
                        }
                    }
                }
            }
        }
        let _ = (total_gens, parallel_threshold);
    }

    // Ensure best_overall_ind is present in final population.
    if !last_pop.is_empty() {
        last_pop[..n].copy_from_slice(&best_overall_ind);
        last_scores[0] = best_overall_score;
        if constraint_scorer.is_some() {
            last_cvs[0] = best_overall_cv;
        }
    }

    let final_scores = if minimize {
        last_scores.iter().map(|&s| -s).collect()
    } else {
        last_scores
    };
    let individuals: Vec<Vec<f64>> = last_pop.chunks_exact(n).map(|c| c.to_vec()).collect();
    Ok((
        individuals,
        final_scores,
        constraint_scorer.map(|_| last_cvs),
        history,
    ))
}
