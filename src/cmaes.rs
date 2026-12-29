use pyo3::prelude::*;

use crate::constraints::{self, ConstraintScorer};
use crate::real::{create_random_real_pop, normal_sample, seed_real_pop, RealScorer};
use crate::{repair_real_pop, EarlyStopper, StopReason};

/// Rank-μ covariance learning rate `c_mu`.
///
/// For separable (diagonal) CMA-ES, Ros & Hansen (2008) scale the full-matrix
/// learning rate by `(n + 2) / 3` because only `n` diagonal variances are adapted.
pub(crate) fn compute_c_mu(nf: f64, mu_eff: f64, c_1: f64, diagonal: bool) -> f64 {
    let c_mu = if diagonal {
        let c_mu_full = 2.0 / mu_eff / (nf + std::f64::consts::SQRT_2).powi(2)
            + (1.0 - 1.0 / mu_eff)
                * ((2.0 * mu_eff - 1.0) / ((nf + 2.0).powi(2) + mu_eff)).min(1.0);
        ((nf + 2.0) / 3.0) * c_mu_full
    } else {
        2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((nf + 2.0).powi(2) + mu_eff)
    };
    c_mu.min(1.0 - c_1)
}

/// Symmetric Jacobi eigendecomposition of a flat `n x n` matrix `work` in-place.
/// Writes eigenvalues to `evals` and eigenvectors (column `col` of row `row` at `v[row * n + col]`)
/// into `v`, with zero heap allocations.
pub(crate) fn jacobi_eigen_flat(n: usize, a: &mut [f64], v: &mut [f64], evals: &mut [f64]) {
    v.fill(0.0);
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let max_iter = 50 * n * n;
    for _ in 0..max_iter {
        let mut p = 0usize;
        let mut q = if n > 1 { 1 } else { 0 };
        let mut max_off = 0.0f64;
        for i in 0..n {
            let row = &a[i * n..(i + 1) * n];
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
        let app = a[p * n + p];
        let aqq = a[q * n + q];
        let apq = a[p * n + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p * n + p] = app - t * apq;
        a[q * n + q] = aqq + t * apq;
        a[p * n + q] = 0.0;
        a[q * n + p] = 0.0;
        for r in 0..n {
            if r != p && r != q {
                let arp = a[r * n + p];
                let arq = a[r * n + q];
                let new_rp = c * arp - s * arq;
                let new_rq = s * arp + c * arq;
                a[r * n + p] = new_rp;
                a[p * n + r] = new_rp;
                a[r * n + q] = new_rq;
                a[q * n + r] = new_rq;
            }
        }
        for r in 0..n {
            let row_base = r * n;
            let vrp = v[row_base + p];
            let vrq = v[row_base + q];
            v[row_base + p] = c * vrp - s * vrq;
            v[row_base + q] = s * vrp + c * vrq;
        }
    }
    for i in 0..n {
        evals[i] = a[i * n + i].max(1e-12);
    }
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
    let spans: Vec<f64> = bounds
        .iter()
        .map(|&(lo, hi)| (hi - lo).max(1e-30))
        .collect();
    // Operate in unitless box-normalized [0, 1]^n coordinates u_i = (x_i - lo_i) / span_i
    // so covariance C is scale-invariant across heterogeneous variable bounds.
    let init_sigma = mutation_sigma.max(1e-6);

    let internal_target = target_score.map(|t| if minimize { -t } else { t });
    let mut stopper = EarlyStopper::new(patience, tol, internal_target, max_time, max_evals);
    let mut eval_count = 0usize;
    let mut history = Vec::with_capacity(n_compound * n_gen);

    let has_init = initial_population
        .as_ref()
        .is_some_and(|rows| !rows.is_empty());
    let mut mean: Vec<f64> = if has_init {
        vec![0.5; n]
    } else {
        (0..n).map(|_| 0.2 + 0.6 * rng.f64()).collect()
    };
    let mut best_overall_ind: Vec<f64> = (0..n)
        .map(|i| (bounds[i].0 + spans[i] * mean[i]).clamp(bounds[i].0, bounds[i].1))
        .collect();
    let mut best_overall_score = f64::NEG_INFINITY;
    let mut best_overall_cv = 0.0f64;
    let mut has_evaluated = false;

    let mut last_pop = Vec::new();
    let mut last_scores = Vec::new();
    let mut last_cvs = Vec::new();

    if has_init {
        let mut init_pop = seed_real_pop(
            &mut rng,
            &bounds,
            base_lambda,
            parallel_threshold,
            initial_population,
        )?;
        repair_real_pop(py, repair.as_ref(), &mut init_pop, &bounds)?;
        let n_init = init_pop.len() / n;
        let mut scores = scorer.evaluate(py, &init_pop, n)?;
        if minimize {
            for s in &mut scores {
                *s = -*s;
            }
        }
        let cvs = match &constraint_scorer {
            Some(cs) => cs.eval_real(py, &init_pop, n)?,
            None => vec![],
        };
        let cvs_opt = constraint_scorer.as_ref().map(|_| cvs.as_slice());
        if let Some(best_i) = constraints::best_index(&scores, cvs_opt) {
            best_overall_score = scores[best_i];
            best_overall_cv = cvs_opt.map(|c| c[best_i]).unwrap_or(0.0);
            best_overall_ind = init_pop[best_i * n..(best_i + 1) * n].to_vec();
            for i in 0..n {
                mean[i] = ((best_overall_ind[i] - bounds[i].0) / spans[i]).clamp(0.0, 1.0);
            }
        }
        eval_count += n_init;
        last_pop = init_pop;
        last_scores = scores;
        last_cvs = cvs;
        has_evaluated = true;
    }

    let total_gens = n_compound * n_gen;
    let mut g_total = 0usize;

    'outer: for round in 0..n_compound {
        if stopper.budget_exhausted(eval_count) {
            break;
        }
        stopper.reset_patience();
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
        let c_mu = compute_c_mu(nf, mu_eff, c_1, diagonal);

        if round > 0 {
            for m in &mut mean {
                *m = rng.f64();
            }
        }
        let mut sigma = init_sigma;
        let mut p_sigma = vec![0.0f64; n];
        let mut p_c = vec![0.0f64; n];
        let mut c_diag = vec![1.0f64; n];
        let mat_len = if diagonal { 0 } else { n * n };
        let mut c_mat = vec![0.0f64; mat_len];
        if !diagonal {
            for i in 0..n {
                c_mat[i * n + i] = 1.0;
            }
        }
        let mut b_mat = c_mat.clone();
        let mut d_vec = vec![1.0f64; n];
        let mut inv_sqrt_c = c_mat.clone();
        let mut eigen_work = vec![0.0f64; mat_len];
        let mut evals_buf = vec![0.0f64; if diagonal { 0 } else { n }];
        let mut z_buf = vec![0.0f64; n];
        let mut old_mean = vec![0.0f64; n];
        let mut y_mean = vec![0.0f64; n];
        let mut order: Vec<usize> = (0..lambda).collect();
        let mut pop_buf = Vec::with_capacity(lambda * n);
        let mut u_pop = Vec::with_capacity(lambda * n);
        let stag_limit = (20 + (30 * n) / lambda).max(25);
        let mut round_best_score = f64::NEG_INFINITY;
        let mut round_best_cv = f64::INFINITY;
        let mut round_has_best = false;
        let mut round_stale = 0usize;

        for g in 0..n_gen {
            if stopper.budget_exhausted(eval_count) {
                break 'outer;
            }
            // Sample lambda candidates in normalized [0, 1]^n into u_pop and map to bounds in pop_buf.
            pop_buf.clear();
            u_pop.clear();
            for _ in 0..lambda {
                for zv in &mut z_buf {
                    *zv = normal_sample(&mut rng);
                }
                for i in 0..n {
                    let step = if diagonal {
                        d_vec[i] * z_buf[i]
                    } else {
                        let b_row = &b_mat[i * n..(i + 1) * n];
                        let mut s = 0.0;
                        for j in 0..n {
                            s += b_row[j] * d_vec[j] * z_buf[j];
                        }
                        s
                    };
                    let u_val = (mean[i] + sigma * step).clamp(0.0, 1.0);
                    let (lo, hi) = bounds[i];
                    u_pop.push(u_val);
                    pop_buf.push((lo + spans[i] * u_val).clamp(lo, hi));
                }
            }
            if repair.is_some() {
                repair_real_pop(py, repair.as_ref(), &mut pop_buf, &bounds)?;
                for (k, row) in pop_buf.chunks_exact(n).enumerate() {
                    for i in 0..n {
                        u_pop[k * n + i] = ((row[i] - bounds[i].0) / spans[i]).clamp(0.0, 1.0);
                    }
                }
            }

            let mut scores = scorer.evaluate(py, &pop_buf, n)?;
            if minimize {
                for s in &mut scores {
                    *s = -*s;
                }
            }
            let cvs = match &constraint_scorer {
                Some(cs) => cs.eval_real(py, &pop_buf, n)?,
                None => vec![],
            };
            let cvs_opt = constraint_scorer.as_ref().map(|_| cvs.as_slice());

            for (idx, slot) in order.iter_mut().enumerate() {
                *slot = idx;
            }
            order.sort_by(|&a, &b| constraints::cmp_desc(&scores, cvs_opt, a, b));

            let best_i = order[0];
            let best_cv = cvs_opt.map(|c| c[best_i]).unwrap_or(0.0);
            if !has_evaluated
                || constraints::deb_better(
                    scores[best_i],
                    best_cv,
                    best_overall_score,
                    best_overall_cv,
                )
            {
                best_overall_score = scores[best_i];
                best_overall_cv = best_cv;
                best_overall_ind.copy_from_slice(&pop_buf[best_i * n..(best_i + 1) * n]);
                has_evaluated = true;
            }
            g_total += 1;

            let rep_score = if minimize {
                -best_overall_score
            } else {
                best_overall_score
            };
            history.push(rep_score);
            std::mem::swap(&mut last_pop, &mut pop_buf);
            last_scores = scores;
            last_cvs = cvs;

            if let Some(ref cb) = on_generation {
                if cb.call1((g, rep_score))?.is_truthy().ok() == Some(false) {
                    break 'outer;
                }
            }
            let feas_best = if best_overall_cv <= 0.0 && !best_overall_cv.is_nan() {
                Some(best_overall_score)
            } else {
                None
            };
            eval_count += lambda;
            match stopper.check(feas_best, eval_count) {
                StopReason::None => {}
                StopReason::RoundPatience => break,
                StopReason::Global => break 'outer,
            }
            if n_compound > 1 {
                if !round_has_best
                    || constraints::deb_better_tol(
                        last_scores[best_i],
                        best_cv,
                        round_best_score,
                        round_best_cv,
                        1e-9,
                    )
                {
                    round_best_score = last_scores[best_i];
                    round_best_cv = best_cv;
                    round_has_best = true;
                    round_stale = 0;
                } else {
                    round_stale += 1;
                    if round_stale >= stag_limit {
                        break;
                    }
                }
            }

            // Update mean in normalized [0, 1]^n coordinates.
            old_mean.copy_from_slice(&mean);
            mean.fill(0.0);
            for (rank_i, &idx) in order.iter().take(mu).enumerate() {
                let w = weights[rank_i];
                let row = &u_pop[idx * n..(idx + 1) * n];
                for j in 0..n {
                    mean[j] += w * row[j];
                }
            }

            // Update evolution paths.
            for j in 0..n {
                y_mean[j] = (mean[j] - old_mean[j]) / sigma;
            }
            let ps_decay = (1.0 - c_sigma).max(0.0);
            let ps_scale = (c_sigma * (2.0 - c_sigma) * mu_eff).sqrt();
            for i in 0..n {
                let inv_y = if diagonal {
                    y_mean[i] / d_vec[i]
                } else {
                    let inv_row = &inv_sqrt_c[i * n..(i + 1) * n];
                    let mut s = 0.0;
                    for j in 0..n {
                        s += inv_row[j] * y_mean[j];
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
                        let yi = (u_pop[idx * n + i] - old_mean[i]) / sigma;
                        rank_mu += weights[rank_i] * yi * yi;
                    }
                    c_diag[i] =
                        (c_base * c_diag[i] + c_1 * p_c[i] * p_c[i] + c_mu * rank_mu).max(1e-24);
                    d_vec[i] = c_diag[i].sqrt();
                }
            } else {
                let inv_sigma = 1.0 / sigma;
                for i in 0..n {
                    for j in 0..=i {
                        let mut rank_mu = 0.0;
                        for (rank_i, &idx) in order.iter().take(mu).enumerate() {
                            let base = idx * n;
                            let yi = (u_pop[base + i] - old_mean[i]) * inv_sigma;
                            let yj = (u_pop[base + j] - old_mean[j]) * inv_sigma;
                            rank_mu += weights[rank_i] * yi * yj;
                        }
                        let val =
                            c_base * c_mat[i * n + j] + c_1 * p_c[i] * p_c[j] + c_mu * rank_mu;
                        c_mat[i * n + j] = val;
                        c_mat[j * n + i] = val;
                    }
                }
            }

            // Update step-size sigma in normalized [0, 1]^n coordinates.
            sigma =
                (sigma * ((c_sigma / d_sigma) * (ps_norm / chi_n - 1.0)).exp()).clamp(1e-15, 10.0);
            if sigma <= 1e-15 {
                break;
            }

            // Eigendecompose C periodically (every max(1, n/10) gens) for full CMA-ES.
            if !diagonal {
                let eigen_freq = (n / 10).max(1);
                if g % eigen_freq == 0 {
                    eigen_work.copy_from_slice(&c_mat);
                    jacobi_eigen_flat(n, &mut eigen_work, &mut b_mat, &mut evals_buf);
                    for (d, &e) in d_vec.iter_mut().zip(evals_buf.iter()) {
                        *d = e.sqrt();
                    }
                    for i in 0..n {
                        let bi = &b_mat[i * n..(i + 1) * n];
                        for j in 0..=i {
                            let bj = &b_mat[j * n..(j + 1) * n];
                            let mut s = 0.0;
                            for k in 0..n {
                                s += bi[k] * bj[k] / d_vec[k];
                            }
                            inv_sqrt_c[i * n + j] = s;
                            inv_sqrt_c[j * n + i] = s;
                        }
                    }
                }
            }
            if n_compound > 1 {
                let max_d = d_vec.iter().copied().fold(0.0_f64, f64::max);
                if sigma * max_d < 1e-6 * init_sigma {
                    break;
                }
            }
        }
        let _ = (total_gens, g_total, parallel_threshold);
    }

    if !has_evaluated {
        let mut fallback_pop =
            create_random_real_pop(&mut rng, &bounds, base_lambda, parallel_threshold);
        repair_real_pop(py, repair.as_ref(), &mut fallback_pop, &bounds)?;
        let mut scores = scorer.evaluate(py, &fallback_pop, n)?;
        if minimize {
            for s in &mut scores {
                *s = -*s;
            }
        }
        let cvs = match &constraint_scorer {
            Some(cs) => cs.eval_real(py, &fallback_pop, n)?,
            None => vec![],
        };
        let cvs_opt = constraint_scorer.as_ref().map(|_| cvs.as_slice());
        if let Some(best_i) = constraints::best_index(&scores, cvs_opt) {
            best_overall_score = scores[best_i];
            best_overall_cv = cvs_opt.map(|c| c[best_i]).unwrap_or(0.0);
            best_overall_ind = fallback_pop[best_i * n..(best_i + 1) * n].to_vec();
        }
        last_pop = fallback_pop;
        last_scores = scores;
        last_cvs = cvs;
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

#[cfg(test)]
mod tests {
    use super::compute_c_mu;

    #[test]
    fn diagonal_c_mu_scales_with_dimension() {
        let nf: f64 = 50.0;
        let mu_eff: f64 = 4.541;
        let c_1 = 2.0 / ((nf + 1.3).powi(2) + mu_eff);
        let full = compute_c_mu(nf, mu_eff, c_1, false);
        let diag = compute_c_mu(nf, mu_eff, c_1, true);
        assert!(
            diag > 15.0 * full,
            "expected diagonal c_mu >> full: {diag} vs {full}"
        );
        assert!(diag <= 1.0 - c_1);
        // Matches Ros & Hansen (2008) / cmaes.SepCMA at n=50, mu_eff=4.541 (~0.0432).
        assert!((diag - 0.043218).abs() < 1e-4, "diag={diag}");
    }

    #[test]
    fn c_mu_is_clamped_to_one_minus_c1() {
        let c_1 = 0.25;
        let diag = compute_c_mu(2.0, 50.0, c_1, true);
        assert_eq!(diag, 1.0 - c_1);
    }
}
