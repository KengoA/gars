use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use super::codec::{BinReader, BinWriter, KIND_CONTINUOUS};
use super::{dedup_tail_f64, extract_tell_cvs};
use crate::cmaes::jacobi_eigen_flat;
use crate::constraints;
use crate::real::{
    breed_real_pop, create_random_real_pop, mutate_real_pop, normal_sample, seed_real_pop,
};
use crate::{dedup_flat_slice, extract_f64_vec, make_rng};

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

    pub(super) fn decode_bytes(data: &[u8]) -> PyResult<Self> {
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
                let init_mean: Vec<f64> = vec![0.5; n_genes];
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
