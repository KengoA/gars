use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use rayon::prelude::*;

use crate::constraints::{self, ConstraintScorer};
use crate::expr::{CompiledExpr, CompiledMultiExpr};
use crate::nsga2::{
    build_ref_points, compute_ranks_and_crowd, moead_init_ideal, moead_pick_3_parents,
    moead_pick_parents, moead_replace_neighbors, moead_weights_and_neighbors, nsga2_tournament,
    select_nsga_survivors, validate_objectives,
};
use crate::real::{blend_gene, normal_sample, poly_mutate_gene, sbx_gene};

#[derive(Clone)]
pub(crate) enum VarKind {
    Discrete(Vec<i64>),
    Continuous(f64, f64),
}

pub(crate) fn parse_variables(vars_py: Vec<Bound<'_, PyAny>>) -> PyResult<Vec<VarKind>> {
    if vars_py.is_empty() {
        return Err(PyValueError::new_err("variables cannot be empty"));
    }
    let mut vars = Vec::with_capacity(vars_py.len());
    for (j, obj) in vars_py.iter().enumerate() {
        if obj.is_instance_of::<PyTuple>() {
            let (lo, hi): (f64, f64) = obj.extract().map_err(|_| {
                PyValueError::new_err(format!(
                    "continuous variable at index {j} must be a (low, high) tuple"
                ))
            })?;
            if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                return Err(PyValueError::new_err(format!(
                    "invalid bounds at index {j}: ({lo}, {hi})"
                )));
            }
            vars.push(VarKind::Continuous(lo, hi));
        } else {
            let choices: Vec<i64> = obj.extract().map_err(|_| {
                PyValueError::new_err(format!(
                    "discrete variable at index {j} must be a sequence of ints"
                ))
            })?;
            if choices.is_empty() {
                return Err(PyValueError::new_err(format!(
                    "discrete variable at index {j} cannot be empty"
                )));
            }
            vars.push(VarKind::Discrete(choices));
        }
    }
    Ok(vars)
}

pub(crate) fn ind_to_py(py: Python<'_>, vars: &[VarKind], ind: &[f64]) -> PyResult<Py<PyList>> {
    let items: Vec<Py<PyAny>> = vars
        .iter()
        .zip(ind.iter())
        .map(|(v, &val)| match v {
            VarKind::Discrete(_) => (val.round() as i64)
                .into_pyobject(py)
                .unwrap()
                .into_any()
                .unbind(),
            VarKind::Continuous(_, _) => val.into_pyobject(py).unwrap().into_any().unbind(),
        })
        .collect();
    Ok(PyList::new(py, items)?.unbind())
}

pub(crate) fn pop_to_py(
    py: Python<'_>,
    vars: &[VarKind],
    pop: &[f64],
) -> PyResult<Vec<Py<PyList>>> {
    let n_genes = vars.len();
    pop.chunks_exact(n_genes)
        .map(|c| ind_to_py(py, vars, c))
        .collect()
}

fn fill_random_mixed(rng: &mut fastrand::Rng, vars: &[VarKind], slot: &mut [f64]) {
    for (dst, v) in slot.iter_mut().zip(vars.iter()) {
        *dst = match v {
            VarKind::Discrete(choices) => choices[rng.usize(..choices.len())] as f64,
            VarKind::Continuous(lo, hi) => lo + rng.f64() * (hi - lo),
        };
    }
}

pub(crate) fn create_random_mixed_pop(
    rng: &mut fastrand::Rng,
    vars: &[VarKind],
    n_pop: usize,
    par_threshold: usize,
) -> Vec<f64> {
    let n_genes = vars.len();
    let mut pop = vec![0.0f64; n_pop * n_genes];
    if n_pop >= par_threshold {
        let base_seed = rng.u64(..);
        pop.par_chunks_exact_mut(n_genes)
            .enumerate()
            .for_each(|(i, slot)| {
                let mut trng = crate::indexed_rng(base_seed, i);
                fill_random_mixed(&mut trng, vars, slot);
            });
    } else {
        for slot in pop.chunks_exact_mut(n_genes) {
            fill_random_mixed(rng, vars, slot);
        }
    }
    pop
}

pub(crate) fn coerce_mixed_gene(val: f64, var: &VarKind, ctx: &str, j: usize) -> PyResult<f64> {
    if !val.is_finite() {
        return Err(PyValueError::new_err(format!(
            "{ctx}[{j}] returned non-finite value; must be finite"
        )));
    }
    match var {
        VarKind::Continuous(lo, hi) => Ok(val.clamp(*lo, *hi)),
        VarKind::Discrete(choices) => {
            let rounded = val.round();
            if (val - rounded).abs() > 1e-9
                || rounded < (i64::MIN as f64)
                || rounded >= (i64::MAX as f64)
            {
                return Err(PyValueError::new_err(format!(
                    "{ctx}[{j}] discrete value {val} must be an integer in allowed choices"
                )));
            }
            let iv = rounded as i64;
            if !choices.contains(&iv) {
                return Err(PyValueError::new_err(format!(
                    "{ctx}[{j}] discrete value {iv} is not in allowed choices"
                )));
            }
            Ok(iv as f64)
        }
    }
}

pub(crate) fn seed_mixed_pop(
    rng: &mut fastrand::Rng,
    vars: &[VarKind],
    n_pop: usize,
    par_threshold: usize,
    initial_population: Option<Vec<Vec<f64>>>,
) -> PyResult<Vec<f64>> {
    let Some(init) = initial_population else {
        return Ok(create_random_mixed_pop(rng, vars, n_pop, par_threshold));
    };
    let n_genes = vars.len();
    let mut pop = Vec::with_capacity(init.len().max(n_pop) * n_genes);
    for (idx, row) in init.iter().enumerate() {
        if row.len() != n_genes {
            return Err(PyValueError::new_err(format!(
                "initial_population[{idx}] has length {}, expected {n_genes}",
                row.len()
            )));
        }
        let ctx = format!("initial_population[{idx}]");
        for (j, &val) in row.iter().enumerate() {
            pop.push(coerce_mixed_gene(val, &vars[j], &ctx, j)?);
        }
    }
    if init.len() < n_pop {
        let extra = create_random_mixed_pop(rng, vars, n_pop - init.len(), par_threshold);
        pop.extend_from_slice(&extra);
    }
    Ok(pop)
}

#[inline]
pub(crate) fn crossover_mixed_pair(
    rng: &mut fastrand::Rng,
    p1: &[f64],
    p2: &[f64],
    vars: &[VarKind],
    crossover: &str,
    out: &mut Vec<f64>,
) {
    for (j, v) in vars.iter().enumerate() {
        let val = match v {
            VarKind::Discrete(_) => {
                if rng.bool() {
                    p1[j]
                } else {
                    p2[j]
                }
            }
            VarKind::Continuous(lo, hi) => match crossover {
                "blend" => blend_gene(rng, p1[j], p2[j], *lo, *hi),
                "uniform" => {
                    if rng.bool() {
                        p1[j]
                    } else {
                        p2[j]
                    }
                }
                _ => sbx_gene(rng, p1[j], p2[j], *lo, *hi),
            },
        };
        out.push(val);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn breed_mixed_pop(
    rng: &mut fastrand::Rng,
    pop: &[f64],
    scores: &[f64],
    cvs: Option<&[f64]>,
    vars: &[VarKind],
    n_breed: usize,
    crossover: &str,
    selection: &str,
    tournament_k: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n_genes = vars.len();
    let n = scores.len();
    if n == 0 {
        return (vec![], vec![], vec![]);
    }
    let n_elites = n.min((n_breed / 4).max(2));
    let mut order: Vec<usize> = (0..n).collect();
    order.select_nth_unstable_by(n_elites - 1, |&a, &b| {
        constraints::cmp_desc(scores, cvs, a, b)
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
            for (j, v) in vars.iter().enumerate() {
                let val = match v {
                    VarKind::Discrete(_) => {
                        if rng.bool() {
                            p0[j]
                        } else {
                            pb[j]
                        }
                    }
                    VarKind::Continuous(lo, hi) => {
                        if j == j_rand || rng.f64() < cr {
                            (p0[j] + f_weight * (pb[j] - p0[j]) + f_weight * (pr1[j] - pr2[j]))
                                .clamp(*lo, *hi)
                        } else {
                            p0[j]
                        }
                    }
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
        crossover_mixed_pair(rng, p1, p2, vars, crossover, &mut out);
    }
    (out, elite_scores, elite_cvs)
}

pub(crate) fn mutate_mixed_pop(
    rng: &mut fastrand::Rng,
    pop: &mut Vec<f64>,
    vars: &[VarKind],
    n_mutate: usize,
    sigma: f64,
    mutation: &str,
) {
    let n_genes = vars.len();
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
            match &vars[pos] {
                VarKind::Discrete(choices) => {
                    if choices.len() > 1 {
                        let cur = buf[pos].round() as i64;
                        let mut cand = if let Some(cur_idx) = choices.iter().position(|&c| c == cur)
                        {
                            choices
                                [(cur_idx + 1 + rng.usize(..(choices.len() - 1))) % choices.len()]
                        } else {
                            choices[rng.usize(..choices.len())]
                        };
                        if cand == cur {
                            let start = rng.usize(..choices.len());
                            for k in 0..choices.len() {
                                let alt = choices[(start + k) % choices.len()];
                                if alt != cur {
                                    cand = alt;
                                    break;
                                }
                            }
                        }
                        buf[pos] = cand as f64;
                    }
                }
                VarKind::Continuous(lo, hi) => {
                    buf[pos] = if mutation == "polynomial" {
                        poly_mutate_gene(rng, buf[pos], *lo, *hi)
                    } else {
                        let step = sigma * (hi - lo) * normal_sample(rng);
                        (buf[pos] + step).clamp(*lo, *hi)
                    };
                }
            }
        }
        pop.extend_from_slice(&buf);
    }
}

enum MixedScorer {
    Expr {
        expr: CompiledExpr,
        par_threshold: usize,
    },
    Batch(Py<PyAny>),
    Single(Py<PyAny>),
}

impl MixedScorer {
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
        } else if let Some(cb) = fitness_batch {
            Ok(Self::Batch(cb.unbind()))
        } else if let Some(cb) = fitness_fn {
            Ok(Self::Single(cb.unbind()))
        } else {
            Err(PyValueError::new_err(
                "Provide one of fitness_expr, fitness_batch, or fitness_fn",
            ))
        }
    }

    fn evaluate(&self, py: Python<'_>, pop: &[f64], vars: &[VarKind]) -> PyResult<Vec<f64>> {
        let n_genes = vars.len();
        if pop.is_empty() || n_genes == 0 {
            return Ok(vec![]);
        }
        let n_pop = pop.len() / n_genes;
        match self {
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
                let py_pop = pop_to_py(py, vars, pop)?;
                let res = cb.bind(py).call1((py_pop,))?;
                let scores = crate::extract_f64_vec(&res)?;
                if scores.len() != n_pop {
                    return Err(PyValueError::new_err(format!(
                        "fitness_batch returned {} scores, expected {n_pop}",
                        scores.len()
                    )));
                }
                Ok(scores)
            }
            Self::Single(cb) => {
                let bound = cb.bind(py);
                let mut scores = Vec::with_capacity(n_pop);
                for chunk in pop.chunks_exact(n_genes) {
                    let py_ind = ind_to_py(py, vars, chunk)?;
                    scores.push(bound.call1((py_ind,))?.extract::<f64>()?);
                }
                Ok(scores)
            }
        }
    }
}

enum MixedMultiScorer {
    Expr {
        multi: CompiledMultiExpr,
        par_threshold: usize,
    },
    Batch(Py<PyAny>),
    Single(Py<PyAny>),
}

impl MixedMultiScorer {
    fn from_py(
        n_genes: usize,
        parallel_threshold: usize,
        objectives_expr: Option<Vec<Bound<'_, PyAny>>>,
        objectives_batch: Option<Bound<'_, PyAny>>,
        objectives_fn: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if let Some(expr_objs) = objectives_expr {
            if expr_objs.is_empty() {
                return Err(PyValueError::new_err("objectives_expr cannot be empty"));
            }
            let multi = CompiledMultiExpr::from_py_real(expr_objs, n_genes)?;
            Ok(Self::Expr {
                multi,
                par_threshold: parallel_threshold,
            })
        } else if let Some(cb) = objectives_batch {
            Ok(Self::Batch(cb.unbind()))
        } else if let Some(cb) = objectives_fn {
            Ok(Self::Single(cb.unbind()))
        } else {
            Err(PyValueError::new_err(
                "Provide one of objectives_expr, objectives_batch, or objectives",
            ))
        }
    }

    fn is_expr(&self) -> bool {
        matches!(self, Self::Expr { .. })
    }

    fn eval(&self, py: Python<'_>, pop: &[f64], vars: &[VarKind]) -> PyResult<Vec<Vec<f64>>> {
        let n_genes = vars.len();
        if pop.is_empty() || n_genes == 0 {
            return Ok(vec![]);
        }
        let n_pop = pop.len() / n_genes;
        match self {
            Self::Expr {
                multi,
                par_threshold,
            } => {
                let mut out = vec![Vec::new(); n_pop];
                if multi.should_parallelize(n_pop, n_genes, *par_threshold) {
                    out.par_chunks_mut(64)
                        .zip(pop.par_chunks(64 * n_genes))
                        .for_each(|(rows_chunk, pop_chunk)| {
                            multi.eval_rows_f64(pop_chunk, n_genes, rows_chunk);
                        });
                } else {
                    multi.eval_rows_f64(pop, n_genes, &mut out);
                }
                Ok(out)
            }
            Self::Batch(cb) => {
                let py_pop = pop_to_py(py, vars, pop)?;
                let res = cb.bind(py).call1((py_pop,))?;
                let objs = crate::extract_f64_matrix(&res)?;
                if objs.len() != n_pop {
                    return Err(PyValueError::new_err(format!(
                        "objectives_batch returned {} rows, expected {n_pop}",
                        objs.len()
                    )));
                }
                Ok(objs)
            }
            Self::Single(cb) => {
                let bound = cb.bind(py);
                let mut out = Vec::with_capacity(n_pop);
                for chunk in pop.chunks_exact(n_genes) {
                    let py_ind = ind_to_py(py, vars, chunk)?;
                    out.push(bound.call1((py_ind,))?.extract::<Vec<f64>>()?);
                }
                Ok(out)
            }
        }
    }
}

fn repair_mixed_pop(
    py: Python<'_>,
    repair: Option<&Py<PyAny>>,
    pop: &mut [f64],
    vars: &[VarKind],
) -> PyResult<()> {
    let Some(cb) = repair else {
        return Ok(());
    };
    let n_genes = vars.len();
    let bound = cb.bind(py);
    for chunk in pop.chunks_exact_mut(n_genes) {
        let py_ind = ind_to_py(py, vars, chunk)?;
        let repaired = bound.call1((py_ind,))?.extract::<Vec<f64>>()?;
        if repaired.len() != n_genes {
            return Err(PyValueError::new_err(format!(
                "repair returned length {}, expected {n_genes}",
                repaired.len()
            )));
        }
        for (j, (dst, (&val, v))) in chunk
            .iter_mut()
            .zip(repaired.iter().zip(vars.iter()))
            .enumerate()
        {
            *dst = coerce_mixed_gene(val, v, "repair", j)?;
        }
    }
    Ok(())
}

#[pyclass]
pub struct MixedSession {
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
    rng: fastrand::Rng,
    scorer: MixedScorer,
    constraint_scorer: Option<ConstraintScorer>,
    repair: Option<Py<PyAny>>,
    eliminate_duplicates: bool,
    pop: Vec<f64>,
    scores: Vec<f64>,
    cvs: Vec<f64>,
    has_external_cvs: bool,
    eval_count: usize,
}

impl MixedSession {
    #[allow(clippy::too_many_arguments)]
    fn build(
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
        let vars = parse_variables(variables)?;
        let n_genes = vars.len();
        let scorer = MixedScorer::from_py(
            n_genes,
            parallel_threshold,
            fitness_expr,
            fitness_batch,
            fitness_fn,
        )?;
        let constraint_scorer = ConstraintScorer::from_py_real(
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
            let mut tail_scores = self.scorer.evaluate(py, tail, &self.vars)?;
            self.eval_count += n_tail;
            if self.minimize {
                for s in &mut tail_scores {
                    *s = -*s;
                }
            }
            prefix_scores.extend(tail_scores);
            if let Some(cs) = &self.constraint_scorer {
                prefix_cvs.extend(cs.eval_mixed(py, tail, &self.vars)?);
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
        let idx = constraints::best_index(&self.scores, cvs)?;
        if let Some(cv) = cvs {
            if cv[idx] > 0.0 || cv[idx].is_nan() {
                return None;
            }
        }
        Some(self.scores[idx])
    }
}

#[pymethods]
impl MixedSession {
    #[new]
    #[pyo3(signature = (
        variables,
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
    ))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        py: Python<'_>,
        variables: Vec<Bound<'_, PyAny>>,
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
    ) -> PyResult<Self> {
        let mut session = Self::build(
            variables,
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
            session.pop = seed_mixed_pop(
                &mut session.rng,
                &session.vars,
                session.n_pop,
                session.parallel_threshold,
                Some(init),
            )?;
            repair_mixed_pop(py, session.repair.as_ref(), &mut session.pop, &session.vars)?;
            session.evaluate(py)?;
        } else if init_pop {
            session.create_random_pop(py)?;
        }
        Ok(session)
    }

    fn create_random_pop(&mut self, py: Python<'_>) -> PyResult<()> {
        self.pop = create_random_mixed_pop(
            &mut self.rng,
            &self.vars,
            self.n_pop,
            self.parallel_threshold,
        );
        repair_mixed_pop(py, self.repair.as_ref(), &mut self.pop, &self.vars)?;
        self.evaluate(py)
    }

    fn evaluate(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.eliminate_duplicates {
            crate::dedup_flat_slice(&mut self.pop, self.n_genes, |c| {
                c.iter().map(|v| v.to_bits()).collect::<Vec<u64>>()
            });
        }
        let mut scores = self.scorer.evaluate(py, &self.pop, &self.vars)?;
        self.eval_count += self.pop.len() / self.n_genes;
        if self.minimize {
            for s in &mut scores {
                *s = -*s;
            }
        }
        self.scores = scores;
        self.has_external_cvs = false;
        self.cvs = match &self.constraint_scorer {
            Some(cs) => cs.eval_mixed(py, &self.pop, &self.vars)?,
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
        let (new_pop, _, _) = breed_mixed_pop(
            &mut self.rng,
            &self.pop,
            &self.scores,
            cvs,
            &self.vars,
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
        mutate_mixed_pop(
            &mut self.rng,
            &mut self.pop,
            &self.vars,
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
        let (new_pop, elite_scores, elite_cvs) = breed_mixed_pop(
            &mut self.rng,
            &self.pop,
            &self.scores,
            cvs,
            &self.vars,
            self.n_breed,
            &self.crossover,
            &self.selection,
            self.tournament_k,
        );
        let n_elites = elite_scores.len();
        self.pop = new_pop;
        mutate_mixed_pop(
            &mut self.rng,
            &mut self.pop,
            &self.vars,
            self.n_mutate,
            self.mutation_sigma,
            &self.mutation,
        );
        repair_mixed_pop(
            py,
            self.repair.as_ref(),
            &mut self.pop[n_elites * self.n_genes..],
            &self.vars,
        )?;
        self.evaluate_tail(py, n_elites, elite_scores, elite_cvs)
    }

    fn add_random_pop(&mut self, py: Python<'_>) -> PyResult<()> {
        let prev_n = self.pop.len() / self.n_genes;
        let mut extra = create_random_mixed_pop(
            &mut self.rng,
            &self.vars,
            self.n_pop,
            self.parallel_threshold,
        );
        repair_mixed_pop(py, self.repair.as_ref(), &mut extra, &self.vars)?;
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
    fn population(&self, py: Python<'_>) -> PyResult<Vec<Py<PyList>>> {
        pop_to_py(py, &self.vars, &self.pop)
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
            let ctx = format!("population[{i}]");
            for (j, &val) in row.iter().enumerate() {
                flat.push(coerce_mixed_gene(val, &self.vars[j], &ctx, j)?);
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
        let idx = constraints::best_index(&self.scores, cvs)?;
        let val = self.scores[idx];
        Some(if self.minimize { -val } else { val })
    }

    #[getter]
    fn best_individual(&self, py: Python<'_>) -> PyResult<Option<Py<PyList>>> {
        let cur_n = self.pop.len() / self.n_genes;
        if cur_n == 0 || self.scores.len() != cur_n {
            return Ok(None);
        }
        let has_c = self.constraint_scorer.is_some() || self.has_external_cvs;
        let cvs = if has_c && self.cvs.len() == cur_n {
            Some(self.cvs.as_slice())
        } else {
            None
        };
        let Some(idx) = constraints::best_index(&self.scores, cvs) else {
            return Ok(None);
        };
        let slice = &self.pop[idx * self.n_genes..(idx + 1) * self.n_genes];
        Ok(Some(ind_to_py(py, &self.vars, slice)?))
    }
}

#[pyfunction]
#[pyo3(signature = (
    variables,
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
    max_time=None,
    max_evals=None,
    eliminate_duplicates=false,
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn run_mixed_ga(
    py: Python<'_>,
    variables: Vec<Bound<'_, PyAny>>,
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
    max_time: Option<f64>,
    max_evals: Option<usize>,
    eliminate_duplicates: bool,
) -> PyResult<(Vec<Py<PyList>>, Vec<f64>, Option<Vec<f64>>, Vec<f64>)> {
    let mut session = MixedSession::build(
        variables,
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
        session.pop = seed_mixed_pop(
            &mut session.rng,
            &session.vars,
            session.n_pop,
            session.parallel_threshold,
            initial_population,
        )?;
        repair_mixed_pop(py, session.repair.as_ref(), &mut session.pop, &session.vars)?;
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
        session.population(py)?,
        session.scores(),
        session.constraint_violations(),
        history,
    ))
}

#[pyfunction]
#[pyo3(signature = (
    variables,
    n_pop,
    n_gen,
    n_breed,
    n_mutate,
    crossover,
    mutation_sigma,
    seed,
    parallel_threshold,
    objectives_expr,
    objectives_batch,
    objectives_fn,
    on_generation=None,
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
    algorithm="nsga2".to_string(),
    n_partitions=12,
    max_time=None,
    max_evals=None,
    eliminate_duplicates=false,
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn run_mixed_nsga2(
    py: Python<'_>,
    variables: Vec<Bound<'_, PyAny>>,
    n_pop: usize,
    n_gen: usize,
    n_breed: usize,
    n_mutate: usize,
    crossover: String,
    mutation_sigma: f64,
    seed: Option<u64>,
    parallel_threshold: usize,
    objectives_expr: Option<Vec<Bound<'_, PyAny>>>,
    objectives_batch: Option<Bound<'_, PyAny>>,
    objectives_fn: Option<Bound<'_, PyAny>>,
    on_generation: Option<Bound<'_, PyAny>>,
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
    algorithm: String,
    n_partitions: usize,
    max_time: Option<f64>,
    max_evals: Option<usize>,
    eliminate_duplicates: bool,
) -> PyResult<(Vec<Py<PyList>>, Vec<Vec<f64>>, Vec<usize>, Option<Vec<f64>>)> {
    if n_pop == 0 {
        return Err(PyValueError::new_err("n_pop must be >= 1"));
    }
    let vars = parse_variables(variables)?;
    let n_genes = vars.len();
    let scorer = MixedMultiScorer::from_py(
        n_genes,
        parallel_threshold,
        objectives_expr,
        objectives_batch,
        objectives_fn,
    )?;
    let constraint_scorer = ConstraintScorer::from_py_real(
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
    let repair_py = repair.map(|r| r.unbind());
    let mut rng = crate::make_rng(seed);
    let mut pop = seed_mixed_pop(
        &mut rng,
        &vars,
        n_pop,
        parallel_threshold,
        initial_population,
    )?;
    repair_mixed_pop(py, repair_py.as_ref(), &mut pop, &vars)?;
    if eliminate_duplicates {
        crate::dedup_flat_slice(&mut pop, n_genes, |c| {
            c.iter().map(|v| v.to_bits()).collect::<Vec<u64>>()
        });
    }
    let mut objs = scorer.eval(py, &pop, &vars)?;
    let n_obj = validate_objectives(&objs, None)?;
    let ref_points = build_ref_points(&algorithm, n_obj, n_partitions)?;
    if minimize {
        for row in &mut objs {
            for v in row.iter_mut() {
                *v = -*v;
            }
        }
    }
    let mut cvs = match &constraint_scorer {
        Some(cs) => cs.eval_mixed(py, &pop, &vars)?,
        None => vec![],
    };
    let start_time = std::time::Instant::now();
    let mut eval_count = pop.len() / n_genes;
    let is_moead = algorithm == "moead";
    let init_n = pop.len() / n_genes;
    let (weights, neighbors) = if is_moead {
        moead_weights_and_neighbors(&mut rng, init_n.max(1), n_obj)
    } else {
        (vec![], vec![])
    };
    let mut ideal = if is_moead {
        moead_init_ideal(&objs, &cvs, n_obj)
    } else {
        vec![]
    };
    let (mut ranks, mut crowd) = compute_ranks_and_crowd(
        &objs,
        constraint_scorer.as_ref().map(|_| cvs.as_slice()),
        algorithm == "nsga2",
    );

    for g in 0..n_gen {
        if let Some(limit) = max_evals {
            if eval_count >= limit {
                break;
            }
        }
        if let Some(limit) = max_time {
            if start_time.elapsed().as_secs_f64() >= limit {
                break;
            }
        }
        if is_moead {
            let cur_n = pop.len() / n_genes;
            let chunk_sz = if scorer.is_expr()
                && constraint_scorer.as_ref().is_none_or(|cs| cs.is_expr())
                && repair_py.is_none()
            {
                64
            } else {
                cur_n.max(1)
            };
            let mut sub_order: Vec<usize> = (0..cur_n).collect();
            rng.shuffle(&mut sub_order);
            let mut off = Vec::with_capacity(chunk_sz.min(cur_n) * n_genes);
            for sub_chunk in sub_order.chunks(chunk_sz) {
                off.clear();
                for &i in sub_chunk {
                    let before = off.len();
                    if crossover == "de" {
                        let (i1, i2, i3) =
                            moead_pick_3_parents(&mut rng, &neighbors[i % neighbors.len()], cur_n);
                        let p0 = &pop[i * n_genes..(i + 1) * n_genes];
                        let p1 = &pop[i1 * n_genes..(i1 + 1) * n_genes];
                        let p2 = &pop[i2 * n_genes..(i2 + 1) * n_genes];
                        let p3 = &pop[i3 * n_genes..(i3 + 1) * n_genes];
                        let j_rand = rng.usize(..n_genes);
                        for (j, vk) in vars.iter().enumerate() {
                            let val = match vk {
                                VarKind::Discrete(_) => {
                                    if rng.bool() {
                                        p0[j]
                                    } else {
                                        p1[j]
                                    }
                                }
                                VarKind::Continuous(lo, hi) => {
                                    if j == j_rand || rng.f64() < 0.9 {
                                        (p1[j] + 0.5 * (p2[j] - p3[j])).clamp(*lo, *hi)
                                    } else {
                                        p0[j]
                                    }
                                }
                            };
                            off.push(val);
                        }
                    } else {
                        let (i1, i2) =
                            moead_pick_parents(&mut rng, &neighbors[i % neighbors.len()], cur_n);
                        let p1 = &pop[i1 * n_genes..(i1 + 1) * n_genes];
                        let p2 = &pop[i2 * n_genes..(i2 + 1) * n_genes];
                        crossover_mixed_pair(&mut rng, p1, p2, &vars, &crossover, &mut off);
                    }
                    for (j, vk) in vars.iter().enumerate() {
                        if rng.f64() < 1.0 / (n_genes as f64).max(1.0) {
                            match vk {
                                VarKind::Discrete(choices) => {
                                    off[before + j] = choices[rng.usize(..choices.len())] as f64;
                                }
                                VarKind::Continuous(lo, hi) => {
                                    off[before + j] =
                                        poly_mutate_gene(&mut rng, off[before + j], *lo, *hi);
                                }
                            }
                        }
                    }
                }
                repair_mixed_pop(py, repair_py.as_ref(), &mut off, &vars)?;
                eval_count += off.len() / n_genes;
                let mut off_objs = scorer.eval(py, &off, &vars)?;
                validate_objectives(&off_objs, Some(n_obj))?;
                if minimize {
                    for row in &mut off_objs {
                        for v in row.iter_mut() {
                            *v = -*v;
                        }
                    }
                }
                let off_cvs = match &constraint_scorer {
                    Some(cs) => cs.eval_mixed(py, &off, &vars)?,
                    None => vec![],
                };
                moead_replace_neighbors(
                    &mut rng,
                    &mut pop,
                    &mut objs,
                    &mut cvs,
                    &off,
                    &off_objs,
                    &off_cvs,
                    sub_chunk,
                    n_genes,
                    &weights,
                    &neighbors,
                    &mut ideal,
                    constraint_scorer.is_some(),
                    eliminate_duplicates,
                    |a, b| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                );
            }
            if on_generation.is_some() || g + 1 == n_gen {
                (ranks, crowd) = compute_ranks_and_crowd(
                    &objs,
                    constraint_scorer.as_ref().map(|_| cvs.as_slice()),
                    false,
                );
            }
            if let Some(ref cb) = on_generation {
                let front_size = ranks.iter().filter(|&&r| r == 0).count();
                if cb.call1((g, front_size))?.is_truthy().ok() == Some(false) {
                    break;
                }
            }
            continue;
        }
        let cur_n = pop.len() / n_genes;
        let mut combined = Vec::with_capacity((cur_n + n_breed + n_mutate) * n_genes);
        combined.extend_from_slice(&pop);

        if crossover == "de" && cur_n > 0 {
            for _ in 0..n_breed {
                let i0 = nsga2_tournament(&mut rng, &ranks, &crowd);
                let ib = nsga2_tournament(&mut rng, &ranks, &crowd);
                let r1 = rng.usize(..cur_n);
                let r2 = rng.usize(..cur_n);
                let p0 = &pop[i0 * n_genes..(i0 + 1) * n_genes];
                let pb = &pop[ib * n_genes..(ib + 1) * n_genes];
                let pr1 = &pop[r1 * n_genes..(r1 + 1) * n_genes];
                let pr2 = &pop[r2 * n_genes..(r2 + 1) * n_genes];
                let j_rand = rng.usize(..n_genes);
                for (j, vk) in vars.iter().enumerate() {
                    let val = match vk {
                        VarKind::Discrete(_) => {
                            if rng.bool() {
                                p0[j]
                            } else {
                                pb[j]
                            }
                        }
                        VarKind::Continuous(lo, hi) => {
                            if j == j_rand || rng.f64() < 0.9 {
                                (p0[j] + 0.5 * (pb[j] - p0[j]) + 0.5 * (pr1[j] - pr2[j]))
                                    .clamp(*lo, *hi)
                            } else {
                                p0[j]
                            }
                        }
                    };
                    combined.push(val);
                }
            }
        } else {
            for _ in 0..n_breed {
                let i1 = nsga2_tournament(&mut rng, &ranks, &crowd);
                let i2 = nsga2_tournament(&mut rng, &ranks, &crowd);
                let p1 = &pop[i1 * n_genes..(i1 + 1) * n_genes];
                let p2 = &pop[i2 * n_genes..(i2 + 1) * n_genes];
                crossover_mixed_pair(&mut rng, p1, p2, &vars, &crossover, &mut combined);
            }
        }
        mutate_mixed_pop(
            &mut rng,
            &mut combined,
            &vars,
            n_mutate,
            mutation_sigma,
            &mutation,
        );
        repair_mixed_pop(
            py,
            repair_py.as_ref(),
            &mut combined[cur_n * n_genes..],
            &vars,
        )?;
        if eliminate_duplicates {
            crate::dedup_flat_slice(&mut combined, n_genes, |c| {
                c.iter().map(|v| v.to_bits()).collect::<Vec<u64>>()
            });
        }
        let off_slice = &combined[cur_n * n_genes..];
        let n_off = off_slice.len() / n_genes;
        eval_count += n_off;

        let mut all_objs = Vec::with_capacity(cur_n + n_off);
        all_objs.extend_from_slice(&objs);
        if n_off > 0 {
            let mut off_objs = scorer.eval(py, off_slice, &vars)?;
            validate_objectives(&off_objs, Some(n_obj))?;
            if minimize {
                for row in &mut off_objs {
                    for v in row.iter_mut() {
                        *v = -*v;
                    }
                }
            }
            all_objs.extend(off_objs);
        }
        let all_cvs = match &constraint_scorer {
            Some(cs) => {
                let mut c = Vec::with_capacity(cur_n + n_off);
                c.extend_from_slice(&cvs);
                if n_off > 0 {
                    c.extend(cs.eval_mixed(py, off_slice, &vars)?);
                }
                c
            }
            None => vec![],
        };
        let (kept, next_ranks, next_crowd) = select_nsga_survivors(
            &mut rng,
            &all_objs,
            constraint_scorer.as_ref().map(|_| all_cvs.as_slice()),
            n_pop,
            ref_points.as_deref(),
        );
        let mut next_pop = Vec::with_capacity(kept.len() * n_genes);
        let mut next_objs = Vec::with_capacity(kept.len());
        let mut next_cvs = Vec::with_capacity(if constraint_scorer.is_some() {
            kept.len()
        } else {
            0
        });
        for idx in kept {
            next_pop.extend_from_slice(&combined[idx * n_genes..(idx + 1) * n_genes]);
            next_objs.push(std::mem::take(&mut all_objs[idx]));
            if constraint_scorer.is_some() {
                next_cvs.push(all_cvs[idx]);
            }
        }
        pop = next_pop;
        objs = next_objs;
        cvs = next_cvs;
        ranks = next_ranks;
        crowd = next_crowd;
        if let Some(ref cb) = on_generation {
            let front_size = ranks.iter().filter(|&&r| r == 0).count();
            if cb.call1((g, front_size))?.is_truthy().ok() == Some(false) {
                break;
            }
        }
    }

    if minimize {
        for row in &mut objs {
            for v in row.iter_mut() {
                *v = -*v;
            }
        }
    }
    Ok((
        pop_to_py(py, &vars, &pop)?,
        objs,
        ranks,
        constraint_scorer.map(|_| cvs),
    ))
}
