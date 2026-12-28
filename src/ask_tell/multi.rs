use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList};

use super::codec::{
    BinReader, BinWriter, KIND_CONTINUOUS_MULTI, KIND_DISCRETE_MULTI, KIND_MIXED_MULTI,
};
use super::{dedup_tail_f64, dedup_tail_i64, extract_tell_cvs};
use crate::mixed::{
    coerce_mixed_gene, create_random_mixed_pop, crossover_mixed_pair, ind_to_py, mutate_mixed_pop,
    parse_variables, pop_to_py, seed_mixed_pop, VarKind,
};
use crate::nsga2::{
    build_ref_points, compute_ranks_and_crowd, moead_init_ideal, moead_pick_3_parents,
    moead_pick_parents, moead_replace_neighbors, moead_weights_and_neighbors, negate_objs,
    nsga2_tournament, select_nsga_survivors, validate_objectives,
};
use crate::real::{
    create_random_real_pop, crossover_real_pair, mutate_real_pop, poly_mutate_gene, seed_real_pop,
};
use crate::{
    create_random_pop, crossover_discrete_pair, dedup_flat_slice, extract_f64_matrix, make_rng,
    mutate_pop, mutate_unique_gene, seed_discrete_pop, validate_discrete_row, SlotDomain,
};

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

    pub(super) fn decode_bytes(data: &[u8]) -> PyResult<Self> {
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

    pub(super) fn decode_bytes(data: &[u8]) -> PyResult<Self> {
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

    pub(super) fn decode_bytes(data: &[u8]) -> PyResult<Self> {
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
