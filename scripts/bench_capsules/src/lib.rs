use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyCapsule;

#[pyfunction]
fn make_sum_scorer_capsule(py: Python<'_>) -> PyResult<Py<PyCapsule>> {
    gars_capsule::stateless(py, |ind| ind.iter().map(|&v| v as f64).sum())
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
    let packed: Vec<[f64; 2]> = weights
        .into_iter()
        .zip(values)
        .map(|(w, v)| [w, v])
        .collect();
    gars_capsule::stateful(py, (packed, capacity), |(wv, cap), ind| {
        let mut wt = 0.0;
        let mut val = 0.0;
        for (&g, &[w, v]) in ind.iter().zip(wv.iter()) {
            let m = if g != 0 { 1.0 } else { 0.0 };
            wt += m * w;
            val += m * v;
        }
        if wt <= *cap {
            val
        } else {
            cap - wt
        }
    })
}

#[pyfunction]
fn make_nqueens_scorer_capsule(py: Python<'_>) -> PyResult<Py<PyCapsule>> {
    gars_capsule::stateless(py, |ind| {
        let n = ind.len();
        let mut conflicts = 0usize;
        for i in 0..n {
            for j in (i + 1)..n {
                if (ind[i] - ind[j]).abs() == (j - i) as i64 {
                    conflicts += 1;
                }
            }
        }
        -(conflicts as f64)
    })
}

#[pyfunction]
fn make_mkp_scorer_capsule(
    py: Python<'_>,
    weights: Vec<Vec<f64>>,
    values: Vec<f64>,
    capacities: Vec<f64>,
) -> PyResult<Py<PyCapsule>> {
    let n_constr = capacities.len();
    if weights.len() != n_constr {
        return Err(PyValueError::new_err(
            "weights and capacities must have same length",
        ));
    }
    let n_items = values.len();
    if weights.iter().any(|r| r.len() != n_items) {
        return Err(PyValueError::new_err(
            "each weights row must match values length",
        ));
    }
    if n_constr == 3 {
        let packed: Vec<[f64; 4]> = (0..n_items)
            .map(|j| [values[j], weights[0][j], weights[1][j], weights[2][j]])
            .collect();
        let caps = [capacities[0], capacities[1], capacities[2]];
        return gars_capsule::stateful(py, (packed, caps), |(p, c), ind| {
            let mut val = 0.0;
            let mut w0 = 0.0;
            let mut w1 = 0.0;
            let mut w2 = 0.0;
            for (&g, &[v, a0, a1, a2]) in ind.iter().zip(p.iter()) {
                let m = if g != 0 { 1.0 } else { 0.0 };
                val += m * v;
                w0 += m * a0;
                w1 += m * a1;
                w2 += m * a2;
            }
            let excess = (w0 - c[0]).max(0.0) + (w1 - c[1]).max(0.0) + (w2 - c[2]).max(0.0);
            if excess == 0.0 {
                val
            } else {
                -excess
            }
        });
    }
    let stride = 1 + n_constr;
    let mut flat = Vec::with_capacity(n_items * stride);
    for (j, &v) in values.iter().enumerate() {
        flat.push(v);
        for w_row in &weights {
            flat.push(w_row[j]);
        }
    }
    gars_capsule::stateful(py, (flat, capacities, stride), |(fl, caps, st), ind| {
        let k = caps.len();
        let mut acc = vec![0.0f64; *st];
        for (&g, row) in ind.iter().zip(fl.chunks_exact(*st)) {
            if g != 0 {
                for (a, &rv) in acc.iter_mut().zip(row.iter()) {
                    *a += rv;
                }
            }
        }
        let excess: f64 = acc[1..=k]
            .iter()
            .zip(caps.iter())
            .map(|(&w, &c)| (w - c).max(0.0))
            .sum();
        if excess == 0.0 {
            acc[0]
        } else {
            -excess
        }
    })
}

#[pyfunction]
fn make_tsp_scorer_capsule(py: Python<'_>, dist: Vec<Vec<f64>>) -> PyResult<Py<PyCapsule>> {
    let n_cities = dist.len();
    if dist.iter().any(|r| r.len() != n_cities) {
        return Err(PyValueError::new_err("dist matrix must be square"));
    }
    let flat: Vec<f64> = dist.into_iter().flatten().collect();
    gars_capsule::stateful(py, (flat, n_cities), |(d, nc), ind| {
        let n = ind.len();
        if n == 0 {
            return 0.0;
        }
        let mut total = 0.0;
        let mut prev = ind[n - 1] as usize;
        for &city in ind {
            let cur = city as usize;
            total += d[prev * (*nc) + cur];
            prev = cur;
        }
        -total
    })
}

#[pyfunction]
fn make_fantasy_scorer_capsule(
    py: Python<'_>,
    salaries: Vec<f64>,
    fpts: Vec<f64>,
    salary_cap: f64,
) -> PyResult<Py<PyCapsule>> {
    if salaries.len() != fpts.len() {
        return Err(PyValueError::new_err(
            "salaries and fpts must have same length",
        ));
    }
    gars_capsule::stateful(py, (salaries, fpts, salary_cap), |(sals, pts, cap), ind| {
        let mut sal = 0.0;
        let mut fp = 0.0;
        for &pid in ind {
            let idx = pid as usize;
            sal += sals[idx];
            fp += pts[idx];
        }
        if sal <= *cap {
            fp
        } else {
            cap - sal
        }
    })
}

#[pymodule]
fn gars_bench_capsules(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(make_sum_scorer_capsule, m)?)?;
    m.add_function(wrap_pyfunction!(make_knapsack_scorer_capsule, m)?)?;
    m.add_function(wrap_pyfunction!(make_nqueens_scorer_capsule, m)?)?;
    m.add_function(wrap_pyfunction!(make_mkp_scorer_capsule, m)?)?;
    m.add_function(wrap_pyfunction!(make_tsp_scorer_capsule, m)?)?;
    m.add_function(wrap_pyfunction!(make_fantasy_scorer_capsule, m)?)?;
    Ok(())
}
