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
    gars_capsule::stateful(py, (weights, values, capacity), |(w, v, cap), ind| {
        let mut wt = 0.0;
        let mut val = 0.0;
        for (j, &g) in ind.iter().enumerate() {
            if g != 0 {
                wt += w[j];
                val += v[j];
            }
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
    if weights.len() != capacities.len() {
        return Err(PyValueError::new_err(
            "weights and capacities must have same length",
        ));
    }
    gars_capsule::stateful(
        py,
        (weights, values, capacities),
        |(ws, vs, caps), ind| {
            let mut val = 0.0;
            for (j, &g) in ind.iter().enumerate() {
                if g != 0 {
                    val += vs[j];
                }
            }
            let mut excess = 0.0;
            for (w_row, &cap) in ws.iter().zip(caps.iter()) {
                let mut wt = 0.0;
                for (j, &g) in ind.iter().enumerate() {
                    if g != 0 {
                        wt += w_row[j];
                    }
                }
                if wt > cap {
                    excess += wt - cap;
                }
            }
            if excess == 0.0 {
                val
            } else {
                -excess
            }
        },
    )
}

#[pyfunction]
fn make_tsp_scorer_capsule(py: Python<'_>, dist: Vec<Vec<f64>>) -> PyResult<Py<PyCapsule>> {
    gars_capsule::stateful(py, dist, |d, ind| {
        let n = ind.len();
        let mut total = 0.0;
        for i in 0..n {
            let a = ind[i] as usize;
            let b = ind[(i + 1) % n] as usize;
            total += d[a][b];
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
