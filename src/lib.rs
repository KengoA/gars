mod ask_tell;
mod buffer;
mod cmaes;
mod constraints;
mod discrete;
mod expr;
mod mixed;
mod nsga2;
mod nsga3;
mod real;

pub(crate) use buffer::*;
pub(crate) use discrete::*;

use pyo3::prelude::*;

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<discrete::GASession>()?;
    m.add_class::<real::ContinuousSession>()?;
    m.add_class::<mixed::MixedSession>()?;
    m.add_class::<ask_tell::DiscreteAskTell>()?;
    m.add_class::<ask_tell::ContinuousAskTell>()?;
    m.add_class::<ask_tell::MixedAskTell>()?;
    m.add_class::<ask_tell::DiscreteMultiAskTell>()?;
    m.add_class::<ask_tell::ContinuousMultiAskTell>()?;
    m.add_class::<ask_tell::MixedMultiAskTell>()?;
    m.add_function(wrap_pyfunction!(discrete::run_ga, m)?)?;
    m.add_function(wrap_pyfunction!(real::run_real_ga, m)?)?;
    m.add_function(wrap_pyfunction!(mixed::run_mixed_ga, m)?)?;
    m.add_function(wrap_pyfunction!(nsga2::run_discrete_nsga2, m)?)?;
    m.add_function(wrap_pyfunction!(nsga2::run_continuous_nsga2, m)?)?;
    m.add_function(wrap_pyfunction!(mixed::run_mixed_nsga2, m)?)?;
    m.add_function(wrap_pyfunction!(nsga2::compute_hypervolume, m)?)?;
    m.add_function(wrap_pyfunction!(nsga2::py_non_dominated_sort, m)?)?;
    m.add_function(wrap_pyfunction!(nsga2::py_crowding_distance, m)?)?;
    m.add_function(wrap_pyfunction!(expr::eval_expr_batch, m)?)?;
    m.add_function(wrap_pyfunction!(expr::eval_multi_expr_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ask_tell::_unpickle_ask_tell, m)?)?;
    Ok(())
}
