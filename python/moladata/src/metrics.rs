use lens_reader::metrics::{self, Distance, Stats};
use pyo3::{exceptions::PyValueError, prelude::*};

#[pyclass]
struct TensorRanges(Box<dyn Iterator<Item = (u64, usize)> + Send + Sync>);

#[pymethods]
impl TensorRanges {
    #[new]
    fn new(count: u64, full: bool, seed: u64) -> Self {
        Self(Box::new(metrics::ranges(count, full, seed)))
    }
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__(&mut self) -> Option<(u64, usize)> {
        self.0.next()
    }
}

#[pyfunction]
fn tensor_cost(count: u64, full: bool) -> (u64, u64) {
    metrics::cost(count, full)
}

#[pyfunction]
fn tensor_width(dtype: &str) -> PyResult<usize> {
    metrics::width(dtype).map_err(PyValueError::new_err)
}

fn decode(dtype: &str, data: &[u8]) -> PyResult<Vec<f64>> {
    metrics::decode(dtype, data).map_err(PyValueError::new_err)
}

#[pyclass]
struct TensorStats(Stats);

#[pymethods]
impl TensorStats {
    #[new]
    fn new(seed: u64) -> Self {
        Self(Stats::new(seed))
    }

    fn add(&mut self, dtype: &str, bytes: &[u8]) -> PyResult<()> {
        self.0
            .ingest(&decode(dtype, bytes)?)
            .map_err(PyValueError::new_err)
    }
    fn result(&self, total: u64) -> String {
        self.0.result(total).to_string()
    }
}

#[pyclass]
struct TensorDistance(Distance);

#[pymethods]
impl TensorDistance {
    #[new]
    fn new() -> Self {
        Self(Distance::default())
    }

    fn pair(
        &mut self,
        left_type: &str,
        left: &[u8],
        right_type: &str,
        right: &[u8],
    ) -> PyResult<()> {
        self.0
            .pair(&decode(left_type, left)?, &decode(right_type, right)?)
            .map_err(PyValueError::new_err)
    }
    fn result(&self, total: u64) -> String {
        self.0.result(total).to_string()
    }
}

#[pyfunction]
fn align_tensors(before: &str, after: &str) -> PyResult<String> {
    metrics::align_json(before, after).map_err(PyValueError::new_err)
}

#[pyfunction]
fn finish_diff(before: &str, after: &str, data: &str) -> PyResult<String> {
    metrics::finish_json(before, after, data).map_err(PyValueError::new_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TensorRanges>()?;
    m.add_class::<TensorStats>()?;
    m.add_class::<TensorDistance>()?;
    m.add_function(wrap_pyfunction!(tensor_cost, m)?)?;
    m.add_function(wrap_pyfunction!(tensor_width, m)?)?;
    m.add_function(wrap_pyfunction!(align_tensors, m)?)?;
    m.add_function(wrap_pyfunction!(finish_diff, m)?)?;
    Ok(())
}
