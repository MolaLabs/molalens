use lens_reader::checkpoint;
use lens_reader::metrics::{self, Distance, Stats};
use pyo3::types::PyBytes;
use pyo3::{exceptions::PyValueError, prelude::*};
use std::collections::BTreeMap;

#[pyclass]
struct TensorLayout(checkpoint::Tensor);

#[pymethods]
impl TensorLayout {
    #[getter]
    fn count(&self) -> u64 {
        self.0.count
    }

    #[getter]
    fn dtype(&self) -> &str {
        &self.0.dtype
    }

    #[getter]
    fn offset(&self) -> u64 {
        self.0.offset
    }

    #[getter]
    fn span(&self) -> u64 {
        self.0.span
    }

    #[getter]
    fn external(&self) -> Option<&str> {
        self.0.external.as_deref()
    }

    #[getter]
    fn strided(&self) -> bool {
        self.0.strided()
    }

    fn cost(&self, full: bool) -> (u64, u64) {
        self.0.cost(full)
    }

    fn range(&self, start: u64, n: usize) -> PyResult<(u64, usize)> {
        self.0.range(start, n).map_err(PyValueError::new_err)
    }
    fn gather<'py>(
        &self,
        py: Python<'py>,
        data: &[u8],
        start: u64,
        n: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self
            .0
            .gather(data, start, n)
            .map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, &bytes))
    }
}

#[pyfunction]
fn tensor_plan(
    py: Python<'_>,
    name: &str,
    size: u64,
    metadata: &str,
    allow_external: bool,
    read: Py<PyAny>,
) -> PyResult<(String, BTreeMap<String, TensorLayout>)> {
    let mut error = None;
    let result = checkpoint::from_metadata(
        name,
        size,
        metadata,
        allow_external,
        &mut |offset, length| match read
            .call1(py, (offset, length))
            .and_then(|v| v.extract::<Vec<u8>>(py))
        {
            Ok(data) => Some(data),
            Err(e) => {
                error = Some(e);
                None
            }
        },
    );
    if let Some(e) = error {
        return Err(e);
    }
    let (layers, layouts) = result.map_err(PyValueError::new_err)?;
    Ok((
        layers,
        layouts
            .into_iter()
            .map(|(name, v)| (name, TensorLayout(v)))
            .collect(),
    ))
}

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
    m.add_class::<TensorLayout>()?;
    m.add_function(wrap_pyfunction!(tensor_plan, m)?)?;
    m.add_function(wrap_pyfunction!(align_tensors, m)?)?;
    m.add_function(wrap_pyfunction!(finish_diff, m)?)?;
    Ok(())
}
