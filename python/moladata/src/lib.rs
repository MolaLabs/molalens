mod dataset;
mod metrics;
use numpy::{PyArray1, PyReadonlyArrayDyn};
use pyo3::prelude::*;

#[pyclass]
struct Column(mola_data::Column);

#[pymethods]
impl Column {
    #[new]
    fn new(capacity: usize, seed: u64) -> Self {
        Self(mola_data::Column::new(capacity, seed))
    }
    fn add32(&mut self, values: PyReadonlyArrayDyn<'_, f32>) -> PyResult<()> {
        self.0.ingest(values.as_slice()?);
        Ok(())
    }
    fn add64(&mut self, values: PyReadonlyArrayDyn<'_, f64>) -> PyResult<()> {
        self.0.ingest(values.as_slice()?);
        Ok(())
    }
    fn sample<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.0.sample())
    }
    fn result(&self) -> (u64, u64, u64, u64, Option<[f64; 5]>) {
        self.0.moments().result()
    }
}
type PixelStats = ([u64; 3], [u64; 3], [u64; 32]);
#[pyfunction]
fn rgb(pixels: PyReadonlyArrayDyn<'_, u8>) -> PyResult<PixelStats> {
    let c = mola_data::vision::rgb(pixels.as_slice()?)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok((c.sum, c.squares, c.brightness))
}

#[pyfunction]
fn labels8(ids: PyReadonlyArrayDyn<'_, u8>) -> PyResult<Vec<(usize, u64)>> {
    Ok(mola_data::vision::labels8(ids.as_slice()?))
}
#[pyfunction]
fn labels16(ids: PyReadonlyArrayDyn<'_, u16>) -> PyResult<Vec<(usize, u64)>> {
    Ok(mola_data::vision::labels16(ids.as_slice()?))
}

#[pymodule]
fn _data(m: &Bound<'_, PyModule>) -> PyResult<()> {
    dataset::register(m)?;
    metrics::register(m)?;
    m.add_function(wrap_pyfunction!(compatibility, m)?)?;
    m.add_function(wrap_pyfunction!(probe_files, m)?)?;
    m.add_function(wrap_pyfunction!(probe, m)?)?;
    m.add_function(wrap_pyfunction!(rgb, m)?)?;
    m.add_function(wrap_pyfunction!(labels8, m)?)?;
    m.add_function(wrap_pyfunction!(labels16, m)?)?;
    m.add_class::<Column>()
}

#[pyfunction]
fn probe(py: Python<'_>, name: &str, size: u64, read: Py<PyAny>) -> PyResult<String> {
    let mut error = None;
    let report = lens_reader::probe(name, size, &mut |start, length| match read
        .call1(py, (start, length))
        .and_then(|v| v.extract::<Vec<u8>>(py))
    {
        Ok(bytes) => Some(bytes),
        Err(e) => {
            error = Some(e);
            None
        }
    });
    if let Some(e) = error {
        return Err(e);
    }
    Ok(report.to_string())
}

#[pyfunction]
fn probe_files(py: Python<'_>, files: Vec<(String, u64)>, read: Py<PyAny>) -> PyResult<String> {
    let mut error = None;
    let report = lens_reader::inspect_files(&files, &mut |i, start, length| match read
        .call1(py, (i, start, length))
        .and_then(|v| v.extract::<Vec<u8>>(py))
    {
        Ok(bytes) => Some(bytes),
        Err(e) => {
            error = Some(e);
            None
        }
    });
    if let Some(e) = error {
        return Err(e);
    }
    Ok(report.to_string())
}

#[pyfunction]
fn compatibility(data: &[u8]) -> PyResult<String> {
    lens_reader::compatibility::compare(data)
        .map(|report| report.to_string())
        .map_err(pyo3::exceptions::PyValueError::new_err)
}
