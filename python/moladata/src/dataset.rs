use lens_reader::dataset::{self, Histogram, Summary};
use numpy::PyReadonlyArrayDyn;
use pyo3::{exceptions::PyValueError, prelude::*};
use std::collections::BTreeMap;

#[pyfunction]
fn dataset_role(name: &str) -> &'static str {
    dataset::role(name)
}

#[pyfunction]
fn image_roles(path: &str) -> (Option<&str>, Option<&str>) {
    dataset::image_roles(path)
}

#[pyfunction]
fn text_record(encoded: &str, chat: bool, max_characters: u64) -> PyResult<String> {
    lens_reader::text::record(encoded, chat, max_characters).map_err(PyValueError::new_err)
}

#[pyclass]
struct DatasetSummary(Summary);

#[pymethods]
impl DatasetSummary {
    #[new]
    fn new() -> Self {
        Self(Summary::default())
    }

    fn add(
        &mut self,
        labels: Vec<String>,
        split: &str,
        issues: Vec<String>,
        instances: BTreeMap<String, u64>,
        hashed: bool,
        dimensions: Option<[u32; 3]>,
    ) -> PyResult<()> {
        self.0
            .add(&labels, split, &issues, &instances, hashed, dimensions)
            .map_err(PyValueError::new_err)
    }

    fn result(&self, context: &str) -> PyResult<String> {
        self.0
            .result(context)
            .map(|v| v.to_string())
            .map_err(PyValueError::new_err)
    }

    fn take_classes(&mut self) -> String {
        dataset::classes_json(&mut self.0)
    }
}

#[pyclass]
struct DatasetHistogram(Histogram);
#[pymethods]
impl DatasetHistogram {
    #[new]
    fn new(low: f64, high: f64) -> PyResult<Self> {
        Ok(Self(
            Histogram::new(low, high).map_err(PyValueError::new_err)?,
        ))
    }

    fn add(&mut self, value: f64) {
        self.0.add(value);
    }

    fn result(&self) -> String {
        self.0.result().to_string()
    }
}

#[pyfunction]
fn dataset_distribution(values: PyReadonlyArrayDyn<'_, f64>, finite: u64) -> PyResult<String> {
    dataset::distribution(values.as_slice()?, finite)
        .map(|v| v.to_string())
        .map_err(PyValueError::new_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dataset_role, m)?)?;
    m.add_function(wrap_pyfunction!(image_roles, m)?)?;
    m.add_function(wrap_pyfunction!(text_record, m)?)?;
    m.add_class::<DatasetSummary>()?;
    m.add_class::<DatasetHistogram>()?;
    m.add_function(wrap_pyfunction!(dataset_distribution, m)?)
}
