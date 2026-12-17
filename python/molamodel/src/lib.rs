use numpy::PyReadonlyArrayDyn;
use pyo3::{exceptions::PyValueError, prelude::*};

#[pyclass]
#[derive(Default)]
struct Scan(mola_model::Scan);

#[pymethods]
impl Scan {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn add32(&mut self, a: PyReadonlyArrayDyn<'_, f32>) -> PyResult<()> {
        self.0.stats.ingest(a.as_slice()?);
        Ok(())
    }

    fn add64(&mut self, a: PyReadonlyArrayDyn<'_, f64>) -> PyResult<()> {
        self.0.stats.ingest(a.as_slice()?);
        Ok(())
    }

    fn pair(
        &mut self,
        a: PyReadonlyArrayDyn<'_, f64>,
        b: PyReadonlyArrayDyn<'_, f64>,
    ) -> PyResult<()> {
        self.0
            .pair(a.as_slice()?, b.as_slice()?)
            .map_err(PyValueError::new_err)
    }
    fn difference(&self) -> (u64, Option<f64>, Option<f64>, Option<f64>) {
        self.0.difference()
    }
    fn result(&self) -> (u64, u64, u64, u64, Option<[f64; 5]>) {
        self.0.stats.result()
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Scan>()
}
