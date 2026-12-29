//! The garden's engine, reached from Python: one thin wrapper over the
//! `hortus_view` crate's byte protocol (the garden's engine, and its picture), like the componion's: the request is copied,
//! the GIL released for the whole of the work, and a panic answered as the
//! `engine_panic` refusal rather than unwound into Python.

use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::allium::guarded;

#[pyfunction]
pub fn hortus_call(py: Python<'_>, request: &[u8]) -> PyObject {
    let owned: Vec<u8> = request.to_vec();
    let answer = py.allow_threads(move || guarded(|| ::hortus_view::call(&owned)));
    PyBytes::new_bound(py, &answer).into()
}
