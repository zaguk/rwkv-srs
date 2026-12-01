//! Native packing of V2o mapping rows into the little-endian int64 transport
//! (`V2oReviewBatch`). The Python packer stays authoritative for errors: on any
//! failure the facade re-packs in Python to raise its exact message.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyMapping, PyString};

fn integer(value: &Bound<'_, PyAny>) -> PyResult<i64> {
    if value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err("bool is not an integer here"));
    }
    value.extract::<i64>()
}

/// Pack `fields` of every mapping in the list or tuple `rows`.
#[pyfunction]
pub(crate) fn v2o_pack_int_rows<'py>(
    py: Python<'py>,
    rows: &Bound<'py, PyAny>,
    fields: Vec<String>,
) -> PyResult<Bound<'py, PyBytes>> {
    let names: Vec<Bound<'py, PyString>> =
        fields.iter().map(|f| PyString::new_bound(py, f)).collect();
    let count = rows.len()?;
    let mut out: Vec<u8> = Vec::with_capacity(count * names.len() * 8);
    for row in rows.iter()? {
        let row = row?;
        if let Ok(dict) = row.downcast::<PyDict>() {
            for name in &names {
                let value = dict
                    .get_item(name)?
                    .ok_or_else(|| PyValueError::new_err("missing field"))?;
                out.extend_from_slice(&integer(&value)?.to_le_bytes());
            }
        } else {
            let mapping = row.downcast::<PyMapping>()?;
            for name in &names {
                let value = mapping.get_item(name)?;
                out.extend_from_slice(&integer(&value)?.to_le_bytes());
            }
        }
    }
    Ok(PyBytes::new_bound(py, &out))
}
