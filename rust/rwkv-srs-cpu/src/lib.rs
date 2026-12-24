// PyO3 0.22's exception macro probes its legacy `gil-refs` feature in the
// destination crate. Rust's check-cfg lint otherwise reports that internal
// probe as an unknown local feature.
#![allow(unexpected_cfgs)]

mod cpu_config;
mod features;
mod id_encoding;
#[macro_use]
mod profile;
mod gpu;
mod model;
pub mod model_weights;
mod ops;
mod portable_simd;
mod py_state;
mod state;
mod state_precision;
mod tensor_io;
pub(crate) mod v2o;
pub(crate) mod v3o;
pub mod weights;

use std::path::PathBuf;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyfunction]
fn backend_name() -> &'static str {
    "rust"
}

#[pyfunction]
fn build_profile() -> &'static str {
    if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    }
}

#[pyfunction]
fn native_api_version() -> u32 {
    87
}

pub(crate) fn model_artifact_info_to_pydict(
    py: Python<'_>,
    info: &weights::ModelArtifactInfo,
) -> PyResult<Py<PyDict>> {
    let identity = PyDict::new_bound(py);
    identity.set_item("model_version", info.identity.model_version.as_str())?;
    identity.set_item("model_format", &info.identity.model_format)?;
    identity.set_item("model_input_schema", &info.identity.model_input_schema)?;
    identity.set_item("feature_state_schema", &info.identity.feature_state_schema)?;
    identity.set_item("output_schema", &info.identity.output_schema)?;
    identity.set_item("artifact_sha256", &info.identity.artifact_sha256)?;
    identity.set_item(
        "source_checkpoint_sha256",
        info.identity.source_checkpoint_sha256.as_deref(),
    )?;
    identity.set_item(
        "source_weights_sha256",
        info.identity.source_weights_sha256.as_deref(),
    )?;

    let capabilities = PyDict::new_bound(py);
    capabilities.set_item("feature_width", info.capabilities.feature_width)?;
    capabilities.set_item("supports_curves", info.capabilities.supports_curves)?;
    capabilities.set_item("output_kind", info.capabilities.output_kind.as_str())?;

    let result = PyDict::new_bound(py);
    result.set_item("identity", identity)?;
    result.set_item("capabilities", capabilities)?;
    result.set_item("tensor_count", info.tensor_count)?;
    result.set_item("parameter_count", info.parameter_count)?;
    result.set_item("artifact_size_bytes", info.artifact_size_bytes)?;
    Ok(result.unbind())
}

#[pyfunction(name = "inspect_model_artifact")]
fn inspect_model_artifact_py(py: Python<'_>, path: PathBuf) -> PyResult<Py<PyDict>> {
    let info = weights::inspect_model_artifact(path)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    model_artifact_info_to_pydict(py, &info)
}

#[pyfunction]
fn claim_cpu_profile(profile: &str) -> PyResult<()> {
    cpu_config::claim_cpu_profile(profile).map_err(PyRuntimeError::new_err)
}

#[pyfunction]
fn physical_cpu_count() -> usize {
    num_cpus::get_physical().max(1)
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    gpu::register_exceptions(module)?;
    module.add_function(wrap_pyfunction!(backend_name, module)?)?;
    module.add_function(wrap_pyfunction!(build_profile, module)?)?;
    module.add_function(wrap_pyfunction!(native_api_version, module)?)?;
    module.add_function(wrap_pyfunction!(inspect_model_artifact_py, module)?)?;
    module.add_function(wrap_pyfunction!(claim_cpu_profile, module)?)?;
    module.add_function(wrap_pyfunction!(physical_cpu_count, module)?)?;
    module.add_function(wrap_pyfunction!(gpu::gpu_device_info_py, module)?)?;
    module.add_function(wrap_pyfunction!(
        v2o::qualification::v2o_qualification_snapshot,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        v3o::qualification::v3o_qualification_blocks,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(v2o::pack::v2o_pack_int_rows, module)?)?;
    module.add_function(wrap_pyfunction!(model::v2o_qualification_oracle, module)?)?;
    module.add_function(wrap_pyfunction!(model::v3o_qualification_oracle, module)?)?;
    module.add_function(wrap_pyfunction!(model::v2o_history_fingerprint, module)?)?;
    module.add_function(wrap_pyfunction!(
        v2o::qualification::v2o_qualification_incremental,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(features::scale_elapsed_days_py, module)?)?;
    module.add_function(wrap_pyfunction!(
        features::scale_elapsed_days_cumulative_py,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        features::scale_elapsed_seconds_py,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        features::scale_elapsed_seconds_cumulative_py,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(features::scale_duration_py, module)?)?;
    module.add_function(wrap_pyfunction!(features::scale_diff_new_cards_py, module)?)?;
    module.add_function(wrap_pyfunction!(features::scale_diff_reviews_py, module)?)?;
    module.add_function(wrap_pyfunction!(
        features::scale_cum_new_cards_today_py,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        features::scale_cum_reviews_today_py,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(features::scale_state_py, module)?)?;
    module.add_function(wrap_pyfunction!(
        features::scale_day_offset_diff_py,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(features::day_offset_encoding_py, module)?)?;
    module.add_function(wrap_pyfunction!(features::card_feature_columns_py, module)?)?;
    module.add_function(wrap_pyfunction!(ops::forgetting_curve_py, module)?)?;
    module.add_function(wrap_pyfunction!(ops::interp_py, module)?)?;
    module.add_function(wrap_pyfunction!(ops::predict_curve_py, module)?)?;
    module.add_function(wrap_pyfunction!(ops::curve_interval_py, module)?)?;
    module.add_function(wrap_pyfunction!(ops::simd_status_py, module)?)?;
    module.add_function(wrap_pyfunction!(ops::l2_normalize_last_dim_py, module)?)?;
    module.add_function(wrap_pyfunction!(ops::layer_norm_2d_py, module)?)?;
    module.add_function(wrap_pyfunction!(ops::group_norm_2d_py, module)?)?;
    module.add_function(wrap_pyfunction!(ops::single_timestep_py, module)?)?;
    module.add_function(wrap_pyfunction!(model::channel_mixer_forward_py, module)?)?;
    module.add_function(wrap_pyfunction!(model::time_mixer_forward_py, module)?)?;
    module.add_function(wrap_pyfunction!(model::rwkv_layer_forward_py, module)?)?;
    module.add_function(wrap_pyfunction!(model::rwkv_rnn_forward_py, module)?)?;
    module.add_function(wrap_pyfunction!(model::srs_review_py, module)?)?;
    module.add_function(wrap_pyfunction!(model::prediction_probability_py, module)?)?;
    module.add_class::<model::NativeRnn>()?;
    module.add_class::<model::NativeRuntime>()?;
    module.add_class::<model::NativePredictionBatch>()?;
    module.add_class::<model::NativeReviewBatch>()?;
    module.add_class::<py_state::DeterministicState>()?;
    Ok(())
}
