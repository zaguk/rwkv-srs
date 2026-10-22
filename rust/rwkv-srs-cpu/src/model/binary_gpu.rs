//! Transactional FP32 WGPU executor for the binary-model immediate-pass model.
//!
//! binary-model retains independent feature/head shaders, typed state layouts,
//! precision policy, and profiling. Its mutating resident-state path reuses
//! only V1's model-independent RWKV-7 associative recurrence scheduler. Host
//! preparation retains public row order; identity grouping is an internal
//! scheduling detail.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::Instant;

#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{anyhow, bail, ensure, Context, Result};
use half::f16;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

use super::gpu::{GpuLayerMeta, PackedLinear, PackedNorm, WeightPacker};
use super::gpu_process_scan::{
    scan_chunk_reviews, AssociativeScanPipelines, GpuTimestampProfile, GpuTimestampStage,
};
use super::state::{
    FlatNativeRnnModuleState, FlatStateValues, NativeRnnModuleState, FLAT_STATE_LAYER_ELEMENTS,
};
use crate::gpu::{is_gpu_out_of_memory, GpuContext};
use crate::model_weights::BinaryBackboneWeights;
use crate::ops::f32_tensor_data;
use crate::state_precision::StatePrecision;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct BinaryResolvedIds {
    card_id: i64,
    note_id: i64,
    deck_id: i64,
    preset_id: i64,
}

mod architecture;
use architecture::BinaryGpuArchitecture;
mod prediction_half;
mod prediction_state_upload;
use prediction_state_upload::PredictionStateUpload;
mod state_source;
use state_source::{BinaryGpuStateSource, GpuModuleStateRef};
mod stage_profile;
use stage_profile::ShaderStageProfile;
pub(super) mod interleaved;

#[cfg(test)]
thread_local! {
    /// Unit-test-only fault after GPU execution/readback but before the host
    /// transaction commits either deterministic or recurrent state.
    static FAIL_AFTER_EXECUTE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Keep cross-chunk scan qualification small enough for the ordinary
    /// hardware differential instead of requiring a 520-review Oracle run.
    static TEST_SCAN_CHUNK_REVIEWS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// Force resident process arenas across shard boundaries with only a few
    /// identities. Production continues to derive this limit from the adapter
    /// and optional environment override.
    static TEST_PROCESS_STATE_SHARD_LIMIT_BYTES: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// Corrupt one decoded host readback before validation. This exercises the
    /// failure boundary without relying on undefined shader arithmetic.
    static TEST_READBACK_CORRUPTION: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    /// Profiling must fail closed if its readback fails after resident scatter.
    static FAIL_PUBLICATION_TIMESTAMP_READBACK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
const TEST_CORRUPT_PROBABILITY_READBACK: u8 = 1;
#[cfg(test)]
const TEST_CORRUPT_VALIDATION_READBACK: u8 = 2;

/// Unit-test-only process-wide counter because membership for the five typed
/// streams is deliberately reconciled by Rayon workers. GPU tests serialize
/// adapter access with the crate-wide guard before arming this fault.
#[cfg(test)]
static FAIL_RESERVATION_PATCH_AFTER_WRITES: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
pub(super) fn inject_failure_after_next_binary_gpu_execute() {
    FAIL_AFTER_EXECUTE.set(true);
}

#[cfg(test)]
fn inject_failure_after_binary_reservation_patch_writes(writes: usize) {
    assert!(writes > 0);
    FAIL_RESERVATION_PATCH_AFTER_WRITES.store(writes, Ordering::Release);
}

#[cfg(test)]
fn maybe_fail_after_binary_reservation_patch_write() -> Result<()> {
    let should_fail = loop {
        let remaining = FAIL_RESERVATION_PATCH_AFTER_WRITES.load(Ordering::Acquire);
        if remaining == 0 {
            break false;
        }
        if FAIL_RESERVATION_PATCH_AFTER_WRITES
            .compare_exchange_weak(
                remaining,
                remaining - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            break remaining == 1;
        }
    };
    if should_fail {
        bail!("injected binary-model prediction membership reservation failure");
    }
    Ok(())
}

#[cfg(test)]
struct BinaryGpuTestOverrides;
#[cfg(test)]
impl BinaryGpuTestOverrides {
    fn install(
        scan_chunk_reviews: Option<usize>,
        process_shard_limit_bytes: Option<usize>,
    ) -> Self {
        if let Some(value) = scan_chunk_reviews {
            assert!(value > 0);
        }
        if let Some(value) = process_shard_limit_bytes {
            assert!(value > 0);
        }
        TEST_SCAN_CHUNK_REVIEWS
            .with(|current| assert!(current.replace(scan_chunk_reviews).is_none()));
        TEST_PROCESS_STATE_SHARD_LIMIT_BYTES
            .with(|current| assert!(current.replace(process_shard_limit_bytes).is_none()));
        Self
    }
}
#[cfg(test)]
impl Drop for BinaryGpuTestOverrides {
    fn drop(&mut self) {
        TEST_SCAN_CHUNK_REVIEWS.with(|current| current.set(None));
        TEST_PROCESS_STATE_SHARD_LIMIT_BYTES.with(|current| current.set(None));
    }
}

const CHANNELS: usize = 128;
const TEMPLATE_FEATURE_WIDTH: usize = 128;
const HEADS: usize = 4;
const HEAD_SIZE: usize = 32;
const EXPECTED_LAYERS: usize = 16;
const INVALID_INDEX: u32 = u32::MAX;
const INITIAL_STATE_UPLOAD_CHUNK_BYTES: usize = 16 * 1024 * 1024;
const PROCESS_STATE_SYNC_CHUNK_BYTES: usize = 128 * 1024 * 1024;
const PROCESS_STATE_SHARD_LIMIT_ENV_VAR: &str =
    "RWKV_SRS_BINARY_GPU_PROCESS_STATE_SHARD_LIMIT_BYTES";
const FUSED_PREDICTION_STORAGE_BUFFERS: u32 = 10;
const FUSED_COMPACT_WEIGHT_PREDICTION_STORAGE_BUFFERS: u32 = 11;
const FUSED_PREDICTION_WORKGROUP_STORAGE_BYTES: u32 = 6_912;
const FUSED_SHARED_PREDICTION_WORKGROUP_STORAGE_BYTES: u32 = 13_824;
const AMD_VENDOR_ID: u32 = 0x1002;
// Keep common 30k--66,670 immutable candidate refreshes in one dispatch while
// bounding the largest feature upload to 54 MiB. Adapter binding and
// two-dimensional workgroup limits are applied below before this ceiling.
const MAX_FUSED_PREDICTION_DISPATCH_ROWS: usize = 131_072;
const SCAN_TRANSFORM_ELEMENTS: usize = 2 * HEADS * HEAD_SIZE * HEAD_SIZE;
const SCAN_ROW_HAS_STATE: u32 = 1;
const SCAN_ROW_LAST_PROCESS: u32 = 2;
const SCAN_ROW_COMMIT: u32 = 4;
const SCAN_CHUNK_LAST: u32 = 1;
const SCAN_CHUNK_PRESERVE_STATE: u32 = 2;
const FUSED_ROW_BATCHED_MIN_ROWS: usize = 2_048;
// Matched cold/mature sweeps lose with 1/2/4 public reviews but win at eight
// mature reviews. Avoid scan dispatch overhead below 16 encoded model rows.
const V5O_SCAN_MIN_MODEL_ROWS: usize = 16;
/// Portable per-dispatch ceiling derived from WebGPU's 128 MiB storage-binding
/// floor. A worst-case 1,024-identity four-layer binary-model stream occupies about
/// 71.3 MB; 2,048 identities would occupy about 142.6 MB and is not portable.
pub(super) const BINARY_GPU_PORTABLE_BATCH_ROWS: usize = 1_024;

fn maximum_fused_dispatch_rows_for_width(limits: &wgpu::Limits, feature_width: usize) -> usize {
    let storage_limit = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    let feature_row_bytes = (feature_width * std::mem::size_of::<f32>()) as u64;
    let state_slot_row_bytes = (5 * std::mem::size_of::<u32>()) as u64;
    let probability_row_bytes = std::mem::size_of::<f32>() as u64;
    let binding_rows = [
        storage_limit / feature_row_bytes,
        storage_limit / state_slot_row_bytes,
        storage_limit / probability_row_bytes,
    ]
    .into_iter()
    .min()
    .unwrap_or(0);
    let dimension = u64::from(limits.max_compute_workgroups_per_dimension);
    let dispatch_rows = dimension.saturating_mul(dimension);
    usize::try_from(binding_rows.min(dispatch_rows))
        .unwrap_or(usize::MAX)
        .clamp(1, MAX_FUSED_PREDICTION_DISPATCH_ROWS)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PredictionStatePrecision {
    F32,
    F16,
}

impl PredictionStatePrecision {
    const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
        }
    }

    const fn element_bytes(self) -> usize {
        match self {
            Self::F32 => std::mem::size_of::<f32>(),
            Self::F16 => std::mem::size_of::<f16>(),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PredictionStatePrecisionPolicy {
    Auto,
    F32,
    F16,
}

impl PredictionStatePrecisionPolicy {
    const fn name(self) -> &'static str {
        match self {
            Self::Auto => "default",
            Self::F32 => "f32",
            Self::F16 => "f16",
        }
    }

    fn attempts(self, shader_f16: bool) -> Result<Vec<PredictionStatePrecision>> {
        match self {
            Self::Auto if shader_f16 => Ok(vec![
                PredictionStatePrecision::F16,
                PredictionStatePrecision::F32,
            ]),
            Self::Auto | Self::F32 => Ok(vec![PredictionStatePrecision::F32]),
            Self::F16 if shader_f16 => Ok(vec![PredictionStatePrecision::F16]),
            Self::F16 => bail!(
                "forced FP16 prediction state requires shader-f16 support on the selected adapter"
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PredictionWeightPrecisionPolicy {
    Auto,
    F32,
    F16,
}

impl PredictionWeightPrecisionPolicy {
    const fn name(self) -> &'static str {
        match self {
            Self::Auto => "default",
            Self::F32 => "f32",
            Self::F16 => "f16",
        }
    }

    fn allows_f16(self) -> bool {
        self != Self::F32
    }
}

fn prefer_compact_prediction_matrices(
    policy: PredictionWeightPrecisionPolicy,
    shared_row_shape: bool,
    compact_shared_available: bool,
    fp32_shared_available: bool,
) -> bool {
    policy == PredictionWeightPrecisionPolicy::F16
        || !shared_row_shape
        || compact_shared_available
        || !fp32_shared_available
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum BinaryGpuBatchMode {
    Predict,
    Process,
    StateOnly,
}

impl BinaryGpuBatchMode {
    fn name(self) -> &'static str {
        match self {
            Self::Predict => "predict_many",
            Self::Process => "process_many",
            Self::StateOnly => "build_state_only",
        }
    }

    fn mutates_state(self) -> bool {
        self != Self::Predict
    }
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum EntityKey {
    Card(i64),
    Deck(i64),
    Note(i64),
    Preset(i64),
    User,
}

#[derive(Clone)]
struct ModelRow {
    ids: BinaryResolvedIds,
    commit: bool,
    output_slot: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct SegmentMeta {
    start: u32,
    count: u32,
    state_slot: u32,
    has_state: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct DispatchParams {
    row_count: u32,
    module_index: u32,
    layer_index: u32,
    local_layer: u32,
    layers: u32,
    segment_count: u32,
    dispatch_width: u32,
    // Legacy processing uses this word for StatePrecision::half_stream;
    // feature/head/observational entry points leave it zero.
    _pad1: u32,
}

struct PackedBinaryModel {
    architecture: BinaryGpuArchitecture,
    v5o_shared_prediction: bool,
    private_prediction_carry: bool,
    reuse_feature_scratch: bool,
    precise_process_decay: bool,
    values: Vec<f32>,
    half_values: Vec<f16>,
    normalization_values: Vec<f32>,
    features_input: PackedLinear,
    features_norm: PackedNorm,
    features_output: PackedLinear,
    layers: Vec<Vec<super::gpu::PackedLayer>>,
    prehead_norm: PackedNorm,
    head_p: PackedLinear,
    pass_linear: PackedLinear,
}

impl PackedBinaryModel {
    fn from_backbone(
        weights: &BinaryBackboneWeights,
        architecture: BinaryGpuArchitecture,
    ) -> Result<Self> {
        ensure!(
            weights.rwkv_modules.len() == 5,
            "binary-model GPU requires five recurrent modules, got {}",
            weights.rwkv_modules.len()
        );
        let mut packer = WeightPacker::default();
        let features_input = packer.linear(
            &weights.features2card.input_linear,
            architecture.feature_width(),
            512,
        )?;
        let features_norm = packer.norm(&weights.features2card.norm, 512)?;
        let features_output = packer.linear(&weights.features2card.output_linear, 512, CHANNELS)?;
        let mut layers = Vec::with_capacity(weights.rwkv_modules.len());
        for module in &weights.rwkv_modules {
            let mut packed_layers = Vec::with_capacity(module.blocks.len());
            for layer in &module.blocks {
                packed_layers.push(packer.layer(layer)?);
            }
            layers.push(packed_layers);
        }
        ensure!(
            layers.iter().map(Vec::len).sum::<usize>() == EXPECTED_LAYERS,
            "binary-model GPU expected {EXPECTED_LAYERS} recurrent layers"
        );
        let prehead_norm = packer.norm(&weights.prehead_norm, CHANNELS)?;
        let head_p = packer.linear(&weights.head_p, CHANNELS, 512)?;
        let pass_linear = packer.linear(&weights.pass_linear, 512, 1)?;
        if packer.values.len() % 2 != 0 {
            packer.values.push(f16::ZERO);
            packer.full_precision_values.push(0.0);
        }
        Ok(Self {
            architecture,
            v5o_shared_prediction: gpu_env_flag("RWKV_SRS_V5O_GPU_SHARED_ROWS", true)?,
            private_prediction_carry: gpu_env_flag("RWKV_SRS_V5O_GPU_PRIVATE_CARRY", true)?,
            reuse_feature_scratch: gpu_env_flag("RWKV_SRS_V5O_GPU_REUSE_FEATURE_SCRATCH", true)?,
            precise_process_decay: gpu_env_flag("RWKV_SRS_V5O_GPU_PRECISE_DECAY", true)?,
            values: packer.full_precision_values,
            half_values: packer.values,
            normalization_values: packer.normalization_values,
            features_input,
            features_norm,
            features_output,
            layers,
            prehead_norm,
            head_p,
            pass_linear,
        })
    }

    fn layer_metadata(&self) -> Vec<GpuLayerMeta> {
        let mut metadata = Vec::with_capacity(EXPECTED_LAYERS);
        for (module_index, layers) in self.layers.iter().enumerate() {
            let entity_stride = (layers.len() * FLAT_STATE_LAYER_ELEMENTS) as u32;
            for (local_layer, layer) in layers.iter().copied().enumerate() {
                metadata.push(layer.gpu_meta(
                    module_index as u32,
                    entity_stride,
                    local_layer as u32,
                ));
            }
        }
        metadata
    }

    fn shader_source(
        &self,
        prediction_state_precision: PredictionStatePrecision,
        compact_prediction_weights: bool,
        shared_prediction_rows: bool,
    ) -> Result<String> {
        ensure!(
            !shared_prediction_rows
                || (self.private_prediction_carry && self.reuse_feature_scratch),
            "V5o shared-row prediction requires private carries and reused feature scratch"
        );
        let mut source = self.architecture.adapt_shader(
            include_str!("binary_gpu.wgsl").to_owned(),
            self.private_prediction_carry,
            self.reuse_feature_scratch,
        )?;
        source = source.replace(
            "/*__STATE_STORAGE_ROUNDING__*/",
            crate::state_precision::GPU_STORAGE_SHADER,
        );
        if shared_prediction_rows {
            for (old, new) in [
                ("x: array<f32, 128>", "x: array<f32, 256>"),
                ("stream_v0: array<f32, 5>", "stream_v0: array<f32, 10>"),
            ] {
                ensure!(
                    source.matches(old).count() == 1,
                    "V5o shared-row scratch declaration changed: {old}"
                );
                source = source.replacen(old, new, 1);
            }
        }
        if self.precise_process_decay {
            source = super::gpu_decay::shader_source(source, super::gpu_decay::DecaySite::Module)?;
        }
        source = source.replace(
            "/*__PREDICTION_F16_ENABLE__*/",
            if prediction_state_precision == PredictionStatePrecision::F16
                || compact_prediction_weights
            {
                "enable f16;"
            } else {
                ""
            },
        );
        source = source.replace(
            "/*__PREDICTION_STATE_TYPE__*/",
            prediction_state_precision.name(),
        );
        source = source.replace(
            "/*__COMPACT_WEIGHT_BINDING__*/",
            if compact_prediction_weights {
                r#"@group(0) @binding(17)
var<storage, read> compact_prediction_weights: array<f16>;

fn prediction_matrix_weight(index: u32) -> f32 {
    return f32(compact_prediction_weights[index]);
}"#
            } else {
                r#"fn prediction_matrix_weight(index: u32) -> f32 {
    return model_weights[index];
}"#
            },
        );
        let prediction_rows = if shared_prediction_rows { 2 } else { 1 };
        for (placeholder, value) in [
            ("/*__PREDICTION_SMALL_VALUES__*/", prediction_rows * 128),
            ("/*__PREDICTION_LARGE_VALUES__*/", prediction_rows * 512),
            ("/*__PREDICTION_EXTRA_VALUES__*/", prediction_rows * 448),
        ] {
            source = source.replace(placeholder, &value.to_string());
        }
        let shared_prediction_source = if shared_prediction_rows {
            self.architecture
                .adapt_shared_prediction(shared_prediction_functions()?)?
        } else {
            String::new()
        };
        source = source.replace(
            "/*__SHARED_PREDICTION_FUNCTIONS__*/",
            &shared_prediction_source,
        );
        source = source.replace(
            "/*__FEATURE_DIM__*/",
            &self.architecture.feature_width().to_string(),
        );
        source = source.replace("/*__LINEAR_FUNCTIONS__*/", &linear_functions());
        for (placeholder, value) in [
            ("/*__FEATURES_INPUT_W__*/", self.features_input.weight),
            ("/*__FEATURES_INPUT_B__*/", self.features_input.bias),
            ("/*__FEATURES_NORM_W__*/", self.features_norm.weight),
            ("/*__FEATURES_NORM_B__*/", self.features_norm.bias),
            ("/*__FEATURES_OUTPUT_W__*/", self.features_output.weight),
            ("/*__FEATURES_OUTPUT_B__*/", self.features_output.bias),
            ("/*__PREHEAD_W__*/", self.prehead_norm.weight),
            ("/*__PREHEAD_B__*/", self.prehead_norm.bias),
            ("/*__HEAD_P_W__*/", self.head_p.weight),
            ("/*__HEAD_P_B__*/", self.head_p.bias),
            ("/*__PASS_LINEAR_W__*/", self.pass_linear.weight),
            ("/*__PASS_LINEAR_B__*/", self.pass_linear.bias),
        ] {
            source = source.replace(placeholder, &value.to_string());
        }
        if source.contains("/*__") {
            bail!("internal binary-model GPU shader template has an unresolved placeholder");
        }
        Ok(source)
    }
}

fn shared_prediction_functions() -> Result<String> {
    // This model's shared helpers always calculate in FP32. Specialize before
    // applying its guarded model-specific scheduling transformations. The
    // half-variance experiment belongs to V1, not V5o, regardless of the
    // prediction state's or weights' storage precision.
    let mut shared = include_str!("gpu_predict_shared_rows.wgsl")
        .replace("Math", "f32")
        .replace("/*__STABLE_HALF_GROUP_NORM__*/", "false")
        .replace("/*__HALF_HEAD_HELPERS__*/", "")
        .replace("/*__HALF_HEAD_CALL__*/", "")
        .replace("/*__HALF_HEAD_ARGUMENTS__*/", "")
        .replace("/*__HALF_HEAD_INDEX__*/", "");
    let mut shared_linear_functions = String::new();
    for (name, values, base0, base1) in [
        ("x", "x", "0u", "SMALL_STRIDE"),
        ("norm", "norm_values", "0u", "SMALL_STRIDE"),
        ("tmp0", "tmp0", "0u", "LARGE_STRIDE"),
        ("tmp1", "tmp1", "0u", "LARGE_STRIDE"),
        ("v", "tmp0", "V_OFFSET", "LARGE_STRIDE + V_OFFSET"),
        ("d", "tmp1", "D_OFFSET", "LARGE_STRIDE + D_OFFSET"),
        ("a", "tmp1", "A_OFFSET", "LARGE_STRIDE + A_OFFSET"),
        ("g", "extra", "G_OFFSET", "EXTRA_STRIDE + G_OFFSET"),
        ("out", "extra", "OUT_OFFSET", "EXTRA_STRIDE + OUT_OFFSET"),
    ] {
        shared_linear_functions.push_str(&format!(
            r#"
fn shared_linear_{name}(
    output: u32,
    input_dim: u32,
    output_dim: u32,
    weight_offset: u32,
    bias_offset: u32,
    lane: u32,
) {{
    var output_index = lane;
    loop {{
        if (output_index >= output_dim) {{ break; }}
        var sum0 = 0.0;
        var sum1 = 0.0;
        if (bias_offset != INVALID_INDEX) {{
            let bias = f32(model_weights[bias_offset + output_index]);
            sum0 = bias;
            sum1 = bias;
        }}
        let packed_stride = output_dim * 4u;
        let packed_output_offset = output_index * 4u;
        var input_index = 0u;
        // Complete sixteen-value blocks need only one bounds check. The
        // four-value tail below retains the 8-value LoRA and feature widths.
        loop {{
            if (input_index + 16u > input_dim) {{ break; }}
            let packed_offset = weight_offset
                + input_index * output_dim
                + packed_output_offset;
            let weight0 = prediction_matrix_weight(packed_offset);
            let weight1 = prediction_matrix_weight(packed_offset + 1u);
            let weight2 = prediction_matrix_weight(packed_offset + 2u);
            let weight3 = prediction_matrix_weight(packed_offset + 3u);
            sum0 += {values}[{base0} + input_index] * weight0;
            sum0 += {values}[{base0} + input_index + 1u] * weight1;
            sum0 += {values}[{base0} + input_index + 2u] * weight2;
            sum0 += {values}[{base0} + input_index + 3u] * weight3;
            sum1 += {values}[{base1} + input_index] * weight0;
            sum1 += {values}[{base1} + input_index + 1u] * weight1;
            sum1 += {values}[{base1} + input_index + 2u] * weight2;
            sum1 += {values}[{base1} + input_index + 3u] * weight3;
            input_index += 4u;
            let next_packed_offset = packed_offset + packed_stride;
            let weight4 = prediction_matrix_weight(next_packed_offset);
            let weight5 = prediction_matrix_weight(next_packed_offset + 1u);
            let weight6 = prediction_matrix_weight(next_packed_offset + 2u);
            let weight7 = prediction_matrix_weight(next_packed_offset + 3u);
            sum0 += {values}[{base0} + input_index] * weight4;
            sum0 += {values}[{base0} + input_index + 1u] * weight5;
            sum0 += {values}[{base0} + input_index + 2u] * weight6;
            sum0 += {values}[{base0} + input_index + 3u] * weight7;
            sum1 += {values}[{base1} + input_index] * weight4;
            sum1 += {values}[{base1} + input_index + 1u] * weight5;
            sum1 += {values}[{base1} + input_index + 2u] * weight6;
            sum1 += {values}[{base1} + input_index + 3u] * weight7;
            input_index += 4u;
            let third_packed_offset = next_packed_offset + packed_stride;
            let weight8 = prediction_matrix_weight(third_packed_offset);
            let weight9 = prediction_matrix_weight(third_packed_offset + 1u);
            let weight10 = prediction_matrix_weight(third_packed_offset + 2u);
            let weight11 = prediction_matrix_weight(third_packed_offset + 3u);
            sum0 += {values}[{base0} + input_index] * weight8;
            sum0 += {values}[{base0} + input_index + 1u] * weight9;
            sum0 += {values}[{base0} + input_index + 2u] * weight10;
            sum0 += {values}[{base0} + input_index + 3u] * weight11;
            sum1 += {values}[{base1} + input_index] * weight8;
            sum1 += {values}[{base1} + input_index + 1u] * weight9;
            sum1 += {values}[{base1} + input_index + 2u] * weight10;
            sum1 += {values}[{base1} + input_index + 3u] * weight11;
            input_index += 4u;
            let fourth_packed_offset = third_packed_offset + packed_stride;
            let weight12 = prediction_matrix_weight(fourth_packed_offset);
            let weight13 = prediction_matrix_weight(fourth_packed_offset + 1u);
            let weight14 = prediction_matrix_weight(fourth_packed_offset + 2u);
            let weight15 = prediction_matrix_weight(fourth_packed_offset + 3u);
            sum0 += {values}[{base0} + input_index] * weight12;
            sum0 += {values}[{base0} + input_index + 1u] * weight13;
            sum0 += {values}[{base0} + input_index + 2u] * weight14;
            sum0 += {values}[{base0} + input_index + 3u] * weight15;
            sum1 += {values}[{base1} + input_index] * weight12;
            sum1 += {values}[{base1} + input_index + 1u] * weight13;
            sum1 += {values}[{base1} + input_index + 2u] * weight14;
            sum1 += {values}[{base1} + input_index + 3u] * weight15;
            input_index += 4u;
        }}
        var tail_packed_offset = weight_offset
            + input_index * output_dim
            + packed_output_offset;
        loop {{
            if (input_index >= input_dim) {{ break; }}
            let weight0 = prediction_matrix_weight(tail_packed_offset);
            let weight1 = prediction_matrix_weight(tail_packed_offset + 1u);
            let weight2 = prediction_matrix_weight(tail_packed_offset + 2u);
            let weight3 = prediction_matrix_weight(tail_packed_offset + 3u);
            sum0 += {values}[{base0} + input_index] * weight0;
            sum0 += {values}[{base0} + input_index + 1u] * weight1;
            sum0 += {values}[{base0} + input_index + 2u] * weight2;
            sum0 += {values}[{base0} + input_index + 3u] * weight3;
            sum1 += {values}[{base1} + input_index] * weight0;
            sum1 += {values}[{base1} + input_index + 1u] * weight1;
            sum1 += {values}[{base1} + input_index + 2u] * weight2;
            sum1 += {values}[{base1} + input_index + 3u] * weight3;
            input_index += 4u;
            tail_packed_offset += packed_stride;
        }}
        shared_set_scratch_value(output, 0u, output_index, sum0);
        shared_set_scratch_value(output, 1u, output_index, sum1);
        output_index += SHARED_LANES;
    }}
    workgroupBarrier();
}}
"#,
        ));
    }
    shared_linear_functions.push_str(
        r#"
fn shared_binary_probability_head(lane: u32, row0: u32, row1: u32) {
    var partial0 = 0.0;
    var partial1 = 0.0;
    var index = lane;
    loop {
        if (index >= 512u) { break; }
        let weight = prediction_matrix_weight(/*__PASS_LINEAR_W__*/u + index);
        partial0 += tmp0[index] * weight;
        partial1 += tmp0[LARGE_STRIDE + index] * weight;
        index += SHARED_LANES;
    }
    tmp1[lane] = partial0;
    tmp1[LARGE_STRIDE + lane] = partial1;
    workgroupBarrier();

    var stride = SHARED_LANES / 2u;
    loop {
        if (stride == 0u) { break; }
        if (lane < stride) {
            tmp1[lane] += tmp1[lane + stride];
            tmp1[LARGE_STRIDE + lane] += tmp1[LARGE_STRIDE + lane + stride];
        }
        workgroupBarrier();
        stride >>= 1u;
    }
    if (lane == 0u) {
        var bias = 0.0;
        if (/*__PASS_LINEAR_B__*/u != INVALID_INDEX) {
            bias = f32(model_weights[/*__PASS_LINEAR_B__*/u]);
        }
        probabilities[row0] = sigmoid(tmp1[0] + bias);
        probabilities[row1] = sigmoid(tmp1[LARGE_STRIDE] + bias);
    }
}
"#,
    );
    shared = shared.replace("/*__SHARED_LINEAR_FUNCTIONS__*/", &shared_linear_functions);
    shared = super::gpu::prepare_shared_recurrent_queries(shared, false)?;
    shared = shared.replace("INVALID_SLOT", "INVALID_INDEX");
    shared = shared.replace("state_value(", "prediction_state_value(");
    shared = shared.replace("query_slots", "prediction_state_slots");
    shared = shared.replace("92u", &format!("{TEMPLATE_FEATURE_WIDTH}u"));
    shared = shared.replace(
        "let row0 = workgroup.x * SHARED_ROWS;",
        "let row0 = (workgroup.x + workgroup.y * params.dispatch_width) * SHARED_ROWS;",
    );
    let v1_head = r#"    shared_linear_tmp0(BUF_TMP1, 512u, 4u, /*__P_LINEAR_W__*/u, /*__P_LINEAR_B__*/u, lane);
    if (lane == 0u) {
        var slot = 0u;
        loop {
            if (slot >= SHARED_ROWS) { break; }
            let row_large_base = slot * LARGE_STRIDE;
            var maximum = tmp1[row_large_base];
            maximum = max(maximum, tmp1[row_large_base + 1u]);
            maximum = max(maximum, tmp1[row_large_base + 2u]);
            maximum = max(maximum, tmp1[row_large_base + 3u]);
            let exp0 = exp(tmp1[row_large_base] - maximum);
            let exp1 = exp(tmp1[row_large_base + 1u] - maximum);
            let exp2 = exp(tmp1[row_large_base + 2u] - maximum);
            let exp3 = exp(tmp1[row_large_base + 3u] - maximum);
            probabilities[row0 + slot] = f32(1.0 - exp0 / (exp0 + exp1 + exp2 + exp3));
            slot += 1u;
        }
    }"#;
    let binary_head = r#"    shared_binary_probability_head(lane, row0, row1);"#;
    ensure!(
        shared.contains(v1_head),
        "internal V1 shared prediction head template changed"
    );
    shared = shared.replace(v1_head, binary_head);
    Ok(shared)
}

fn linear_functions() -> String {
    let mut result = String::new();
    for (prefix, setter) in [
        ("", "set_scratch_value"),
        ("prediction_", "set_prediction_scratch_value"),
    ] {
        for (name, values, base) in [
            ("x", "x", "0u"),
            ("norm", "norm_values", "0u"),
            ("tmp0", "tmp0", "0u"),
            ("tmp1", "tmp1", "0u"),
            ("v", "tmp0", "V_OFFSET"),
            ("d", "tmp1", "D_OFFSET"),
            ("a", "tmp1", "A_OFFSET"),
            ("g", "extra", "G_OFFSET"),
            ("out", "extra", "OUT_OFFSET"),
        ] {
            result.push_str(&format!(
                r#"
fn {prefix}linear_{name}(
    output: u32,
    input_dim: u32,
    output_dim: u32,
    weight_offset: u32,
    bias_offset: u32,
    lane: u32,
) {{
    var output_index = lane;
    loop {{
        if (output_index >= output_dim) {{ break; }}
        var sum = 0.0;
        if (bias_offset != INVALID_INDEX) {{
            sum = f32(model_weights[bias_offset + output_index]);
        }}
        var input_index = 0u;
        // Match the qualified shared predictor's sixteen-value input step.
        loop {{
            if (input_index >= input_dim) {{ break; }}
            let packed_offset = weight_offset
                + input_index * output_dim
                + output_index * 4u;
            sum += {values}[{base} + input_index]
                * prediction_matrix_weight(packed_offset);
            sum += {values}[{base} + input_index + 1u]
                * prediction_matrix_weight(packed_offset + 1u);
            sum += {values}[{base} + input_index + 2u]
                * prediction_matrix_weight(packed_offset + 2u);
            sum += {values}[{base} + input_index + 3u]
                * prediction_matrix_weight(packed_offset + 3u);
            input_index += 4u;
            if (input_index >= input_dim) {{ break; }}
            let next_packed_offset = weight_offset
                + input_index * output_dim
                + output_index * 4u;
            sum += {values}[{base} + input_index]
                * prediction_matrix_weight(next_packed_offset);
            sum += {values}[{base} + input_index + 1u]
                * prediction_matrix_weight(next_packed_offset + 1u);
            sum += {values}[{base} + input_index + 2u]
                * prediction_matrix_weight(next_packed_offset + 2u);
            sum += {values}[{base} + input_index + 3u]
                * prediction_matrix_weight(next_packed_offset + 3u);
            input_index += 4u;
            if (input_index >= input_dim) {{ break; }}
            let third_packed_offset = weight_offset
                + input_index * output_dim
                + output_index * 4u;
            sum += {values}[{base} + input_index]
                * prediction_matrix_weight(third_packed_offset);
            sum += {values}[{base} + input_index + 1u]
                * prediction_matrix_weight(third_packed_offset + 1u);
            sum += {values}[{base} + input_index + 2u]
                * prediction_matrix_weight(third_packed_offset + 2u);
            sum += {values}[{base} + input_index + 3u]
                * prediction_matrix_weight(third_packed_offset + 3u);
            input_index += 4u;
            if (input_index >= input_dim) {{ break; }}
            let fourth_packed_offset = weight_offset
                + input_index * output_dim
                + output_index * 4u;
            sum += {values}[{base} + input_index]
                * prediction_matrix_weight(fourth_packed_offset);
            sum += {values}[{base} + input_index + 1u]
                * prediction_matrix_weight(fourth_packed_offset + 1u);
            sum += {values}[{base} + input_index + 2u]
                * prediction_matrix_weight(fourth_packed_offset + 2u);
            sum += {values}[{base} + input_index + 3u]
                * prediction_matrix_weight(fourth_packed_offset + 3u);
            input_index += 4u;
        }}
        {setter}(output, output_index, sum);
        output_index += 128u;
    }}
    workgroupBarrier();
}}
"#,
            ));
        }
    }
    result
}

#[derive(Default)]
struct BinaryGpuProfile {
    shader_stages: Option<Box<ShaderStageProfile>>,
    initialization_ns: u128,
    calls: u64,
    prediction_calls: u64,
    process_calls: u64,
    state_only_calls: u64,
    rows: u64,
    model_rows: u64,
    max_dispatch_rows: usize,
    feature_upload_bytes: u64,
    state_upload_bytes: u64,
    state_readback_bytes: u64,
    output_readback_bytes: u64,
    peak_transaction_transfer_bytes: u64,
    feature_preparation_ns: u128,
    topology_state_packing_ns: u128,
    prediction_state_cache_ns: u128,
    prediction_state_reservation_ns: u128,
    buffer_setup_ns: u128,
    command_setup_ns: u128,
    submit_wait_ns: u128,
    readback_decode_ns: u128,
    total_ns: u128,
    last_mode: &'static str,
    last_rows: usize,
    last_model_rows: usize,
    last_feature_upload_bytes: u64,
    last_state_upload_bytes: u64,
    last_state_readback_bytes: u64,
    last_output_readback_bytes: u64,
    last_feature_preparation_ns: u128,
    last_topology_state_packing_ns: u128,
    last_prediction_state_cache_ns: u128,
    last_prediction_state_reservation_ns: u128,
    last_prediction_state_reservation_upload_bytes: u64,
    last_buffer_setup_ns: u128,
    last_command_setup_ns: u128,
    last_submit_wait_ns: u128,
    last_readback_decode_ns: u128,
    last_total_ns: u128,
    prediction_state_cache_hits: u64,
    prediction_state_cache_misses: u64,
    prediction_state_cache_invalidations: u64,
    prediction_state_bulk_invalidations: u64,
    prediction_state_membership_reservations: u64,
    prediction_state_streaming_calls: u64,
    last_prediction_state_streaming: bool,
    last_prediction_state_streaming_reason: Option<String>,
    prediction_slot_cache_hits: u64,
    prediction_slot_cache_incremental_hits: u64,
    last_prediction_slot_cache_hit: bool,
    last_prediction_slot_cache_incremental_hit: bool,
    prediction_state_patch_upload_bytes: u64,
    prediction_state_patch_ns: u128,
    last_prediction_state_cache_hits: u64,
    last_prediction_state_cache_misses: u64,
    last_prediction_state_resident_bytes: u64,
    prediction_state_resident_high_water_bytes: u64,
    prediction_state_allocation_high_water_bytes: u64,
    last_prediction_state_allocation_high_water_bytes: u64,
    last_prediction_state_patch_upload_bytes: u64,
    last_prediction_state_patch_ns: u128,
    fused_prediction_calls: u64,
    fused_prediction_fallback_calls: u64,
    fused_shared_prediction_calls: u64,
    fused_half_weight_prediction_calls: u64,
    last_fused_prediction: bool,
    last_fused_shared_prediction: bool,
    last_fused_half_weight_prediction: bool,
    resident_process_calls: u64,
    resident_process_batches: u64,
    resident_process_host_upload_bytes: u64,
    resident_process_gather_bytes: u64,
    resident_process_scatter_bytes: u64,
    resident_process_sync_calls: u64,
    resident_process_sync_bytes: u64,
    resident_process_sync_ns: u128,
    resident_process_high_water_bytes: u64,
    last_resident_process: bool,
    last_resident_process_host_upload_bytes: u64,
    last_resident_process_gather_bytes: u64,
    last_resident_process_scatter_bytes: u64,
    last_resident_process_sync_bytes: u64,
    last_resident_process_sync_ns: u128,
    associative_scan_calls: u64,
    associative_scan_batches: u64,
    last_associative_scan: bool,
    last_scan_chunk_reviews: usize,
    last_max_scan_transforms: usize,
}

/// Bounded device-resident recurrent state used only by observational binary-model
/// prediction. Canonical state remains in `NativeRnn`; this arena is a typed,
/// generation-checked mirror that can always be discarded and reconstructed.
/// Slot zero is the shared all-zero cold-start state and is never associated
/// with a caller identity.
struct PredictionStateArena {
    layers: usize,
    precision: PredictionStatePrecision,
    direct_pack: bool,
    generation: u64,
    slot_by_key: HashMap<EntityKey, u32>,
    free_slots: Vec<u32>,
    next_slot: usize,
    capacity: usize,
    buffer: wgpu::Buffer,
}

#[derive(Default)]
struct PredictionStateCacheCall {
    buffers: Vec<wgpu::Buffer>,
    upload_bytes: u64,
    hits: u64,
    misses: u64,
    resident_bytes: u64,
}

struct ReservedPredictionExecution {
    topologies: Vec<ModuleTopology>,
    state_slots: Option<Arc<[u32]>>,
    cache: PredictionStateCacheCall,
}

struct PredictionMembershipReservation {
    complete: bool,
    execution: Option<ReservedPredictionExecution>,
}

#[derive(Clone)]
struct PredictionSlotCache {
    identities: Vec<BinaryResolvedIds>,
    state_slots: Arc<[u32]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PredictionRowDelta {
    RemoveAndAppend { removed_index: usize },
    ReplaceAt { index: usize },
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct ArenaTransfer {
    arena_entity: u32,
    plan_entity: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct ArenaTransferParams {
    state_stride: u32,
    transfer_count: u32,
    module_index: u32,
    half_storage: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ProcessArenaLocation {
    shard: usize,
    entity: u32,
}

struct ProcessStateShard {
    keys: Vec<EntityKey>,
    buffer: Option<wgpu::Buffer>,
    capacity_entities: usize,
}

struct ProcessArenaShardPlan {
    shard: usize,
    gather_count: usize,
    transfers: Vec<ArenaTransfer>,
    required_entities: usize,
}

struct ProcessArenaPlan {
    host_transfers: Vec<ArenaTransfer>,
    host_values: Vec<f32>,
    shards: Vec<ProcessArenaShardPlan>,
    new_keys: Vec<(EntityKey, ProcessArenaLocation)>,
}

struct ProcessStateArena {
    half_storage: bool,
    layers: usize,
    state_stride: usize,
    max_entities_per_shard: usize,
    shards: Vec<ProcessStateShard>,
    location_by_key: HashMap<EntityKey, ProcessArenaLocation>,
}

struct ProcessArenaGpuPlan {
    plan: ProcessArenaPlan,
    host_buffer: Option<wgpu::Buffer>,
    host_transfer_buffer: Option<wgpu::Buffer>,
    shards: Vec<ProcessArenaShardGpuPlan>,
}

struct ProcessArenaShardGpuPlan {
    state_buffer: wgpu::Buffer,
    transfer_buffer: wgpu::Buffer,
    gather_count: usize,
    transfer_count: usize,
}

struct ProcessStateBatchPlan {
    modules: Vec<ProcessArenaGpuPlan>,
    host_upload_bytes: u64,
    gather_bytes: u64,
    scatter_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct ScanRowMeta {
    previous_process_row: u32,
    entity: u32,
    flags: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct ScanTransformMeta {
    start_row: u32,
    review_count: u32,
    entity: u32,
    local_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct ScanFinalChunkMeta {
    start_row: u32,
    review_count: u32,
    entity: u32,
    prefix_transform: u32,
    flags: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct ScanDispatchParams {
    row_count: u32,
    layer_index: u32,
    local_layer: u32,
    layers: u32,
    scan_offset: u32,
    scan_source_b: u32,
    transform_count: u32,
    final_chunk_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct ScanTopologyParams {
    row_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct ScanModulePlan {
    sequence_to_original: Vec<u32>,
    row_metadata: Vec<ScanRowMeta>,
    transform_metadata: Vec<ScanTransformMeta>,
    final_chunk_metadata: Vec<ScanFinalChunkMeta>,
    max_transform_run: usize,
    preserve_initial_successor: bool,
}

fn configured_scan_chunk_reviews() -> Result<usize> {
    #[cfg(test)]
    if let Some(value) = TEST_SCAN_CHUNK_REVIEWS.with(std::cell::Cell::get) {
        return Ok(value);
    }
    scan_chunk_reviews()
}

fn scan_chunk_reviews_for_batch(
    configured: usize,
    model_rows: usize,
    compose_prefixes: bool,
) -> usize {
    if compose_prefixes {
        configured
    } else {
        // V5o's optional-query planner counts up to two model rows per
        // configured review. Cover every entity's complete transaction so
        // recurrent state is advanced directly, without an FP32 affine
        // prefix product. Those products drift on long-lived user streams.
        configured.max(model_rows.div_ceil(2))
    }
}

fn configured_process_state_shard_bytes(advertised_bytes: usize) -> Result<usize> {
    #[cfg(test)]
    if let Some(value) = TEST_PROCESS_STATE_SHARD_LIMIT_BYTES.with(std::cell::Cell::get) {
        return Ok(value.min(advertised_bytes));
    }
    match std::env::var(PROCESS_STATE_SHARD_LIMIT_ENV_VAR) {
        Ok(value) => {
            let parsed = value.parse::<usize>().with_context(|| {
                format!("invalid {PROCESS_STATE_SHARD_LIMIT_ENV_VAR}={value:?}")
            })?;
            ensure!(
                parsed > 0,
                "{PROCESS_STATE_SHARD_LIMIT_ENV_VAR} must be positive"
            );
            Ok(parsed.min(advertised_bytes))
        }
        Err(std::env::VarError::NotPresent) => Ok(advertised_bytes),
        Err(error) => Err(error).context(format!(
            "could not read {PROCESS_STATE_SHARD_LIMIT_ENV_VAR}"
        )),
    }
}

fn gpu_env_flag(name: &str, default: bool) -> Result<bool> {
    match std::env::var(name) {
        Ok(value) => match value.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Ok(true),
            "0" | "false" | "no" | "off" => Ok(false),
            _ => bail!("invalid {name}={value:?}; expected 0/1, false/true, no/yes, or off/on"),
        },
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error).context(format!("could not read {name}")),
    }
}

fn supports_fused_prediction(limits: &wgpu::Limits) -> bool {
    limits.max_storage_buffers_per_shader_stage >= FUSED_PREDICTION_STORAGE_BUFFERS
        && limits.max_compute_workgroup_storage_size >= FUSED_PREDICTION_WORKGROUP_STORAGE_BYTES
        && limits.max_compute_invocations_per_workgroup >= 128
        && limits.max_compute_workgroup_size_x >= 128
}

fn supports_fused_shared_prediction(limits: &wgpu::Limits) -> bool {
    limits.max_storage_buffers_per_shader_stage >= FUSED_PREDICTION_STORAGE_BUFFERS
        && limits.max_compute_workgroup_storage_size
            >= FUSED_SHARED_PREDICTION_WORKGROUP_STORAGE_BYTES
        && limits.max_compute_invocations_per_workgroup >= 128
        && limits.max_compute_workgroup_size_x >= 128
}

fn supports_fused_compact_weight_prediction(limits: &wgpu::Limits) -> bool {
    supports_fused_prediction(limits)
        && limits.max_storage_buffers_per_shader_stage
            >= FUSED_COMPACT_WEIGHT_PREDICTION_STORAGE_BUFFERS
}

struct BinaryCompiledPipelines {
    feature: wgpu::ComputePipeline,
    module: wgpu::ComputePipeline,
    head: wgpu::ComputePipeline,
    fused: Option<wgpu::ComputePipeline>,
    fused_unavailable_reason: Option<String>,
    fused_shared: Option<wgpu::ComputePipeline>,
    fused_shared_unavailable_reason: Option<String>,
    fused_half_weights: Option<wgpu::ComputePipeline>,
    fused_half_weights_unavailable_reason: Option<String>,
    fused_shared_half_weights: Option<wgpu::ComputePipeline>,
    fused_shared_half_weights_unavailable_reason: Option<String>,
}

fn compile_binary_pipelines(
    context: &GpuContext,
    packed: &PackedBinaryModel,
    precision: PredictionStatePrecision,
    weight_policy: PredictionWeightPrecisionPolicy,
    state_precision: StatePrecision,
) -> Result<BinaryCompiledPipelines> {
    let mut shader_source = packed.shader_source(precision, false, false)?;
    ensure!(
        shader_source
            .matches("const ROUND_CARD_NOTE_STATE: bool = false;")
            .count()
            == 1,
        "binary-model processing storage-precision specialization changed"
    );
    if state_precision == StatePrecision::Fp16 {
        shader_source = shader_source.replace(
            "const ROUND_CARD_NOTE_STATE: bool = false;",
            "const ROUND_CARD_NOTE_STATE: bool = true;",
        );
    }
    let error_scope = context
        .device
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = context
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rwkv-srs binary-model GPU"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(shader_source)),
        });
    let feature = create_pipeline(context, &shader, "project_features")?;
    let module = create_pipeline(context, &shader, "run_module_layer")?;
    let head = create_pipeline(context, &shader, "probability_head")?;
    if let Some(error) = pollster::block_on(error_scope.pop()) {
        bail!(
            "could not compile binary-model {} GPU shaders: {error}",
            precision.name()
        );
    }

    let (fused, fused_unavailable_reason) = if supports_fused_prediction(&context.limits) {
        let error_scope = context
            .device
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = create_pipeline(context, &shader, "predict_observational")?;
        match pollster::block_on(error_scope.pop()) {
            Some(error) => (
                None,
                Some(format!(
                    "binary-model {} fused observational prediction shader could not compile: {error}",
                    precision.name()
                )),
            ),
            None => (Some(pipeline), None),
        }
    } else {
        (
            None,
            Some(format!(
                "adapter exposes {} storage buffers and {} bytes of workgroup storage; \
                 fused binary-model prediction requires at least \
                 {FUSED_PREDICTION_STORAGE_BUFFERS} and \
                 {FUSED_PREDICTION_WORKGROUP_STORAGE_BYTES}",
                context.limits.max_storage_buffers_per_shader_stage,
                context.limits.max_compute_workgroup_storage_size,
            )),
        )
    };
    let (fused_shared, fused_shared_unavailable_reason) = if !packed.v5o_shared_prediction
        || context.info.vendor != AMD_VENDOR_ID
        || !packed.private_prediction_carry
        || !packed.reuse_feature_scratch
    {
        (
            None,
            Some("V5o shared rows disabled, adapter not qualified, or incompatible scratch/carry layout".into()),
        )
    } else if supports_fused_shared_prediction(&context.limits) {
        let shared_source = packed.shader_source(precision, false, true)?;
        let error_scope = context
            .device
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let shared_shader = context
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rwkv-srs binary-model shared-row GPU prediction"),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(shared_source)),
            });
        let pipeline = create_pipeline(context, &shared_shader, "predict_shared_rows")?;
        match pollster::block_on(error_scope.pop()) {
            Some(error) => (
                None,
                Some(format!(
                    "binary-model {} shared-row prediction shader could not compile: {error}",
                    precision.name()
                )),
            ),
            None => (Some(pipeline), None),
        }
    } else {
        let reason = format!(
            "adapter exposes {} bytes of workgroup storage; shared-row binary-model prediction requires at least {FUSED_SHARED_PREDICTION_WORKGROUP_STORAGE_BYTES}",
            context.limits.max_compute_workgroup_storage_size,
        );
        (None, Some(reason))
    };

    let (fused_half_weights, fused_half_weights_unavailable_reason) = if !weight_policy.allows_f16()
    {
        (
            None,
            Some("compact prediction weights were explicitly disabled".to_string()),
        )
    } else if !context.shader_f16 {
        (
            None,
            Some("adapter device does not expose executable shader-f16".to_string()),
        )
    } else if !supports_fused_compact_weight_prediction(&context.limits) {
        (
            None,
            Some(format!(
                "adapter exposes {} storage buffers; compact-weight binary-model prediction requires at least {FUSED_COMPACT_WEIGHT_PREDICTION_STORAGE_BUFFERS}",
                context.limits.max_storage_buffers_per_shader_stage,
            )),
        )
    } else {
        let source = packed.shader_source(precision, true, false)?;
        let error_scope = context
            .device
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = context
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rwkv-srs binary-model compact-weight GPU prediction"),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(source)),
            });
        let pipeline = create_pipeline(context, &shader, "predict_observational")?;
        match pollster::block_on(error_scope.pop()) {
            Some(error) => (
                None,
                Some(format!(
                    "binary-model compact-weight fused prediction shader could not compile: {error}"
                )),
            ),
            None => (Some(pipeline), None),
        }
    };
    if weight_policy == PredictionWeightPrecisionPolicy::F16 && fused_half_weights.is_none() {
        bail!(
            "forced FP16 prediction matrices are unavailable: {}",
            fused_half_weights_unavailable_reason
                .as_deref()
                .unwrap_or("unknown compact-weight pipeline error")
        );
    }

    let (fused_shared_half_weights, fused_shared_half_weights_unavailable_reason) =
        if fused_half_weights.is_none() {
            (None, fused_half_weights_unavailable_reason.clone())
        } else if !packed.v5o_shared_prediction
            || context.info.vendor != AMD_VENDOR_ID
            || !packed.private_prediction_carry
            || !packed.reuse_feature_scratch
        {
            (
                None,
                Some("V5o compact shared rows disabled, adapter not qualified, or incompatible scratch/carry layout".into()),
            )
        } else if !supports_fused_shared_prediction(&context.limits) {
            (
                None,
                Some(format!(
                    "adapter exposes {} bytes of workgroup storage; shared-row binary-model prediction requires at least {FUSED_SHARED_PREDICTION_WORKGROUP_STORAGE_BYTES}",
                    context.limits.max_compute_workgroup_storage_size,
                )),
            )
        } else {
            let source = packed.shader_source(precision, true, true)?;
            let error_scope = context
                .device
                .push_error_scope(wgpu::ErrorFilter::Validation);
            let shader = context
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("rwkv-srs binary-model compact-weight shared-row GPU prediction"),
                    source: wgpu::ShaderSource::Wgsl(Cow::Owned(source)),
                });
            let pipeline = create_pipeline(context, &shader, "predict_shared_rows")?;
            match pollster::block_on(error_scope.pop()) {
                Some(error) => (
                    None,
                    Some(format!(
                        "binary-model compact-weight shared-row prediction shader could not compile: {error}"
                    )),
                ),
                None => (Some(pipeline), None),
            }
        };

    Ok(BinaryCompiledPipelines {
        feature,
        module,
        head,
        fused,
        fused_unavailable_reason,
        fused_shared,
        fused_shared_unavailable_reason,
        fused_half_weights,
        fused_half_weights_unavailable_reason,
        fused_shared_half_weights,
        fused_shared_half_weights_unavailable_reason,
    })
}

fn compile_binary_pipelines_with_precision_fallback(
    context: &GpuContext,
    packed: &PackedBinaryModel,
    policy: PredictionStatePrecisionPolicy,
    weight_policy: PredictionWeightPrecisionPolicy,
    state_precision: StatePrecision,
) -> Result<(
    BinaryCompiledPipelines,
    PredictionStatePrecision,
    Option<String>,
)> {
    let attempts = policy.attempts(context.shader_f16)?;
    let mut failures = Vec::new();
    for precision in attempts {
        if precision == PredictionStatePrecision::F16 {
            if let Err(error) = context.fp16_probe() {
                failures.push(format!("FP16 compute probe failed: {error:#}"));
                continue;
            }
        }
        match compile_binary_pipelines(context, packed, precision, weight_policy, state_precision) {
            Ok(pipelines) if pipelines.fused.is_some() => {
                let fallback_reason = (!failures.is_empty()).then(|| failures.join("; "));
                return Ok((pipelines, precision, fallback_reason));
            }
            Ok(pipelines) if precision == PredictionStatePrecision::F32 => {
                let fallback_reason = (!failures.is_empty()).then(|| failures.join("; "));
                return Ok((pipelines, precision, fallback_reason));
            }
            Ok(pipelines) => {
                failures.push(
                    pipelines
                        .fused_unavailable_reason
                        .clone()
                        .unwrap_or_else(|| {
                            "FP16 fused prediction pipeline is unavailable".to_string()
                        }),
                );
            }
            Err(error) => failures.push(format!(
                "binary-model {} pipeline initialization failed: {error:#}",
                precision.name()
            )),
        }
    }
    bail!(
        "could not initialize binary-model GPU pipelines for precision policy {}: {}",
        policy.name(),
        failures.join("; ")
    )
}

pub(super) struct BinaryGpuExecutor {
    state_precision: StatePrecision,
    architecture: BinaryGpuArchitecture,
    v5o_shared_prediction: bool,
    private_prediction_carry: bool,
    reuse_feature_scratch: bool,
    precise_process_decay: bool,
    variable_row_scan: bool,
    compose_scan_prefixes: bool,
    stage_profiling_requested: bool,
    context: GpuContext,
    feature_pipeline: wgpu::ComputePipeline,
    module_pipeline: wgpu::ComputePipeline,
    head_pipeline: wgpu::ComputePipeline,
    gather_arena_pipeline: wgpu::ComputePipeline,
    scatter_arena_pipeline: wgpu::ComputePipeline,
    validate_state_pipeline: wgpu::ComputePipeline,
    associative_scan: Option<AssociativeScanPipelines>,
    associative_scan_unavailable_reason: Option<String>,
    fused_prediction_pipeline: Option<wgpu::ComputePipeline>,
    fused_prediction_unavailable_reason: Option<String>,
    fused_shared_prediction_pipeline: Option<wgpu::ComputePipeline>,
    fused_shared_prediction_unavailable_reason: Option<String>,
    fused_half_weight_prediction_pipeline: Option<wgpu::ComputePipeline>,
    fused_half_weight_prediction_unavailable_reason: Option<String>,
    fused_shared_half_weight_prediction_pipeline: Option<wgpu::ComputePipeline>,
    fused_shared_half_weight_prediction_unavailable_reason: Option<String>,
    half_math_prediction_pipeline: Option<wgpu::ComputePipeline>,
    half_math_prediction: Option<super::gpu::GpuPrecision>,
    half_prediction_features: bool,
    prediction_math_fallback_reason: Option<String>,
    weight_buffer: wgpu::Buffer,
    half_weight_buffer: Option<wgpu::Buffer>,
    metadata_buffer: wgpu::Buffer,
    layer_counts: [usize; 5],
    layer_offsets: [usize; 5],
    weight_bytes: u64,
    half_weight_bytes: u64,
    prediction_state_limit_bytes: Option<u64>,
    allow_prediction_state_streaming: bool,
    prediction_state_precision_policy: PredictionStatePrecisionPolicy,
    prediction_state_precision: PredictionStatePrecision,
    direct_prediction_state_pack: bool,
    prediction_state_precision_fallback_reason: Option<String>,
    prediction_weight_precision_policy: PredictionWeightPrecisionPolicy,
    prediction_state_arenas: [Option<PredictionStateArena>; 5],
    prediction_slot_cache: Option<PredictionSlotCache>,
    process_state_arenas: [Option<ProcessStateArena>; 5],
    process_state_poisoned: bool,
    profile: BinaryGpuProfile,
}

impl BinaryGpuExecutor {
    fn from_packed(
        packed: PackedBinaryModel,
        prediction_state_precision_policy: PredictionStatePrecisionPolicy,
        prediction_weight_precision_policy: PredictionWeightPrecisionPolicy,
        prediction_state_limit_bytes: Option<u64>,
        allow_prediction_state_streaming: bool,
        state_precision: StatePrecision,
        requested_math: Option<super::gpu::PredictionMath>,
    ) -> Result<Self> {
        let start = Instant::now();
        let direct_prediction_state_pack =
            gpu_env_flag("RWKV_SRS_V5O_GPU_DIRECT_STATE_PACK", true)?;
        let requested_half_features = gpu_env_flag("RWKV_SRS_V5O_GPU_HALF_FEATURES", true)?;
        // Explicit per-runtime choices take precedence over diagnostic flags.
        let half_math_experiment = if requested_math.is_some() {
            None
        } else {
            match std::env::var("RWKV_SRS_V5O_GPU_PREDICTION_MATH") {
                Err(std::env::VarError::NotPresent) => None,
                Ok(value) if value == "fp32" => None,
                Ok(value) if value == "fp16" => Some(super::gpu::GpuPrecision::FullF16Readout4),
                Ok(value) if value == "fp16-wide8" => {
                    Some(super::gpu::GpuPrecision::FullF16WidePartials8)
                }
                Ok(value) => bail!("invalid V5o GPU prediction math experiment: {value:?}"),
                Err(error) => return Err(error).context("could not read V5o GPU prediction math"),
            }
        };
        let allow_f16 = prediction_state_precision_policy != PredictionStatePrecisionPolicy::F32
            || prediction_weight_precision_policy.allows_f16()
            || half_math_experiment.is_some()
            || requested_math == Some(super::gpu::PredictionMath::Fp16);
        let context = match packed.architecture {
            BinaryGpuArchitecture::V5o => GpuContext::new_v5o(
                allow_f16,
                packed.private_prediction_carry,
                packed.reuse_feature_scratch,
            )?,
        };
        let (pipelines, prediction_state_precision, prediction_state_precision_fallback_reason) =
            compile_binary_pipelines_with_precision_fallback(
                &context,
                &packed,
                prediction_state_precision_policy,
                prediction_weight_precision_policy,
                state_precision,
            )?;
        let cooperative = super::gpu::cooperative_heads_supported(
            context.subgroup_operations,
            context.info.subgroup_min_size,
            context.info.subgroup_max_size,
        );
        // Probe once during initialization, never during prediction. A failed
        // probe disables half math even if shader compilation alone succeeds.
        let half_probe = (half_math_experiment.is_some()
            || requested_math == Some(super::gpu::PredictionMath::Fp16))
        .then(|| context.fp16_probe());
        let (half_math_prediction, half_math_prediction_pipeline, prediction_math_fallback_reason) =
            prediction_half::select_pipeline(
                requested_math,
                half_math_experiment,
                cooperative,
                |math| {
                    if let Some(Err(error)) = &half_probe {
                        bail!("V5o FP16 execution probe failed: {error:#}");
                    }
                    prediction_half::compile(
                        &context,
                        &packed,
                        prediction_state_precision,
                        math,
                        requested_half_features,
                    )
                },
            )?;
        // FP32 fallback and every processing pipeline retain FP32 feature input.
        let half_prediction_features =
            requested_half_features && half_math_prediction_pipeline.is_some();
        let BinaryCompiledPipelines {
            feature: feature_pipeline,
            module: module_pipeline,
            head: head_pipeline,
            fused: fused_prediction_pipeline,
            fused_unavailable_reason: fused_prediction_unavailable_reason,
            fused_shared: fused_shared_prediction_pipeline,
            fused_shared_unavailable_reason: fused_shared_prediction_unavailable_reason,
            fused_half_weights: fused_half_weight_prediction_pipeline,
            fused_half_weights_unavailable_reason: fused_half_weight_prediction_unavailable_reason,
            fused_shared_half_weights: fused_shared_half_weight_prediction_pipeline,
            fused_shared_half_weights_unavailable_reason:
                fused_shared_half_weight_prediction_unavailable_reason,
        } = pipelines;
        let error_scope = context
            .device
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let arena_shader = context
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rwkv-srs binary-model resident process-state transfer"),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(
                    super::gpu_process_scan::fp16_storage_shader(
                        include_str!("binary_gpu_state_arena.wgsl").to_owned(),
                    ),
                )),
            });
        let gather_arena_pipeline = create_pipeline(&context, &arena_shader, "gather_arena_state")?;
        let scatter_arena_pipeline =
            create_pipeline(&context, &arena_shader, "scatter_arena_state")?;
        let validate_state_pipeline =
            create_pipeline(&context, &arena_shader, "validate_recurrent_state")?;
        if let Some(error) = pollster::block_on(error_scope.pop()) {
            bail!("could not compile binary-model resident process-state shaders: {error}");
        }
        let variable_row_scan = gpu_env_flag("RWKV_SRS_V5O_GPU_ASSOCIATIVE_SCAN", true)?;
        // Repeated FP32 prefix products drift on long-lived V5o user streams.
        // Keep each entity's recurrence in one final chunk per transaction.
        let compose_scan_prefixes = false;
        let scan_pipelines = if variable_row_scan {
            AssociativeScanPipelines::new_variable_rows(
                &context,
                packed.precise_process_decay,
                gpu_env_flag("RWKV_SRS_V5O_GPU_INDEPENDENT_REPLAY_HEADS", true)?,
                state_precision,
            )
        } else {
            AssociativeScanPipelines::new(&context)
        };
        let (associative_scan, associative_scan_unavailable_reason) = match scan_pipelines {
            Ok(pipelines) => (Some(pipelines), None),
            Err(error) => (None, Some(format!("{error:#}"))),
        };
        let weight_bytes = (packed.values.len() * std::mem::size_of::<f32>()) as u64;
        ensure!(
            weight_bytes <= context.limits.max_storage_buffer_binding_size,
            "binary-model model weights exceed this GPU's storage binding limit"
        );
        let weight_buffer = context.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rwkv-srs binary-model FP32 weights"),
            contents: bytemuck::cast_slice(&packed.values),
            usage: wgpu::BufferUsages::STORAGE,
        })?;
        let half_weight_bytes = if fused_half_weight_prediction_pipeline.is_some()
            || half_math_prediction_pipeline.is_some()
        {
            (packed.half_values.len() * std::mem::size_of::<f16>()) as u64
        } else {
            0
        };
        let half_weight_buffer = if half_weight_bytes == 0 {
            None
        } else {
            checked_storage_binding_size(
                &context,
                half_weight_bytes,
                "binary-model compact prediction weights",
            )?;
            Some(
                context.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rwkv-srs binary-model compact prediction weights"),
                    contents: bytemuck::cast_slice(&packed.half_values),
                    usage: wgpu::BufferUsages::STORAGE,
                })?,
            )
        };
        let metadata = packed.layer_metadata();
        let mut metadata_bytes = bytemuck::cast_slice(&metadata).to_vec();
        metadata_bytes.extend_from_slice(bytemuck::cast_slice(&packed.normalization_values));
        checked_storage_binding_size(
            &context,
            metadata_bytes.len() as u64,
            "binary-model model metadata",
        )?;
        let metadata_buffer = context.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rwkv-srs binary-model layer metadata"),
            contents: &metadata_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        })?;
        let layer_counts: [usize; 5] = packed
            .layers
            .iter()
            .map(Vec::len)
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| anyhow!("binary-model GPU expected five module layer counts"))?;
        let mut next = 0usize;
        let layer_offsets = std::array::from_fn(|module| {
            let value = next;
            next += layer_counts[module];
            value
        });
        let mut profile = BinaryGpuProfile::default();
        profile.initialization_ns = start.elapsed().as_nanos();
        let stage_profiling_requested = gpu_env_flag("RWKV_SRS_GPU_STAGE_PROFILE", false)?;
        if stage_profiling_requested && context.timestamp_queries {
            profile.shader_stages = Some(Box::default());
        }
        Ok(Self {
            architecture: packed.architecture,
            state_precision,
            v5o_shared_prediction: packed.v5o_shared_prediction,
            private_prediction_carry: packed.private_prediction_carry,
            reuse_feature_scratch: packed.reuse_feature_scratch,
            precise_process_decay: packed.precise_process_decay,
            variable_row_scan,
            compose_scan_prefixes,
            stage_profiling_requested,
            context,
            feature_pipeline,
            module_pipeline,
            head_pipeline,
            gather_arena_pipeline,
            scatter_arena_pipeline,
            validate_state_pipeline,
            associative_scan,
            associative_scan_unavailable_reason,
            fused_prediction_pipeline,
            fused_prediction_unavailable_reason,
            fused_shared_prediction_pipeline,
            fused_shared_prediction_unavailable_reason,
            fused_half_weight_prediction_pipeline,
            fused_half_weight_prediction_unavailable_reason,
            fused_shared_half_weight_prediction_pipeline,
            fused_shared_half_weight_prediction_unavailable_reason,
            half_math_prediction_pipeline,
            half_math_prediction,
            half_prediction_features,
            prediction_math_fallback_reason,
            weight_buffer,
            half_weight_buffer,
            metadata_buffer,
            layer_counts,
            layer_offsets,
            weight_bytes,
            half_weight_bytes,
            prediction_state_limit_bytes,
            allow_prediction_state_streaming,
            prediction_state_precision_policy,
            prediction_state_precision,
            direct_prediction_state_pack,
            prediction_state_precision_fallback_reason,
            prediction_weight_precision_policy,
            prediction_state_arenas: std::array::from_fn(|_| None),
            prediction_slot_cache: None,
            process_state_arenas: std::array::from_fn(|_| None),
            process_state_poisoned: false,
            profile,
        })
    }

    pub(super) fn profile_pydict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("model_version", self.architecture.name())?;
        dict.set_item("direct_state_packing", self.direct_prediction_state_pack)?;
        dict.set_item("precision", "fp32")?;
        dict.set_item("adapter", &self.context.info.name)?;
        dict.set_item("backend", format!("{:?}", self.context.info.backend))?;
        dict.set_item("shader_f16", self.context.shader_f16)?;
        dict.set_item("timestamp_queries", self.context.timestamp_queries)?;
        dict.set_item(
            "shader_stage_profiling_requested",
            self.stage_profiling_requested,
        )?;
        dict.set_item(
            "shader_stage_profile",
            self.profile
                .shader_stages
                .as_ref()
                .map(|profile| profile.pydict(py))
                .transpose()?,
        )?;
        dict.set_item("subgroup_operations", self.context.subgroup_operations)?;
        dict.set_item("initialization_ns", self.profile.initialization_ns)?;
        dict.set_item("weight_bytes", self.weight_bytes)?;
        dict.set_item("prediction_compact_matrix_bytes", self.half_weight_bytes)?;
        dict.set_item("portable_batch_rows", BINARY_GPU_PORTABLE_BATCH_ROWS)?;
        dict.set_item(
            "maximum_prediction_dispatch_rows",
            self.maximum_prediction_dispatch_rows(),
        )?;
        // Compatibility alias retained for callers of the experimental
        // profile surface. Dispatch sizing is now capability-driven rather
        // than qualified by vendor.
        dict.set_item(
            "qualified_prediction_batch_rows",
            self.maximum_prediction_dispatch_rows(),
        )?;
        dict.set_item("feature_retry_count", self.context.feature_retry_count)?;
        dict.set_item(
            "feature_fallback_reason",
            self.context.feature_fallback_reason.as_deref(),
        )?;
        dict.set_item(
            "fused_prediction_available",
            self.fused_prediction_pipeline.is_some(),
        )?;
        dict.set_item(
            "fused_prediction_unavailable_reason",
            self.fused_prediction_unavailable_reason.as_deref(),
        )?;
        dict.set_item(
            "fused_prediction_storage_buffers",
            FUSED_PREDICTION_STORAGE_BUFFERS,
        )?;
        dict.set_item(
            "fused_prediction_workgroup_storage_bytes",
            FUSED_PREDICTION_WORKGROUP_STORAGE_BYTES,
        )?;
        dict.set_item(
            "fused_shared_prediction_available",
            self.fused_shared_prediction_pipeline.is_some(),
        )?;
        dict.set_item(
            "v5o_shared_prediction_requested",
            self.v5o_shared_prediction,
        )?;
        dict.set_item(
            "prediction_arithmetic_precision",
            if self.half_math_prediction.is_some() {
                "f16"
            } else {
                "f32"
            },
        )?;
        dict.set_item(
            "prediction_math",
            if self.half_math_prediction.is_some() {
                "fp16"
            } else {
                "fp32"
            },
        )?;
        dict.set_item(
            "prediction_math_kernel",
            self.half_math_prediction
                .map(super::gpu::GpuPrecision::name),
        )?;
        dict.set_item(
            "prediction_feature_precision",
            if self.half_prediction_features {
                "fp16"
            } else {
                "fp32"
            },
        )?;
        dict.set_item(
            "prediction_math_fallback_reason",
            self.prediction_math_fallback_reason.as_deref(),
        )?;
        dict.set_item(
            "fused_shared_prediction_unavailable_reason",
            self.fused_shared_prediction_unavailable_reason.as_deref(),
        )?;
        dict.set_item(
            "fused_shared_prediction_workgroup_storage_bytes",
            FUSED_SHARED_PREDICTION_WORKGROUP_STORAGE_BYTES,
        )?;
        dict.set_item(
            "fused_compact_matrix_prediction_available",
            self.fused_half_weight_prediction_pipeline.is_some(),
        )?;
        dict.set_item(
            "fused_compact_matrix_prediction_unavailable_reason",
            self.fused_half_weight_prediction_unavailable_reason
                .as_deref(),
        )?;
        dict.set_item(
            "fused_shared_compact_matrix_prediction_available",
            self.fused_shared_half_weight_prediction_pipeline.is_some(),
        )?;
        dict.set_item(
            "fused_shared_compact_matrix_prediction_unavailable_reason",
            self.fused_shared_half_weight_prediction_unavailable_reason
                .as_deref(),
        )?;
        dict.set_item(
            "fused_compact_matrix_prediction_storage_buffers",
            FUSED_COMPACT_WEIGHT_PREDICTION_STORAGE_BUFFERS,
        )?;
        dict.set_item(
            "prediction_state_limit_bytes",
            self.prediction_state_limit_bytes,
        )?;
        dict.set_item(
            "prediction_state_overflow_policy",
            if self.allow_prediction_state_streaming {
                "stream"
            } else {
                "error"
            },
        )?;
        dict.set_item(
            "prediction_state_precision_policy",
            self.prediction_state_precision_policy.name(),
        )?;
        dict.set_item(
            "prediction_state_precision",
            self.prediction_state_precision.name(),
        )?;
        dict.set_item(
            "prediction_state_precision_fallback_reason",
            self.prediction_state_precision_fallback_reason.as_deref(),
        )?;
        dict.set_item(
            "prediction_matrix_precision_policy",
            self.prediction_weight_precision_policy.name(),
        )?;
        dict.set_item(
            "prediction_matrix_precision",
            if self.uses_half_prediction_weights() {
                "f16"
            } else {
                "f32"
            },
        )?;
        dict.set_item("resident_process_state_enabled", true)?;
        dict.set_item(
            "associative_scan_enabled",
            self.scan_enabled().map_err(super::py_value_error)?,
        )?;
        dict.set_item("associative_scan_min_model_rows", {
            V5O_SCAN_MIN_MODEL_ROWS
        })?;
        dict.set_item(
            "associative_scan_available",
            self.associative_scan.is_some(),
        )?;
        dict.set_item(
            "associative_scan_unavailable_reason",
            self.associative_scan_unavailable_reason.as_deref(),
        )?;
        dict.set_item(
            "associative_scan_transform_workgroup_size",
            self.associative_scan
                .as_ref()
                .map(|pipelines| pipelines.transform_workgroup_size),
        )?;
        dict.set_item(
            "associative_scan_precise_decay",
            self.associative_scan
                .as_ref()
                .map(|pipelines| pipelines.precise_decay),
        )?;
        dict.set_item("process_precise_decay", self.precise_process_decay)?;
        dict.set_item(
            "associative_scan_independent_replay_heads",
            self.associative_scan
                .as_ref()
                .map(|pipelines| pipelines.independent_replay_heads),
        )?;
        dict.set_item(
            "associative_scan_cross_chunk_composition",
            self.compose_scan_prefixes,
        )?;
        dict.set_item("calls", self.profile.calls)?;
        dict.set_item("prediction_calls", self.profile.prediction_calls)?;
        dict.set_item("process_calls", self.profile.process_calls)?;
        dict.set_item("state_only_calls", self.profile.state_only_calls)?;
        dict.set_item("rows", self.profile.rows)?;
        dict.set_item("model_rows", self.profile.model_rows)?;
        dict.set_item("max_dispatch_rows", self.profile.max_dispatch_rows)?;
        dict.set_item("feature_upload_bytes", self.profile.feature_upload_bytes)?;
        dict.set_item("state_upload_bytes", self.profile.state_upload_bytes)?;
        dict.set_item("state_readback_bytes", self.profile.state_readback_bytes)?;
        dict.set_item("output_readback_bytes", self.profile.output_readback_bytes)?;
        dict.set_item(
            "peak_transaction_transfer_bytes",
            self.profile.peak_transaction_transfer_bytes,
        )?;
        dict.set_item(
            "feature_preparation_ns",
            self.profile.feature_preparation_ns,
        )?;
        dict.set_item(
            "topology_state_packing_ns",
            self.profile.topology_state_packing_ns,
        )?;
        dict.set_item(
            "prediction_state_cache_ns",
            self.profile.prediction_state_cache_ns,
        )?;
        dict.set_item(
            "prediction_state_reservation_ns",
            self.profile.prediction_state_reservation_ns,
        )?;
        dict.set_item("buffer_setup_ns", self.profile.buffer_setup_ns)?;
        dict.set_item("command_setup_ns", self.profile.command_setup_ns)?;
        dict.set_item("submit_wait_ns", self.profile.submit_wait_ns)?;
        dict.set_item("readback_decode_ns", self.profile.readback_decode_ns)?;
        dict.set_item("total_ns", self.profile.total_ns)?;
        dict.set_item("last_mode", self.profile.last_mode)?;
        dict.set_item("last_rows", self.profile.last_rows)?;
        dict.set_item("last_model_rows", self.profile.last_model_rows)?;
        dict.set_item(
            "last_feature_upload_bytes",
            self.profile.last_feature_upload_bytes,
        )?;
        dict.set_item(
            "last_state_upload_bytes",
            self.profile.last_state_upload_bytes,
        )?;
        dict.set_item(
            "last_state_readback_bytes",
            self.profile.last_state_readback_bytes,
        )?;
        dict.set_item(
            "last_output_readback_bytes",
            self.profile.last_output_readback_bytes,
        )?;
        dict.set_item(
            "last_feature_preparation_ns",
            self.profile.last_feature_preparation_ns,
        )?;
        dict.set_item(
            "last_topology_state_packing_ns",
            self.profile.last_topology_state_packing_ns,
        )?;
        dict.set_item(
            "last_prediction_state_cache_ns",
            self.profile.last_prediction_state_cache_ns,
        )?;
        dict.set_item(
            "last_prediction_state_reservation_ns",
            self.profile.last_prediction_state_reservation_ns,
        )?;
        dict.set_item(
            "last_prediction_state_reservation_upload_bytes",
            self.profile.last_prediction_state_reservation_upload_bytes,
        )?;
        dict.set_item("last_buffer_setup_ns", self.profile.last_buffer_setup_ns)?;
        dict.set_item("last_command_setup_ns", self.profile.last_command_setup_ns)?;
        dict.set_item("last_submit_wait_ns", self.profile.last_submit_wait_ns)?;
        dict.set_item(
            "last_readback_decode_ns",
            self.profile.last_readback_decode_ns,
        )?;
        dict.set_item("last_total_ns", self.profile.last_total_ns)?;
        dict.set_item(
            "prediction_state_cache_hits",
            self.profile.prediction_state_cache_hits,
        )?;
        dict.set_item(
            "prediction_state_cache_misses",
            self.profile.prediction_state_cache_misses,
        )?;
        dict.set_item(
            "prediction_state_cache_invalidations",
            self.profile.prediction_state_cache_invalidations,
        )?;
        dict.set_item(
            "prediction_state_bulk_invalidations",
            self.profile.prediction_state_bulk_invalidations,
        )?;
        dict.set_item(
            "prediction_state_membership_reservations",
            self.profile.prediction_state_membership_reservations,
        )?;
        dict.set_item(
            "prediction_state_streaming_calls",
            self.profile.prediction_state_streaming_calls,
        )?;
        dict.set_item(
            "last_prediction_state_streaming",
            self.profile.last_prediction_state_streaming,
        )?;
        dict.set_item(
            "last_prediction_state_streaming_reason",
            self.profile
                .last_prediction_state_streaming_reason
                .as_deref(),
        )?;
        dict.set_item(
            "prediction_slot_cache_hits",
            self.profile.prediction_slot_cache_hits,
        )?;
        dict.set_item(
            "prediction_slot_cache_incremental_hits",
            self.profile.prediction_slot_cache_incremental_hits,
        )?;
        dict.set_item(
            "last_prediction_slot_cache_hit",
            self.profile.last_prediction_slot_cache_hit,
        )?;
        dict.set_item(
            "last_prediction_slot_cache_incremental_hit",
            self.profile.last_prediction_slot_cache_incremental_hit,
        )?;
        dict.set_item(
            "prediction_state_patch_upload_bytes",
            self.profile.prediction_state_patch_upload_bytes,
        )?;
        dict.set_item(
            "prediction_state_patch_ns",
            self.profile.prediction_state_patch_ns,
        )?;
        dict.set_item(
            "last_prediction_state_cache_hits",
            self.profile.last_prediction_state_cache_hits,
        )?;
        dict.set_item(
            "last_prediction_state_cache_misses",
            self.profile.last_prediction_state_cache_misses,
        )?;
        dict.set_item(
            "last_prediction_state_resident_bytes",
            self.profile.last_prediction_state_resident_bytes,
        )?;
        dict.set_item(
            "prediction_state_resident_high_water_bytes",
            self.profile.prediction_state_resident_high_water_bytes,
        )?;
        dict.set_item(
            "prediction_state_allocation_high_water_bytes",
            self.profile.prediction_state_allocation_high_water_bytes,
        )?;
        dict.set_item(
            "last_prediction_state_allocation_high_water_bytes",
            self.profile
                .last_prediction_state_allocation_high_water_bytes,
        )?;
        dict.set_item(
            "last_prediction_state_patch_upload_bytes",
            self.profile.last_prediction_state_patch_upload_bytes,
        )?;
        dict.set_item(
            "last_prediction_state_patch_ns",
            self.profile.last_prediction_state_patch_ns,
        )?;
        dict.set_item(
            "fused_prediction_calls",
            self.profile.fused_prediction_calls,
        )?;
        dict.set_item(
            "fused_prediction_fallback_calls",
            self.profile.fused_prediction_fallback_calls,
        )?;
        dict.set_item(
            "fused_shared_prediction_calls",
            self.profile.fused_shared_prediction_calls,
        )?;
        dict.set_item(
            "fused_compact_matrix_prediction_calls",
            self.profile.fused_half_weight_prediction_calls,
        )?;
        dict.set_item("last_fused_prediction", self.profile.last_fused_prediction)?;
        dict.set_item(
            "last_fused_shared_prediction",
            self.profile.last_fused_shared_prediction,
        )?;
        dict.set_item(
            "last_fused_compact_matrix_prediction",
            self.profile.last_fused_half_weight_prediction,
        )?;
        dict.set_item(
            "resident_process_calls",
            self.profile.resident_process_calls,
        )?;
        dict.set_item(
            "resident_process_batches",
            self.profile.resident_process_batches,
        )?;
        dict.set_item(
            "resident_process_state_entities",
            self.process_state_arenas
                .iter()
                .flatten()
                .map(ProcessStateArena::len)
                .sum::<usize>(),
        )?;
        dict.set_item(
            "resident_process_state_shards",
            self.process_state_arenas
                .iter()
                .flatten()
                .map(ProcessStateArena::shard_count)
                .sum::<usize>(),
        )?;
        dict.set_item(
            "resident_process_state_bytes",
            self.process_state_arenas
                .iter()
                .flatten()
                .map(ProcessStateArena::allocated_bytes)
                .sum::<u64>(),
        )?;
        dict.set_item(
            "resident_process_host_upload_bytes",
            self.profile.resident_process_host_upload_bytes,
        )?;
        dict.set_item(
            "resident_process_gather_bytes",
            self.profile.resident_process_gather_bytes,
        )?;
        dict.set_item(
            "resident_process_scatter_bytes",
            self.profile.resident_process_scatter_bytes,
        )?;
        dict.set_item(
            "resident_process_sync_calls",
            self.profile.resident_process_sync_calls,
        )?;
        dict.set_item(
            "resident_process_sync_bytes",
            self.profile.resident_process_sync_bytes,
        )?;
        dict.set_item(
            "resident_process_sync_ns",
            self.profile.resident_process_sync_ns,
        )?;
        dict.set_item(
            "resident_process_high_water_bytes",
            self.profile.resident_process_high_water_bytes,
        )?;
        dict.set_item("last_resident_process", self.profile.last_resident_process)?;
        dict.set_item(
            "last_resident_process_host_upload_bytes",
            self.profile.last_resident_process_host_upload_bytes,
        )?;
        dict.set_item(
            "last_resident_process_gather_bytes",
            self.profile.last_resident_process_gather_bytes,
        )?;
        dict.set_item(
            "last_resident_process_scatter_bytes",
            self.profile.last_resident_process_scatter_bytes,
        )?;
        dict.set_item(
            "last_resident_process_sync_bytes",
            self.profile.last_resident_process_sync_bytes,
        )?;
        dict.set_item(
            "last_resident_process_sync_ns",
            self.profile.last_resident_process_sync_ns,
        )?;
        dict.set_item(
            "associative_scan_calls",
            self.profile.associative_scan_calls,
        )?;
        dict.set_item(
            "associative_scan_batches",
            self.profile.associative_scan_batches,
        )?;
        dict.set_item("last_associative_scan", self.profile.last_associative_scan)?;
        dict.set_item(
            "last_scan_chunk_reviews",
            self.profile.last_scan_chunk_reviews,
        )?;
        dict.set_item(
            "last_max_scan_transforms",
            self.profile.last_max_scan_transforms,
        )?;
        Ok(dict.unbind())
    }

    fn maximum_prediction_dispatch_rows(&self) -> usize {
        if self.has_fused_prediction_pipeline() {
            maximum_fused_dispatch_rows_for_width(
                &self.context.limits,
                self.architecture.feature_width(),
            )
            .max(BINARY_GPU_PORTABLE_BATCH_ROWS)
        } else {
            BINARY_GPU_PORTABLE_BATCH_ROWS
        }
    }

    fn uses_half_prediction_weights(&self) -> bool {
        (self.half_math_prediction_pipeline.is_some()
            || (self.prediction_weight_precision_policy.allows_f16()
                && self.fused_half_weight_prediction_pipeline.is_some()))
            && self.half_weight_buffer.is_some()
    }

    fn has_fused_prediction_pipeline(&self) -> bool {
        if self.half_math_prediction_pipeline.is_some() {
            true
        } else if self.uses_half_prediction_weights() {
            self.fused_half_weight_prediction_pipeline.is_some()
        } else {
            self.fused_prediction_pipeline.is_some()
        }
    }

    fn prediction_dispatch_rows(
        &self,
        requested_rows: usize,
        total_rows: usize,
        complete_membership_reserved: bool,
    ) -> usize {
        if complete_membership_reserved && requested_rows >= BINARY_GPU_PORTABLE_BATCH_ROWS {
            self.maximum_prediction_dispatch_rows().min(total_rows)
        } else {
            requested_rows.min(total_rows)
        }
        .max(1)
    }

    fn prepare_prediction_state(
        &mut self,
        rnn: &impl BinaryGpuStateSource,
        topologies: &mut [ModuleTopology],
    ) -> Result<PredictionStateCacheCall> {
        ensure!(
            topologies.len() == self.prediction_state_arenas.len(),
            "binary-model prediction expected five recurrent topologies"
        );
        let planned_bytes = self.planned_prediction_state_bytes(rnn, topologies)?;
        if let Some(limit_bytes) = self.prediction_state_limit_bytes {
            ensure!(
                planned_bytes <= limit_bytes,
                "binary-model prediction's current 1,024-row-or-smaller streaming shard requires \
                 {planned_bytes} resident state bytes, exceeding the configured \
                 prediction-state limit of {limit_bytes} bytes",
            );
        }
        let mut call = PredictionStateCacheCall {
            buffers: Vec::with_capacity(topologies.len()),
            ..PredictionStateCacheCall::default()
        };
        for (module, topology) in topologies.iter_mut().enumerate() {
            let stale = self.prediction_state_arenas[module]
                .as_ref()
                .is_some_and(|arena| arena.generation != rnn.generation());
            if stale {
                self.prediction_state_arenas[module] = None;
                self.profile.prediction_state_cache_invalidations += 1;
            }
            let needs_rebuild = self.prediction_state_arenas[module]
                .as_ref()
                .is_none_or(|arena| !arena.can_assign_additive(rnn, topology));
            if needs_rebuild {
                if self.prediction_state_arenas[module].take().is_some() {
                    self.profile.prediction_state_cache_invalidations += 1;
                }
                let (arena, uploaded, misses) = PredictionStateArena::build(
                    &self.context,
                    rnn,
                    topology,
                    rnn.generation(),
                    self.prediction_state_precision,
                    &[],
                    0,
                    self.direct_prediction_state_pack,
                )?;
                call.upload_bytes = call.upload_bytes.saturating_add(uploaded);
                call.misses += misses;
                self.prediction_state_arenas[module] = Some(arena);
            } else {
                let arena = self.prediction_state_arenas[module]
                    .as_mut()
                    .expect("checked binary-model prediction arena presence");
                let (uploaded, hits, misses) = arena.assign(&self.context, rnn, topology)?;
                call.upload_bytes = call.upload_bytes.saturating_add(uploaded);
                call.hits += hits;
                call.misses += misses;
            }
            let arena = self.prediction_state_arenas[module]
                .as_ref()
                .expect("binary-model prediction arena prepared");
            call.resident_bytes = call.resident_bytes.saturating_add(arena.resident_bytes());
            call.buffers.push(arena.buffer.clone());
        }
        self.profile.prediction_state_resident_high_water_bytes = self
            .profile
            .prediction_state_resident_high_water_bytes
            .max(call.resident_bytes);
        self.profile.prediction_state_allocation_high_water_bytes = self
            .profile
            .prediction_state_allocation_high_water_bytes
            .max(call.resident_bytes);
        self.profile
            .last_prediction_state_allocation_high_water_bytes = call.resident_bytes;
        Ok(call)
    }

    /// Borrow the already-reserved prediction arenas for the immediately
    /// following complete-membership dispatch. Membership reservation has
    /// assigned every topology segment's final slot and recorded its own
    /// upload/cache counters, so the execution view deliberately reports no
    /// additional hits, misses, or uploads.
    fn reserved_prediction_state(&self) -> Result<PredictionStateCacheCall> {
        let mut call = PredictionStateCacheCall {
            buffers: Vec::with_capacity(self.prediction_state_arenas.len()),
            ..PredictionStateCacheCall::default()
        };
        for arena in &self.prediction_state_arenas {
            let arena = arena
                .as_ref()
                .context("binary-model reserved prediction arena disappeared before execution")?;
            call.resident_bytes = call.resident_bytes.saturating_add(arena.resident_bytes());
            call.buffers.push(arena.buffer.clone());
        }
        Ok(call)
    }

    fn complete_prediction_execution(
        &mut self,
        rows: &[ModelRow],
        topologies: Vec<ModuleTopology>,
    ) -> Result<ReservedPredictionExecution> {
        let state_slots = if self.has_fused_prediction_pipeline() {
            let slots = Arc::<[u32]>::from(pack_prediction_state_slots(&topologies, rows.len())?);
            self.prediction_slot_cache = Some(PredictionSlotCache {
                identities: rows.iter().map(|row| row.ids).collect(),
                state_slots: Arc::clone(&slots),
            });
            Some(slots)
        } else {
            self.prediction_slot_cache = None;
            None
        };
        Ok(ReservedPredictionExecution {
            topologies,
            state_slots,
            cache: self.reserved_prediction_state()?,
        })
    }

    /// Reconcile the small ordered edit produced by a normal Live refresh
    /// without rebuilding five hash-grouped module topologies. This path is
    /// valid only while the prior slot plan remains structurally current;
    /// arbitrary membership edits retain the generic exact planner below.
    fn incremental_prediction_execution(
        &mut self,
        rnn: &impl BinaryGpuStateSource,
        rows: &[ModelRow],
        reservation_start: Instant,
    ) -> Result<Option<ReservedPredictionExecution>> {
        if !self.has_fused_prediction_pipeline() {
            return Ok(None);
        }
        let Some(mut cache) = self.prediction_slot_cache.take() else {
            return Ok(None);
        };
        let arenas_match = self.prediction_state_arenas.iter().all(|arena| {
            arena
                .as_ref()
                .is_some_and(|arena| arena.generation == rnn.generation())
        });
        let Some(delta) = (arenas_match && cache.state_slots.len() == rows.len().saturating_mul(5))
            .then(|| prediction_row_delta(&cache.identities, rows))
            .flatten()
        else {
            self.prediction_slot_cache = Some(cache);
            return Ok(None);
        };
        let (removed_index, added_index) = match delta {
            PredictionRowDelta::RemoveAndAppend { removed_index } => {
                (removed_index, rows.len() - 1)
            }
            PredictionRowDelta::ReplaceAt { index } => (index, index),
        };
        let removed_ids = cache.identities[removed_index];
        let added_ids = rows[added_index].ids;
        let mut removed_keys = Vec::with_capacity(5);
        let mut added_keys = Vec::with_capacity(5);
        for module in 0..5 {
            let removed = entity_key_for_ids(removed_ids, module)?;
            let added = entity_key_for_ids(added_ids, module)?;
            let mut removed_still_used = false;
            if removed != added {
                for row in rows {
                    if entity_key_for_ids(row.ids, module)? == removed {
                        removed_still_used = true;
                        break;
                    }
                }
            }
            removed_keys.push((removed != added && !removed_still_used).then_some(removed));
            added_keys.push(added);
        }
        let can_apply = self
            .prediction_state_arenas
            .iter()
            .zip(&removed_keys)
            .zip(&added_keys)
            .all(|((arena, removed), added)| {
                arena.as_ref().is_some_and(|arena| {
                    arena.can_apply_membership_delta(rnn, removed.as_ref(), added)
                })
            });
        if !can_apply {
            self.prediction_slot_cache = Some(cache);
            return Ok(None);
        }

        let mut uploaded = 0u64;
        let mut hits = 0u64;
        let mut misses = 0u64;
        let mut added_slots = [INVALID_INDEX; 5];
        for module in 0..5 {
            let arena = self.prediction_state_arenas[module]
                .as_mut()
                .expect("incremental prediction arena was preflighted");
            let (new_upload, new_hits, new_misses) = arena.apply_membership_delta(
                &self.context,
                rnn,
                removed_keys[module].as_ref(),
                &added_keys[module],
            )?;
            uploaded = uploaded.saturating_add(new_upload);
            hits += new_hits;
            misses += new_misses;
            if state_for_key(rnn, &added_keys[module]).is_some() {
                added_slots[module] = *arena
                    .slot_by_key
                    .get(&added_keys[module])
                    .context("binary-model incremental prediction slot was not assigned")?;
            }
        }

        let mut state_slots = cache.state_slots.as_ref().to_vec();
        match delta {
            PredictionRowDelta::RemoveAndAppend { removed_index } => {
                let removed_slot = removed_index
                    .checked_mul(5)
                    .context("binary-model incremental prediction slot offset overflow")?;
                state_slots.copy_within(removed_slot + 5.., removed_slot);
                state_slots.truncate(state_slots.len() - 5);
                state_slots.extend_from_slice(&added_slots);
                cache
                    .identities
                    .copy_within(removed_index + 1.., removed_index);
                *cache
                    .identities
                    .last_mut()
                    .context("binary-model incremental prediction identity cache is empty")? =
                    added_ids;
            }
            PredictionRowDelta::ReplaceAt { index } => {
                let start = index
                    .checked_mul(5)
                    .context("binary-model incremental prediction slot offset overflow")?;
                state_slots[start..start + 5].copy_from_slice(&added_slots);
                cache.identities[index] = added_ids;
            }
        }
        cache.state_slots = Arc::from(state_slots);
        debug_assert!(cache
            .identities
            .iter()
            .zip(rows)
            .all(|(cached, row)| *cached == row.ids));
        let execution_slots = Arc::clone(&cache.state_slots);
        self.prediction_slot_cache = Some(cache);
        self.profile.prediction_slot_cache_incremental_hits += 1;
        self.profile.last_prediction_slot_cache_incremental_hit = true;
        let prediction_state = self.reserved_prediction_state()?;
        let resident = prediction_state.resident_bytes;
        self.record_prediction_reservation(
            resident,
            uploaded,
            hits,
            misses,
            reservation_start.elapsed().as_nanos(),
        );
        Ok(Some(ReservedPredictionExecution {
            topologies: Vec::new(),
            state_slots: Some(execution_slots),
            cache: prediction_state,
        }))
    }

    fn planned_prediction_state_bytes(
        &self,
        rnn: &impl BinaryGpuStateSource,
        topologies: &[ModuleTopology],
    ) -> Result<u64> {
        let mut total = 0u64;
        for topology in topologies {
            let present = topology
                .keys
                .iter()
                .filter(|key| state_for_key(rnn, key).is_some())
                .count();
            let capacity = PredictionStateArena::capacity_for(
                &self.context,
                topology.layers,
                present,
                0,
                self.prediction_state_precision,
            )?;
            let bytes = capacity
                .checked_mul(PredictionStateArena::entity_bytes(
                    topology.layers,
                    self.prediction_state_precision,
                )?)
                .and_then(|value| u64::try_from(value).ok())
                .context("binary-model prediction arena plan overflow")?;
            total = total
                .checked_add(bytes)
                .context("binary-model prediction arena total overflow")?;
        }
        Ok(total)
    }

    fn select_prediction_state_streaming(
        &mut self,
        reservation_start: Instant,
        reason: impl Into<String>,
    ) -> Result<PredictionMembershipReservation> {
        self.discard_prediction_state_and_poll()?;
        self.profile.prediction_state_streaming_calls += 1;
        self.profile.last_prediction_state_streaming = true;
        self.profile.last_prediction_state_streaming_reason = Some(reason.into());
        let elapsed = reservation_start.elapsed().as_nanos();
        self.profile.prediction_state_reservation_ns += elapsed;
        self.profile.last_prediction_state_reservation_ns = elapsed;
        Ok(PredictionMembershipReservation {
            complete: false,
            execution: None,
        })
    }

    /// Reserve exactly the complete prediction membership once, before its
    /// bounded shader dispatches. Complete residency is the default, matching
    /// V1's persistent-state behavior. Bounded per-shard state streaming is
    /// selected only when the runtime explicitly opted into it and the full
    /// membership exceeds an explicit ceiling, a per-binding limit, or an
    /// actual allocation. An obsolete legal mirror is dropped before one exact
    /// replacement allocation, so old+new device memory never forms a growth
    /// ladder.
    fn reserve_prediction_membership(
        &mut self,
        rnn: &impl BinaryGpuStateSource,
        rows: &[ModelRow],
    ) -> Result<PredictionMembershipReservation> {
        let reservation_start = Instant::now();
        self.profile.last_prediction_state_reservation_ns = 0;
        self.profile.last_prediction_state_reservation_upload_bytes = 0;
        self.profile.last_prediction_slot_cache_hit = false;
        self.profile.last_prediction_slot_cache_incremental_hit = false;
        self.profile.last_prediction_state_streaming = false;
        self.profile.last_prediction_state_streaming_reason = None;
        let cached_state_slots = self.prediction_slot_cache.as_ref().and_then(|cache| {
            let identities_match = cache.identities.len() == rows.len()
                && cache
                    .identities
                    .iter()
                    .zip(rows)
                    .all(|(cached, row)| *cached == row.ids);
            let arenas_match = self.prediction_state_arenas.iter().all(|arena| {
                arena
                    .as_ref()
                    .is_some_and(|arena| arena.generation == rnn.generation())
            });
            (identities_match
                && arenas_match
                && cache.state_slots.len() == rows.len().saturating_mul(5))
            .then(|| Arc::clone(&cache.state_slots))
        });
        if let Some(state_slots) = cached_state_slots {
            self.profile.prediction_slot_cache_hits += 1;
            self.profile.last_prediction_slot_cache_hit = true;
            let cache = self.reserved_prediction_state()?;
            let elapsed = reservation_start.elapsed().as_nanos();
            self.record_prediction_reservation(cache.resident_bytes, 0, 0, 0, elapsed);
            return Ok(PredictionMembershipReservation {
                complete: true,
                execution: Some(ReservedPredictionExecution {
                    topologies: Vec::new(),
                    state_slots: Some(state_slots),
                    cache,
                }),
            });
        }
        match self.incremental_prediction_execution(rnn, rows, reservation_start) {
            Ok(Some(execution)) => {
                let within_limit = self
                    .prediction_state_limit_bytes
                    .is_none_or(|limit| execution.cache.resident_bytes <= limit);
                if within_limit {
                    return Ok(PredictionMembershipReservation {
                        complete: true,
                        execution: Some(execution),
                    });
                }
                // Incremental reconciliation may preserve capacity which an
                // exact replacement no longer needs. Drop its cloned buffer
                // handles and rebuild exactly before deciding that the
                // configured total ceiling requires an error or streaming.
                drop(execution);
                self.discard_prediction_state_and_poll()?;
            }
            Ok(None) => {}
            Err(error) if self.allow_prediction_state_streaming && is_gpu_out_of_memory(&error) => {
                return self.select_prediction_state_streaming(
                    reservation_start,
                    format!("complete-membership incremental allocation failed: {error}"),
                );
            }
            Err(error) => return Err(error),
        }
        // The five typed identity streams are independent observations of the
        // same ordered query rows. Build their topology in parallel, matching
        // V1's native host planner instead of serially hashing the full batch
        // five times on the caller thread.
        let mut topologies = (0..5usize)
            .into_par_iter()
            .map(|module| {
                ModuleTopology::build(
                    rnn,
                    rows,
                    module,
                    self.layer_counts[module],
                    BinaryGpuBatchMode::Predict,
                    false,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let planned_bytes = match self.planned_prediction_state_bytes(rnn, &topologies) {
            Ok(bytes) => bytes,
            Err(error) if self.allow_prediction_state_streaming => {
                return self.select_prediction_state_streaming(
                    reservation_start,
                    format!("complete-membership state plan is not representable: {error}"),
                );
            }
            Err(error) => return Err(error),
        };
        if let Some(limit_bytes) = self.prediction_state_limit_bytes {
            if planned_bytes > limit_bytes {
                if self.allow_prediction_state_streaming {
                    return self.select_prediction_state_streaming(
                        reservation_start,
                        format!(
                            "complete membership requires {planned_bytes} bytes, exceeding the \
                             configured {limit_bytes}-byte prediction-state limit"
                        ),
                    );
                }
                bail!(
                    "binary-model prediction's complete membership requires {planned_bytes} resident \
                     state bytes, exceeding the configured prediction-state limit of \
                     {limit_bytes} bytes; increase gpu_prediction_state_limit_bytes, request a \
                     CPU fallback, or explicitly enable allow_gpu_prediction_state_streaming"
                );
            }
        }
        let reconciliation_plans = self
            .prediction_state_arenas
            .par_iter()
            .zip(topologies.par_iter())
            .map(|(arena, topology)| {
                arena.as_ref().and_then(|arena| {
                    (arena.generation == rnn.generation())
                        .then(|| arena.reconciliation_membership(rnn, topology))
                        .flatten()
                })
            })
            .collect::<Option<Vec<_>>>();
        if let Some(reconciliation_plans) = reconciliation_plans {
            let mut uploaded = 0u64;
            let mut hits = 0u64;
            let mut misses = 0u64;
            let reconciled = self
                .prediction_state_arenas
                .par_iter_mut()
                .zip(topologies.par_iter_mut())
                .zip(reconciliation_plans.par_iter())
                .map(|((arena, topology), required)| {
                    arena
                        .as_mut()
                        .expect("checked prediction arena")
                        .reconcile_membership(&self.context, rnn, topology, required)
                })
                .collect::<Result<Vec<_>>>();
            let reconciled = match reconciled {
                Ok(reconciled) => reconciled,
                Err(error)
                    if self.allow_prediction_state_streaming && is_gpu_out_of_memory(&error) =>
                {
                    return self.select_prediction_state_streaming(
                        reservation_start,
                        format!("complete-membership reconciliation allocation failed: {error}"),
                    );
                }
                Err(error) => return Err(error),
            };
            for (new_upload, new_hits, new_misses) in reconciled {
                uploaded = uploaded.saturating_add(new_upload);
                hits += new_hits;
                misses += new_misses;
            }
            let resident = self
                .prediction_state_arenas
                .iter()
                .flatten()
                .map(PredictionStateArena::resident_bytes)
                .sum();
            let within_limit = self
                .prediction_state_limit_bytes
                .is_none_or(|limit| resident <= limit);
            if within_limit {
                let elapsed = reservation_start.elapsed().as_nanos();
                self.record_prediction_reservation(resident, uploaded, hits, misses, elapsed);
                return Ok(PredictionMembershipReservation {
                    complete: true,
                    execution: Some(self.complete_prediction_execution(rows, topologies)?),
                });
            }
            // As above, retained capacity can exceed a tight explicit ceiling
            // even when an exact arena for this membership fits. Fall through
            // to the drop-before-replacement path.
        }

        let old_bytes = self
            .prediction_state_arenas
            .iter()
            .flatten()
            .map(PredictionStateArena::resident_bytes)
            .sum::<u64>();
        if old_bytes != 0 {
            // This cache is derived. Drop the obsolete mirror before the exact
            // replacement allocation and poll once so deferred backend
            // destruction cannot create a 1K->2K->4K->8K allocation ladder.
            // Allocation failure may leave the optional cache empty, but
            // canonical CPU and Live candidate state remain untouched.
            self.prediction_state_arenas = std::array::from_fn(|_| None);
            self.profile.prediction_state_cache_invalidations += 1;
            let submission = self.context.queue.submit([]);
            self.context
                .device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: None,
                })
                .context("binary-model obsolete prediction arena destruction polling failed")?;
        }
        let mut replacement: [Option<PredictionStateArena>; 5] = std::array::from_fn(|_| None);
        let mut uploaded = 0u64;
        let mut misses = 0u64;
        for (module, topology) in topologies.iter_mut().enumerate() {
            match PredictionStateArena::build(
                &self.context,
                rnn,
                topology,
                rnn.generation(),
                self.prediction_state_precision,
                &[],
                0,
                self.direct_prediction_state_pack,
            ) {
                Ok((arena, arena_upload, arena_misses)) => {
                    uploaded = uploaded.saturating_add(arena_upload);
                    misses += arena_misses;
                    replacement[module] = Some(arena);
                }
                Err(error)
                    if self.allow_prediction_state_streaming && is_gpu_out_of_memory(&error) =>
                {
                    drop(replacement);
                    return self.select_prediction_state_streaming(
                        reservation_start,
                        format!("complete-membership arena allocation failed: {error}"),
                    );
                }
                Err(error) => return Err(error),
            }
        }
        // All allocations and uploads succeeded. Swap the complete five-stream
        // mirror only now. The obsolete derived cache was intentionally
        // discarded first, so an allocation error may leave no mirror but can
        // never alter canonical CPU/session state.
        self.prediction_state_arenas = replacement;
        let resident = self
            .prediction_state_arenas
            .iter()
            .flatten()
            .map(PredictionStateArena::resident_bytes)
            .sum();
        let elapsed = reservation_start.elapsed().as_nanos();
        self.record_prediction_reservation(resident, uploaded, 0, misses, elapsed);
        self.profile.prediction_state_allocation_high_water_bytes = self
            .profile
            .prediction_state_allocation_high_water_bytes
            .max(resident);
        self.profile
            .last_prediction_state_allocation_high_water_bytes = resident;
        Ok(PredictionMembershipReservation {
            complete: true,
            execution: Some(self.complete_prediction_execution(rows, topologies)?),
        })
    }

    fn record_prediction_reservation(
        &mut self,
        resident: u64,
        uploaded: u64,
        hits: u64,
        misses: u64,
        elapsed: u128,
    ) {
        self.profile.prediction_state_membership_reservations += 1;
        self.profile.prediction_state_cache_ns += elapsed;
        self.profile.prediction_state_reservation_ns += elapsed;
        self.profile.last_prediction_state_reservation_ns = elapsed;
        self.profile.last_prediction_state_reservation_upload_bytes = uploaded;
        self.profile.state_upload_bytes = self.profile.state_upload_bytes.saturating_add(uploaded);
        self.profile.prediction_state_cache_hits += hits;
        self.profile.prediction_state_cache_misses += misses;
        self.profile.prediction_state_resident_high_water_bytes = self
            .profile
            .prediction_state_resident_high_water_bytes
            .max(resident);
        self.profile.last_prediction_state_resident_bytes = resident;
    }

    fn invalidate_prediction_state(&mut self) {
        if self.prediction_state_arenas.iter().any(Option::is_some) {
            self.profile.prediction_state_cache_invalidations += 1;
        }
        self.prediction_state_arenas = std::array::from_fn(|_| None);
        self.prediction_slot_cache = None;
    }

    fn discard_prediction_state_and_poll(&mut self) -> Result<()> {
        self.invalidate_prediction_state();
        let submission = self.context.queue.submit([]);
        self.context
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .context("binary-model prediction arena destruction polling failed")?;
        Ok(())
    }

    fn prepare_resident_process_state(
        &mut self,
        rnn: &impl BinaryGpuStateSource,
        topologies: &mut [ModuleTopology],
    ) -> Result<ProcessStateBatchPlan> {
        ensure!(
            topologies.len() == self.process_state_arenas.len(),
            "binary-model resident processing expected five recurrent topologies"
        );
        let mut modules = Vec::with_capacity(topologies.len());
        let mut host_upload_bytes = 0u64;
        let mut gather_bytes = 0u64;
        let mut scatter_bytes = 0u64;
        for (module_index, topology) in topologies.iter_mut().enumerate() {
            if self.process_state_arenas[module_index].is_none() {
                self.process_state_arenas[module_index] = Some(ProcessStateArena::new(
                    &self.context,
                    topology.layers,
                    self.state_precision.half_stream(module_index),
                )?);
            }
            let arena = self.process_state_arenas[module_index]
                .as_mut()
                .expect("binary-model resident process arena initialized");
            ensure!(
                arena.layers == topology.layers,
                "binary-model resident process-state layer count changed"
            );
            let plan = arena.plan(rnn, topology)?;
            arena.ensure_plan(&self.context, &plan)?;

            let host_buffer = if plan.host_values.is_empty() {
                None
            } else {
                let bytes = u64::try_from(
                    plan.host_values
                        .len()
                        .checked_mul(std::mem::size_of::<f32>())
                        .context("binary-model resident host-state upload size overflow")?,
                )
                .context("binary-model resident host-state upload size exceeds u64")?;
                checked_storage_binding_size(
                    &self.context,
                    bytes,
                    "binary-model resident host-state misses",
                )?;
                host_upload_bytes = host_upload_bytes.saturating_add(bytes);
                Some(
                    self.context
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("rwkv-srs binary-model resident host-state misses"),
                            contents: bytemuck::cast_slice(&plan.host_values),
                            usage: wgpu::BufferUsages::STORAGE,
                        })?,
                )
            };
            let host_transfer_buffer = if plan.host_transfers.is_empty() {
                None
            } else {
                Some(
                    self.context
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("rwkv-srs binary-model resident host-state transfers"),
                            contents: bytemuck::cast_slice(&plan.host_transfers),
                            usage: wgpu::BufferUsages::STORAGE,
                        })?,
                )
            };
            let entity_bytes = arena
                .state_stride
                .checked_mul(if arena.half_storage { 2 } else { 4 })
                .context("binary-model resident process-state entity byte size overflow")?
                as u64;
            let mut shards = Vec::with_capacity(plan.shards.len());
            for shard_plan in &plan.shards {
                let transfer_buffer =
                    self.context
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("rwkv-srs binary-model resident process-state transfers"),
                            contents: bytemuck::cast_slice(&shard_plan.transfers),
                            usage: wgpu::BufferUsages::STORAGE,
                        })?;
                let state_buffer = arena.shards[shard_plan.shard].buffer()?;
                gather_bytes =
                    gather_bytes.saturating_add(shard_plan.gather_count as u64 * entity_bytes);
                scatter_bytes =
                    scatter_bytes.saturating_add(shard_plan.transfers.len() as u64 * entity_bytes);
                shards.push(ProcessArenaShardGpuPlan {
                    state_buffer,
                    transfer_buffer,
                    gather_count: shard_plan.gather_count,
                    transfer_count: shard_plan.transfers.len(),
                });
            }
            modules.push(ProcessArenaGpuPlan {
                plan,
                host_buffer,
                host_transfer_buffer,
                shards,
            });
        }
        let resident_bytes = self
            .process_state_arenas
            .iter()
            .flatten()
            .map(ProcessStateArena::allocated_bytes)
            .sum::<u64>();
        self.profile.resident_process_high_water_bytes = self
            .profile
            .resident_process_high_water_bytes
            .max(resident_bytes);
        Ok(ProcessStateBatchPlan {
            modules,
            host_upload_bytes,
            gather_bytes,
            scatter_bytes,
        })
    }

    fn has_resident_process_state(&self) -> bool {
        self.process_state_arenas
            .iter()
            .flatten()
            .any(|arena| !arena.location_by_key.is_empty())
    }

    fn ensure_process_state_valid(&self) -> Result<()> {
        ensure!(
            !self.process_state_poisoned,
            "binary-model resident process state was lost during a failed GPU commit; reconstruct the runtime from a checkpoint"
        );
        Ok(())
    }

    fn read_resident_process_state(&self) -> Result<ResidentProcessReadback> {
        self.ensure_process_state_valid()?;
        let mut pending = Vec::<(EntityKey, FlatNativeRnnModuleState)>::new();
        let mut synchronized_bytes = 0u64;
        for arena in self.process_state_arenas.iter().flatten() {
            let entity_bytes = arena
                .state_stride
                .checked_mul(if arena.half_storage { 2 } else { 4 })
                .context("binary-model resident synchronization entity size overflow")?;
            let chunk_entities = (PROCESS_STATE_SYNC_CHUNK_BYTES / entity_bytes).max(1);
            for shard in &arena.shards {
                let Some(buffer) = shard.buffer.as_ref() else {
                    ensure!(
                        shard.keys.is_empty(),
                        "binary-model resident process-state shard has keys without a buffer"
                    );
                    continue;
                };
                for chunk_start in (0..shard.keys.len()).step_by(chunk_entities) {
                    let chunk_end = (chunk_start + chunk_entities).min(shard.keys.len());
                    let entities = chunk_end - chunk_start;
                    let bytes = entities
                        .checked_mul(entity_bytes)
                        .context("binary-model resident synchronization chunk size overflow")?;
                    let readback = self.context.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("rwkv-srs binary-model resident process-state synchronization"),
                        size: bytes as u64,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    })?;
                    let mut encoder = self.context.device.create_command_encoder(
                        &wgpu::CommandEncoderDescriptor {
                            label: Some("rwkv-srs synchronize binary-model resident process state"),
                        },
                    );
                    encoder.copy_buffer_to_buffer(
                        buffer,
                        (chunk_start * entity_bytes) as u64,
                        &readback,
                        0,
                        bytes as u64,
                    );
                    let submission = self.context.queue.submit([encoder.finish()]);
                    let (sender, receiver) = mpsc::sync_channel(1);
                    readback
                        .slice(..bytes as u64)
                        .map_async(wgpu::MapMode::Read, move |result| {
                            let _ = sender.send(result);
                        });
                    self.context
                        .device
                        .poll(wgpu::PollType::Wait {
                            submission_index: Some(submission),
                            timeout: None,
                        })
                        .context(
                            "binary-model resident process-state synchronization did not complete",
                        )?;
                    receiver
                        .recv()
                        .context("binary-model resident synchronization callback was not invoked")?
                        .context("binary-model resident synchronization mapping failed")?;
                    let mapped = readback
                        .slice(..bytes as u64)
                        .get_mapped_range()
                        .context("binary-model resident synchronization mapping was unavailable")?;
                    let shared = if arena.half_storage {
                        let raw =
                            bytemuck::try_cast_slice::<u8, f16>(&mapped).map_err(|error| {
                                anyhow!("malformed FP16 recurrent state: {error:?}")
                            })?;
                        ensure!(
                            raw.iter().all(|v| v.is_finite()),
                            "non-finite FP16 recurrent state"
                        );
                        FlatStateValues::F16(Arc::new(raw.to_vec()))
                    } else {
                        let raw =
                            bytemuck::try_cast_slice::<u8, f32>(&mapped).map_err(|error| {
                                anyhow!("malformed FP32 recurrent state: {error:?}")
                            })?;
                        ensure!(
                            raw.iter().all(|v| v.is_finite()),
                            "non-finite FP32 recurrent state"
                        );
                        FlatStateValues::F32(Arc::new(raw.to_vec()))
                    };
                    drop(mapped);
                    readback.unmap();
                    for (entity, key) in shard.keys[chunk_start..chunk_end].iter().enumerate() {
                        pending.push((
                            key.clone(),
                            FlatNativeRnnModuleState::from_storage(
                                shared.clone(),
                                entity,
                                arena.layers,
                            )?,
                        ));
                    }
                    synchronized_bytes = synchronized_bytes.saturating_add(bytes as u64);
                }
            }
        }

        Ok(ResidentProcessReadback {
            states: pending,
            bytes: synchronized_bytes,
        })
    }

    /// Called only after all model-specific decoding and host publication
    /// succeeded. Read/decode failure leaves the authoritative arenas intact.
    fn finish_resident_process_sync(&mut self, synchronized_bytes: u64, start: Instant) -> u128 {
        self.process_state_arenas = std::array::from_fn(|_| None);
        self.process_state_poisoned = false;
        let elapsed = start.elapsed().as_nanos();
        self.profile.resident_process_sync_calls += 1;
        self.profile.resident_process_sync_bytes = self
            .profile
            .resident_process_sync_bytes
            .saturating_add(synchronized_bytes);
        self.profile.resident_process_sync_ns = self
            .profile
            .resident_process_sync_ns
            .saturating_add(elapsed);
        self.profile.last_resident_process_sync_bytes = synchronized_bytes;
        self.profile.last_resident_process_sync_ns = elapsed;
        elapsed
    }
}

fn create_pipeline(
    context: &GpuContext,
    shader: &wgpu::ShaderModule,
    entry_point: &str,
) -> Result<wgpu::ComputePipeline> {
    Ok(context
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry_point),
            layout: None,
            module: shader,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            cache: None,
        }))
}

fn binding(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_arena_transfer(
    encoder: &mut wgpu::CommandEncoder,
    context: &GpuContext,
    pipeline: &wgpu::ComputePipeline,
    label: &'static str,
    source: &wgpu::Buffer,
    target: &wgpu::Buffer,
    transfers: &wgpu::Buffer,
    state_stride: usize,
    transfer_count: usize,
    module_index: usize,
    half_storage: bool,
    timestamp_profile: &mut Option<GpuTimestampProfile>,
    timestamp_stage: GpuTimestampStage,
) -> Result<()> {
    if transfer_count == 0 {
        return Ok(());
    }
    let params = ArenaTransferParams {
        state_stride: u32::try_from(state_stride)
            .context("binary-model resident process-state stride exceeds u32")?,
        transfer_count: u32::try_from(transfer_count)
            .context("binary-model resident process transfer count exceeds u32")?,
        module_index: u32::try_from(module_index)
            .context("binary-model resident process module index exceeds u32")?,
        half_storage: u32::from(half_storage),
    };
    let params_buffer = uniform_buffer(context, label, &params)?;
    let group = context
        .device
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                binding(0, source),
                binding(1, target),
                binding(2, transfers),
                binding(3, &params_buffer),
            ],
        });
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: GpuTimestampProfile::pass_writes(timestamp_profile, timestamp_stage)?,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups(
        u32::try_from(state_stride.div_ceil(256))
            .context("binary-model resident process transfer width exceeds u32")?,
        u32::try_from(transfer_count)
            .context("binary-model resident process transfer height exceeds u32")?,
        1,
    );
    Ok(())
}

fn dispatch_state_validation(
    encoder: &mut wgpu::CommandEncoder,
    context: &GpuContext,
    pipeline: &wgpu::ComputePipeline,
    state: &wgpu::Buffer,
    validation_flags: &wgpu::Buffer,
    state_stride: usize,
    entities: usize,
    module_index: usize,
    half_storage: bool,
    timestamp_profile: &mut Option<GpuTimestampProfile>,
) -> Result<()> {
    let params = ArenaTransferParams {
        state_stride: u32::try_from(state_stride)
            .context("binary-model recurrent validation stride exceeds u32")?,
        transfer_count: u32::try_from(entities)
            .context("binary-model recurrent validation entity count exceeds u32")?,
        module_index: u32::try_from(module_index)
            .context("binary-model recurrent validation module index exceeds u32")?,
        half_storage: u32::from(half_storage),
    };
    let params_buffer =
        uniform_buffer(context, "binary-model recurrent validation params", &params)?;
    let group = context
        .device
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rwkv-srs binary-model recurrent validation"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                binding(0, state),
                binding(3, &params_buffer),
                binding(4, validation_flags),
            ],
        });
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("rwkv-srs binary-model recurrent validation"),
        timestamp_writes: GpuTimestampProfile::pass_writes(
            timestamp_profile,
            GpuTimestampStage::StateValidation,
        )?,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups(
        u32::try_from(state_stride.div_ceil(256))
            .context("binary-model recurrent validation width exceeds u32")?,
        u32::try_from(entities).context("binary-model recurrent validation height exceeds u32")?,
        1,
    );
    Ok(())
}

struct PreparedGpuBatch<'a> {
    rows: Vec<ModelRow>,
    feature_values: Cow<'a, [f32]>,
    public_rows: usize,
    output_count: usize,
    feature_preparation_ns: u128,
}

struct ModuleTopology {
    keys: Vec<EntityKey>,
    segments: Vec<SegmentMeta>,
    segment_rows: Vec<u32>,
    state_values: Vec<f32>,
    state_slots: usize,
    layers: usize,
}

impl ModuleTopology {
    fn build(
        rnn: &impl BinaryGpuStateSource,
        rows: &[ModelRow],
        module: usize,
        layers: usize,
        mode: BinaryGpuBatchMode,
        resident_process: bool,
    ) -> Result<Self> {
        Self::build_with_state(rows, module, layers, mode, resident_process, |key| {
            state_for_key(rnn, key).map(GpuModuleStateRef::layers)
        })
    }

    fn build_with_state<'a>(
        rows: &[ModelRow],
        module: usize,
        layers: usize,
        mode: BinaryGpuBatchMode,
        resident_process: bool,
        state_for_key: impl Fn(
            &EntityKey,
        ) -> Option<(
            &'a [candle_core::Tensor],
            &'a [candle_core::Tensor],
            &'a [candle_core::Tensor],
        )>,
    ) -> Result<Self> {
        let mut slot_by_key = HashMap::<EntityKey, usize>::new();
        let mut keys = Vec::new();
        let mut rows_by_slot = Vec::<Vec<u32>>::new();
        for (row_index, row) in rows.iter().enumerate() {
            let key = entity_key(row, module)?;
            let slot = match slot_by_key.get(&key).copied() {
                Some(slot) => slot,
                None => {
                    let slot = keys.len();
                    slot_by_key.insert(key.clone(), slot);
                    keys.push(key);
                    rows_by_slot.push(Vec::new());
                    slot
                }
            };
            rows_by_slot[slot].push(
                u32::try_from(row_index).context("binary-model GPU model-row index exceeds u32")?,
            );
        }
        let entity_values = layers
            .checked_mul(FLAT_STATE_LAYER_ELEMENTS)
            .context("binary-model GPU recurrent entity size overflow")?;
        let mut state_values = Vec::<f32>::new();
        let mut segments = Vec::with_capacity(keys.len());
        let mut segment_rows = Vec::with_capacity(rows.len());
        for (key, entity_rows) in keys.iter().zip(rows_by_slot) {
            let state = state_for_key(key);
            let state_slot = if mode == BinaryGpuBatchMode::Predict {
                // The persistent prediction arena assigns the final slot
                // after topology membership has been built. Do not flatten
                // hundreds of MiB of canonical state merely to discard it.
                0
            } else {
                let slot = segments.len();
                if !resident_process {
                    state_values.resize(state_values.len() + entity_values, 0.0);
                }
                slot
            };
            if mode != BinaryGpuBatchMode::Predict && !resident_process {
                let Some(state) = state else {
                    // Each mutating identity owns a distinct all-zero state
                    // slot so concurrent segments cannot alias one another.
                    let start = u32::try_from(segment_rows.len())
                        .context("binary-model GPU segment-row offset exceeds u32")?;
                    let count = u32::try_from(entity_rows.len())
                        .context("binary-model GPU identity segment exceeds u32")?;
                    segment_rows.extend(entity_rows);
                    segments.push(SegmentMeta {
                        start,
                        count,
                        state_slot: u32::try_from(state_slot)
                            .context("binary-model GPU recurrent state slot exceeds u32")?,
                        has_state: 0,
                    });
                    continue;
                };
                flatten_state_layers_into(
                    state,
                    layers,
                    &mut state_values[state_slot * entity_values..(state_slot + 1) * entity_values],
                )?;
            }
            let start = u32::try_from(segment_rows.len())
                .context("binary-model GPU segment-row offset exceeds u32")?;
            let count = u32::try_from(entity_rows.len())
                .context("binary-model GPU identity segment exceeds u32")?;
            segment_rows.extend(entity_rows);
            segments.push(SegmentMeta {
                start,
                count,
                state_slot: u32::try_from(state_slot)
                    .context("binary-model GPU recurrent state slot exceeds u32")?,
                has_state: u32::from(state.is_some()),
            });
        }
        let state_slots = if mode == BinaryGpuBatchMode::Predict {
            0
        } else {
            keys.len()
        };
        Ok(Self {
            keys,
            segments,
            segment_rows,
            state_values,
            state_slots,
            layers,
        })
    }

    fn state_bytes(&self) -> usize {
        self.state_slots * self.layers * FLAT_STATE_LAYER_ELEMENTS * std::mem::size_of::<f32>()
    }

    fn decode_states(&self, values: &[f32]) -> Result<Vec<(EntityKey, NativeRnnModuleState)>> {
        ensure!(
            values.len() == self.state_values.len(),
            "binary-model GPU state readback length changed"
        );
        ensure!(
            values.iter().all(|value| value.is_finite()),
            "binary-model GPU produced non-finite recurrent state"
        );
        let entity_values = self.layers * FLAT_STATE_LAYER_ELEMENTS;
        self.keys
            .iter()
            .cloned()
            .enumerate()
            .map(|(slot, key)| {
                let state = native_state_from_flat(
                    &values[slot * entity_values..(slot + 1) * entity_values],
                    self.layers,
                )?;
                Ok((key, state))
            })
            .collect()
    }
}

fn pack_prediction_state_slots(
    topologies: &[ModuleTopology],
    row_count: usize,
) -> Result<Vec<u32>> {
    ensure!(
        topologies.len() == 5,
        "fused binary-model prediction requires five typed recurrent streams"
    );
    const UNASSIGNED: u32 = u32::MAX - 1;
    let slot_count = row_count
        .checked_mul(5)
        .context("binary-model fused prediction slot count overflow")?;
    let mut state_slots = vec![UNASSIGNED; slot_count];
    for (module_index, topology) in topologies.iter().enumerate() {
        for segment in &topology.segments {
            let start = usize::try_from(segment.start)
                .context("binary-model fused prediction segment start exceeds usize")?;
            let count = usize::try_from(segment.count)
                .context("binary-model fused prediction segment count exceeds usize")?;
            let end = start
                .checked_add(count)
                .context("binary-model fused prediction segment range overflow")?;
            let segment_rows = topology
                .segment_rows
                .get(start..end)
                .context("binary-model fused prediction segment range is invalid")?;
            let encoded_slot = if segment.has_state == 0 {
                INVALID_INDEX
            } else {
                segment.state_slot
            };
            for &row in segment_rows {
                let row = usize::try_from(row)
                    .context("binary-model fused prediction row exceeds usize")?;
                let destination = row
                    .checked_mul(5)
                    .and_then(|base| base.checked_add(module_index))
                    .context("binary-model fused prediction slot index overflow")?;
                *state_slots
                    .get_mut(destination)
                    .context("binary-model fused prediction row is out of range")? = encoded_slot;
            }
        }
    }
    ensure!(
        state_slots.iter().all(|&slot| slot != UNASSIGNED),
        "binary-model fused prediction did not assign every typed state slot"
    );
    Ok(state_slots)
}

impl ScanModulePlan {
    fn build(
        topology: &ModuleTopology,
        batch: &PreparedGpuBatch<'_>,
        mode: BinaryGpuBatchMode,
        chunk_reviews: usize,
    ) -> Result<Self> {
        Self::build_layout(topology, batch, mode, chunk_reviews, false)
    }

    fn build_layout(
        topology: &ModuleTopology,
        batch: &PreparedGpuBatch<'_>,
        mode: BinaryGpuBatchMode,
        chunk_reviews: usize,
        variable_rows: bool,
    ) -> Result<Self> {
        ensure!(
            !variable_rows || mode == BinaryGpuBatchMode::Process,
            "variable-row scan must preserve query outputs and commit flags"
        );
        ensure!(
            chunk_reviews > 0,
            "binary-model associative-scan chunk cannot be zero"
        );
        // Variable rows use explicit commit bits and count model rows, not
        // assumed pairs. Preserve the existing paired/all-answer V1/binary model plan.
        let rows_per_review = if variable_rows || mode == BinaryGpuBatchMode::StateOnly {
            1
        } else {
            2
        };
        let mut sequence_to_original = Vec::with_capacity(batch.rows.len());
        let mut row_metadata = Vec::with_capacity(batch.rows.len());
        let mut transform_metadata = Vec::new();
        let mut final_chunk_metadata = Vec::new();
        let mut max_transform_run = 0usize;
        let mut preserve_initial_successor = false;
        let chunk_reviews = if variable_rows {
            chunk_reviews
                .checked_mul(2)
                .context("variable scan chunk size overflow")?
        } else {
            chunk_reviews
        };

        for (entity, segment) in topology.segments.iter().enumerate() {
            let start = segment.start as usize;
            let end = start
                .checked_add(segment.count as usize)
                .context("binary-model scan segment range overflow")?;
            let original_rows = topology
                .segment_rows
                .get(start..end)
                .context("binary-model scan segment rows are out of bounds")?;
            ensure!(
                original_rows.len().is_multiple_of(rows_per_review),
                "binary-model scan identity segment does not contain complete review rows"
            );
            let reviews = original_rows.len() / rows_per_review;
            ensure!(
                reviews > 0,
                "binary-model scan identity segment cannot be empty"
            );
            let sequence_start = sequence_to_original.len();
            let last_commit = original_rows
                .iter()
                .rposition(|row| batch.rows[*row as usize].commit);
            ensure!(
                variable_rows || last_commit.is_some(),
                "binary-model mutating scan segment has no committing answer row"
            );
            preserve_initial_successor |= last_commit.is_none();
            let mut previous_process_row = INVALID_INDEX;
            for (position, original_row) in original_rows.iter().copied().enumerate() {
                let original = original_row as usize;
                let row = batch
                    .rows
                    .get(original)
                    .context("binary-model scan topology references an invalid model row")?;
                let sequence_row = u32::try_from(sequence_to_original.len())
                    .context("binary-model scan sequence exceeds u32")?;
                sequence_to_original.push(original_row);
                row_metadata.push(ScanRowMeta {
                    previous_process_row,
                    entity: u32::try_from(entity)
                        .context("binary-model scan entity count exceeds u32")?,
                    flags: if segment.has_state != 0 {
                        SCAN_ROW_HAS_STATE
                    } else {
                        0
                    } | if Some(position) == last_commit {
                        SCAN_ROW_LAST_PROCESS
                    } else {
                        0
                    } | if variable_rows && row.commit {
                        SCAN_ROW_COMMIT
                    } else {
                        0
                    },
                    _pad: 0,
                });
                if row.commit {
                    previous_process_row = sequence_row;
                }
            }

            let final_chunk_count = reviews.div_ceil(chunk_reviews);
            let transform_start = transform_metadata.len();
            let transform_count = if last_commit.is_none() {
                0
            } else {
                final_chunk_count.saturating_sub(1)
            };
            max_transform_run = max_transform_run.max(transform_count);
            for chunk in 0..final_chunk_count {
                let review_start = chunk * chunk_reviews;
                let review_count = (reviews - review_start).min(chunk_reviews);
                let start_row = sequence_start
                    .checked_add(review_start * rows_per_review)
                    .context("binary-model scan chunk row offset overflow")?;
                if chunk < transform_count {
                    transform_metadata.push(ScanTransformMeta {
                        start_row: u32::try_from(start_row)
                            .context("binary-model scan chunk row exceeds u32")?,
                        review_count: u32::try_from(review_count)
                            .context("binary-model scan chunk review count exceeds u32")?,
                        entity: u32::try_from(entity)
                            .context("binary-model scan entity count exceeds u32")?,
                        local_index: u32::try_from(chunk)
                            .context("binary-model scan local chunk index exceeds u32")?,
                    });
                }
                final_chunk_metadata.push(ScanFinalChunkMeta {
                    start_row: u32::try_from(start_row)
                        .context("binary-model scan final chunk row exceeds u32")?,
                    review_count: u32::try_from(review_count)
                        .context("binary-model scan final chunk review count exceeds u32")?,
                    entity: u32::try_from(entity)
                        .context("binary-model scan entity count exceeds u32")?,
                    prefix_transform: if chunk == 0 || last_commit.is_none() {
                        INVALID_INDEX
                    } else {
                        u32::try_from(transform_start + chunk - 1)
                            .context("binary-model scan prefix transform exceeds u32")?
                    },
                    flags: if chunk + 1 == final_chunk_count {
                        SCAN_CHUNK_LAST
                    } else {
                        0
                    } | if last_commit.is_none() {
                        SCAN_CHUNK_PRESERVE_STATE
                    } else {
                        0
                    },
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                });
            }
        }
        ensure!(
            sequence_to_original.len() == batch.rows.len()
                && row_metadata.len() == batch.rows.len(),
            "binary-model associative-scan topology does not cover every model row"
        );
        Ok(Self {
            sequence_to_original,
            row_metadata,
            transform_metadata,
            final_chunk_metadata,
            max_transform_run,
            preserve_initial_successor,
        })
    }
}

fn entity_key_for_ids(ids: BinaryResolvedIds, module: usize) -> Result<EntityKey> {
    match module {
        0 => Ok(EntityKey::Card(ids.card_id)),
        1 => Ok(EntityKey::Deck(ids.deck_id)),
        2 => Ok(EntityKey::Note(ids.note_id)),
        3 => Ok(EntityKey::Preset(ids.preset_id)),
        4 => Ok(EntityKey::User),
        _ => bail!("invalid binary-model GPU module index {module}"),
    }
}

fn entity_key(row: &ModelRow, module: usize) -> Result<EntityKey> {
    entity_key_for_ids(row.ids, module)
}

/// Recognize the two small ordered-membership edits emitted by normal Live
/// refreshes without hashing or regrouping all five recurrent identity
/// streams. Arbitrary reorderings deliberately fall back to the generic exact
/// topology builder.
fn prediction_row_delta(
    previous: &[BinaryResolvedIds],
    next: &[ModelRow],
) -> Option<PredictionRowDelta> {
    if previous.is_empty() || previous.len() != next.len() {
        return None;
    }
    let first_changed = previous
        .iter()
        .zip(next)
        .position(|(previous, next)| *previous != next.ids)?;
    if previous[first_changed + 1..]
        .iter()
        .zip(&next[first_changed..next.len() - 1])
        .all(|(previous, next)| *previous == next.ids)
    {
        return Some(PredictionRowDelta::RemoveAndAppend {
            removed_index: first_changed,
        });
    }
    previous[first_changed + 1..]
        .iter()
        .zip(&next[first_changed + 1..])
        .all(|(previous, next)| *previous == next.ids)
        .then_some(PredictionRowDelta::ReplaceAt {
            index: first_changed,
        })
}

fn state_for_key<'a>(
    source: &'a impl BinaryGpuStateSource,
    key: &EntityKey,
) -> Option<GpuModuleStateRef<'a>> {
    source.state_for_key(key)
}

impl ProcessStateShard {
    fn new() -> Self {
        Self {
            keys: Vec::new(),
            buffer: None,
            capacity_entities: 0,
        }
    }

    fn ensure_capacity(
        &mut self,
        context: &GpuContext,
        state_stride: usize,
        required_entities: usize,
        max_entities: usize,
    ) -> Result<()> {
        if self.capacity_entities >= required_entities {
            return Ok(());
        }
        ensure!(
            required_entities <= max_entities,
            "binary-model resident process-state shard requires {required_entities} entities but supports at most {max_entities}"
        );
        let with_headroom = required_entities
            .checked_add(required_entities / 8)
            .unwrap_or(max_entities)
            .min(max_entities);
        let capacity_entities = with_headroom.max(required_entities);
        let capacity_bytes = capacity_entities
            .checked_mul(state_stride)
            .and_then(|values| values.checked_mul(std::mem::size_of::<f32>()))
            .context("binary-model resident process-state shard size overflow")?;
        let replacement = context.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rwkv-srs binary-model resident process-state shard"),
            size: capacity_bytes as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })?;
        if let Some(current) = self.buffer.as_ref() {
            let used_bytes = self
                .keys
                .len()
                .checked_mul(state_stride)
                .and_then(|values| values.checked_mul(std::mem::size_of::<f32>()))
                .context("binary-model resident process-state copy size overflow")?;
            if used_bytes != 0 {
                let mut encoder =
                    context
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("rwkv-srs grow binary-model resident process-state shard"),
                        });
                encoder.copy_buffer_to_buffer(current, 0, &replacement, 0, used_bytes as u64);
                context.queue.submit([encoder.finish()]);
            }
        }
        self.buffer = Some(replacement);
        self.capacity_entities = capacity_entities;
        Ok(())
    }

    fn buffer(&self) -> Result<wgpu::Buffer> {
        self.buffer
            .as_ref()
            .cloned()
            .context("binary-model resident process-state shard is unallocated")
    }
}

impl ProcessStateArena {
    fn new(context: &GpuContext, layers: usize, half_storage: bool) -> Result<Self> {
        let state_stride = layers
            .checked_mul(FLAT_STATE_LAYER_ELEMENTS)
            .context("binary-model resident process-state stride overflow")?;
        let advertised_bytes = context
            .limits
            .max_buffer_size
            .min(context.limits.max_storage_buffer_binding_size)
            as usize;
        let shard_bytes = configured_process_state_shard_bytes(advertised_bytes)?;
        let entity_bytes = state_stride
            .checked_mul(if half_storage { 2 } else { 4 })
            .context("binary-model resident process-state entity size overflow")?;
        let max_entities_per_shard = shard_bytes / entity_bytes;
        ensure!(
            max_entities_per_shard > 0,
            "binary-model resident process-state shard limit {shard_bytes} is smaller than one {entity_bytes}-byte state"
        );
        Ok(Self {
            layers,
            state_stride,
            half_storage,
            max_entities_per_shard,
            shards: Vec::new(),
            location_by_key: HashMap::new(),
        })
    }

    fn plan(
        &self,
        rnn: &impl BinaryGpuStateSource,
        topology: &mut ModuleTopology,
    ) -> Result<ProcessArenaPlan> {
        let mut next_counts = self
            .shards
            .iter()
            .map(|shard| shard.keys.len())
            .collect::<Vec<_>>();
        let mut existing = vec![Vec::<ArenaTransfer>::new(); next_counts.len()];
        let mut additions = vec![Vec::<ArenaTransfer>::new(); next_counts.len()];
        let mut host_transfers = Vec::new();
        let mut host_values = Vec::new();
        let mut new_keys = Vec::new();

        for (plan_entity, (key, segment)) in
            topology.keys.iter().zip(&mut topology.segments).enumerate()
        {
            if let Some(location) = self.location_by_key.get(key).copied() {
                segment.has_state = 1;
                existing[location.shard].push(ArenaTransfer {
                    arena_entity: location.entity,
                    plan_entity: u32::try_from(plan_entity)
                        .context("binary-model resident process plan index exceeds u32")?,
                    _pad0: 0,
                    _pad1: 0,
                });
                continue;
            }

            let shard = match next_counts
                .iter()
                .rposition(|count| *count < self.max_entities_per_shard)
            {
                Some(shard) => shard,
                None => {
                    next_counts.push(0);
                    existing.push(Vec::new());
                    additions.push(Vec::new());
                    next_counts.len() - 1
                }
            };
            let arena_entity = next_counts[shard];
            next_counts[shard] += 1;
            let location = ProcessArenaLocation {
                shard,
                entity: u32::try_from(arena_entity)
                    .context("binary-model resident process-state shard index exceeds u32")?,
            };
            let transfer = ArenaTransfer {
                arena_entity: location.entity,
                plan_entity: u32::try_from(plan_entity)
                    .context("binary-model resident process plan index exceeds u32")?,
                _pad0: 0,
                _pad1: 0,
            };
            additions[shard].push(transfer);
            if let Some(state) = state_for_key(rnn, key) {
                segment.has_state = 1;
                let host_entity = host_values.len() / self.state_stride;
                let start = host_values.len();
                host_values.resize(start + self.state_stride, 0.0);
                flatten_state_into(
                    state,
                    self.layers,
                    &mut host_values[start..start + self.state_stride],
                )?;
                host_transfers.push(ArenaTransfer {
                    arena_entity: u32::try_from(host_entity)
                        .context("binary-model resident process host-state index exceeds u32")?,
                    ..transfer
                });
            } else {
                segment.has_state = 0;
            }
            new_keys.push((key.clone(), location));
        }

        let shards = next_counts
            .into_iter()
            .enumerate()
            .filter_map(|(shard, required_entities)| {
                let gather_count = existing[shard].len();
                let mut transfers = std::mem::take(&mut existing[shard]);
                transfers.append(&mut additions[shard]);
                (!transfers.is_empty()).then_some(ProcessArenaShardPlan {
                    shard,
                    gather_count,
                    transfers,
                    required_entities,
                })
            })
            .collect();
        Ok(ProcessArenaPlan {
            host_transfers,
            host_values,
            shards,
            new_keys,
        })
    }

    fn ensure_plan(&mut self, context: &GpuContext, plan: &ProcessArenaPlan) -> Result<()> {
        let required_shards = plan
            .shards
            .iter()
            .map(|plan| plan.shard + 1)
            .max()
            .unwrap_or(self.shards.len());
        while self.shards.len() < required_shards {
            self.shards.push(ProcessStateShard::new());
        }
        for shard_plan in &plan.shards {
            self.shards[shard_plan.shard].ensure_capacity(
                context,
                self.state_stride / if self.half_storage { 2 } else { 1 },
                shard_plan.required_entities,
                self.max_entities_per_shard,
            )?;
        }
        Ok(())
    }

    fn commit(&mut self, plan: &ProcessArenaPlan) -> Result<()> {
        self.validate_commit(plan)?;
        for (key, location) in &plan.new_keys {
            let shard = &mut self.shards[location.shard];
            let previous = self.location_by_key.insert(key.clone(), *location);
            debug_assert!(previous.is_none());
            shard.keys.push(key.clone());
        }
        Ok(())
    }

    fn validate_commit(&self, plan: &ProcessArenaPlan) -> Result<()> {
        let mut next_lengths = self
            .shards
            .iter()
            .map(|shard| shard.keys.len())
            .collect::<Vec<_>>();
        for (key, location) in &plan.new_keys {
            let next = next_lengths
                .get_mut(location.shard)
                .context("binary-model resident process-state commit shard is missing")?;
            ensure!(
                *next == location.entity as usize,
                "binary-model resident process-state commit order diverged"
            );
            ensure!(
                !self.location_by_key.contains_key(key),
                "binary-model resident process-state key was committed twice"
            );
            *next += 1;
        }
        Ok(())
    }

    fn len(&self) -> usize {
        self.location_by_key.len()
    }

    fn shard_count(&self) -> usize {
        self.shards
            .iter()
            .filter(|shard| !shard.keys.is_empty())
            .count()
    }

    fn allocated_bytes(&self) -> u64 {
        self.shards
            .iter()
            .map(|shard| {
                (shard.capacity_entities
                    * self.state_stride
                    * if self.half_storage { 2 } else { 4 }) as u64
            })
            .sum()
    }
}

impl PredictionStateArena {
    fn entity_values(layers: usize) -> Result<usize> {
        layers
            .checked_mul(FLAT_STATE_LAYER_ELEMENTS)
            .context("binary-model prediction arena entity size overflow")
    }

    fn entity_bytes(layers: usize, precision: PredictionStatePrecision) -> Result<usize> {
        Self::entity_values(layers)?
            .checked_mul(precision.element_bytes())
            .context("binary-model prediction arena entity byte size overflow")
    }

    fn capacity_for(
        context: &GpuContext,
        layers: usize,
        present_identities: usize,
        prior_capacity: usize,
        precision: PredictionStatePrecision,
    ) -> Result<usize> {
        // Slot zero is reserved for all observational cold-start identities.
        let required = present_identities
            .checked_add(1)
            .context("binary-model prediction arena slot count overflow")?;
        let entity_bytes = Self::entity_bytes(layers, precision)?;
        let maximum = usize::try_from(context.limits.max_storage_buffer_binding_size)
            .unwrap_or(usize::MAX)
            / entity_bytes;
        ensure!(
            required <= maximum,
            "binary-model prediction touches {present_identities} identities in a {layers}-layer stream, \
             exceeding this GPU's {}-byte storage binding limit; use a smaller batch",
            context.limits.max_storage_buffer_binding_size,
        );
        // Keep bounded deterministic headroom for the normal Live workflow's
        // one-card replacement. If it fills, rebuild from current membership
        // rather than allowing obsolete identities to grow without bound.
        let headroom = match present_identities {
            0..=8 => 2,
            9..=256 => present_identities.div_ceil(4),
            _ => present_identities.div_ceil(8).min(256),
        };
        Ok(required
            .saturating_add(headroom)
            .max(prior_capacity.saturating_mul(2))
            .min(maximum))
    }

    fn build(
        context: &GpuContext,
        rnn: &impl BinaryGpuStateSource,
        topology: &mut ModuleTopology,
        generation: u64,
        precision: PredictionStatePrecision,
        retained_keys: &[EntityKey],
        prior_capacity: usize,
        direct_pack: bool,
    ) -> Result<(Self, u64, u64)> {
        let mut keys = Vec::with_capacity(retained_keys.len() + topology.keys.len());
        let mut seen = HashSet::with_capacity(keys.capacity());
        for key in retained_keys.iter().chain(&topology.keys) {
            if state_for_key(rnn, key).is_some() && seen.insert(key.clone()) {
                keys.push(key.clone());
            }
        }
        let present_identities = keys.len();
        let capacity = Self::capacity_for(
            context,
            topology.layers,
            present_identities,
            prior_capacity,
            precision,
        )?;
        let entity_values = Self::entity_values(topology.layers)?;
        let mut slot_by_key = HashMap::with_capacity(present_identities);
        let next_slot = present_identities + 1;
        for (index, key) in keys.iter().enumerate() {
            let slot = u32::try_from(index + 1)
                .context("binary-model prediction arena state slot exceeds u32")?;
            slot_by_key.insert(key.clone(), slot);
        }
        for (key, segment) in topology.keys.iter().zip(&mut topology.segments) {
            match slot_by_key.get(key).copied() {
                Some(slot) => {
                    segment.state_slot = slot;
                    segment.has_state = 1;
                }
                None => {
                    segment.state_slot = 0;
                    segment.has_state = 0;
                }
            }
        }
        let bytes = capacity
            .checked_mul(entity_values)
            .and_then(|value| value.checked_mul(precision.element_bytes()))
            .and_then(|value| u64::try_from(value).ok())
            .context("binary-model prediction arena byte size overflow")?;
        checked_storage_binding_size(context, bytes, "binary-model resident prediction states")?;
        let buffer = context.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rwkv-srs binary-model resident prediction states"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })?;
        // Mirror V1's mature state-loader discipline: bound host/staging
        // memory and submit/poll each chunk instead of constructing one giant
        // Vec and one giant queue upload. Slot zero is an explicit zero state.
        let entry_bytes = Self::entity_bytes(topology.layers, precision)?;
        let chunk_entries = (INITIAL_STATE_UPLOAD_CHUNK_BYTES / entry_bytes).max(1);
        let mut chunk = PredictionStateUpload::new(precision, direct_pack);
        chunk.append_zeroes(entity_values);
        let mut chunk_start = 0usize;
        let mut uploaded_bytes = 0u64;
        for (index, key) in keys.into_iter().enumerate() {
            let slot = index + 1;
            let state = state_for_key(rnn, &key)
                .expect("binary-model prediction arena retained only present canonical states");
            chunk.append(state, topology.layers)?;
            if chunk.len() / entity_values >= chunk_entries || slot == present_identities {
                let encoded = chunk.bytes();
                context.write_buffer(
                    "binary-model initial resident prediction state upload",
                    &buffer,
                    (chunk_start * entry_bytes) as u64,
                    &encoded,
                )?;
                uploaded_bytes = uploaded_bytes.saturating_add(encoded.len() as u64);
                drop(encoded);
                context.queue.submit([]);
                context
                    .device
                    .poll(wgpu::PollType::Poll)
                    .context("binary-model resident state upload polling failed")?;
                chunk.clear();
                chunk_start = slot + 1;
            }
        }
        if present_identities == 0 {
            let encoded = chunk.bytes();
            context.write_buffer(
                "binary-model cold-start prediction state upload",
                &buffer,
                0,
                &encoded,
            )?;
            uploaded_bytes = entry_bytes as u64;
            context.queue.submit([]);
            context
                .device
                .poll(wgpu::PollType::Poll)
                .context("binary-model cold-start state upload polling failed")?;
        }
        Ok((
            Self {
                layers: topology.layers,
                precision,
                direct_pack,
                generation,
                slot_by_key,
                free_slots: Vec::new(),
                next_slot,
                capacity,
                buffer,
            },
            uploaded_bytes,
            present_identities as u64,
        ))
    }

    fn required_new_slots(
        &self,
        rnn: &impl BinaryGpuStateSource,
        topology: &ModuleTopology,
    ) -> usize {
        topology
            .keys
            .iter()
            .filter(|key| state_for_key(rnn, key).is_some() && !self.slot_by_key.contains_key(*key))
            .count()
    }

    fn can_assign_additive(
        &self,
        rnn: &impl BinaryGpuStateSource,
        topology: &ModuleTopology,
    ) -> bool {
        let required = self.required_new_slots(rnn, topology);
        let growth = required.saturating_sub(self.free_slots.len());
        self.next_slot
            .checked_add(growth)
            .is_some_and(|slots| slots <= self.capacity)
    }

    fn reconciliation_membership(
        &self,
        rnn: &impl BinaryGpuStateSource,
        topology: &ModuleTopology,
    ) -> Option<HashSet<EntityKey>> {
        let required = topology
            .keys
            .iter()
            .filter(|key| state_for_key(rnn, key).is_some())
            .cloned()
            .collect::<HashSet<_>>();
        let new_slots = required
            .iter()
            .filter(|key| !self.slot_by_key.contains_key(*key))
            .count();
        let reusable_slots = self.free_slots.len()
            + self
                .slot_by_key
                .keys()
                .filter(|key| !required.contains(key))
                .count();
        let fits = self
            .next_slot
            .checked_add(new_slots.saturating_sub(reusable_slots))
            .is_some_and(|required_slots| required_slots <= self.capacity);
        fits.then_some(required)
    }

    fn can_apply_membership_delta(
        &self,
        rnn: &impl BinaryGpuStateSource,
        removed: Option<&EntityKey>,
        added: &EntityKey,
    ) -> bool {
        if state_for_key(rnn, added).is_none() || self.slot_by_key.contains_key(added) {
            return true;
        }
        let retired_slot = removed.is_some_and(|key| self.slot_by_key.contains_key(key));
        retired_slot || !self.free_slots.is_empty() || self.next_slot < self.capacity
    }

    /// Apply one already-preflighted ordered-membership edit. The caller drops
    /// the complete derived executor on any error, so a failed device write
    /// cannot expose a partially changed slot map on a later prediction.
    fn apply_membership_delta(
        &mut self,
        context: &GpuContext,
        rnn: &impl BinaryGpuStateSource,
        removed: Option<&EntityKey>,
        added: &EntityKey,
    ) -> Result<(u64, u64, u64)> {
        if let Some(removed) = removed {
            if let Some(slot) = self.slot_by_key.remove(removed) {
                self.free_slots.push(slot);
                self.free_slots
                    .sort_unstable_by(|left, right| right.cmp(left));
                self.free_slots.dedup();
            }
        }
        let Some(state) = state_for_key(rnn, added) else {
            return Ok((0, 1, 0));
        };
        if self.slot_by_key.contains_key(added) {
            return Ok((0, 1, 0));
        }
        let slot = match self.free_slots.pop() {
            Some(slot) => slot,
            None => {
                ensure!(
                    self.next_slot < self.capacity,
                    "binary-model prediction arena capacity changed after membership-delta preflight"
                );
                let slot = u32::try_from(self.next_slot)
                    .context("binary-model prediction arena state slot exceeds u32")?;
                self.next_slot += 1;
                slot
            }
        };
        let entity_bytes = Self::entity_bytes(self.layers, self.precision)? as u64;
        let mut scratch = PredictionStateUpload::new(self.precision, self.direct_pack);
        scratch.append(state, self.layers)?;
        let encoded = scratch.bytes();
        context.write_buffer(
            "binary-model incremental resident prediction membership patch",
            &self.buffer,
            u64::from(slot) * entity_bytes,
            &encoded,
        )?;
        self.slot_by_key.insert(added.clone(), slot);
        #[cfg(test)]
        maybe_fail_after_binary_reservation_patch_write()?;
        Ok((entity_bytes, 0, 1))
    }

    /// Make the derived arena represent exactly one complete prediction
    /// membership. Slots belonging only to removed candidates are recycled in
    /// ascending slot order before the bounded headroom grows. This keeps the
    /// common one-card-out/one-card-in Live cycle stable indefinitely instead
    /// of forcing a full multi-hundred-MiB rebuild every 256 replacements.
    fn reconcile_membership(
        &mut self,
        context: &GpuContext,
        rnn: &impl BinaryGpuStateSource,
        topology: &mut ModuleTopology,
        required: &HashSet<EntityKey>,
    ) -> Result<(u64, u64, u64)> {
        ensure!(
            self.layers == topology.layers,
            "binary-model prediction arena layer count changed"
        );
        let mut newly_free = Vec::new();
        self.slot_by_key.retain(|key, slot| {
            if required.contains(key) {
                true
            } else {
                newly_free.push(*slot);
                false
            }
        });
        self.free_slots.extend(newly_free);
        self.free_slots
            .sort_unstable_by(|left, right| right.cmp(left));
        self.free_slots.dedup();
        let entity_bytes = Self::entity_bytes(self.layers, self.precision)? as u64;
        let mut scratch = PredictionStateUpload::new(self.precision, self.direct_pack);
        let mut upload_bytes = 0u64;
        let mut hits = 0u64;
        let mut misses = 0u64;
        for (key, segment) in topology.keys.iter().zip(&mut topology.segments) {
            let Some(state) = state_for_key(rnn, key) else {
                segment.state_slot = 0;
                segment.has_state = 0;
                hits += 1;
                continue;
            };
            let slot = match self.slot_by_key.get(key).copied() {
                Some(slot) => {
                    hits += 1;
                    slot
                }
                None => {
                    let slot = match self.free_slots.pop() {
                        Some(slot) => slot,
                        None => {
                            ensure!(
                                self.next_slot < self.capacity,
                                "binary-model prediction arena capacity was not rebuilt before growth"
                            );
                            let slot = u32::try_from(self.next_slot)
                                .context("binary-model prediction arena state slot exceeds u32")?;
                            self.next_slot += 1;
                            slot
                        }
                    };
                    scratch.clear();
                    scratch.append(state, self.layers)?;
                    let encoded = scratch.bytes();
                    context.write_buffer(
                        "binary-model resident prediction membership patch",
                        &self.buffer,
                        u64::from(slot) * entity_bytes,
                        &encoded,
                    )?;
                    self.slot_by_key.insert(key.clone(), slot);
                    upload_bytes = upload_bytes.saturating_add(entity_bytes);
                    misses += 1;
                    #[cfg(test)]
                    maybe_fail_after_binary_reservation_patch_write()?;
                    slot
                }
            };
            segment.state_slot = slot;
            segment.has_state = 1;
        }
        Ok((upload_bytes, hits, misses))
    }

    fn assign(
        &mut self,
        context: &GpuContext,
        rnn: &impl BinaryGpuStateSource,
        topology: &mut ModuleTopology,
    ) -> Result<(u64, u64, u64)> {
        ensure!(
            self.layers == topology.layers,
            "binary-model prediction arena layer count changed"
        );
        let entity_bytes = Self::entity_bytes(self.layers, self.precision)?;
        let mut upload_bytes = 0u64;
        let mut hits = 0u64;
        let mut misses = 0u64;
        let mut scratch = PredictionStateUpload::new(self.precision, self.direct_pack);
        for (key, segment) in topology.keys.iter().zip(&mut topology.segments) {
            let Some(state) = state_for_key(rnn, key) else {
                segment.state_slot = 0;
                segment.has_state = 0;
                hits += 1;
                continue;
            };
            let slot = match self.slot_by_key.get(key).copied() {
                Some(slot) => {
                    hits += 1;
                    slot
                }
                None => {
                    let slot = match self.free_slots.pop() {
                        Some(slot) => slot,
                        None => {
                            ensure!(
                                self.next_slot < self.capacity,
                                "binary-model prediction arena capacity was not rebuilt before growth"
                            );
                            let slot = u32::try_from(self.next_slot)
                                .context("binary-model prediction arena state slot exceeds u32")?;
                            self.next_slot += 1;
                            slot
                        }
                    };
                    scratch.clear();
                    scratch.append(state, self.layers)?;
                    let encoded = scratch.bytes();
                    context.write_buffer(
                        "binary-model resident prediction state patch",
                        &self.buffer,
                        u64::from(slot) * entity_bytes as u64,
                        &encoded,
                    )?;
                    self.slot_by_key.insert(key.clone(), slot);
                    upload_bytes = upload_bytes.saturating_add(entity_bytes as u64);
                    misses += 1;
                    slot
                }
            };
            segment.state_slot = slot;
            segment.has_state = 1;
        }
        Ok((upload_bytes, hits, misses))
    }

    fn patch_existing(
        &mut self,
        context: &GpuContext,
        rnn: &impl BinaryGpuStateSource,
        key: &EntityKey,
    ) -> Result<u64> {
        let Some(slot) = self.slot_by_key.get(key).copied() else {
            return Ok(0);
        };
        let Some(state) = state_for_key(rnn, key) else {
            bail!("binary-model canonical recurrent state disappeared from a resident arena")
        };
        let mut values = PredictionStateUpload::new(self.precision, self.direct_pack);
        values.append(state, self.layers)?;
        let encoded = values.bytes();
        let bytes = Self::entity_bytes(self.layers, self.precision)? as u64;
        context.write_buffer(
            "binary-model resident prediction state answer patch",
            &self.buffer,
            u64::from(slot) * bytes,
            &encoded,
        )?;
        Ok(bytes)
    }

    /// Restore one derived slot after canonical CPU undo. A state that existed
    /// before the answer is uploaded in place; a state introduced by the
    /// answer is retired without disturbing unrelated slots.
    fn restore_after_undo(
        &mut self,
        context: &GpuContext,
        rnn: &impl BinaryGpuStateSource,
        key: &EntityKey,
    ) -> Result<u64> {
        if state_for_key(rnn, key).is_some() {
            return self.patch_existing(context, rnn, key);
        }
        if let Some(slot) = self.slot_by_key.remove(key) {
            self.free_slots.push(slot);
            self.free_slots
                .sort_unstable_by(|left, right| right.cmp(left));
            self.free_slots.dedup();
        }
        Ok(0)
    }

    fn resident_bytes(&self) -> u64 {
        (self.capacity * self.layers * FLAT_STATE_LAYER_ELEMENTS * self.precision.element_bytes())
            as u64
    }

    #[cfg(test)]
    fn read_slot(&self, context: &GpuContext, slot: u32) -> Result<Vec<f32>> {
        let bytes = Self::entity_bytes(self.layers, self.precision)? as u64;
        let readback = context.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rwkv-srs binary-model prediction-state diagnostic readback"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })?;
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rwkv-srs binary-model prediction-state diagnostic"),
            });
        encoder.copy_buffer_to_buffer(&self.buffer, u64::from(slot) * bytes, &readback, 0, bytes);
        let submission = context.queue.submit([encoder.finish()]);
        let (sender, receiver) = mpsc::sync_channel(1);
        readback
            .slice(..bytes)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        context
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .context("binary-model prediction-state diagnostic copy did not complete")?;
        receiver
            .recv()
            .context("binary-model prediction-state diagnostic callback was not invoked")?
            .context("binary-model prediction-state diagnostic mapping failed")?;
        let mapped = readback
            .slice(..bytes)
            .get_mapped_range()
            .context("binary-model prediction-state diagnostic mapping was unavailable")?;
        let values = decode_prediction_state_values(&mapped, self.precision)?;
        drop(mapped);
        readback.unmap();
        Ok(values)
    }
}

fn encode_prediction_state_values(values: &[f32], precision: PredictionStatePrecision) -> Vec<u8> {
    match precision {
        PredictionStatePrecision::F32 => bytemuck::cast_slice(values).to_vec(),
        PredictionStatePrecision::F16 => {
            // Runtime-detected SIMD where available, identical rounding and
            // a portable fallback. Avoid scalar conversion per cached value.
            let encoded = crate::state_precision::fp16_values(values);
            bytemuck::cast_slice(&encoded).to_vec()
        }
    }
}

#[cfg(test)]
fn decode_prediction_state_values(
    bytes: &[u8],
    precision: PredictionStatePrecision,
) -> Result<Vec<f32>> {
    match precision {
        PredictionStatePrecision::F32 => bytemuck::try_cast_slice::<u8, f32>(bytes)
            .map(Vec::from)
            .map_err(|error| anyhow!("malformed FP32 binary-model prediction state: {error:?}")),
        PredictionStatePrecision::F16 => bytemuck::try_cast_slice::<u8, f16>(bytes)
            .map(|values| values.iter().copied().map(f16::to_f32).collect())
            .map_err(|error| anyhow!("malformed FP16 binary-model prediction state: {error:?}")),
    }
}

#[cfg(test)]
fn quantize_prediction_state_values(values: &mut [f32], precision: PredictionStatePrecision) {
    if precision == PredictionStatePrecision::F16 {
        for value in values {
            *value = crate::state_precision::to_fp16(*value).to_f32();
        }
    }
}

fn flatten_state_into<'a>(
    state: impl Into<GpuModuleStateRef<'a>>,
    layers: usize,
    target: &mut [f32],
) -> Result<()> {
    flatten_state_layers_into(state.into().layers(), layers, target)
}

fn flatten_state_layers_into(
    state: (
        &[candle_core::Tensor],
        &[candle_core::Tensor],
        &[candle_core::Tensor],
    ),
    layers: usize,
    target: &mut [f32],
) -> Result<()> {
    ensure!(
        state.0.len() == layers && state.1.len() == layers && state.2.len() == layers,
        "binary-model GPU recurrent state has the wrong layer count"
    );
    ensure!(
        target.len() == layers * FLAT_STATE_LAYER_ELEMENTS,
        "binary-model GPU recurrent state target has the wrong size"
    );
    for layer in 0..layers {
        let base = layer * FLAT_STATE_LAYER_ELEMENTS;
        let time_shift = f32_tensor_data(&state.0[layer])?;
        let time_state = f32_tensor_data(&state.1[layer])?;
        let channel_shift = f32_tensor_data(&state.2[layer])?;
        ensure!(
            time_shift.as_slice()?.len() == CHANNELS,
            "invalid binary-model time shift"
        );
        ensure!(
            time_state.as_slice()?.len() == HEADS * HEAD_SIZE * HEAD_SIZE,
            "invalid binary-model WKV state"
        );
        ensure!(
            channel_shift.as_slice()?.len() == CHANNELS,
            "invalid binary-model channel shift"
        );
        target[base..base + CHANNELS].copy_from_slice(time_shift.as_slice()?);
        let matrix_base = base + CHANNELS;
        target[matrix_base..matrix_base + HEADS * HEAD_SIZE * HEAD_SIZE]
            .copy_from_slice(time_state.as_slice()?);
        let channel_base = matrix_base + HEADS * HEAD_SIZE * HEAD_SIZE;
        target[channel_base..channel_base + CHANNELS].copy_from_slice(channel_shift.as_slice()?);
    }
    Ok(())
}

fn native_state_from_flat(values: &[f32], layers: usize) -> Result<NativeRnnModuleState> {
    ensure!(
        values.len() == layers * FLAT_STATE_LAYER_ELEMENTS,
        "binary-model GPU recurrent readback has the wrong size"
    );
    let mut time_x_shift_b1c_by_layer = Vec::with_capacity(layers);
    let mut time_state_b1hkk_by_layer = Vec::with_capacity(layers);
    let mut channel_state_b1c_by_layer = Vec::with_capacity(layers);
    for layer in 0..layers {
        let base = layer * FLAT_STATE_LAYER_ELEMENTS;
        time_x_shift_b1c_by_layer.push(candle_core::Tensor::from_vec(
            values[base..base + CHANNELS].to_vec(),
            (1usize, 1usize, CHANNELS),
            &candle_core::Device::Cpu,
        )?);
        let matrix_base = base + CHANNELS;
        time_state_b1hkk_by_layer.push(candle_core::Tensor::from_vec(
            values[matrix_base..matrix_base + HEADS * HEAD_SIZE * HEAD_SIZE].to_vec(),
            (1usize, 1usize, HEADS, HEAD_SIZE, HEAD_SIZE),
            &candle_core::Device::Cpu,
        )?);
        let channel_base = matrix_base + HEADS * HEAD_SIZE * HEAD_SIZE;
        channel_state_b1c_by_layer.push(candle_core::Tensor::from_vec(
            values[channel_base..channel_base + CHANNELS].to_vec(),
            (1usize, 1usize, CHANNELS),
            &candle_core::Device::Cpu,
        )?);
    }
    Ok(NativeRnnModuleState {
        time_x_shift_b1c_by_layer,
        time_state_b1hkk_by_layer,
        channel_state_b1c_by_layer,
    })
}

struct GpuModuleBatch {
    topology: ModuleTopology,
    segment_buffer: wgpu::Buffer,
    row_buffer: wgpu::Buffer,
    state_buffer: wgpu::Buffer,
    scan: Option<ScanModuleGpuBatch>,
}

struct ScanModuleGpuBatch {
    plan: ScanModulePlan,
    permutation_buffer: wgpu::Buffer,
    row_metadata_buffer: wgpu::Buffer,
    transform_metadata_buffer: wgpu::Buffer,
    final_chunk_metadata_buffer: wgpu::Buffer,
    next_state_buffer: wgpu::Buffer,
}

struct ScanSharedBuffers {
    sequence_x: wgpu::Buffer,
    time_residual_x: wgpu::Buffer,
    r: wgpu::Buffer,
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    w: wgpu::Buffer,
    k_deformed: wgpu::Buffer,
    g: wgpu::Buffer,
    time_output: wgpu::Buffer,
    transforms_a: wgpu::Buffer,
    transforms_b: wgpu::Buffer,
}

impl GpuModuleBatch {
    fn successor_state_buffer(&self) -> &wgpu::Buffer {
        self.scan
            .as_ref()
            .map_or(&self.state_buffer, |scan| &scan.next_state_buffer)
    }
}

struct ExecutionOutput {
    probabilities: Vec<f64>,
    states: Vec<Vec<(EntityKey, NativeRnnModuleState)>>,
    resident_commit: Option<ResidentProcessCommit>,
}

/// Device-side successor state whose authoritative arena scatter is delayed
/// until the Python facade has published the matching result and history
/// metadata.
struct ResidentProcessCommit {
    modules: Vec<GpuModuleBatch>,
    plan: ProcessStateBatchPlan,
}

/// Readback is detached from publication so each model can prepare its own
/// canonical representation before releasing the authoritative GPU arenas.
struct ResidentProcessReadback {
    states: Vec<(EntityKey, FlatNativeRnnModuleState)>,
    bytes: u64,
}

fn validate_execution_output_shape(
    expected_probability_count: usize,
    mode: BinaryGpuBatchMode,
    resident_process: bool,
    probability_count: usize,
    state_module_count: usize,
    resident_states_empty: bool,
) -> Result<()> {
    ensure!(
        probability_count == expected_probability_count,
        "binary-model GPU returned {probability_count} probabilities for {expected_probability_count} outputs"
    );
    if mode.mutates_state() {
        ensure!(
            state_module_count == 5,
            "binary-model GPU returned the wrong recurrent module count"
        );
        ensure!(
            !resident_process || resident_states_empty,
            "resident binary-model GPU processing unexpectedly returned CPU recurrent state"
        );
    }
    Ok(())
}

impl BinaryGpuExecutor {
    fn scan_enabled(&self) -> Result<bool> {
        Ok(self.variable_row_scan)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_fused_prediction(
        &mut self,
        batch: &PreparedGpuBatch<'_>,
        row_count_u32: u32,
        feature_values: &[f32],
        topologies: Vec<ModuleTopology>,
        prepacked_state_slots: Option<Arc<[u32]>>,
        prediction_state_cache: PredictionStateCacheCall,
        mut topology_state_packing_ns: u128,
        prediction_state_cache_ns: u128,
        total_start: Instant,
    ) -> Result<ExecutionOutput> {
        let row_count = batch.rows.len();
        ensure!(
            batch.output_count == row_count,
            "fused binary-model prediction requires one output per model row"
        );
        ensure!(
            prediction_state_cache.buffers.len() == 5,
            "fused binary-model prediction requires five typed recurrent streams"
        );

        let slot_start = Instant::now();
        let state_slots = match prepacked_state_slots {
            Some(state_slots) => state_slots,
            None => Arc::<[u32]>::from(pack_prediction_state_slots(&topologies, row_count)?),
        };
        ensure!(
            state_slots.len() == row_count * 5,
            "binary-model fused prediction state-slot count changed"
        );
        topology_state_packing_ns =
            topology_state_packing_ns.saturating_add(slot_start.elapsed().as_nanos());

        let buffer_setup_start = Instant::now();
        // Half arithmetic already narrows each feature before use. Pack the
        // same values in bulk on the host, with trailing (not per-row) padding
        // so odd 275-coordinate rows still satisfy four-byte copy alignment.
        let half_features = self.half_prediction_features.then(|| {
            super::gpu::bulk_half_feature_upload(
                feature_values,
                feature_values.len().next_multiple_of(2),
            )
        });
        let feature_contents: &[u8] = match &half_features {
            Some(values) => bytemuck::cast_slice(values),
            None => bytemuck::cast_slice(feature_values),
        };
        let feature_upload_bytes = u64::try_from(feature_contents.len())
            .context("binary-model fused feature upload size exceeds u64")?;
        checked_storage_binding_size(
            &self.context,
            feature_upload_bytes,
            "binary-model fused feature rows",
        )?;
        let feature_buffer =
            self.context
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rwkv-srs binary-model fused feature rows"),
                    contents: feature_contents,
                    usage: wgpu::BufferUsages::STORAGE,
                })?;
        drop(half_features);
        let state_slot_bytes = state_slots
            .len()
            .checked_mul(std::mem::size_of::<u32>())
            .and_then(|bytes| u64::try_from(bytes).ok())
            .context("binary-model fused prediction state-slot bytes overflow")?;
        checked_storage_binding_size(
            &self.context,
            state_slot_bytes,
            "binary-model fused prediction state slots",
        )?;
        let state_slot_buffer =
            self.context
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rwkv-srs binary-model fused prediction state slots"),
                    contents: bytemuck::cast_slice(state_slots.as_ref()),
                    usage: wgpu::BufferUsages::STORAGE,
                })?;
        let probability_bytes = row_count
            .checked_mul(std::mem::size_of::<f32>())
            .and_then(|bytes| u64::try_from(bytes).ok())
            .context("binary-model fused probability buffer size overflow")?;
        checked_storage_binding_size(
            &self.context,
            probability_bytes,
            "binary-model fused probabilities",
        )?;
        let probability_buffer = self.context.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rwkv-srs binary-model fused probabilities"),
            size: probability_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })?;
        let readback_buffer = self.context.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rwkv-srs binary-model fused prediction readback"),
            size: probability_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })?;
        let buffer_setup_ns = buffer_setup_start.elapsed().as_nanos();

        let command_start = Instant::now();
        // Retain binary model's qualified precision/even-row selection. V5o masks a
        // duplicated final query, so odd arena partitions
        // can use the same weight-sharing benefit without changing their size.
        let shared_row_shape = row_count >= FUSED_ROW_BATCHED_MIN_ROWS
            && self.context.info.vendor == AMD_VENDOR_ID
            && match self.architecture {
                BinaryGpuArchitecture::V5o => self.v5o_shared_prediction,
            };
        // Prefer the already-qualified FP32 two-row kernel over a compact
        // single-row fallback if only the optional compact shared pipeline
        // failed to compile on an otherwise usable AMD adapter.
        let use_half_math = self.half_math_prediction_pipeline.is_some();
        let use_half_weights = use_half_math
            || self.uses_half_prediction_weights()
                && prefer_compact_prediction_matrices(
                    self.prediction_weight_precision_policy,
                    shared_row_shape,
                    self.fused_shared_half_weight_prediction_pipeline.is_some(),
                    self.fused_shared_prediction_pipeline.is_some(),
                );
        let use_shared_rows = use_half_math
            || shared_row_shape
                && if use_half_weights {
                    self.fused_shared_half_weight_prediction_pipeline.is_some()
                } else {
                    self.fused_shared_prediction_pipeline.is_some()
                };
        let pipeline = if use_half_math {
            self.half_math_prediction_pipeline
                .as_ref()
                .expect("checked half pipeline")
        } else if use_half_weights && use_shared_rows {
            self.fused_shared_half_weight_prediction_pipeline
                .as_ref()
                .context(
                "binary-model compact-weight shared-row prediction pipeline was not initialized",
            )?
        } else if use_half_weights {
            self.fused_half_weight_prediction_pipeline
                .as_ref()
                .context("binary-model compact-weight prediction pipeline was not initialized")?
        } else if use_shared_rows {
            self.fused_shared_prediction_pipeline
                .as_ref()
                .context("binary-model shared-row prediction pipeline was not initialized")?
        } else {
            self.fused_prediction_pipeline
                .as_ref()
                .context("binary-model fused prediction pipeline was not initialized")?
        };
        let dispatch_rows = if use_shared_rows {
            row_count.div_ceil(2)
        } else {
            row_count
        };
        let (row_x, row_y) = dispatch_shape(&self.context, dispatch_rows)?;
        let params = DispatchParams {
            row_count: row_count_u32,
            module_index: 0,
            layer_index: 0,
            local_layer: 0,
            layers: 0,
            segment_count: 0,
            dispatch_width: row_x,
            _pad1: 0,
        };
        let params_buffer = uniform_buffer(&self.context, "binary-model fused params", &params)?;
        let mut entries = vec![
            binding(0, &self.weight_buffer),
            binding(1, &self.metadata_buffer),
            binding(2, &feature_buffer),
            binding(9, &probability_buffer),
            binding(11, &prediction_state_cache.buffers[0]),
            binding(12, &prediction_state_cache.buffers[1]),
            binding(13, &prediction_state_cache.buffers[2]),
            binding(14, &prediction_state_cache.buffers[3]),
            binding(15, &prediction_state_cache.buffers[4]),
            binding(16, &state_slot_buffer),
        ];
        if use_half_math {
            entries.remove(0); // All prediction weights use the half binding.
        }
        if use_half_weights {
            entries.push(binding(
                17,
                self.half_weight_buffer
                    .as_ref()
                    .context("binary-model compact prediction weight buffer was not initialized")?,
            ));
        }
        let bind_group = self
            .context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rwkv-srs binary-model fused prediction bindings"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
        let params_group = params_group(
            &self.context,
            pipeline,
            "rwkv-srs binary-model fused prediction params",
            &params_buffer,
        );
        let mut encoder =
            self.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rwkv-srs binary-model fused prediction"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rwkv-srs binary-model fused observational prediction"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.set_bind_group(1, &params_group, &[]);
            pass.dispatch_workgroups(row_x, row_y, 1);
        }
        encoder.copy_buffer_to_buffer(
            &probability_buffer,
            0,
            &readback_buffer,
            0,
            probability_bytes,
        );
        let command_setup_ns = command_start.elapsed().as_nanos();

        let submit_start = Instant::now();
        let submission = self.context.queue.submit([encoder.finish()]);
        let (sender, receiver) = mpsc::sync_channel(1);
        readback_buffer
            .slice(..probability_bytes)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.context
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .context("binary-model fused prediction did not complete")?;
        receiver
            .recv()
            .context("binary-model fused prediction readback callback was not invoked")?
            .context("binary-model fused prediction readback failed")?;
        let submit_wait_ns = submit_start.elapsed().as_nanos();

        let readback_decode_start = Instant::now();
        let mapped = readback_buffer
            .slice(..probability_bytes)
            .get_mapped_range()
            .context("binary-model fused prediction readback mapping was unavailable")?;
        let raw_probabilities = bytemuck::try_cast_slice::<u8, f32>(&mapped).map_err(|error| {
            anyhow!("malformed binary-model fused probability readback: {error:?}")
        })?;
        self.architecture.validate_outputs(raw_probabilities)?;
        let probabilities = raw_probabilities
            .iter()
            .copied()
            .map(f64::from)
            .collect::<Vec<_>>();
        drop(mapped);
        readback_buffer.unmap();
        let readback_decode_ns = readback_decode_start.elapsed().as_nanos();

        validate_execution_output_shape(
            batch.output_count,
            BinaryGpuBatchMode::Predict,
            false,
            probabilities.len(),
            5,
            true,
        )?;

        #[cfg(test)]
        if FAIL_AFTER_EXECUTE.replace(false) {
            bail!("injected binary-model GPU post-execution failure");
        }

        let output_readback_bytes = probability_bytes;
        let total_ns = total_start
            .elapsed()
            .as_nanos()
            .saturating_add(batch.feature_preparation_ns);
        let transaction_transfer_bytes = feature_upload_bytes
            .saturating_add(prediction_state_cache.upload_bytes)
            .saturating_add(output_readback_bytes);
        self.profile.calls += 1;
        self.profile.prediction_calls += 1;
        self.profile.fused_prediction_calls += 1;
        self.profile.fused_shared_prediction_calls += u64::from(use_shared_rows);
        self.profile.fused_half_weight_prediction_calls += u64::from(use_half_weights);
        self.profile.rows += batch.public_rows as u64;
        self.profile.model_rows += row_count as u64;
        self.profile.max_dispatch_rows = self.profile.max_dispatch_rows.max(batch.public_rows);
        self.profile.feature_upload_bytes += feature_upload_bytes;
        self.profile.state_upload_bytes += prediction_state_cache.upload_bytes;
        self.profile.output_readback_bytes += output_readback_bytes;
        self.profile.peak_transaction_transfer_bytes = self
            .profile
            .peak_transaction_transfer_bytes
            .max(transaction_transfer_bytes);
        self.profile.feature_preparation_ns += batch.feature_preparation_ns;
        self.profile.topology_state_packing_ns += topology_state_packing_ns;
        self.profile.prediction_state_cache_ns += prediction_state_cache_ns;
        self.profile.buffer_setup_ns += buffer_setup_ns;
        self.profile.command_setup_ns += command_setup_ns;
        self.profile.submit_wait_ns += submit_wait_ns;
        self.profile.readback_decode_ns += readback_decode_ns;
        self.profile.total_ns += total_ns;
        self.profile.prediction_state_cache_hits += prediction_state_cache.hits;
        self.profile.prediction_state_cache_misses += prediction_state_cache.misses;
        self.profile.last_mode = BinaryGpuBatchMode::Predict.name();
        self.profile.last_rows = batch.public_rows;
        self.profile.last_model_rows = row_count;
        self.profile.last_feature_upload_bytes = feature_upload_bytes;
        self.profile.last_state_upload_bytes = prediction_state_cache.upload_bytes;
        self.profile.last_state_readback_bytes = 0;
        self.profile.last_output_readback_bytes = output_readback_bytes;
        self.profile.last_feature_preparation_ns = batch.feature_preparation_ns;
        self.profile.last_topology_state_packing_ns = topology_state_packing_ns;
        self.profile.last_prediction_state_cache_ns = prediction_state_cache_ns;
        self.profile.last_buffer_setup_ns = buffer_setup_ns;
        self.profile.last_command_setup_ns = command_setup_ns;
        self.profile.last_submit_wait_ns = submit_wait_ns;
        self.profile.last_readback_decode_ns = readback_decode_ns;
        self.profile.last_total_ns = total_ns;
        self.profile.last_prediction_state_cache_hits = prediction_state_cache.hits;
        self.profile.last_prediction_state_cache_misses = prediction_state_cache.misses;
        self.profile.last_prediction_state_resident_bytes = prediction_state_cache.resident_bytes;
        self.profile.last_fused_prediction = true;
        self.profile.last_fused_shared_prediction = use_shared_rows;
        self.profile.last_fused_half_weight_prediction = use_half_weights;
        self.profile.last_associative_scan = false;
        self.profile.last_scan_chunk_reviews = 0;
        self.profile.last_max_scan_transforms = 0;

        Ok(ExecutionOutput {
            probabilities,
            states: vec![Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            resident_commit: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_associative_scan_module(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        hidden_buffer: &wgpu::Buffer,
        v0_buffer: &wgpu::Buffer,
        shared: &ScanSharedBuffers,
        module: &GpuModuleBatch,
        module_index: usize,
        local_layers: std::ops::Range<usize>,
        row_count: usize,
        mode: BinaryGpuBatchMode,
        timestamp_profile: &mut Option<GpuTimestampProfile>,
    ) -> Result<()> {
        let pipelines = self
            .associative_scan
            .as_ref()
            .context("binary-model associative-scan pipelines are unavailable")?;
        let scan = module
            .scan
            .as_ref()
            .context("binary-model associative-scan module plan is missing")?;
        let topology_params = ScanTopologyParams {
            row_count: u32::try_from(row_count)
                .context("binary-model scan row count exceeds u32")?,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let topology_params_buffer = uniform_buffer(
            &self.context,
            "binary-model scan topology params",
            &topology_params,
        )?;
        let topology_group = self
            .context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rwkv-srs binary-model scan topology"),
                layout: &pipelines.topology_bind_group_layout,
                entries: &[
                    binding(0, hidden_buffer),
                    binding(1, &shared.sequence_x),
                    binding(2, &scan.permutation_buffer),
                    binding(3, &topology_params_buffer),
                ],
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rwkv-srs gather binary-model scan topology"),
                timestamp_writes: GpuTimestampProfile::pass_writes(
                    timestamp_profile,
                    GpuTimestampStage::TopologyGather,
                )?,
            });
            pass.set_pipeline(&pipelines.gather);
            pass.set_bind_group(0, &topology_group, &[]);
            pass.dispatch_workgroups(
                u32::try_from((row_count * CHANNELS).div_ceil(256))
                    .context("binary-model scan gather dispatch exceeds u32")?,
                1,
                1,
            );
        }

        let carry_bytes = checked_buffer_bytes(row_count, CHANNELS, "scan first-layer carry")?;
        let carry_offset = {
            scan_carry_stride(
                carry_bytes,
                self.context.limits.min_storage_buffer_offset_alignment,
            )? * module_index as u64
        };
        let module_group = self
            .context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rwkv-srs binary-model associative scan module"),
                layout: &pipelines.module_bind_group_layout,
                entries: &[
                    binding(0, &self.weight_buffer),
                    binding(1, &self.metadata_buffer),
                    binding(2, &shared.sequence_x),
                    binding(3, &shared.time_residual_x),
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: v0_buffer,
                            offset: carry_offset,
                            size: std::num::NonZeroU64::new(carry_bytes),
                        }),
                    },
                    binding(5, &shared.r),
                    binding(6, &shared.k),
                    binding(7, &shared.v),
                    binding(8, &shared.w),
                    binding(9, &shared.k_deformed),
                    binding(10, &shared.g),
                    binding(11, &shared.time_output),
                    binding(12, &module.state_buffer),
                    binding(13, &scan.row_metadata_buffer),
                    binding(14, &scan.transform_metadata_buffer),
                    binding(15, &scan.final_chunk_metadata_buffer),
                    binding(16, &shared.transforms_a),
                    binding(17, &shared.transforms_b),
                    binding(18, &scan.next_state_buffer),
                ],
            });
        let use_fused_rows = row_count >= FUSED_ROW_BATCHED_MIN_ROWS;
        for local_layer in local_layers {
            let base_params = ScanDispatchParams {
                row_count: u32::try_from(row_count).context("binary-model scan rows exceed u32")?,
                layer_index: u32::try_from(self.layer_offsets[module_index] + local_layer)
                    .context("binary-model scan layer index exceeds u32")?,
                local_layer: u32::try_from(local_layer)
                    .context("binary-model scan local layer exceeds u32")?,
                layers: u32::try_from(module.topology.layers)
                    .context("binary-model scan layer count exceeds u32")?,
                scan_offset: 0,
                scan_source_b: 0,
                transform_count: u32::try_from(scan.plan.transform_metadata.len())
                    .context("binary-model scan transform count exceeds u32")?,
                final_chunk_count: u32::try_from(scan.plan.final_chunk_metadata.len())
                    .context("binary-model scan final chunk count exceeds u32")?,
            };
            let mut encode_dispatch = |encoder: &mut wgpu::CommandEncoder,
                                       pipeline: &wgpu::ComputePipeline,
                                       params: &ScanDispatchParams,
                                       workgroups: usize,
                                       label: &'static str,
                                       stage: GpuTimestampStage|
             -> Result<()> {
                let params_buffer = uniform_buffer(&self.context, label, params)?;
                let params_group =
                    self.context
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some(label),
                            layout: &pipelines.dispatch_bind_group_layout,
                            entries: &[binding(0, &params_buffer)],
                        });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes: GpuTimestampProfile::pass_writes(timestamp_profile, stage)?,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &module_group, &[]);
                pass.set_bind_group(1, &params_group, &[]);
                pass.dispatch_workgroups(
                    u32::try_from(workgroups).context("binary-model scan dispatch exceeds u32")?,
                    if pipelines.independent_replay_heads
                        && matches!(stage, GpuTimestampStage::Replay)
                    {
                        HEADS as u32
                    } else {
                        1
                    },
                    1,
                );
                Ok(())
            };
            encode_dispatch(
                encoder,
                if use_fused_rows {
                    &pipelines.prepare_layer_fused_rows
                } else {
                    &pipelines.prepare_layer
                },
                &base_params,
                if use_fused_rows {
                    row_count.div_ceil(2)
                } else {
                    row_count
                },
                "rwkv-srs prepare binary-model scan layer",
                GpuTimestampStage::PrepareLayer,
            )?;
            if !scan.plan.transform_metadata.is_empty() {
                encode_dispatch(
                    encoder,
                    if mode == BinaryGpuBatchMode::StateOnly {
                        &pipelines.build_transforms_state_only
                    } else {
                        &pipelines.build_transforms
                    },
                    &base_params,
                    scan.plan.transform_metadata.len(),
                    "rwkv-srs build binary-model scan transforms",
                    GpuTimestampStage::BuildTransforms,
                )?;
            }
            let mut scan_source_b = false;
            let mut scan_offset = 1usize;
            while scan_offset < scan.plan.max_transform_run {
                let scan_params = ScanDispatchParams {
                    scan_offset: u32::try_from(scan_offset)
                        .context("binary-model scan offset exceeds u32")?,
                    scan_source_b: u32::from(scan_source_b),
                    ..base_params
                };
                encode_dispatch(
                    encoder,
                    &pipelines.scan_transforms,
                    &scan_params,
                    scan.plan.transform_metadata.len(),
                    "rwkv-srs parallel binary-model associative scan",
                    GpuTimestampStage::ScanTransforms,
                )?;
                scan_source_b = !scan_source_b;
                scan_offset *= 2;
            }
            let replay_params = ScanDispatchParams {
                scan_source_b: u32::from(scan_source_b),
                ..base_params
            };
            encode_dispatch(
                encoder,
                if mode == BinaryGpuBatchMode::StateOnly {
                    &pipelines.replay_chunks_state_only
                } else {
                    &pipelines.replay_chunks
                },
                &replay_params,
                scan.plan.final_chunk_metadata.len(),
                "rwkv-srs replay binary-model scan chunks",
                GpuTimestampStage::Replay,
            )?;
            encode_dispatch(
                encoder,
                &pipelines.finish_time,
                &base_params,
                row_count,
                "rwkv-srs finish binary-model scan time mixer",
                GpuTimestampStage::FinishTime,
            )?;
            encode_dispatch(
                encoder,
                if use_fused_rows {
                    &pipelines.finish_channel_fused_rows
                } else {
                    &pipelines.finish_channel
                },
                &base_params,
                if use_fused_rows {
                    row_count.div_ceil(4)
                } else {
                    row_count
                },
                "rwkv-srs finish binary-model scan channel mixer",
                GpuTimestampStage::FinishChannel,
            )?;
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rwkv-srs scatter binary-model scan topology"),
                timestamp_writes: GpuTimestampProfile::pass_writes(
                    timestamp_profile,
                    GpuTimestampStage::TopologyScatter,
                )?,
            });
            pass.set_pipeline(&pipelines.scatter);
            pass.set_bind_group(0, &topology_group, &[]);
            pass.dispatch_workgroups(
                u32::try_from((row_count * CHANNELS).div_ceil(256))
                    .context("binary-model scan scatter dispatch exceeds u32")?,
                1,
                1,
            );
        }
        Ok(())
    }

    fn execute(
        &mut self,
        rnn: &impl BinaryGpuStateSource,
        batch: &PreparedGpuBatch<'_>,
        mode: BinaryGpuBatchMode,
        resident_process: bool,
        reserved_prediction: Option<ReservedPredictionExecution>,
    ) -> Result<ExecutionOutput> {
        let total_start = Instant::now();
        ensure!(
            reserved_prediction.is_none() || mode == BinaryGpuBatchMode::Predict,
            "a reserved binary-model prediction plan cannot execute a mutating batch"
        );
        if batch.rows.is_empty() {
            return Ok(ExecutionOutput {
                probabilities: Vec::new(),
                states: vec![Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()],
                resident_commit: None,
            });
        }
        let topology_start = Instant::now();
        let (mut topologies, reserved_prediction_cache, reserved_state_slots) =
            if let Some(reserved) = reserved_prediction {
                ensure!(
                    (reserved.topologies.len() == 5 || reserved.state_slots.is_some())
                        && reserved.cache.buffers.len() == 5,
                    "binary-model reserved prediction plan is incomplete"
                );
                (
                    reserved.topologies,
                    Some(reserved.cache),
                    reserved.state_slots,
                )
            } else {
                let mut topologies = Vec::with_capacity(5);
                for module in 0..5 {
                    topologies.push(ModuleTopology::build(
                        rnn,
                        &batch.rows,
                        module,
                        self.layer_counts[module],
                        mode,
                        resident_process,
                    )?);
                }
                (topologies, None, None)
            };
        let resident_process_plan = if resident_process {
            Some(self.prepare_resident_process_state(rnn, &mut topologies)?)
        } else {
            None
        };
        let topology_state_packing_ns = topology_start.elapsed().as_nanos();
        let prediction_state_cache_start = Instant::now();
        let prediction_state_cache = if let Some(cache) = reserved_prediction_cache {
            cache
        } else if mode == BinaryGpuBatchMode::Predict {
            self.prepare_prediction_state(rnn, &mut topologies)?
        } else {
            PredictionStateCacheCall::default()
        };
        let prediction_state_cache_ns = prediction_state_cache_start.elapsed().as_nanos();

        self.execute_backbone(
            batch,
            mode,
            topologies,
            resident_process_plan,
            prediction_state_cache,
            reserved_state_slots,
            topology_state_packing_ns,
            prediction_state_cache_ns,
            total_start,
        )
    }

    /// Execute a validated neural topology without owning either model's
    /// deterministic features or canonical state maps. binary model and V5o use the
    /// same uploads, numerical shaders, readback checks, and staged successors.
    #[allow(clippy::too_many_arguments)]
    fn execute_backbone(
        &mut self,
        batch: &PreparedGpuBatch<'_>,
        mode: BinaryGpuBatchMode,
        topologies: Vec<ModuleTopology>,
        resident_process_plan: Option<ProcessStateBatchPlan>,
        prediction_state_cache: PredictionStateCacheCall,
        reserved_state_slots: Option<Arc<[u32]>>,
        topology_state_packing_ns: u128,
        prediction_state_cache_ns: u128,
        total_start: Instant,
    ) -> Result<ExecutionOutput> {
        let row_count = batch.rows.len();
        ensure!(
            row_count > 0,
            "GPU backbone requires at least one model row"
        );
        let row_count_u32 = u32::try_from(row_count).context("GPU model-row count exceeds u32")?;
        let feature_values = &batch.feature_values;
        let width = self.architecture.feature_width();
        ensure!(
            feature_values.len() == row_count.saturating_mul(width),
            "{} GPU feature-row layout changed",
            self.architecture.name()
        );
        let feature_bytes = checked_buffer_bytes(row_count, width, "binary feature rows")?;
        checked_storage_binding_size(&self.context, feature_bytes, "binary feature rows")?;
        let resident_process = resident_process_plan.is_some();
        let use_associative_scan = resident_process
            && self.scan_enabled()?
            && row_count >= V5O_SCAN_MIN_MODEL_ROWS
            && self.associative_scan.is_some();
        let scan_chunk_reviews = use_associative_scan
            .then(configured_scan_chunk_reviews)
            .transpose()?
            .map(|configured| {
                scan_chunk_reviews_for_batch(configured, row_count, self.compose_scan_prefixes)
            })
            .unwrap_or(0);

        if mode == BinaryGpuBatchMode::Predict && self.has_fused_prediction_pipeline() {
            return self.execute_fused_prediction(
                batch,
                row_count_u32,
                feature_values,
                topologies,
                reserved_state_slots,
                prediction_state_cache,
                topology_state_packing_ns,
                prediction_state_cache_ns,
                total_start,
            );
        }
        if mode == BinaryGpuBatchMode::Predict {
            self.profile.fused_prediction_fallback_calls += 1;
        }

        let commit_rows = batch
            .rows
            .iter()
            .map(|row| u32::from(row.commit))
            .collect::<Vec<_>>();
        let output_slots = batch
            .rows
            .iter()
            .map(|row| row.output_slot)
            .collect::<Vec<_>>();
        let row_metadata_bytes = checked_buffer_bytes(row_count, 1, "binary-model row metadata")?;
        checked_storage_binding_size(
            &self.context,
            row_metadata_bytes,
            "binary-model row commit flags",
        )?;
        checked_storage_binding_size(
            &self.context,
            row_metadata_bytes,
            "binary-model output slots",
        )?;

        let buffer_setup_start = Instant::now();
        let feature_buffer =
            self.context
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rwkv-srs binary-model feature rows"),
                    contents: bytemuck::cast_slice(feature_values),
                    usage: wgpu::BufferUsages::STORAGE,
                })?;
        let hidden_size = checked_buffer_bytes(row_count, CHANNELS, "binary-model hidden rows")?;
        let hidden_buffer = self.context.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rwkv-srs binary-model hidden rows"),
            size: checked_storage_binding_size(
                &self.context,
                hidden_size,
                "binary-model hidden rows",
            )?,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })?;
        let carry_stride = if use_associative_scan {
            scan_carry_stride(
                hidden_size,
                self.context.limits.min_storage_buffer_offset_alignment,
            )?
        } else {
            hidden_size
        };
        let v0_buffer = self.context.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rwkv-srs binary-model v0 rows"),
            size: checked_storage_binding_size(
                &self.context,
                carry_stride
                    .checked_mul(self.architecture.v0_streams() as u64)
                    .context("GPU v0 size overflow")?,
                "binary v0 rows",
            )?,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })?;
        let commit_buffer = self
            .context
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rwkv-srs binary-model row commit flags"),
                contents: bytemuck::cast_slice(&commit_rows),
                usage: wgpu::BufferUsages::STORAGE,
            })?;
        let output_slot_buffer =
            self.context
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rwkv-srs binary-model output slots"),
                    contents: bytemuck::cast_slice(&output_slots),
                    usage: wgpu::BufferUsages::STORAGE,
                })?;
        let probability_values = batch.output_count.max(1);
        let probability_bytes = probability_values
            .checked_mul(std::mem::size_of::<f32>())
            .context("binary-model GPU probability buffer size overflow")?;
        checked_storage_binding_size(
            &self.context,
            probability_bytes as u64,
            "binary-model probabilities",
        )?;
        let probability_buffer = self.context.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rwkv-srs binary-model probabilities"),
            size: probability_bytes as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })?;

        let mut modules = Vec::with_capacity(5);
        let mut maximum_scan_transforms = 0usize;
        for (module_index, topology) in topologies.into_iter().enumerate() {
            let segment_bytes = topology
                .segments
                .len()
                .checked_mul(std::mem::size_of::<SegmentMeta>())
                .and_then(|bytes| u64::try_from(bytes).ok())
                .context("binary-model segment metadata size overflow")?;
            checked_storage_binding_size(
                &self.context,
                segment_bytes,
                "binary-model segment metadata",
            )?;
            let segment_row_bytes = topology
                .segment_rows
                .len()
                .checked_mul(std::mem::size_of::<u32>())
                .and_then(|bytes| u64::try_from(bytes).ok())
                .context("binary-model segment-row size overflow")?;
            checked_storage_binding_size(
                &self.context,
                segment_row_bytes,
                "binary-model segment rows",
            )?;
            let segment_buffer =
                self.context
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("rwkv-srs binary-model segment metadata"),
                        contents: bytemuck::cast_slice(&topology.segments),
                        usage: wgpu::BufferUsages::STORAGE,
                    })?;
            let row_buffer =
                self.context
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("rwkv-srs binary-model segment rows"),
                        contents: bytemuck::cast_slice(&topology.segment_rows),
                        usage: wgpu::BufferUsages::STORAGE,
                    })?;
            let state_buffer = if mode == BinaryGpuBatchMode::Predict {
                prediction_state_cache.buffers[module_index].clone()
            } else {
                let state_bytes = topology.state_bytes();
                checked_storage_binding_size(
                    &self.context,
                    state_bytes as u64,
                    "binary-model recurrent states",
                )?;
                if resident_process {
                    // WebGPU initializes new buffers to zero. Resident gathers
                    // and compact host-miss transfers overwrite every state
                    // slot that already existed; untouched cold-start slots
                    // intentionally retain that zero state.
                    self.context.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("rwkv-srs binary-model transaction recurrent states"),
                        size: state_bytes as u64,
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_SRC
                            | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })?
                } else {
                    self.context
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("rwkv-srs binary-model transaction recurrent states"),
                            contents: bytemuck::cast_slice(&topology.state_values),
                            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                        })?
                }
            };
            let scan = if use_associative_scan {
                let plan = if self.variable_row_scan {
                    ScanModulePlan::build_layout(&topology, batch, mode, scan_chunk_reviews, true)?
                } else {
                    ScanModulePlan::build(&topology, batch, mode, scan_chunk_reviews)?
                };
                maximum_scan_transforms =
                    maximum_scan_transforms.max(plan.transform_metadata.len());
                let permutation_buffer =
                    self.context
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("rwkv-srs binary-model scan row permutation"),
                            contents: bytemuck::cast_slice(&plan.sequence_to_original),
                            usage: wgpu::BufferUsages::STORAGE,
                        })?;
                let row_metadata_buffer =
                    self.context
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("rwkv-srs binary-model scan row metadata"),
                            contents: bytemuck::cast_slice(&plan.row_metadata),
                            usage: wgpu::BufferUsages::STORAGE,
                        })?;
                let transform_metadata_buffer = storage_buffer_init_or_zero(
                    &self.context,
                    "rwkv-srs binary-model scan transform metadata",
                    &plan.transform_metadata,
                )?;
                let final_chunk_metadata_buffer = storage_buffer_init_or_zero(
                    &self.context,
                    "rwkv-srs binary-model scan final-chunk metadata",
                    &plan.final_chunk_metadata,
                )?;
                let state_bytes = topology.state_bytes() as u64;
                let next_state_buffer = self.context.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("rwkv-srs binary-model scan successor recurrent states"),
                    size: state_bytes,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })?;
                Some(ScanModuleGpuBatch {
                    plan,
                    permutation_buffer,
                    row_metadata_buffer,
                    transform_metadata_buffer,
                    final_chunk_metadata_buffer,
                    next_state_buffer,
                })
            } else {
                None
            };
            modules.push(GpuModuleBatch {
                topology,
                segment_buffer,
                row_buffer,
                state_buffer,
                scan,
            });
        }
        let scan_shared = if use_associative_scan {
            let hidden_bytes = hidden_size;
            let transform_values = maximum_scan_transforms
                .max(1)
                .checked_mul(SCAN_TRANSFORM_ELEMENTS)
                .context("binary-model scan transform buffer size overflow")?;
            let transform_bytes = transform_values
                .checked_mul(std::mem::size_of::<f32>())
                .context("binary-model scan transform byte size overflow")?
                as u64;
            checked_storage_binding_size(
                &self.context,
                transform_bytes,
                "binary-model scan transforms",
            )?;
            let transient = |label: &'static str| {
                self.context.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: hidden_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                })
            };
            Some(ScanSharedBuffers {
                sequence_x: transient("rwkv-srs binary-model scan sequence rows")?,
                time_residual_x: transient("rwkv-srs binary-model scan time residuals")?,
                r: transient("rwkv-srs binary-model scan r rows")?,
                k: transient("rwkv-srs binary-model scan k rows")?,
                v: transient("rwkv-srs binary-model scan v rows")?,
                w: transient("rwkv-srs binary-model scan w rows")?,
                k_deformed: transient("rwkv-srs binary-model scan deformed-k rows")?,
                g: transient("rwkv-srs binary-model scan g rows")?,
                time_output: transient("rwkv-srs binary-model scan time outputs")?,
                transforms_a: self.context.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("rwkv-srs binary-model scan transforms A"),
                    size: transform_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                })?,
                transforms_b: self.context.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("rwkv-srs binary-model scan transforms B"),
                    size: transform_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                })?,
            })
        } else {
            None
        };
        let validation_buffer = resident_process.then(|| {
            self.context
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rwkv-srs binary-model recurrent validation flags"),
                    contents: bytemuck::cast_slice(&[0u32; 5]),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                })
        });
        let validation_buffer = validation_buffer.transpose()?;
        let mut timestamp_profile = if self.profile.shader_stages.is_some() {
            let segments = stage_profile::execution_segments(
                self.architecture,
                self.layer_counts,
                &modules,
                resident_process_plan.as_ref(),
                use_associative_scan,
                batch.output_count != 0,
            )?;
            GpuTimestampProfile::new_enabled(&self.context, segments, true)?
        } else {
            None
        };
        let buffer_setup_ns = buffer_setup_start.elapsed().as_nanos();

        let command_start = Instant::now();
        let mut encoder =
            self.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rwkv-srs binary-model transaction"),
                });
        let (row_x, row_y) = dispatch_shape(&self.context, row_count)?;
        let feature_params = DispatchParams {
            row_count: row_count_u32,
            module_index: 0,
            layer_index: 0,
            local_layer: 0,
            layers: 0,
            segment_count: 0,
            dispatch_width: row_x,
            _pad1: 0,
        };
        let feature_params_buffer = uniform_buffer(
            &self.context,
            "binary-model feature params",
            &feature_params,
        )?;
        let feature_group = self
            .context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rwkv-srs binary-model feature bindings"),
                layout: &self.feature_pipeline.get_bind_group_layout(0),
                entries: &[
                    binding(0, &self.weight_buffer),
                    binding(1, &self.metadata_buffer),
                    binding(2, &feature_buffer),
                    binding(3, &hidden_buffer),
                ],
            });
        let feature_params_group = params_group(
            &self.context,
            &self.feature_pipeline,
            "rwkv-srs binary-model feature params",
            &feature_params_buffer,
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rwkv-srs binary-model feature projection"),
                timestamp_writes: GpuTimestampProfile::pass_writes(
                    &mut timestamp_profile,
                    GpuTimestampStage::FeatureEncoding,
                )?,
            });
            pass.set_pipeline(&self.feature_pipeline);
            pass.set_bind_group(0, &feature_group, &[]);
            pass.set_bind_group(1, &feature_params_group, &[]);
            pass.dispatch_workgroups(row_x, row_y, 1);
        }

        if let Some(resident) = resident_process_plan.as_ref() {
            for (module_index, (module, plan)) in modules.iter().zip(&resident.modules).enumerate()
            {
                let state_stride = module.topology.layers * FLAT_STATE_LAYER_ELEMENTS;
                if let (Some(host), Some(transfers)) =
                    (&plan.host_buffer, &plan.host_transfer_buffer)
                {
                    dispatch_arena_transfer(
                        &mut encoder,
                        &self.context,
                        &self.gather_arena_pipeline,
                        "rwkv-srs gather binary-model resident host-state misses",
                        host,
                        &module.state_buffer,
                        transfers,
                        state_stride,
                        plan.plan.host_transfers.len(),
                        module_index,
                        false,
                        &mut timestamp_profile,
                        GpuTimestampStage::StateTransfer,
                    )?;
                }
                for shard in &plan.shards {
                    dispatch_arena_transfer(
                        &mut encoder,
                        &self.context,
                        &self.gather_arena_pipeline,
                        "rwkv-srs gather binary-model resident process state",
                        &shard.state_buffer,
                        &module.state_buffer,
                        &shard.transfer_buffer,
                        state_stride,
                        shard.gather_count,
                        module_index,
                        self.state_precision.half_stream(module_index),
                        &mut timestamp_profile,
                        GpuTimestampStage::StateTransfer,
                    )?;
                }
            }
        }

        if let Some(shared) = scan_shared.as_ref() {
            // A query-only entity has no last answer to overwrite its shift
            // vectors. Preserve its initial state, after resident gathers.
            for module in &modules {
                let scan = module.scan.as_ref().expect("prepared scan module");
                if scan.plan.preserve_initial_successor {
                    encoder.copy_buffer_to_buffer(
                        &module.state_buffer,
                        0,
                        &scan.next_state_buffer,
                        0,
                        module.topology.state_bytes() as u64,
                    );
                }
            }
            for (module_index, layers) in self.architecture.scan_layer_schedule(self.layer_counts) {
                self.encode_associative_scan_module(
                    &mut encoder,
                    &hidden_buffer,
                    &v0_buffer,
                    shared,
                    &modules[module_index],
                    module_index,
                    layers,
                    row_count,
                    mode,
                    &mut timestamp_profile,
                )?;
            }
        } else {
            let module_groups: Vec<_> = modules
                .iter()
                .map(|module| {
                    let segment_count = module.topology.segments.len();
                    let (segment_x, segment_y) = dispatch_shape(&self.context, segment_count)?;
                    let group = self
                        .context
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("rwkv-srs binary-model module bindings"),
                            layout: &self.module_pipeline.get_bind_group_layout(0),
                            entries: &[
                                binding(0, &self.weight_buffer),
                                binding(1, &self.metadata_buffer),
                                binding(3, &hidden_buffer),
                                binding(4, &v0_buffer),
                                binding(5, &module.segment_buffer),
                                binding(6, &module.row_buffer),
                                binding(7, &commit_buffer),
                                binding(8, &module.state_buffer),
                            ],
                        });
                    Ok((group, segment_x, segment_y, segment_count))
                })
                .collect::<Result<_>>()?;
            for (module_index, local_layer) in self.architecture.layer_schedule(self.layer_counts) {
                let (module_group, segment_x, segment_y, segment_count) =
                    &module_groups[module_index];
                let params = DispatchParams {
                    row_count: row_count_u32,
                    module_index: module_index as u32,
                    layer_index: u32::try_from(self.layer_offsets[module_index] + local_layer)
                        .context("binary-model GPU layer index exceeds u32")?,
                    local_layer: local_layer as u32,
                    layers: self.layer_counts[module_index] as u32,
                    segment_count: *segment_count as u32,
                    dispatch_width: *segment_x,
                    _pad1: u32::from(self.state_precision.half_stream(module_index)),
                };
                let params_buffer =
                    uniform_buffer(&self.context, "binary-model module params", &params)?;
                let params_group = params_group(
                    &self.context,
                    &self.module_pipeline,
                    "rwkv-srs binary-model module params",
                    &params_buffer,
                );
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rwkv-srs binary-model recurrent layer"),
                    timestamp_writes: GpuTimestampProfile::pass_writes(
                        &mut timestamp_profile,
                        GpuTimestampStage::RecurrentLayer,
                    )?,
                });
                pass.set_pipeline(&self.module_pipeline);
                pass.set_bind_group(0, module_group, &[]);
                pass.set_bind_group(1, &params_group, &[]);
                pass.dispatch_workgroups(*segment_x, *segment_y, 1);
            }
        }

        if let Some(validation) = validation_buffer.as_ref() {
            for (module_index, module) in modules.iter().enumerate() {
                dispatch_state_validation(
                    &mut encoder,
                    &self.context,
                    &self.validate_state_pipeline,
                    module.successor_state_buffer(),
                    validation,
                    module.topology.layers * FLAT_STATE_LAYER_ELEMENTS,
                    module.topology.state_slots,
                    module_index,
                    self.state_precision.half_stream(module_index),
                    &mut timestamp_profile,
                )?;
            }
        }

        if batch.output_count != 0 {
            let head_params = DispatchParams {
                row_count: row_count_u32,
                module_index: 0,
                layer_index: 0,
                local_layer: 0,
                layers: 0,
                segment_count: 0,
                dispatch_width: row_x,
                _pad1: 0,
            };
            let head_params_buffer =
                uniform_buffer(&self.context, "binary-model head params", &head_params)?;
            let head_group = self
                .context
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("rwkv-srs binary-model head bindings"),
                    layout: &self.head_pipeline.get_bind_group_layout(0),
                    entries: &[
                        binding(0, &self.weight_buffer),
                        binding(1, &self.metadata_buffer),
                        binding(3, &hidden_buffer),
                        binding(9, &probability_buffer),
                        binding(10, &output_slot_buffer),
                    ],
                });
            let head_params_group = params_group(
                &self.context,
                &self.head_pipeline,
                "rwkv-srs binary-model head params",
                &head_params_buffer,
            );
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rwkv-srs binary-model probability head"),
                timestamp_writes: GpuTimestampProfile::pass_writes(
                    &mut timestamp_profile,
                    GpuTimestampStage::OutputHeads,
                )?,
            });
            pass.set_pipeline(&self.head_pipeline);
            pass.set_bind_group(0, &head_group, &[]);
            pass.set_bind_group(1, &head_params_group, &[]);
            pass.dispatch_workgroups(row_x, row_y, 1);
        }

        let output_copy_bytes = batch.output_count * std::mem::size_of::<f32>();
        let state_copy_bytes = if mode.mutates_state() && !resident_process {
            modules
                .iter()
                .map(|module| module.topology.state_bytes())
                .sum()
        } else {
            0usize
        };
        let validation_copy_bytes = if resident_process {
            5 * std::mem::size_of::<u32>()
        } else {
            0
        };
        let readback_bytes = output_copy_bytes
            .checked_add(state_copy_bytes)
            .and_then(|bytes| bytes.checked_add(validation_copy_bytes))
            .context("binary-model GPU readback size overflow")?;
        if let Some(profile) = &timestamp_profile {
            profile.validate_complete()?;
        }
        let timestamp_bytes = timestamp_profile
            .as_ref()
            .map_or(0, GpuTimestampProfile::bytes);
        let (timestamp_offset, mapped_bytes) =
            stage_profile::readback_layout(readback_bytes, timestamp_bytes)?;
        ensure!(
            mapped_bytes as u64 <= self.context.limits.max_buffer_size,
            "binary-model GPU readback exceeds this GPU's maximum buffer size"
        );
        let readback_buffer = self.context.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rwkv-srs binary-model transaction readback"),
            size: mapped_bytes as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })?;
        let mut copy_offset = 0u64;
        if output_copy_bytes != 0 {
            encoder.copy_buffer_to_buffer(
                &probability_buffer,
                0,
                &readback_buffer,
                copy_offset,
                output_copy_bytes as u64,
            );
            copy_offset += output_copy_bytes as u64;
        }
        if mode.mutates_state() && !resident_process {
            for module in &modules {
                let bytes = module.topology.state_bytes() as u64;
                encoder.copy_buffer_to_buffer(
                    &module.state_buffer,
                    0,
                    &readback_buffer,
                    copy_offset,
                    bytes,
                );
                copy_offset += bytes;
            }
        }
        if let Some(validation) = validation_buffer.as_ref() {
            encoder.copy_buffer_to_buffer(
                validation,
                0,
                &readback_buffer,
                copy_offset,
                validation_copy_bytes as u64,
            );
            copy_offset += validation_copy_bytes as u64;
        }
        debug_assert_eq!(copy_offset as usize, readback_bytes);
        if let Some(profile) = &timestamp_profile {
            profile.resolve_into(&mut encoder, &readback_buffer, timestamp_offset);
        }
        let command_setup_ns = command_start.elapsed().as_nanos();
        let submit_start = Instant::now();
        let submission = self.context.queue.submit([encoder.finish()]);
        let (sender, receiver) = mpsc::sync_channel(1);
        readback_buffer.slice(..mapped_bytes as u64).map_async(
            wgpu::MapMode::Read,
            move |result| {
                let _ = sender.send(result);
            },
        );
        self.context
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .context("binary-model GPU transaction did not complete")?;
        receiver
            .recv()
            .context("binary-model GPU readback callback was not invoked")?
            .context("binary-model GPU readback failed")?;
        let submit_wait_ns = submit_start.elapsed().as_nanos();
        let readback_decode_start = Instant::now();
        let mapped = readback_buffer
            .slice(..mapped_bytes as u64)
            .get_mapped_range()
            .context("binary-model GPU readback mapping was unavailable")?;
        #[cfg(test)]
        let mut bytes = mapped.to_vec();
        #[cfg(not(test))]
        let bytes = mapped.to_vec();
        drop(mapped);
        readback_buffer.unmap();

        #[cfg(test)]
        match TEST_READBACK_CORRUPTION.replace(0) {
            TEST_CORRUPT_PROBABILITY_READBACK => {
                ensure!(
                    output_copy_bytes >= std::mem::size_of::<f32>(),
                    "test probability corruption requires a probability output"
                );
                bytes[..std::mem::size_of::<f32>()].copy_from_slice(bytemuck::bytes_of(&f32::NAN));
            }
            TEST_CORRUPT_VALIDATION_READBACK => {
                ensure!(
                    validation_copy_bytes >= std::mem::size_of::<u32>(),
                    "test validation corruption requires resident-state validation"
                );
                let offset = output_copy_bytes + state_copy_bytes;
                bytes[offset..offset + std::mem::size_of::<u32>()]
                    .copy_from_slice(bytemuck::bytes_of(&1u32));
            }
            _ => {}
        }

        let mut byte_offset = 0usize;
        let probability_slice = &bytes[..output_copy_bytes];
        let raw_probabilities =
            bytemuck::try_cast_slice::<u8, f32>(probability_slice).map_err(|error| {
                anyhow!("malformed binary-model GPU probability readback: {error:?}")
            })?;
        self.architecture.validate_outputs(raw_probabilities)?;
        let probabilities = raw_probabilities
            .iter()
            .copied()
            .map(f64::from)
            .collect::<Vec<_>>();
        byte_offset += output_copy_bytes;
        let mut states = Vec::with_capacity(5);
        if mode.mutates_state() && !resident_process {
            for module in &modules {
                let state_bytes = module.topology.state_bytes();
                let raw = bytemuck::try_cast_slice::<u8, f32>(
                    &bytes[byte_offset..byte_offset + state_bytes],
                )
                .map_err(|error| anyhow!("malformed binary-model GPU state readback: {error:?}"))?;
                states.push(module.topology.decode_states(raw)?);
                byte_offset += state_bytes;
            }
        } else if resident_process {
            let flags = bytemuck::try_cast_slice::<u8, u32>(
                &bytes[byte_offset..byte_offset + validation_copy_bytes],
            )
            .map_err(|error| {
                anyhow!("malformed binary-model GPU validation readback: {error:?}")
            })?;
            ensure!(
                flags.iter().all(|flag| *flag == 0),
                "binary-model GPU produced non-finite recurrent state"
            );
            byte_offset += validation_copy_bytes;
            states.resize_with(5, Vec::new);
        } else {
            states.resize_with(5, Vec::new);
        }
        ensure!(
            byte_offset == readback_bytes,
            "binary-model GPU readback was not consumed exactly"
        );
        let shader_timings = timestamp_profile
            .as_ref()
            .map(|profile| {
                profile.totals(
                    &self.context,
                    &bytes[timestamp_offset..timestamp_offset + timestamp_bytes],
                )
            })
            .transpose()?;
        let readback_decode_ns = readback_decode_start.elapsed().as_nanos();

        // Validate every host-visible structural invariant before returning a
        // prepared resident scatter.  The separate scatter remains staged
        // across PyO3 result conversion and facade metadata publication.
        validate_execution_output_shape(
            batch.output_count,
            mode,
            resident_process,
            probabilities.len(),
            states.len(),
            states.iter().all(Vec::is_empty),
        )?;

        #[cfg(test)]
        if FAIL_AFTER_EXECUTE.replace(false) {
            bail!("injected binary-model GPU post-execution failure");
        }

        let total_ns = total_start
            .elapsed()
            .as_nanos()
            .saturating_add(batch.feature_preparation_ns);
        self.profile.calls += 1;
        match mode {
            BinaryGpuBatchMode::Predict => self.profile.prediction_calls += 1,
            BinaryGpuBatchMode::Process => self.profile.process_calls += 1,
            BinaryGpuBatchMode::StateOnly => self.profile.state_only_calls += 1,
        }
        self.profile.rows += batch.public_rows as u64;
        self.profile.model_rows += row_count as u64;
        self.profile.max_dispatch_rows = self.profile.max_dispatch_rows.max(batch.public_rows);
        let feature_upload_bytes = (feature_values.len() * std::mem::size_of::<f32>()) as u64;
        let state_upload_bytes = if mode == BinaryGpuBatchMode::Predict {
            prediction_state_cache.upload_bytes
        } else if let Some(resident) = resident_process_plan.as_ref() {
            resident.host_upload_bytes
        } else {
            modules
                .iter()
                .map(|module| module.topology.state_bytes() as u64)
                .sum::<u64>()
        };
        self.profile.feature_upload_bytes += feature_upload_bytes;
        self.profile.state_upload_bytes += state_upload_bytes;
        self.profile.state_readback_bytes += state_copy_bytes as u64;
        self.profile.output_readback_bytes += output_copy_bytes as u64;
        let transaction_transfer_bytes = feature_upload_bytes
            .saturating_add(state_upload_bytes)
            .saturating_add(state_copy_bytes as u64)
            .saturating_add(output_copy_bytes as u64);
        self.profile.peak_transaction_transfer_bytes = self
            .profile
            .peak_transaction_transfer_bytes
            .max(transaction_transfer_bytes);
        self.profile.feature_preparation_ns += batch.feature_preparation_ns;
        self.profile.topology_state_packing_ns += topology_state_packing_ns;
        self.profile.prediction_state_cache_ns += prediction_state_cache_ns;
        self.profile.buffer_setup_ns += buffer_setup_ns;
        self.profile.command_setup_ns += command_setup_ns;
        self.profile.submit_wait_ns += submit_wait_ns;
        self.profile.readback_decode_ns += readback_decode_ns;
        self.profile.total_ns += total_ns;
        self.profile.last_mode = mode.name();
        self.profile.last_rows = batch.public_rows;
        self.profile.last_model_rows = row_count;
        self.profile.last_feature_upload_bytes = feature_upload_bytes;
        self.profile.last_state_upload_bytes = state_upload_bytes;
        self.profile.last_state_readback_bytes = state_copy_bytes as u64;
        self.profile.last_output_readback_bytes = output_copy_bytes as u64;
        self.profile.last_feature_preparation_ns = batch.feature_preparation_ns;
        self.profile.last_topology_state_packing_ns = topology_state_packing_ns;
        self.profile.last_prediction_state_cache_ns = prediction_state_cache_ns;
        self.profile.last_buffer_setup_ns = buffer_setup_ns;
        self.profile.last_command_setup_ns = command_setup_ns;
        self.profile.last_submit_wait_ns = submit_wait_ns;
        self.profile.last_readback_decode_ns = readback_decode_ns;
        self.profile.last_total_ns = total_ns;
        self.profile.prediction_state_cache_hits += prediction_state_cache.hits;
        self.profile.prediction_state_cache_misses += prediction_state_cache.misses;
        self.profile.last_prediction_state_cache_hits = prediction_state_cache.hits;
        self.profile.last_prediction_state_cache_misses = prediction_state_cache.misses;
        self.profile.last_prediction_state_resident_bytes = prediction_state_cache.resident_bytes;
        self.profile.last_fused_prediction = false;
        self.profile.last_fused_shared_prediction = false;
        self.profile.last_fused_half_weight_prediction = false;
        self.profile.last_resident_process = resident_process;
        self.profile.last_associative_scan = use_associative_scan;
        self.profile.last_scan_chunk_reviews = scan_chunk_reviews;
        self.profile.last_max_scan_transforms = maximum_scan_transforms;
        if let Some(timings) = shader_timings {
            self.profile
                .shader_stages
                .as_mut()
                .expect("enabled shader profile")
                .record_execution(mode.name(), timings, timestamp_bytes);
        }
        if use_associative_scan {
            self.profile.associative_scan_calls += 1;
            self.profile.associative_scan_batches += modules.len() as u64;
        }
        if let Some(resident) = resident_process_plan.as_ref() {
            self.profile.resident_process_calls += 1;
            self.profile.resident_process_batches += 1;
            self.profile.resident_process_host_upload_bytes = self
                .profile
                .resident_process_host_upload_bytes
                .saturating_add(resident.host_upload_bytes);
            self.profile.resident_process_gather_bytes = self
                .profile
                .resident_process_gather_bytes
                .saturating_add(resident.gather_bytes);
            self.profile.resident_process_scatter_bytes = self
                .profile
                .resident_process_scatter_bytes
                .saturating_add(resident.scatter_bytes);
            self.profile.last_resident_process_host_upload_bytes = resident.host_upload_bytes;
            self.profile.last_resident_process_gather_bytes = resident.gather_bytes;
            self.profile.last_resident_process_scatter_bytes = resident.scatter_bytes;
        } else {
            self.profile.last_resident_process_host_upload_bytes = 0;
            self.profile.last_resident_process_gather_bytes = 0;
            self.profile.last_resident_process_scatter_bytes = 0;
        }
        Ok(ExecutionOutput {
            probabilities,
            states,
            resident_commit: resident_process_plan
                .map(|plan| ResidentProcessCommit { modules, plan }),
        })
    }

    /// Publish a previously validated resident successor.  All fallible plan
    /// checks and command construction happen before the queue submission;
    /// after submission, any error poisons the arena because the device may
    /// have applied only a prefix of the scatter.
    fn commit_resident_process(&mut self, staged: &ResidentProcessCommit) -> Result<()> {
        ensure!(
            staged.modules.len() == staged.plan.modules.len()
                && staged.modules.len() == self.process_state_arenas.len(),
            "binary-model resident process-state commit module count diverged"
        );
        for (module_index, plan) in staged.plan.modules.iter().enumerate() {
            self.process_state_arenas[module_index]
                .as_ref()
                .context("binary-model resident process-state arena disappeared before commit")?
                .validate_commit(&plan.plan)?;
        }

        let commit_start = Instant::now();
        let mut timestamp_profile = if self.profile.shader_stages.is_some() {
            GpuTimestampProfile::new_enabled(
                &self.context,
                stage_profile::publication_segments(&staged.plan),
                true,
            )?
        } else {
            None
        };
        // Allocate every optional profiling resource before the scatter can
        // mutate the resident arena. Readback failure follows the same poison
        // boundary as a failed device wait, before host metadata publication.
        let timestamp_readback = timestamp_profile
            .as_ref()
            .map(|_| {
                self.context.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("rwkv-srs resident publication timestamps"),
                    size: (stage_profile::publication_segments(&staged.plan)
                        * 2
                        * std::mem::size_of::<u64>()) as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                })
            })
            .transpose()?;
        let mut encoder =
            self.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rwkv-srs commit binary-model resident process state"),
                });
        for (module_index, (module, plan)) in
            staged.modules.iter().zip(&staged.plan.modules).enumerate()
        {
            let state_stride = module.topology.layers * FLAT_STATE_LAYER_ELEMENTS;
            for shard in &plan.shards {
                dispatch_arena_transfer(
                    &mut encoder,
                    &self.context,
                    &self.scatter_arena_pipeline,
                    "rwkv-srs scatter binary-model resident process state",
                    module.successor_state_buffer(),
                    &shard.state_buffer,
                    &shard.transfer_buffer,
                    state_stride,
                    shard.transfer_count,
                    module_index,
                    self.state_precision.half_stream(module_index),
                    &mut timestamp_profile,
                    GpuTimestampStage::ResidentPublication,
                )?;
            }
        }

        if let Some(profile) = &timestamp_profile {
            profile.validate_complete()?;
            profile.resolve_into(
                &mut encoder,
                timestamp_readback
                    .as_ref()
                    .expect("allocated timestamp readback"),
                0,
            );
        }
        self.process_state_poisoned = true;
        let submission = self.context.queue.submit([encoder.finish()]);
        let timestamp_receiver = timestamp_readback.as_ref().map(|buffer| {
            let (sender, receiver) = mpsc::sync_channel(1);
            buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let _ = sender.send(result);
                });
            receiver
        });
        self.context
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .context("binary-model resident process-state commit did not complete")?;
        let publication_timings = if let (Some(profile), Some(buffer), Some(receiver)) =
            (&timestamp_profile, &timestamp_readback, timestamp_receiver)
        {
            receiver
                .recv()
                .context("GPU publication timestamp callback was not invoked")?
                .context("GPU publication timestamp readback failed")?;
            let mapped = buffer
                .slice(..)
                .get_mapped_range()
                .context("GPU publication timestamp mapping was unavailable")?;
            let totals = profile.totals(&self.context, &mapped);
            drop(mapped);
            buffer.unmap();
            #[cfg(test)]
            if FAIL_PUBLICATION_TIMESTAMP_READBACK.replace(false) {
                bail!("injected GPU publication timestamp readback failure");
            }
            Some((totals?, profile.bytes()))
        } else {
            None
        };
        for (module_index, plan) in staged.plan.modules.iter().enumerate() {
            self.process_state_arenas[module_index]
                .as_mut()
                .expect("resident process commit was prevalidated")
                .commit(&plan.plan)?;
        }
        self.process_state_poisoned = false;
        if let Some((timings, bytes)) = publication_timings {
            self.profile
                .shader_stages
                .as_mut()
                .expect("enabled shader profile")
                .record_publication(&timings, bytes);
        }

        let elapsed = commit_start.elapsed().as_nanos();
        self.profile.submit_wait_ns = self.profile.submit_wait_ns.saturating_add(elapsed);
        self.profile.last_submit_wait_ns = self.profile.last_submit_wait_ns.saturating_add(elapsed);
        self.profile.total_ns = self.profile.total_ns.saturating_add(elapsed);
        self.profile.last_total_ns = self.profile.last_total_ns.saturating_add(elapsed);
        Ok(())
    }
}

fn scan_carry_stride(bytes: u64, alignment: u32) -> Result<u64> {
    ensure!(alignment > 0, "scan carry binding alignment cannot be zero");
    bytes
        .div_ceil(u64::from(alignment))
        .checked_mul(u64::from(alignment))
        .context("scan carry binding size overflow")
}

fn checked_buffer_bytes(rows: usize, width: usize, name: &str) -> Result<u64> {
    rows.checked_mul(width)
        .and_then(|values| values.checked_mul(std::mem::size_of::<f32>()))
        .and_then(|bytes| u64::try_from(bytes).ok())
        .with_context(|| format!("{name} size overflow"))
}

fn storage_buffer_init_or_zero<T: bytemuck::Pod>(
    context: &GpuContext,
    label: &'static str,
    values: &[T],
) -> Result<wgpu::Buffer> {
    let zero = 0u32;
    let contents = if values.is_empty() {
        bytemuck::bytes_of(&zero)
    } else {
        bytemuck::cast_slice(values)
    };
    context.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents,
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn checked_storage_binding_size(context: &GpuContext, bytes: u64, name: &str) -> Result<u64> {
    ensure!(bytes != 0, "{name} cannot be empty");
    ensure!(
        bytes <= context.limits.max_storage_buffer_binding_size,
        "{name} exceeds this GPU's storage binding limit"
    );
    ensure!(
        bytes <= context.limits.max_buffer_size,
        "{name} exceeds this GPU's maximum buffer size"
    );
    Ok(bytes)
}

fn dispatch_shape_for_limit(count: usize, maximum: usize) -> Result<(u32, u32)> {
    ensure!(
        count != 0,
        "binary-model GPU cannot dispatch an empty workload"
    );
    ensure!(
        maximum != 0,
        "binary-model GPU adapter exposes an empty dispatch dimension"
    );
    let y = count.div_ceil(maximum);
    ensure!(
        y <= maximum,
        "binary-model GPU workload exceeds the adapter's two-dimensional dispatch limit"
    );
    // Minimize the rectangular over-dispatch when a workload is only slightly
    // wider than one WebGPU dimension. For example, 65,536 single-row groups
    // become 32,768 x 2 instead of 65,535 x 2 with almost half the groups idle.
    let x = count.div_ceil(y);
    ensure!(
        x <= maximum,
        "binary-model GPU workload exceeds the adapter's two-dimensional dispatch limit"
    );
    Ok((x as u32, y as u32))
}

fn dispatch_shape(context: &GpuContext, count: usize) -> Result<(u32, u32)> {
    dispatch_shape_for_limit(
        count,
        context.limits.max_compute_workgroups_per_dimension as usize,
    )
}

fn uniform_buffer<T: bytemuck::Pod>(
    context: &GpuContext,
    label: &'static str,
    params: &T,
) -> Result<wgpu::Buffer> {
    context.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::bytes_of(params),
        usage: wgpu::BufferUsages::UNIFORM,
    })
}

fn params_group(
    context: &GpuContext,
    pipeline: &wgpu::ComputePipeline,
    label: &'static str,
    buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    context
        .device
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &pipeline.get_bind_group_layout(1),
            entries: &[binding(0, buffer)],
        })
}

#[cfg(test)]
mod arithmetic_template_tests {
    use super::*;

    #[test]
    fn v5o_complete_shader_templates_resolve_every_prediction_variant_without_hardware() {
        let weights = crate::v5o::weights::fabricated_weights();
        let mut packed =
            PackedBinaryModel::from_backbone(&weights.backbone, BinaryGpuArchitecture::V5o)
                .unwrap();
        for private_carry in [false, true] {
            packed.private_prediction_carry = private_carry;
            for reuse_feature_scratch in [false, true] {
                packed.reuse_feature_scratch = reuse_feature_scratch;
                for precise_process_decay in [false, true] {
                    packed.precise_process_decay = precise_process_decay;
                    for precision in [PredictionStatePrecision::F32, PredictionStatePrecision::F16]
                    {
                        for compact_weights in [false, true] {
                            for shared_rows in [false, true] {
                                if shared_rows && !(private_carry && reuse_feature_scratch) {
                                    continue;
                                }
                                let source = packed
                                    .shader_source(precision, compact_weights, shared_rows)
                                    .unwrap_or_else(|error| {
                                        panic!(
                                            "V5o shader generation failed: precision={precision:?}, \
                                             compact_weights={compact_weights}, shared_rows={shared_rows}, \
                                             private_carry={private_carry}, \
                                             reuse_feature_scratch={reuse_feature_scratch}, \
                                             precise_process_decay={precise_process_decay}: {error:#}"
                                        )
                                    });
                                assert!(!source.contains("/*__"));
                                assert!(!source.contains("Math"));
                                assert!(source.contains("const FULL_F16_MATH: bool = false;"));
                                assert!(source.contains("const HALF_READOUT_FOUR: bool = false;"));
                                if shared_rows {
                                    assert!(source.contains("FULL_F16_MATH && false"));
                                    assert!(source.contains("var sum: f32 = 0.0;"));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn v5o_shared_template_remains_fp32_and_model_adaptation_is_hardware_free() {
        let source = shared_prediction_functions().unwrap();
        let source = BinaryGpuArchitecture::V5o
            .adapt_shared_prediction(source)
            .unwrap();
        assert!(!source.contains("Math"));
        assert!(!source.contains("/*__STABLE_HALF_GROUP_NORM__*/"));
        assert!(!source.contains("subgroupShuffleXor"));
        assert!(!source.contains("@builtin(subgroup"));
        assert!(source.contains("FULL_F16_MATH && false"));
        assert!(source.contains("var sum: f32 = 0.0;"));
        assert!(source.contains("probabilities[row0] = tmp1[0] + bias;"));
        assert!(include_str!("binary_gpu.wgsl").contains("const FULL_F16_MATH: bool = false;"));
    }
}
