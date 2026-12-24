use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::mpsc;
use std::time::Instant;

use anyhow::{anyhow, bail, ensure, Context, Result};
use half::{f16, slice::HalfFloatSliceExt};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::state::{FlatNativeRnnModuleState, NativeRnnModuleState, ReviewIds};
use super::NativeRnn;
use crate::gpu::{GpuContext, GpuOperation};
use crate::model_weights::{
    LayerNormWeights, LinearWeights, Rwkv7RnnLayerWeights, SrsRwkvRnnWeights,
};
use crate::ops::f32_tensor_data;
use crate::weights::{MemoryUpdate, StreamKind, ROUND_ROBIN_SIX_STREAMS, STACKED_FIVE_STREAMS};

const INVALID_OFFSET: u32 = u32::MAX;
const CHANNELS: usize = 128;
pub(super) const FEATURE_DIM: usize = 92;
const STATE_LAYER_ELEMENTS: usize = 128 + 4 * 32 * 32 + 128;
const INITIAL_UPLOAD_CHUNK_BYTES: usize = 16 * 1024 * 1024;
const EXTRA_VALUES_PER_ROW: usize = 448;
/// Lanes of a row that reduce a normalization's sums (`REDUCTION_LANES`).
const NORM_REDUCTION_LANES: usize = 64;
/// The most recurrent streams a predictor serves (V3o's six).
const MAX_STREAMS: usize = 6;

/// Entity keys of prediction rows: card, note, deck and preset per row, and
/// each row's creation block for a model with a block stream (V3o).
#[derive(Clone, Copy)]
pub(super) struct GpuRowKeys<'a> {
    pub(super) ids: &'a [ReviewIds],
    pub(super) blocks: Option<&'a [i64]>,
}

impl<'a> GpuRowKeys<'a> {
    /// Rows of a model without a block stream.
    pub(super) fn ids(ids: &'a [ReviewIds]) -> Self {
        Self { ids, blocks: None }
    }

    pub(super) fn len(self) -> usize {
        self.ids.len()
    }

    pub(super) fn is_empty(self) -> bool {
        self.ids.is_empty()
    }

    /// The row's creation block. Rows without one share the key 0.
    fn block(self, row: usize) -> i64 {
        self.blocks.map_or(0, |blocks| blocks[row])
    }

    pub(super) fn split_at(self, midpoint: usize) -> (Self, Self) {
        let (left, right) = self.ids.split_at(midpoint);
        let blocks = self.blocks.map(|blocks| blocks.split_at(midpoint));
        (
            Self {
                ids: left,
                blocks: blocks.map(|blocks| blocks.0),
            },
            Self {
                ids: right,
                blocks: blocks.map(|blocks| blocks.1),
            },
        )
    }
}
const AMD_VENDOR_ID: u32 = 0x1002;
const AMD_LEGACY_LANE_ROWS: std::ops::RangeInclusive<usize> = 1_792..=2_112;
const GPU_PRECISION_ENV_VAR: &str = "RWKV_SRS_GPU_PRECISION";
const GPU_PREDICTION_MATH_ENV_VAR: &str = "RWKV_SRS_GPU_PREDICTION_MATH";
const GPU_PREDICTION_KERNEL_ENV_VAR: &str = "RWKV_SRS_GPU_PREDICTION_KERNEL";
const GPU_PREDICTION_PIPELINE_ENV_VAR: &str = "RWKV_SRS_GPU_PREDICTION_PIPELINE";
const GPU_HALF_FEATURE_PACK_ENV_VAR: &str = "RWKV_SRS_GPU_HALF_FEATURE_PACK";
const GPU_ORDERED_SLOT_CACHE_ENV_VAR: &str = "RWKV_SRS_GPU_ORDERED_SLOT_CACHE";
const GPU_DIRECT_STATE_PACK_ENV_VAR: &str = "RWKV_SRS_GPU_DIRECT_STATE_PACK";
const GPU_HALF_SMALL_BATCH_ENV_VAR: &str = "RWKV_SRS_GPU_HALF_SMALL_BATCH";

/// Per-runtime public selection. `None` is reserved for the existing private
/// diagnostic environment selectors; absent diagnostics it also uses FP32.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PredictionMath {
    Fp32,
    Fp16,
}

impl PredictionMath {
    pub(super) fn parse(value: &str) -> Result<Self> {
        match value {
            "fp32" => Ok(Self::Fp32),
            "fp16" => Ok(Self::Fp16),
            _ => bail!("gpu_prediction_math must be 'fp32' or 'fp16'"),
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Fp16 => "fp16",
        }
    }
}

/// Only initialization failures select a less specialized kernel. State population and
/// execution errors retain the normal GPU recovery contract.
pub(super) fn compile_public_prediction_math<T>(
    requested: PredictionMath,
    cooperative: bool,
    mut compile: impl FnMut(GpuPrecision) -> Result<T>,
) -> Result<(GpuPrecision, T, Option<String>)> {
    let attempts: &[GpuPrecision] = match (requested, cooperative) {
        (PredictionMath::Fp32, _) => &[GpuPrecision::StateF16FullF32],
        (PredictionMath::Fp16, true) => &[
            GpuPrecision::FullF16WidePartials8,
            GpuPrecision::FullF16Readout4,
            GpuPrecision::StateF16FullF32,
        ],
        (PredictionMath::Fp16, false) => {
            &[GpuPrecision::FullF16Readout4, GpuPrecision::StateF16FullF32]
        }
    };
    let mut reasons = Vec::new();
    if requested == PredictionMath::Fp16 && !cooperative {
        reasons.push("optimized FP16 kernels require compatible subgroup support".to_owned());
    }
    for &precision in attempts {
        match compile(precision) {
            Ok(pipelines) => {
                let reason = (!reasons.is_empty()).then(|| reasons.join("; "));
                return Ok((precision, pipelines, reason));
            }
            Err(error) => reasons.push(format!("{}: {error:#}", precision.name())),
        }
    }
    bail!(
        "could not initialize {} GPU prediction math: {}",
        requested.name(),
        reasons.join("; ")
    )
}
/// Rows of a checked call that are compared with the CPU.
const HALF_MATH_CHECK_ROWS: usize = 8;
/// Half and CPU results differ by about 0.001 at most on the histories
/// measured; a failed normalization moves most rows by 0.1 or more.
pub(super) const HALF_MATH_CHECK_TOLERANCE: f64 = 0.02;

/// Evenly spaced rows of a call, at most `HALF_MATH_CHECK_ROWS`.
fn half_math_check_rows(rows: usize) -> Vec<usize> {
    let count = rows.min(HALF_MATH_CHECK_ROWS);
    (0..count).map(|index| index * rows / count).collect()
}

/// The largest difference between two results and the number of rows beyond
/// `HALF_MATH_CHECK_TOLERANCE`. A value that is not a number counts as beyond.
pub(super) fn half_math_disagreement(gpu: &[f64], cpu: &[f64]) -> (f64, usize) {
    let mut largest = 0.0_f64;
    let mut disagreeing = usize::from(gpu.len() != cpu.len());
    for (gpu, cpu) in gpu.iter().zip(cpu) {
        let difference = (gpu - cpu).abs();
        if difference.is_nan() || difference > HALF_MATH_CHECK_TOLERANCE {
            disagreeing += 1;
        }
        largest = largest.max(difference);
    }
    (largest, disagreeing)
}

/// After half arithmetic was rejected: FP32 GPU arithmetic must agree with
/// the CPU on the same rows, or the call fails as a GPU execution error.
pub(super) fn require_gpu_agreement(gpu: &[f64], cpu: &[f64]) -> Result<()> {
    let (largest, disagreeing) = half_math_disagreement(gpu, cpu);
    ensure!(
        disagreeing == 0,
        "GPU prediction disagrees with the CPU on {disagreeing} of {} checked rows also with \
         FP32 arithmetic (largest difference {largest:.4}, allowed {HALF_MATH_CHECK_TOLERANCE})",
        gpu.len()
    );
    Ok(())
}

const ORDERED_SLOT_CACHE_MAX_BATCHES: usize = 16;
const ORDERED_SLOT_CACHE_MAX_ROWS: usize = 131_072;
const SHARED_ROWS_MIN_ROWS: usize = 2_048;
const HALF_SHARED_ROWS_MIN_ROWS: usize = 256;
// The fused shader aliases scratch values whose lifetimes do not overlap. The
// physical layout is documented beside the WGSL declarations.
const WORKGROUP_BYTES_PER_ROW: usize =
    (2 * CHANNELS + 2 * 512 + EXTRA_VALUES_PER_ROW) * std::mem::size_of::<f32>();

/// Borrowed host inputs: flat preparation need not be copied into another
/// upload vector. Row views retain the existing diagnostic/fallback route.
#[derive(Clone, Copy)]
pub(super) enum GpuPredictionFeatures<'a> {
    Rows(&'a [Vec<f32>]),
    Flat(&'a [f32]),
    /// Flat rows of another model's packed input width (V2o: 166 inputs
    /// padded with zeros to 168).
    Strided(&'a [f32], usize),
}

impl<'a> GpuPredictionFeatures<'a> {
    pub(super) fn len(self) -> usize {
        match self {
            Self::Rows(rows) => rows.len(),
            Self::Flat(values) => values.len() / FEATURE_DIM,
            Self::Strided(values, stride) => values.len() / stride,
        }
    }

    /// Values per uploaded row.
    pub(super) fn stride(self) -> usize {
        match self {
            Self::Rows(_) | Self::Flat(_) => FEATURE_DIM,
            Self::Strided(_, stride) => stride,
        }
    }

    fn is_empty(self) -> bool {
        self.len() == 0
    }

    fn validate(self) -> Result<()> {
        match self {
            Self::Flat(values) => ensure!(
                values.len().is_multiple_of(FEATURE_DIM),
                "flat GPU features must contain complete {FEATURE_DIM}-value rows"
            ),
            Self::Strided(values, stride) => ensure!(
                stride > 0 && values.len().is_multiple_of(stride),
                "strided GPU features must contain complete {stride}-value rows"
            ),
            Self::Rows(rows) => {
                for (row_index, row) in rows.iter().enumerate() {
                    ensure!(
                        row.len() == FEATURE_DIM,
                        "GPU feature row {row_index} has {} values, expected {FEATURE_DIM}",
                        row.len()
                    );
                }
            }
        }
        Ok(())
    }

    fn row(self, index: usize) -> &'a [f32] {
        match self {
            Self::Rows(rows) => &rows[index],
            Self::Flat(values) => &values[index * FEATURE_DIM..(index + 1) * FEATURE_DIM],
            Self::Strided(values, stride) => &values[index * stride..(index + 1) * stride],
        }
    }

    pub(super) fn split_at(self, midpoint: usize) -> (Self, Self) {
        match self {
            Self::Rows(rows) => {
                let (left, right) = rows.split_at(midpoint);
                (Self::Rows(left), Self::Rows(right))
            }
            Self::Flat(values) => {
                let (left, right) = values.split_at(midpoint * FEATURE_DIM);
                (Self::Flat(left), Self::Flat(right))
            }
            Self::Strided(values, stride) => {
                let (left, right) = values.split_at(midpoint * stride);
                (Self::Strided(left, stride), Self::Strided(right, stride))
            }
        }
    }

    fn fp32_upload(self, padded_rows: usize) -> Cow<'a, [f32]> {
        let stride = self.stride();
        if let Self::Flat(values) | Self::Strided(values, _) = self {
            if values.len() == padded_rows * stride {
                return Cow::Borrowed(values);
            }
        }
        let mut values = Vec::with_capacity(padded_rows * stride);
        for index in 0..self.len() {
            values.extend_from_slice(self.row(index));
        }
        values.resize(padded_rows * stride, 0.0);
        Cow::Owned(values)
    }

    fn fp16_upload(self, padded_rows: usize, bulk: bool) -> Vec<f16> {
        let stride = self.stride();
        if !bulk {
            let mut values = Vec::with_capacity(padded_rows * stride);
            for index in 0..self.len() {
                values.extend(self.row(index).iter().copied().map(f16::from_f32));
            }
            values.resize(padded_rows * stride, f16::ZERO);
            return values;
        }
        match self {
            Self::Flat(source) | Self::Strided(source, _) => {
                bulk_half_feature_upload(source, padded_rows * stride)
            }
            Self::Rows(rows) => {
                let mut values = vec![f16::ZERO; padded_rows * FEATURE_DIM];
                for (destination, source) in values.chunks_exact_mut(FEATURE_DIM).zip(rows) {
                    destination.convert_from_f32_slice(source);
                }
                values
            }
        }
    }
}

/// Inputs wider than V1's 92 (V2o) do not fit the 128-value `x` row, so the
/// feature rows load into the 512-value `tmp1` row instead and the first
/// projection reads from there. `tmp1` is free until that projection's layer
/// norm, and the packed weights carry zero rows for the padding inputs. V1's
/// shader text is untouched.
fn widen_single_row_feature_prologue(source: String, stride: usize) -> Result<String> {
    replace_exactly(
        source,
        &[
            (
                "        if (index >= 92u) { break; }\n        x[small_base + index] = Math(feature_rows[row * 92u + index]);",
                format!("        if (index >= {stride}u) {{ break; }}\n        tmp1[large_base + index] = Math(feature_rows[row * {stride}u + index]);"),
            ),
            (
                "    linear_x(BUF_TMP0, 92u, 512u, /*__FEATURES_INPUT_W__*/u",
                format!("    linear_tmp1(BUF_TMP0, {stride}u, 512u, /*__FEATURES_INPUT_W__*/u"),
            ),
        ],
    )
}

fn widen_shared_rows_feature_prologue(source: String, stride: usize) -> Result<String> {
    replace_exactly(
        source,
        &[
            (
                "        if (index >= 92u) { break; }\n        x[index] = Math(feature_rows[row0 * 92u + index]);\n        x[SMALL_STRIDE + index] = Math(feature_rows[row1 * 92u + index]);",
                format!("        if (index >= {stride}u) {{ break; }}\n        tmp1[index] = Math(feature_rows[row0 * {stride}u + index]);\n        tmp1[LARGE_STRIDE + index] = Math(feature_rows[row1 * {stride}u + index]);"),
            ),
            (
                "    shared_linear_x(BUF_TMP0_SILU, 92u, 512u, /*__FEATURES_INPUT_W__*/u",
                format!("    shared_linear_tmp1(BUF_TMP0_SILU, {stride}u, 512u, /*__FEATURES_INPUT_W__*/u"),
            ),
        ],
    )
}

fn replace_exactly(mut source: String, replacements: &[(&str, String)]) -> Result<String> {
    for (old, new) in replacements {
        ensure!(
            source.matches(old).count() == 1,
            "GPU shader template changed: feature prologue not found"
        );
        source = source.replacen(old, new, 1);
    }
    Ok(source)
}

/// Flat feature transport. The caller supplies any trailing
/// zero padding needed by the shader or GPU copy alignment; row layout is not
/// changed. This does not choose canonical-state precision or prediction math.
pub(super) fn bulk_half_feature_upload(source: &[f32], padded_elements: usize) -> Vec<f16> {
    let mut values = vec![f16::ZERO; padded_elements];
    values[..source.len()].convert_from_f32_slice(source);
    values
}

fn bulk_half_feature_packing(configured: Option<&str>) -> Result<bool> {
    match configured {
        None | Some("" | "default" | "1") => Ok(true),
        Some("0") => Ok(false),
        Some(value) => {
            bail!("{GPU_HALF_FEATURE_PACK_ENV_VAR} must be default, 0, or 1; got {value:?}")
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum GpuPrecision {
    Mixed,
    StateF16FullF32,
    F16InputsFullF32,
    FullF16,
    FullF16Readout4,
    FullF16HeadCoop,
    FullF16Project16,
    FullF16FusedQuery,
    FullF16KvCoop,
    FullF16ThinCoop,
    FullF16ThinCoop8,
    FullF16WidePartials8,
    FullF16Serial,
    FullF16LegacyNorm,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PredictionKernel {
    SingleRow,
    SharedRows2,
}

impl PredictionKernel {
    fn name(self) -> &'static str {
        match self {
            Self::SingleRow => "single-row",
            Self::SharedRows2 => "shared-rows-2",
        }
    }

    fn from_env() -> Result<Option<Self>> {
        match std::env::var(GPU_PREDICTION_KERNEL_ENV_VAR) {
            Err(std::env::VarError::NotPresent) => Ok(None),
            Ok(value) if value.is_empty() || value == "default" => Ok(None),
            Ok(value) if value == "single-row" => Ok(Some(Self::SingleRow)),
            Ok(value) if value == "shared-rows-2" => Ok(Some(Self::SharedRows2)),
            Ok(value) => bail!(
                "{GPU_PREDICTION_KERNEL_ENV_VAR} must be default, single-row, or shared-rows-2; got {value:?}"
            ),
            Err(error) => {
                Err(error).context(format!("could not read {GPU_PREDICTION_KERNEL_ENV_VAR}"))
            }
        }
    }
}

fn select_prediction_kernel(
    default: PredictionKernel,
    configured: Option<PredictionKernel>,
    shape_override: bool,
    row_count: usize,
    shared_rows_min_rows: usize,
) -> PredictionKernel {
    configured.unwrap_or_else(|| {
        if shape_override
            || (default == PredictionKernel::SharedRows2 && row_count < shared_rows_min_rows)
        {
            PredictionKernel::SingleRow
        } else {
            default
        }
    })
}

pub(super) fn gpu_prediction_pipeline_enabled() -> Result<bool> {
    match std::env::var(GPU_PREDICTION_PIPELINE_ENV_VAR) {
        Err(std::env::VarError::NotPresent) => Ok(true),
        Ok(value) if value.is_empty() || value == "default" || value == "1" => Ok(true),
        Ok(value) if value == "0" => Ok(false),
        Ok(value) => {
            bail!("{GPU_PREDICTION_PIPELINE_ENV_VAR} must be default, 0, or 1; got {value:?}")
        }
        Err(error) => {
            Err(error).context(format!("could not read {GPU_PREDICTION_PIPELINE_ENV_VAR}"))
        }
    }
}

impl GpuPrecision {
    fn from_env() -> Result<Self> {
        match std::env::var(GPU_PRECISION_ENV_VAR) {
            Err(std::env::VarError::NotPresent) => Ok(Self::StateF16FullF32),
            Ok(value) if value.is_empty() || value == "state-f16-full-f32" => {
                Ok(Self::StateF16FullF32)
            }
            Ok(value) if value == "mixed" => Ok(Self::Mixed),
            Ok(value) => {
                bail!("{GPU_PRECISION_ENV_VAR} must be state-f16-full-f32 or mixed; got {value:?}")
            }
            Err(error) => Err(error).context(format!("could not read {GPU_PRECISION_ENV_VAR}")),
        }
    }

    fn full_f32_math(self) -> bool {
        matches!(self, Self::StateF16FullF32 | Self::F16InputsFullF32)
    }

    fn fp32_inputs(self) -> bool {
        self == Self::StateF16FullF32
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Mixed => "mixed",
            Self::StateF16FullF32 => "state-f16-full-f32",
            Self::F16InputsFullF32 => "f16-inputs-full-f32",
            Self::FullF16 => "full-f16",
            Self::FullF16Readout4 => "full-f16-readout4",
            Self::FullF16HeadCoop => "full-f16-head-coop",
            Self::FullF16Project16 => "full-f16-project16",
            Self::FullF16FusedQuery => "full-f16-fused-query",
            Self::FullF16KvCoop => "full-f16-kv-coop",
            Self::FullF16ThinCoop => "full-f16-thin-coop",
            Self::FullF16ThinCoop8 => "full-f16-thin-coop8",
            Self::FullF16WidePartials8 => "full-f16-wide-partials8",
            Self::FullF16Serial => "full-f16-serial",
            Self::FullF16LegacyNorm => "full-f16-legacy-norm",
        }
    }

    fn math_type(self) -> &'static str {
        if self.half_math() {
            "f16"
        } else {
            "f32"
        }
    }

    fn half_math(self) -> bool {
        matches!(
            self,
            Self::FullF16
                | Self::FullF16Readout4
                | Self::FullF16HeadCoop
                | Self::FullF16Project16
                | Self::FullF16FusedQuery
                | Self::FullF16KvCoop
                | Self::FullF16ThinCoop
                | Self::FullF16ThinCoop8
                | Self::FullF16WidePartials8
                | Self::FullF16Serial
                | Self::FullF16LegacyNorm
        )
    }

    fn validate_probabilities(self, values: &[f32]) -> Result<()> {
        if self.half_math() {
            if let Some((row, value)) = values
                .iter()
                .enumerate()
                .find(|(_, value)| !value.is_finite() || !(0.0..=1.0).contains(*value))
            {
                bail!("{} GPU prediction produced invalid probability {value} at row {row}; retry with gpu_prediction_math='fp32' (or {GPU_PREDICTION_MATH_ENV_VAR}=f32 for diagnostic runtimes)", self.name());
            }
        }
        Ok(())
    }

    /// Half-arithmetic kernels take their normalization statistics in FP32
    /// (`gpu_predict_half_norm.wgsl`). The legacy control keeps the half
    /// statistics every half kernel had before, to compare against.
    fn fp32_statistics(self) -> bool {
        self.half_math() && self != Self::FullF16LegacyNorm
    }

    fn balanced_half_projections(self) -> bool {
        self.half_math() && self != Self::FullF16Serial
    }

    fn four_partial_readout(self) -> bool {
        matches!(
            self,
            Self::FullF16Readout4
                | Self::FullF16HeadCoop
                | Self::FullF16Project16
                | Self::FullF16FusedQuery
                | Self::FullF16KvCoop
                | Self::FullF16ThinCoop
                | Self::FullF16ThinCoop8
                | Self::FullF16WidePartials8
        )
    }

    fn cooperative_heads(self) -> bool {
        matches!(
            self,
            Self::FullF16HeadCoop
                | Self::FullF16Project16
                | Self::FullF16FusedQuery
                | Self::FullF16KvCoop
                | Self::FullF16ThinCoop
                | Self::FullF16ThinCoop8
                | Self::FullF16WidePartials8
        )
    }

    fn unrolled_half_projections(self) -> bool {
        matches!(
            self,
            Self::FullF16Project16
                | Self::FullF16FusedQuery
                | Self::FullF16KvCoop
                | Self::FullF16ThinCoop
                | Self::FullF16ThinCoop8
                | Self::FullF16WidePartials8
        )
    }

    fn fused_queries(self) -> bool {
        matches!(
            self,
            Self::FullF16FusedQuery
                | Self::FullF16KvCoop
                | Self::FullF16ThinCoop
                | Self::FullF16ThinCoop8
                | Self::FullF16WidePartials8
        )
    }

    fn cooperative_kv(self) -> bool {
        matches!(
            self,
            Self::FullF16KvCoop
                | Self::FullF16ThinCoop
                | Self::FullF16ThinCoop8
                | Self::FullF16WidePartials8
        )
    }

    fn thin_projection_partials(self) -> Option<usize> {
        match self {
            Self::FullF16ThinCoop => Some(4),
            Self::FullF16ThinCoop8 | Self::FullF16WidePartials8 => Some(8),
            _ => None,
        }
    }

    fn prediction_math(
        legacy: Self,
        state_precision: crate::state_precision::StatePrecision,
        configured: Option<&str>,
    ) -> Result<Self> {
        match configured {
            None | Some("" | "default") => {
                if state_precision == crate::state_precision::StatePrecision::Fp16 {
                    Ok(Self::StateF16FullF32)
                } else {
                    Ok(legacy)
                }
            }
            Some("f32") => Ok(Self::StateF16FullF32),
            // Diagnostic control isolates operand quantization from arithmetic.
            Some("f32-f16-inputs") => Ok(Self::F16InputsFullF32),
            Some("f16") => Ok(Self::FullF16),
            Some("f16-readout4") => Ok(Self::FullF16Readout4),
            Some("f16-head-coop") => Ok(Self::FullF16HeadCoop),
            Some("f16-project16") => Ok(Self::FullF16Project16),
            Some("f16-fused-query") => Ok(Self::FullF16FusedQuery),
            Some("f16-kv-coop") => Ok(Self::FullF16KvCoop),
            Some("f16-thin-coop") => Ok(Self::FullF16ThinCoop),
            Some("f16-thin-coop8") => Ok(Self::FullF16ThinCoop8),
            Some("f16-wide-partials8") => Ok(Self::FullF16WidePartials8),
            Some("f16-serial") => Ok(Self::FullF16Serial),
            Some("f16-legacy-norm") => Ok(Self::FullF16LegacyNorm),
            Some(value) => bail!(
                "{GPU_PREDICTION_MATH_ENV_VAR} must be default, f32, f32-f16-inputs, f16, f16-readout4, f16-head-coop, f16-project16, f16-fused-query, f16-kv-coop, f16-thin-coop, f16-thin-coop8, f16-wide-partials8, f16-serial, or f16-legacy-norm; got {value:?}"
            ),
        }
    }
}

fn unrolled_shared_projection<const PARTIALS: usize>(
    values: &str,
    base0: &str,
    base1: &str,
    sums0: [&str; PARTIALS],
    sums1: [&str; PARTIALS],
) -> String {
    // Four-partial output is kept byte-identical. The eight-partial experiment
    // alternates adjacent packed groups between two sets of accumulators.
    assert!(matches!(PARTIALS, 4 | 8));
    let append_block = |source: &mut String, block: usize| {
        source.push_str("    {\n        let packed_offset = weight_offset + input_index * output_dim + output_index * 4u;\n");
        for coordinate in 0..4 {
            source.push_str(&format!("        let weight{coordinate} = Math(model_weights[packed_offset + {coordinate}u]);\n"));
        }
        for (base, sums) in [(base0, sums0), (base1, sums1)] {
            for coordinate in 0..4 {
                let sum = sums[(block % (PARTIALS / 4)) * 4 + coordinate];
                source.push_str(&format!("        {sum} += matrix_product({values}[{base} + input_index + {coordinate}u], weight{coordinate});\n"));
            }
        }
        source.push_str("        input_index += 4u;\n    }\n");
    };
    let width = PARTIALS * 4;
    let mut source = format!("loop {{\n    if (input_index + {width}u > input_dim) {{ break; }}\n");
    for block in 0..PARTIALS {
        append_block(&mut source, block);
    }
    source.push_str("}\n");
    if PARTIALS == 8 {
        // Consume eight coordinates before the caller's four-coordinate tail,
        // so e.g. 92 inputs still use their correct residue modulo eight.
        source.push_str("loop {\n    if (input_index + 8u > input_dim) { break; }\n");
        append_block(&mut source, 0);
        append_block(&mut source, 1);
        source.push_str("}\n");
    }
    source
}

fn cooperative_thin_projection(
    name: &str,
    values: &str,
    base0: &str,
    base1: &str,
    partials: usize,
) -> String {
    assert!(matches!(partials, 4 | 8));
    include_str!("gpu_predict_half_thin.wgsl")
        .replace("/*__NAME__*/", name)
        .replace("/*__VALUES__*/", values)
        .replace("/*__BASE0__*/", base0)
        .replace("/*__BASE1__*/", base1)
        .replace("/*__PARTIALS__*/", &partials.to_string())
        .replace("/*__OUTPUT_LIMIT__*/", &(128 / partials).to_string())
        .replace("/*__UNROLL_SPAN__*/", &(partials * 4).to_string())
        .replace("/*__GROUP_WORD__*/", if partials == 4 { "Four" } else { "Eight" })
        .replace("/*__PARTIAL_DESCRIPTION__*/", if partials == 4 { "existing four" } else { "eight independent" })
        .replace("/*__DIVISOR_WORD__*/", if partials == 4 { "four" } else { "eight" })
        .replace("/*__INPUT_BLOCK__*/", if partials == 4 { "(input_index - partial)" } else { "(input_index / 4u) * 4u" })
        .replace("/*__COORDINATE__*/", if partials == 4 { "partial" } else { "input_index % 4u" })
        .replace("/*__REDUCTION_DESCRIPTION__*/", if partials == 4 { "Preserve the original (p0+p1)+(p2+p3) reduction for the publishing lane." } else { "Combine eight residues with a balanced half-valued reduction." })
        .replace("/*__EXTRA_REDUCTION__*/", if partials == 4 { "" } else { "    sum0 += Math(subgroupShuffleXor(f32(sum0), 4u));\n    sum1 += Math(subgroupShuffleXor(f32(sum1), 4u));\n" })
}

/// Fuse read-only query preparation into K/V normalization, reusing dead decay
/// scratch: the half kernels with `fused_queries()`.
fn prepare_shared_recurrent_queries(mut shared: String) -> Result<String> {
    let normalize_scales = r#"        let k_scale = extra[row_extra_base + AUX_OFFSET + head];
        let v_scale = extra[row_extra_base + AUX_OFFSET + HEADS + head];
        index = 0u;"#;
    let normalize_scales_with_readout = r#"        let k_scale = extra[row_extra_base + AUX_OFFSET + head];
        let v_scale = extra[row_extra_base + AUX_OFFSET + HEADS + head];
        var key_readout: Math = 0.0;
        index = 0u;"#;
    ensure!(
        shared.contains(normalize_scales),
        "internal shared K/V normalization schedule changed"
    );
    shared = shared.replacen(normalize_scales, normalize_scales_with_readout, 1);
    let normalize_stores = r#"            norm_values[row_small_base + channel] = deformed;
            tmp0[k_index] = deformed * a;
            tmp0[v_index] = tmp0[v_index] / v_norm * v_scale;
            index += 1u;
        }
    }
    workgroupBarrier();
}

fn shared_recurrent_output("#;
    let normalize_stores_with_query = r#"            norm_values[row_small_base + channel] = deformed;
            let deformed_key = deformed * a;
            tmp0[k_index] = deformed_key;
            tmp0[v_index] = tmp0[v_index] / v_norm * v_scale;
            key_readout += bounded_product2(
                deformed_key,
                tmp0[row_large_base + R_OFFSET + channel],
            );
            index += 1u;
        }
        extra[row_extra_base + AUX_OFFSET + head] = key_readout;
        index = 0u;
        loop {
            if (index >= HEAD_SIZE) { break; }
            let channel = base + index;
            let query_index = row_large_base + D_OFFSET + channel;
            tmp1[query_index] = bounded_product2(
                tmp1[query_index],
                tmp0[row_large_base + R_OFFSET + channel],
            ) - key_readout * norm_values[row_small_base + channel];
            index += 1u;
        }
    }
    workgroupBarrier();
}

fn shared_recurrent_output("#;
    ensure!(
        shared.contains(normalize_stores),
        "internal shared normalized K/V stores changed"
    );
    shared = shared.replacen(normalize_stores, normalize_stores_with_query, 1);
    let repeated_readout = r#"    if (lane < SHARED_ROWS * HEADS) {
        let slot = lane / HEADS;
        let head = lane % HEADS;
        let row_large_base = slot * LARGE_STRIDE;
        let row_extra_base = slot * EXTRA_STRIDE;
        let base = head * HEAD_SIZE;
        var key_readout: Math = 0.0;
        var index = 0u;
        loop {
            if (index >= HEAD_SIZE) { break; }
            let channel = base + index;
            key_readout += bounded_product2(
                tmp0[row_large_base + K_OFFSET + channel],
                tmp0[row_large_base + R_OFFSET + channel],
            );
            index += 1u;
        }
        extra[row_extra_base + AUX_OFFSET + head] = key_readout;
    }
    workgroupBarrier();

"#;
    ensure!(
        shared.contains(repeated_readout),
        "internal shared recurrent readout schedule changed"
    );
    shared = shared.replacen(repeated_readout, "", 1);
    let repeated_query = r#"                let query = bounded_product2(
                    tmp1[row_large_base + D_OFFSET + vector_channel],
                    tmp0[row_large_base + R_OFFSET + vector_channel],
                ) - extra[row_extra_base + AUX_OFFSET + head]
                    * norm_values[row_small_base + vector_channel];"#;
    let prepared_query = r#"                let query =
                    tmp1[row_large_base + D_OFFSET + vector_channel];"#;
    ensure!(
        shared.contains(repeated_query),
        "internal shared recurrent query expression changed"
    );
    shared = shared.replacen(repeated_query, prepared_query, 1);
    let repeated_query4 = r#"                    let d = row_large_base + D_OFFSET + c;
                    let r = row_large_base + R_OFFSET + c;
                    let k = row_small_base + c;
                    let query4 = vec4<Math>(tmp1[d], tmp1[d + 1u], tmp1[d + 2u], tmp1[d + 3u])
                        * vec4<Math>(tmp0[r], tmp0[r + 1u], tmp0[r + 2u], tmp0[r + 3u])
                        - extra[row_extra_base + AUX_OFFSET + head]
                            * vec4<Math>(norm_values[k], norm_values[k + 1u], norm_values[k + 2u], norm_values[k + 3u]);"#;
    let prepared_query4 = r#"                    let d = row_large_base + D_OFFSET + c;
                    let query4 = vec4<Math>(tmp1[d], tmp1[d + 1u], tmp1[d + 2u], tmp1[d + 3u]);"#;
    ensure!(
        shared.matches(repeated_query4).count() == 1,
        "internal shared half recurrent query expression changed"
    );
    shared = shared.replacen(repeated_query4, prepared_query4, 1);
    Ok(shared)
}

pub(super) fn cooperative_heads_supported(subgroups: bool, minimum: u32, maximum: u32) -> bool {
    subgroups
        && minimum >= 32
        && minimum <= maximum
        && maximum <= 128
        && 128u32.is_multiple_of(minimum)
        && 128u32.is_multiple_of(maximum)
}

fn choose_max_rows_per_group(
    max_invocations: usize,
    max_size_x: usize,
    max_storage_bytes: usize,
    lanes_per_row: usize,
) -> Option<usize> {
    [4usize, 2, 1].into_iter().find(|rows| {
        rows * lanes_per_row <= max_invocations
            && rows * lanes_per_row <= max_size_x
            && rows * WORKGROUP_BYTES_PER_ROW <= max_storage_bytes
    })
}

fn shared_rows_supported(
    max_invocations: usize,
    max_size_x: usize,
    max_storage_bytes: usize,
) -> bool {
    max_invocations >= 128 && max_size_x >= 128 && max_storage_bytes >= 2 * WORKGROUP_BYTES_PER_ROW
}

/// Extra declarations, three subsequent add targets, and the final reduction.
/// The primary accumulator is declared/initialized by the projection template.
fn projection_accumulators(primary: &str, balanced_half: bool) -> (String, [String; 3], String) {
    if !balanced_half {
        return (
            String::new(),
            std::array::from_fn(|_| primary.to_owned()),
            primary.to_owned(),
        );
    }
    let partials: [String; 3] = std::array::from_fn(|index| format!("{primary}_p{}", index + 1));
    let declarations = partials
        .iter()
        .map(|name| format!("var {name}: Math = 0.0;"))
        .collect::<Vec<_>>()
        .join("\n");
    let result = format!(
        "({primary} + {}) + ({} + {})",
        partials[0], partials[1], partials[2]
    );
    (declarations, partials, result)
}

#[derive(Clone, Copy)]
pub(super) struct PackedLinear {
    pub(super) weight: u32,
    pub(super) bias: u32,
}

#[derive(Clone, Copy)]
pub(super) struct PackedNorm {
    pub(super) weight: u32,
    pub(super) bias: u32,
}

#[derive(Clone, Copy)]
pub(super) struct PackedLayer {
    pub(super) ln: PackedNorm,
    pub(super) lerp: u32,
    pub(super) bonus: u32,
    pub(super) wr: PackedLinear,
    pub(super) wk: PackedLinear,
    pub(super) wv: PackedLinear,
    pub(super) wo: PackedLinear,
    pub(super) k_scale: PackedLinear,
    pub(super) v_scale: PackedLinear,
    pub(super) v_lora_a: PackedLinear,
    pub(super) v_lora_b: PackedLinear,
    pub(super) a_lora_a: PackedLinear,
    pub(super) a_lora_b: PackedLinear,
    pub(super) d_lora_a: PackedLinear,
    pub(super) d_lora_b: PackedLinear,
    pub(super) gate_lora_a: PackedLinear,
    pub(super) gate_lora_b: PackedLinear,
    pub(super) group_norm: PackedNorm,
    pub(super) channel_norm: PackedNorm,
    pub(super) channel_lerp: u32,
    pub(super) channel_wk: PackedLinear,
    pub(super) channel_wv: PackedLinear,
    pub(super) channel_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct GpuLayerMeta {
    ln_w: u32,
    ln_b: u32,
    lerp: u32,
    bonus: u32,
    wr: u32,
    wk: u32,
    wv: u32,
    wo: u32,
    ks_w: u32,
    ks_b: u32,
    vs_w: u32,
    vs_b: u32,
    vl_a: u32,
    vl_b: u32,
    vl_bias: u32,
    al_a: u32,
    al_b: u32,
    al_bias: u32,
    dl_a: u32,
    dl_b: u32,
    dl_bias: u32,
    gl_a: u32,
    gl_b: u32,
    gn_w: u32,
    gn_b: u32,
    cln_w: u32,
    cln_b: u32,
    clerp: u32,
    cwk: u32,
    cwv: u32,
    channel_dim: u32,
    module_index: u32,
    entity_stride: u32,
    local_layer: u32,
}

struct PackedModel {
    values: Vec<f16>,
    full_precision_values: Vec<f32>,
    normalization_values: Vec<f32>,
    /// Uploaded values per feature row: the input width rounded up to the
    /// four-coordinate packing (92 for V1, 168 for V2o's 166 inputs).
    feature_stride: usize,
    features_input: PackedLinear,
    features_norm: PackedNorm,
    features_output: PackedLinear,
    layers: Vec<Vec<PackedLayer>>,
    /// A row's `(stream, layer)` visits in execution order.
    visits: Vec<(usize, usize)>,
    /// The block stream's index, for a model that has one (V3o).
    block_stream: Option<usize>,
    /// The memory update of the model's time-mixing layers.
    memory_update: MemoryUpdate,
    prehead_norm: PackedNorm,
    head_p: PackedLinear,
    p_linear: PackedLinear,
}

/// Weight offsets needed by the observational shader generator. Kept separate
/// from the owned packed buffers so other model schedules can reuse the same
/// qualified arithmetic kernels without cloning weights or shader templates.
pub(super) struct PredictionShaderLayout {
    pub(super) feature_stride: usize,
    pub(super) features_input: PackedLinear,
    pub(super) features_norm: PackedNorm,
    pub(super) features_output: PackedLinear,
    pub(super) prehead_norm: PackedNorm,
    pub(super) head_p: PackedLinear,
    pub(super) p_linear: PackedLinear,
}

impl PackedModel {
    fn from_weights(weights: &SrsRwkvRnnWeights) -> Result<Self> {
        // The shader addresses the streams by position: V1's and V2o's five,
        // or V3o's six with the block stream fourth.
        let block_stream = weights.layout.stream(StreamKind::Block);
        ensure!(
            weights.rwkv_modules.len() == weights.layout.kinds.len()
                && weights.layout.kinds
                    == if block_stream.is_some() {
                        ROUND_ROBIN_SIX_STREAMS.kinds
                    } else {
                        STACKED_FIVE_STREAMS.kinds
                    },
            "GPU predictor requires five RWKV modules, or six with a block stream, got {}",
            weights.rwkv_modules.len()
        );
        let mut packer = WeightPacker::default();
        let input_width = weights.features2card.input_linear.weight.dims()[1];
        let feature_stride = input_width.next_multiple_of(4);
        ensure!(
            input_width == FEATURE_DIM || feature_stride <= 512,
            "GPU predictor supports at most 512 inputs, got {input_width}"
        );
        let features_input =
            packer.linear(&weights.features2card.input_linear, input_width, 512)?;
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
        let prehead_norm = packer.norm(&weights.prehead_norm, CHANNELS)?;
        let head_p = packer.linear(&weights.head_p, CHANNELS, 512)?;
        let p_linear = packer.linear(&weights.p_linear, 512, 4)?;
        if packer.values.len() % 2 != 0 {
            packer.values.push(f16::ZERO);
            packer.full_precision_values.push(0.0);
        }
        debug_assert_eq!(packer.values.len(), packer.full_precision_values.len());
        Ok(Self {
            values: packer.values,
            full_precision_values: packer.full_precision_values,
            normalization_values: packer.normalization_values,
            feature_stride,
            features_input,
            features_norm,
            features_output,
            layers,
            visits: weights.visits.clone(),
            block_stream,
            memory_update: weights.layout.memory_update,
            prehead_norm,
            head_p,
            p_linear,
        })
    }

    fn shader_source(
        &self,
        rows_per_group: usize,
        lanes_per_row: usize,
        precision: GpuPrecision,
        kernel: PredictionKernel,
    ) -> Result<String> {
        let source = PredictionShaderLayout {
            feature_stride: self.feature_stride,
            features_input: self.features_input,
            features_norm: self.features_norm,
            features_output: self.features_output,
            prehead_norm: self.prehead_norm,
            head_p: self.head_p,
            p_linear: self.p_linear,
        }
        .shader_source(rows_per_group, lanes_per_row, precision, kernel)?;
        let shared_rows = kernel == PredictionKernel::SharedRows2;
        let source = match self.block_stream {
            None => source,
            Some(_) => {
                six_stream_prediction_shader(source, self.visits.len(), lanes_per_row, shared_rows)?
            }
        };
        match self.memory_update {
            MemoryUpdate::Rwkv7 => Ok(source),
            MemoryUpdate::SymmetricErase => symmetric_erase_prediction_shader(
                source,
                shared_rows,
                shared_rows && precision.cooperative_kv(),
            ),
        }
    }

    /// The streams the predictor keeps state for.
    fn streams(&self) -> usize {
        self.layers.len()
    }

    /// One entry per visit, in execution order: the shader runs the table
    /// from its first entry to its last. V1's and V2o's visits are each
    /// stream's stack in turn.
    fn layer_metadata(&self) -> Vec<GpuLayerMeta> {
        self.visits
            .iter()
            .map(|&(module_index, local_layer)| {
                let layers = &self.layers[module_index];
                layers[local_layer].gpu_meta(
                    module_index as u32,
                    (layers.len() * STATE_LAYER_ELEMENTS) as u32,
                    local_layer as u32,
                )
            })
            .collect()
    }
}

/// The prediction shader with the symmetric erase as each layer's memory
/// update (`MemoryUpdate::SymmetricErase`, V3o), from RWKV-7's text.
///
/// The shader computes RWKV-7's read-out and bonus term from a row's
/// receptance `r`, its key `a kd` and its deformed key `kd`. Given
/// `sqrt(a) r` for the receptance and `c = sqrt(a) kd` for both keys, the same
/// text computes the symmetric erase's read-out, `S (w (sqrt(a) r) - (c .
/// sqrt(a) r) c) + v (c . sqrt(a) r)`, and the bonus term keeps its value:
/// `(sqrt(a) r) c = r (a kd)` in every channel. So only the step that
/// normalizes the key changes, in each kernel. V1's and V2o's text is
/// untouched.
fn symmetric_erase_prediction_shader(
    mut source: String,
    shared_rows: bool,
    cooperative_kv: bool,
) -> Result<String> {
    let mut replace = |old: &str, new: &str, count: usize| -> Result<()> {
        ensure!(
            source.matches(old).count() == count,
            "GPU prediction shader template changed: expected {count} of {old:?}"
        );
        source = source.replace(old, new);
        Ok(())
    };
    // The one-row kernel is always in the text. A lane owns a head here, so
    // it may rewrite that head's receptance.
    replace(
        "            let deformed = tmp0[k_index] / k_norm * k_scale;\n            \
         let a = tmp1[a_index];\n            \
         norm_values[small_base + channel] = deformed;\n",
        "            let erase_root = sqrt(tmp1[a_index]);\n            \
         tmp0[large_base + R_OFFSET + channel] *= erase_root;\n            \
         let deformed = tmp0[k_index] / k_norm * k_scale * erase_root;\n            \
         let a: Math = 1.0;\n            \
         norm_values[small_base + channel] = deformed;\n",
        1,
    )?;
    // The two-row kernel's own normalization, unless the cooperative half
    // one replaced it.
    replace(
        "            let deformed = tmp0[k_index] / k_norm * k_scale;\n            \
         let a = tmp1[a_index];\n            \
         norm_values[row_small_base + channel] = deformed;\n",
        "            let erase_root = sqrt(tmp1[a_index]);\n            \
         tmp0[row_large_base + R_OFFSET + channel] *= erase_root;\n            \
         let deformed = tmp0[k_index] / k_norm * k_scale * erase_root;\n            \
         let a: Math = 1.0;\n            \
         norm_values[row_small_base + channel] = deformed;\n",
        usize::from(shared_rows && !cooperative_kv),
    )?;
    // The cooperative half normalization: a lane owns one channel.
    replace(
        "        let deformed = k / k_norm * k_scale;\n        \
         let deformed_key = deformed * tmp1[row_large_base + A_OFFSET + channel];\n        \
         let readout = tmp0[row_large_base + R_OFFSET + channel];\n",
        "        let erase_root = sqrt(tmp1[row_large_base + A_OFFSET + channel]);\n        \
         let deformed = k / k_norm * k_scale * erase_root;\n        \
         let deformed_key = deformed;\n        \
         let readout = tmp0[row_large_base + R_OFFSET + channel] * erase_root;\n        \
         tmp0[row_large_base + R_OFFSET + channel] = readout;\n",
        usize::from(cooperative_kv),
    )?;
    Ok(source)
}

/// The prediction shader for V3o's six streams, from the five-stream text.
///
/// The streams are card, deck, note, block, preset and user, and their layers
/// interleave, so three things differ from V1 and V2o: the block stream has
/// its own state buffer and slot, the layer table holds every visit, and each
/// stream keeps its own value residual between its visits. A lane reads only
/// the residual channels it wrote, so the residuals are private to the
/// invocation and need no workgroup storage. V1's and V2o's text is untouched.
fn six_stream_prediction_shader(
    mut source: String,
    visits: usize,
    lanes_per_row: usize,
    shared_rows: bool,
) -> Result<String> {
    fn replace(source: &mut String, old: &str, new: &str, count: usize) -> Result<()> {
        ensure!(
            source.matches(old).count() == count,
            "GPU prediction shader template changed: expected {count} of {old:?}"
        );
        *source = source.replace(old, new);
        Ok(())
    }
    ensure!(
        lanes_per_row > 0 && CHANNELS % lanes_per_row == 0,
        "GPU prediction lanes must divide the channels"
    );
    // Channels per lane in the one-row kernel; the shared kernel's 128 lanes
    // own one channel of each of its two rows.
    let own_channels = CHANNELS / lanes_per_row;
    let carried = (MAX_STREAMS * own_channels).max(if shared_rows { 2 * MAX_STREAMS } else { 0 });
    let kernels = if shared_rows { 2 } else { 1 };

    replace(
        &mut source,
        "    layers: array<LayerMeta, 16>,",
        &format!("    layers: array<LayerMeta, {visits}>,"),
        1,
    )?;
    replace(
        &mut source,
        "if (layer_index >= 16u) { break; }",
        &format!("if (layer_index >= {visits}u) {{ break; }}"),
        kernels,
    )?;
    replace(
        &mut source,
        "@group(0) @binding(9)\nvar<storage, read> model_metadata: ModelMetadata;\n",
        &format!(
            "@group(0) @binding(9)\nvar<storage, read> model_metadata: ModelMetadata;\n\
             @group(0) @binding(10)\nvar<storage, read> block_states: array<f16>;\n\
             var<private> stream_v0: array<Math, {carried}>;\n"
        ),
        1,
    )?;
    replace(
        &mut source,
        "        case 3u: { return preset_states[offset]; }\n",
        "        case 3u: { return block_states[offset]; }\n        case 4u: { return preset_states[offset]; }\n",
        1,
    )?;

    // One-row kernel: six slots per row, and the stream's own residual.
    for slot in 1..5 {
        replace(
            &mut source,
            &format!("    let slot{slot} = query_slots[row * 5u + {slot}u];"),
            &format!("    let slot{slot} = query_slots[row * 6u + {slot}u];"),
            1,
        )?;
    }
    replace(
        &mut source,
        "    let slot0 = query_slots[row * 5u];",
        "    let slot0 = query_slots[row * 6u];\n    let slot5 = query_slots[row * 6u + 5u];",
        1,
    )?;
    replace(
        &mut source,
        "        var state_slot = slot4;\n",
        "        var state_slot = slot5;\n",
        1,
    )?;
    replace(
        &mut source,
        "            case 3u: { state_slot = slot3; }\n",
        "            case 3u: { state_slot = slot3; }\n            case 4u: { state_slot = slot4; }\n",
        1,
    )?;
    replace(
        &mut source,
        "extra[extra_base + V0_OFFSET + channel]",
        &format!("stream_v0[module_index * {own_channels}u + channel / LANES_PER_ROW]"),
        2,
    )?;
    // Layer 0 writes the residual before any later layer of the stream reads
    // it; the shared scratch region V1 clears is not used.
    replace(
        &mut source,
        "        if (layer_info.local_layer == 0u) {\n            clear_v0(lane);\n        }\n",
        "",
        1,
    )?;

    if shared_rows {
        for row in 0..2 {
            for slot in 1..5 {
                replace(
                    &mut source,
                    &format!("    let row{row}_slot{slot} = query_slots[row{row} * 5u + {slot}u];"),
                    &format!("    let row{row}_slot{slot} = query_slots[row{row} * 6u + {slot}u];"),
                    1,
                )?;
            }
            replace(
                &mut source,
                &format!("    let row{row}_slot0 = query_slots[row{row} * 5u];"),
                &format!(
                    "    let row{row}_slot0 = query_slots[row{row} * 6u];\n    \
                     let row{row}_slot5 = query_slots[row{row} * 6u + 5u];"
                ),
                1,
            )?;
            replace(
                &mut source,
                &format!("        var state_slot{row} = row{row}_slot4;\n"),
                &format!("        var state_slot{row} = row{row}_slot5;\n"),
                1,
            )?;
        }
        replace(
            &mut source,
            "            case 3u: {\n                state_slot0 = row0_slot3;\n                state_slot1 = row1_slot3;\n            }\n",
            "            case 3u: {\n                state_slot0 = row0_slot3;\n                state_slot1 = row1_slot3;\n            }\n            \
             case 4u: {\n                state_slot0 = row0_slot4;\n                state_slot1 = row1_slot4;\n            }\n",
            1,
        )?;
        for (old, new) in [
            (
                "fn shared_store_v_and_v0(lane: u32)",
                "fn shared_store_v_and_v0(module_index: u32, lane: u32)",
            ),
            (
                "shared_store_v_and_v0(lane);",
                "shared_store_v_and_v0(module_index, lane);",
            ),
            (
                "fn shared_combine_v(lane: u32)",
                "fn shared_combine_v(module_index: u32, lane: u32)",
            ),
            (
                "shared_combine_v(lane);",
                "shared_combine_v(module_index, lane);",
            ),
        ] {
            replace(&mut source, old, new, 1)?;
        }
        replace(
            &mut source,
            "extra[V0_OFFSET + channel]",
            "stream_v0[module_index]",
            2,
        )?;
        replace(
            &mut source,
            "extra[EXTRA_STRIDE + V0_OFFSET + channel]",
            &format!("stream_v0[{MAX_STREAMS}u + module_index]"),
            2,
        )?;
    }
    Ok(source)
}

/// Replaces the function that starts at `start` and ends where `next` begins.
fn replace_shader_function(
    source: &mut String,
    start: &str,
    next: &str,
    replacement: &str,
) -> Result<()> {
    ensure!(
        source.matches(start).count() == 1,
        "GPU prediction shader template changed: expected one {start:?}"
    );
    let begin = source.find(start).context("checked above")?;
    let end = begin
        + source[begin..]
            .find(next)
            .with_context(|| format!("GPU prediction shader template changed: no {next:?}"))?;
    source.replace_range(begin..end, replacement);
    Ok(())
}

/// Inserts `addition` after the template's one `line`.
fn insert_after_shader_line(source: &mut String, line: &str, addition: &str) -> Result<()> {
    ensure!(
        source.matches(line).count() == 1,
        "GPU prediction shader template changed: expected one {line:?}"
    );
    let end = source.find(line).context("checked above")? + line.len();
    source.insert_str(end, addition);
    Ok(())
}

/// Replaces, inside the function that starts at `function`, the lines from
/// `first` up to `after`.
fn replace_shader_block(
    source: &mut String,
    function: &str,
    first: &str,
    after: &str,
    replacement: &str,
) -> Result<()> {
    ensure!(
        source.matches(function).count() == 1,
        "GPU prediction shader template changed: expected one {function:?}"
    );
    let function_begin = source.find(function).context("checked above")?;
    let function_end = source[function_begin..]
        .find("\n}\n")
        .map_or(source.len(), |end| function_begin + end);
    let body = &source[function_begin..function_end];
    let begin = function_begin
        + body
            .find(first)
            .with_context(|| format!("GPU prediction shader template changed: no {first:?}"))?;
    let end = begin
        + source[begin..function_end]
            .find(after)
            .with_context(|| format!("GPU prediction shader template changed: no {after:?}"))?;
    source.replace_range(begin..end, replacement);
    Ok(())
}

/// Diagnostic fault injection into the kernels with FP32 statistics, to show
/// on a working GPU that the self-check answers a failing one:
/// `collapse` makes every layer normalization return its bias (what an
/// infinite half variance did), `non-finite` reports every row's final
/// statistics as not finite.
const GPU_HALF_FAULT_ENV_VAR: &str = "RWKV_SRS_GPU_HALF_FAULT";

fn inject_half_fault(source: String, kernel_functions: bool) -> Result<String> {
    let fault = match std::env::var(GPU_HALF_FAULT_ENV_VAR) {
        Err(std::env::VarError::NotPresent) => return Ok(source),
        Ok(value) => value,
        Err(error) => bail!("could not read {GPU_HALF_FAULT_ENV_VAR}: {error}"),
    };
    let (healthy, faulty) = match fault.as_str() {
        "" => return Ok(source),
        "collapse" => (
            "let inverse_std = inverseSqrt(half_norm_partials[partials] / f32(count) + 0.00001);",
            "let inverse_std = 0.0 * half_norm_partials[partials];",
        ),
        "non-finite" => (
            "return (bitcast<u32>(value) & 0x7f800000u) == 0x7f800000u;",
            "return value == value;",
        ),
        other => bail!("{GPU_HALF_FAULT_ENV_VAR} must be collapse or non-finite; got {other:?}"),
    };
    // The one-row kernel's functions hold both lines; the two-row kernel's
    // own functions only the normalization's.
    ensure!(
        !kernel_functions || source.contains(healthy),
        "GPU prediction shader template changed: no {healthy:?}"
    );
    Ok(source.replace(healthy, faulty))
}

/// The one-row kernel with its normalization statistics in FP32
/// (`GpuPrecision::fp32_statistics`). The layer normalization is replaced
/// whole. The group normalization and the key/value normalization keep their
/// text but for the statistics, which other specializations do not touch.
fn fp32_statistics_single_row(mut source: String, rows_per_group: usize) -> Result<String> {
    let helpers = include_str!("gpu_predict_half_norm.wgsl").replace(
        "/*__HALF_NORM_PARTIALS__*/",
        &(rows_per_group * NORM_REDUCTION_LANES).to_string(),
    );
    replace_shader_function(&mut source, "fn layer_norm(", "\nfn lerp_part(", &helpers)?;
    insert_after_shader_line(
        &mut source,
        "        probabilities[row] = f32(1.0 - exp0 / (exp0 + exp1 + exp2 + exp3));\n",
        "        if (half_norm_statistic_fault(half_norm_partials[row_in_group * REDUCTION_LANES])) {\n            \
         probabilities[row] = HALF_NORM_FAULT;\n        }\n",
    )?;
    replace_shader_block(
        &mut source,
        "fn normalize_kv(",
        "        var k_sum: Math = 0.0;\n",
        "        let k_scale = extra[extra_base + AUX_OFFSET + lane];\n",
        "        let norms = half_kv_norms(\n            \
         large_base + K_OFFSET + base,\n            \
         large_base + V_OFFSET + base,\n        );\n        \
         let k_norm = Math(norms.x);\n        \
         let v_norm = Math(norms.y);\n        \
         var index = 0u;\n",
    )?;
    replace_shader_block(
        &mut source,
        "fn group_norm_and_bonus(",
        "        var sum: Math = 0.0;\n",
        "        var bonus: Math = 0.0;\n",
        "        let statistics = half_group_statistics(extra_base + OUT_OFFSET + base);\n        \
         let mean = Math(statistics.x);\n        \
         let inverse_std = Math(statistics.y);\n        \
         var index = 0u;\n",
    )?;
    inject_half_fault(source, true)
}

/// The two-row kernel's functions, likewise. The cooperative half files that
/// may replace its group and key/value normalization take their statistics in
/// FP32 themselves.
fn fp32_statistics_shared_rows(mut shared: String) -> Result<String> {
    replace_shader_function(
        &mut shared,
        "fn shared_layer_norm(",
        "\nfn shared_lerp_time(",
        include_str!("gpu_predict_half_shared_norm.wgsl"),
    )?;
    insert_after_shader_line(
        &mut shared,
        "            probabilities[row0 + slot] = f32(1.0 - exp0 / (exp0 + exp1 + exp2 + exp3));\n",
        "            if (half_norm_statistic_fault(half_norm_partials[slot * REDUCTION_LANES])) {\n                \
         probabilities[row0 + slot] = HALF_NORM_FAULT;\n            }\n",
    )?;
    replace_shader_block(
        &mut shared,
        "fn shared_normalize_kv(",
        "        var k_sum: Math = 0.0;\n",
        "        let k_scale = extra[row_extra_base + AUX_OFFSET + head];\n",
        "        let norms = half_kv_norms(\n            \
         row_large_base + K_OFFSET + base,\n            \
         row_large_base + V_OFFSET + base,\n        );\n        \
         let k_norm = Math(norms.x);\n        \
         let v_norm = Math(norms.y);\n        \
         var index = 0u;\n",
    )?;
    replace_shader_block(
        &mut shared,
        "fn shared_group_norm_and_bonus(",
        "        var sum: Math = 0.0;\n",
        "        var bonus: Math = 0.0;\n",
        "        let statistics = half_group_statistics(row_extra_base + OUT_OFFSET + base);\n        \
         let mean = Math(statistics.x);\n        \
         let inverse_std = Math(statistics.y);\n        \
         var index = 0u;\n",
    )?;
    inject_half_fault(shared, false)
}

impl PredictionShaderLayout {
    fn shader_source(
        &self,
        rows_per_group: usize,
        lanes_per_row: usize,
        precision: GpuPrecision,
        kernel: PredictionKernel,
    ) -> Result<String> {
        let mut source = include_str!("gpu_predict.wgsl").to_owned();
        if precision.fp32_statistics() {
            source = fp32_statistics_single_row(source, rows_per_group)?;
        }
        if self.feature_stride != FEATURE_DIM {
            source = widen_single_row_feature_prologue(source, self.feature_stride)?;
        }
        let workgroup_size = match kernel {
            PredictionKernel::SingleRow => rows_per_group * lanes_per_row,
            PredictionKernel::SharedRows2 => 128,
        };
        for (placeholder, value) in [
            ("/*__ROWS_PER_GROUP__*/", rows_per_group),
            ("/*__SMALL_VALUES__*/", rows_per_group * 128),
            ("/*__LARGE_VALUES__*/", rows_per_group * 512),
            (
                "/*__EXTRA_VALUES__*/",
                rows_per_group * EXTRA_VALUES_PER_ROW,
            ),
            ("/*__EXTRA_STRIDE__*/", EXTRA_VALUES_PER_ROW),
            ("/*__LANES_PER_ROW__*/", lanes_per_row),
            ("/*__WORKGROUP_SIZE__*/", workgroup_size),
        ] {
            source = source.replace(placeholder, &value.to_string());
        }
        source = source.replace("/*__MATH_VALUE_TYPE__*/", precision.math_type());
        source = source.replace(
            "/*__HALF_READOUT_FOUR__*/",
            if precision.four_partial_readout() {
                "true"
            } else {
                "false"
            },
        );
        source = source.replace(
            "/*__FULL_F16_MATH__*/",
            if precision.half_math() {
                "true"
            } else {
                "false"
            },
        );
        source = source.replace(
            "/*__MODEL_VALUE_TYPE__*/",
            if precision.fp32_inputs() {
                "f32"
            } else {
                "f16"
            },
        );
        source = source.replace(
            "/*__FEATURE_VALUE_TYPE__*/",
            if precision.fp32_inputs() {
                "f32"
            } else {
                "f16"
            },
        );
        source = source.replace(
            "/*__FULL_F32_MATH__*/",
            if precision.full_f32_math() {
                "true"
            } else {
                "false"
            },
        );
        // Half sums lose useful low bits in long serial accumulation chains.
        // Keep four independent half accumulators and combine pairwise. The
        // FP32 control retains its exact existing operation/reduction order.
        let balanced_half = precision.balanced_half_projections();
        let (sum_extras, [add1, add2, add3], sum_value) =
            projection_accumulators("sum", balanced_half);
        let mut linear_functions = String::new();
        for (name, values, base) in [
            ("x", "x", "small_base"),
            ("norm", "norm_values", "small_base"),
            ("tmp0", "tmp0", "large_base"),
            ("tmp1", "tmp1", "large_base"),
            ("v", "tmp0", "large_base + V_OFFSET"),
            ("d", "tmp1", "large_base + D_OFFSET"),
            ("a", "tmp1", "large_base + A_OFFSET"),
            ("g", "extra", "extra_base + G_OFFSET"),
            ("out", "extra", "extra_base + OUT_OFFSET"),
        ] {
            linear_functions.push_str(&format!(
                r#"
fn linear_{name}(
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
        var sum: Math = 0.0;
        {sum_extras}
        if (bias_offset != INVALID_SLOT) {{
            sum = Math(model_weights[bias_offset + output_index]);
        }}
        var input_index = 0u;
        loop {{
            if (input_index >= input_dim) {{ break; }}
            let packed_offset = weight_offset
                + input_index * output_dim
                + output_index * 4u;
            sum += matrix_product(
                {values}[{base} + input_index],
                Math(model_weights[packed_offset]),
            );
            {add1} += matrix_product(
                {values}[{base} + input_index + 1u],
                Math(model_weights[packed_offset + 1u]),
            );
            {add2} += matrix_product(
                {values}[{base} + input_index + 2u],
                Math(model_weights[packed_offset + 2u]),
            );
            {add3} += matrix_product(
                {values}[{base} + input_index + 3u],
                Math(model_weights[packed_offset + 3u]),
            );
            input_index += 4u;
        }}
        set_scratch_value(output, output_index, {sum_value});
        output_index += LANES_PER_ROW;
    }}
    workgroupBarrier();
}}
"#
            ));
        }
        source = source.replace("/*__LINEAR_FUNCTIONS__*/", &linear_functions);
        let shared_row_functions = if kernel == PredictionKernel::SharedRows2 {
            ensure!(
                rows_per_group == 2 && lanes_per_row == 128,
                "shared-row predictor requires two rows and 128 projection lanes"
            );
            let mut shared = include_str!("gpu_predict_shared_rows.wgsl").to_owned();
            if precision.fp32_statistics() {
                shared = fp32_statistics_shared_rows(shared)?;
            }
            if self.feature_stride != FEATURE_DIM {
                shared = widen_shared_rows_feature_prologue(shared, self.feature_stride)?;
            }
            let cooperative = precision.cooperative_heads();
            for (marker, value) in [
                (
                    "/*__HALF_HEAD_HELPERS__*/",
                    if cooperative {
                        include_str!("gpu_predict_half_group_norm.wgsl")
                    } else {
                        ""
                    },
                ),
                (
                    "/*__HALF_HEAD_CALL__*/",
                    if cooperative {
                        "if (FULL_F16_MATH) { half_shared_group_norm_and_bonus(layer_info); return; }"
                    } else {
                        ""
                    },
                ),
                (
                    "/*__HALF_HEAD_ARGUMENTS__*/",
                    if cooperative {
                        "@builtin(subgroup_id) half_subgroup: u32, @builtin(subgroup_size) half_subgroup_size: u32, @builtin(subgroup_invocation_id) half_subgroup_lane: u32,"
                    } else {
                        ""
                    },
                ),
                (
                    "/*__HALF_HEAD_INDEX__*/",
                    if cooperative {
                        "half_head_lane = half_subgroup * half_subgroup_size + half_subgroup_lane;"
                    } else {
                        ""
                    },
                ),
            ] {
                shared = shared.replace(marker, value);
            }
            // Keep the old experimental half normalization only as a benchmark
            // control; ordinary full-half predictions scale before squaring.
            shared = shared.replace(
                "/*__STABLE_HALF_GROUP_NORM__*/",
                if precision == GpuPrecision::FullF16LegacyNorm {
                    "false"
                } else {
                    "true"
                },
            );
            let (extras0, [add01, add02, add03], mut sum_value0) =
                projection_accumulators("sum0", balanced_half);
            let (extras1, [add11, add12, add13], mut sum_value1) =
                projection_accumulators("sum1", balanced_half);
            let mut shared_sum_extras = format!("{extras0}\n{extras1}");
            let wide_eight = precision == GpuPrecision::FullF16WidePartials8;
            if wide_eight {
                for row in 0..2 {
                    for partial in 4..8 {
                        shared_sum_extras
                            .push_str(&format!("\nvar sum{row}_p{partial}: Math = 0.0;"));
                    }
                }
                sum_value0 =
                    format!("({sum_value0}) + ((sum0_p4 + sum0_p5) + (sum0_p6 + sum0_p7))");
                sum_value1 =
                    format!("({sum_value1}) + ((sum1_p4 + sum1_p5) + (sum1_p6 + sum1_p7))");
            }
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
                let thin_call = if let Some(partials) = precision.thin_projection_partials() {
                    shared_linear_functions.push_str(&cooperative_thin_projection(
                        name, values, base0, base1, partials,
                    ));
                    let output_limit = 128 / partials;
                    format!("    if (output_dim <= {output_limit}u && input_dim % {partials}u == 0u) {{ half_thin_linear_{name}(output, input_dim, output_dim, weight_offset, bias_offset); return; }}\n")
                } else {
                    String::new()
                };
                let unrolled_loop = if wide_eight {
                    unrolled_shared_projection(
                        values,
                        base0,
                        base1,
                        [
                            "sum0", &add01, &add02, &add03, "sum0_p4", "sum0_p5", "sum0_p6",
                            "sum0_p7",
                        ],
                        [
                            "sum1", &add11, &add12, &add13, "sum1_p4", "sum1_p5", "sum1_p6",
                            "sum1_p7",
                        ],
                    )
                } else if precision.unrolled_half_projections() {
                    unrolled_shared_projection(
                        values,
                        base0,
                        base1,
                        ["sum0", &add01, &add02, &add03],
                        ["sum1", &add11, &add12, &add13],
                    )
                } else {
                    String::new()
                };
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
{thin_call}    var output_index = lane;
    loop {{
        if (output_index >= output_dim) {{ break; }}
        var sum0: Math = 0.0;
        var sum1: Math = 0.0;
        {shared_sum_extras}
        if (bias_offset != INVALID_SLOT) {{
            let bias = Math(model_weights[bias_offset + output_index]);
            sum0 = bias;
            sum1 = bias;
        }}
        var input_index = 0u;
        {unrolled_loop}
        loop {{
            if (input_index >= input_dim) {{ break; }}
            let packed_offset = weight_offset
                + input_index * output_dim
                + output_index * 4u;
            let weight0 = Math(model_weights[packed_offset]);
            let weight1 = Math(model_weights[packed_offset + 1u]);
            let weight2 = Math(model_weights[packed_offset + 2u]);
            let weight3 = Math(model_weights[packed_offset + 3u]);
            sum0 += matrix_product({values}[{base0} + input_index], weight0);
            {add01} += matrix_product({values}[{base0} + input_index + 1u], weight1);
            {add02} += matrix_product({values}[{base0} + input_index + 2u], weight2);
            {add03} += matrix_product({values}[{base0} + input_index + 3u], weight3);
            sum1 += matrix_product({values}[{base1} + input_index], weight0);
            {add11} += matrix_product({values}[{base1} + input_index + 1u], weight1);
            {add12} += matrix_product({values}[{base1} + input_index + 2u], weight2);
            {add13} += matrix_product({values}[{base1} + input_index + 3u], weight3);
            input_index += 4u;
        }}
        shared_set_scratch_value(output, 0u, output_index, {sum_value0});
        shared_set_scratch_value(output, 1u, output_index, {sum_value1});
        output_index += SHARED_LANES;
    }}
    workgroupBarrier();
}}
"#
                ));
            }
            shared = shared.replace("/*__SHARED_LINEAR_FUNCTIONS__*/", &shared_linear_functions);
            if precision.fused_queries() {
                shared = prepare_shared_recurrent_queries(shared)?;
            }
            if precision.cooperative_kv() {
                let start = shared
                    .find("fn shared_normalize_kv(")
                    .context("internal shared K/V entry point changed")?;
                let end = start
                    + shared[start..]
                        .find("\nfn shared_recurrent_output(")
                        .context("internal shared K/V function boundary changed")?;
                shared.replace_range(start..end, include_str!("gpu_predict_half_kv.wgsl"));
                let old_output =
                    "* extra[row_extra_base + AUX_OFFSET + head];\n            slot += 1u;";
                ensure!(
                    shared.matches(old_output).count() == 1,
                    "internal shared K/V output read changed"
                );
                shared = shared.replacen(old_output,
                    "* extra[row_extra_base + AUX_OFFSET + 2u * HEADS + head];\n            slot += 1u;", 1);
            }
            shared
        } else {
            String::new()
        };
        source = source.replace("/*__SHARED_ROW_FUNCTIONS__*/", &shared_row_functions);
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
            ("/*__P_LINEAR_W__*/", self.p_linear.weight),
            ("/*__P_LINEAR_B__*/", self.p_linear.bias),
        ] {
            source = source.replace(placeholder, &value.to_string());
        }

        if source.contains("/*__") {
            bail!("internal GPU shader template has an unresolved placeholder");
        }
        Ok(source)
    }
}

impl PackedLayer {
    pub(super) fn gpu_meta(
        self,
        module_index: u32,
        entity_stride: u32,
        local_layer: u32,
    ) -> GpuLayerMeta {
        GpuLayerMeta {
            ln_w: self.ln.weight,
            ln_b: self.ln.bias,
            lerp: self.lerp,
            bonus: self.bonus,
            wr: self.wr.weight,
            wk: self.wk.weight,
            wv: self.wv.weight,
            wo: self.wo.weight,
            ks_w: self.k_scale.weight,
            ks_b: self.k_scale.bias,
            vs_w: self.v_scale.weight,
            vs_b: self.v_scale.bias,
            vl_a: self.v_lora_a.weight,
            vl_b: self.v_lora_b.weight,
            vl_bias: self.v_lora_b.bias,
            al_a: self.a_lora_a.weight,
            al_b: self.a_lora_b.weight,
            al_bias: self.a_lora_b.bias,
            dl_a: self.d_lora_a.weight,
            dl_b: self.d_lora_b.weight,
            dl_bias: self.d_lora_b.bias,
            gl_a: self.gate_lora_a.weight,
            gl_b: self.gate_lora_b.weight,
            gn_w: self.group_norm.weight,
            gn_b: self.group_norm.bias,
            cln_w: self.channel_norm.weight,
            cln_b: self.channel_norm.bias,
            clerp: self.channel_lerp,
            cwk: self.channel_wk.weight,
            cwv: self.channel_wv.weight,
            channel_dim: self.channel_dim,
            module_index,
            entity_stride,
            local_layer,
        }
    }
}

#[derive(Default)]
pub(super) struct WeightPacker {
    pub(super) values: Vec<f16>,
    pub(super) full_precision_values: Vec<f32>,
    pub(super) normalization_values: Vec<f32>,
}

impl WeightPacker {
    fn tensor(&mut self, tensor: &candle_core::Tensor, expected: usize, name: &str) -> Result<u32> {
        ensure!(
            tensor.elem_count() == expected,
            "{name} expected {expected} values, got {} with shape {:?}",
            tensor.elem_count(),
            tensor.dims()
        );
        let offset =
            u32::try_from(self.values.len()).context("model weight buffer is too large")?;
        let data = f32_tensor_data(tensor)?;
        for value in data.as_slice()?.iter().copied() {
            self.values.push(f16::from_f32(value));
            self.full_precision_values.push(value);
        }
        Ok(offset)
    }

    fn normalization_tensor(
        &mut self,
        tensor: &candle_core::Tensor,
        expected: usize,
        name: &str,
    ) -> Result<u32> {
        ensure!(
            tensor.elem_count() == expected,
            "{name} expected {expected} values, got {} with shape {:?}",
            tensor.elem_count(),
            tensor.dims()
        );
        let offset = u32::try_from(self.normalization_values.len())
            .context("FP32 normalization weight buffer is too large")?;
        let data = f32_tensor_data(tensor)?;
        self.normalization_values
            .extend_from_slice(data.as_slice()?);
        Ok(offset)
    }

    pub(super) fn linear(
        &mut self,
        linear: &LinearWeights,
        input: usize,
        output: usize,
    ) -> Result<PackedLinear> {
        ensure!(
            linear.weight.dims() == [output, input],
            "linear expected weight shape [{output}, {input}], got {:?}",
            linear.weight.dims()
        );
        let weight =
            u32::try_from(self.values.len()).context("model weight buffer is too large")?;
        let data = f32_tensor_data(&linear.weight)?;
        let values = data.as_slice()?;
        for input_base in (0..input).step_by(4) {
            for output_index in 0..output {
                let row = &values[output_index * input..][..input];
                // The GPU reads four adjacent input coordinates at a time.
                // Non-multiple widths (V2o has 166 features) use an explicit
                // zero-padded final group; callers pad the matching input too.
                for index in input_base..input_base + 4 {
                    let value = row.get(index).copied().unwrap_or(0.0);
                    self.values.push(f16::from_f32(value));
                    self.full_precision_values.push(value);
                }
            }
        }
        let bias = match linear.bias.as_ref() {
            Some(bias) => self.tensor(bias, output, "linear.bias")?,
            None => INVALID_OFFSET,
        };
        Ok(PackedLinear { weight, bias })
    }

    pub(super) fn norm(&mut self, norm: &LayerNormWeights, size: usize) -> Result<PackedNorm> {
        Ok(PackedNorm {
            weight: self.normalization_tensor(&norm.weight, size, "norm.weight")?,
            bias: self.tensor(&norm.bias, size, "norm.bias")?,
        })
    }

    pub(super) fn layer(&mut self, layer: &Rwkv7RnnLayerWeights) -> Result<PackedLayer> {
        let time = &layer.time_mixer;
        let channel = &layer.channel_mixer;
        ensure!(
            time.n_heads == 4 && time.head_size == 32,
            "GPU predictor requires 4x32 heads"
        );
        ensure!(
            channel.channel_dim <= 512,
            "channel hidden dimension exceeds GPU scratch size"
        );
        let ln = self.norm(&time.layer_norm, CHANNELS)?;
        let lerp = self.tensor(&time.rkvdag_lerp, 8 * CHANNELS, "time lerp")?;
        let bonus = self.tensor(&time.bonus, CHANNELS, "time bonus")?;
        let wr = self.linear(&time.w_r, CHANNELS, CHANNELS)?;
        let wk = self.linear(&time.w_k, CHANNELS, CHANNELS)?;
        let wv = self.linear(&time.w_v, CHANNELS, CHANNELS)?;
        let wo = self.linear(&time.w_o, CHANNELS, CHANNELS)?;
        let k_scale = self.linear(&time.k_scale_linear, CHANNELS, 4)?;
        let v_scale = self.linear(&time.v_scale_linear, CHANNELS, 4)?;
        let v_lora_a = self.linear(&time.v_lora_simple.a, CHANNELS, 8)?;
        let v_lora_b = self.linear(&time.v_lora_simple.b_and_lamb, 8, CHANNELS)?;
        let a_lora_a = self.linear(&time.a_lora_simple.a, CHANNELS, 16)?;
        let a_lora_b = self.linear(&time.a_lora_simple.b_and_lamb, 16, CHANNELS)?;
        let d_lora_a = self.linear(&time.d_lora_mlp.a, CHANNELS, 16)?;
        let d_lora_b = self.linear(&time.d_lora_mlp.b_and_lamb, 16, CHANNELS)?;
        let gate_lora_a = self.linear(&time.gate_lora.a, CHANNELS, 16)?;
        let gate_lora_b = self.linear(&time.gate_lora.b, 16, CHANNELS)?;
        let group_norm = PackedNorm {
            weight: self.normalization_tensor(
                &time.out_group_norm.weight,
                CHANNELS,
                "group norm weight",
            )?,
            bias: self.tensor(&time.out_group_norm.bias, CHANNELS, "group norm bias")?,
        };
        let channel_norm = self.norm(&channel.layer_norm, CHANNELS)?;
        let channel_lerp = self.tensor(&channel.lerp_k, CHANNELS, "channel lerp")?;
        let channel_wk = self.linear(&channel.w_k, CHANNELS, channel.channel_dim)?;
        let channel_wv = self.linear(&channel.w_v, channel.channel_dim, CHANNELS)?;
        Ok(PackedLayer {
            ln,
            lerp,
            bonus,
            wr,
            wk,
            wv,
            wo,
            k_scale,
            v_scale,
            v_lora_a,
            v_lora_b,
            a_lora_a,
            a_lora_b,
            d_lora_a,
            d_lora_b,
            gate_lora_a,
            gate_lora_b,
            group_norm,
            channel_norm,
            channel_lerp,
            channel_wk,
            channel_wv,
            channel_dim: channel.channel_dim as u32,
        })
    }
}

struct StateArena {
    name: &'static str,
    buffer: wgpu::Buffer,
    slots: HashMap<i64, u32>,
    free_slots: Vec<u32>,
    next_slot: usize,
    layers: usize,
    capacity: usize,
    max_capacity: usize,
    direct_pack: bool,
}

#[derive(Default)]
struct StateArenaUndo {
    uploaded_bytes: u64,
    topology_changed: bool,
    retired_slot: bool,
}

fn retire_slot(slots: &mut HashMap<i64, u32>, free_slots: &mut Vec<u32>, identity: i64) -> bool {
    let Some(slot) = slots.remove(&identity) else {
        return false;
    };
    // Requested-only population may insert mature queries after a new answer.
    // Undo must not move surviving states or invalidate their cached slots.
    free_slots.push(slot);
    true
}

impl StateArena {
    fn new_for_ids(
        context: &GpuContext,
        name: &'static str,
        layers: usize,
        states: &BTreeMap<i64, NativeRnnModuleState>,
        flat_states: &BTreeMap<i64, FlatNativeRnnModuleState>,
        identities: Option<BTreeSet<i64>>,
        direct_pack: bool,
    ) -> Result<(Self, u64)> {
        let Some(identities) = identities else {
            return Self::new(context, name, layers, states, flat_states, direct_pack);
        };
        if identities.len() >= states.len() + flat_states.len()
            && states
                .keys()
                .chain(flat_states.keys())
                .all(|id| identities.contains(id))
        {
            // Complete scans already request the loaded arena: use the old
            // borrowed packer without cloning per-state tensor handles.
            return Self::new(context, name, layers, states, flat_states, direct_pack);
        }
        // Clone cheap tensor/flat-state handles, not their values. Look up
        // selected IDs rather than scanning the entire checkpoint.
        let selected = identities
            .iter()
            .filter_map(|id| states.get(id).map(|state| (*id, state.clone())))
            .collect();
        let selected_flat = identities
            .iter()
            .filter_map(|id| flat_states.get(id).map(|state| (*id, state.clone())))
            .collect();
        Self::new(
            context,
            name,
            layers,
            &selected,
            &selected_flat,
            direct_pack,
        )
    }

    fn new(
        context: &GpuContext,
        name: &'static str,
        layers: usize,
        states: &BTreeMap<i64, NativeRnnModuleState>,
        flat_states: &BTreeMap<i64, FlatNativeRnnModuleState>,
        direct_pack: bool,
    ) -> Result<(Self, u64)> {
        let entry_bytes = layers * STATE_LAYER_ELEMENTS * std::mem::size_of::<f16>();
        let max_buffer_bytes = context
            .limits
            .max_buffer_size
            .min(context.limits.max_storage_buffer_binding_size)
            as usize;
        let max_capacity = max_buffer_bytes / entry_bytes;
        let state_count = states
            .len()
            .checked_add(flat_states.len())
            .context("GPU state arena entry count overflow")?;
        ensure!(
            state_count <= max_capacity,
            "{name} FP16 state requires {state_count} entries but this GPU supports at most {max_capacity}"
        );
        // Keep the persistent allocation close to the selected checkpoint
        // scope. Large full checkpoints already consume multiple GiB in FP16;
        // a large geometric reserve would defeat partial loading's purpose.
        let headroom = (state_count / 64).max(8);
        let capacity = (state_count + headroom).clamp(1, max_capacity.max(1));
        let buffer = context.create_buffer(&wgpu::BufferDescriptor {
            label: Some(name),
            size: (capacity * entry_bytes).max(4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })?;
        let mut slots = HashMap::with_capacity(state_count);
        let chunk_entries = (INITIAL_UPLOAD_CHUNK_BYTES / entry_bytes).max(1);
        let mut chunk = Vec::with_capacity(chunk_entries * layers * STATE_LAYER_ELEMENTS);
        let mut chunk_start = 0usize;
        let mut uploaded_bytes = 0u64;
        let mut states = states.iter().peekable();
        let mut flat_states = flat_states.iter().peekable();
        let mut slot = 0usize;
        loop {
            let (identity, state, flat_state) = match (states.peek(), flat_states.peek()) {
                (Some((state_id, _)), Some((flat_id, _))) => match state_id.cmp(flat_id) {
                    std::cmp::Ordering::Less => {
                        let (identity, state) = states.next().expect("peeked canonical state");
                        (identity, Some(state), None)
                    }
                    std::cmp::Ordering::Greater => {
                        let (identity, state) = flat_states.next().expect("peeked flat state");
                        (identity, None, Some(state))
                    }
                    std::cmp::Ordering::Equal => {
                        bail!("{name} identity {state_id} exists in flat and canonical CPU state");
                    }
                },
                (Some(_), None) => {
                    let (identity, state) = states.next().expect("peeked canonical state");
                    (identity, Some(state), None)
                }
                (None, Some(_)) => {
                    let (identity, state) = flat_states.next().expect("peeked flat state");
                    (identity, None, Some(state))
                }
                (None, None) => break,
            };
            if chunk.is_empty() {
                chunk_start = slot;
            }
            slots.insert(*identity, slot as u32);
            if let Some(state) = state {
                append_state_f16(&mut chunk, state, layers, name, direct_pack)?;
            } else {
                append_flat_state_f16(
                    &mut chunk,
                    flat_state.expect("selected flat state exists"),
                    layers,
                    name,
                    direct_pack,
                )?;
            }
            if chunk.len() >= chunk_entries * layers * STATE_LAYER_ELEMENTS {
                context.write_buffer(
                    "initial FP16 state upload",
                    &buffer,
                    (chunk_start * entry_bytes) as u64,
                    bytemuck::cast_slice(&chunk),
                )?;
                uploaded_bytes += (chunk.len() * std::mem::size_of::<f16>()) as u64;
                context.queue.submit([]);
                context
                    .device
                    .poll(wgpu::PollType::Poll)
                    .context("FP16 state upload polling failed")?;
                chunk.clear();
            }
            slot += 1;
        }
        if !chunk.is_empty() {
            context.write_buffer(
                "initial FP16 state upload",
                &buffer,
                (chunk_start * entry_bytes) as u64,
                bytemuck::cast_slice(&chunk),
            )?;
            uploaded_bytes += (chunk.len() * std::mem::size_of::<f16>()) as u64;
            context.queue.submit([]);
            context
                .device
                .poll(wgpu::PollType::Poll)
                .context("FP16 state upload polling failed")?;
        }
        Ok((
            Self {
                name,
                buffer,
                slots,
                free_slots: Vec::new(),
                next_slot: state_count,
                layers,
                capacity,
                max_capacity,
                direct_pack,
            },
            uploaded_bytes,
        ))
    }

    fn singleton(
        context: &GpuContext,
        name: &'static str,
        layers: usize,
        state: Option<&NativeRnnModuleState>,
        flat_state: Option<&FlatNativeRnnModuleState>,
        direct_pack: bool,
    ) -> Result<(Self, u64)> {
        let states = state
            .map(|state| BTreeMap::from([(0i64, state.clone())]))
            .unwrap_or_default();
        let flat_states = flat_state
            .map(|state| BTreeMap::from([(0i64, state.clone())]))
            .unwrap_or_default();
        Self::new(context, name, layers, &states, &flat_states, direct_pack)
    }

    fn slot(&self, identity: i64) -> u32 {
        self.slots.get(&identity).copied().unwrap_or(INVALID_OFFSET)
    }

    fn entry_bytes(&self) -> usize {
        self.layers * STATE_LAYER_ELEMENTS * std::mem::size_of::<f16>()
    }

    fn allocated_bytes(&self) -> usize {
        self.capacity * self.entry_bytes()
    }

    fn reserve_slot(&mut self) -> u32 {
        self.free_slots.pop().unwrap_or_else(|| {
            let slot = self.next_slot as u32;
            self.next_slot += 1;
            slot
        })
    }

    fn populate(
        &mut self,
        context: &GpuContext,
        identities: impl Iterator<Item = i64>,
        states: &BTreeMap<i64, NativeRnnModuleState>,
        flat_states: &BTreeMap<i64, FlatNativeRnnModuleState>,
    ) -> Result<u64> {
        let missing = identities
            .filter(|id| !self.slots.contains_key(id))
            .collect::<BTreeSet<_>>();
        if missing.is_empty() {
            return Ok(0);
        }
        let required = self.next_slot + missing.len().saturating_sub(self.free_slots.len());
        self.grow_to(context, required)?;
        self.slots.reserve(missing.len());
        let chunk_entries = (INITIAL_UPLOAD_CHUNK_BYTES / self.entry_bytes()).max(1);
        let mut values = Vec::with_capacity(
            chunk_entries.min(missing.len()) * self.layers * STATE_LAYER_ELEMENTS,
        );
        let mut staged: Vec<(i64, u32)> = Vec::with_capacity(chunk_entries.min(missing.len()));
        let mut uploaded_bytes = 0;
        for identity in missing {
            let slot = self.reserve_slot();
            if !staged.is_empty()
                && (staged.len() == chunk_entries || slot != staged[0].1 + staged.len() as u32)
            {
                uploaded_bytes += self.upload_staged(context, &values, &staged)?;
                values.clear();
                staged.clear();
            }
            match (states.get(&identity), flat_states.get(&identity)) {
                (Some(state), None) => {
                    append_state_f16(&mut values, state, self.layers, self.name, self.direct_pack)?
                }
                (None, Some(state)) => append_flat_state_f16(
                    &mut values,
                    state,
                    self.layers,
                    self.name,
                    self.direct_pack,
                )?,
                (Some(_), Some(_)) => bail!(
                    "{} identity {identity} exists in flat and canonical CPU state",
                    self.name
                ),
                (None, None) => bail!(
                    "{} identity {identity} has no canonical CPU state",
                    self.name
                ),
            }
            staged.push((identity, slot));
        }
        if !staged.is_empty() {
            uploaded_bytes += self.upload_staged(context, &values, &staged)?;
        }
        Ok(uploaded_bytes)
    }

    fn upload_staged(
        &mut self,
        context: &GpuContext,
        values: &[f16],
        staged: &[(i64, u32)],
    ) -> Result<u64> {
        context.write_buffer(
            "requested FP16 state upload",
            &self.buffer,
            u64::from(staged[0].1) * self.entry_bytes() as u64,
            bytemuck::cast_slice(values),
        )?;
        // Publish only successfully enqueued rows. Failed population invalidates
        // this optional cache after pending prediction readbacks are drained.
        self.slots.extend(staged.iter().copied());
        context.queue.submit([]);
        context
            .device
            .poll(wgpu::PollType::Poll)
            .context("requested FP16 state upload polling failed")?;
        Ok(std::mem::size_of_val(values) as u64)
    }

    fn update(
        &mut self,
        context: &GpuContext,
        identity: i64,
        state: &NativeRnnModuleState,
    ) -> Result<(u64, bool)> {
        let mut resized = false;
        let slot = if let Some(slot) = self.slots.get(&identity).copied() {
            slot
        } else {
            if self.free_slots.is_empty() && self.next_slot == self.capacity {
                self.grow_to(context, self.next_slot + 1)?;
                resized = true;
            }
            let slot = self.reserve_slot();
            self.slots.insert(identity, slot);
            slot
        };
        let mut values = Vec::with_capacity(self.layers * STATE_LAYER_ELEMENTS);
        append_state_f16(&mut values, state, self.layers, self.name, self.direct_pack)?;
        context.write_buffer(
            "incremental FP16 state upload",
            &self.buffer,
            u64::from(slot) * self.entry_bytes() as u64,
            bytemuck::cast_slice(&values),
        )?;
        Ok(((values.len() * std::mem::size_of::<f16>()) as u64, resized))
    }

    fn restore_after_undo(
        &mut self,
        context: &GpuContext,
        identity: i64,
        state: Option<&NativeRnnModuleState>,
    ) -> Result<StateArenaUndo> {
        if let Some(state) = state {
            let topology_changed = !self.slots.contains_key(&identity);
            let (uploaded_bytes, _) = self.update(context, identity, state)?;
            return Ok(StateArenaUndo {
                uploaded_bytes,
                topology_changed,
                retired_slot: false,
            });
        }

        if !retire_slot(&mut self.slots, &mut self.free_slots, identity) {
            // The failed process path can restore an undo frame before the GPU
            // update reached this arena. In that case there is nothing to do.
            return Ok(StateArenaUndo::default());
        }
        // Reuse this hole on the next insertion, even if population made it
        // non-tail. No surviving identity changes its slot.
        Ok(StateArenaUndo {
            uploaded_bytes: 0,
            topology_changed: true,
            retired_slot: true,
        })
    }

    fn grow_to(&mut self, context: &GpuContext, required: usize) -> Result<()> {
        if required <= self.capacity {
            return Ok(());
        }
        ensure!(
            required <= self.max_capacity,
            "{} FP16 state buffer is at this GPU's binding-size limit",
            self.name
        );
        let new_capacity = (self.capacity + self.capacity / 8 + 8)
            .max(required + (required / 64).max(8))
            .min(self.max_capacity);
        let new_buffer = context.create_buffer(&wgpu::BufferDescriptor {
            label: Some(self.name),
            size: (new_capacity * self.entry_bytes()) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })?;
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rwkv-srs grow state arena"),
            });
        let used_bytes = self.next_slot * self.entry_bytes();
        if used_bytes != 0 {
            encoder.copy_buffer_to_buffer(&self.buffer, 0, &new_buffer, 0, used_bytes as u64);
        }
        context.queue.submit([encoder.finish()]);
        self.buffer = new_buffer;
        self.capacity = new_capacity;
        Ok(())
    }
}

fn append_state_f16(
    output: &mut Vec<f16>,
    state: &NativeRnnModuleState,
    layers: usize,
    name: &str,
    direct: bool,
) -> Result<()> {
    ensure!(
        state.time_x_shift_b1c_by_layer.len() == layers
            && state.time_state_b1hkk_by_layer.len() == layers
            && state.channel_state_b1c_by_layer.len() == layers,
        "{name} expected {layers} layers of each recurrent state"
    );
    let start_len = output.len();
    for layer in 0..layers {
        append_tensor_f16(
            output,
            &state.time_x_shift_b1c_by_layer[layer],
            128,
            name,
            direct,
        )?;
        append_tensor_f16(
            output,
            &state.time_state_b1hkk_by_layer[layer],
            4 * 32 * 32,
            name,
            direct,
        )?;
        append_tensor_f16(
            output,
            &state.channel_state_b1c_by_layer[layer],
            128,
            name,
            direct,
        )?;
    }
    ensure!(
        output.len() - start_len == layers * STATE_LAYER_ELEMENTS,
        "{name} packed state length mismatch"
    );
    Ok(())
}

fn append_flat_state_f16(
    output: &mut Vec<f16>,
    state: &FlatNativeRnnModuleState,
    layers: usize,
    name: &str,
    direct: bool,
) -> Result<()> {
    ensure!(
        state.layers() == layers,
        "{name} expected {layers} flat recurrent-state layers, got {}",
        state.layers()
    );
    let expected = layers * STATE_LAYER_ELEMENTS;
    if direct {
        if let Some(values) = state.fp16_values() {
            ensure!(
                values.len() == expected,
                "{name} expected {expected} flat recurrent-state values, got {}",
                values.len()
            );
            output.extend_from_slice(values);
        } else {
            let values = state.values();
            ensure!(
                values.len() == expected,
                "{name} expected {expected} flat recurrent-state values, got {}",
                values.len()
            );
            crate::state_precision::append_fp16_values(output, &values);
        }
        return Ok(());
    }
    ensure!(
        state.values().len() == expected,
        "{name} expected {expected} flat recurrent-state values, got {}",
        state.values().len()
    );
    output.extend(crate::state_precision::fp16_values(&state.values()));
    Ok(())
}

pub(super) fn append_tensor_f16(
    output: &mut Vec<f16>,
    tensor: &candle_core::Tensor,
    expected: usize,
    name: &str,
    direct: bool,
) -> Result<()> {
    ensure!(
        tensor.elem_count() == expected,
        "{name} state tensor expected {expected} values, got {} with shape {:?}",
        tensor.elem_count(),
        tensor.dims()
    );
    if direct && tensor.dtype() == candle_core::DType::F16 {
        crate::state_precision::with_fp16_tensor_values(tensor, |values| {
            output.extend_from_slice(values);
            Ok(())
        })?;
    } else {
        let data = f32_tensor_data(tensor)?;
        if direct {
            crate::state_precision::append_fp16_values(output, data.as_slice()?);
        } else {
            output.extend(crate::state_precision::fp16_values(data.as_slice()?));
        }
    }
    Ok(())
}

#[derive(Default, Clone)]
pub(super) struct GpuProfile {
    pub(super) initialization_ns: u128,
    pub(super) weight_upload_bytes: u64,
    pub(super) fp16_weight_upload_bytes: u64,
    pub(super) fp32_weight_upload_bytes: u64,
    pub(super) normalization_weight_upload_bytes: u64,
    pub(super) initial_state_upload_bytes: u64,
    pub(super) initial_state_upload_ns: u128,
    pub(super) membership_state_upload_bytes: u64,
    pub(super) membership_state_upload_ns: u128,
    pub(super) update_count: u64,
    pub(super) update_bytes: u64,
    pub(super) update_ns: u128,
    pub(super) undo_update_count: u64,
    pub(super) undo_update_bytes: u64,
    pub(super) undo_update_ns: u128,
    pub(super) undo_retired_slots: u64,
    pub(super) synchronization_count: u64,
    pub(super) synchronization_wait_ns: u128,
    pub(super) last_synchronization_wait_ns: u128,
    pub(super) prediction_calls: u64,
    pub(super) prediction_rows: u64,
    pub(super) flat_feature_rows: u64,
    pub(super) borrowed_feature_uploads: u64,
    pub(super) host_input_parse_ns: u128,
    pub(super) host_scope_validation_ns: u128,
    pub(super) host_feature_build_ns: u128,
    pub(super) host_fallback_rows: u64,
    pub(super) last_host_input_parse_ns: u128,
    pub(super) last_host_scope_validation_ns: u128,
    pub(super) last_host_feature_build_ns: u128,
    pub(super) last_host_fallback_rows: u64,
    pub(super) state_slot_resolution_ns: u128,
    pub(super) feature_upload_ns: u128,
    pub(super) command_setup_ns: u128,
    pub(super) submit_to_readback_ns: u128,
    pub(super) kernel_ns: u128,
    pub(super) kernel_timestamp_samples: u64,
    pub(super) result_conversion_ns: u128,
    pub(super) python_result_ns: u128,
    pub(super) python_binding_total_ns: u128,
    pub(super) prediction_total_ns: u128,
    pub(super) last_prediction_total_ns: u128,
    pub(super) last_state_slot_resolution_ns: u128,
    pub(super) last_feature_upload_ns: u128,
    pub(super) last_command_setup_ns: u128,
    pub(super) last_submit_to_readback_ns: u128,
    pub(super) last_kernel_ns: Option<u128>,
    pub(super) last_result_conversion_ns: u128,
    pub(super) last_python_result_ns: u128,
    pub(super) last_python_binding_total_ns: u128,
    pub(super) last_prediction_rows: u64,
    pub(super) last_padded_rows: u64,
    pub(super) last_rows_per_workgroup: u64,
    pub(super) last_lanes_per_row: u64,
    pub(super) last_workgroup_size: u64,
    pub(super) last_shared_rows_kernel: bool,
    pub(super) slot_cache_hits: u64,
    pub(super) slot_cache_misses: u64,
    pub(super) last_slot_cache_hits: u64,
    pub(super) last_slot_cache_misses: u64,
    pub(super) prediction_pipeline_calls: u64,
    pub(super) prediction_pipeline_submitted_chunks: u64,
    pub(super) prediction_pipeline_blocked_wait_ns: u128,
    pub(super) prediction_pipeline_overlap_ns: u128,
    pub(super) prediction_pipeline_fallbacks: u64,
    pub(super) prediction_pipeline_total_ns: u128,
    pub(super) prediction_pipeline_high_water_bytes: u64,
    pub(super) last_prediction_pipeline_submitted_chunks: u64,
    pub(super) last_prediction_pipeline_blocked_wait_ns: u128,
    pub(super) last_prediction_pipeline_overlap_ns: u128,
    pub(super) last_prediction_pipeline_fallbacks: u64,
    pub(super) last_prediction_pipeline_total_ns: u128,
    pub(super) last_prediction_pipeline_high_water_bytes: u64,
    /// Calls whose sampled rows were compared with the CPU, those rows, and
    /// the largest difference the last comparison found.
    pub(super) prediction_self_checks: u64,
    pub(super) prediction_self_check_rows: u64,
    pub(super) last_prediction_self_check_difference: Option<f64>,
    pub(super) adaptive_splits: u64,
    pub(super) oom_retries: u64,
}

pub(super) struct PendingGpuPrediction {
    // Keep every transient resource alive until its submission and mapped
    // readback have completed. Two pending values therefore describe the
    // pipeline's complete transient GPU high-water set.
    _feature_buffer: wgpu::Buffer,
    _slot_buffer: wgpu::Buffer,
    _output_buffer: wgpu::Buffer,
    readback_buffer: wgpu::Buffer,
    receiver: mpsc::Receiver<std::result::Result<(), wgpu::BufferAsyncError>>,
    submission_index: wgpu::SubmissionIndex,
    total_start: Instant,
    submit_start: Instant,
    state_slot_resolution_ns: u128,
    feature_upload_ns: u128,
    command_setup_ns: u128,
    rows: usize,
    padded_rows: usize,
    rows_per_group: usize,
    lanes_per_row: usize,
    workgroup_size: usize,
    shared_rows_kernel: bool,
    slot_cache_hits: u64,
    slot_cache_misses: u64,
    output_size: usize,
    timestamp_offset: usize,
    timestamp_bytes: usize,
    transient_bytes: u64,
    pipelined: bool,
}

impl PendingGpuPrediction {
    pub(super) fn transient_bytes(&self) -> u64 {
        self.transient_bytes
    }
}

struct PipelineVariant {
    kernel: PredictionKernel,
    rows_per_group: usize,
    lanes_per_row: usize,
    workgroup_size: usize,
    pipeline: wgpu::ComputePipeline,
}

fn compile_prediction_pipeline(
    context: &GpuContext,
    packed: &PackedModel,
    precision: GpuPrecision,
    kernel: PredictionKernel,
    lanes_per_row: usize,
    rows_per_group: usize,
) -> Result<PipelineVariant> {
    let shader_source = packed.shader_source(rows_per_group, lanes_per_row, precision, kernel)?;
    let (entry_point, workgroup_size) = match kernel {
        PredictionKernel::SingleRow => ("predict", rows_per_group * lanes_per_row),
        PredictionKernel::SharedRows2 => ("predict_shared_rows", 128),
    };
    let error_scope = context
        .device
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = context
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rwkv-srs fused predictor"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(shader_source)),
        });
    let pipeline = context
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rwkv-srs fused predictor"),
            layout: None,
            module: &shader,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            cache: None,
        });
    if let Some(error) = pollster::block_on(error_scope.pop()) {
        bail!(
            "could not compile {} prediction shader ({lanes_per_row} lanes/row, {rows_per_group} rows/workgroup): {error}",
            kernel.name(),
        );
    }
    Ok(PipelineVariant {
        kernel,
        rows_per_group,
        lanes_per_row,
        workgroup_size,
        pipeline,
    })
}

fn compile_prediction_variants(
    context: &GpuContext,
    packed: &PackedModel,
    precision: GpuPrecision,
) -> Result<Vec<PipelineVariant>> {
    let mut pipeline_shapes = Vec::new();
    for lanes_per_row in [128usize, 64] {
        let max_rows_per_group = choose_max_rows_per_group(
            context.limits.max_compute_invocations_per_workgroup as usize,
            context.limits.max_compute_workgroup_size_x as usize,
            context.limits.max_compute_workgroup_storage_size as usize,
            lanes_per_row,
        );
        let Some(max_rows_per_group) = max_rows_per_group else {
            continue;
        };
        let rows = if lanes_per_row == 128 {
            vec![1]
        } else {
            [4usize, 2, 1]
                .into_iter()
                .filter(|rows| *rows <= max_rows_per_group)
                .collect()
        };
        pipeline_shapes.extend(
            rows.into_iter()
                .map(|rows_per_group| (lanes_per_row, rows_per_group)),
        );
    }
    ensure!(
        !pipeline_shapes.is_empty(),
        "GPU workgroup limits are too small for the predictor"
    );
    let mut pipelines = Vec::with_capacity(pipeline_shapes.len());
    let mut pipeline_errors = Vec::new();
    for (lanes_per_row, rows_per_group) in pipeline_shapes {
        match compile_prediction_pipeline(
            context,
            packed,
            precision,
            PredictionKernel::SingleRow,
            lanes_per_row,
            rows_per_group,
        ) {
            Ok(pipeline) => pipelines.push(pipeline),
            Err(error) => pipeline_errors.push(error.to_string()),
        }
    }
    if shared_rows_supported(
        context.limits.max_compute_invocations_per_workgroup as usize,
        context.limits.max_compute_workgroup_size_x as usize,
        context.limits.max_compute_workgroup_storage_size as usize,
    ) {
        match compile_prediction_pipeline(
            context,
            packed,
            precision,
            PredictionKernel::SharedRows2,
            128,
            2,
        ) {
            Ok(pipeline) => pipelines.push(pipeline),
            Err(error) => pipeline_errors.push(error.to_string()),
        }
    }
    if precision.cooperative_heads() {
        ensure!(
            pipelines
                .iter()
                .any(|variant| variant.kernel == PredictionKernel::SharedRows2),
            "experimental cooperative half-head pipeline failed to compile: {}",
            pipeline_errors.join("; ")
        );
    }
    ensure!(
        !pipelines.is_empty(),
        "GPU could not compile any prediction pipeline variant: {}",
        pipeline_errors.join("; ")
    );
    ensure!(
        pipelines
            .iter()
            .any(|pipeline| pipeline.kernel == PredictionKernel::SingleRow),
        "GPU could not compile a single-row prediction pipeline: {}",
        pipeline_errors.join("; ")
    );
    Ok(pipelines)
}

fn select_prediction_shape(
    shapes: &[(usize, usize)],
    lanes_per_row: usize,
    forced_rows_per_group: Option<usize>,
    row_count: usize,
) -> Option<(usize, usize)> {
    if let Some(rows_per_group) = forced_rows_per_group {
        return shapes
            .contains(&(lanes_per_row, rows_per_group))
            .then_some((lanes_per_row, rows_per_group));
    }
    let preferred_rows = if lanes_per_row == 64 && row_count <= 256 {
        4
    } else if lanes_per_row == 64 {
        2
    } else {
        1
    };
    shapes
        .iter()
        .copied()
        .filter(|(lanes, rows)| *lanes == lanes_per_row && *rows <= preferred_rows)
        .max_by_key(|(_, rows)| *rows)
        .or_else(|| {
            shapes
                .iter()
                .copied()
                .filter(|(lanes, _)| *lanes == lanes_per_row)
                .min_by_key(|(_, rows)| *rows)
        })
}

/// Bounded address cache, never a cache of predictions or neural state. Exact
/// ordered identity equality is required; topology-changing undo clears it.
#[derive(Default)]
struct OrderedSlotCache {
    /// Per batch: the rows' card, note, deck and preset keys, their slots, and
    /// the rows' creation blocks for a model with a block stream.
    batches: VecDeque<(Box<[ReviewIds]>, Box<[u32]>, Option<Box<[i64]>>)>,
    rows: usize,
    hits: u64,
    misses: u64,
}

impl OrderedSlotCache {
    #[cfg(test)]
    fn get(&self, ids: &[ReviewIds]) -> Option<&[u32]> {
        self.get_keys(GpuRowKeys::ids(ids))
    }

    fn get_keys(&self, keys: GpuRowKeys<'_>) -> Option<&[u32]> {
        self.batches.iter().find_map(|(cached, slots, blocks)| {
            (cached.as_ref() == keys.ids && blocks.as_deref() == keys.blocks)
                .then_some(slots.as_ref())
        })
    }

    #[cfg(test)]
    fn insert(&mut self, ids: &[ReviewIds], slots: &[u32]) {
        self.insert_keys(GpuRowKeys::ids(ids), slots, 5);
    }

    /// `slots` holds `streams` slots per row.
    fn insert_keys(&mut self, keys: GpuRowKeys<'_>, slots: &[u32], streams: usize) {
        let ids = keys.ids;
        if ids.is_empty()
            || ids.len() > ORDERED_SLOT_CACHE_MAX_ROWS
            || slots.len() != ids.len() * streams
            || slots.contains(&INVALID_OFFSET)
            || self.get_keys(keys).is_some()
        {
            return;
        }
        let mut recycled = None;
        while self.batches.len() >= ORDERED_SLOT_CACHE_MAX_BATCHES
            || self.rows + ids.len() > ORDERED_SLOT_CACHE_MAX_ROWS
        {
            let (old, old_slots, old_blocks) = self
                .batches
                .pop_front()
                .expect("bounded cache has an entry");
            self.rows -= old.len();
            if recycled.is_none() && old.len() == ids.len() && old_slots.len() == slots.len() {
                recycled = Some((old, old_slots, old_blocks));
            }
        }
        let entry = match recycled {
            Some((mut old, mut old_slots, old_blocks)) => {
                old.copy_from_slice(ids);
                old_slots.copy_from_slice(slots);
                let blocks = match (old_blocks, keys.blocks) {
                    (Some(mut old_blocks), Some(blocks)) => {
                        old_blocks.copy_from_slice(blocks);
                        Some(old_blocks)
                    }
                    (_, blocks) => blocks.map(Into::into),
                };
                (old, old_slots, blocks)
            }
            None => (ids.into(), slots.into(), keys.blocks.map(Into::into)),
        };
        self.batches.push_back(entry);
        self.rows += ids.len();
    }

    fn clear(&mut self) {
        self.batches.clear();
        self.rows = 0;
    }

    fn payload_bytes(&self) -> usize {
        self.batches
            .iter()
            .map(|(ids, slots, blocks)| {
                std::mem::size_of_val(ids.as_ref())
                    + std::mem::size_of_val(slots.as_ref())
                    + blocks
                        .as_deref()
                        .map_or(0, |blocks| std::mem::size_of_val(blocks))
            })
            .sum()
    }
}

fn ordered_slot_cache_enabled(configured: Option<&str>) -> Result<bool> {
    match configured {
        None | Some("" | "default" | "0") => Ok(false),
        Some("1") => Ok(true),
        Some(value) => {
            bail!("{GPU_ORDERED_SLOT_CACHE_ENV_VAR} must be default, 0, or 1; got {value:?}")
        }
    }
}

fn direct_state_packing_enabled(configured: Option<&str>) -> Result<bool> {
    match configured {
        None | Some("" | "default" | "0") => Ok(false),
        Some("1") => Ok(true),
        Some(value) => {
            bail!("{GPU_DIRECT_STATE_PACK_ENV_VAR} must be default, 0, or 1; got {value:?}")
        }
    }
}

fn half_shared_rows_min_rows(precision: GpuPrecision, configured: Option<&str>) -> Result<usize> {
    let enabled = match configured {
        None | Some("" | "default" | "0") => false,
        Some("1") => true,
        Some(value) => {
            bail!("{GPU_HALF_SMALL_BATCH_ENV_VAR} must be default, 0, or 1; got {value:?}")
        }
    };
    // Only the fully qualified cooperative-half variant has been measured.
    // Scalar/tiny calls and every production precision keep their old route.
    Ok(if enabled && precision.cooperative_kv() {
        HALF_SHARED_ROWS_MIN_ROWS
    } else {
        SHARED_ROWS_MIN_ROWS
    })
}

pub(super) struct GpuPredictor {
    context: GpuContext,
    /// Values per uploaded feature row (`PackedModel::feature_stride`).
    feature_stride: usize,
    precision: GpuPrecision,
    requested_math: Option<PredictionMath>,
    math_fallback_reason: Option<String>,
    /// A half kernel's invalid result, for the public call to act on.
    half_math_rejection: Option<String>,
    /// Public calls this predictor answered with half arithmetic.
    half_math_calls: u64,
    bulk_half_features: bool,
    pipelines: Vec<PipelineVariant>,
    default_kernel: PredictionKernel,
    shared_rows_min_rows: usize,
    default_lanes_per_row: usize,
    wide_lane_pipeline: bool,
    weight_buffer: wgpu::Buffer,
    layer_metadata_buffer: wgpu::Buffer,
    timestamp_query: Option<wgpu::QuerySet>,
    timestamp_resolve_buffer: Option<wgpu::Buffer>,
    card_states: StateArena,
    deck_states: StateArena,
    note_states: StateArena,
    /// Creation-block memories, for a model with a block stream (V3o).
    block_states: Option<StateArena>,
    preset_states: StateArena,
    global_states: StateArena,
    /// Slots per row, in stream order: five, or six with a block stream.
    streams: usize,
    /// Keyed by the row's card, note, deck and preset, and its creation block
    /// (0 without a block stream). Only the first `streams` slots are used.
    slot_cache: HashMap<(ReviewIds, i64), [u32; MAX_STREAMS]>,
    ordered_slot_cache: Option<OrderedSlotCache>,
    requested_states: bool,
    complete_states: bool,
    membership_valid: bool,
    profile: GpuProfile,
}

impl GpuPredictor {
    fn new(rnn: &NativeRnn, requested: Option<GpuRowKeys<'_>>) -> Result<Self> {
        let initialization_start = Instant::now();
        let requested_math = rnn.gpu_prediction_math;
        let direct_state_pack = match requested_math {
            Some(math) => math == PredictionMath::Fp16,
            None => match std::env::var(GPU_DIRECT_STATE_PACK_ENV_VAR) {
                Err(std::env::VarError::NotPresent) => false,
                Ok(value) => direct_state_packing_enabled(Some(&value))?,
                Err(error) => bail!("could not read {GPU_DIRECT_STATE_PACK_ENV_VAR}: {error}"),
            },
        };
        let ordered_cache = match requested_math {
            Some(math) => math == PredictionMath::Fp16,
            None => match std::env::var(GPU_ORDERED_SLOT_CACHE_ENV_VAR) {
                Ok(value) => ordered_slot_cache_enabled(Some(&value))?,
                Err(std::env::VarError::NotPresent) => false,
                Err(error) => bail!("could not read {GPU_ORDERED_SLOT_CACHE_ENV_VAR}: {error}"),
            },
        };
        let weights = rnn.v1_weights();
        // A block stream's states take one more storage binding (V3o).
        let context = GpuContext::new(if weights.layout.stream(StreamKind::Block).is_some() {
            GpuOperation::PredictBlocks
        } else {
            GpuOperation::Predict
        })?;
        context
            .fp16_probe()
            .context("V1 GPU prediction requires working FP16 shader execution")?;
        let packed = PackedModel::from_weights(weights)?;
        let cooperative = cooperative_heads_supported(
            context.subgroup_operations,
            context.info.subgroup_min_size,
            context.info.subgroup_max_size,
        );
        let (precision, pipelines, math_fallback_reason) = if let (
            Some(PredictionMath::Fp16),
            Some(reason),
        ) =
            (requested_math, rnn.gpu_half_math_rejection.as_ref())
        {
            // This runtime's half arithmetic failed its self-check.
            let precision = GpuPrecision::StateF16FullF32;
            (
                precision,
                compile_prediction_variants(&context, &packed, precision)?,
                Some(reason.clone()),
            )
        } else if let Some(math) = requested_math {
            compile_public_prediction_math(math, cooperative, |precision| {
                compile_prediction_variants(&context, &packed, precision)
            })?
        } else {
            let configured_math = std::env::var(GPU_PREDICTION_MATH_ENV_VAR);
            let math = match &configured_math {
                Ok(value) => Some(value.as_str()),
                Err(std::env::VarError::NotPresent) => None,
                Err(error) => bail!("could not read {GPU_PREDICTION_MATH_ENV_VAR}: {error}"),
            };
            let precision = GpuPrecision::prediction_math(
                GpuPrecision::from_env()?,
                rnn.state_precision,
                math,
            )?;
            ensure!(!precision.cooperative_heads() || cooperative,
                "experimental cooperative half heads require subgroup support with widths dividing 128 in the range 32..=128");
            (
                precision,
                compile_prediction_variants(&context, &packed, precision)?,
                None,
            )
        };
        let shared_rows_min_rows = match requested_math {
            Some(PredictionMath::Fp16) => half_shared_rows_min_rows(precision, Some("1"))?,
            Some(PredictionMath::Fp32) => half_shared_rows_min_rows(precision, None)?,
            None => match std::env::var(GPU_HALF_SMALL_BATCH_ENV_VAR) {
                Ok(value) => half_shared_rows_min_rows(precision, Some(&value))?,
                Err(std::env::VarError::NotPresent) => half_shared_rows_min_rows(precision, None)?,
                Err(error) => bail!("could not read {GPU_HALF_SMALL_BATCH_ENV_VAR}: {error}"),
            },
        };
        let bulk_half_features = match requested_math {
            Some(_) => true,
            None => match std::env::var(GPU_HALF_FEATURE_PACK_ENV_VAR) {
                Ok(value) => bulk_half_feature_packing(Some(&value))?,
                Err(std::env::VarError::NotPresent) => bulk_half_feature_packing(None)?,
                Err(error) => bail!("could not read {GPU_HALF_FEATURE_PACK_ENV_VAR}: {error}"),
            },
        };
        // One more binding for a block stream's state buffer.
        let storage_buffers = 10 + u32::from(packed.block_stream.is_some());
        ensure!(
            context.limits.max_storage_buffers_per_shader_stage >= storage_buffers,
            "GPU supports only {} storage buffers per shader stage; predictor needs {storage_buffers}",
            context.limits.max_storage_buffers_per_shader_stage
        );
        let fp16_weight_upload_bytes = if precision.fp32_inputs() {
            0
        } else {
            (packed.values.len() * std::mem::size_of::<f16>()) as u64
        };
        let fp32_weight_upload_bytes = if precision.fp32_inputs() {
            (packed.full_precision_values.len() * std::mem::size_of::<f32>()) as u64
        } else {
            0
        };
        let normalization_weight_upload_bytes =
            (packed.normalization_values.len() * std::mem::size_of::<f32>()) as u64;
        let weight_upload_bytes =
            fp16_weight_upload_bytes + fp32_weight_upload_bytes + normalization_weight_upload_bytes;
        ensure!(
            fp16_weight_upload_bytes + fp32_weight_upload_bytes
                <= context.limits.max_storage_buffer_binding_size,
            "model weights exceed this GPU's storage binding limit"
        );
        let layer_metadata = packed.layer_metadata();
        let weight_buffer = if precision.fp32_inputs() {
            context.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rwkv-srs FP32 model weights"),
                contents: bytemuck::cast_slice(&packed.full_precision_values),
                usage: wgpu::BufferUsages::STORAGE,
            })?
        } else {
            context.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rwkv-srs FP16 model weights"),
                contents: bytemuck::cast_slice(&packed.values),
                usage: wgpu::BufferUsages::STORAGE,
            })?
        };
        let mut metadata_values = bytemuck::cast_slice(&layer_metadata).to_vec();
        metadata_values.extend_from_slice(bytemuck::cast_slice(&packed.normalization_values));
        let layer_metadata_buffer =
            context.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rwkv-srs GPU layer metadata and FP32 normalization weights"),
                contents: &metadata_values,
                usage: wgpu::BufferUsages::STORAGE,
            })?;
        let (timestamp_query, timestamp_resolve_buffer) = if context.timestamp_queries {
            let query = context.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("rwkv-srs prediction timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            });
            let resolve = context.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rwkv-srs prediction timestamp resolve"),
                size: 2 * std::mem::size_of::<u64>() as u64,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })?;
            (Some(query), Some(resolve))
        } else {
            (None, None)
        };

        let wide_lane_pipeline = pipelines.iter().any(|pipeline| {
            pipeline.kernel == PredictionKernel::SingleRow && pipeline.lanes_per_row == 128
        });
        let legacy_lane_pipeline = pipelines.iter().any(|pipeline| {
            pipeline.kernel == PredictionKernel::SingleRow && pipeline.lanes_per_row == 64
        });
        let shared_rows_pipeline = pipelines
            .iter()
            .any(|pipeline| pipeline.kernel == PredictionKernel::SharedRows2);
        let default_lanes_per_row = if context.info.vendor == AMD_VENDOR_ID && wide_lane_pipeline {
            128
        } else if legacy_lane_pipeline {
            64
        } else {
            128
        };
        let default_kernel = if context.info.vendor == AMD_VENDOR_ID
            && precision != GpuPrecision::Mixed
            && shared_rows_pipeline
        {
            PredictionKernel::SharedRows2
        } else {
            PredictionKernel::SingleRow
        };

        let state_start = Instant::now();
        // Streams by position: card, deck, note, then preset and user, which
        // a block stream (V3o) precedes.
        let after_block = usize::from(packed.block_stream.is_some());
        let requested_ids = requested.map(|keys| keys.ids);
        let (card_states, card_bytes) = StateArena::new_for_ids(
            &context,
            "rwkv-srs card FP16 states",
            weights.rwkv_modules[0].blocks.len(),
            &rnn.card_states,
            &rnn.flat_cpu_state.card_states,
            requested_ids.map(|ids| ids.iter().map(|ids| ids.0).collect()),
            direct_state_pack,
        )?;
        let (deck_states, deck_bytes) = StateArena::new_for_ids(
            &context,
            "rwkv-srs deck FP16 states",
            weights.rwkv_modules[1].blocks.len(),
            &rnn.deck_states,
            &rnn.flat_cpu_state.deck_states,
            requested_ids.map(|ids| ids.iter().map(|ids| ids.2).collect()),
            direct_state_pack,
        )?;
        let (note_states, note_bytes) = StateArena::new_for_ids(
            &context,
            "rwkv-srs note FP16 states",
            weights.rwkv_modules[2].blocks.len(),
            &rnn.note_states,
            &rnn.flat_cpu_state.note_states,
            requested_ids.map(|ids| ids.iter().map(|ids| ids.1).collect()),
            direct_state_pack,
        )?;
        let (block_states, block_bytes) = match packed.block_stream {
            Some(stream) => {
                // Block memories have no flat CPU form.
                let (arena, bytes) = StateArena::new_for_ids(
                    &context,
                    "rwkv-srs block FP16 states",
                    weights.rwkv_modules[stream].blocks.len(),
                    &rnn.block_states,
                    &BTreeMap::new(),
                    requested.map(|keys| keys.blocks.unwrap_or(&[]).iter().copied().collect()),
                    direct_state_pack,
                )?;
                (Some(arena), bytes)
            }
            None => (None, 0),
        };
        let (preset_states, preset_bytes) = StateArena::new_for_ids(
            &context,
            "rwkv-srs preset FP16 states",
            weights.rwkv_modules[3 + after_block].blocks.len(),
            &rnn.preset_states,
            &rnn.flat_cpu_state.preset_states,
            requested_ids.map(|ids| ids.iter().map(|ids| ids.3).collect()),
            direct_state_pack,
        )?;
        let (global_states, global_bytes) = StateArena::singleton(
            &context,
            "rwkv-srs global FP16 state",
            weights.rwkv_modules[4 + after_block].blocks.len(),
            rnn.global_state.as_ref(),
            rnn.flat_cpu_state.global_state.as_ref(),
            direct_state_pack,
        )?;
        context
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("initial FP16 state upload did not complete")?;
        let initial_state_upload_ns = state_start.elapsed().as_nanos();
        let initial_state_upload_bytes =
            card_bytes + deck_bytes + note_bytes + block_bytes + preset_bytes + global_bytes;
        let initialization_ns = initialization_start.elapsed().as_nanos();
        let mut predictor = Self {
            context,
            feature_stride: packed.feature_stride,
            precision,
            requested_math,
            math_fallback_reason,
            half_math_rejection: None,
            half_math_calls: 0,
            bulk_half_features,
            pipelines,
            default_kernel,
            shared_rows_min_rows,
            default_lanes_per_row,
            wide_lane_pipeline,
            weight_buffer,
            layer_metadata_buffer,
            timestamp_query,
            timestamp_resolve_buffer,
            card_states,
            deck_states,
            note_states,
            block_states,
            preset_states,
            global_states,
            streams: packed.streams(),
            slot_cache: HashMap::new(),
            ordered_slot_cache: ordered_cache.then(OrderedSlotCache::default),
            requested_states: requested.is_some(),
            complete_states: false,
            membership_valid: true,
            profile: GpuProfile {
                initialization_ns,
                weight_upload_bytes,
                fp16_weight_upload_bytes,
                fp32_weight_upload_bytes,
                normalization_weight_upload_bytes,
                initial_state_upload_bytes,
                initial_state_upload_ns,
                ..Default::default()
            },
        };
        predictor.complete_states = predictor.has_complete_cpu_state(rnn);
        Ok(predictor)
    }

    fn has_complete_cpu_state(&self, rnn: &NativeRnn) -> bool {
        [
            (
                self.card_states.slots.len(),
                rnn.card_states.len() + rnn.flat_cpu_state.card_states.len(),
            ),
            (
                self.deck_states.slots.len(),
                rnn.deck_states.len() + rnn.flat_cpu_state.deck_states.len(),
            ),
            (
                self.note_states.slots.len(),
                rnn.note_states.len() + rnn.flat_cpu_state.note_states.len(),
            ),
            (
                self.preset_states.slots.len(),
                rnn.preset_states.len() + rnn.flat_cpu_state.preset_states.len(),
            ),
        ]
        .into_iter()
        .all(|(cached, canonical)| cached == canonical)
            && self
                .block_states
                .as_ref()
                .is_none_or(|arena| arena.slots.len() == rnn.block_states.len())
    }

    fn populate_requested_states(&mut self, rnn: &NativeRnn, keys: GpuRowKeys<'_>) -> Result<()> {
        let ids = keys.ids;
        if self.complete_states
            || self.ordered_slot_cache.as_ref().is_some_and(|cache| {
                std::env::var("RWKV_SRS_GPU_SLOT_CACHE").as_deref() != Ok("0")
                    && cache.get_keys(keys).is_some()
            })
            || ids
                .iter()
                .enumerate()
                .all(|(row, ids)| self.slot_cache.contains_key(&(*ids, keys.block(row))))
        {
            return Ok(());
        }
        let start = Instant::now();
        let mut bytes = 0;
        if let (Some(arena), Some(blocks)) = (self.block_states.as_mut(), keys.blocks) {
            bytes += arena.populate(
                &self.context,
                blocks.iter().copied(),
                &rnn.block_states,
                &BTreeMap::new(),
            )?;
        }
        bytes += self.card_states.populate(
            &self.context,
            ids.iter().map(|ids| ids.0),
            &rnn.card_states,
            &rnn.flat_cpu_state.card_states,
        )?;
        bytes += self.deck_states.populate(
            &self.context,
            ids.iter().map(|ids| ids.2),
            &rnn.deck_states,
            &rnn.flat_cpu_state.deck_states,
        )?;
        bytes += self.note_states.populate(
            &self.context,
            ids.iter().map(|ids| ids.1),
            &rnn.note_states,
            &rnn.flat_cpu_state.note_states,
        )?;
        bytes += self.preset_states.populate(
            &self.context,
            ids.iter().map(|ids| ids.3),
            &rnn.preset_states,
            &rnn.flat_cpu_state.preset_states,
        )?;
        self.profile.membership_state_upload_bytes += bytes;
        self.profile.membership_state_upload_ns += start.elapsed().as_nanos();
        // Cached identities remain a subset of canonical CPU state: answers
        // upload their changed IDs and undo retires IDs that disappear. Once
        // all canonical entries are resident, no per-query membership scan is
        // needed, including after ordinary answer/undo updates.
        self.complete_states = self.has_complete_cpu_state(rnn);
        Ok(())
    }

    /// The row's state slots in stream order (the first `streams` entries)
    /// and whether they came from the cache.
    fn query_slots(
        &mut self,
        ids: ReviewIds,
        block: i64,
        use_cache: bool,
    ) -> ([u32; MAX_STREAMS], bool) {
        if use_cache {
            if let Some(slots) = self.slot_cache.get(&(ids, block)).copied() {
                return (slots, true);
            }
        }
        let slots = match self.block_states.as_ref() {
            None => [
                self.card_states.slot(ids.0),
                self.deck_states.slot(ids.2),
                self.note_states.slot(ids.1),
                self.preset_states.slot(ids.3),
                self.global_states.slot(0),
                0,
            ],
            Some(block_states) => [
                self.card_states.slot(ids.0),
                self.deck_states.slot(ids.2),
                self.note_states.slot(ids.1),
                block_states.slot(block),
                self.preset_states.slot(ids.3),
                self.global_states.slot(0),
            ],
        };
        if use_cache
            && slots[..self.streams]
                .iter()
                .all(|slot| *slot != INVALID_OFFSET)
        {
            self.slot_cache.insert((ids, block), slots);
        }
        (slots, false)
    }

    fn predict(
        &mut self,
        features: GpuPredictionFeatures<'_>,
        ids: GpuRowKeys<'_>,
    ) -> Result<Vec<f64>> {
        ensure!(
            features.len() == ids.len(),
            "feature and identity row counts do not match"
        );
        if features.is_empty() {
            features.validate()?;
            return Ok(Vec::new());
        }
        let pending = self.submit_prediction(features, ids, false)?;
        self.collect_prediction(pending)
    }

    fn submit_prediction(
        &mut self,
        features: GpuPredictionFeatures<'_>,
        keys: GpuRowKeys<'_>,
        pipelined: bool,
    ) -> Result<PendingGpuPrediction> {
        let total_start = Instant::now();
        features.validate()?;
        let ids = keys.ids;
        let streams = self.streams;
        ensure!(
            keys.blocks.map(<[i64]>::len) == self.block_states.as_ref().map(|_| ids.len()),
            "GPU prediction rows carry a creation block exactly when the model has a block stream"
        );
        ensure!(
            features.stride() == self.feature_stride,
            "GPU feature rows hold {} values; this model's predictor expects {}",
            features.stride(),
            self.feature_stride
        );
        ensure!(
            features.len() == ids.len(),
            "feature and identity row counts do not match"
        );
        ensure!(
            !features.is_empty(),
            "cannot submit an empty GPU prediction"
        );
        let configured_lanes_per_row = std::env::var("RWKV_SRS_GPU_LANES_PER_ROW")
            .ok()
            .and_then(|value| value.parse::<usize>().ok());
        let forced_rows_per_group = std::env::var("RWKV_SRS_GPU_ROWS_PER_GROUP")
            .ok()
            .and_then(|value| value.parse::<usize>().ok());
        let requested_kernel = select_prediction_kernel(
            self.default_kernel,
            PredictionKernel::from_env()?,
            configured_lanes_per_row.is_some() || forced_rows_per_group.is_some(),
            features.len(),
            self.shared_rows_min_rows,
        );
        let compiled_shapes = self
            .pipelines
            .iter()
            .filter(|variant| variant.kernel == PredictionKernel::SingleRow)
            .map(|variant| (variant.lanes_per_row, variant.rows_per_group))
            .collect::<Vec<_>>();
        let variant_index = match requested_kernel {
            PredictionKernel::SharedRows2 => self
                .pipelines
                .iter()
                .position(|variant| variant.kernel == PredictionKernel::SharedRows2)
                .ok_or_else(|| {
                    anyhow!("GPU prediction kernel shared-rows-2 is unavailable on this adapter")
                })?,
            PredictionKernel::SingleRow => {
                let forced_lanes_per_row = configured_lanes_per_row.unwrap_or_else(|| {
                    if self.precision == GpuPrecision::Mixed
                        && self.default_lanes_per_row == 128
                        && AMD_LEGACY_LANE_ROWS.contains(&features.len())
                        && self.pipelines.iter().any(|pipeline| {
                            pipeline.kernel == PredictionKernel::SingleRow
                                && pipeline.lanes_per_row == 64
                        })
                    {
                        64
                    } else {
                        self.default_lanes_per_row
                    }
                });
                let (_, rows_per_group) = select_prediction_shape(
                    &compiled_shapes,
                    forced_lanes_per_row,
                    forced_rows_per_group,
                    features.len(),
                )
                .ok_or_else(|| {
                    anyhow!(
                        "GPU prediction shape for {forced_lanes_per_row} lanes/row is unavailable; compiled variants are {compiled_shapes:?}"
                    )
                })?;
                self.pipelines
                    .iter()
                    .position(|variant| {
                        variant.kernel == PredictionKernel::SingleRow
                            && variant.lanes_per_row == forced_lanes_per_row
                            && variant.rows_per_group == rows_per_group
                    })
                    .ok_or_else(|| {
                        anyhow!(
                            "GPU prediction shape {forced_lanes_per_row} lanes/row x {rows_per_group} rows/workgroup is unavailable; compiled variants are {compiled_shapes:?}"
                        )
                    })?
            }
        };
        let rows_per_group = self.pipelines[variant_index].rows_per_group;
        let padded_rows = features.len().div_ceil(rows_per_group) * rows_per_group;
        let workgroups = padded_rows / rows_per_group;
        ensure!(
            workgroups <= self.context.limits.max_compute_workgroups_per_dimension as usize,
            "GPU prediction batch of {} requires {workgroups} workgroups, exceeding device limit {}",
            features.len(),
            self.context.limits.max_compute_workgroups_per_dimension
        );
        let slot_resolution_start = Instant::now();
        let mut slots = Vec::with_capacity(padded_rows * streams);
        let use_slot_cache = std::env::var("RWKV_SRS_GPU_SLOT_CACHE").as_deref() != Ok("0");
        let mut slot_cache_hits = 0u64;
        let mut slot_cache_misses = 0u64;
        if use_slot_cache {
            if let Some(cache) = self.ordered_slot_cache.as_mut() {
                if let Some(cached) = cache.get_keys(keys) {
                    slots.extend_from_slice(cached);
                    cache.hits += 1;
                    slot_cache_hits = ids.len() as u64;
                } else {
                    cache.misses += 1;
                }
            }
        }
        if slots.is_empty() {
            if use_slot_cache {
                self.slot_cache.reserve(ids.len());
            }
            for (row_index, ids) in ids.iter().copied().enumerate() {
                let (row_slots, cache_hit) =
                    self.query_slots(ids, keys.block(row_index), use_slot_cache);
                if cache_hit {
                    slot_cache_hits += 1;
                } else {
                    slot_cache_misses += 1;
                }
                let row_slots = &row_slots[..streams];
                ensure!(
                    row_slots.iter().all(|slot| *slot != INVALID_OFFSET),
                    "GPU prediction row {row_index} is missing a recurrent state slot"
                );
                slots.extend_from_slice(row_slots);
            }
            if use_slot_cache {
                if let Some(cache) = self.ordered_slot_cache.as_mut() {
                    cache.insert_keys(keys, &slots, streams);
                }
            }
        }
        slots.resize(padded_rows * streams, INVALID_OFFSET);
        let state_slot_resolution_ns = slot_resolution_start.elapsed().as_nanos();
        self.profile.state_slot_resolution_ns += state_slot_resolution_ns;

        let upload_start = Instant::now();
        let mut borrowed_feature_upload = false;
        let feature_buffer = if self.precision.fp32_inputs() {
            let feature_values = features.fp32_upload(padded_rows);
            borrowed_feature_upload = matches!(feature_values, Cow::Borrowed(_));
            self.context
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rwkv-srs FP32 prediction features"),
                    contents: bytemuck::cast_slice(&feature_values),
                    usage: wgpu::BufferUsages::STORAGE,
                })?
        } else {
            let feature_values = features.fp16_upload(padded_rows, self.bulk_half_features);
            self.context
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rwkv-srs FP16 prediction features"),
                    contents: bytemuck::cast_slice(&feature_values),
                    usage: wgpu::BufferUsages::STORAGE,
                })?
        };
        let slot_buffer = self
            .context
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rwkv-srs prediction state slots"),
                contents: bytemuck::cast_slice(&slots),
                usage: wgpu::BufferUsages::STORAGE,
            })?;
        let output_size = padded_rows * std::mem::size_of::<f32>();
        let output_buffer = self.context.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rwkv-srs probabilities"),
            size: output_size as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })?;
        let timestamp_bytes = if self.timestamp_query.is_some() {
            2 * std::mem::size_of::<u64>()
        } else {
            0
        };
        let timestamp_offset = output_size.next_multiple_of(std::mem::align_of::<u64>());
        let readback_buffer = self.context.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rwkv-srs prediction readback"),
            size: (timestamp_offset + timestamp_bytes) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })?;
        let feature_upload_ns = upload_start.elapsed().as_nanos();
        self.profile.feature_upload_ns += feature_upload_ns;

        let command_setup_start = Instant::now();
        let mut entries = vec![
            binding(0, &self.weight_buffer),
            binding(1, &feature_buffer),
            binding(2, &slot_buffer),
            binding(3, &output_buffer),
            binding(4, &self.card_states.buffer),
            binding(5, &self.deck_states.buffer),
            binding(6, &self.note_states.buffer),
            binding(7, &self.preset_states.buffer),
            binding(8, &self.global_states.buffer),
            binding(9, &self.layer_metadata_buffer),
        ];
        if let Some(block_states) = self.block_states.as_ref() {
            entries.push(binding(10, &block_states.buffer));
        }
        let bind_group = self
            .context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rwkv-srs fused predictor bindings"),
                layout: &self.pipelines[variant_index]
                    .pipeline
                    .get_bind_group_layout(0),
                entries: &entries,
            });
        let mut encoder =
            self.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rwkv-srs fused prediction"),
                });
        {
            let timestamp_writes =
                self.timestamp_query
                    .as_ref()
                    .map(|query_set| wgpu::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rwkv-srs fused prediction"),
                timestamp_writes,
            });
            pass.set_pipeline(&self.pipelines[variant_index].pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output_buffer, 0, &readback_buffer, 0, output_size as u64);
        if let (Some(query), Some(resolve)) = (
            self.timestamp_query.as_ref(),
            self.timestamp_resolve_buffer.as_ref(),
        ) {
            encoder.resolve_query_set(query, 0..2, resolve, 0);
            encoder.copy_buffer_to_buffer(
                resolve,
                0,
                &readback_buffer,
                timestamp_offset as u64,
                timestamp_bytes as u64,
            );
        }
        let command_buffer = encoder.finish();
        let command_setup_ns = command_setup_start.elapsed().as_nanos();
        self.profile.command_setup_ns += command_setup_ns;
        let submit_start = Instant::now();
        let submission_index = self.context.queue.submit([command_buffer]);
        let (sender, receiver) = mpsc::sync_channel(1);
        readback_buffer
            .clone()
            .map_async(wgpu::MapMode::Read, .., move |result| {
                let _ = sender.send(result);
            });
        let feature_bytes_per_value = if self.precision.fp32_inputs() {
            std::mem::size_of::<f32>()
        } else {
            std::mem::size_of::<f16>()
        };
        let transient_bytes = padded_rows
            .checked_mul(features.stride())
            .and_then(|values| values.checked_mul(feature_bytes_per_value))
            .and_then(|bytes| bytes.checked_add(padded_rows * streams * std::mem::size_of::<u32>()))
            .and_then(|bytes| bytes.checked_add(output_size))
            .and_then(|bytes| bytes.checked_add(timestamp_offset + timestamp_bytes))
            .context("GPU prediction transient byte count overflow")?
            as u64;
        if pipelined {
            self.profile.prediction_pipeline_submitted_chunks += 1;
            self.profile.last_prediction_pipeline_submitted_chunks += 1;
        }
        if matches!(features, GpuPredictionFeatures::Flat(_)) {
            self.profile.flat_feature_rows += features.len() as u64;
        }
        self.profile.borrowed_feature_uploads += u64::from(borrowed_feature_upload);
        Ok(PendingGpuPrediction {
            _feature_buffer: feature_buffer,
            _slot_buffer: slot_buffer,
            _output_buffer: output_buffer,
            readback_buffer,
            receiver,
            submission_index,
            total_start,
            submit_start,
            state_slot_resolution_ns,
            feature_upload_ns,
            command_setup_ns,
            rows: features.len(),
            padded_rows,
            rows_per_group,
            lanes_per_row: self.pipelines[variant_index].lanes_per_row,
            workgroup_size: self.pipelines[variant_index].workgroup_size,
            shared_rows_kernel: self.pipelines[variant_index].kernel
                == PredictionKernel::SharedRows2,
            slot_cache_hits,
            slot_cache_misses,
            output_size,
            timestamp_offset,
            timestamp_bytes,
            transient_bytes,
            pipelined,
        })
    }

    fn collect_prediction(&mut self, pending: PendingGpuPrediction) -> Result<Vec<f64>> {
        let blocked_wait_start = Instant::now();
        let poll_result = self
            .context
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(pending.submission_index.clone()),
                timeout: None,
            })
            .context("GPU prediction readback did not complete");
        let map_result = if poll_result.is_ok() {
            pending
                .receiver
                .recv()
                .context("GPU prediction readback callback was not invoked")
                .and_then(|result| result.context("GPU prediction readback failed"))
        } else {
            Ok(())
        };
        let blocked_wait_ns = blocked_wait_start.elapsed().as_nanos();
        if pending.pipelined {
            self.profile.prediction_pipeline_blocked_wait_ns += blocked_wait_ns;
            self.profile.last_prediction_pipeline_blocked_wait_ns += blocked_wait_ns;
        }
        if let Err(error) = poll_result {
            pending.readback_buffer.unmap();
            return Err(error);
        }
        if let Err(error) = map_result {
            pending.readback_buffer.unmap();
            return Err(error);
        }
        let bytes = match pending.readback_buffer.get_mapped_range(..) {
            Ok(mapped) => mapped.to_vec(),
            Err(error) => {
                pending.readback_buffer.unmap();
                return Err(error).context("could not access mapped GPU prediction readback");
            }
        };
        pending.readback_buffer.unmap();

        let submit_to_readback_ns = pending.submit_start.elapsed().as_nanos();
        self.profile.submit_to_readback_ns += submit_to_readback_ns;
        self.profile.prediction_calls += 1;
        self.profile.prediction_rows += pending.rows as u64;
        let prediction_total_ns = pending.total_start.elapsed().as_nanos();
        if !pending.pipelined {
            self.profile.prediction_total_ns += prediction_total_ns;
        }
        self.profile.last_prediction_total_ns = prediction_total_ns;
        self.profile.last_state_slot_resolution_ns = pending.state_slot_resolution_ns;
        self.profile.last_feature_upload_ns = pending.feature_upload_ns;
        self.profile.last_command_setup_ns = pending.command_setup_ns;
        self.profile.last_submit_to_readback_ns = submit_to_readback_ns;
        self.profile.last_prediction_rows = pending.rows as u64;
        self.profile.last_padded_rows = pending.padded_rows as u64;
        self.profile.last_rows_per_workgroup = pending.rows_per_group as u64;
        self.profile.last_lanes_per_row = pending.lanes_per_row as u64;
        self.profile.last_workgroup_size = pending.workgroup_size as u64;
        self.profile.last_shared_rows_kernel = pending.shared_rows_kernel;
        self.profile.slot_cache_hits += pending.slot_cache_hits;
        self.profile.slot_cache_misses += pending.slot_cache_misses;
        self.profile.last_slot_cache_hits = pending.slot_cache_hits;
        self.profile.last_slot_cache_misses = pending.slot_cache_misses;
        if pending.timestamp_bytes != 0 {
            let timestamp_values = bytemuck::try_cast_slice::<u8, u64>(
                &bytes
                    [pending.timestamp_offset..pending.timestamp_offset + pending.timestamp_bytes],
            )
            .map_err(|error| anyhow!("malformed GPU timestamp buffer: {error:?}"))?;
            let ticks = timestamp_values[1].wrapping_sub(timestamp_values[0]);
            let kernel_ns = (ticks as f64 * f64::from(self.context.queue.get_timestamp_period()))
                .round() as u128;
            self.profile.kernel_ns += kernel_ns;
            self.profile.kernel_timestamp_samples += 1;
            self.profile.last_kernel_ns = Some(kernel_ns);
        } else {
            self.profile.last_kernel_ns = None;
        }
        let values = bytemuck::try_cast_slice::<u8, f32>(&bytes[..pending.output_size])
            .map_err(|error| anyhow!("malformed GPU probability buffer: {error:?}"))?;
        let result_conversion_start = Instant::now();
        if let Err(error) = self
            .precision
            .validate_probabilities(&values[..pending.rows])
        {
            if self.requested_math == Some(PredictionMath::Fp16) {
                // Without the advice to ask for FP32: the public call does.
                let message = format!("{error:#}");
                let reason = message.split("; retry with").next().unwrap_or(&message);
                self.half_math_rejection = Some(reason.to_owned());
            }
            return Err(error);
        }
        let probabilities = values[..pending.rows]
            .iter()
            .map(|value| f64::from(*value))
            .collect();
        let result_conversion_ns = result_conversion_start.elapsed().as_nanos();
        self.profile.result_conversion_ns += result_conversion_ns;
        self.profile.last_result_conversion_ns = result_conversion_ns;
        Ok(probabilities)
    }

    #[allow(clippy::too_many_arguments)]
    fn update_review_states(
        &mut self,
        card_id: i64,
        card: &NativeRnnModuleState,
        note_id: i64,
        note: &NativeRnnModuleState,
        deck_id: i64,
        deck: &NativeRnnModuleState,
        preset_id: i64,
        preset: &NativeRnnModuleState,
        global: &NativeRnnModuleState,
        block: Option<(i64, &NativeRnnModuleState)>,
    ) -> Result<()> {
        let start = Instant::now();
        ensure!(
            block.is_some() == self.block_states.is_some(),
            "a GPU state update carries a creation block exactly when the model has a block stream"
        );
        let (card_bytes, _) = self.card_states.update(&self.context, card_id, card)?;
        let (deck_bytes, _) = self.deck_states.update(&self.context, deck_id, deck)?;
        let (note_bytes, _) = self.note_states.update(&self.context, note_id, note)?;
        let block_bytes = match (self.block_states.as_mut(), block) {
            (Some(arena), Some((block_id, block))) => {
                arena.update(&self.context, block_id, block)?.0
            }
            _ => 0,
        };
        let (preset_bytes, _) = self
            .preset_states
            .update(&self.context, preset_id, preset)?;
        let (global_bytes, _) = self.global_states.update(&self.context, 0, global)?;
        self.context.queue.submit([]);
        self.profile.update_count += 1;
        self.profile.update_bytes +=
            card_bytes + deck_bytes + note_bytes + block_bytes + preset_bytes + global_bytes;
        self.profile.update_ns += start.elapsed().as_nanos();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn restore_review_states_after_undo(
        &mut self,
        card_id: i64,
        card: Option<&NativeRnnModuleState>,
        note_id: i64,
        note: Option<&NativeRnnModuleState>,
        deck_id: i64,
        deck: Option<&NativeRnnModuleState>,
        preset_id: i64,
        preset: Option<&NativeRnnModuleState>,
        global: Option<&NativeRnnModuleState>,
        block: Option<(i64, Option<&NativeRnnModuleState>)>,
    ) -> Result<()> {
        let start = Instant::now();
        ensure!(
            block.is_some() == self.block_states.is_some(),
            "a GPU state undo carries a creation block exactly when the model has a block stream"
        );
        let block_id = block.map(|(block_id, _)| block_id);
        let block_undo = match (self.block_states.as_mut(), block) {
            (Some(arena), Some((block_id, block))) => {
                arena.restore_after_undo(&self.context, block_id, block)?
            }
            _ => StateArenaUndo::default(),
        };
        let card_undo = self
            .card_states
            .restore_after_undo(&self.context, card_id, card)?;
        let deck_undo = self
            .deck_states
            .restore_after_undo(&self.context, deck_id, deck)?;
        let note_undo = self
            .note_states
            .restore_after_undo(&self.context, note_id, note)?;
        let preset_undo =
            self.preset_states
                .restore_after_undo(&self.context, preset_id, preset)?;
        let global_undo = self
            .global_states
            .restore_after_undo(&self.context, 0, global)?;

        let uploaded_bytes = card_undo.uploaded_bytes
            + deck_undo.uploaded_bytes
            + note_undo.uploaded_bytes
            + block_undo.uploaded_bytes
            + preset_undo.uploaded_bytes
            + global_undo.uploaded_bytes;
        if uploaded_bytes != 0 {
            // Queue submission order guarantees that these reverse writes run
            // after the process writes and before a subsequent prediction.
            self.context.queue.submit([]);
        }

        if global_undo.topology_changed
            || card_undo.topology_changed
            || note_undo.topology_changed
            || deck_undo.topology_changed
            || preset_undo.topology_changed
            || block_undo.topology_changed
        {
            if let Some(cache) = self.ordered_slot_cache.as_mut() {
                cache.clear();
            }
        }
        if global_undo.topology_changed {
            self.slot_cache.clear();
        } else if card_undo.topology_changed
            || note_undo.topology_changed
            || deck_undo.topology_changed
            || preset_undo.topology_changed
            || block_undo.topology_changed
        {
            self.slot_cache.retain(
                |&((cached_card, cached_note, cached_deck, cached_preset), cached_block), _| {
                    (!card_undo.topology_changed || cached_card != card_id)
                        && (!note_undo.topology_changed || cached_note != note_id)
                        && (!deck_undo.topology_changed || cached_deck != deck_id)
                        && (!preset_undo.topology_changed || cached_preset != preset_id)
                        && (!block_undo.topology_changed || Some(cached_block) != block_id)
                },
            );
        }

        self.profile.undo_update_count += 1;
        self.profile.undo_update_bytes += uploaded_bytes;
        self.profile.undo_retired_slots += [
            card_undo.retired_slot,
            note_undo.retired_slot,
            deck_undo.retired_slot,
            preset_undo.retired_slot,
            global_undo.retired_slot,
            block_undo.retired_slot,
        ]
        .into_iter()
        .filter(|retired| *retired)
        .count() as u64;
        self.profile.undo_update_ns += start.elapsed().as_nanos();
        Ok(())
    }

    fn to_pydict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("device_name", &self.context.info.name)?;
        dict.set_item("backend", format!("{:?}", self.context.info.backend))?;
        dict.set_item(
            "device_type",
            format!("{:?}", self.context.info.device_type),
        )?;
        dict.set_item("driver", &self.context.info.driver)?;
        dict.set_item("driver_info", &self.context.info.driver_info)?;
        dict.set_item("shader_f16", self.context.shader_f16)?;
        dict.set_item(
            "requested_prediction_math",
            self.requested_math.map_or("default", PredictionMath::name),
        )?;
        dict.set_item(
            "prediction_math",
            if self.precision.half_math() {
                "fp16"
            } else {
                "fp32"
            },
        )?;
        dict.set_item(
            "prediction_math_fallback_reason",
            self.math_fallback_reason.as_deref(),
        )?;
        dict.set_item(
            "prediction_self_checks",
            self.profile.prediction_self_checks,
        )?;
        dict.set_item(
            "prediction_self_check_rows",
            self.profile.prediction_self_check_rows,
        )?;
        dict.set_item(
            "last_prediction_self_check_difference",
            self.profile.last_prediction_self_check_difference,
        )?;
        dict.set_item("timestamp_queries", self.context.timestamp_queries)?;
        dict.set_item("subgroup_operations", self.context.subgroup_operations)?;
        dict.set_item("feature_retry_count", self.context.feature_retry_count)?;
        dict.set_item(
            "feature_fallback_reason",
            self.context.feature_fallback_reason.as_deref(),
        )?;
        let default_variant = self
            .pipelines
            .iter()
            .find(|variant| {
                variant.kernel == self.default_kernel
                    && variant.lanes_per_row == self.default_lanes_per_row
            })
            .expect("default GPU lane shape has a compiled pipeline");
        dict.set_item("prediction_kernel", self.default_kernel.name())?;
        let mut kernel_variants = self
            .pipelines
            .iter()
            .map(|variant| variant.kernel.name())
            .collect::<Vec<_>>();
        kernel_variants.sort_unstable();
        kernel_variants.dedup();
        dict.set_item("prediction_kernel_variants", kernel_variants)?;
        dict.set_item(
            "shared_rows_pipeline",
            self.pipelines
                .iter()
                .any(|variant| variant.kernel == PredictionKernel::SharedRows2),
        )?;
        dict.set_item("rows_per_workgroup", default_variant.rows_per_group)?;
        dict.set_item("lanes_per_row", self.default_lanes_per_row)?;
        dict.set_item("wide_lane_pipeline", self.wide_lane_pipeline)?;
        dict.set_item(
            "wide_lane_legacy_rows",
            (*AMD_LEGACY_LANE_ROWS.start(), *AMD_LEGACY_LANE_ROWS.end()),
        )?;
        let mut row_tile_variants = self
            .pipelines
            .iter()
            .filter(|variant| {
                variant.kernel == self.default_kernel
                    && variant.lanes_per_row == self.default_lanes_per_row
            })
            .map(|variant| variant.rows_per_group)
            .collect::<Vec<_>>();
        if self.default_kernel == PredictionKernel::SharedRows2 {
            for rows in self
                .pipelines
                .iter()
                .filter(|variant| {
                    variant.kernel == PredictionKernel::SingleRow
                        && variant.lanes_per_row == self.default_lanes_per_row
                })
                .map(|variant| variant.rows_per_group)
            {
                if !row_tile_variants.contains(&rows) {
                    row_tile_variants.push(rows);
                }
            }
        }
        dict.set_item("row_tile_variants", row_tile_variants)?;
        dict.set_item("shared_rows_min_rows", self.shared_rows_min_rows)?;
        dict.set_item(
            "pipeline_shapes",
            self.pipelines
                .iter()
                .filter(|variant| variant.kernel == PredictionKernel::SingleRow)
                .map(|variant| (variant.lanes_per_row, variant.rows_per_group))
                .collect::<Vec<_>>(),
        )?;
        dict.set_item("precision", self.precision.name())?;
        dict.set_item("state_storage", "float16")?;
        dict.set_item("requested_state_population", self.requested_states)?;
        dict.set_item("complete_state_population", self.complete_states)?;
        dict.set_item("state_membership_valid", self.membership_valid)?;
        dict.set_item(
            "membership_state_upload_bytes",
            self.profile.membership_state_upload_bytes,
        )?;
        dict.set_item(
            "membership_state_upload_ns",
            self.profile.membership_state_upload_ns,
        )?;
        dict.set_item(
            "weight_storage",
            if self.precision.fp32_inputs() {
                "float32"
            } else {
                "mixed"
            },
        )?;
        dict.set_item(
            "fp16_weight_storage",
            if self.precision.fp32_inputs() {
                "unused"
            } else {
                "float16"
            },
        )?;
        dict.set_item(
            "feature_storage",
            if self.precision.fp32_inputs() {
                "float32"
            } else {
                "float16"
            },
        )?;
        dict.set_item(
            "half_feature_conversion",
            if self.bulk_half_features {
                "slice-bulk"
            } else {
                "scalar"
            },
        )?;
        dict.set_item(
            "arithmetic",
            if self.precision.half_math() {
                "float16"
            } else if self.precision.full_f32_math() {
                "float32"
            } else {
                "mixed"
            },
        )?;
        dict.set_item("normalization_weight_storage", "float32")?;
        dict.set_item(
            "matrix_reduction",
            if self.precision == GpuPrecision::FullF16WidePartials8 {
                "four-partial-single-eight-partial-shared"
            } else if self.precision == GpuPrecision::FullF16ThinCoop8 {
                "four-partial-half-and-eight-partial-thin"
            } else if self.precision.balanced_half_projections() {
                "four-partial-half"
            } else {
                "sequential"
            },
        )?;
        dict.set_item(
            "matrix_input_quantization",
            if self.precision.full_f32_math() {
                "float32"
            } else {
                "float16"
            },
        )?;
        dict.set_item(
            "matrix_accumulation",
            if self.precision.half_math() {
                "float16"
            } else {
                "float32"
            },
        )?;
        dict.set_item(
            "activation_carriers",
            if self.precision.half_math() {
                "float16"
            } else {
                "float32"
            },
        )?;
        dict.set_item("initialization_ns", self.profile.initialization_ns)?;
        dict.set_item("weight_upload_bytes", self.profile.weight_upload_bytes)?;
        dict.set_item(
            "fp16_weight_upload_bytes",
            self.profile.fp16_weight_upload_bytes,
        )?;
        dict.set_item(
            "fp32_weight_upload_bytes",
            self.profile.fp32_weight_upload_bytes,
        )?;
        dict.set_item(
            "normalization_weight_upload_bytes",
            self.profile.normalization_weight_upload_bytes,
        )?;
        dict.set_item(
            "initial_state_upload_bytes",
            self.profile.initial_state_upload_bytes,
        )?;
        dict.set_item(
            "initial_state_upload_ns",
            self.profile.initial_state_upload_ns,
        )?;
        dict.set_item("update_count", self.profile.update_count)?;
        dict.set_item("update_bytes", self.profile.update_bytes)?;
        dict.set_item("update_enqueue_ns", self.profile.update_ns)?;
        dict.set_item("undo_update_count", self.profile.undo_update_count)?;
        dict.set_item("undo_update_bytes", self.profile.undo_update_bytes)?;
        dict.set_item("undo_update_enqueue_ns", self.profile.undo_update_ns)?;
        dict.set_item("undo_retired_slots", self.profile.undo_retired_slots)?;
        dict.set_item("synchronization_count", self.profile.synchronization_count)?;
        dict.set_item(
            "synchronization_wait_ns",
            self.profile.synchronization_wait_ns,
        )?;
        dict.set_item(
            "last_synchronization_wait_ns",
            self.profile.last_synchronization_wait_ns,
        )?;
        dict.set_item("prediction_calls", self.profile.prediction_calls)?;
        dict.set_item("prediction_rows", self.profile.prediction_rows)?;
        dict.set_item(
            "prediction_pipeline_enabled",
            gpu_prediction_pipeline_enabled().map_err(super::py_value_error)?,
        )?;
        dict.set_item("prediction_pipeline_max_pending_chunks", 2)?;
        dict.set_item(
            "prediction_pipeline_calls",
            self.profile.prediction_pipeline_calls,
        )?;
        dict.set_item(
            "prediction_pipeline_submitted_chunks",
            self.profile.prediction_pipeline_submitted_chunks,
        )?;
        dict.set_item(
            "prediction_pipeline_blocked_wait_ns",
            self.profile.prediction_pipeline_blocked_wait_ns,
        )?;
        dict.set_item(
            "prediction_pipeline_overlap_ns",
            self.profile.prediction_pipeline_overlap_ns,
        )?;
        dict.set_item(
            "prediction_pipeline_fallbacks",
            self.profile.prediction_pipeline_fallbacks,
        )?;
        dict.set_item(
            "prediction_pipeline_total_ns",
            self.profile.prediction_pipeline_total_ns,
        )?;
        dict.set_item(
            "prediction_pipeline_high_water_bytes",
            self.profile.prediction_pipeline_high_water_bytes,
        )?;
        dict.set_item(
            "last_prediction_pipeline_submitted_chunks",
            self.profile.last_prediction_pipeline_submitted_chunks,
        )?;
        dict.set_item(
            "last_prediction_pipeline_blocked_wait_ns",
            self.profile.last_prediction_pipeline_blocked_wait_ns,
        )?;
        dict.set_item(
            "last_prediction_pipeline_overlap_ns",
            self.profile.last_prediction_pipeline_overlap_ns,
        )?;
        dict.set_item(
            "last_prediction_pipeline_fallbacks",
            self.profile.last_prediction_pipeline_fallbacks,
        )?;
        dict.set_item(
            "last_prediction_pipeline_total_ns",
            self.profile.last_prediction_pipeline_total_ns,
        )?;
        dict.set_item(
            "last_prediction_pipeline_high_water_bytes",
            self.profile.last_prediction_pipeline_high_water_bytes,
        )?;
        dict.set_item("host_input_parse_ns", self.profile.host_input_parse_ns)?;
        dict.set_item(
            "host_scope_validation_ns",
            self.profile.host_scope_validation_ns,
        )?;
        dict.set_item("host_feature_build_ns", self.profile.host_feature_build_ns)?;
        dict.set_item("host_fallback_rows", self.profile.host_fallback_rows)?;
        dict.set_item(
            "last_host_input_parse_ns",
            self.profile.last_host_input_parse_ns,
        )?;
        dict.set_item(
            "last_host_scope_validation_ns",
            self.profile.last_host_scope_validation_ns,
        )?;
        dict.set_item(
            "last_host_feature_build_ns",
            self.profile.last_host_feature_build_ns,
        )?;
        dict.set_item(
            "last_host_fallback_rows",
            self.profile.last_host_fallback_rows,
        )?;
        dict.set_item("prediction_total_ns", self.profile.prediction_total_ns)?;
        dict.set_item(
            "state_slot_resolution_ns",
            self.profile.state_slot_resolution_ns,
        )?;
        dict.set_item("feature_upload_ns", self.profile.feature_upload_ns)?;
        dict.set_item("flat_feature_rows", self.profile.flat_feature_rows)?;
        dict.set_item(
            "borrowed_feature_uploads",
            self.profile.borrowed_feature_uploads,
        )?;
        dict.set_item("command_setup_ns", self.profile.command_setup_ns)?;
        dict.set_item("submit_to_readback_ns", self.profile.submit_to_readback_ns)?;
        dict.set_item("kernel_ns", self.profile.kernel_ns)?;
        dict.set_item("result_conversion_ns", self.profile.result_conversion_ns)?;
        dict.set_item("python_result_ns", self.profile.python_result_ns)?;
        dict.set_item(
            "python_binding_total_ns",
            self.profile.python_binding_total_ns,
        )?;
        dict.set_item(
            "kernel_timestamp_samples",
            self.profile.kernel_timestamp_samples,
        )?;
        dict.set_item(
            "last_prediction_total_ns",
            self.profile.last_prediction_total_ns,
        )?;
        dict.set_item(
            "last_state_slot_resolution_ns",
            self.profile.last_state_slot_resolution_ns,
        )?;
        dict.set_item(
            "last_feature_upload_ns",
            self.profile.last_feature_upload_ns,
        )?;
        dict.set_item("last_command_setup_ns", self.profile.last_command_setup_ns)?;
        dict.set_item(
            "last_submit_to_readback_ns",
            self.profile.last_submit_to_readback_ns,
        )?;
        dict.set_item("last_kernel_ns", self.profile.last_kernel_ns)?;
        dict.set_item(
            "last_result_conversion_ns",
            self.profile.last_result_conversion_ns,
        )?;
        dict.set_item("last_python_result_ns", self.profile.last_python_result_ns)?;
        dict.set_item(
            "last_python_binding_total_ns",
            self.profile.last_python_binding_total_ns,
        )?;
        dict.set_item("last_prediction_rows", self.profile.last_prediction_rows)?;
        dict.set_item("last_padded_rows", self.profile.last_padded_rows)?;
        dict.set_item(
            "last_rows_per_workgroup",
            self.profile.last_rows_per_workgroup,
        )?;
        dict.set_item("last_lanes_per_row", self.profile.last_lanes_per_row)?;
        dict.set_item("last_workgroup_size", self.profile.last_workgroup_size)?;
        dict.set_item(
            "last_prediction_kernel",
            if self.profile.last_shared_rows_kernel {
                PredictionKernel::SharedRows2.name()
            } else {
                PredictionKernel::SingleRow.name()
            },
        )?;
        dict.set_item("slot_cache_entries", self.slot_cache.len())?;
        dict.set_item("direct_state_packing", self.card_states.direct_pack)?;
        dict.set_item(
            "ordered_slot_cache_enabled",
            self.ordered_slot_cache.is_some(),
        )?;
        dict.set_item(
            "ordered_slot_cache_batches",
            self.ordered_slot_cache
                .as_ref()
                .map_or(0, |cache| cache.batches.len()),
        )?;
        dict.set_item(
            "ordered_slot_cache_rows",
            self.ordered_slot_cache
                .as_ref()
                .map_or(0, |cache| cache.rows),
        )?;
        dict.set_item(
            "ordered_slot_cache_payload_bytes",
            self.ordered_slot_cache
                .as_ref()
                .map_or(0, OrderedSlotCache::payload_bytes),
        )?;
        dict.set_item(
            "ordered_slot_cache_batch_hits",
            self.ordered_slot_cache
                .as_ref()
                .map_or(0, |cache| cache.hits),
        )?;
        dict.set_item(
            "ordered_slot_cache_batch_misses",
            self.ordered_slot_cache
                .as_ref()
                .map_or(0, |cache| cache.misses),
        )?;
        dict.set_item("slot_cache_hits", self.profile.slot_cache_hits)?;
        dict.set_item("slot_cache_misses", self.profile.slot_cache_misses)?;
        dict.set_item("last_slot_cache_hits", self.profile.last_slot_cache_hits)?;
        dict.set_item(
            "last_slot_cache_misses",
            self.profile.last_slot_cache_misses,
        )?;
        dict.set_item("adaptive_splits", self.profile.adaptive_splits)?;
        dict.set_item("oom_retries", self.profile.oom_retries)?;

        let states = PyDict::new_bound(py);
        for (name, arena) in [
            ("card", &self.card_states),
            ("deck", &self.deck_states),
            ("note", &self.note_states),
            ("preset", &self.preset_states),
            ("global", &self.global_states),
        ]
        .into_iter()
        .chain(self.block_states.as_ref().map(|arena| ("block", arena)))
        {
            let value = PyDict::new_bound(py);
            value.set_item("entries", arena.slots.len())?;
            value.set_item("free_slots", arena.free_slots.len())?;
            value.set_item("slot_high_water", arena.next_slot)?;
            value.set_item("capacity", arena.capacity)?;
            value.set_item("entry_bytes", arena.entry_bytes())?;
            value.set_item("allocated_bytes", arena.allocated_bytes())?;
            states.set_item(name, value)?;
        }
        dict.set_item("states", states)?;
        Ok(dict.unbind())
    }
}

fn binding(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

impl NativeRnn {
    pub(super) fn recover_gpu_prediction_oom(&mut self) -> Result<()> {
        if let Some(predictor) = self.gpu.as_mut() {
            predictor.profile.adaptive_splits += 1;
            predictor.profile.oom_retries += 1;
            predictor
                .context
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .context("GPU prediction allocation recovery did not complete")?;
        }
        Ok(())
    }

    pub(super) fn record_gpu_host_preparation(
        &mut self,
        input_parse_ns: u128,
        scope_validation_ns: u128,
        feature_build_ns: u128,
        fallback_rows: u64,
    ) {
        let Some(predictor) = self.gpu.as_mut() else {
            return;
        };
        predictor.profile.host_input_parse_ns += input_parse_ns;
        predictor.profile.host_scope_validation_ns += scope_validation_ns;
        predictor.profile.host_feature_build_ns += feature_build_ns;
        predictor.profile.host_fallback_rows += fallback_rows;
        predictor.profile.last_host_input_parse_ns = input_parse_ns;
        predictor.profile.last_host_scope_validation_ns = scope_validation_ns;
        predictor.profile.last_host_feature_build_ns = feature_build_ns;
        predictor.profile.last_host_fallback_rows = fallback_rows;
    }

    pub(super) fn record_gpu_python_result(
        &mut self,
        python_result_ns: u128,
        python_binding_total_ns: u128,
    ) {
        let Some(predictor) = self.gpu.as_mut() else {
            return;
        };
        predictor.profile.python_result_ns += python_result_ns;
        predictor.profile.python_binding_total_ns += python_binding_total_ns;
        predictor.profile.last_python_result_ns = python_result_ns;
        predictor.profile.last_python_binding_total_ns = python_binding_total_ns;
    }

    pub(super) fn ensure_gpu(&mut self) -> Result<()> {
        if self.gpu.as_ref().is_some_and(|gpu| !gpu.membership_valid) {
            self.gpu = None;
        }
        if self.gpu.is_none() {
            self.gpu = Some(GpuPredictor::new(self, None)?);
        }
        Ok(())
    }

    fn ensure_gpu_for_prediction(&mut self, ids: GpuRowKeys<'_>) -> Result<()> {
        ensure!(
            ids.blocks.is_none_or(|blocks| blocks.len() == ids.len()),
            "GPU prediction rows and their creation blocks do not match"
        );
        ensure!(
            !self.gpu.as_ref().is_some_and(|gpu| !gpu.membership_valid),
            "GPU prediction state population failed; retry the public prediction call"
        );
        if self.gpu.is_none() {
            let requested = (std::env::var("RWKV_SRS_V1_GPU_REQUESTED_STATES").as_deref()
                != Ok("0"))
            .then_some(ids);
            self.gpu = Some(GpuPredictor::new(self, requested)?);
            return Ok(());
        }
        // Temporarily detach only to borrow canonical state while extending the
        // cache. Keep failed caches alive for pending readback drainage; the next
        // public prediction rebuilds them from authoritative CPU state.
        let mut gpu = self.gpu.take().expect("GPU predictor initialized");
        let result = gpu.populate_requested_states(self, ids);
        if result.is_err() {
            gpu.membership_valid = false;
        }
        self.gpu = Some(gpu);
        result
    }

    /// The rows of a finished public call to compare with the CPU, when its
    /// predictor answers a public FP16 request with half arithmetic and the
    /// call is one the schedule checks: a predictor's first, second, fourth,
    /// eighth call and so on, so that the comparison's cost stays a vanishing
    /// share of a long session while it still sees later data.
    pub(super) fn gpu_half_math_check_rows(&mut self, rows: usize) -> Option<Vec<usize>> {
        let predictor = self.gpu.as_mut()?;
        if rows == 0
            || predictor.requested_math != Some(PredictionMath::Fp16)
            || !predictor.precision.half_math()
        {
            return None;
        }
        predictor.half_math_calls += 1;
        predictor
            .half_math_calls
            .is_power_of_two()
            .then(|| half_math_check_rows(rows))
    }

    /// Records a comparison of sampled GPU results with the CPU's and returns
    /// the reason to stop using half arithmetic when they disagree.
    pub(super) fn gpu_half_math_verdict(&mut self, gpu: &[f64], cpu: &[f64]) -> Option<String> {
        let (largest, disagreeing) = half_math_disagreement(gpu, cpu);
        if let Some(predictor) = self.gpu.as_mut() {
            predictor.profile.prediction_self_checks += 1;
            predictor.profile.prediction_self_check_rows += gpu.len() as u64;
            predictor.profile.last_prediction_self_check_difference = Some(largest);
        }
        (disagreeing != 0).then(|| {
            format!(
                "FP16 GPU arithmetic disagreed with the CPU on {disagreeing} of {} checked rows \
                 (largest difference {largest:.4}, allowed {HALF_MATH_CHECK_TOLERANCE})",
                gpu.len()
            )
        })
    }

    /// A half kernel's invalid result in the public call that just failed.
    pub(super) fn take_gpu_half_math_rejection(&mut self) -> Option<String> {
        self.gpu.as_mut()?.half_math_rejection.take()
    }

    /// Stops using half GPU prediction arithmetic in this runtime: the next
    /// call builds a predictor with FP32 arithmetic, whose profile carries
    /// the reason. Only between public calls: nothing may be pending.
    pub(super) fn reject_gpu_half_math(&mut self, reason: String) {
        self.gpu_half_math_rejection = Some(reason);
        self.gpu = None;
    }

    pub(super) fn predict_gpu(
        &mut self,
        features: GpuPredictionFeatures<'_>,
        ids: GpuRowKeys<'_>,
    ) -> Result<Vec<f64>> {
        self.ensure_gpu_for_prediction(ids)?;
        self.gpu
            .as_mut()
            .expect("GPU predictor initialized")
            .predict(features, ids)
    }

    pub(super) fn begin_gpu_prediction_pipeline(
        &mut self,
        inputs: &[crate::state::ReviewInput],
    ) -> Result<()> {
        self.begin_gpu_prediction_pipeline_with(|| {
            (
                inputs
                    .iter()
                    .map(crate::state::FeatureState::normalized_review_ids)
                    .collect::<Vec<_>>(),
                None,
            )
        })
    }

    /// As `begin_gpu_prediction_pipeline`, for callers that already hold the
    /// entity IDs (V2o), and each row's creation block for a model with a
    /// block stream (V3o).
    pub(super) fn begin_gpu_prediction_pipeline_with(
        &mut self,
        ids: impl FnOnce() -> (Vec<ReviewIds>, Option<Vec<i64>>),
    ) -> Result<()> {
        if self.gpu.is_none()
            && std::env::var("RWKV_SRS_V1_GPU_REQUESTED_STATES").as_deref() != Ok("0")
        {
            // Reserve initial complete membership before bounded dispatches.
            // Otherwise a large first call would repeatedly grow/copy arenas
            // while earlier chunks are in flight. Warm calls need no ID copy.
            let (ids, blocks) = ids();
            let requested = GpuRowKeys {
                ids: &ids,
                blocks: blocks.as_deref(),
            };
            self.gpu = Some(GpuPredictor::new(self, Some(requested))?);
        } else {
            // No rows to add: the chunks populate what they ask for.
            self.ensure_gpu_for_prediction(GpuRowKeys::ids(&[]))?;
        }
        let predictor = self.gpu.as_mut().expect("GPU predictor initialized");
        predictor.profile.prediction_pipeline_calls += 1;
        Self::reset_gpu_prediction_pipeline_last_profile(predictor);
        Ok(())
    }

    fn reset_gpu_prediction_pipeline_last_profile(predictor: &mut GpuPredictor) {
        predictor.profile.last_prediction_pipeline_submitted_chunks = 0;
        predictor.profile.last_prediction_pipeline_blocked_wait_ns = 0;
        predictor.profile.last_prediction_pipeline_overlap_ns = 0;
        predictor.profile.last_prediction_pipeline_fallbacks = 0;
        predictor.profile.last_prediction_pipeline_total_ns = 0;
        predictor.profile.last_prediction_pipeline_high_water_bytes = 0;
    }

    pub(super) fn reset_gpu_prediction_pipeline_last(&mut self) {
        // Called at a new public prediction boundary, after any failed call's
        // pending chunks have been drained. Do not swap GPU devices mid-call.
        if self.gpu.as_ref().is_some_and(|gpu| !gpu.membership_valid) {
            self.gpu = None;
        }
        let Some(predictor) = self.gpu.as_mut() else {
            return;
        };
        // A rejection belongs to the public call it failed.
        predictor.half_math_rejection = None;
        Self::reset_gpu_prediction_pipeline_last_profile(predictor);
    }

    pub(super) fn submit_gpu_prediction(
        &mut self,
        features: GpuPredictionFeatures<'_>,
        ids: GpuRowKeys<'_>,
    ) -> Result<PendingGpuPrediction> {
        self.ensure_gpu_for_prediction(ids)?;
        self.gpu
            .as_mut()
            .expect("GPU predictor initialized")
            .submit_prediction(features, ids, true)
    }

    pub(super) fn collect_gpu_prediction(
        &mut self,
        pending: PendingGpuPrediction,
    ) -> Result<Vec<f64>> {
        self.gpu
            .as_mut()
            .context("GPU predictor was released with a pending prediction")?
            .collect_prediction(pending)
    }

    pub(super) fn record_gpu_prediction_pipeline_high_water(&mut self, bytes: u64) {
        let Some(predictor) = self.gpu.as_mut() else {
            return;
        };
        predictor.profile.prediction_pipeline_high_water_bytes = predictor
            .profile
            .prediction_pipeline_high_water_bytes
            .max(bytes);
        predictor.profile.last_prediction_pipeline_high_water_bytes = predictor
            .profile
            .last_prediction_pipeline_high_water_bytes
            .max(bytes);
    }

    pub(super) fn record_gpu_prediction_pipeline_overlap(&mut self, overlap_ns: u128) {
        let Some(predictor) = self.gpu.as_mut() else {
            return;
        };
        predictor.profile.prediction_pipeline_overlap_ns += overlap_ns;
        predictor.profile.last_prediction_pipeline_overlap_ns += overlap_ns;
    }

    pub(super) fn record_gpu_prediction_pipeline_fallback(&mut self) {
        let Some(predictor) = self.gpu.as_mut() else {
            return;
        };
        predictor.profile.prediction_pipeline_fallbacks += 1;
        predictor.profile.last_prediction_pipeline_fallbacks += 1;
    }

    pub(super) fn finish_gpu_prediction_pipeline(&mut self, total_ns: u128, succeeded: bool) {
        let Some(predictor) = self.gpu.as_mut() else {
            return;
        };
        predictor.profile.prediction_pipeline_total_ns += total_ns;
        predictor.profile.last_prediction_pipeline_total_ns = total_ns;
        if succeeded {
            predictor.profile.prediction_total_ns += total_ns;
            predictor.profile.last_prediction_total_ns = total_ns;
        }
    }

    pub(super) fn invalidate_gpu(&mut self) {
        self.gpu = None;
    }

    pub(super) fn release_gpu(&mut self) -> bool {
        let prediction_released = self.gpu.take().is_some();
        let process_scan_released = self.gpu_process_scan.take().is_some();
        prediction_released || process_scan_released
    }

    pub(super) fn synchronize_gpu(&mut self) -> Result<u128> {
        let Some(predictor) = self.gpu.as_mut() else {
            return Ok(0);
        };
        let start = Instant::now();
        predictor
            .context
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("GPU state synchronization failed")?;
        let elapsed_ns = start.elapsed().as_nanos();
        predictor.profile.synchronization_count += 1;
        predictor.profile.synchronization_wait_ns += elapsed_ns;
        predictor.profile.last_synchronization_wait_ns = elapsed_ns;
        Ok(elapsed_ns)
    }

    pub(super) fn sync_gpu_review_states(
        &mut self,
        card_id: i64,
        note_id: i64,
        deck_id: i64,
        preset_id: i64,
    ) -> Result<()> {
        self.sync_gpu_row_states((card_id, note_id, deck_id, preset_id), None)
    }

    /// Upload the states an answer row just committed into the resident
    /// prediction arenas. `block` is the row's creation block for a model
    /// with a block stream (V3o).
    pub(super) fn sync_gpu_row_states(
        &mut self,
        (card_id, note_id, deck_id, preset_id): ReviewIds,
        block: Option<i64>,
    ) -> Result<()> {
        let Some(mut predictor) = self.gpu.take() else {
            return Ok(());
        };
        let block = match block {
            Some(block_id) => Some((
                block_id,
                self.block_states
                    .get(&block_id)
                    .context("updated block state is missing")?,
            )),
            None => None,
        };
        let updated = predictor.update_review_states(
            card_id,
            self.card_states
                .get(&card_id)
                .context("updated card state is missing")?,
            note_id,
            self.note_states
                .get(&note_id)
                .context("updated note state is missing")?,
            deck_id,
            self.deck_states
                .get(&deck_id)
                .context("updated deck state is missing")?,
            preset_id,
            self.preset_states
                .get(&preset_id)
                .context("updated preset state is missing")?,
            self.global_state
                .as_ref()
                .context("updated global state is missing")?,
            block,
        );
        if updated.is_ok() {
            self.gpu = Some(predictor);
        }
        // Canonical FP32 CPU state is already committed. Any allocation,
        // upload, or topology failure drops the optional prediction cache so
        // later GPU prediction can rebuild it from that canonical state.
        Ok(())
    }

    /// `block` is the undone row's creation block for a model with a block
    /// stream (V3o).
    pub(super) fn restore_gpu_review_states_after_undo(
        &mut self,
        card_id: i64,
        note_id: i64,
        deck_id: i64,
        preset_id: i64,
        block: Option<i64>,
    ) {
        let Some(mut predictor) = self.gpu.take() else {
            return;
        };
        let restored = predictor.restore_review_states_after_undo(
            card_id,
            self.card_states.get(&card_id),
            note_id,
            self.note_states.get(&note_id),
            deck_id,
            self.deck_states.get(&deck_id),
            preset_id,
            self.preset_states.get(&preset_id),
            self.global_state.as_ref(),
            block.map(|block_id| (block_id, self.block_states.get(&block_id))),
        );
        if restored.is_ok() {
            self.gpu = Some(predictor);
        }
        // Any unexpected topology or upload failure leaves canonical CPU state
        // restored and falls back to lazy full GPU reconstruction.
    }

    pub(super) fn gpu_profile_pydict(&self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        self.gpu
            .as_ref()
            .map(|predictor| predictor.to_pydict(py))
            .transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn public_prediction_math_fallback_is_ordered_and_observable() {
        for (cooperative, success, expected) in [
            (
                true,
                GpuPrecision::FullF16WidePartials8,
                vec![GpuPrecision::FullF16WidePartials8],
            ),
            (
                true,
                GpuPrecision::FullF16Readout4,
                vec![
                    GpuPrecision::FullF16WidePartials8,
                    GpuPrecision::FullF16Readout4,
                ],
            ),
            (
                false,
                GpuPrecision::FullF16Readout4,
                vec![GpuPrecision::FullF16Readout4],
            ),
            (
                false,
                GpuPrecision::StateF16FullF32,
                vec![GpuPrecision::FullF16Readout4, GpuPrecision::StateF16FullF32],
            ),
            (
                true,
                GpuPrecision::StateF16FullF32,
                vec![
                    GpuPrecision::FullF16WidePartials8,
                    GpuPrecision::FullF16Readout4,
                    GpuPrecision::StateF16FullF32,
                ],
            ),
        ] {
            let mut seen = Vec::new();
            let (actual, payload, reason) =
                compile_public_prediction_math(PredictionMath::Fp16, cooperative, |precision| {
                    seen.push(precision);
                    if precision == success {
                        Ok(17)
                    } else {
                        bail!("injected compile failure")
                    }
                })
                .unwrap();
            assert_eq!(actual, success);
            assert_eq!(payload, 17);
            assert_eq!(seen, expected);
            assert_eq!(reason.is_some(), !cooperative || seen.len() > 1);
            if seen.len() > 1 {
                assert!(reason.unwrap().contains("injected compile failure"));
            }
        }
        let mut seen = Vec::new();
        let result = compile_public_prediction_math(PredictionMath::Fp32, true, |precision| {
            seen.push(precision);
            bail!("injected FP32 compile failure")
        }) as Result<(GpuPrecision, (), Option<String>)>;
        assert_eq!(seen, [GpuPrecision::StateF16FullF32]);
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("injected FP32 compile failure"));
        assert!(PredictionMath::parse("fp16").is_ok());
        assert!(PredictionMath::parse("fp32").is_ok());
        assert!(PredictionMath::parse("f16").is_err());
    }

    #[test]
    fn direct_state_packing_preserves_tensor_bits_and_logical_order() -> Result<()> {
        use candle_core::{DType, Device, Tensor};
        let finite_halves: Vec<_> = (0..=u16::MAX)
            .map(half::f16::from_bits)
            .filter(|value| value.is_finite())
            .collect();
        let full = Tensor::new(finite_halves.as_slice(), &Device::Cpu)?;
        for dtype in [DType::F16, DType::F32] {
            let source = full.to_dtype(dtype)?;
            let views = [
                source.clone(),
                source.narrow(0, 17, 4096)?,
                source.narrow(0, 0, 4096)?.reshape((64, 64))?.t()?,
            ];
            for tensor in views {
                let mut control = vec![half::f16::NEG_ZERO; 3];
                let mut candidate = control.clone();
                append_tensor_f16(&mut control, &tensor, tensor.elem_count(), "test", false)?;
                append_tensor_f16(&mut candidate, &tensor, tensor.elem_count(), "test", true)?;
                assert_eq!(
                    bytemuck::cast_slice::<_, u16>(&control),
                    bytemuck::cast_slice::<_, u16>(&candidate),
                );
                let before = candidate.clone();
                assert!(append_tensor_f16(
                    &mut candidate,
                    &tensor,
                    tensor.elem_count() + 1,
                    "test",
                    true,
                )
                .is_err());
                assert_eq!(
                    bytemuck::cast_slice::<_, u16>(&candidate),
                    bytemuck::cast_slice::<_, u16>(&before),
                );
            }
        }
        Ok(())
    }

    #[test]
    fn direct_state_packing_preserves_flat_entity_offsets() -> Result<()> {
        use super::super::state::FlatStateValues;
        use std::sync::Arc;
        let layers = 2;
        let per_entity = layers * STATE_LAYER_ELEMENTS;
        let values: Vec<_> = (0..per_entity * 3)
            .map(|index| (index as f32 - per_entity as f32) / 32768.0)
            .collect();
        let storage = [
            FlatStateValues::F32(Arc::new(values.clone())),
            FlatStateValues::F16(Arc::new(crate::state_precision::fp16_values(&values))),
        ];
        for storage in storage {
            for entity in 0..3 {
                let state =
                    FlatNativeRnnModuleState::from_storage(storage.clone(), entity, layers)?;
                let expected = crate::state_precision::fp16_values(
                    &values[entity * per_entity..(entity + 1) * per_entity],
                );
                let mut control = vec![half::f16::NEG_ZERO];
                let mut candidate = control.clone();
                append_flat_state_f16(&mut control, &state, layers, "test", false)?;
                append_flat_state_f16(&mut candidate, &state, layers, "test", true)?;
                assert_eq!(
                    bytemuck::cast_slice::<_, u16>(&control),
                    bytemuck::cast_slice::<_, u16>(&candidate),
                );
                assert_eq!(
                    bytemuck::cast_slice::<_, u16>(&candidate[1..]),
                    bytemuck::cast_slice::<_, u16>(&expected),
                );
                let before = candidate.len();
                assert!(append_flat_state_f16(&mut candidate, &state, 1, "test", true).is_err());
                assert_eq!(candidate.len(), before);
            }
        }
        Ok(())
    }

    #[test]
    fn direct_state_packing_is_explicitly_opt_in() {
        for value in [None, Some(""), Some("default"), Some("0")] {
            assert!(!direct_state_packing_enabled(value).unwrap());
        }
        assert!(direct_state_packing_enabled(Some("1")).unwrap());
        assert!(direct_state_packing_enabled(Some("true")).is_err());
    }

    #[test]
    fn borrowed_flat_features_preserve_rows_splits_and_padding() {
        let rows = (0..3)
            .map(|index| vec![index as f32 + 0.25; FEATURE_DIM])
            .collect::<Vec<_>>();
        let flat = rows.iter().flatten().copied().collect::<Vec<_>>();
        for features in [
            GpuPredictionFeatures::Rows(&rows),
            GpuPredictionFeatures::Flat(&flat),
        ] {
            features.validate().unwrap();
            assert_eq!(features.len(), 3);
            let (left, right) = features.split_at(1);
            assert_eq!(left.len(), 1);
            assert_eq!(right.len(), 2);
            assert_eq!(left.row(0), rows[0]);
            assert_eq!(right.row(0), rows[1]);
            assert_eq!(right.row(1), rows[2]);
            let padded = features.fp32_upload(4);
            assert!(matches!(padded, Cow::Owned(_)));
            assert_eq!(&padded[..flat.len()], flat);
            assert_eq!(&padded[flat.len()..], &[0.0; FEATURE_DIM]);
        }
        let upload = GpuPredictionFeatures::Flat(&flat).fp32_upload(3);
        assert!(matches!(upload, Cow::Borrowed(_)));
        assert_eq!(upload.as_ptr(), flat.as_ptr());
        assert!(GpuPredictionFeatures::Flat(&flat[..flat.len() - 1])
            .validate()
            .is_err());
        assert!(GpuPredictionFeatures::Rows(&[vec![0.0; FEATURE_DIM - 1]])
            .validate()
            .is_err());
        GpuPredictionFeatures::Flat(&[]).validate().unwrap();
        GpuPredictionFeatures::Rows(&[]).validate().unwrap();
    }

    #[test]
    fn bulk_half_features_match_scalar_rounding_rows_and_padding() {
        let samples = [
            0.0,
            -0.0,
            1.001,
            f32::MIN_POSITIVE,
            65504.0,
            65520.0,
            1e30,
            -1e30,
            f32::from_bits(1),
            1.0 + 1.0 / 2048.0,
        ];
        let flat = (0..3 * FEATURE_DIM)
            .map(|i| samples[i % samples.len()])
            .collect::<Vec<_>>();
        let rows = flat
            .chunks_exact(FEATURE_DIM)
            .map(|row| row.to_vec())
            .collect::<Vec<_>>();
        for features in [
            GpuPredictionFeatures::Flat(&flat),
            GpuPredictionFeatures::Rows(&rows),
        ] {
            for padded in [3, 4] {
                let scalar = features.fp16_upload(padded, false);
                let bulk = features.fp16_upload(padded, true);
                assert_eq!(
                    scalar.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    bulk.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
        }
        for features in [
            GpuPredictionFeatures::Flat(&[]),
            GpuPredictionFeatures::Rows(&[]),
        ] {
            assert!(features.fp16_upload(0, true).is_empty());
            assert!(features
                .fp16_upload(1, true)
                .iter()
                .all(|v| *v == f16::ZERO));
        }
        assert!(bulk_half_feature_packing(None).unwrap());
        assert!(!bulk_half_feature_packing(Some("0")).unwrap());
        assert!(bulk_half_feature_packing(Some("1")).unwrap());
        assert!(bulk_half_feature_packing(Some("invalid")).is_err());
    }

    #[test]
    fn shared_half_feature_upload_preserves_odd_width_rows_and_alignment() {
        for rows in [0, 1, 3, 17, 32] {
            let source: Vec<_> = (0..rows * 275).map(|i| (i as f32 - 5.0) / 2048.0).collect();
            let padded = source.len().next_multiple_of(2);
            let packed = bulk_half_feature_upload(&source, padded);
            assert_eq!(packed.len(), padded);
            assert_eq!(bytemuck::cast_slice::<_, u8>(&packed).len() % 4, 0);
            for (actual, expected) in packed.iter().zip(&source) {
                assert_eq!(actual.to_bits(), f16::from_f32(*expected).to_bits());
            }
            assert!(packed[source.len()..]
                .iter()
                .all(|value| *value == f16::ZERO));
        }
    }

    #[test]
    fn layer_norm_captures_shared_mean_before_reusing_reduction_scratch() {
        // Keep every duplicated/template specialization protected, even when
        // the local adapter happens to execute a complete row in one wave.
        for (name, source, expected) in [
            ("V1 prediction", include_str!("gpu_predict.wgsl"), 1),
            (
                "shared-row prediction",
                include_str!("gpu_predict_shared_rows.wgsl"),
                1,
            ),
            ("scan preparation", include_str!("gpu_process_scan.wgsl"), 1),
            ("process heads", include_str!("gpu_process_heads.wgsl"), 1),
            (
                "fused projections",
                include_str!("gpu_process_fused_projections.wgsl"),
                2,
            ),
        ] {
            let mut found = 0;
            for mean in source.split("\n    let mean = ").skip(1) {
                let (_, after_load) = mean.split_once(';').unwrap();
                let (before_reuse, _) = after_load.split_once("var variance_sum").unwrap();
                assert!(
                    before_reuse.contains("workgroupBarrier();"),
                    "{name} reuses shared mean without a read barrier"
                );
                found += 1;
            }
            assert_eq!(found, expected, "{name}: normalization template changed");
        }
    }

    #[test]
    fn state_layout_is_four_byte_aligned() {
        for layers in [2usize, 3, 4] {
            assert_eq!((layers * STATE_LAYER_ELEMENTS * 2) % 4, 0);
        }
    }

    #[test]
    fn packed_linear_zero_pads_only_the_incomplete_input_group() {
        for input in [1, 3, 4, 108, 275, 276] {
            let output = 3;
            let values: Vec<f32> = (0..input * output).map(|i| (i + 1) as f32).collect();
            let linear = LinearWeights {
                weight: candle_core::Tensor::from_vec(
                    values.clone(),
                    (output, input),
                    &candle_core::Device::Cpu,
                )
                .unwrap(),
                bias: None,
            };
            let mut packer = WeightPacker::default();
            let packed = packer.linear(&linear, input, output).unwrap();
            assert_eq!(packed.weight, 0);
            let padded = input.div_ceil(4) * 4;
            assert_eq!(packer.full_precision_values.len(), padded * output);
            for row in 0..output {
                for col in 0..padded {
                    let offset = (col / 4) * output * 4 + row * 4 + col % 4;
                    let expected = if col < input {
                        values[row * input + col]
                    } else {
                        0.0
                    };
                    assert_eq!(packer.full_precision_values[offset], expected);
                    assert_eq!(packer.values[offset], f16::from_f32(expected));
                }
            }
        }
    }

    #[test]
    fn undo_slot_retirement_preserves_survivors_and_reuses_non_tail_holes() {
        let mut slots = HashMap::from([(10i64, 0u32), (11, 1), (12, 2)]);
        let mut free = Vec::new();
        assert!(!retire_slot(&mut slots, &mut free, 99));
        assert_eq!(slots.len(), 3);
        assert!(retire_slot(&mut slots, &mut free, 11));
        assert_eq!(slots[&10], 0);
        assert_eq!(slots[&12], 2);
        assert_eq!(free.pop(), Some(1));
        slots.insert(13, 1);
        assert!(retire_slot(&mut slots, &mut free, 13));
        assert!(retire_slot(&mut slots, &mut free, 12));
        assert!(retire_slot(&mut slots, &mut free, 10));
        assert!(slots.is_empty());
        free.sort_unstable();
        assert_eq!(free, [0, 1, 2]);
    }

    #[test]
    fn model_packer_retains_fp32_values_for_default_and_fp16_fallback() {
        let model_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("crate lives under rust/rwkv-srs-cpu")
            .join("tests/fixtures/models/RWKV_trained_on_101_4999.safetensors");
        let rnn = NativeRnn::from_checkpoint(model_path).unwrap();
        let packed = PackedModel::from_weights(rnn.v1_weights()).unwrap();
        assert_eq!(packed.values.len(), packed.full_precision_values.len());
        let norm = &rnn.v1_weights().features2card.norm;
        let expected_weight = f32_tensor_data(&norm.weight).unwrap();
        let expected_bias = f32_tensor_data(&norm.bias).unwrap();
        let weight_offset = packed.features_norm.weight as usize;
        let bias_offset = packed.features_norm.bias as usize;

        assert_eq!(
            &packed.normalization_values[weight_offset..weight_offset + 512],
            expected_weight.as_slice().unwrap()
        );
        assert_eq!(
            packed.values[bias_offset].to_f32(),
            f16::from_f32(expected_bias.as_slice().unwrap()[0]).to_f32()
        );
        assert_eq!(
            packed.full_precision_values[bias_offset],
            expected_bias.as_slice().unwrap()[0]
        );
    }

    #[test]
    fn shader_template_supports_all_portable_row_tiles() {
        let model_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("crate lives under rust/rwkv-srs-cpu")
            .join("tests/fixtures/models/RWKV_trained_on_101_4999.safetensors");
        let rnn = NativeRnn::from_checkpoint(model_path).unwrap();
        let packed = PackedModel::from_weights(rnn.v1_weights()).unwrap();
        assert_eq!(packed.layer_metadata().len(), 16);

        for precision in [
            GpuPrecision::Mixed,
            GpuPrecision::StateF16FullF32,
            GpuPrecision::F16InputsFullF32,
            GpuPrecision::FullF16,
            GpuPrecision::FullF16Readout4,
            GpuPrecision::FullF16HeadCoop,
            GpuPrecision::FullF16Project16,
            GpuPrecision::FullF16FusedQuery,
            GpuPrecision::FullF16KvCoop,
            GpuPrecision::FullF16ThinCoop,
            GpuPrecision::FullF16ThinCoop8,
            GpuPrecision::FullF16WidePartials8,
            GpuPrecision::FullF16Serial,
            GpuPrecision::FullF16LegacyNorm,
        ] {
            for (lanes, rows) in [(64usize, 1usize), (64, 2), (64, 4), (128, 1)] {
                let source = packed
                    .shader_source(rows, lanes, precision, PredictionKernel::SingleRow)
                    .unwrap();
                assert!(!source.contains("/*__"));
                assert!(source.contains(&format!("@compute @workgroup_size({})", rows * lanes)));
                assert!(source.contains(&format!("const ROWS_PER_GROUP: u32 = {rows}u;")));
                assert!(source.contains(&format!("const LANES_PER_ROW: u32 = {lanes}u;")));
                assert!(source.contains(&format!("alias Math = {};", precision.math_type())));
                assert!(source.contains(&format!(
                    "const HALF_READOUT_FOUR: bool = {};",
                    precision.four_partial_readout(),
                )));
                assert!(source.contains("var sum: Math = 0.0;"));
                assert!(source.contains("probabilities: array<f32>"));
                assert!(source.contains("var<workgroup> x: array<Math,"));
                assert!(!source.contains("subgroupShuffleXor"));
                assert!(!source.contains("@builtin(subgroup"));
                assert!(!source.contains("if (input_index + 16u > input_dim)"));
            }

            let shared = packed
                .shader_source(2, 128, precision, PredictionKernel::SharedRows2)
                .unwrap();
            assert!(!shared.contains("/*__"));
            assert!(shared.contains("fn predict_shared_rows("));
            assert!(shared.contains("fn shared_linear_tmp0("));
            assert!(shared.contains("fn shared_lerp_time("));
            assert!(shared.contains("var sum0: Math = 0.0;"));
            assert!(shared.contains("var sum1: Math = 0.0;"));
            assert!(shared.contains("@compute @workgroup_size(128)"));
            assert_eq!(
                shared.matches("if (input_index + 16u > input_dim)").count(),
                if precision.unrolled_half_projections()
                    && precision != GpuPrecision::FullF16WidePartials8
                {
                    9
                } else {
                    0
                },
            );
            assert_eq!(
                shared.contains("subgroupShuffleXor"),
                precision.cooperative_heads()
            );
            assert_eq!(
                shared.matches("if (input_index + 32u > input_dim)").count(),
                if precision == GpuPrecision::FullF16WidePartials8 {
                    9
                } else {
                    0
                }
            );
            assert_eq!(
                shared.contains("let deformed_key = deformed * a;"),
                precision == GpuPrecision::FullF16FusedQuery,
            );
            assert_eq!(
                shared.contains("sqrt(half_head_statistic_sum32(f32(k) * f32(k)))"),
                precision.cooperative_kv(),
            );
            assert_eq!(
                shared.contains("fn half_thin_linear_x("),
                precision.thin_projection_partials().is_some()
            );
            assert_eq!(
                shared.contains("@builtin(subgroup_id)"),
                precision.cooperative_heads()
            );
            assert_eq!(
                shared.contains(
                    "half_head_lane = half_subgroup * half_subgroup_size + half_subgroup_lane;"
                ),
                precision.cooperative_heads()
            );
        }
    }

    #[test]
    fn fused_query_specialization_preserves_the_qualified_shader_text() {
        use sha2::{Digest, Sha256};
        let template = include_str!("gpu_predict_shared_rows.wgsl");
        let half = prepare_shared_recurrent_queries(template.to_owned()).unwrap();
        // Frozen from the text the FP16 qualifications ran.
        assert_eq!(
            format!("{:x}", Sha256::digest(half.as_bytes())),
            "3ed05f360f8ba331bc840024c3402f7ca4ea26d607c584611a74f80154a0fae8"
        );
        assert!(half.contains("var key_readout: Math = 0.0;"));
        assert!(half.contains("let deformed_key = deformed * a;"));
        assert!(half.contains(
            "let query4 = vec4<Math>(tmp1[d], tmp1[d + 1u], tmp1[d + 2u], tmp1[d + 3u]);"
        ));
        assert_eq!(
            half.matches("workgroupBarrier();").count() + 1,
            template.matches("workgroupBarrier();").count(),
        );
        assert!(prepare_shared_recurrent_queries(
            template.replace("var key_readout: Math", "var key_readout: f64")
        )
        .is_err());
    }

    #[test]
    fn ordered_slots_require_exact_order_and_have_bounded_retention() {
        let mut cache = OrderedSlotCache::default();
        let ids = [(1, 2, 3, 4), (5, 6, 7, 8)];
        let slots = [1, 2, 3, 4, 0, 5, 6, 7, 8, 0];
        cache.insert(&ids, &slots);
        assert_eq!(cache.get(&ids), Some(slots.as_slice()));
        assert!(cache.get(&[ids[1], ids[0]]).is_none());
        assert!(cache.get(&[(1, 999, 3, 4), ids[1]]).is_none());
        cache.insert(&ids, &slots);
        assert_eq!(cache.rows, 2);
        assert_eq!(cache.batches.len(), 1);
        cache.insert(&[(999, 0, 0, 0)], &[INVALID_OFFSET; 5]);
        cache.insert(&[(998, 0, 0, 0)], &[0; 4]);
        assert_eq!(cache.batches.len(), 1);
        for i in 0..ORDERED_SLOT_CACHE_MAX_BATCHES {
            cache.insert(&[(i as i64, 0, 0, 0)], &[0; 5]);
        }
        assert!(cache.get(&ids).is_none());
        assert_eq!(cache.batches.len(), ORDERED_SLOT_CACHE_MAX_BATCHES);
        let recycled_pointer = cache.batches.front().unwrap().0.as_ptr();
        cache.insert(&[(999, 999, 999, 999)], &[0; 5]);
        assert_eq!(cache.batches.back().unwrap().0.as_ptr(), recycled_pointer);
        assert_eq!(cache.rows, ORDERED_SLOT_CACHE_MAX_BATCHES);
        cache.clear();
        assert_eq!(cache.rows, 0);
        assert_eq!(cache.payload_bytes(), 0);
        let many_ids = vec![(7, 7, 7, 7); ORDERED_SLOT_CACHE_MAX_ROWS];
        cache.insert(&many_ids, &vec![0; many_ids.len() * 5]);
        assert_eq!(cache.rows, ORDERED_SLOT_CACHE_MAX_ROWS);
        assert_eq!(cache.payload_bytes(), 6_815_744);
        cache.insert(&ids, &slots);
        assert_eq!(cache.rows, 2);
        assert_eq!(cache.batches.len(), 1);
        let oversized = vec![(0, 0, 0, 0); ORDERED_SLOT_CACHE_MAX_ROWS + 1];
        cache.insert(&oversized, &[]);
        assert_eq!(cache.rows, 2);
    }

    #[test]
    fn ordered_slots_are_explicitly_opt_in() {
        for value in [None, Some(""), Some("default"), Some("0")] {
            assert!(!ordered_slot_cache_enabled(value).unwrap());
        }
        assert!(ordered_slot_cache_enabled(Some("1")).unwrap());
        assert!(ordered_slot_cache_enabled(Some("true")).is_err());
    }

    fn fixture_model(relative: &str) -> NativeRnn {
        let model_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("crate lives under rust/rwkv-srs-cpu")
            .join("tests/fixtures/models")
            .join(relative);
        NativeRnn::from_checkpoint(model_path).unwrap()
    }

    const ALL_PRECISIONS: [GpuPrecision; 14] = [
        GpuPrecision::Mixed,
        GpuPrecision::StateF16FullF32,
        GpuPrecision::F16InputsFullF32,
        GpuPrecision::FullF16,
        GpuPrecision::FullF16Readout4,
        GpuPrecision::FullF16HeadCoop,
        GpuPrecision::FullF16Project16,
        GpuPrecision::FullF16FusedQuery,
        GpuPrecision::FullF16KvCoop,
        GpuPrecision::FullF16ThinCoop,
        GpuPrecision::FullF16ThinCoop8,
        GpuPrecision::FullF16WidePartials8,
        GpuPrecision::FullF16Serial,
        GpuPrecision::FullF16LegacyNorm,
    ];

    #[test]
    fn five_stream_models_keep_their_layer_table_and_shader_text() {
        for model in [
            "RWKV_trained_on_101_4999.safetensors",
            "rwkv-p-v2o/model/v2o-w1-9000.safetensors",
        ] {
            let rnn = fixture_model(model);
            let packed = PackedModel::from_weights(rnn.v1_weights()).unwrap();
            assert_eq!((packed.block_stream, packed.streams()), (None, 5));
            assert_eq!(packed.memory_update, MemoryUpdate::Rwkv7);
            // The table V1 and V2o have always uploaded: each stream's stack
            // in turn.
            let mut stacked = Vec::new();
            for (module_index, layers) in packed.layers.iter().enumerate() {
                let entity_stride = (layers.len() * STATE_LAYER_ELEMENTS) as u32;
                for (local_layer, layer) in layers.iter().copied().enumerate() {
                    stacked.push(layer.gpu_meta(
                        module_index as u32,
                        entity_stride,
                        local_layer as u32,
                    ));
                }
            }
            assert_eq!(stacked.len(), 16);
            assert_eq!(
                bytemuck::cast_slice::<GpuLayerMeta, u8>(&packed.layer_metadata()),
                bytemuck::cast_slice::<GpuLayerMeta, u8>(&stacked),
            );
            // And the text the five-stream generator writes, untouched.
            let layout = PredictionShaderLayout {
                feature_stride: packed.feature_stride,
                features_input: packed.features_input,
                features_norm: packed.features_norm,
                features_output: packed.features_output,
                prehead_norm: packed.prehead_norm,
                head_p: packed.head_p,
                p_linear: packed.p_linear,
            };
            for precision in ALL_PRECISIONS {
                for (rows, lanes, kernel) in [
                    (1usize, 64usize, PredictionKernel::SingleRow),
                    (2, 128, PredictionKernel::SharedRows2),
                ] {
                    assert_eq!(
                        packed
                            .shader_source(rows, lanes, precision, kernel)
                            .unwrap(),
                        layout
                            .shader_source(rows, lanes, precision, kernel)
                            .unwrap(),
                    );
                }
            }
        }
    }

    #[test]
    fn six_stream_shader_serves_every_prediction_kernel() {
        let rnn = fixture_model("rwkv-p-v3o/model/v3o-acd-sym-w1-9900.safetensors");
        let weights = rnn.v1_weights();
        let packed = PackedModel::from_weights(weights).unwrap();
        assert_eq!((packed.block_stream, packed.streams()), (Some(3), 6));
        assert_eq!(packed.memory_update, MemoryUpdate::SymmetricErase);
        // The layer table is the order of visits: a round over the streams
        // per layer, for as long as a stream has layers left.
        let table: Vec<(u32, u32)> = packed
            .layer_metadata()
            .iter()
            .map(|layer| (layer.module_index, layer.local_layer))
            .collect();
        let rounds: [&[u32]; 4] = [
            &[0, 1, 2, 3, 4, 5],
            &[0, 1, 2, 3, 4, 5],
            &[0, 1, 4, 5],
            &[1, 5],
        ];
        let visits: Vec<(u32, u32)> = rounds
            .iter()
            .enumerate()
            .flat_map(|(layer, streams)| streams.iter().map(move |&stream| (stream, layer as u32)))
            .collect();
        assert_eq!(table, visits);
        for layer in packed.layer_metadata() {
            let layers = packed.layers[layer.module_index as usize].len();
            assert_eq!(layer.entity_stride as usize, layers * STATE_LAYER_ELEMENTS);
        }

        let validate = |source: &str| {
            let module = wgpu::naga::front::wgsl::parse_str(source).unwrap();
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap();
        };
        for precision in ALL_PRECISIONS {
            for (lanes, rows) in [(64usize, 1usize), (64, 2), (64, 4), (128, 1)] {
                let source = packed
                    .shader_source(rows, lanes, precision, PredictionKernel::SingleRow)
                    .unwrap();
                assert!(!source.contains("/*__"));
                assert!(source.contains("    layers: array<LayerMeta, 18>,"));
                assert!(source.contains("var<storage, read> block_states: array<f16>;"));
                assert!(source.contains(&format!(
                    "var<private> stream_v0: array<Math, {}>;",
                    6 * 128 / lanes
                )));
                assert!(source.contains("let slot5 = query_slots[row * 6u + 5u];"));
                for five_stream_text in [
                    "row * 5u",
                    "V0_OFFSET + channel]",
                    "clear_v0(lane);",
                    ">= 16u) { break; }",
                ] {
                    assert!(!source.contains(five_stream_text), "{five_stream_text}");
                }
                // The symmetric erase replaced RWKV-7's key step.
                assert_eq!(source.matches("let erase_root = sqrt(").count(), 1);
                assert!(!source.contains("let a = tmp1[a_index];"));
                validate(&source);
            }
            let shared = packed
                .shader_source(2, 128, precision, PredictionKernel::SharedRows2)
                .unwrap();
            assert!(!shared.contains("/*__"));
            assert!(shared.contains("var<private> stream_v0: array<Math, 12>;"));
            assert!(shared.contains("let row1_slot5 = query_slots[row1 * 6u + 5u];"));
            for five_stream_text in [
                "row * 5u",
                "row0 * 5u",
                "row1 * 5u",
                "V0_OFFSET + channel]",
                ">= 16u) { break; }",
            ] {
                assert!(!shared.contains(five_stream_text), "{five_stream_text}");
            }
            // The symmetric erase replaced RWKV-7's key step in both kernels.
            assert_eq!(shared.matches("let erase_root = sqrt(").count(), 2);
            for rwkv7_text in [
                "let a = tmp1[a_index];",
                "deformed * tmp1[row_large_base + A_OFFSET + channel]",
            ] {
                assert!(!shared.contains(rwkv7_text), "{rwkv7_text}");
            }
            validate(&shared);
        }
    }

    #[test]
    fn row_keys_split_and_cache_with_their_blocks() {
        let ids = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12)];
        let blocks = [21, 22, 23];
        let keys = GpuRowKeys {
            ids: &ids,
            blocks: Some(&blocks),
        };
        assert_eq!((keys.len(), keys.is_empty(), keys.block(2)), (3, false, 23));
        let (left, right) = keys.split_at(1);
        assert_eq!((left.ids, left.blocks), (&ids[..1], Some(&blocks[..1])));
        assert_eq!((right.ids, right.blocks), (&ids[1..], Some(&blocks[1..])));
        let plain = GpuRowKeys::ids(&ids);
        assert_eq!((plain.blocks, plain.block(1)), (None, 0));
        let (left, right) = plain.split_at(2);
        assert_eq!((left.len(), right.len()), (2, 1));
        assert!(left.blocks.is_none() && right.blocks.is_none());

        // An ordered batch is the same batch only with the same blocks.
        let mut cache = OrderedSlotCache::default();
        let slots: Vec<u32> = (0..18).collect();
        cache.insert_keys(keys, &slots, 6);
        assert_eq!(cache.get_keys(keys), Some(slots.as_slice()));
        let other_blocks = [21, 22, 99];
        assert!(cache
            .get_keys(GpuRowKeys {
                ids: &ids,
                blocks: Some(&other_blocks),
            })
            .is_none());
        assert!(cache.get_keys(plain).is_none());
        // Five slots per row are not a six-stream batch.
        cache.insert_keys(
            GpuRowKeys {
                ids: &ids,
                blocks: Some(&other_blocks),
            },
            &slots[..15],
            6,
        );
        assert_eq!(cache.batches.len(), 1);
        assert_eq!(
            cache.payload_bytes(),
            3 * std::mem::size_of::<ReviewIds>() + 18 * 4 + 3 * 8
        );
        // A batch without blocks reuses storage of the same shape only.
        cache.insert_keys(plain, &slots[..15], 5);
        assert_eq!(cache.batches.len(), 2);
        assert_eq!(cache.get_keys(plain), Some(&slots[..15]));
    }

    #[test]
    fn cooperative_kv_uses_disjoint_scale_and_readout_scratch() {
        let source = include_str!("gpu_predict_half_kv.wgsl");
        // K/V scales occupy AUX[0..8]; head readouts use AUX[8..12].
        // This separation makes the final workgroup barrier sufficient even
        // when the 128-lane workgroup spans several hardware subgroups.
        assert!(384 + 3 * 4 <= EXTRA_VALUES_PER_ROW);
        assert_eq!(source.matches("workgroupBarrier();").count(), 1);
        assert!(source.contains("AUX_OFFSET + 2u * HEADS + head] = key_readout;"));
        assert!(!source.contains("AUX_OFFSET + head] ="));
        assert!(!source.contains("AUX_OFFSET + HEADS + head] ="));
        // The read-out sums halves; the two norms sum FP32 squares.
        assert_eq!(source.matches("half_head_sum32(").count(), 1);
        assert_eq!(source.matches("half_head_statistic_sum32(").count(), 2);
    }

    #[test]
    fn cooperative_head_groups_require_complete_32_channel_heads() {
        for (minimum, maximum) in [(32, 32), (32, 64), (64, 128), (128, 128)] {
            assert!(cooperative_heads_supported(true, minimum, maximum));
            assert!(!cooperative_heads_supported(false, minimum, maximum));
        }
        for (minimum, maximum) in [(0, 0), (16, 32), (32, 256), (64, 32), (48, 64)] {
            assert!(!cooperative_heads_supported(true, minimum, maximum));
        }
    }

    #[test]
    fn unrolled_projection_preserves_each_accumulator_update_order() {
        use sha2::{Digest, Sha256};
        let source = unrolled_shared_projection(
            "values",
            "base0",
            "base1",
            ["sum0", "sum01", "sum02", "sum03"],
            ["sum1", "sum11", "sum12", "sum13"],
        );
        assert_eq!(source.matches("input_index += 4u;").count(), 4);
        assert_eq!(
            format!("{:x}", Sha256::digest(source.as_bytes())),
            "f503ca911bc40fadec338f00cd5c8a952a08030fcb15106313607aac23562a3a"
        );
        for (base, sums) in [
            ("base0", ["sum0", "sum01", "sum02", "sum03"]),
            ("base1", ["sum1", "sum11", "sum12", "sum13"]),
        ] {
            for (coordinate, sum) in sums.into_iter().enumerate() {
                let update = format!("{sum} += matrix_product(values[{base} + input_index + {coordinate}u], weight{coordinate});");
                assert_eq!(source.matches(&update).count(), 4);
            }
        }
    }

    #[test]
    fn eight_partial_projection_covers_main_loop_and_short_tails() {
        let source = unrolled_shared_projection(
            "v",
            "b0",
            "b1",
            ["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"],
            ["b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7"],
        );
        assert_eq!(source.matches("input_index += 4u;").count(), 10);
        assert!(source.contains("if (input_index + 8u > input_dim)"));
        assert!(source.contains("if (input_index + 32u > input_dim)"));
        for prefix in ["a", "b"] {
            for partial in 0..8 {
                assert_eq!(
                    source
                        .matches(&format!("{prefix}{partial} += matrix_product"))
                        .count(),
                    5
                );
            }
        }
        for count in (4usize..=512).step_by(4) {
            let mut visited = vec![0; count];
            let mut index = 0;
            let mut visit = |start: usize, width: usize| {
                for coordinate in 0..width {
                    visited[start + coordinate] += 1;
                }
            };
            while index + 32 <= count {
                visit(index, 32);
                index += 32;
            }
            while index + 8 <= count {
                visit(index, 8);
                index += 8;
            }
            if index < count {
                visit(index, 4);
                index += 4;
            }
            assert_eq!(index, count);
            assert!(visited.into_iter().all(|n| n == 1));
        }
    }

    #[test]
    fn experimental_prediction_math_is_independent_of_state_storage() {
        use crate::state_precision::StatePrecision;
        for storage in [StatePrecision::Fp32, StatePrecision::Fp16] {
            assert_eq!(
                GpuPrecision::prediction_math(GpuPrecision::Mixed, storage, Some("f16")).unwrap(),
                GpuPrecision::FullF16,
            );
            assert_eq!(
                GpuPrecision::prediction_math(GpuPrecision::Mixed, storage, Some("f16-readout4"))
                    .unwrap(),
                GpuPrecision::FullF16Readout4,
            );
            assert_eq!(
                GpuPrecision::prediction_math(GpuPrecision::Mixed, storage, Some("f16-head-coop"))
                    .unwrap(),
                GpuPrecision::FullF16HeadCoop,
            );
            assert_eq!(
                GpuPrecision::prediction_math(GpuPrecision::Mixed, storage, Some("f16-project16"))
                    .unwrap(),
                GpuPrecision::FullF16Project16,
            );
            assert_eq!(
                GpuPrecision::prediction_math(
                    GpuPrecision::Mixed,
                    storage,
                    Some("f16-fused-query")
                )
                .unwrap(),
                GpuPrecision::FullF16FusedQuery,
            );
            assert_eq!(
                GpuPrecision::prediction_math(GpuPrecision::Mixed, storage, Some("f16-kv-coop"))
                    .unwrap(),
                GpuPrecision::FullF16KvCoop,
            );
            assert_eq!(
                GpuPrecision::prediction_math(GpuPrecision::Mixed, storage, Some("f16-thin-coop"))
                    .unwrap(),
                GpuPrecision::FullF16ThinCoop,
            );
            assert_eq!(
                GpuPrecision::prediction_math(GpuPrecision::Mixed, storage, Some("f16-serial"))
                    .unwrap(),
                GpuPrecision::FullF16Serial,
            );
            assert_eq!(
                GpuPrecision::prediction_math(
                    GpuPrecision::Mixed,
                    storage,
                    Some("f16-legacy-norm")
                )
                .unwrap(),
                GpuPrecision::FullF16LegacyNorm,
            );
            assert_eq!(
                GpuPrecision::prediction_math(GpuPrecision::Mixed, storage, Some("f32")).unwrap(),
                GpuPrecision::StateF16FullF32,
            );
            assert_eq!(
                GpuPrecision::prediction_math(GpuPrecision::Mixed, storage, Some("f32-f16-inputs"))
                    .unwrap(),
                GpuPrecision::F16InputsFullF32,
            );
            assert!(
                GpuPrecision::prediction_math(GpuPrecision::Mixed, storage, Some("typo")).is_err()
            );
        }
        assert_eq!(
            GpuPrecision::prediction_math(GpuPrecision::Mixed, StatePrecision::Fp32, None).unwrap(),
            GpuPrecision::Mixed
        );
        assert_eq!(
            GpuPrecision::prediction_math(GpuPrecision::Mixed, StatePrecision::Fp16, None).unwrap(),
            GpuPrecision::StateF16FullF32
        );
    }

    #[test]
    fn cooperative_thin_projection_preserves_packing_and_single_row_shaders() {
        use sha2::{Digest, Sha256};
        let helper = cooperative_thin_projection("test", "values", "base0", "base1", 4);
        assert_eq!(
            format!("{:x}", Sha256::digest(helper.as_bytes())),
            "dbd092ab102c8550c5ad11fca14953a36d906ab379d0a9f29f41d4b2794aa0ca"
        );
        assert!(!helper.contains("/*__"));
        assert!(helper.contains("let output_index = half_head_lane / 4u;"));
        assert!(helper.contains("var input_index = partial;"));
        assert!(helper.contains("input_index += 4u;"));
        assert_eq!(helper.matches("input_index += 4u;").count(), 5);
        assert!(helper.contains("input_index - partial + 16u > input_dim"));
        assert_eq!(helper.matches("workgroupBarrier();").count(), 1);
        assert_eq!(helper.matches("subgroupShuffleXor").count(), 4);
        for input_dim in [4usize, 8, 16, 92, 128, 192, 256, 512] {
            for output_dim in [1usize, 4, 8, 16, 32] {
                for output in 0..output_dim {
                    for partial in 0..4 {
                        for input in (partial..input_dim).step_by(4) {
                            let expected = (input / 4) * output_dim * 4 + output * 4 + input % 4;
                            let cooperative = (input - partial) * output_dim + output * 4 + partial;
                            assert_eq!(cooperative, expected);
                        }
                    }
                }
            }
        }
        let model_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("tests/fixtures/models/RWKV_trained_on_101_4999.safetensors");
        let rnn = NativeRnn::from_checkpoint(model_path).unwrap();
        let packed = PackedModel::from_weights(rnn.v1_weights()).unwrap();
        for (lanes, rows) in [(64, 1), (64, 2), (64, 4), (128, 1)] {
            assert_eq!(
                packed
                    .shader_source(
                        rows,
                        lanes,
                        GpuPrecision::FullF16ThinCoop,
                        PredictionKernel::SingleRow
                    )
                    .unwrap(),
                packed
                    .shader_source(
                        rows,
                        lanes,
                        GpuPrecision::FullF16KvCoop,
                        PredictionKernel::SingleRow
                    )
                    .unwrap(),
            );
        }
        let shared = packed
            .shader_source(
                2,
                128,
                GpuPrecision::FullF16ThinCoop,
                PredictionKernel::SharedRows2,
            )
            .unwrap();
        assert_eq!(
            shared
                .matches("output_dim <= 32u && input_dim % 4u == 0u")
                .count(),
            9
        );
        assert_eq!(shared.matches("fn half_thin_linear_").count(), 9);
        assert_eq!(
            half_shared_rows_min_rows(GpuPrecision::FullF16ThinCoop, Some("1")).unwrap(),
            HALF_SHARED_ROWS_MIN_ROWS
        );
        assert_eq!(
            half_shared_rows_min_rows(GpuPrecision::FullF16ThinCoop, None).unwrap(),
            SHARED_ROWS_MIN_ROWS
        );
    }

    #[test]
    fn eight_partial_thin_projection_visits_each_packed_weight_once() {
        use crate::state_precision::StatePrecision;
        let helper = cooperative_thin_projection("test", "values", "base0", "base1", 8);
        assert!(!helper.contains("/*__"));
        assert!(helper.contains("half_head_lane / 8u"));
        assert!(helper.contains("input_index - partial + 32u > input_dim"));
        assert_eq!(helper.matches("input_index += 8u;").count(), 5);
        assert_eq!(helper.matches("subgroupShuffleXor").count(), 6);
        assert_eq!(helper.matches("workgroupBarrier();").count(), 1);
        assert_eq!(
            GpuPrecision::prediction_math(
                GpuPrecision::Mixed,
                StatePrecision::Fp32,
                Some("f16-thin-coop8")
            )
            .unwrap(),
            GpuPrecision::FullF16ThinCoop8
        );
        assert_eq!(
            half_shared_rows_min_rows(GpuPrecision::FullF16ThinCoop8, Some("1")).unwrap(),
            HALF_SHARED_ROWS_MIN_ROWS
        );
        for input_dim in [8usize, 16, 128, 192, 256, 512] {
            for output_dim in [1usize, 4, 8, 16] {
                for output in 0..output_dim {
                    let mut visited = vec![false; input_dim];
                    for partial in 0..8 {
                        for (step, input) in (partial..input_dim).step_by(8).enumerate() {
                            assert!(!visited[input]);
                            visited[input] = true;
                            let packed = (input / 4) * 4 * output_dim + output * 4 + input % 4;
                            let block_start = (partial / 4) * 4 + step * 8;
                            assert_eq!(packed, block_start * output_dim + output * 4 + partial % 4);
                        }
                    }
                    assert!(visited.into_iter().all(|value| value));
                }
            }
        }
    }

    #[test]
    fn half_normalization_scales_before_squaring_to_avoid_sum_overflow() {
        // Alternating +/-200 activations have a representable variance of
        // 40000, but the ordinary 128-element sum of squares overflows f16.
        let half = |value| f16::from_f32(value).to_f32();
        let mut unscaled = 0.0;
        let mut scaled = 0.0;
        let factor = half(1.0 / 128.0_f32.sqrt());
        for index in 0..128 {
            let centered = if index % 2 == 0 { 200.0 } else { -200.0 };
            unscaled = half(unscaled + half(centered * centered));
            let value = half(centered * factor);
            scaled = half(scaled + half(value * value));
        }
        assert!(unscaled.is_infinite());
        assert!(scaled.is_finite());
        assert!((scaled - 40000.0_f32).abs() / 40000.0 < 0.02);
        for source in [
            include_str!("gpu_predict.wgsl"),
            include_str!("gpu_predict_shared_rows.wgsl"),
        ] {
            assert!(source.contains("let scaled = centered * inverseSqrt(Math(count));"));
            assert!(source.contains("if (FULL_F16_MATH)"));
        }
        let factor = half(1.0 / 32.0_f32.sqrt());
        let mut scaled = 0.0;
        let mut unscaled = 0.0;
        for index in 0..32 {
            let centered = if index % 2 == 0 { 200.0 } else { -200.0 };
            unscaled = half(unscaled + half(centered * centered));
            let value = half(centered * factor);
            scaled = half(scaled + half(value * value));
        }
        assert!(unscaled.is_infinite());
        assert!(scaled.is_finite());
        assert!((scaled - 40000.0).abs() / 40000.0 < 0.02);
        assert!(include_str!("gpu_predict_shared_rows.wgsl")
            .contains("let scaled = centered * inverseSqrt(Math(HEAD_SIZE));"));
    }

    #[test]
    fn a_reordered_half_square_overflows_where_fp32_statistics_cannot() {
        // The template's guard, (c K) (c K) with K = 1/sqrt(count), holds only
        // in that order. The same product as (c c) (K K) is infinite in half
        // arithmetic once |c| reaches 256, although the variance fits.
        let half = |value: f32| f16::from_f32(value).to_f32();
        let factor = half(1.0 / 128.0_f32.sqrt());
        let centered = 300.0_f32;
        let guarded = half(half(centered * factor) * half(centered * factor));
        let reordered = half(half(centered * centered) * half(factor * factor));
        assert!(guarded.is_finite());
        assert!(reordered.is_infinite());
        // An infinite variance makes the reciprocal deviation zero: the
        // normalization returns its bias for every channel.
        assert_eq!(1.0 / reordered.sqrt(), 0.0);
        // No half is larger than 65504, so no order of FP32 squares and sums
        // of a kernel's 512 values at most comes near FP32's range.
        let largest = f16::MAX.to_f32();
        assert_eq!(largest, 65504.0);
        assert!((largest * largest * 512.0).is_finite());
        assert!(largest * largest * 512.0 < f32::MAX / 1.0e20);
    }

    #[test]
    fn half_math_self_check_samples_rows_evenly_and_counts_disagreement() {
        assert_eq!(half_math_check_rows(1), [0]);
        assert_eq!(half_math_check_rows(3), [0, 1, 2]);
        assert_eq!(half_math_check_rows(8), [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(
            half_math_check_rows(8_192),
            [0, 1_024, 2_048, 3_072, 4_096, 5_120, 6_144, 7_168]
        );
        for rows in [1usize, 2, 7, 9, 100, 3_238, 131_072] {
            let sample = half_math_check_rows(rows);
            assert_eq!(sample.len(), rows.min(HALF_MATH_CHECK_ROWS));
            assert!(sample.windows(2).all(|pair| pair[0] < pair[1]));
            assert!(sample.iter().all(|&row| row < rows));
        }
        // Half and CPU results a thousandth apart agree.
        assert_eq!(half_math_disagreement(&[0.931, 0.5], &[0.930, 0.5]).1, 0);
        // The reported failure: 0.794 where the model says 0.95.
        let (largest, disagreeing) =
            half_math_disagreement(&[0.7941, 0.7941, 0.96], &[0.95, 0.80, 0.96]);
        assert_eq!(disagreeing, 1);
        assert!((largest - 0.1559).abs() < 1e-9);
        assert_eq!(half_math_disagreement(&[f64::NAN], &[0.9]).1, 1);
        assert_eq!(half_math_disagreement(&[0.9], &[0.9, 0.9]).1, 1);
        assert!(require_gpu_agreement(&[0.9], &[0.9001]).is_ok());
        assert!(require_gpu_agreement(&[0.7941], &[0.95]).is_err());
    }

    #[test]
    fn half_kernels_take_normalization_statistics_in_fp32() {
        let validate = |source: &str| {
            let module = wgpu::naga::front::wgsl::parse_str(source).unwrap();
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap();
        };
        assert!(include_str!("gpu_predict.wgsl").contains(&format!(
            "const REDUCTION_LANES: u32 = {NORM_REDUCTION_LANES}u;"
        )));
        // The partials fit the storage the predictor accounts for a row: the
        // accounting charges four bytes for every scratch value, and a half
        // kernel's take two.
        let half_scratch_bytes = (2 * CHANNELS + 2 * 512 + EXTRA_VALUES_PER_ROW) * 2;
        assert!(half_scratch_bytes + NORM_REDUCTION_LANES * 4 <= WORKGROUP_BYTES_PER_ROW);

        // What only the template's half statistics contain.
        let half_statistics = [
            "let scaled = centered * inverseSqrt(Math(count));",
            "let scaled = centered * inverseSqrt(Math(HEAD_SIZE));",
            "scaled * scaled",
            "k_sum += k * k;",
            "v_sum += v * v;",
            "half_head_sum32(k * k)",
            "half_head_sum32(scaled * scaled)",
        ];
        for model in [
            "RWKV_trained_on_101_4999.safetensors",
            "rwkv-p-v2o-e15/model/v2o-w1-9000e15.safetensors",
            "rwkv-p-v3o/model/v3o-acd-sym-w1-9900.safetensors",
        ] {
            let rnn = fixture_model(model);
            let packed = PackedModel::from_weights(rnn.v1_weights()).unwrap();
            for precision in ALL_PRECISIONS {
                let mut sources = Vec::new();
                for (lanes, rows) in [(64usize, 1usize), (64, 2), (64, 4), (128, 1)] {
                    let source = packed
                        .shader_source(rows, lanes, precision, PredictionKernel::SingleRow)
                        .unwrap();
                    sources.push((rows, false, source));
                }
                let shared = packed
                    .shader_source(2, 128, precision, PredictionKernel::SharedRows2)
                    .unwrap();
                sources.push((2, true, shared));
                for (rows, shared_rows, source) in sources {
                    validate(&source);
                    let partials = format!(
                        "var<workgroup> half_norm_partials: array<f32, {}>;",
                        rows * NORM_REDUCTION_LANES
                    );
                    assert_eq!(
                        source.contains(&partials),
                        precision.fp32_statistics(),
                        "{model} {}",
                        precision.name()
                    );
                    assert_eq!(
                        source.contains("half_norm_partials"),
                        precision.fp32_statistics()
                    );
                    // Every kernel entry reports a row whose final statistics
                    // are not finite: the one-row entry, and the two-row one.
                    assert_eq!(
                        source.matches("] = HALF_NORM_FAULT;").count(),
                        if precision.fp32_statistics() {
                            1 + usize::from(shared_rows)
                        } else {
                            0
                        }
                    );
                    if precision.fp32_statistics() {
                        for text in half_statistics {
                            assert!(
                                !source.contains(text),
                                "{model} {} keeps {text:?}",
                                precision.name()
                            );
                        }
                        assert_eq!(source.matches("fn layer_norm(").count(), 1);
                        assert_eq!(source.matches("half_kv_norms(").count(), {
                            // Its definition, the one-row kernel's call and
                            // the two-row kernel's, unless the cooperative
                            // normalization replaced that one.
                            2 + usize::from(shared_rows && !precision.cooperative_kv())
                        });
                        assert_eq!(
                            source.matches("half_group_statistics(").count(),
                            2 + usize::from(shared_rows)
                        );
                        assert_eq!(
                            source.matches("fn shared_layer_norm(").count(),
                            usize::from(shared_rows)
                        );
                    } else {
                        // FP32 arithmetic and the legacy control keep the
                        // template's normalization, text for text.
                        let template = include_str!("gpu_predict.wgsl");
                        let begin = template.find("fn layer_norm(").unwrap();
                        let end = template.find("\nfn lerp_part(").unwrap();
                        assert!(source.contains(&template[begin..end]));
                        assert!(source.contains("            k_sum += k * k;\n"));
                    }
                }
            }
        }
    }

    #[test]
    fn experimental_half_math_rejects_invalid_results_without_changing_default_policy() {
        for precision in [
            GpuPrecision::FullF16,
            GpuPrecision::FullF16Readout4,
            GpuPrecision::FullF16HeadCoop,
            GpuPrecision::FullF16Project16,
            GpuPrecision::FullF16FusedQuery,
            GpuPrecision::FullF16KvCoop,
            GpuPrecision::FullF16ThinCoop,
            GpuPrecision::FullF16ThinCoop8,
            GpuPrecision::FullF16WidePartials8,
            GpuPrecision::FullF16Serial,
            GpuPrecision::FullF16LegacyNorm,
        ] {
            precision.validate_probabilities(&[0.0, 0.5, 1.0]).unwrap();
            for value in [f32::NAN, f32::INFINITY, -0.001, 1.001] {
                let error = precision.validate_probabilities(&[0.5, value]).unwrap_err();
                assert!(error.to_string().contains("row 1"));
                assert!(error.to_string().contains(GPU_PREDICTION_MATH_ENV_VAR));
            }
        }
        GpuPrecision::StateF16FullF32
            .validate_probabilities(&[f32::NAN])
            .unwrap();
    }

    #[test]
    fn row_tile_selection_respects_each_compute_limit() {
        assert_eq!(choose_max_rows_per_group(1024, 1024, 65_536, 128), Some(4));
        assert_eq!(choose_max_rows_per_group(256, 256, 65_536, 128), Some(2));
        assert_eq!(choose_max_rows_per_group(1024, 128, 65_536, 128), Some(1));
        assert_eq!(choose_max_rows_per_group(128, 128, 32_768, 128), Some(1));
        assert_eq!(choose_max_rows_per_group(64, 64, 32_768, 128), None);
    }

    #[test]
    fn shared_rows_fit_webgpu_minimum_workgroup_limits() {
        assert!(shared_rows_supported(128, 128, 16_384));
        assert!(!shared_rows_supported(127, 128, 16_384));
        assert!(!shared_rows_supported(128, 127, 16_384));
        assert!(!shared_rows_supported(
            128,
            128,
            2 * WORKGROUP_BYTES_PER_ROW - 1,
        ));
    }

    #[test]
    fn prediction_shape_falls_back_to_a_compiled_row_tile() {
        let limited = [(64usize, 2usize), (64, 1), (128, 1)];
        assert_eq!(
            select_prediction_shape(&limited, 64, None, 256),
            Some((64, 2))
        );
        assert_eq!(
            select_prediction_shape(&limited, 64, None, 257),
            Some((64, 2))
        );

        let minimum = [(64usize, 1usize)];
        assert_eq!(
            select_prediction_shape(&minimum, 64, None, 128),
            Some((64, 1))
        );
        assert_eq!(
            select_prediction_shape(&minimum, 64, None, 8_192),
            Some((64, 1))
        );
    }

    #[test]
    fn shared_rows_default_preserves_the_single_row_kernel_for_small_calls() {
        assert_eq!(
            select_prediction_kernel(
                PredictionKernel::SharedRows2,
                None,
                false,
                1_024,
                SHARED_ROWS_MIN_ROWS
            ),
            PredictionKernel::SingleRow,
        );
        assert_eq!(
            select_prediction_kernel(
                PredictionKernel::SharedRows2,
                None,
                false,
                2_048,
                SHARED_ROWS_MIN_ROWS
            ),
            PredictionKernel::SharedRows2,
        );
        assert_eq!(
            select_prediction_kernel(
                PredictionKernel::SharedRows2,
                None,
                true,
                8_192,
                SHARED_ROWS_MIN_ROWS
            ),
            PredictionKernel::SingleRow,
        );
        assert_eq!(
            select_prediction_kernel(
                PredictionKernel::SharedRows2,
                Some(PredictionKernel::SharedRows2),
                true,
                1,
                SHARED_ROWS_MIN_ROWS,
            ),
            PredictionKernel::SharedRows2,
        );
    }

    #[test]
    fn half_small_batch_crossover_is_opt_in_and_preserves_other_selectors() {
        for value in [None, Some(""), Some("default"), Some("0")] {
            assert_eq!(
                half_shared_rows_min_rows(GpuPrecision::FullF16KvCoop, value).unwrap(),
                SHARED_ROWS_MIN_ROWS
            );
        }
        assert_eq!(
            half_shared_rows_min_rows(GpuPrecision::FullF16KvCoop, Some("1")).unwrap(),
            HALF_SHARED_ROWS_MIN_ROWS
        );
        assert!(half_shared_rows_min_rows(GpuPrecision::FullF16KvCoop, Some("true")).is_err());
        for precision in [
            GpuPrecision::Mixed,
            GpuPrecision::StateF16FullF32,
            GpuPrecision::FullF16,
            GpuPrecision::FullF16Project16,
        ] {
            assert_eq!(
                half_shared_rows_min_rows(precision, Some("1")).unwrap(),
                SHARED_ROWS_MIN_ROWS
            );
        }
        for rows in [1, 17, 255, 256, 257, 1_024, 2_048, 8_192] {
            let expected = if rows < HALF_SHARED_ROWS_MIN_ROWS {
                PredictionKernel::SingleRow
            } else {
                PredictionKernel::SharedRows2
            };
            assert_eq!(
                select_prediction_kernel(
                    PredictionKernel::SharedRows2,
                    None,
                    false,
                    rows,
                    HALF_SHARED_ROWS_MIN_ROWS
                ),
                expected
            );
            // Do not opt another vendor into the qualified two-row kernel.
            assert_eq!(
                select_prediction_kernel(
                    PredictionKernel::SingleRow,
                    None,
                    false,
                    rows,
                    HALF_SHARED_ROWS_MIN_ROWS
                ),
                PredictionKernel::SingleRow
            );
            assert_eq!(
                select_prediction_kernel(
                    PredictionKernel::SharedRows2,
                    None,
                    true,
                    rows,
                    HALF_SHARED_ROWS_MIN_ROWS
                ),
                PredictionKernel::SingleRow
            );
            assert_eq!(
                select_prediction_kernel(
                    PredictionKernel::SharedRows2,
                    Some(PredictionKernel::SingleRow),
                    false,
                    rows,
                    HALF_SHARED_ROWS_MIN_ROWS
                ),
                PredictionKernel::SingleRow
            );
        }
    }

    #[test]
    fn explicitly_forced_prediction_tile_must_exist() {
        let shapes = [(64usize, 2usize), (64, 1)];
        assert_eq!(
            select_prediction_shape(&shapes, 64, Some(2), 64),
            Some((64, 2))
        );
        assert_eq!(select_prediction_shape(&shapes, 64, Some(4), 64), None);
        assert_eq!(select_prediction_shape(&shapes, 128, None, 64), None);
    }

    /// Diagnostic, not a check: writes the finished prediction shader text of
    /// a model, for reading or for translating with another compiler.
    /// `RWKV_SRS_DUMP_SHADERS=<directory>` names the output directory and
    /// `RWKV_SRS_DUMP_MODEL=<safetensors>` another model than V1's fixture.
    #[test]
    #[ignore = "writes files; run with RWKV_SRS_DUMP_SHADERS=<directory>"]
    fn dump_prediction_shader_sources() {
        let Ok(directory) = std::env::var("RWKV_SRS_DUMP_SHADERS") else {
            return;
        };
        let directory = Path::new(&directory);
        std::fs::create_dir_all(directory).unwrap();
        let model_path = std::env::var("RWKV_SRS_DUMP_MODEL").map_or_else(
            |_| {
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .parent()
                    .and_then(Path::parent)
                    .expect("crate lives under rust/rwkv-srs-cpu")
                    .join("tests/fixtures/models/RWKV_trained_on_101_4999.safetensors")
            },
            std::path::PathBuf::from,
        );
        let rnn = NativeRnn::from_checkpoint(model_path).unwrap();
        let packed = PackedModel::from_weights(rnn.v1_weights()).unwrap();
        for precision in [
            GpuPrecision::StateF16FullF32,
            GpuPrecision::FullF16Readout4,
            GpuPrecision::FullF16WidePartials8,
        ] {
            for (lanes, rows) in [(64usize, 1usize), (128, 1)] {
                let source = packed
                    .shader_source(rows, lanes, precision, PredictionKernel::SingleRow)
                    .unwrap();
                let name = format!("single-row-{lanes}x{rows}-{}.wgsl", precision.name());
                std::fs::write(directory.join(name), source).unwrap();
            }
            let source = packed
                .shader_source(2, 128, precision, PredictionKernel::SharedRows2)
                .unwrap();
            let name = format!("shared-rows-2-{}.wgsl", precision.name());
            std::fs::write(directory.join(name), source).unwrap();
        }
    }
}
