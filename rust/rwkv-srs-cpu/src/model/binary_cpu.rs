//! Exact native CPU executor for the binary-model learned model.
//!
//! This is deliberately independent from the process-global V1 CPU profile.
//! Kernel choice is made for each binary-model call from hardware support and the two
//! public SIMD environment controls.  The readable Candle implementation in
//! `binary_model` remains the arithmetic Oracle; this module keeps row order and
//! state transitions identical while batching the dense projections and using
//! runtime-selected AVX2/FMA or Pulp SIMD dot products. Prediction schedules
//! complete bounded forwards across Rayon like V1 Fast; mutating execution
//! retains inner-row parallelism because causal rows cannot run independently.

use std::cell::Cell;

use candle_core::{bail, Device, Result, Tensor};
use rayon::prelude::*;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::linear::{
    linear_project_four_rows_same_x_avx2_fma, linear_project_two_rows_same_x_avx2_fma,
};
use super::state::NativeRnnModuleState;
use crate::binary_model::{
    BinaryModuleState, BINARY_CHANNELS, BINARY_HEADS, BINARY_HEAD_SIZE, BINARY_STREAMS,
};
use crate::model_weights::{
    BinaryBackboneWeights, LayerNormWeights, LinearWeights, Rwkv7RnnChannelMixerWeights,
    Rwkv7RnnTimeMixerWeights,
};
use crate::ops::{f32_tensor_data, F32TensorData};
use crate::portable_simd::{
    custom_avx2_fma_available, pulp_linear_dot, pulp_linear_project_batch, pulp_simd_available,
    CpuSimdKernel,
};

mod half_state;
mod interleaved;
use half_state::{HalfReadout, WkvData, WkvSlice};
pub(crate) use interleaved::{
    evaluate_interleaved_binary_cpu, evaluate_interleaved_replay_cpu, InterleavedReplayInput,
};

/// Query lanes used for answer feedback are processing, not observational
/// predictions. Keep that distinction explicit when selecting prediction-only
/// kernels, rather than inferring it from an individual row's commit flag.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BinaryCpuPurpose {
    Observation,
    Processing,
}

#[cfg(target_arch = "x86")]
use std::arch::x86 as x86_arch;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64 as x86_arch;

const LAYER_NORM_EPS: f32 = 1e-5;
const GROUP_NORM_EPS: f32 = 64e-5;
const L2_NORM_MIN: f32 = 1e-12;
const PARALLEL_LINEAR_MIN_ROWS: usize = 64;

thread_local! {
    /// binary-model Fast normally parallelizes the rows inside one large projection.
    /// The prediction-only executor can instead schedule independent bounded
    /// batches across Rayon, matching V1's retained Fast architecture.  Its
    /// workers disable nested row parallelism so every dense projection stays
    /// local to one worker rather than introducing a Rayon barrier at every
    /// layer boundary.
    static ROW_PARALLELISM_ENABLED: Cell<bool> = const { Cell::new(true) };
}

struct RowParallelismGuard(bool);

impl Drop for RowParallelismGuard {
    fn drop(&mut self) {
        ROW_PARALLELISM_ENABLED.set(self.0);
    }
}

/// Transaction-local flat recurrent state used by the binary-model Fast wavefront.
///
/// The public runtime continues to own Candle tensors so checkpoints and the
/// readable Oracle retain one canonical representation. Fast processing
/// converts each touched identity once, advances it for the complete batch in
/// native `f32` buffers, and materializes successor tensors only at commit.
#[derive(Debug, Clone)]
pub(crate) struct BinaryCpuModuleState {
    time_shift_by_layer: Vec<Vec<f32>>,
    wkv_by_layer: Vec<Vec<f32>>,
    channel_shift_by_layer: Vec<Vec<f32>>,
}

#[derive(Clone, Copy)]
enum BinaryCpuModuleStateRef<'a> {
    Typed(&'a BinaryModuleState),
    Flat(&'a BinaryCpuModuleState),
}

enum BinaryCpuStateData<'a> {
    Native(F32TensorData<'a>),
    Flat(&'a [f32]),
}

impl BinaryCpuStateData<'_> {
    fn as_slice(&self) -> Result<&[f32]> {
        match self {
            Self::Native(data) => data.as_slice(),
            Self::Flat(values) => Ok(values),
        }
    }
}

/// Select binary-model's exact Fast kernel without initializing the V1 CPU-profile
/// OnceLock.  This lets binary-model Oracle/Fast runtimes coexist with a V1 runtime in
/// the same interpreter and leaves the established V1 hot path untouched.
pub(crate) fn selected_binary_cpu_kernel() -> CpuSimdKernel {
    if env_flag("RWKV_SRS_DISABLE_SIMD") {
        return CpuSimdKernel::Scalar;
    }
    match std::env::var("RWKV_SRS_SIMD_BACKEND")
        .ok()
        .as_deref()
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("avx2") => {
            if custom_avx2_fma_available() {
                custom_avx2_kernel()
            } else {
                CpuSimdKernel::Scalar
            }
        }
        Some("pulp") => {
            if pulp_simd_available() {
                CpuSimdKernel::Pulp
            } else {
                CpuSimdKernel::Scalar
            }
        }
        _ => {
            if custom_avx2_fma_available() {
                custom_avx2_kernel()
            } else if pulp_simd_available() {
                CpuSimdKernel::Pulp
            } else {
                CpuSimdKernel::Scalar
            }
        }
    }
}

pub(crate) fn binary_cpu_kernel_name(kernel: CpuSimdKernel) -> &'static str {
    match kernel {
        CpuSimdKernel::Scalar => "scalar",
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        CpuSimdKernel::Avx2Fma => "avx2_fma",
        CpuSimdKernel::Pulp => "pulp",
    }
}

pub(crate) fn with_binary_serial_row_kernels<T>(f: impl FnOnce() -> T) -> T {
    let _guard = RowParallelismGuard(ROW_PARALLELISM_ENABLED.replace(false));
    f()
}

#[inline]
fn row_parallelism_enabled(row_count: usize) -> bool {
    row_count >= PARALLEL_LINEAR_MIN_ROWS
        && rayon::current_num_threads() > 1
        && ROW_PARALLELISM_ENABLED.get()
}

#[inline]
fn custom_avx2_kernel() -> CpuSimdKernel {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        CpuSimdKernel::Avx2Fma
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        CpuSimdKernel::Scalar
    }
}

fn env_flag(name: &str) -> bool {
    matches!(
        std::env::var(name)
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

/// Keep retained optimizations enabled unless a benchmark or diagnostic
/// explicitly selects a conventional false spelling.
fn binary_default_enabled(name: &str) -> bool {
    !matches!(
        std::env::var(name)
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("0" | "false" | "no" | "off")
    )
}

fn project_binary_cpu_features(
    weights: &BinaryBackboneWeights,
    feature_values: &[f32],
    row_count: usize,
    kernel: CpuSimdKernel,
) -> Result<Vec<f32>> {
    let mut hidden = linear_batch(
        feature_values,
        row_count,
        &weights.features2card.input_linear,
        kernel,
    )?;
    silu_in_place(&mut hidden);
    hidden = layer_norm_batch(
        &hidden,
        row_count,
        &weights.features2card.norm,
        LAYER_NORM_EPS,
    )?;
    hidden = linear_batch(
        &hidden,
        row_count,
        &weights.features2card.output_linear,
        kernel,
    )?;
    silu_in_place(&mut hidden);
    Ok(hidden)
}

fn evaluate_binary_cpu_logits(
    weights: &BinaryBackboneWeights,
    hidden: &[f32],
    row_count: usize,
    kernel: CpuSimdKernel,
) -> Result<Vec<f32>> {
    if row_count == 0 {
        return Ok(Vec::new());
    }
    if hidden.len() != row_count * BINARY_CHANNELS {
        bail!("invalid binary-model Fast head input shape");
    }
    let head = layer_norm_batch(hidden, row_count, &weights.prehead_norm, LAYER_NORM_EPS)?;
    let mut head = linear_batch(&head, row_count, &weights.head_p, kernel)?;
    relu_in_place(&mut head);
    let logits = linear_batch(&head, row_count, &weights.pass_linear, kernel)?;
    if logits.len() != row_count {
        bail!(
            "binary-model Fast pass head expected one logit per row, got {} values for {row_count} rows",
            logits.len()
        );
    }
    Ok(logits)
}

struct NextModuleState {
    time_shift: Vec<Vec<f32>>,
    wkv: Vec<Vec<f32>>,
    channel_shift: Vec<Vec<f32>>,
}

impl NextModuleState {
    fn new(layers: usize) -> Self {
        Self {
            time_shift: Vec::with_capacity(layers),
            wkv: Vec::with_capacity(layers),
            channel_shift: Vec::with_capacity(layers),
        }
    }

    fn finish(self) -> BinaryCpuModuleState {
        BinaryCpuModuleState {
            time_shift_by_layer: self.time_shift,
            wkv_by_layer: self.wkv,
            channel_shift_by_layer: self.channel_shift,
        }
    }
}

impl<'a> BinaryCpuModuleStateRef<'a> {
    fn validate(self, layers: usize) -> Result<()> {
        match self {
            Self::Typed(state) => state.validate(layers),
            Self::Flat(state) => state.validate(layers),
        }
    }

    fn time_shift(self, layer: usize, direct_half_shift: bool) -> Result<BinaryCpuStateData<'a>> {
        match self {
            Self::Typed(state) => Ok(BinaryCpuStateData::Native(half_state::shift_tensor_data(
                &state.time_shift_by_layer[layer],
                direct_half_shift,
            )?)),
            Self::Flat(state) => Ok(BinaryCpuStateData::Flat(
                state.time_shift_by_layer[layer].as_slice(),
            )),
        }
    }

    fn wkv(self, layer: usize, direct_half: bool) -> Result<WkvData<'a>> {
        match self {
            Self::Typed(state) => WkvData::from_tensor(&state.wkv_by_layer[layer], direct_half),
            Self::Flat(state) => Ok(WkvData::Full(BinaryCpuStateData::Flat(
                state.wkv_by_layer[layer].as_slice(),
            ))),
        }
    }

    fn channel_shift(
        self,
        layer: usize,
        direct_half_shift: bool,
    ) -> Result<BinaryCpuStateData<'a>> {
        match self {
            Self::Typed(state) => Ok(BinaryCpuStateData::Native(half_state::shift_tensor_data(
                &state.channel_shift_by_layer[layer],
                direct_half_shift,
            )?)),
            Self::Flat(state) => Ok(BinaryCpuStateData::Flat(
                state.channel_shift_by_layer[layer].as_slice(),
            )),
        }
    }
}

impl BinaryCpuModuleState {
    pub(crate) fn into_native(self) -> Result<NativeRnnModuleState> {
        self.validate(self.time_shift_by_layer.len())?;
        let time_x_shift_b1c_by_layer = self
            .time_shift_by_layer
            .into_iter()
            .map(|values| Tensor::from_vec(values, (1usize, 1usize, BINARY_CHANNELS), &Device::Cpu))
            .collect::<Result<Vec<_>>>()?;
        let time_state_b1hkk_by_layer = self
            .wkv_by_layer
            .into_iter()
            .map(|values| {
                Tensor::from_vec(
                    values,
                    (
                        1usize,
                        1usize,
                        BINARY_HEADS,
                        BINARY_HEAD_SIZE,
                        BINARY_HEAD_SIZE,
                    ),
                    &Device::Cpu,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let channel_state_b1c_by_layer = self
            .channel_shift_by_layer
            .into_iter()
            .map(|values| Tensor::from_vec(values, (1usize, 1usize, BINARY_CHANNELS), &Device::Cpu))
            .collect::<Result<Vec<_>>>()?;
        Ok(NativeRnnModuleState {
            time_x_shift_b1c_by_layer,
            time_state_b1hkk_by_layer,
            channel_state_b1c_by_layer,
        })
    }

    fn validate(&self, layers: usize) -> Result<()> {
        if self.time_shift_by_layer.len() != layers
            || self.wkv_by_layer.len() != layers
            || self.channel_shift_by_layer.len() != layers
        {
            bail!("binary-model Fast flat recurrent state has the wrong layer count");
        }
        let wkv_len = BINARY_HEADS * BINARY_HEAD_SIZE * BINARY_HEAD_SIZE;
        for layer in 0..layers {
            if self.time_shift_by_layer[layer].len() != BINARY_CHANNELS
                || self.channel_shift_by_layer[layer].len() != BINARY_CHANNELS
                || self.wkv_by_layer[layer].len() != wkv_len
            {
                bail!("binary-model Fast flat recurrent state layer {layer} has invalid shapes");
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn time_mixer_forward_batch(
    weights: &Rwkv7RnnTimeMixerWeights,
    input: &[f32],
    v0: &[f32],
    row_count: usize,
    states: &[Option<BinaryCpuModuleStateRef<'_>>],
    layer_index: usize,
    commit_rows: &[bool],
    kernel: CpuSimdKernel,
    half_readout: HalfReadout,
    direct_half_shift: bool,
) -> Result<(
    Vec<f32>,
    Vec<f32>,
    Vec<Option<Vec<f32>>>,
    Vec<Option<Vec<f32>>>,
)> {
    let row_width = BINARY_CHANNELS;
    if input.len() != row_count * row_width || v0.len() != input.len() {
        bail!("invalid binary-model Fast TimeMixer input shape");
    }
    let x = layer_norm_batch(input, row_count, &weights.layer_norm, LAYER_NORM_EPS)?;

    let shift_data = states
        .iter()
        .map(|state| {
            state
                .map(|state| state.time_shift(layer_index, direct_half_shift))
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    let shift_slices = shift_data
        .iter()
        .map(|data| data.as_ref().map(BinaryCpuStateData::as_slice).transpose())
        .collect::<Result<Vec<_>>>()?;
    for values in shift_slices.iter().flatten() {
        if values.len() != row_width {
            bail!("invalid binary-model Fast TimeMixer shift state length");
        }
    }
    let lerp_data = f32_tensor_data(&weights.rkvdag_lerp)?;
    let lerp = lerp_data.as_slice()?;
    if lerp.len() != 8 * row_width {
        bail!("invalid binary-model Fast TimeMixer lerp weights");
    }

    let mix_r = time_mix_part(&x, &shift_slices, lerp, 0, row_count);
    let r = linear_batch(&mix_r, row_count, &weights.w_r, kernel)?;
    let mix_k = time_mix_part(&x, &shift_slices, lerp, 1, row_count);
    let k_source = linear_batch(&mix_k, row_count, &weights.w_k, kernel)?;
    let mix_v = time_mix_part(&x, &shift_slices, lerp, 2, row_count);
    let projected_v = linear_batch(&mix_v, row_count, &weights.w_v, kernel)?;

    let mix_d = time_mix_part(&x, &shift_slices, lerp, 3, row_count);
    let mut d = linear_batch(&mix_d, row_count, &weights.d_lora_mlp.a, kernel)?;
    tanh_in_place(&mut d);
    d = linear_batch(&d, row_count, &weights.d_lora_mlp.b_and_lamb, kernel)?;

    let mix_a = time_mix_part(&x, &shift_slices, lerp, 4, row_count);
    let a_hidden = linear_batch(&mix_a, row_count, &weights.a_lora_simple.a, kernel)?;
    let mut a = linear_batch(
        &a_hidden,
        row_count,
        &weights.a_lora_simple.b_and_lamb,
        kernel,
    )?;
    sigmoid_in_place(&mut a);

    let mix_g = time_mix_part(&x, &shift_slices, lerp, 5, row_count);
    let mut gate_hidden = linear_batch(&mix_g, row_count, &weights.gate_lora.a, kernel)?;
    sigmoid_in_place(&mut gate_hidden);
    let g = linear_batch(&gate_hidden, row_count, &weights.gate_lora.b, kernel)?;

    let mix_ks = time_mix_part(&x, &shift_slices, lerp, 6, row_count);
    let mut k_scale = linear_batch(&mix_ks, row_count, &weights.k_scale_linear, kernel)?;
    sigmoid_in_place(&mut k_scale);
    let mix_vs = time_mix_part(&x, &shift_slices, lerp, 7, row_count);
    let mut v_scale = linear_batch(&mix_vs, row_count, &weights.v_scale_linear, kernel)?;
    sigmoid_in_place(&mut v_scale);

    let (v, next_v0) = if weights.layer_id == 0 {
        (projected_v.clone(), projected_v)
    } else {
        let v_hidden = linear_batch(&mix_v, row_count, &weights.v_lora_simple.a, kernel)?;
        let mut v_lerp = linear_batch(
            &v_hidden,
            row_count,
            &weights.v_lora_simple.b_and_lamb,
            kernel,
        )?;
        sigmoid_in_place(&mut v_lerp);
        let values = projected_v
            .iter()
            .zip(v0)
            .zip(v_lerp)
            .map(|((projected, v0), mix)| projected + (v0 - projected) * mix)
            .collect();
        (values, v0.to_vec())
    };

    let w = d.into_iter().map(time_decay).collect::<Vec<_>>();
    let wkv_data = states
        .iter()
        .map(|state| {
            state
                .map(|state| state.wkv(layer_index, half_readout != HalfReadout::Off))
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    let wkv_slices = wkv_data
        .iter()
        .map(|data| data.as_ref().map(WkvData::as_slice).transpose())
        .collect::<Result<Vec<_>>>()?;
    let state_len = BINARY_HEADS * BINARY_HEAD_SIZE * BINARY_HEAD_SIZE;
    for values in wkv_slices.iter().flatten() {
        if values.len() != state_len {
            bail!("invalid binary-model Fast TimeMixer WKV state length");
        }
    }
    let (recurrent, next_wkv_values) = recurrence_batch(
        &r,
        &k_source,
        &v,
        &w,
        &a,
        &k_scale,
        &v_scale,
        &wkv_slices,
        commit_rows,
        row_count,
        kernel,
        half_readout,
    )?;

    let norm_weight_data = f32_tensor_data(&weights.out_group_norm.weight)?;
    let norm_bias_data = f32_tensor_data(&weights.out_group_norm.bias)?;
    let mut recurrent = group_norm_batch(
        &recurrent,
        row_count,
        norm_weight_data.as_slice()?,
        norm_bias_data.as_slice()?,
    )?;
    let bonus_data = f32_tensor_data(&weights.bonus)?;
    let bonus = bonus_data.as_slice()?;
    if bonus.len() != row_width {
        bail!("invalid binary-model Fast TimeMixer bonus length");
    }

    // Reconstruct normalized k/v for the bonus term.  This intentionally uses
    // the same helper and dot ordering as recurrence, so the output and stored
    // state cannot acquire different deformation semantics.
    for row in 0..row_count {
        let row_base = row * row_width;
        for head in 0..BINARY_HEADS {
            let base = row_base + head * BINARY_HEAD_SIZE;
            let k_raw = &k_source[base..base + BINARY_HEAD_SIZE];
            let v_raw = &v[base..base + BINARY_HEAD_SIZE];
            let mut k_deformed = [0.0f32; BINARY_HEAD_SIZE];
            let mut v_normalized = [0.0f32; BINARY_HEAD_SIZE];
            normalize_scaled(
                k_raw,
                k_scale[row * BINARY_HEADS + head],
                &mut k_deformed,
                kernel,
            );
            normalize_scaled(
                v_raw,
                v_scale[row * BINARY_HEADS + head],
                &mut v_normalized,
                kernel,
            );
            let mut bonus_sum = 0.0f32;
            for offset in 0..BINARY_HEAD_SIZE {
                bonus_sum += r[base + offset]
                    * bonus[head * BINARY_HEAD_SIZE + offset]
                    * (k_deformed[offset] * a[base + offset]);
            }
            for offset in 0..BINARY_HEAD_SIZE {
                recurrent[base + offset] = (recurrent[base + offset]
                    + bonus_sum * v_normalized[offset])
                    * g[base + offset];
            }
        }
    }
    let residual = linear_batch(&recurrent, row_count, &weights.w_o, kernel)?;
    let output = input
        .iter()
        .zip(residual)
        .map(|(input, residual)| input + residual)
        .collect();

    let time_shift = if commit_rows.iter().any(|commit| *commit) {
        commit_rows
            .iter()
            .enumerate()
            .map(|(row, commit)| {
                if !commit {
                    return None;
                }
                Some(x[row * row_width..(row + 1) * row_width].to_vec())
            })
            .collect()
    } else {
        Vec::new()
    };
    Ok((output, next_v0, time_shift, next_wkv_values))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn recurrence_batch(
    r: &[f32],
    k_source: &[f32],
    v_source: &[f32],
    w: &[f32],
    a: &[f32],
    k_scale: &[f32],
    v_scale: &[f32],
    states: &[Option<WkvSlice<'_>>],
    commit_rows: &[bool],
    row_count: usize,
    kernel: CpuSimdKernel,
    half_readout: HalfReadout,
) -> Result<(Vec<f32>, Vec<Option<Vec<f32>>>)> {
    let width = BINARY_CHANNELS;
    for values in [r, k_source, v_source, w, a] {
        if values.len() != row_count * width {
            bail!("invalid binary-model Fast recurrence vector length");
        }
    }
    if k_scale.len() != row_count * BINARY_HEADS
        || v_scale.len() != row_count * BINARY_HEADS
        || states.len() != row_count
        || commit_rows.len() != row_count
    {
        bail!("invalid binary-model Fast recurrence scale/state length");
    }
    let state_len = BINARY_HEADS * BINARY_HEAD_SIZE * BINARY_HEAD_SIZE;
    let mut output = vec![0.0f32; row_count * width];
    let capture_states = commit_rows.iter().any(|commit| *commit);
    if half_readout.algebraic() && capture_states {
        bail!("algebraic half readout cannot produce successor state");
    }
    let mut next_states = if capture_states {
        commit_rows
            .iter()
            .map(|commit| commit.then(|| vec![0.0f32; state_len]))
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };

    for row in 0..row_count {
        let vector_row_base = row * width;
        for head in 0..BINARY_HEADS {
            let vector_base = vector_row_base + head * BINARY_HEAD_SIZE;
            let state_head_base = head * BINARY_HEAD_SIZE * BINARY_HEAD_SIZE;
            let mut k_deformed = [0.0f32; BINARY_HEAD_SIZE];
            let mut v = [0.0f32; BINARY_HEAD_SIZE];
            normalize_scaled(
                &k_source[vector_base..vector_base + BINARY_HEAD_SIZE],
                k_scale[row * BINARY_HEADS + head],
                &mut k_deformed,
                kernel,
            );
            normalize_scaled(
                &v_source[vector_base..vector_base + BINARY_HEAD_SIZE],
                v_scale[row * BINARY_HEADS + head],
                &mut v,
                kernel,
            );
            let mut k = [0.0f32; BINARY_HEAD_SIZE];
            for offset in 0..BINARY_HEAD_SIZE {
                k[offset] = k_deformed[offset] * a[vector_base + offset];
            }
            if half_readout.algebraic() {
                if let Some(WkvSlice::Half(state)) = states[row] {
                    half_state::algebraic_head(
                        &state[state_head_base
                            ..state_head_base + BINARY_HEAD_SIZE * BINARY_HEAD_SIZE],
                        &r[vector_base..vector_base + BINARY_HEAD_SIZE],
                        &w[vector_base..vector_base + BINARY_HEAD_SIZE],
                        &k,
                        &k_deformed,
                        &v,
                        &mut output[vector_base..vector_base + BINARY_HEAD_SIZE],
                        kernel,
                        half_readout == HalfReadout::AlgebraicDirect,
                    );
                    continue;
                }
            }
            for state_row in 0..BINARY_HEAD_SIZE {
                let state_base = state_head_base + state_row * BINARY_HEAD_SIZE;
                let mut widened = [0.0f32; BINARY_HEAD_SIZE];
                let old_state = states[row].map(|state| state.row(state_base, &mut widened));
                let state_dot_k = old_state
                    .map(|state| dot(kernel, state, &k_deformed))
                    .unwrap_or(0.0);
                let mut next = [0.0f32; BINARY_HEAD_SIZE];
                for column in 0..BINARY_HEAD_SIZE {
                    let old = old_state.map_or(0.0, |state| state[column]);
                    next[column] = old * w[vector_base + column]
                        - state_dot_k * a[vector_base + column] * k_deformed[column]
                        + v[state_row] * k[column];
                }
                output[vector_base + state_row] = dot(
                    kernel,
                    &next,
                    &r[vector_base..vector_base + BINARY_HEAD_SIZE],
                );
                if capture_states {
                    if let Some(next_state) = next_states[row].as_mut() {
                        next_state[state_base..state_base + BINARY_HEAD_SIZE]
                            .copy_from_slice(&next);
                    }
                }
            }
        }
    }
    Ok((output, next_states))
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn channel_mixer_forward_batch(
    weights: &Rwkv7RnnChannelMixerWeights,
    input: &[f32],
    row_count: usize,
    states: &[Option<BinaryCpuModuleStateRef<'_>>],
    layer_index: usize,
    commit_rows: &[bool],
    kernel: CpuSimdKernel,
    direct_half_shift: bool,
) -> Result<(Vec<f32>, Vec<Option<Vec<f32>>>)> {
    let x = layer_norm_batch(input, row_count, &weights.layer_norm, LAYER_NORM_EPS)?;
    let state_data = states
        .iter()
        .map(|state| {
            state
                .map(|state| state.channel_shift(layer_index, direct_half_shift))
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    let state_slices = state_data
        .iter()
        .map(|data| data.as_ref().map(BinaryCpuStateData::as_slice).transpose())
        .collect::<Result<Vec<_>>>()?;
    let lerp_data = f32_tensor_data(&weights.lerp_k)?;
    let lerp = lerp_data.as_slice()?;
    if lerp.len() != BINARY_CHANNELS {
        bail!("invalid binary-model Fast ChannelMixer lerp length");
    }
    let mut mixed = vec![0.0f32; input.len()];
    for row in 0..row_count {
        let base = row * BINARY_CHANNELS;
        let previous = state_slices[row].unwrap_or(&x[base..base + BINARY_CHANNELS]);
        if previous.len() != BINARY_CHANNELS {
            bail!("invalid binary-model Fast ChannelMixer state length");
        }
        for channel in 0..BINARY_CHANNELS {
            let value = x[base + channel];
            mixed[base + channel] = value + (previous[channel] - value) * lerp[channel];
        }
    }
    let mut hidden = linear_batch(&mixed, row_count, &weights.w_k, kernel)?;
    relu_square_in_place(&mut hidden);
    let residual = linear_batch(&hidden, row_count, &weights.w_v, kernel)?;
    let output = input
        .iter()
        .zip(residual)
        .map(|(input, residual)| input + residual)
        .collect();
    let next = if commit_rows.iter().any(|commit| *commit) {
        commit_rows
            .iter()
            .enumerate()
            .map(|(row, commit)| {
                if !commit {
                    return None;
                }
                Some(x[row * BINARY_CHANNELS..(row + 1) * BINARY_CHANNELS].to_vec())
            })
            .collect()
    } else {
        Vec::new()
    };
    Ok((output, next))
}

fn time_mix_part(
    x: &[f32],
    shifts: &[Option<&[f32]>],
    lerp: &[f32],
    part: usize,
    row_count: usize,
) -> Vec<f32> {
    let mut output = vec![0.0f32; x.len()];
    let lerp = &lerp[part * BINARY_CHANNELS..(part + 1) * BINARY_CHANNELS];
    for row in 0..row_count {
        let base = row * BINARY_CHANNELS;
        let shift = shifts[row].unwrap_or(&x[base..base + BINARY_CHANNELS]);
        for channel in 0..BINARY_CHANNELS {
            let value = x[base + channel];
            output[base + channel] = value + (shift[channel] - value) * lerp[channel];
        }
    }
    output
}

fn layer_norm_batch(
    input: &[f32],
    row_count: usize,
    weights: &LayerNormWeights,
    epsilon: f32,
) -> Result<Vec<f32>> {
    let width = input.len() / row_count;
    if width == 0 || input.len() != row_count * width {
        bail!("invalid binary-model Fast layer-normalization input shape");
    }
    let weight_data = f32_tensor_data(&weights.weight)?;
    let bias_data = f32_tensor_data(&weights.bias)?;
    let weight = weight_data.as_slice()?;
    let bias = bias_data.as_slice()?;
    if weight.len() != width || bias.len() != width {
        bail!("invalid binary-model Fast layer-normalization weights");
    }
    let mut output = vec![0.0f32; input.len()];
    let normalize_row = |input: &[f32], output: &mut [f32]| {
        let mean = input.iter().copied().sum::<f32>() / width as f32;
        let variance = input
            .iter()
            .map(|value| {
                let centered = *value - mean;
                centered * centered
            })
            .sum::<f32>()
            / width as f32;
        let inv_std = 1.0f32 / (variance + epsilon).sqrt();
        for channel in 0..width {
            output[channel] = (input[channel] - mean) * inv_std * weight[channel] + bias[channel];
        }
    };
    if row_parallelism_enabled(row_count) {
        input
            .par_chunks(width)
            .zip(output.par_chunks_mut(width))
            .for_each(|(input, output)| normalize_row(input, output));
    } else {
        input
            .chunks(width)
            .zip(output.chunks_mut(width))
            .for_each(|(input, output)| normalize_row(input, output));
    }
    Ok(output)
}

fn group_norm_batch(
    input: &[f32],
    row_count: usize,
    weight: &[f32],
    bias: &[f32],
) -> Result<Vec<f32>> {
    if input.len() != row_count * BINARY_CHANNELS
        || weight.len() != BINARY_CHANNELS
        || bias.len() != BINARY_CHANNELS
    {
        bail!("invalid binary-model Fast group-normalization shape");
    }
    let mut output = vec![0.0f32; input.len()];
    let normalize_row = |input: &[f32], output: &mut [f32]| {
        for head in 0..BINARY_HEADS {
            let base = head * BINARY_HEAD_SIZE;
            let values = &input[base..base + BINARY_HEAD_SIZE];
            let mean = values.iter().copied().sum::<f32>() / BINARY_HEAD_SIZE as f32;
            let variance = values
                .iter()
                .map(|value| {
                    let centered = *value - mean;
                    centered * centered
                })
                .sum::<f32>()
                / BINARY_HEAD_SIZE as f32;
            let inv_std = 1.0f32 / (variance + GROUP_NORM_EPS).sqrt();
            for offset in 0..BINARY_HEAD_SIZE {
                let channel = base + offset;
                output[channel] =
                    (input[channel] - mean) * inv_std * weight[channel] + bias[channel];
            }
        }
    };
    if row_parallelism_enabled(row_count) {
        input
            .par_chunks(BINARY_CHANNELS)
            .zip(output.par_chunks_mut(BINARY_CHANNELS))
            .for_each(|(input, output)| normalize_row(input, output));
    } else {
        input
            .chunks(BINARY_CHANNELS)
            .zip(output.chunks_mut(BINARY_CHANNELS))
            .for_each(|(input, output)| normalize_row(input, output));
    }
    Ok(output)
}

fn linear_batch(
    input: &[f32],
    row_count: usize,
    weights: &LinearWeights,
    kernel: CpuSimdKernel,
) -> Result<Vec<f32>> {
    let (out_dim, in_dim) = weights.weight.dims2()?;
    if input.len() != row_count * in_dim {
        bail!(
            "binary-model Fast linear expected {} input values, got {}",
            row_count * in_dim,
            input.len()
        );
    }
    let weight_data = f32_tensor_data(&weights.weight)?;
    let weight = weight_data.as_slice()?;
    if weight.len() != out_dim * in_dim {
        bail!("invalid binary-model Fast linear weight length");
    }
    let bias_data = weights.bias.as_ref().map(f32_tensor_data).transpose()?;
    let bias = bias_data
        .as_ref()
        .map(F32TensorData::as_slice)
        .transpose()?;
    if bias.is_some_and(|bias| bias.len() != out_dim) {
        bail!("invalid binary-model Fast linear bias length");
    }
    let mut output = vec![0.0f32; row_count * out_dim];
    if row_parallelism_enabled(row_count) {
        let workers = rayon::current_num_threads().min(row_count);
        let chunk_rows = row_count.div_ceil(workers);
        input
            .par_chunks(chunk_rows * in_dim)
            .zip(output.par_chunks_mut(chunk_rows * out_dim))
            .for_each(|(input, output)| {
                project_linear_serial(
                    input,
                    input.len() / in_dim,
                    in_dim,
                    weight,
                    bias,
                    out_dim,
                    output,
                    kernel,
                )
            });
    } else {
        project_linear_serial(
            input,
            row_count,
            in_dim,
            weight,
            bias,
            out_dim,
            &mut output,
            kernel,
        );
    }
    Ok(output)
}

#[allow(clippy::too_many_arguments)]
fn project_linear_serial(
    input: &[f32],
    row_count: usize,
    in_dim: usize,
    weights: &[f32],
    bias: Option<&[f32]>,
    out_dim: usize,
    output: &mut [f32],
    kernel: CpuSimdKernel,
) {
    match kernel {
        CpuSimdKernel::Pulp => {
            pulp_linear_project_batch(input, row_count, in_dim, weights, bias, out_dim, output)
        }
        CpuSimdKernel::Scalar => {
            for row in 0..row_count {
                let input = &input[row * in_dim..(row + 1) * in_dim];
                let output = &mut output[row * out_dim..(row + 1) * out_dim];
                for out in 0..out_dim {
                    output[out] = dot_scalar(input, &weights[out * in_dim..(out + 1) * in_dim])
                        + bias.map_or(0.0, |bias| bias[out]);
                }
            }
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        CpuSimdKernel::Avx2Fma => unsafe {
            if binary_default_enabled("RWKV_SRS_BINARY_FAST_BATCHED_LINEAR")
                && row_count >= 4
                && out_dim >= 4
            {
                project_batch_avx2_fma(input, row_count, in_dim, weights, bias, out_dim, output);
                return;
            }
            for row in 0..row_count {
                project_row_avx2_fma(
                    &input[row * in_dim..(row + 1) * in_dim],
                    weights,
                    bias,
                    out_dim,
                    in_dim,
                    &mut output[row * out_dim..(row + 1) * out_dim],
                );
            }
        },
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn project_batch_avx2_fma(
    input: &[f32],
    row_count: usize,
    in_dim: usize,
    weights: &[f32],
    bias: Option<&[f32]>,
    out_dim: usize,
    output: &mut [f32],
) {
    let mut row = 0usize;
    while row + 4 <= row_count {
        let input_base = row * in_dim;
        let input_rows = &input[input_base..input_base + 4 * in_dim];
        let input0 = &input_rows[..in_dim];
        let input1 = &input_rows[in_dim..2 * in_dim];
        let input2 = &input_rows[2 * in_dim..3 * in_dim];
        let input3 = &input_rows[3 * in_dim..];

        let output_base = row * out_dim;
        let output_rows = &mut output[output_base..output_base + 4 * out_dim];
        let (output0, output_rows) = output_rows.split_at_mut(out_dim);
        let (output1, output_rows) = output_rows.split_at_mut(out_dim);
        let (output2, output3) = output_rows.split_at_mut(out_dim);
        unsafe {
            linear_project_four_rows_same_x_avx2_fma(
                input0, input1, input2, input3, weights, out_dim, in_dim, output0, output1,
                output2, output3, true, false,
            );
        }
        row += 4;
    }
    while row + 2 <= row_count {
        let input_base = row * in_dim;
        let input0 = &input[input_base..input_base + in_dim];
        let input1 = &input[input_base + in_dim..input_base + 2 * in_dim];
        let output_base = row * out_dim;
        let (output0, output1) =
            output[output_base..output_base + 2 * out_dim].split_at_mut(out_dim);
        unsafe {
            linear_project_two_rows_same_x_avx2_fma(
                input0, input1, weights, out_dim, in_dim, output0, output1, true, false,
            );
        }
        row += 2;
    }
    if row < row_count {
        project_row_avx2_fma(
            &input[row * in_dim..(row + 1) * in_dim],
            weights,
            None,
            out_dim,
            in_dim,
            &mut output[row * out_dim..(row + 1) * out_dim],
        );
    }
    if let Some(bias) = bias {
        for output in output.chunks_exact_mut(out_dim) {
            for (value, bias) in output.iter_mut().zip(bias) {
                *value += *bias;
            }
        }
    }
}

#[inline]
fn dot(kernel: CpuSimdKernel, left: &[f32], right: &[f32]) -> f32 {
    match kernel {
        CpuSimdKernel::Scalar => dot_scalar(left, right),
        CpuSimdKernel::Pulp => pulp_linear_dot(left, right),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        CpuSimdKernel::Avx2Fma => unsafe { dot_avx2_fma(left, right) },
    }
}

#[inline]
fn dot_scalar(left: &[f32], right: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for index in 0..left.len() {
        sum += left[index] * right[index];
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2_fma(left: &[f32], right: &[f32]) -> f32 {
    debug_assert_eq!(left.len(), right.len());
    let mut accumulator = x86_arch::_mm256_setzero_ps();
    let mut index = 0usize;
    while index + 8 <= left.len() {
        let left_values = unsafe { x86_arch::_mm256_loadu_ps(left.as_ptr().add(index)) };
        let right_values = unsafe { x86_arch::_mm256_loadu_ps(right.as_ptr().add(index)) };
        accumulator = x86_arch::_mm256_fmadd_ps(left_values, right_values, accumulator);
        index += 8;
    }
    let mut lanes = [0.0f32; 8];
    unsafe { x86_arch::_mm256_storeu_ps(lanes.as_mut_ptr(), accumulator) };
    let mut sum = lanes.into_iter().sum::<f32>();
    while index < left.len() {
        sum += left[index] * right[index];
        index += 1;
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn project_row_avx2_fma(
    input: &[f32],
    weights: &[f32],
    bias: Option<&[f32]>,
    out_dim: usize,
    in_dim: usize,
    output: &mut [f32],
) {
    let mut out = 0usize;
    while out + 4 <= out_dim {
        let mut accumulators = [x86_arch::_mm256_setzero_ps(); 4];
        let mut index = 0usize;
        while index + 8 <= in_dim {
            let x = unsafe { x86_arch::_mm256_loadu_ps(input.as_ptr().add(index)) };
            for lane in 0..4 {
                let w = unsafe {
                    x86_arch::_mm256_loadu_ps(weights.as_ptr().add((out + lane) * in_dim + index))
                };
                accumulators[lane] = x86_arch::_mm256_fmadd_ps(x, w, accumulators[lane]);
            }
            index += 8;
        }
        for lane in 0..4 {
            let mut values = [0.0f32; 8];
            unsafe { x86_arch::_mm256_storeu_ps(values.as_mut_ptr(), accumulators[lane]) };
            let mut sum = values.into_iter().sum::<f32>();
            while index < in_dim {
                sum += input[index] * weights[(out + lane) * in_dim + index];
                index += 1;
            }
            output[out + lane] = sum + bias.map_or(0.0, |bias| bias[out + lane]);
            index = in_dim & !7;
        }
        out += 4;
    }
    while out < out_dim {
        output[out] = unsafe { dot_avx2_fma(input, &weights[out * in_dim..(out + 1) * in_dim]) }
            + bias.map_or(0.0, |bias| bias[out]);
        out += 1;
    }
}

fn normalize_scaled(input: &[f32], scale: f32, output: &mut [f32], kernel: CpuSimdKernel) {
    let norm = dot(kernel, input, input).sqrt().max(L2_NORM_MIN);
    let factor = scale / norm;
    for index in 0..input.len() {
        output[index] = input[index] * factor;
    }
}

#[inline]
fn sigmoid(value: f32) -> f32 {
    1.0f32 / (1.0f32 + (-value).exp())
}

#[inline]
fn time_decay(value: f32) -> f32 {
    let softplus_neg = ((-value).exp() + 1.0).ln();
    let decay = -(softplus_neg + 0.5);
    (-(decay.exp())).exp()
}

fn sigmoid_in_place(values: &mut [f32]) {
    values.iter_mut().for_each(|value| *value = sigmoid(*value));
}

fn silu_in_place(values: &mut [f32]) {
    values
        .iter_mut()
        .for_each(|value| *value *= sigmoid(*value));
}

fn tanh_in_place(values: &mut [f32]) {
    values.iter_mut().for_each(|value| *value = value.tanh());
}

fn relu_in_place(values: &mut [f32]) {
    values.iter_mut().for_each(|value| *value = value.max(0.0));
}

fn relu_square_in_place(values: &mut [f32]) {
    values.iter_mut().for_each(|value| {
        let relu = value.max(0.0);
        *value = relu * relu;
    });
}
