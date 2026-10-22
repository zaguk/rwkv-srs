//! Readable scalar and observational-batch RWKV7 recurrence for the binary-model
//! arithmetic oracle.
//!
//! This deliberately uses ordinary Candle operations and an explicit scalar
//! recurrence. It remains the independent frozen one-row state-transition
//! reference; production scalar Oracle processing may reuse V1's equivalent
//! qualified recurrent executor. Prediction can pack independent rows into
//! Candle tensors and parallelize the same per-row recurrence without
//! retaining candidate successor state. Optimized/shared CPU and GPU kernels
//! remain separately qualified against this binary-model reference.

use std::cell::Cell;

use candle_core::{bail, DType, Device, Result, Tensor, D};
use candle_nn::{ops as nn_ops, Linear, Module};
use rayon::prelude::*;

use crate::model_weights::{
    LayerNormWeights, LinearWeights, Rwkv7RnnChannelMixerWeights, Rwkv7RnnLayerWeights,
    Rwkv7RnnTimeMixerWeights,
};
use crate::ops::{f32_tensor_data, group_norm_2d, layer_norm_last_dim};

use super::{BinaryModuleState, BINARY_CHANNELS, BINARY_HEADS, BINARY_HEAD_SIZE};

const LAYER_NORM_EPS: f32 = 1e-5;
const GROUP_NORM_EPS: f64 = 64e-5;
const L2_NORM_MIN: f32 = 1e-12;

thread_local! {
    static BORROW_RECURRENCE_INPUTS: Cell<bool> = const { Cell::new(false) };
}

struct BorrowRecurrenceInputsGuard<'a> {
    enabled: &'a Cell<bool>,
    previous: bool,
}

impl Drop for BorrowRecurrenceInputsGuard<'_> {
    fn drop(&mut self) {
        self.enabled.set(self.previous);
    }
}

pub(crate) fn with_borrowed_recurrence_inputs<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    BORROW_RECURRENCE_INPUTS.with(|enabled| {
        let _guard = BorrowRecurrenceInputsGuard {
            enabled,
            previous: enabled.replace(true),
        };
        f()
    })
}

fn borrowed_recurrence_inputs_enabled() -> bool {
    BORROW_RECURRENCE_INPUTS.with(Cell::get)
}

pub(crate) fn linear(xs: &Tensor, weights: &LinearWeights) -> Result<Tensor> {
    Linear::new(weights.weight.clone(), weights.bias.clone()).forward(xs)
}

pub(crate) fn layer_norm(xs: &Tensor, weights: &LayerNormWeights) -> Result<Tensor> {
    layer_norm_last_dim(xs, &weights.weight, &weights.bias, LAYER_NORM_EPS)
}

pub(crate) struct LayerEvaluation {
    pub(crate) hidden: Tensor,
    pub(crate) v0: Tensor,
    pub(crate) time_shift: Tensor,
    pub(crate) wkv: Tensor,
    pub(crate) channel_shift: Tensor,
}

/// One shared RWKV7 layer. The caller owns stream scheduling and each stream's
/// within-forward v0; neither is persistent across events.
pub(crate) fn layer_forward(
    block: &Rwkv7RnnLayerWeights,
    input: &Tensor,
    v0: &Tensor,
    time_state: Option<(&Tensor, &Tensor)>,
    channel_state: Option<&Tensor>,
) -> Result<LayerEvaluation> {
    let (after_time, v0, time_shift, wkv) =
        time_mixer_forward(&block.time_mixer, input, v0, time_state)?;
    let (hidden, channel_shift) =
        channel_mixer_forward(&block.channel_mixer, &after_time, channel_state)?;
    Ok(LayerEvaluation {
        hidden,
        v0,
        time_shift,
        wkv,
        channel_shift,
    })
}

pub(crate) fn layer_predict_batch<const BORROW_STATE_ROWS: bool>(
    block: &Rwkv7RnnLayerWeights,
    input: &Tensor,
    v0: &Tensor,
    states: &[Option<&BinaryModuleState>],
    layer_index: usize,
) -> Result<(Tensor, Tensor)> {
    let (after_time, v0) = time_mixer_predict_batch::<BORROW_STATE_ROWS>(
        &block.time_mixer,
        input,
        v0,
        states,
        layer_index,
    )?;
    let hidden =
        channel_mixer_predict_batch(&block.channel_mixer, &after_time, states, layer_index)?;
    Ok((hidden, v0))
}

fn time_mixer_predict_batch<const BORROW_STATE_ROWS: bool>(
    weights: &Rwkv7RnnTimeMixerWeights,
    input_bc: &Tensor,
    v0_b1c: &Tensor,
    states: &[Option<&BinaryModuleState>],
    layer_index: usize,
) -> Result<(Tensor, Tensor)> {
    let (batch, channels) = input_bc.dims2()?;
    if channels != BINARY_CHANNELS || states.len() != batch {
        bail!("invalid binary-model Oracle TimeMixer batch shape");
    }
    let input_b1c = input_bc.unsqueeze(1)?;
    let x_b1c = layer_norm(&input_b1c, &weights.layer_norm)?;
    let x_shift_b1c = pack_shift_batch(&x_b1c, states, layer_index, true)?;
    let initial_wkv_bhkk = if BORROW_STATE_ROWS {
        None
    } else {
        Some(pack_wkv_batch(input_bc.device(), states, layer_index)?)
    };

    let mixed = time_lerp_parts_batch(&x_b1c, &x_shift_b1c, &weights.rkvdag_lerp)?;
    let r_b1c = linear(&mixed[0], &weights.w_r)?;
    let k_b1c = linear(&mixed[1], &weights.w_k)?;
    let projected_v_b1c = linear(&mixed[2], &weights.w_v)?;
    let d_b1c = decay_lora(&mixed[3], weights)?;
    let a_b1c = nn_ops::sigmoid(&lora_simple(
        &mixed[4],
        &weights.a_lora_simple.a,
        &weights.a_lora_simple.b_and_lamb,
    )?)?;
    let gate_a = nn_ops::sigmoid(&linear(&mixed[5], &weights.gate_lora.a)?)?;
    let g_b1c = linear(&gate_a, &weights.gate_lora.b)?;
    let k_scale_b1h = nn_ops::sigmoid(&linear(&mixed[6], &weights.k_scale_linear)?)?;
    let v_scale_b1h = nn_ops::sigmoid(&linear(&mixed[7], &weights.v_scale_linear)?)?;

    let (v_b1c, next_v0_b1c) = if weights.layer_id == 0 {
        (projected_v_b1c.clone(), projected_v_b1c)
    } else {
        let v_lerp = nn_ops::sigmoid(&lora_simple(
            &mixed[2],
            &weights.v_lora_simple.a,
            &weights.v_lora_simple.b_and_lamb,
        )?)?;
        let v = projected_v_b1c.broadcast_add(
            &v0_b1c
                .broadcast_sub(&projected_v_b1c)?
                .broadcast_mul(&v_lerp)?,
        )?;
        (v, v0_b1c.clone())
    };

    let r_bhk = r_b1c.reshape((batch, BINARY_HEADS, BINARY_HEAD_SIZE))?;
    let a_bhk = a_b1c.reshape((batch, BINARY_HEADS, BINARY_HEAD_SIZE))?;
    let k_unscaled_bhk = k_b1c.reshape((batch, BINARY_HEADS, BINARY_HEAD_SIZE))?;
    let v_unscaled_bhk = v_b1c.reshape((batch, BINARY_HEADS, BINARY_HEAD_SIZE))?;
    let k_deformed_bhk = l2_normalize_scaled(&k_unscaled_bhk, &k_scale_b1h.squeeze(1)?)?;
    let v_bhk = l2_normalize_scaled(&v_unscaled_bhk, &v_scale_b1h.squeeze(1)?)?;
    let k_bhk = k_deformed_bhk.broadcast_mul(&a_bhk)?;
    let w_bhk = time_decay(&d_b1c)?.reshape((batch, BINARY_HEADS, BINARY_HEAD_SIZE))?;

    let recurrent_bhk = observational_recurrence_batch(
        &r_bhk,
        &k_bhk,
        &v_bhk,
        &w_bhk,
        &a_bhk,
        &k_deformed_bhk,
        match initial_wkv_bhkk.as_ref() {
            Some(packed) => ObservationalState::Packed(packed),
            None => ObservationalState::Rows {
                states,
                layer_index,
            },
        },
    )?;
    let recurrent_bc = recurrent_bhk.reshape((batch, BINARY_CHANNELS))?;
    let normalized_bc = group_norm_2d(
        &recurrent_bc,
        BINARY_HEADS,
        &weights.out_group_norm.weight,
        &weights.out_group_norm.bias,
        GROUP_NORM_EPS,
    )?;
    let bonus_bhk = weights
        .bonus
        .reshape((1usize, BINARY_HEADS, BINARY_HEAD_SIZE))?;
    let bonus_bh1 = r_bhk
        .broadcast_mul(&bonus_bhk)?
        .broadcast_mul(&k_bhk)?
        .sum_keepdim(D::Minus1)?;
    let bonus_bc = bonus_bh1
        .broadcast_mul(&v_bhk)?
        .reshape((batch, BINARY_CHANNELS))?;
    let mixed_output_bc = normalized_bc
        .broadcast_add(&bonus_bc)?
        .broadcast_mul(&g_b1c.reshape((batch, BINARY_CHANNELS))?)?;
    let output_bc = input_bc.broadcast_add(&linear(&mixed_output_bc, &weights.w_o)?)?;
    Ok((output_bc, next_v0_b1c))
}

fn channel_mixer_predict_batch(
    weights: &Rwkv7RnnChannelMixerWeights,
    input_bc: &Tensor,
    states: &[Option<&BinaryModuleState>],
    layer_index: usize,
) -> Result<Tensor> {
    let input_b1c = input_bc.unsqueeze(1)?;
    let x_b1c = layer_norm(&input_b1c, &weights.layer_norm)?;
    let x_shift_b1c = pack_shift_batch(&x_b1c, states, layer_index, false)?;
    let mixed = x_b1c.broadcast_add(
        &x_shift_b1c
            .broadcast_sub(&x_b1c)?
            .broadcast_mul(&weights.lerp_k)?,
    )?;
    let hidden = linear(&mixed, &weights.w_k)?.relu()?.sqr()?;
    let residual = linear(&hidden, &weights.w_v)?;
    input_b1c.broadcast_add(&residual)?.squeeze(1)
}

fn pack_shift_batch(
    cold_shift_b1c: &Tensor,
    states: &[Option<&BinaryModuleState>],
    layer_index: usize,
    time_shift: bool,
) -> Result<Tensor> {
    let batch = states.len();
    if states.iter().all(Option::is_none) {
        return Ok(cold_shift_b1c.clone());
    }
    if let Some(first) = states
        .first()
        .and_then(|state| state.map(|state| shift_tensor(state, layer_index, time_shift)))
    {
        if states.iter().all(|state| {
            state.is_some_and(|state| {
                shift_tensor(state, layer_index, time_shift).id() == first.id()
            })
        }) {
            return first
                .to_dtype(DType::F32)?
                .broadcast_as((batch, 1usize, BINARY_CHANNELS));
        }
    }
    let mut tensors = Vec::with_capacity(batch);
    for (row, state) in states.iter().enumerate() {
        tensors.push(match state {
            Some(state) => shift_tensor(state, layer_index, time_shift).to_dtype(DType::F32)?,
            None => cold_shift_b1c.narrow(0, row, 1)?,
        });
    }
    let refs = tensors.iter().collect::<Vec<_>>();
    Tensor::cat(&refs, 0)
}

fn shift_tensor(state: &BinaryModuleState, layer_index: usize, time_shift: bool) -> &Tensor {
    if time_shift {
        &state.time_shift_by_layer[layer_index]
    } else {
        &state.channel_shift_by_layer[layer_index]
    }
}

fn pack_wkv_batch(
    device: &Device,
    states: &[Option<&BinaryModuleState>],
    layer_index: usize,
) -> Result<Tensor> {
    let batch = states.len();
    if states.iter().all(Option::is_none) {
        return Tensor::zeros(
            (batch, BINARY_HEADS, BINARY_HEAD_SIZE, BINARY_HEAD_SIZE),
            DType::F32,
            device,
        );
    }
    if let Some(first) = states
        .first()
        .and_then(|state| state.map(|state| &state.wkv_by_layer[layer_index]))
    {
        if states.iter().all(|state| {
            state.is_some_and(|state| state.wkv_by_layer[layer_index].id() == first.id())
        }) {
            return first
                .to_dtype(DType::F32)?
                .broadcast_as((
                    batch,
                    1usize,
                    BINARY_HEADS,
                    BINARY_HEAD_SIZE,
                    BINARY_HEAD_SIZE,
                ))?
                .squeeze(1);
        }
    }
    let zero = Tensor::zeros(
        (
            1usize,
            1usize,
            BINARY_HEADS,
            BINARY_HEAD_SIZE,
            BINARY_HEAD_SIZE,
        ),
        DType::F32,
        device,
    )?;
    let tensors = states
        .iter()
        .map(|state| match state {
            Some(state) => state.wkv_by_layer[layer_index].to_dtype(DType::F32),
            None => Ok(zero.clone()),
        })
        .collect::<Result<Vec<_>>>()?;
    let refs = tensors.iter().collect::<Vec<_>>();
    Tensor::cat(&refs, 0)?.squeeze(1)
}

fn time_lerp_parts_batch(x: &Tensor, shift: &Tensor, lerp: &Tensor) -> Result<Vec<Tensor>> {
    let (batch, singleton, channels) = x.dims3()?;
    if singleton != 1
        || channels != BINARY_CHANNELS
        || shift.dims() != [batch, 1, BINARY_CHANNELS]
        || lerp.dims() != [8, 1, 1, BINARY_CHANNELS]
    {
        bail!("invalid binary-model batched TimeMixer lerp shapes")
    }
    let delta = shift.broadcast_sub(x)?;
    let mut parts = Vec::with_capacity(8);
    for index in 0..8 {
        parts.push(x.broadcast_add(&delta.broadcast_mul(&lerp.get(index)?)?)?);
    }
    Ok(parts)
}

enum ObservationalState<'a> {
    Packed(&'a Tensor),
    Rows {
        states: &'a [Option<&'a BinaryModuleState>],
        layer_index: usize,
    },
}

enum ObservationalStateValues<'a> {
    Packed(&'a [f32]),
    Rows(&'a [&'a [f32]]),
}

impl ObservationalStateValues<'_> {
    fn row(&self, index: usize) -> &[f32] {
        match self {
            Self::Packed(values) => {
                let stride = BINARY_HEADS * BINARY_HEAD_SIZE * BINARY_HEAD_SIZE;
                &values[index * stride..(index + 1) * stride]
            }
            Self::Rows(rows) => rows[index],
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn observational_recurrence_batch(
    r_bhk: &Tensor,
    k_bhk: &Tensor,
    v_bhk: &Tensor,
    w_bhk: &Tensor,
    a_bhk: &Tensor,
    k_deformed_bhk: &Tensor,
    state: ObservationalState<'_>,
) -> Result<Tensor> {
    let (batch, heads, head_size) = r_bhk.dims3()?;
    if heads != BINARY_HEADS || head_size != BINARY_HEAD_SIZE {
        bail!("invalid binary-model batched recurrence vector shape")
    }
    for tensor in [k_bhk, v_bhk, w_bhk, a_bhk, k_deformed_bhk] {
        if tensor.dims() != [batch, BINARY_HEADS, BINARY_HEAD_SIZE] {
            bail!("invalid binary-model batched recurrence vector shape")
        }
    }
    let state_bhkk = match state {
        ObservationalState::Packed(tensor) => tensor,
        ObservationalState::Rows {
            states,
            layer_index,
        } => {
            return observational_recurrence_borrowed_rows(
                r_bhk,
                k_bhk,
                v_bhk,
                w_bhk,
                a_bhk,
                k_deformed_bhk,
                states,
                layer_index,
            );
        }
    };
    if state_bhkk.dims() != [batch, BINARY_HEADS, BINARY_HEAD_SIZE, BINARY_HEAD_SIZE] {
        bail!("invalid binary-model batched recurrence state shape")
    }

    if borrowed_recurrence_inputs_enabled() {
        let r = f32_tensor_data(r_bhk)?;
        let k = f32_tensor_data(k_bhk)?;
        let v = f32_tensor_data(v_bhk)?;
        let w = f32_tensor_data(w_bhk)?;
        let a = f32_tensor_data(a_bhk)?;
        let k_deformed = f32_tensor_data(k_deformed_bhk)?;
        let state = f32_tensor_data(state_bhkk)?;
        return observational_recurrence_batch_values(
            r.as_slice()?,
            k.as_slice()?,
            v.as_slice()?,
            w.as_slice()?,
            a.as_slice()?,
            k_deformed.as_slice()?,
            ObservationalStateValues::Packed(state.as_slice()?),
            batch,
            r_bhk.device(),
        );
    }
    let r = r_bhk.flatten_all()?.to_vec1::<f32>()?;
    let k = k_bhk.flatten_all()?.to_vec1::<f32>()?;
    let v = v_bhk.flatten_all()?.to_vec1::<f32>()?;
    let w = w_bhk.flatten_all()?.to_vec1::<f32>()?;
    let a = a_bhk.flatten_all()?.to_vec1::<f32>()?;
    let k_deformed = k_deformed_bhk.flatten_all()?.to_vec1::<f32>()?;
    let state = state_bhkk.flatten_all()?.to_vec1::<f32>()?;
    observational_recurrence_batch_values(
        &r,
        &k,
        &v,
        &w,
        &a,
        &k_deformed,
        ObservationalStateValues::Packed(&state),
        batch,
        r_bhk.device(),
    )
}

/// Read canonical state rows directly. All storage guards outlive the shared
/// parallel scalar recurrence, which captures only immutable numeric slices.
/// Non-contiguous tensors use the existing logical-order owned fallback.
#[allow(clippy::too_many_arguments)]
fn observational_recurrence_borrowed_rows(
    r_bhk: &Tensor,
    k_bhk: &Tensor,
    v_bhk: &Tensor,
    w_bhk: &Tensor,
    a_bhk: &Tensor,
    k_deformed_bhk: &Tensor,
    states: &[Option<&BinaryModuleState>],
    layer_index: usize,
) -> Result<Tensor> {
    let batch = r_bhk.dim(0)?;
    if states.len() != batch {
        bail!("invalid binary-model borrowed recurrence state row count");
    }
    let state_data = states
        .iter()
        .map(|state| {
            state
                .map(|state| {
                    let tensor = state.wkv_by_layer.get(layer_index).ok_or_else(|| {
                        candle_core::Error::Msg("borrowed recurrence state lacks layer".into())
                    })?;
                    if tensor.dims() != [1, 1, BINARY_HEADS, BINARY_HEAD_SIZE, BINARY_HEAD_SIZE] {
                        bail!("invalid binary-model borrowed recurrence state shape");
                    }
                    f32_tensor_data(tensor)
                })
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    let zero = [0.0f32; BINARY_HEADS * BINARY_HEAD_SIZE * BINARY_HEAD_SIZE];
    let state_rows = state_data
        .iter()
        .map(|state| match state {
            Some(data) => data.as_slice(),
            None => Ok(zero.as_slice()),
        })
        .collect::<Result<Vec<_>>>()?;
    let r = f32_tensor_data(r_bhk)?;
    let k = f32_tensor_data(k_bhk)?;
    let v = f32_tensor_data(v_bhk)?;
    let w = f32_tensor_data(w_bhk)?;
    let a = f32_tensor_data(a_bhk)?;
    let k_deformed = f32_tensor_data(k_deformed_bhk)?;
    observational_recurrence_batch_values(
        r.as_slice()?,
        k.as_slice()?,
        v.as_slice()?,
        w.as_slice()?,
        a.as_slice()?,
        k_deformed.as_slice()?,
        ObservationalStateValues::Rows(&state_rows),
        batch,
        r_bhk.device(),
    )
}

#[allow(clippy::too_many_arguments)]
fn observational_recurrence_batch_values(
    r: &[f32],
    k: &[f32],
    v: &[f32],
    w: &[f32],
    a: &[f32],
    k_deformed: &[f32],
    states: ObservationalStateValues<'_>,
    batch: usize,
    device: &Device,
) -> Result<Tensor> {
    let vector_stride = BINARY_CHANNELS;
    let mut output = vec![0.0f32; batch * vector_stride];
    let evaluate_row = |batch_index: usize, output: &mut [f32]| {
        let vector_batch_base = batch_index * vector_stride;
        let state = states.row(batch_index);
        for head in 0..BINARY_HEADS {
            let vector_base = vector_batch_base + head * BINARY_HEAD_SIZE;
            let state_base = head * BINARY_HEAD_SIZE * BINARY_HEAD_SIZE;
            for row in 0..BINARY_HEAD_SIZE {
                let row_base = state_base + row * BINARY_HEAD_SIZE;
                let mut state_dot_k = 0.0f32;
                for column in 0..BINARY_HEAD_SIZE {
                    state_dot_k += state[row_base + column] * k_deformed[vector_base + column];
                }
                let mut out = 0.0f32;
                for column in 0..BINARY_HEAD_SIZE {
                    let vector_index = vector_base + column;
                    let next = state[row_base + column] * w[vector_index]
                        - state_dot_k * a[vector_index] * k_deformed[vector_index]
                        + v[vector_base + row] * k[vector_index];
                    out += next * r[vector_index];
                }
                output[head * BINARY_HEAD_SIZE + row] = out;
            }
        }
    };
    if batch == 1 && borrowed_recurrence_inputs_enabled() {
        evaluate_row(0, &mut output);
    } else {
        output
            .par_chunks_mut(vector_stride)
            .enumerate()
            .for_each(|(batch_index, output)| evaluate_row(batch_index, output));
    }
    Tensor::from_vec(output, (batch, BINARY_HEADS, BINARY_HEAD_SIZE), device)
}

fn time_mixer_forward(
    weights: &Rwkv7RnnTimeMixerWeights,
    input_bc: &Tensor,
    v0_b1c: &Tensor,
    state: Option<(&Tensor, &Tensor)>,
) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
    let input_b1c = input_bc.unsqueeze(1)?;
    let x_b1c = layer_norm(&input_b1c, &weights.layer_norm)?;
    let (x_shift_b1c, initial_wkv_bhkk) = match state {
        Some((shift, wkv)) => (
            shift.to_dtype(DType::F32)?,
            wkv.to_dtype(DType::F32)?.squeeze(1)?,
        ),
        None => (
            x_b1c.clone(),
            Tensor::zeros(
                (1usize, BINARY_HEADS, BINARY_HEAD_SIZE, BINARY_HEAD_SIZE),
                DType::F32,
                input_bc.device(),
            )?,
        ),
    };

    let mixed = time_lerp_parts(&x_b1c, &x_shift_b1c, &weights.rkvdag_lerp)?;
    let r_b1c = linear(&mixed[0], &weights.w_r)?;
    let k_b1c = linear(&mixed[1], &weights.w_k)?;
    let projected_v_b1c = linear(&mixed[2], &weights.w_v)?;
    let d_b1c = decay_lora(&mixed[3], weights)?;
    let a_b1c = nn_ops::sigmoid(&lora_simple(
        &mixed[4],
        &weights.a_lora_simple.a,
        &weights.a_lora_simple.b_and_lamb,
    )?)?;
    let gate_a = nn_ops::sigmoid(&linear(&mixed[5], &weights.gate_lora.a)?)?;
    let g_b1c = linear(&gate_a, &weights.gate_lora.b)?;
    let k_scale_b1h = nn_ops::sigmoid(&linear(&mixed[6], &weights.k_scale_linear)?)?;
    let v_scale_b1h = nn_ops::sigmoid(&linear(&mixed[7], &weights.v_scale_linear)?)?;

    let (v_b1c, next_v0_b1c) = if weights.layer_id == 0 {
        (projected_v_b1c.clone(), projected_v_b1c)
    } else {
        let v_lerp = nn_ops::sigmoid(&lora_simple(
            &mixed[2],
            &weights.v_lora_simple.a,
            &weights.v_lora_simple.b_and_lamb,
        )?)?;
        let v = projected_v_b1c.broadcast_add(
            &v0_b1c
                .broadcast_sub(&projected_v_b1c)?
                .broadcast_mul(&v_lerp)?,
        )?;
        (v, v0_b1c.clone())
    };

    let r_bhk = r_b1c.reshape((1usize, BINARY_HEADS, BINARY_HEAD_SIZE))?;
    let a_bhk = a_b1c.reshape((1usize, BINARY_HEADS, BINARY_HEAD_SIZE))?;
    let k_unscaled_bhk = k_b1c.reshape((1usize, BINARY_HEADS, BINARY_HEAD_SIZE))?;
    let v_unscaled_bhk = v_b1c.reshape((1usize, BINARY_HEADS, BINARY_HEAD_SIZE))?;
    let k_deformed_bhk = l2_normalize_scaled(&k_unscaled_bhk, &k_scale_b1h.squeeze(1)?)?;
    let v_bhk = l2_normalize_scaled(&v_unscaled_bhk, &v_scale_b1h.squeeze(1)?)?;
    let k_bhk = k_deformed_bhk.broadcast_mul(&a_bhk)?;
    let w_bhk = time_decay(&d_b1c)?.reshape((1usize, BINARY_HEADS, BINARY_HEAD_SIZE))?;

    let (recurrent_bhk, next_wkv_bhkk) = scalar_recurrence(
        &r_bhk,
        &k_bhk,
        &v_bhk,
        &w_bhk,
        &a_bhk,
        &k_deformed_bhk,
        &initial_wkv_bhkk,
    )?;
    let recurrent_bc = recurrent_bhk.reshape((1usize, BINARY_CHANNELS))?;
    let normalized_bc = group_norm_2d(
        &recurrent_bc,
        BINARY_HEADS,
        &weights.out_group_norm.weight,
        &weights.out_group_norm.bias,
        GROUP_NORM_EPS,
    )?;
    let bonus_bhk = weights
        .bonus
        .reshape((1usize, BINARY_HEADS, BINARY_HEAD_SIZE))?;
    let bonus_bh1 = r_bhk
        .broadcast_mul(&bonus_bhk)?
        .broadcast_mul(&k_bhk)?
        .sum_keepdim(D::Minus1)?;
    let bonus_bc = bonus_bh1
        .broadcast_mul(&v_bhk)?
        .reshape((1usize, BINARY_CHANNELS))?;
    let mixed_output_bc = normalized_bc
        .broadcast_add(&bonus_bc)?
        .broadcast_mul(&g_b1c.reshape((1usize, BINARY_CHANNELS))?)?;
    let output_bc = input_bc.broadcast_add(&linear(&mixed_output_bc, &weights.w_o)?)?;

    Ok((output_bc, next_v0_b1c, x_b1c, next_wkv_bhkk.unsqueeze(1)?))
}

fn channel_mixer_forward(
    weights: &Rwkv7RnnChannelMixerWeights,
    input_bc: &Tensor,
    state_b1c: Option<&Tensor>,
) -> Result<(Tensor, Tensor)> {
    let input_b1c = input_bc.unsqueeze(1)?;
    let x_b1c = layer_norm(&input_b1c, &weights.layer_norm)?;
    let widened = state_b1c
        .map(|state| state.to_dtype(DType::F32))
        .transpose()?;
    let x_shift = widened.as_ref().unwrap_or(&x_b1c);
    let mixed = x_b1c.broadcast_add(
        &x_shift
            .broadcast_sub(&x_b1c)?
            .broadcast_mul(&weights.lerp_k)?,
    )?;
    let hidden = linear(&mixed, &weights.w_k)?.relu()?.sqr()?;
    let residual = linear(&hidden, &weights.w_v)?;
    Ok((input_b1c.broadcast_add(&residual)?.squeeze(1)?, x_b1c))
}

fn lora_simple(input: &Tensor, a: &LinearWeights, b: &LinearWeights) -> Result<Tensor> {
    linear(&linear(input, a)?, b)
}

fn decay_lora(input: &Tensor, weights: &Rwkv7RnnTimeMixerWeights) -> Result<Tensor> {
    let hidden = linear(input, &weights.d_lora_mlp.a)?.tanh()?;
    linear(&hidden, &weights.d_lora_mlp.b_and_lamb)
}

fn time_lerp_parts(x: &Tensor, shift: &Tensor, lerp: &Tensor) -> Result<Vec<Tensor>> {
    if x.dims() != [1, 1, BINARY_CHANNELS]
        || shift.dims() != [1, 1, BINARY_CHANNELS]
        || lerp.dims() != [8, 1, 1, BINARY_CHANNELS]
    {
        bail!("invalid binary-model TimeMixer lerp shapes")
    }
    let delta = shift.broadcast_sub(x)?;
    let mut parts = Vec::with_capacity(8);
    for index in 0..8 {
        parts.push(x.broadcast_add(&delta.broadcast_mul(&lerp.get(index)?)?)?);
    }
    Ok(parts)
}

fn time_decay(d: &Tensor) -> Result<Tensor> {
    if borrowed_recurrence_inputs_enabled() {
        let data = f32_tensor_data(d)?;
        let values = data
            .as_slice()?
            .iter()
            .map(|value| {
                let softplus_neg = ((-*value).exp() + 1.0).ln();
                let decay = -(softplus_neg + 0.5);
                (-(decay.exp())).exp()
            })
            .collect::<Vec<_>>();
        return Tensor::from_vec(values, d.shape(), &Device::Cpu);
    }
    let values = d.flatten_all()?.to_vec1::<f32>()?;
    let values = values
        .into_iter()
        .map(|value| {
            let softplus_neg = ((-value).exp() + 1.0).ln();
            let decay = -(softplus_neg + 0.5);
            (-(decay.exp())).exp()
        })
        .collect::<Vec<_>>();
    Tensor::from_vec(values, d.shape(), &Device::Cpu)
}

fn l2_normalize_scaled(values_bhk: &Tensor, scale_bh: &Tensor) -> Result<Tensor> {
    let norm = values_bhk
        .sqr()?
        .sum_keepdim(D::Minus1)?
        .sqrt()?
        .maximum(L2_NORM_MIN)?;
    values_bhk
        .broadcast_div(&norm)?
        .broadcast_mul(&scale_bh.unsqueeze(D::Minus1)?)
}

#[allow(clippy::too_many_arguments)]
fn scalar_recurrence(
    r_bhk: &Tensor,
    k_bhk: &Tensor,
    v_bhk: &Tensor,
    w_bhk: &Tensor,
    a_bhk: &Tensor,
    k_deformed_bhk: &Tensor,
    state_bhkk: &Tensor,
) -> Result<(Tensor, Tensor)> {
    for tensor in [k_bhk, v_bhk, w_bhk, a_bhk, k_deformed_bhk] {
        if tensor.dims() != [1, BINARY_HEADS, BINARY_HEAD_SIZE] {
            bail!(
                "invalid binary-model recurrence vector shape {:?}",
                tensor.dims()
            );
        }
    }
    if r_bhk.dims() != [1, BINARY_HEADS, BINARY_HEAD_SIZE]
        || state_bhkk.dims() != [1, BINARY_HEADS, BINARY_HEAD_SIZE, BINARY_HEAD_SIZE]
    {
        bail!("invalid binary-model recurrence state shape")
    }

    if borrowed_recurrence_inputs_enabled() {
        let r = f32_tensor_data(r_bhk)?;
        let k = f32_tensor_data(k_bhk)?;
        let v = f32_tensor_data(v_bhk)?;
        let w = f32_tensor_data(w_bhk)?;
        let a = f32_tensor_data(a_bhk)?;
        let k_deformed = f32_tensor_data(k_deformed_bhk)?;
        let state = f32_tensor_data(state_bhkk)?;
        return scalar_recurrence_values(
            r.as_slice()?,
            k.as_slice()?,
            v.as_slice()?,
            w.as_slice()?,
            a.as_slice()?,
            k_deformed.as_slice()?,
            state.as_slice()?,
        );
    }
    let r = r_bhk.flatten_all()?.to_vec1::<f32>()?;
    let k = k_bhk.flatten_all()?.to_vec1::<f32>()?;
    let v = v_bhk.flatten_all()?.to_vec1::<f32>()?;
    let w = w_bhk.flatten_all()?.to_vec1::<f32>()?;
    let a = a_bhk.flatten_all()?.to_vec1::<f32>()?;
    let k_deformed = k_deformed_bhk.flatten_all()?.to_vec1::<f32>()?;
    let state = state_bhkk.flatten_all()?.to_vec1::<f32>()?;
    scalar_recurrence_values(&r, &k, &v, &w, &a, &k_deformed, &state)
}

#[allow(clippy::too_many_arguments)]
fn scalar_recurrence_values(
    r: &[f32],
    k: &[f32],
    v: &[f32],
    w: &[f32],
    a: &[f32],
    k_deformed: &[f32],
    state: &[f32],
) -> Result<(Tensor, Tensor)> {
    let mut next_state = vec![0.0f32; state.len()];
    let mut output = vec![0.0f32; BINARY_CHANNELS];

    for head in 0..BINARY_HEADS {
        let vector_base = head * BINARY_HEAD_SIZE;
        let state_base = head * BINARY_HEAD_SIZE * BINARY_HEAD_SIZE;
        for row in 0..BINARY_HEAD_SIZE {
            let row_base = state_base + row * BINARY_HEAD_SIZE;
            let mut state_dot_k = 0.0f32;
            for column in 0..BINARY_HEAD_SIZE {
                state_dot_k += state[row_base + column] * k_deformed[vector_base + column];
            }
            let mut out = 0.0f32;
            for column in 0..BINARY_HEAD_SIZE {
                let vector_index = vector_base + column;
                let next = state[row_base + column] * w[vector_index]
                    - state_dot_k * a[vector_index] * k_deformed[vector_index]
                    + v[vector_base + row] * k[vector_index];
                next_state[row_base + column] = next;
                out += next * r[vector_index];
            }
            output[vector_base + row] = out;
        }
    }

    Ok((
        Tensor::from_vec(
            output,
            (1usize, BINARY_HEADS, BINARY_HEAD_SIZE),
            &Device::Cpu,
        )?,
        Tensor::from_vec(
            next_state,
            (1usize, BINARY_HEADS, BINARY_HEAD_SIZE, BINARY_HEAD_SIZE),
            &Device::Cpu,
        )?,
    ))
}

#[cfg(test)]
mod tests {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use super::*;

    #[test]
    fn borrowed_recurrence_override_restores_after_nesting_and_panic() {
        assert!(!borrowed_recurrence_inputs_enabled());

        let panic = catch_unwind(AssertUnwindSafe(|| {
            let _ = with_borrowed_recurrence_inputs(|| -> Result<()> {
                assert!(borrowed_recurrence_inputs_enabled());
                with_borrowed_recurrence_inputs(|| -> Result<()> {
                    assert!(borrowed_recurrence_inputs_enabled());
                    Ok(())
                })?;
                assert!(borrowed_recurrence_inputs_enabled());
                panic!("synthetic borrowed-recurrence failure");
            });
        }));

        assert!(panic.is_err());
        assert!(!borrowed_recurrence_inputs_enabled());
    }

    #[test]
    fn borrowed_state_rows_match_packed_recurrence_bits() {
        let make_state = |seed: usize, strided: bool| {
            let values: Vec<f32> = (0..BINARY_HEADS * BINARY_HEAD_SIZE * BINARY_HEAD_SIZE)
                .map(|i| ((i * 7 + seed * 11) % 29) as f32 * 0.01 - 0.14)
                .collect();
            let mut wkv = Tensor::from_vec(
                values,
                (1, 1, BINARY_HEADS, BINARY_HEAD_SIZE, BINARY_HEAD_SIZE),
                &Device::Cpu,
            )
            .unwrap();
            if strided {
                wkv = wkv.transpose(3, 4).unwrap();
                assert!(wkv.layout().contiguous_offsets().is_none());
            }
            let shift = Tensor::zeros((1, 1, BINARY_CHANNELS), DType::F32, &Device::Cpu).unwrap();
            BinaryModuleState {
                time_shift_by_layer: vec![shift.clone()],
                wkv_by_layer: vec![wkv],
                channel_shift_by_layer: vec![shift],
            }
        };
        let resident = [
            make_state(1, false),
            make_state(2, false),
            make_state(3, true),
        ];
        let bits = |states: &[BinaryModuleState]| {
            states
                .iter()
                .map(|state| {
                    state.wkv_by_layer[0]
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        let before = bits(&resident);
        for count in [1, 3, 8] {
            let vectors: Vec<_> = (0..6)
                .map(|seed| {
                    let values: Vec<f32> = (0..count * BINARY_CHANNELS)
                        .map(|i| ((i * 3 + seed * 13) % 31) as f32 * 0.013 - 0.19)
                        .collect();
                    Tensor::from_vec(
                        values,
                        (count, BINARY_HEADS, BINARY_HEAD_SIZE),
                        &Device::Cpu,
                    )
                    .unwrap()
                })
                .collect();
            for case in 0..4 {
                let states: Vec<_> = (0..count)
                    .map(|row| match case {
                        0 => None,
                        1 => Some(&resident[0]),
                        2 => Some(&resident[row % resident.len()]),
                        _ if row % 2 == 0 => None,
                        _ => Some(&resident[row % resident.len()]),
                    })
                    .collect();
                let packed = pack_wkv_batch(&Device::Cpu, &states, 0).unwrap();
                for borrow_inputs in [false, true] {
                    let compare = || {
                        let run = |state| {
                            observational_recurrence_batch(
                                &vectors[0],
                                &vectors[1],
                                &vectors[2],
                                &vectors[3],
                                &vectors[4],
                                &vectors[5],
                                state,
                            )?
                            .flatten_all()?
                            .to_vec1::<f32>()
                        };
                        let expected = run(ObservationalState::Packed(&packed))?;
                        let actual = run(ObservationalState::Rows {
                            states: &states,
                            layer_index: 0,
                        })?;
                        assert_eq!(
                            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "count={count}, case={case}, borrow_inputs={borrow_inputs}"
                        );
                        Ok(())
                    };
                    if borrow_inputs {
                        with_borrowed_recurrence_inputs(compare).unwrap();
                    } else {
                        compare().unwrap();
                    }
                }
            }
        }
        assert_eq!(before, bits(&resident));
    }

    #[test]
    fn borrowed_state_rows_reject_invalid_inventory_without_panicking() {
        let vector = Tensor::zeros(
            (2, BINARY_HEADS, BINARY_HEAD_SIZE),
            DType::F32,
            &Device::Cpu,
        )
        .unwrap();
        let run = |states: &[Option<&BinaryModuleState>]| {
            observational_recurrence_batch(
                &vector,
                &vector,
                &vector,
                &vector,
                &vector,
                &vector,
                ObservationalState::Rows {
                    states,
                    layer_index: 0,
                },
            )
        };
        assert!(run(&[None]).is_err());
        let missing = BinaryModuleState {
            time_shift_by_layer: Vec::new(),
            wkv_by_layer: Vec::new(),
            channel_shift_by_layer: Vec::new(),
        };
        assert!(run(&[None, Some(&missing)]).is_err());
        let wrong_shape = BinaryModuleState {
            wkv_by_layer: vec![vector.clone()],
            ..missing
        };
        assert!(run(&[Some(&wrong_shape), None]).is_err());
    }
}
