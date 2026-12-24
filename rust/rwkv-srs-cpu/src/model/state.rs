use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use candle_core::{bail, Result, Tensor};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyMapping, PyTuple};

use crate::profile::{ProfileTimer, StateInputProfile};
use crate::state::PreparedRow;
use crate::tensor_io::{tensor_from_3d, tensor_from_5d, tensor_to_vec5, Tensor3List, Tensor5List};

use super::{py_value_error, SHORT_BURST_BROADCAST_MAX_BATCH, SRS_REVIEW_STATE_MODULES};

pub(crate) type ReviewIds = (i64, i64, i64, i64);
pub(crate) type SrsReviewStateInput = (Vec<Vec<Tensor>>, Vec<Vec<Tensor>>, Vec<Vec<Tensor>>);
pub(crate) type SrsReviewPyState3 = Vec<Vec<Tensor3List>>;
pub(crate) type SrsReviewPyState5 = Vec<Vec<Tensor5List>>;
type EntityStatePy = (Vec<Tensor3List>, Vec<Tensor5List>, Vec<Tensor3List>);

#[derive(Debug, Clone)]
pub(crate) struct NativeRnnModuleState {
    pub(crate) time_x_shift_b1c_by_layer: Vec<Tensor>,
    pub(crate) time_state_b1hkk_by_layer: Vec<Tensor>,
    pub(crate) channel_state_b1c_by_layer: Vec<Tensor>,
}

impl NativeRnnModuleState {
    pub(crate) fn stored(&self, precision: crate::state_precision::StatePrecision) -> Result<Self> {
        Ok(Self {
            time_x_shift_b1c_by_layer: precision.store_layers(&self.time_x_shift_b1c_by_layer)?,
            time_state_b1hkk_by_layer: precision.store_layers(&self.time_state_b1hkk_by_layer)?,
            channel_state_b1c_by_layer: precision.store_layers(&self.channel_state_b1c_by_layer)?,
        })
    }
}

/// Convert an unpublished map so a failed half conversion cannot partially
/// replace the live runtime's recurrent state.
pub(super) fn stored_state_map(
    mut states: BTreeMap<i64, NativeRnnModuleState>,
    precision: crate::state_precision::StatePrecision,
) -> Result<BTreeMap<i64, NativeRnnModuleState>> {
    for state in states.values_mut() {
        *state = state.stored(precision)?;
    }
    Ok(states)
}

pub(crate) const FLAT_STATE_CHANNELS: usize = 128;
pub(crate) const FLAT_STATE_HEADS: usize = 4;
pub(crate) const FLAT_STATE_HEAD_SIZE: usize = 32;
pub(crate) const FLAT_STATE_MATRIX_ELEMENTS: usize =
    FLAT_STATE_HEADS * FLAT_STATE_HEAD_SIZE * FLAT_STATE_HEAD_SIZE;
pub(crate) const FLAT_STATE_LAYER_ELEMENTS: usize =
    FLAT_STATE_CHANNELS + FLAT_STATE_MATRIX_ELEMENTS + FLAT_STATE_CHANNELS;

/// One immutable entity state retained in its native GPU arena layout.
///
/// Multiple entries normally share the same bounded readback allocation. The
/// slice is authoritative until a CPU numerical operation requires Candle
/// tensors; checkpoint writing and a subsequent GPU replay can consume it
/// directly without constructing per-layer tensor metadata.
#[derive(Debug, Clone)]
pub(crate) enum FlatStateValues {
    F32(Arc<Vec<f32>>),
    F16(Arc<Vec<half::f16>>),
}

impl FlatStateValues {
    fn len(&self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::F16(values) => values.len(),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct FlatNativeRnnModuleState {
    values: FlatStateValues,
    offset: usize,
    layers: usize,
}

impl FlatNativeRnnModuleState {
    #[cfg(test)]
    pub(crate) fn from_shared_values(
        values: Arc<Vec<f32>>,
        entity: usize,
        layers: usize,
    ) -> Result<Self> {
        Self::from_storage(FlatStateValues::F32(values), entity, layers)
    }

    pub(crate) fn from_storage(
        values: FlatStateValues,
        entity: usize,
        layers: usize,
    ) -> Result<Self> {
        let entity_values = layers
            .checked_mul(FLAT_STATE_LAYER_ELEMENTS)
            .ok_or_else(|| candle_core::Error::msg("flat recurrent-state size overflow"))?;
        let offset = entity
            .checked_mul(entity_values)
            .ok_or_else(|| candle_core::Error::msg("flat recurrent-state offset overflow"))?;
        let end = offset
            .checked_add(entity_values)
            .ok_or_else(|| candle_core::Error::msg("flat recurrent-state range overflow"))?;
        if end > values.len() {
            bail!(
                "flat recurrent-state entity {entity} ends at {end}, beyond {} values",
                values.len()
            );
        }
        Ok(Self {
            values,
            offset,
            layers,
        })
    }

    pub(crate) fn layers(&self) -> usize {
        self.layers
    }

    pub(crate) fn stored_bytes(&self) -> usize {
        self.layers * FLAT_STATE_LAYER_ELEMENTS * if self.is_f16() { 2 } else { 4 }
    }

    pub(crate) fn is_f16(&self) -> bool {
        matches!(&self.values, FlatStateValues::F16(_))
    }

    pub(crate) fn fp16_values(&self) -> Option<&[half::f16]> {
        match &self.values {
            FlatStateValues::F16(values) => {
                let len = self.layers * FLAT_STATE_LAYER_ELEMENTS;
                Some(&values[self.offset..self.offset + len])
            }
            FlatStateValues::F32(_) => None,
        }
    }

    pub(crate) fn values(&self) -> Cow<'_, [f32]> {
        let len = self.layers * FLAT_STATE_LAYER_ELEMENTS;
        match &self.values {
            FlatStateValues::F32(values) => Cow::Borrowed(&values[self.offset..self.offset + len]),
            FlatStateValues::F16(values) => Cow::Owned(
                values[self.offset..self.offset + len]
                    .iter()
                    .map(|v| v.to_f32())
                    .collect(),
            ),
        }
    }

    pub(crate) fn storage_id(&self) -> usize {
        match &self.values {
            FlatStateValues::F32(values) => Arc::as_ptr(values) as usize,
            FlatStateValues::F16(values) => Arc::as_ptr(values) as usize,
        }
    }

    pub(crate) fn materialize(&self) -> Result<NativeRnnModuleState> {
        let values = self.values();
        let mut time_x_shift_b1c_by_layer = Vec::with_capacity(self.layers);
        let mut time_state_b1hkk_by_layer = Vec::with_capacity(self.layers);
        let mut channel_state_b1c_by_layer = Vec::with_capacity(self.layers);
        for layer in 0..self.layers {
            let base = layer * FLAT_STATE_LAYER_ELEMENTS;
            time_x_shift_b1c_by_layer.push(Tensor::from_vec(
                values[base..base + FLAT_STATE_CHANNELS].to_vec(),
                (1usize, 1usize, FLAT_STATE_CHANNELS),
                &candle_core::Device::Cpu,
            )?);
            let state_base = base + FLAT_STATE_CHANNELS;
            time_state_b1hkk_by_layer.push(Tensor::from_vec(
                values[state_base..state_base + FLAT_STATE_MATRIX_ELEMENTS].to_vec(),
                (
                    1usize,
                    1usize,
                    FLAT_STATE_HEADS,
                    FLAT_STATE_HEAD_SIZE,
                    FLAT_STATE_HEAD_SIZE,
                ),
                &candle_core::Device::Cpu,
            )?);
            let channel_base = state_base + FLAT_STATE_MATRIX_ELEMENTS;
            channel_state_b1c_by_layer.push(Tensor::from_vec(
                values[channel_base..channel_base + FLAT_STATE_CHANNELS].to_vec(),
                (1usize, 1usize, FLAT_STATE_CHANNELS),
                &candle_core::Device::Cpu,
            )?);
        }
        NativeRnnModuleState {
            time_x_shift_b1c_by_layer,
            time_state_b1hkk_by_layer,
            channel_state_b1c_by_layer,
        }
        .stored(if self.is_f16() {
            crate::state_precision::StatePrecision::Fp16
        } else {
            Default::default()
        })
    }
}

#[derive(Debug, Default)]
pub(crate) struct FlatNativeRnnState {
    pub(crate) card_states: BTreeMap<i64, FlatNativeRnnModuleState>,
    pub(crate) note_states: BTreeMap<i64, FlatNativeRnnModuleState>,
    pub(crate) deck_states: BTreeMap<i64, FlatNativeRnnModuleState>,
    pub(crate) preset_states: BTreeMap<i64, FlatNativeRnnModuleState>,
    pub(crate) global_state: Option<FlatNativeRnnModuleState>,
}

#[cfg(test)]
mod fp16_storage_tests {
    use super::*;

    #[test]
    fn half_storage_is_half_sized_and_widens_exactly() {
        let values = Arc::new(
            (0..2 * FLAT_STATE_LAYER_ELEMENTS)
                .map(|i| half::f16::from_f32((i as f32 - 4000.0) / 3000.0))
                .collect::<Vec<_>>(),
        );
        let state =
            FlatNativeRnnModuleState::from_storage(FlatStateValues::F16(values.clone()), 1, 1)
                .unwrap();
        assert!(state.is_f16());
        assert_eq!(state.stored_bytes(), FLAT_STATE_LAYER_ELEMENTS * 2);
        let expected = values[FLAT_STATE_LAYER_ELEMENTS..]
            .iter()
            .map(|v| v.to_f32())
            .collect::<Vec<_>>();
        assert_eq!(state.values().as_ref(), expected.as_slice());
        let materialized = state.materialize().unwrap();
        let actual = materialized.time_state_b1hkk_by_layer[0]
            .to_dtype(candle_core::DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(actual, expected[128..4224]);
        assert!(
            FlatNativeRnnModuleState::from_storage(FlatStateValues::F16(values), 2, 1).is_err()
        );
    }

    #[test]
    fn ordinary_flat_state_still_borrows_f32_without_rounding() {
        let values = Arc::new(vec![1.0001; FLAT_STATE_LAYER_ELEMENTS]);
        let state = FlatNativeRnnModuleState::from_shared_values(values, 0, 1).unwrap();
        assert!(!state.is_f16());
        assert_eq!(state.stored_bytes(), FLAT_STATE_LAYER_ELEMENTS * 4);
        assert!(matches!(state.values(), Cow::Borrowed(_)));
        assert_eq!(state.values()[0], 1.0001);
    }
}

impl FlatNativeRnnState {
    pub(crate) fn is_empty(&self) -> bool {
        self.card_states.is_empty()
            && self.note_states.is_empty()
            && self.deck_states.is_empty()
            && self.preset_states.is_empty()
            && self.global_state.is_none()
    }

    pub(crate) fn clear(&mut self) {
        self.card_states.clear();
        self.note_states.clear();
        self.deck_states.clear();
        self.preset_states.clear();
        self.global_state = None;
    }
}

pub(crate) fn prepared_i64(row: &PreparedRow, field: &str) -> Result<i64> {
    let value = row
        .get(field)
        .ok_or_else(|| candle_core::Error::msg(format!("prepared row is missing '{field}'")))?;
    value.as_i64(field).map_err(candle_core::Error::msg)
}

pub(crate) fn review_ids_from_prepared(row: &PreparedRow) -> Result<ReviewIds> {
    Ok((
        prepared_i64(row, "card_id")?,
        prepared_i64(row, "note_id")?,
        prepared_i64(row, "deck_id")?,
        prepared_i64(row, "preset_id")?,
    ))
}

pub(crate) fn state_input_tensor_count(state: &SrsReviewStateInput) -> usize {
    nested_tensor_handle_count(&state.0)
        + nested_tensor_handle_count(&state.1)
        + nested_tensor_handle_count(&state.2)
}

pub(crate) fn state_output_tensor_count(
    time_x_shift_b1c_by_module: &[Vec<Tensor>],
    time_state_b1hkk_by_module: &[Vec<Tensor>],
    channel_state_b1c_by_module: &[Vec<Tensor>],
) -> usize {
    nested_tensor_handle_count(time_x_shift_b1c_by_module)
        + nested_tensor_handle_count(time_state_b1hkk_by_module)
        + nested_tensor_handle_count(channel_state_b1c_by_module)
}

fn nested_tensor_handle_count(values: &[Vec<Tensor>]) -> usize {
    values.iter().map(Vec::len).sum()
}

pub(crate) fn tensor_vec_from_3d(values: Vec<Tensor3List>, name: &str) -> Result<Vec<Tensor>> {
    values
        .into_iter()
        .enumerate()
        .map(|(layer_index, state)| tensor_from_3d(state, &format!("{name}[{layer_index}]")))
        .collect()
}

pub(crate) fn tensor_vec_from_5d(values: Vec<Tensor5List>, name: &str) -> Result<Vec<Tensor>> {
    values
        .into_iter()
        .enumerate()
        .map(|(layer_index, state)| tensor_from_5d(state, &format!("{name}[{layer_index}]")))
        .collect()
}

pub(crate) fn nested_tensor_vec_from_3d(
    values: SrsReviewPyState3,
    name: &str,
) -> Result<Vec<Vec<Tensor>>> {
    values
        .into_iter()
        .enumerate()
        .map(|(module_index, states)| {
            tensor_vec_from_3d(states, &format!("{name}[{module_index}]"))
        })
        .collect()
}

pub(crate) fn nested_tensor_vec_from_5d(
    values: SrsReviewPyState5,
    name: &str,
) -> Result<Vec<Vec<Tensor>>> {
    values
        .into_iter()
        .enumerate()
        .map(|(module_index, states)| {
            tensor_vec_from_5d(states, &format!("{name}[{module_index}]"))
        })
        .collect()
}

pub(crate) fn tensor_vec_to_vec3(tensors: Vec<Tensor>) -> Result<Vec<Tensor3List>> {
    tensors
        .iter()
        .map(|tensor| tensor.to_dtype(candle_core::DType::F32)?.to_vec3::<f32>())
        .collect()
}

pub(crate) fn tensor_vec_to_vec5(tensors: Vec<Tensor>) -> Result<Vec<Tensor5List>> {
    tensors
        .iter()
        .map(|tensor| tensor_to_vec5(&tensor.to_dtype(candle_core::DType::F32)?))
        .collect()
}

pub(crate) fn nested_tensor_vec_to_vec3(tensors: Vec<Vec<Tensor>>) -> Result<SrsReviewPyState3> {
    tensors.into_iter().map(tensor_vec_to_vec3).collect()
}

pub(crate) fn nested_tensor_vec_to_vec5(tensors: Vec<Vec<Tensor>>) -> Result<SrsReviewPyState5> {
    tensors.into_iter().map(tensor_vec_to_vec5).collect()
}

pub(crate) fn append_state_input(
    state: Option<&NativeRnnModuleState>,
    time_x_shift_b1c_by_module: &mut Vec<Vec<Tensor>>,
    time_state_b1hkk_by_module: &mut Vec<Vec<Tensor>>,
    channel_state_b1c_by_module: &mut Vec<Vec<Tensor>>,
) {
    if let Some(state) = state {
        time_x_shift_b1c_by_module.push(state.time_x_shift_b1c_by_layer.clone());
        time_state_b1hkk_by_module.push(state.time_state_b1hkk_by_layer.clone());
        channel_state_b1c_by_module.push(state.channel_state_b1c_by_layer.clone());
    } else {
        time_x_shift_b1c_by_module.push(Vec::new());
        time_state_b1hkk_by_module.push(Vec::new());
        channel_state_b1c_by_module.push(Vec::new());
    }
}

pub(crate) fn existing_state<'a>(
    states: &'a BTreeMap<i64, NativeRnnModuleState>,
    id: i64,
    name: &str,
) -> Result<&'a NativeRnnModuleState> {
    states.get(&id).ok_or_else(|| {
        candle_core::Error::msg(format!("missing {name} recurrent state for id {id}"))
    })
}

pub(crate) fn push_batched_module_state(
    states: &[&NativeRnnModuleState],
    name: &str,
    time_x_shift_b1c_by_module: &mut Vec<Vec<Tensor>>,
    time_state_b1hkk_by_module: &mut Vec<Vec<Tensor>>,
    channel_state_b1c_by_module: &mut Vec<Vec<Tensor>>,
    allow_short_burst_broadcast: bool,
    profile: Option<&mut StateInputProfile>,
    direct_half: bool,
) -> Result<()> {
    let (time_x_shift, time_state, channel_state) = if direct_half {
        batched_module_state_with_half_loading(
            states,
            name,
            allow_short_burst_broadcast,
            profile,
            true,
        )?
    } else {
        batched_module_state(states, name, allow_short_burst_broadcast, profile)?
    };
    time_x_shift_b1c_by_module.push(time_x_shift);
    time_state_b1hkk_by_module.push(time_state);
    channel_state_b1c_by_module.push(channel_state);
    Ok(())
}

/// Observational module inputs in public state order (card/note/deck/preset/global).
/// Pack only the small shift tensors; retain immutable canonical matrix rows.
/// Owning state cannot be mutated while these references are live.
pub(super) struct BorrowedPredictState<'a> {
    pub(super) time_shift: Vec<Vec<Tensor>>,
    pub(super) wkv_rows: Vec<Vec<Vec<&'a Tensor>>>,
    pub(super) channel_shift: Vec<Vec<Tensor>>,
}

impl<'a> BorrowedPredictState<'a> {
    pub(super) fn from_modules(
        modules: [Vec<&'a NativeRnnModuleState>; SRS_REVIEW_STATE_MODULES],
        allow_short_burst_broadcast: bool,
        profile: Option<&mut StateInputProfile>,
    ) -> Result<Self> {
        Self::from_named_modules(
            modules
                .into_iter()
                .zip([
                    "card_states",
                    "note_states",
                    "deck_states",
                    "preset_states",
                    "global_state",
                ])
                .collect(),
            allow_short_burst_broadcast,
            profile,
        )
    }

    /// The same inputs for any number of streams, in the caller's order.
    pub(super) fn from_named_modules(
        modules: Vec<(Vec<&'a NativeRnnModuleState>, &'static str)>,
        allow_short_burst_broadcast: bool,
        mut profile: Option<&mut StateInputProfile>,
    ) -> Result<Self> {
        let mut output = Self {
            time_shift: Vec::with_capacity(modules.len()),
            wkv_rows: Vec::with_capacity(modules.len()),
            channel_shift: Vec::with_capacity(modules.len()),
        };
        for (states, name) in modules {
            let layers = batch_module_layer_count(&states, name)?;
            let mut time = Vec::with_capacity(layers);
            let mut wkv = Vec::with_capacity(layers);
            let mut channel = Vec::with_capacity(layers);
            let broadcast =
                allow_short_burst_broadcast && states.len() <= SHORT_BURST_BROADCAST_MAX_BATCH;
            for layer in 0..layers {
                for (field, destination, select) in [
                    ("time_x_shift_b1c_by_layer", &mut time, true),
                    ("channel_state_b1c_by_layer", &mut channel, false),
                ] {
                    let start = ProfileTimer::start(profile.is_some());
                    let (tensor, shared) = pack_state_layer(
                        &states,
                        |state| {
                            if select {
                                &state.time_x_shift_b1c_by_layer[layer]
                            } else {
                                &state.channel_state_b1c_by_layer[layer]
                            }
                        },
                        name,
                        field,
                        layer,
                        broadcast,
                        false,
                    )?;
                    destination.push(tensor);
                    if let Some(profile) = profile.as_deref_mut() {
                        record_state_pack(
                            profile,
                            shared,
                            name,
                            field,
                            states.len(),
                            start.elapsed_ns(),
                        );
                    }
                }
                wkv.push(
                    states
                        .iter()
                        .map(|state| &state.time_state_b1hkk_by_layer[layer])
                        .collect(),
                );
                if let Some(profile) = profile.as_deref_mut() {
                    profile.borrowed_wkv_layers += 1;
                    profile.borrowed_wkv_row_handles += states.len();
                }
            }
            output.time_shift.push(time);
            output.wkv_rows.push(wkv);
            output.channel_shift.push(channel);
        }
        Ok(output)
    }
}

pub(super) fn batch_module_layer_count(
    states: &[&NativeRnnModuleState],
    name: &str,
) -> Result<usize> {
    let first = states
        .first()
        .ok_or_else(|| candle_core::Error::msg(format!("{name} batch state is empty")))?;
    let layers = first.time_x_shift_b1c_by_layer.len();
    if first.time_state_b1hkk_by_layer.len() != layers
        || first.channel_state_b1c_by_layer.len() != layers
    {
        bail!("{name} recurrent state layer counts do not match");
    }
    for (index, state) in states.iter().enumerate() {
        if state.time_x_shift_b1c_by_layer.len() != layers
            || state.time_state_b1hkk_by_layer.len() != layers
            || state.channel_state_b1c_by_layer.len() != layers
        {
            bail!(
                "{name}[{index}] expected {layers} recurrent state layers, got {}, {}, and {}",
                state.time_x_shift_b1c_by_layer.len(),
                state.time_state_b1hkk_by_layer.len(),
                state.channel_state_b1c_by_layer.len()
            );
        }
    }
    Ok(layers)
}

#[cfg(test)]
mod borrowed_predict_state_tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn borrowed_inputs_keep_half_matrices_and_share_canonical_rows() -> Result<()> {
        let state = NativeRnnModuleState {
            time_x_shift_b1c_by_layer: vec![Tensor::zeros((1, 1, 2), DType::F16, &Device::Cpu)?],
            time_state_b1hkk_by_layer: vec![Tensor::zeros(
                (1, 1, 1, 2, 2),
                DType::F16,
                &Device::Cpu,
            )?],
            channel_state_b1c_by_layer: vec![Tensor::zeros((1, 1, 2), DType::F16, &Device::Cpu)?],
        };
        let mut profile = StateInputProfile::default();
        let inputs = BorrowedPredictState::from_modules(
            std::array::from_fn(|_| vec![&state, &state]),
            true,
            Some(&mut profile),
        )?;
        assert_eq!(profile.borrowed_wkv_layers, SRS_REVIEW_STATE_MODULES);
        assert_eq!(
            profile.borrowed_wkv_row_handles,
            SRS_REVIEW_STATE_MODULES * 2
        );
        for module in 0..SRS_REVIEW_STATE_MODULES {
            assert_eq!(inputs.time_shift[module][0].dtype(), DType::F32);
            assert_eq!(inputs.time_shift[module][0].dims(), [2, 1, 2]);
            assert_eq!(inputs.channel_shift[module][0].dtype(), DType::F32);
            for row in &inputs.wkv_rows[module][0] {
                assert_eq!(row.dtype(), DType::F16);
                assert_eq!(row.id(), state.time_state_b1hkk_by_layer[0].id());
            }
        }
        let invalid = NativeRnnModuleState {
            time_x_shift_b1c_by_layer: state.time_x_shift_b1c_by_layer.clone(),
            time_state_b1hkk_by_layer: Vec::new(),
            channel_state_b1c_by_layer: state.channel_state_b1c_by_layer.clone(),
        };
        for modules in [
            std::array::from_fn(|_| Vec::new()),
            std::array::from_fn(|_| vec![&invalid]),
            std::array::from_fn(|_| vec![&state, &invalid]),
        ] {
            assert!(BorrowedPredictState::from_modules(modules, true, None).is_err());
        }
        Ok(())
    }
}

pub(super) fn batched_module_state(
    states: &[&NativeRnnModuleState],
    name: &str,
    allow_short_burst_broadcast: bool,
    profile: Option<&mut StateInputProfile>,
) -> Result<(Vec<Tensor>, Vec<Tensor>, Vec<Tensor>)> {
    batched_module_state_with_half_loading(
        states,
        name,
        allow_short_burst_broadcast,
        profile,
        false,
    )
}

/// Prediction-only P7 candidate: widen half rows directly into the final
/// bounded FP32 batch, rather than allocating an intermediate half cat tensor.
pub(super) fn batched_module_state_with_half_loading(
    states: &[&NativeRnnModuleState],
    name: &str,
    allow_short_burst_broadcast: bool,
    mut profile: Option<&mut StateInputProfile>,
    direct_half: bool,
) -> Result<(Vec<Tensor>, Vec<Tensor>, Vec<Tensor>)> {
    let layer_count = batch_module_layer_count(states, name)?;

    let mut time_x_shift = Vec::with_capacity(layer_count);
    let mut time_state = Vec::with_capacity(layer_count);
    let mut channel_state = Vec::with_capacity(layer_count);
    let allow_short_burst_broadcast =
        allow_short_burst_broadcast && states.len() <= SHORT_BURST_BROADCAST_MAX_BATCH;
    for layer_index in 0..layer_count {
        let start = ProfileTimer::start(profile.is_some());
        let (packed_state, broadcasted) = pack_state_layer(
            states,
            |state| &state.time_x_shift_b1c_by_layer[layer_index],
            name,
            "time_x_shift_b1c_by_layer",
            layer_index,
            allow_short_burst_broadcast,
            direct_half,
        )?;
        time_x_shift.push(packed_state);
        if let Some(profile) = profile.as_deref_mut() {
            record_state_pack(
                profile,
                broadcasted,
                name,
                "time_x_shift_b1c_by_layer",
                states.len(),
                start.elapsed_ns(),
            );
        }

        let start = ProfileTimer::start(profile.is_some());
        let (packed_state, broadcasted) = pack_state_layer(
            states,
            |state| &state.time_state_b1hkk_by_layer[layer_index],
            name,
            "time_state_b1hkk_by_layer",
            layer_index,
            allow_short_burst_broadcast,
            direct_half,
        )?;
        time_state.push(packed_state);
        if let Some(profile) = profile.as_deref_mut() {
            record_state_pack(
                profile,
                broadcasted,
                name,
                "time_state_b1hkk_by_layer",
                states.len(),
                start.elapsed_ns(),
            );
        }

        let start = ProfileTimer::start(profile.is_some());
        let (packed_state, broadcasted) = pack_state_layer(
            states,
            |state| &state.channel_state_b1c_by_layer[layer_index],
            name,
            "channel_state_b1c_by_layer",
            layer_index,
            allow_short_burst_broadcast,
            direct_half,
        )?;
        channel_state.push(packed_state);
        if let Some(profile) = profile.as_deref_mut() {
            record_state_pack(
                profile,
                broadcasted,
                name,
                "channel_state_b1c_by_layer",
                states.len(),
                start.elapsed_ns(),
            );
        }
    }

    Ok((time_x_shift, time_state, channel_state))
}

/// One layer of `batched_module_state_with_half_loading`: the packed x-shift,
/// state and channel-shift batches of `layer_index`, by the same packing.
///
/// A schedule that interleaves the streams' layers packs each layer right
/// before its visit, so one layer's batch is live at a time instead of every
/// layer of every stream. The caller has checked the layer count
/// (`batch_module_layer_count`).
pub(super) fn batched_layer_state_with_half_loading(
    states: &[&NativeRnnModuleState],
    name: &str,
    layer_index: usize,
    allow_short_burst_broadcast: bool,
    direct_half: bool,
) -> Result<(Tensor, Tensor, Tensor)> {
    let allow_short_burst_broadcast =
        allow_short_burst_broadcast && states.len() <= SHORT_BURST_BROADCAST_MAX_BATCH;
    let (time_x_shift, _) = pack_state_layer(
        states,
        |state| &state.time_x_shift_b1c_by_layer[layer_index],
        name,
        "time_x_shift_b1c_by_layer",
        layer_index,
        allow_short_burst_broadcast,
        direct_half,
    )?;
    let (time_state, _) = pack_state_layer(
        states,
        |state| &state.time_state_b1hkk_by_layer[layer_index],
        name,
        "time_state_b1hkk_by_layer",
        layer_index,
        allow_short_burst_broadcast,
        direct_half,
    )?;
    let (channel_state, _) = pack_state_layer(
        states,
        |state| &state.channel_state_b1c_by_layer[layer_index],
        name,
        "channel_state_b1c_by_layer",
        layer_index,
        allow_short_burst_broadcast,
        direct_half,
    )?;
    Ok((time_x_shift, time_state, channel_state))
}

#[cfg(test)]
mod layer_pack_tests {
    use super::*;
    use candle_core::{DType, Device};

    fn module(seed: f32, dtype: DType, layers: usize) -> Result<NativeRnnModuleState> {
        let tensor = |shape: &[usize], offset: f32| -> Result<Tensor> {
            let count: usize = shape.iter().product();
            let values: Vec<f32> = (0..count).map(|i| seed + offset + i as f32 / 8.0).collect();
            Tensor::from_vec(values, shape, &Device::Cpu)?.to_dtype(dtype)
        };
        Ok(NativeRnnModuleState {
            time_x_shift_b1c_by_layer: (0..layers)
                .map(|layer| tensor(&[1, 1, 4], layer as f32))
                .collect::<Result<_>>()?,
            time_state_b1hkk_by_layer: (0..layers)
                .map(|layer| tensor(&[1, 1, 2, 2, 2], 10.0 + layer as f32))
                .collect::<Result<_>>()?,
            channel_state_b1c_by_layer: (0..layers)
                .map(|layer| tensor(&[1, 1, 4], 20.0 + layer as f32))
                .collect::<Result<_>>()?,
        })
    }

    fn bits(tensor: &Tensor) -> Result<(DType, Vec<usize>, Vec<u32>)> {
        let values = tensor
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Ok((
            tensor.dtype(),
            tensor.dims().to_vec(),
            values.into_iter().map(f32::to_bits).collect(),
        ))
    }

    #[test]
    fn one_layer_packs_as_that_layer_of_the_whole_module() -> Result<()> {
        for dtype in [DType::F32, DType::F16] {
            let a = module(0.0, dtype, 3)?;
            let b = module(100.0, dtype, 3)?;
            // rows of different entities, and rows of one entity (broadcast)
            for states in [vec![&a, &b, &a], vec![&a, &a]] {
                for direct_half in [false, true] {
                    for broadcast in [false, true] {
                        let whole = batched_module_state_with_half_loading(
                            &states,
                            "test",
                            broadcast,
                            None,
                            direct_half,
                        )?;
                        for layer in 0..3 {
                            let one = batched_layer_state_with_half_loading(
                                &states,
                                "test",
                                layer,
                                broadcast,
                                direct_half,
                            )?;
                            assert_eq!(bits(&one.0)?, bits(&whole.0[layer])?);
                            assert_eq!(bits(&one.1)?, bits(&whole.1[layer])?);
                            assert_eq!(bits(&one.2)?, bits(&whole.2[layer])?);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

fn record_state_pack(
    profile: &mut StateInputProfile,
    broadcasted: bool,
    module_name: &str,
    field_name: &str,
    input_tensors: usize,
    ns: u128,
) {
    if broadcasted {
        profile.record_broadcast(module_name, field_name, input_tensors, ns);
    } else {
        profile.record_cat(module_name, field_name, input_tensors, ns);
    }
}

fn pack_state_layer<F>(
    states: &[&NativeRnnModuleState],
    tensor: F,
    state_name: &str,
    field_name: &str,
    layer_index: usize,
    allow_short_burst_broadcast: bool,
    direct_half: bool,
) -> Result<(Tensor, bool)>
where
    F: Fn(&NativeRnnModuleState) -> &Tensor,
{
    let first = tensor(states[0]);
    if first.dims().first().copied() != Some(1) {
        bail!(
            "{state_name}.{field_name}[{layer_index}] expected first dimension 1, got {:?}",
            first.dims()
        );
    }
    let first_tail = &first.dims()[1..];
    let mut tensors = Vec::with_capacity(states.len());
    let mut all_same_tensor = allow_short_burst_broadcast;
    for (index, state) in states.iter().enumerate() {
        let value = tensor(state);
        if value.dims().first().copied() != Some(1) || &value.dims()[1..] != first_tail {
            bail!(
                "{state_name}[{index}].{field_name}[{layer_index}] expected shape [1, {:?}], got {:?}",
                first_tail,
                value.dims()
            );
        }
        if allow_short_burst_broadcast {
            all_same_tensor &= value.id() == first.id();
        }
        tensors.push(value);
    }
    if all_same_tensor {
        let mut dims = first.dims().to_vec();
        dims[0] = states.len();
        return Ok((
            first
                .to_dtype(candle_core::DType::F32)?
                .broadcast_as(dims)?,
            true,
        ));
    }
    if direct_half && first.dtype() == candle_core::DType::F16 {
        if field_name == "time_state_b1hkk_by_layer" && crate::ops::half_state_readout_enabled() {
            return Ok((Tensor::cat(&tensors, 0)?, false));
        }
        if let Some(packed) = pack_half_rows_direct(&tensors)? {
            return Ok((packed, false));
        }
    }
    Ok((
        Tensor::cat(&tensors, 0)?.to_dtype(candle_core::DType::F32)?,
        false,
    ))
}

/// Leave uncommon devices/strided rows to Candle. No expanded canonical
/// mirror or per-worker arena is retained; the returned batch is the one the
/// existing FP32 forward already needs.
fn pack_half_rows_direct(tensors: &[&Tensor]) -> Result<Option<Tensor>> {
    use candle_core::{DType, Storage};
    use half::slice::HalfFloatSliceExt;

    if tensors.iter().any(|tensor| {
        tensor.dtype() != DType::F16
            || !tensor.device().is_cpu()
            || tensor.layout().contiguous_offsets().is_none()
    }) {
        return Ok(None);
    }
    let first = tensors[0];
    let row_size = first.elem_count();
    if row_size == 0 {
        return Ok(None);
    }
    let count = row_size
        .checked_mul(tensors.len())
        .ok_or_else(|| candle_core::Error::msg("half prediction batch size overflow"))?;
    let mut values = vec![0.0f32; count];
    for (tensor, destination) in tensors.iter().zip(values.chunks_exact_mut(row_size)) {
        let (storage, layout) = tensor.storage_and_layout();
        let (start, end) = layout.contiguous_offsets().expect("checked contiguous row");
        let Storage::Cpu(storage) = &*storage else {
            return Ok(None);
        };
        let source = &storage.as_slice::<half::f16>()?[start..end];
        // half performs runtime F16C detection independently of AVX2 and has
        // portable fallback implementations. Widening is lossless.
        source.convert_to_f32_slice(destination);
    }
    let mut dims = first.dims().to_vec();
    dims[0] = tensors.len();
    Ok(Some(Tensor::from_vec(values, dims, first.device())?))
}

#[cfg(test)]
mod half_prediction_pack_tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn direct_half_pack_matches_candle_for_every_finite_half_value() -> Result<()> {
        let values = (0..=u16::MAX)
            .map(half::f16::from_bits)
            .filter(|value| value.is_finite())
            .collect::<Vec<_>>();
        let tensor = Tensor::from_vec(values.clone(), (1, values.len()), &Device::Cpu)?;
        let inputs = [&tensor, &tensor];
        let expected = Tensor::cat(&inputs, 0)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        let actual = pack_half_rows_direct(&inputs)?.unwrap().to_vec2::<f32>()?;
        for (a, b) in actual.iter().flatten().zip(expected.iter().flatten()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        Ok(())
    }

    #[test]
    fn direct_half_pack_handles_offsets_tails_and_falls_back_for_strides() -> Result<()> {
        let tensor = Tensor::from_vec(
            (0..32)
                .map(|i| half::f16::from_f32(i as f32 / 16.0))
                .collect::<Vec<_>>(),
            (1, 32),
            &Device::Cpu,
        )?;
        for length in 1..17 {
            let a = tensor.narrow(1, 3, length)?;
            let b = tensor.narrow(1, 5, length)?;
            let inputs = [&a, &b];
            assert_eq!(
                pack_half_rows_direct(&inputs)?.unwrap().to_vec2::<f32>()?,
                Tensor::cat(&inputs, 0)?
                    .to_dtype(DType::F32)?
                    .to_vec2::<f32>()?,
            );
        }
        let strided = tensor.reshape((4, 8))?.t()?;
        assert!(pack_half_rows_direct(&[&strided])?.is_none());
        let full = tensor.to_dtype(DType::F32)?;
        assert!(pack_half_rows_direct(&[&full])?.is_none());
        Ok(())
    }

    #[test]
    #[ignore = "manual isolated P7 packing benchmark"]
    fn benchmark_half_prediction_packing() -> Result<()> {
        use std::hint::black_box;
        use std::time::Instant;
        let rows = (0..96)
            .map(|row| {
                Tensor::from_vec(
                    (0..4096)
                        .map(|i| half::f16::from_f32((i + row) as f32 / 4096.0))
                        .collect::<Vec<_>>(),
                    (1, 4, 32, 32),
                    &Device::Cpu,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let inputs = rows.iter().collect::<Vec<_>>();
        for method in [
            "candle",
            "bulk-after-cat",
            "direct",
            "direct",
            "bulk-after-cat",
            "candle",
        ] {
            let start = Instant::now();
            for _ in 0..1000 {
                black_box(match method {
                    "direct" => pack_half_rows_direct(&inputs)?.unwrap(),
                    "bulk-after-cat" => {
                        // Diagnostic only: isolate bulk SIMD widening from
                        // eliminating the intermediate half concatenation.
                        let packed = Tensor::cat(&inputs, 0)?.reshape((1, 96 * 4096))?;
                        pack_half_rows_direct(&[&packed])?.unwrap()
                    }
                    _ => Tensor::cat(&inputs, 0)?.to_dtype(DType::F32)?,
                });
            }
            eprintln!("P7 pack method={method}: {:?} per 1000 batches; removed half temporary={} bytes per batch", start.elapsed(), if method == "direct" { 96 * 4096 * 2 } else { 0 });
        }
        Ok(())
    }
}

pub(crate) fn native_module_states_from_review_output(
    time_x_shift_b1c_by_module: Vec<Vec<Tensor>>,
    time_state_b1hkk_by_module: Vec<Vec<Tensor>>,
    channel_state_b1c_by_module: Vec<Vec<Tensor>>,
) -> Result<Vec<NativeRnnModuleState>> {
    if time_x_shift_b1c_by_module.len() != SRS_REVIEW_STATE_MODULES
        || time_state_b1hkk_by_module.len() != SRS_REVIEW_STATE_MODULES
        || channel_state_b1c_by_module.len() != SRS_REVIEW_STATE_MODULES
    {
        bail!(
            "native recurrent state expected {SRS_REVIEW_STATE_MODULES} module states, got {}, {}, and {}",
            time_x_shift_b1c_by_module.len(),
            time_state_b1hkk_by_module.len(),
            channel_state_b1c_by_module.len()
        );
    }

    time_x_shift_b1c_by_module
        .into_iter()
        .zip(time_state_b1hkk_by_module)
        .zip(channel_state_b1c_by_module)
        .enumerate()
        .map(
            |(module_index, ((time_x_shift, time_state), channel_state))| {
                native_module_state_from_parts(
                    time_x_shift,
                    time_state,
                    channel_state,
                    &format!("review_state[{module_index}]"),
                )
            },
        )
        .collect()
}

pub(crate) fn native_module_state_from_parts(
    time_x_shift_b1c_by_layer: Vec<Tensor>,
    time_state_b1hkk_by_layer: Vec<Tensor>,
    channel_state_b1c_by_layer: Vec<Tensor>,
    name: &str,
) -> Result<NativeRnnModuleState> {
    if time_x_shift_b1c_by_layer.len() != time_state_b1hkk_by_layer.len()
        || time_x_shift_b1c_by_layer.len() != channel_state_b1c_by_layer.len()
    {
        bail!(
            "{name} expected time x-shift, time recurrent, and channel state layer counts to match, got {}, {}, and {}",
            time_x_shift_b1c_by_layer.len(),
            time_state_b1hkk_by_layer.len(),
            channel_state_b1c_by_layer.len()
        );
    }
    Ok(NativeRnnModuleState {
        time_x_shift_b1c_by_layer,
        time_state_b1hkk_by_layer,
        channel_state_b1c_by_layer,
    })
}

pub(crate) fn native_module_state_to_py(state: &NativeRnnModuleState) -> Result<EntityStatePy> {
    Ok((
        tensor_vec_to_vec3(state.time_x_shift_b1c_by_layer.clone())?,
        tensor_vec_to_vec5(state.time_state_b1hkk_by_layer.clone())?,
        tensor_vec_to_vec3(state.channel_state_b1c_by_layer.clone())?,
    ))
}

pub(crate) fn native_state_map_to_pydict<'py>(
    py: Python<'py>,
    states: &BTreeMap<i64, NativeRnnModuleState>,
) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new_bound(py);
    for (id, state) in states {
        dict.set_item(
            *id,
            native_module_state_to_py(state).map_err(py_value_error)?,
        )?;
    }
    Ok(dict.unbind())
}

pub(crate) fn py_state_map_from_snapshot(
    snapshot: &Bound<'_, PyMapping>,
    field: &str,
) -> PyResult<BTreeMap<i64, NativeRnnModuleState>> {
    if !snapshot.contains(field)? {
        return Err(py_value_error(format!(
            "recurrent state snapshot is missing '{field}'"
        )));
    }
    let value = snapshot.get_item(field)?;
    let mapping = value.downcast::<PyMapping>()?;
    let mut states = BTreeMap::new();
    for item in mapping.items()?.iter()? {
        let item = item?;
        let item = item.downcast::<PyTuple>()?;
        let id = parse_i64_py(&item.get_item(0)?, field)?;
        let state = py_entity_state_from_any(&item.get_item(1)?, field)?;
        states.insert(id, state);
    }
    Ok(states)
}

pub(crate) fn py_optional_entity_state_from_snapshot(
    snapshot: &Bound<'_, PyMapping>,
    field: &str,
) -> PyResult<Option<NativeRnnModuleState>> {
    if !snapshot.contains(field)? {
        return Err(py_value_error(format!(
            "recurrent state snapshot is missing '{field}'"
        )));
    }
    let value = snapshot.get_item(field)?;
    if value.is_none() {
        return Ok(None);
    }
    py_entity_state_from_any(&value, field).map(Some)
}

fn py_entity_state_from_any(
    value: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<NativeRnnModuleState> {
    let (time_x, time_recurrent, channel): EntityStatePy = value.extract()?;
    let time_x = tensor_vec_from_3d(time_x, &format!("{name}.time_x_shift_b1c_by_layer"))
        .map_err(py_value_error)?;
    let time_recurrent =
        tensor_vec_from_5d(time_recurrent, &format!("{name}.time_state_b1hkk_by_layer"))
            .map_err(py_value_error)?;
    let channel = tensor_vec_from_3d(channel, &format!("{name}.channel_state_b1c_by_layer"))
        .map_err(py_value_error)?;
    native_module_state_from_parts(time_x, time_recurrent, channel, name).map_err(py_value_error)
}

fn parse_i64_py(value: &Bound<'_, PyAny>, field: &str) -> PyResult<i64> {
    value
        .extract::<i64>()
        .map_err(|_| py_value_error(format!("recurrent state '{field}' keys must be integers")))
}
