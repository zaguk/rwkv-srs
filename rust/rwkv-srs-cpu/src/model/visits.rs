//! Row execution over a schedule of visits, for rating networks whose
//! streams are interleaved (V3o).
//!
//! A visit is one layer of one stream applied to a model row. The row's
//! working vector goes from visit to visit. Each stream keeps its own value
//! residual `v0` from its layer 0 for its later layers, so it is held per
//! stream between visits. A query row reads each entity's memory and writes
//! none. An answer row yields the next memory of every stream, and the
//! streams commit together.
//!
//! The layers are V1's own (`rwkv_layer_forward_profiled` and its read-only
//! twin): nothing about a layer differs from V1 and V2o. Only the order of
//! the layers does, and it comes from `SrsRwkvRnnWeights::visits`.

use super::runtime::{
    oracle_borrowed_wkv_enabled, probabilities_from_logits, probability_from_logits,
    tensor_from_feature_vector, with_rayon_threads, PREDICT_MANY_LIGHTNING_PARALLEL_MIN_ROWS,
};
use super::state::{
    batch_module_layer_count, batched_layer_state_with_half_loading, existing_state,
    native_module_state_from_parts, BorrowedPredictState,
};
use super::time_mixer::with_predict_many_lightning_approximations_for;
use super::*;
use crate::weights::{StreamKind, StreamLayout};

/// The entities one model row belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowEntities {
    /// Card, note, deck and preset keys.
    pub(crate) ids: ReviewIds,
    /// The creation block's key.
    pub(crate) block: i64,
}

impl RowEntities {
    /// The row's entity key in a stream (`None` for the user stream, which
    /// has one entity).
    pub(crate) fn key(&self, kind: StreamKind) -> Option<i64> {
        match kind {
            StreamKind::Card => Some(self.ids.0),
            StreamKind::Note => Some(self.ids.1),
            StreamKind::Deck => Some(self.ids.2),
            StreamKind::Preset => Some(self.ids.3),
            StreamKind::Block => Some(self.block),
            StreamKind::User => None,
        }
    }
}

/// Streams whose stored memory follows `state_precision` (card and note as
/// in V1, and the block stream with them).
pub(crate) fn stream_uses_state_precision(kind: StreamKind) -> bool {
    matches!(
        kind,
        StreamKind::Card | StreamKind::Note | StreamKind::Block
    )
}

fn stream_state_name(kind: StreamKind) -> &'static str {
    match kind {
        StreamKind::Card => "card_states",
        StreamKind::Deck => "deck_states",
        StreamKind::Note => "note_states",
        StreamKind::Block => "block_states",
        StreamKind::Preset => "preset_states",
        StreamKind::User => "global_state",
    }
}

impl NativeRnn {
    pub(super) fn stream_map(
        &self,
        kind: StreamKind,
    ) -> Option<&BTreeMap<i64, NativeRnnModuleState>> {
        match kind {
            StreamKind::Card => Some(&self.card_states),
            StreamKind::Note => Some(&self.note_states),
            StreamKind::Deck => Some(&self.deck_states),
            StreamKind::Preset => Some(&self.preset_states),
            StreamKind::Block => Some(&self.block_states),
            StreamKind::User => None,
        }
    }

    /// The stored memory of the row's entity in each stream, in stream order.
    pub(super) fn stream_states(
        &self,
        layout: &StreamLayout,
        row: RowEntities,
    ) -> Vec<Option<&NativeRnnModuleState>> {
        layout
            .kinds
            .iter()
            .map(|&kind| match (self.stream_map(kind), row.key(kind)) {
                (Some(map), Some(key)) => map.get(&key),
                _ => self.global_state.as_ref(),
            })
            .collect()
    }

    /// The stored memory of every row's entity in every stream, in stream
    /// order. Every entity must have memory.
    fn batch_stream_states<'a>(
        &'a self,
        layout: &StreamLayout,
        rows: &[RowEntities],
    ) -> Result<Vec<(Vec<&'a NativeRnnModuleState>, &'static str)>> {
        layout
            .kinds
            .iter()
            .map(|&kind| {
                let name = stream_state_name(kind);
                let states = rows
                    .iter()
                    .map(|row| match (self.stream_map(kind), row.key(kind)) {
                        (Some(map), Some(key)) => existing_state(map, key, name),
                        _ => self.global_state.as_ref().ok_or_else(|| {
                            candle_core::Error::msg("missing global recurrent state")
                        }),
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok((states, name))
            })
            .collect()
    }

    /// Whether every entity of the row has stored memory.
    pub(super) fn has_stream_states(&self, layout: &StreamLayout, row: RowEntities) -> bool {
        self.stream_states(layout, row).iter().all(Option::is_some)
    }

    /// Commit an answer row: the next memory of every stream, together.
    pub(super) fn store_stream_states(
        &mut self,
        layout: &StreamLayout,
        row: RowEntities,
        states: Vec<NativeRnnModuleState>,
    ) -> Result<()> {
        if states.len() != layout.kinds.len() {
            bail!(
                "an answer row yields one state per stream: expected {}, got {}",
                layout.kinds.len(),
                states.len()
            );
        }
        // Convert everything before publishing anything: storing as FP16
        // refuses a value outside its range.
        let mut stored = Vec::with_capacity(states.len());
        for (&kind, state) in layout.kinds.iter().zip(states) {
            stored.push(if stream_uses_state_precision(kind) {
                state.stored(self.state_precision)?
            } else {
                state
            });
        }
        for (&kind, state) in layout.kinds.iter().zip(stored) {
            match (kind, row.key(kind)) {
                (StreamKind::Card, Some(key)) => {
                    self.flat_cpu_state.card_states.remove(&key);
                    self.card_states.insert(key, state);
                }
                (StreamKind::Note, Some(key)) => {
                    self.flat_cpu_state.note_states.remove(&key);
                    self.note_states.insert(key, state);
                }
                (StreamKind::Deck, Some(key)) => {
                    self.flat_cpu_state.deck_states.remove(&key);
                    self.deck_states.insert(key, state);
                }
                (StreamKind::Preset, Some(key)) => {
                    self.flat_cpu_state.preset_states.remove(&key);
                    self.preset_states.insert(key, state);
                }
                (StreamKind::Block, Some(key)) => {
                    self.block_states.insert(key, state);
                }
                _ => {
                    self.flat_cpu_state.global_state = None;
                    self.global_state = Some(state);
                }
            }
        }
        // A resident GPU predictor follows the answer, as after V1's
        // (`store_review_states`).
        let block = layout.stream(StreamKind::Block).map(|_| row.block);
        self.sync_gpu_row_states(row.ids, block)
            .map_err(|error| candle_core::Error::msg(error.to_string()))
    }
}

/// One layer's memory of an entity, as the layer functions take it.
fn layer_memory(
    state: Option<&NativeRnnModuleState>,
    layer: usize,
) -> (Option<(&Tensor, &Tensor)>, Option<&Tensor>) {
    match state {
        Some(state) => (
            Some((
                &state.time_x_shift_b1c_by_layer[layer],
                &state.time_state_b1hkk_by_layer[layer],
            )),
            Some(&state.channel_state_b1c_by_layer[layer]),
        ),
        None => (None, None),
    }
}

fn validate_stream_states(
    weights: &SrsRwkvRnnWeights,
    states: &[Option<&NativeRnnModuleState>],
) -> Result<()> {
    if states.len() != weights.rwkv_modules.len() {
        bail!(
            "a row needs one state slot per stream: expected {}, got {}",
            weights.rwkv_modules.len(),
            states.len()
        );
    }
    for (stream, (module, state)) in weights.rwkv_modules.iter().zip(states).enumerate() {
        let Some(state) = state else { continue };
        let layers = module.blocks.len();
        if state.time_x_shift_b1c_by_layer.len() != layers
            || state.time_state_b1hkk_by_layer.len() != layers
            || state.channel_state_b1c_by_layer.len() != layers
        {
            bail!("stream {stream} state does not have the stream's {layers} layers");
        }
    }
    Ok(())
}

/// The value residual of every stream before its layer 0: zeros, as a whole
/// stack starts from in V1.
fn initial_v0(streams: usize, x_bc: &Tensor) -> Result<Vec<Tensor>> {
    let (batch, channels) = x_bc.dims2()?;
    (0..streams)
        .map(|_| Tensor::zeros((batch, channels), DType::F32, x_bc.device()))
        .collect()
}

/// Query rows: the rating logits, reading every stream's memory and writing
/// none.
pub(super) fn visits_predict_forward_profiled(
    weights: &SrsRwkvRnnWeights,
    card_features: &Tensor,
    states: &[Option<&NativeRnnModuleState>],
    mut profile: Option<&mut ForwardProfile>,
) -> Result<Tensor> {
    validate_stream_states(weights, states)?;
    let centered_norm = scalar_oracle_centered_norm(card_features)?;
    crate::ops::with_centered_layer_norm(centered_norm, || {
        let mut x_bc =
            features2card_forward_profiled(&weights.features2card, card_features, &mut profile)?;
        let mut v0_by_stream = initial_v0(weights.rwkv_modules.len(), &x_bc)?;
        for &(stream, layer) in &weights.visits {
            let (time_state, channel_state) = layer_memory(states[stream], layer);
            let (next_x_bc, next_v0_bc) = rwkv_layer_predict_forward_profiled(
                &weights.rwkv_modules[stream].blocks[layer],
                &x_bc,
                &v0_by_stream[stream],
                time_state,
                channel_state,
                profile.as_deref_mut(),
            )?;
            x_bc = next_x_bc;
            v0_by_stream[stream] = next_v0_bc;
        }
        let x = layer_norm(&x_bc, &weights.prehead_norm)?;
        let x_p = linear_profiled(&x, &weights.head_p, &mut profile)?.relu()?;
        linear_profiled(&x_p, &weights.p_linear, &mut profile)
    })
}

/// A batch of query rows whose entities all have memory: the rating logits.
/// V1's batched observational path in visit order: the small shift tensors
/// are packed per batch, and the state matrices are read where they are.
pub(super) fn visits_predict_forward_borrowed(
    weights: &SrsRwkvRnnWeights,
    card_features: &Tensor,
    state: &BorrowedPredictState<'_>,
    mut profile: Option<&mut ForwardProfile>,
) -> Result<Tensor> {
    let streams = weights.rwkv_modules.len();
    if state.time_shift.len() != streams
        || state.wkv_rows.len() != streams
        || state.channel_shift.len() != streams
    {
        bail!("a batch needs the memory of each of the {streams} streams");
    }
    for (stream, module) in weights.rwkv_modules.iter().enumerate() {
        let layers = module.blocks.len();
        if state.time_shift[stream].len() != layers
            || state.wkv_rows[stream].len() != layers
            || state.channel_shift[stream].len() != layers
        {
            bail!("stream {stream} batch memory does not have the stream's {layers} layers");
        }
    }
    let mut x_bc =
        features2card_forward_profiled(&weights.features2card, card_features, &mut profile)?;
    let mut v0_by_stream = initial_v0(streams, &x_bc)?;
    for &(stream, layer) in &weights.visits {
        let (next_x_bc, next_v0_bc) = rwkv_layer_predict_forward_profiled_with_rows(
            &weights.rwkv_modules[stream].blocks[layer],
            &x_bc,
            &v0_by_stream[stream],
            None,
            Some(&state.channel_shift[stream][layer]),
            Some((
                &state.time_shift[stream][layer],
                state.wkv_rows[stream][layer].as_slice(),
            )),
            profile.as_deref_mut(),
        )?;
        x_bc = next_x_bc;
        v0_by_stream[stream] = next_v0_bc;
    }
    let x = layer_norm(&x_bc, &weights.prehead_norm)?;
    let x_p = linear_profiled(&x, &weights.head_p, &mut profile)?.relu()?;
    linear_profiled(&x_p, &weights.p_linear, &mut profile)
}

/// A batch of query rows over packed state, in visit order: the rating
/// logits. `state_for_visit(stream, layer)` gives the packed x-shift, state
/// and channel-shift batches of one layer. It is called right before that
/// layer's visit, so one layer's batch is live at a time.
fn visits_predict_forward_packed<F>(
    weights: &SrsRwkvRnnWeights,
    card_features: &Tensor,
    mut state_for_visit: F,
) -> Result<Tensor>
where
    F: FnMut(usize, usize) -> Result<(Tensor, Tensor, Tensor)>,
{
    let mut profile = None;
    let mut x_bc =
        features2card_forward_profiled(&weights.features2card, card_features, &mut profile)?;
    let mut v0_by_stream = initial_v0(weights.rwkv_modules.len(), &x_bc)?;
    for &(stream, layer) in &weights.visits {
        let (time_shift, time_state, channel_shift) = state_for_visit(stream, layer)?;
        let (next_x_bc, next_v0_bc) = rwkv_layer_predict_forward_profiled(
            &weights.rwkv_modules[stream].blocks[layer],
            &x_bc,
            &v0_by_stream[stream],
            Some((&time_shift, &time_state)),
            Some(&channel_shift),
            None,
        )?;
        x_bc = next_x_bc;
        v0_by_stream[stream] = next_v0_bc;
    }
    let x = layer_norm(&x_bc, &weights.prehead_norm)?;
    let x_p = linear_profiled(&x, &weights.head_p, &mut profile)?.relu()?;
    linear_profiled(&x_p, &weights.p_linear, &mut profile)
}

/// Unclamped probabilities of one batch whose entities all have memory, over
/// packed state.
///
/// - `lightning`: the Fast path, V1's lightning batch in visit order. The
///   streams stored at the runtime's state precision widen half rows
///   directly, as V1's card and note streams do.
/// - otherwise: V1's readable batch over packed state, for an Oracle call
///   under the Fast kernels, where the state matrices cannot be read in
///   place.
///
/// The packing is V1's, one layer at a time: each layer's batch is packed
/// right before its visit. Packing every layer of every stream before the
/// first visit keeps all of them live per batch, which is slower once
/// several threads predict.
fn predict_batch_visits_packed(
    rnn: &NativeRnn,
    weights: &SrsRwkvRnnWeights,
    features: &Tensor,
    rows: &[RowEntities],
    lightning: bool,
) -> Result<Vec<f64>> {
    let direct_half = lightning && rnn.direct_half_prediction_packing_enabled();
    let streams = rnn.batch_stream_states(weights.layout, rows)?;
    if streams.len() != weights.rwkv_modules.len() {
        bail!(
            "a batch needs the memory of each of the {} streams",
            weights.rwkv_modules.len()
        );
    }
    for (stream, ((states, name), module)) in streams.iter().zip(&weights.rwkv_modules).enumerate()
    {
        let layers = batch_module_layer_count(states, name)?;
        if layers != module.blocks.len() {
            bail!(
                "stream {stream} batch memory has {layers} layers, the stream has {}",
                module.blocks.len()
            );
        }
    }
    let state_for_visit = |stream: usize, layer: usize| {
        let (states, name) = &streams[stream];
        batched_layer_state_with_half_loading(
            states,
            name,
            layer,
            true,
            direct_half && stream_uses_state_precision(weights.layout.kinds[stream]),
        )
    };
    let logits = crate::ops::with_fast_layer_norm(rows.len() > 1, || {
        if lightning {
            with_predict_many_lightning_approximations_for(weights.exact_fast_time_decay, || {
                with_lightning_recurrence_approximations(|| {
                    visits_predict_forward_packed(weights, features, state_for_visit)
                })
            })
        } else {
            visits_predict_forward_packed(weights, features, state_for_visit)
        }
    })?;
    let values = probabilities_from_logits(&logits)?;
    if values.len() != rows.len() {
        bail!(
            "batched predict returned {} probabilities for {} rows",
            values.len(),
            rows.len()
        );
    }
    Ok(values)
}

/// Answer rows: the next memory of every stream, in stream order.
pub(super) fn visits_forward_profiled(
    weights: &SrsRwkvRnnWeights,
    card_features: &Tensor,
    states: &[Option<&NativeRnnModuleState>],
    mut profile: Option<&mut ForwardProfile>,
) -> Result<Vec<NativeRnnModuleState>> {
    validate_stream_states(weights, states)?;
    let mut x_bc =
        features2card_forward_profiled(&weights.features2card, card_features, &mut profile)?;
    let mut v0_by_stream = initial_v0(weights.rwkv_modules.len(), &x_bc)?;
    let mut next: Vec<(Vec<Tensor>, Vec<Tensor>, Vec<Tensor>)> = weights
        .rwkv_modules
        .iter()
        .map(|module| {
            let layers = module.blocks.len();
            (
                Vec::with_capacity(layers),
                Vec::with_capacity(layers),
                Vec::with_capacity(layers),
            )
        })
        .collect();
    for &(stream, layer) in &weights.visits {
        if next[stream].0.len() != layer {
            bail!("the visit schedule does not run stream {stream}'s layers in order");
        }
        let (time_state, channel_state) = layer_memory(states[stream], layer);
        let (next_x_bc, next_v0_bc, time_x_shift, time_recurrent, channel_shift) =
            rwkv_layer_forward_profiled(
                &weights.rwkv_modules[stream].blocks[layer],
                &x_bc,
                &v0_by_stream[stream],
                time_state,
                channel_state,
                profile.as_deref_mut(),
            )?;
        x_bc = next_x_bc;
        v0_by_stream[stream] = next_v0_bc;
        next[stream].0.push(time_x_shift);
        next[stream].1.push(time_recurrent);
        next[stream].2.push(channel_shift);
    }
    next.into_iter()
        .zip(&weights.rwkv_modules)
        .enumerate()
        .map(
            |(stream, ((time_x_shift, time_recurrent, channel_shift), module))| {
                if time_x_shift.len() != module.blocks.len() {
                    bail!("the visit schedule does not cover every layer of stream {stream}");
                }
                native_module_state_from_parts(
                    time_x_shift,
                    time_recurrent,
                    channel_shift,
                    &format!("stream_state[{stream}]"),
                )
            },
        )
        .collect()
}

/// P(recall) of one query row through the readable path, unclamped.
pub(super) fn predict_row_probability_visits(
    rnn: &NativeRnn,
    model_weights: &SrsRwkvRnnWeights,
    predict_features: Vec<f32>,
    row: RowEntities,
    num_threads: Option<usize>,
) -> PyResult<f64> {
    let predict_features =
        tensor_from_feature_vector(predict_features, "predict_features").map_err(py_value_error)?;
    let states = rnn.stream_states(model_weights.layout, row);
    let logits = with_rayon_threads(num_threads, || {
        visits_predict_forward_profiled(model_weights, &predict_features, &states, None)
            .map_err(py_value_error)
    })?;
    probability_from_logits(&logits).map_err(py_value_error)
}

/// Observational probabilities of encoded query rows (`width` values per
/// row), unclamped, in row order.
///
/// Rows whose entities all have memory are batched, `batch_size` at a time.
/// The rows at the ascending indices `without_state` take the row path: a
/// card moved to a note, deck or preset that no committed row has reached
/// yet, where a missing memory is an empty one.
///
/// - Oracle (`fast` unset): V1's readable `predict_many` batches. A batch of
///   one row takes the row path, and then equals scalar prediction bit for
///   bit.
/// - Fast: V1's lightning batches, in parallel for a large call, under the
///   conditions of V1's `predict_many`.
#[allow(clippy::too_many_arguments)]
pub(super) fn predict_rows_visits(
    rnn: &NativeRnn,
    model_weights: &SrsRwkvRnnWeights,
    features: &[f32],
    width: usize,
    rows: &[RowEntities],
    without_state: &[usize],
    batch_size: usize,
    num_threads: Option<usize>,
    fast: bool,
) -> PyResult<Vec<f64>> {
    if features.len() != rows.len() * width || batch_size == 0 {
        return Err(py_value_error(
            "query rows, their entities and the batch size must agree",
        ));
    }
    let row_features = |row: usize| features[row * width..(row + 1) * width].to_vec();
    let single = |row: usize| {
        predict_row_probability_visits(
            rnn,
            model_weights,
            row_features(row),
            rows[row],
            num_threads,
        )
    };
    let mut probabilities = vec![f64::NAN; rows.len()];
    let mut batched = Vec::with_capacity(rows.len());
    let mut skipped = without_state.iter().copied().peekable();
    for row in 0..rows.len() {
        if skipped.peek() == Some(&row) {
            skipped.next();
            probabilities[row] = single(row)?;
        } else {
            batched.push(row);
        }
    }
    let batch_of = |chunk: &[usize]| -> PyResult<(Tensor, Vec<RowEntities>)> {
        let mut values = Vec::with_capacity(chunk.len() * width);
        for &row in chunk {
            values.extend_from_slice(&features[row * width..(row + 1) * width]);
        }
        let batch =
            Tensor::from_vec(values, (chunk.len(), width), &Device::Cpu).map_err(py_value_error)?;
        Ok((batch, chunk.iter().map(|&row| rows[row]).collect()))
    };
    if fast {
        let lightning = |chunk: &[usize]| -> PyResult<Vec<f64>> {
            let (batch, entities) = batch_of(chunk)?;
            predict_batch_visits_packed(rnn, model_weights, &batch, &entities, true)
                .map_err(py_value_error)
        };
        let parallel = batched.len() >= PREDICT_MANY_LIGHTNING_PARALLEL_MIN_ROWS
            && batched.len() > batch_size
            && num_threads != Some(1)
            && predict_many_lightning_parallel_batches_enabled();
        let values = if parallel {
            use rayon::prelude::*;
            with_rayon_threads(num_threads, || {
                batched
                    .par_chunks(batch_size)
                    .map(lightning)
                    .collect::<PyResult<Vec<_>>>()
            })?
        } else {
            batched
                .chunks(batch_size)
                .map(|chunk| with_rayon_threads(num_threads, || lightning(chunk)))
                .collect::<PyResult<Vec<_>>>()?
        };
        for (&row, value) in batched.iter().zip(values.into_iter().flatten()) {
            probabilities[row] = value;
        }
        return Ok(probabilities);
    }
    // The state matrices are read where they are, except under the Fast
    // kernels' packed scratch paths: there the batch is packed, as V1's is.
    let borrow = oracle_borrowed_wkv_enabled();
    for chunk in batched.chunks(batch_size) {
        if chunk.len() == 1 {
            probabilities[chunk[0]] = single(chunk[0])?;
            continue;
        }
        let (batch, entities) = batch_of(chunk)?;
        let values = if borrow {
            let state = rnn
                .batch_stream_states(model_weights.layout, &entities)
                .and_then(|modules| BorrowedPredictState::from_named_modules(modules, true, None))
                .map_err(py_value_error)?;
            let logits = with_rayon_threads(num_threads, || {
                crate::ops::with_fast_layer_norm(true, || {
                    visits_predict_forward_borrowed(model_weights, &batch, &state, None)
                })
                .map_err(py_value_error)
            })?;
            probabilities_from_logits(&logits).map_err(py_value_error)?
        } else {
            with_rayon_threads(num_threads, || {
                predict_batch_visits_packed(rnn, model_weights, &batch, &entities, false)
                    .map_err(py_value_error)
            })?
        };
        if values.len() != chunk.len() {
            return Err(py_value_error(format!(
                "batched predict returned {} probabilities for {} rows",
                values.len(),
                chunk.len()
            )));
        }
        for (&row, value) in chunk.iter().zip(values) {
            probabilities[row] = value;
        }
    }
    Ok(probabilities)
}

/// Advance every stream past one answer row through the readable path.
pub(super) fn process_row_visits(
    rnn: &mut NativeRnn,
    model_weights: &SrsRwkvRnnWeights,
    process_features: Vec<f32>,
    row: RowEntities,
    num_threads: Option<usize>,
) -> PyResult<()> {
    let process_features =
        tensor_from_feature_vector(process_features, "process_features").map_err(py_value_error)?;
    let next = {
        let states = rnn.stream_states(model_weights.layout, row);
        with_rayon_threads(num_threads, || {
            visits_forward_profiled(model_weights, &process_features, &states, None)
                .map_err(py_value_error)
        })?
    };
    rnn.store_stream_states(model_weights.layout, row, next)
        .map_err(py_value_error)
}

/// Qualification hook (not public API): replay encoded V3o rows through the
/// readable path, row by row, and return the query-row probabilities.
/// `keys` holds card, note, deck, preset and block keys per row.
#[pyfunction]
pub(crate) fn v3o_qualification_oracle(
    model_path: std::path::PathBuf,
    encoded: &[u8],
    keys: Vec<i64>,
    is_query: Vec<bool>,
) -> PyResult<Vec<f64>> {
    use crate::v2o::ENCODED_WIDTH;
    let mut rnn = NativeRnn::from_checkpoint(model_path).map_err(py_value_error)?;
    if rnn.model_version() != ModelVersion::V3o {
        return Err(py_value_error(
            "the qualification oracle requires a V3o model",
        ));
    }
    let weights = rnn.v1_weights_handle();
    let values: &[f32] = bytemuck::try_cast_slice(encoded)
        .map_err(|_| py_value_error("encoded rows must be little-endian float32"))?;
    let rows = is_query.len();
    if values.len() != rows * ENCODED_WIDTH || keys.len() != rows * 5 {
        return Err(py_value_error(
            "encoded rows, keys and query flags must align",
        ));
    }
    let mut probabilities = Vec::new();
    for row in 0..rows {
        let features = values[row * ENCODED_WIDTH..(row + 1) * ENCODED_WIDTH].to_vec();
        let k = &keys[row * 5..row * 5 + 5];
        let entities = RowEntities {
            ids: (k[0], k[1], k[2], k[3]),
            block: k[4],
        };
        if is_query[row] {
            let p = predict_row_probability_visits(&rnn, &weights, features, entities, None)?;
            probabilities.push(v2o_runtime::clamp_v2o_probability(p));
        } else {
            process_row_visits(&mut rnn, &weights, features, entities, None)?;
        }
    }
    Ok(probabilities)
}

#[cfg(test)]
mod tests {
    use super::super::runtime::{predict_feature_row_probability, process_features_with_state};
    use super::*;
    use crate::v2o::ENCODED_WIDTH;
    use std::path::Path;

    fn fixture(relative: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/models")
            .join(relative)
    }

    /// Deterministic rows: features in [-1, 1) and a few entities that share
    /// notes, decks and presets, so every stream sees both new and old
    /// memory. A query row comes before most answers.
    fn fabricated_rows(rows: usize) -> Vec<(Vec<f32>, ReviewIds, bool)> {
        let mut seed = 0x243f_6a88_85a3_08d3_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        };
        let mut out = Vec::new();
        for row in 0..rows {
            let card = ((row * 5) % 11) as i64;
            let ids = (
                1_000 + card,
                2_000 + card / 2,
                3_000 + card % 3,
                4_000 + card % 2,
            );
            if row % 4 != 3 {
                out.push(((0..ENCODED_WIDTH).map(|_| next()).collect(), ids, true));
            }
            out.push(((0..ENCODED_WIDTH).map(|_| next()).collect(), ids, false));
        }
        out
    }

    fn bits(tensor: &Tensor) -> Vec<u32> {
        tensor
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    fn state_bits(state: &NativeRnnModuleState) -> Vec<Vec<u32>> {
        state
            .time_x_shift_b1c_by_layer
            .iter()
            .chain(&state.time_state_b1hkk_by_layer)
            .chain(&state.channel_state_b1c_by_layer)
            .map(bits)
            .collect()
    }

    fn map_bits(map: &BTreeMap<i64, NativeRnnModuleState>) -> Vec<(i64, Vec<Vec<u32>>)> {
        map.iter()
            .map(|(key, state)| (*key, state_bits(state)))
            .collect()
    }

    /// The visit executor differs from V1's and V2o's row path only in the
    /// order of the layers. Given V2o's weights, whose layout is one stack
    /// after another, it must therefore be that path bit for bit: every
    /// probability and every stored state value.
    #[test]
    fn stacked_schedule_is_the_stack_executor_bit_for_bit() {
        for model in [
            "rwkv-p-v2o/model/v2o-w1-9000.safetensors",
            "rwkv-p-v2o-e15/model/v2o-w1-9000e15.safetensors",
        ] {
            let mut stack = NativeRnn::from_checkpoint(fixture(model)).unwrap();
            let mut visits = NativeRnn::from_checkpoint(fixture(model)).unwrap();
            let weights = stack.v1_weights_handle();
            assert_eq!(weights.layout, &crate::weights::STACKED_FIVE_STREAMS);
            let mut deterministic = FeatureState::default();
            let mut queries = 0;
            for (features, ids, is_query) in fabricated_rows(48) {
                let row = RowEntities { ids, block: 0 };
                if is_query {
                    let expected = predict_feature_row_probability(
                        &stack,
                        &weights,
                        features.clone(),
                        ids,
                        PredictManyForwardMode::Oracle,
                        None,
                        &mut None,
                    )
                    .unwrap();
                    let actual =
                        predict_row_probability_visits(&visits, &weights, features, row, None)
                            .unwrap();
                    assert_eq!(expected.to_bits(), actual.to_bits(), "{model}");
                    queries += 1;
                } else {
                    process_features_with_state(
                        &mut stack,
                        &weights,
                        &mut deterministic,
                        features.clone(),
                        None,
                        ids,
                        false,
                        None,
                        &mut None,
                    )
                    .unwrap();
                    process_row_visits(&mut visits, &weights, features, row, None).unwrap();
                }
            }
            assert!(queries > 30);
            assert_eq!(map_bits(&stack.card_states), map_bits(&visits.card_states));
            assert_eq!(map_bits(&stack.note_states), map_bits(&visits.note_states));
            assert_eq!(map_bits(&stack.deck_states), map_bits(&visits.deck_states));
            assert_eq!(
                map_bits(&stack.preset_states),
                map_bits(&visits.preset_states)
            );
            assert_eq!(
                state_bits(stack.global_state.as_ref().unwrap()),
                state_bits(visits.global_state.as_ref().unwrap())
            );
            assert!(visits.block_states.is_empty());
        }
    }

    /// V3o's rows: a query writes nothing; an answer advances all six
    /// streams, the block stream under the block's key.
    #[test]
    fn v3o_rows_commit_all_six_streams_and_queries_none() {
        let mut rnn =
            NativeRnn::from_checkpoint(fixture("rwkv-p-v3o/model/v3o-acd-sym-w1-9900.safetensors"))
                .unwrap();
        let weights = rnn.v1_weights_handle();
        assert_eq!(weights.layout, &crate::weights::ROUND_ROBIN_SIX_STREAMS);
        let rows = fabricated_rows(6);
        let entities = |ids: ReviewIds| RowEntities {
            ids,
            block: 9_000 + (ids.0 % 2),
        };
        let (features, ids, _) = rows[0].clone();
        let first =
            predict_row_probability_visits(&rnn, &weights, features.clone(), entities(ids), None)
                .unwrap();
        assert!(first > 0.0 && first < 1.0);
        assert!(rnn.card_states.is_empty() && rnn.block_states.is_empty());
        assert!(rnn.global_state.is_none());

        process_row_visits(&mut rnn, &weights, features.clone(), entities(ids), None).unwrap();
        for (map, key, layers) in [
            (&rnn.card_states, ids.0, 3),
            (&rnn.note_states, ids.1, 2),
            (&rnn.deck_states, ids.2, 4),
            (&rnn.preset_states, ids.3, 3),
            (&rnn.block_states, entities(ids).block, 2),
        ] {
            assert_eq!(map.len(), 1);
            assert_eq!(map[&key].time_x_shift_b1c_by_layer.len(), layers);
        }
        assert_eq!(
            rnn.global_state
                .as_ref()
                .unwrap()
                .time_x_shift_b1c_by_layer
                .len(),
            4
        );

        // The same card's next query reads what the answer wrote.
        let second =
            predict_row_probability_visits(&rnn, &weights, features.clone(), entities(ids), None)
                .unwrap();
        assert_ne!(first.to_bits(), second.to_bits());
        // Another card in the same block shares only the block (and user)
        // memory with it; in another block it does not share that either.
        let stranger = (77, 78, 79, 80);
        let same_block = RowEntities {
            ids: stranger,
            block: entities(ids).block,
        };
        let other_block = RowEntities {
            ids: stranger,
            block: -5,
        };
        let a = predict_row_probability_visits(&rnn, &weights, features.clone(), same_block, None)
            .unwrap();
        let b =
            predict_row_probability_visits(&rnn, &weights, features, other_block, None).unwrap();
        assert_ne!(a.to_bits(), b.to_bits());
        // None of the three queries wrote anything.
        assert_eq!(rnn.block_states.len(), 1);
        assert_eq!(rnn.card_states.len(), 1);
    }
}
