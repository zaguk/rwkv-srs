//! Fast batch execution for rating networks whose streams are interleaved
//! (V3o): `process_many` with predictions and the state-only replay.
//!
//! The module pipeline (`pipeline.rs`, `state_builder.rs`) gives each stream
//! one stage, because a V1 row passes a whole stream before it reaches the
//! next. A V3o row passes one layer of each stream in turn, so a stage here is
//! a run of consecutive visits. Each stage owns the memory of its (stream,
//! layer) pairs. A row carries its working vector and each stream's value
//! residual from stage to stage.
//!
//! Rows enter in commit order and every stage keeps that order, so each
//! layer's memory meets the rows in the order of the row path. A row with a
//! query runs two lanes through a stage: the query lane reads the memories,
//! the answer lane reads them and yields the next ones. A row without a query
//! (a first review, or any row of a state-only replay) runs the answer lane
//! alone.
//!
//! The layers are V1's own Fast layers (`rwkv_layer_forward_flat_working_
//! state_values_profiled` and its read-only twin), with V1's tensor layers as
//! the portable fallback. The canonical maps stay untouched: the successors
//! are returned detached, as the module pipeline returns them.

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TryRecvError};
use std::thread;

use rayon::prelude::*;
use rayon::ThreadPool;

use super::bulk::{
    bulk_prediction_probabilities, flat_working_module_state_from_native,
    native_module_state_from_flat_working, BulkWorkingModuleState,
};
use super::channel_mixer::ChannelMixerFlatLayerState;
use super::runtime::{rayon_pool, with_rayon_threads};
use super::state::native_module_state_from_parts;
use super::time_mixer::TimeMixerFlatLayerState;
use super::visits::{stream_uses_state_precision, RowEntities};
use super::*;
use crate::state_precision::StatePrecision;
use crate::weights::StreamKind;

/// Stages of the pipeline. The 18 visits of V3o make six stages of three
/// layers, where the module pipeline's longest stage has four.
const VISIT_STAGE_COUNT: usize = 6;

/// The user stream has one entity; its memory is kept under this key.
const USER_KEY: i64 = 0;

/// One lane of a row: the working vector, and each stream's value residual
/// once the stream's layer 0 has run.
struct Lane {
    x: Vec<f32>,
    v0: Vec<Option<Vec<f32>>>,
}

struct VisitRow {
    index: usize,
    entities: RowEntities,
    query: Option<Lane>,
    answer: Lane,
}

type VisitMessage = std::result::Result<VisitRow, String>;

/// One layer's memory of one entity, in the Fast layers' form.
struct LayerMemory {
    time: TimeMixerFlatLayerState,
    channel: ChannelMixerFlatLayerState,
}

/// The next memory of every entity a batch touched, per stream.
struct VisitStates {
    keyed: Vec<(StreamKind, BTreeMap<i64, NativeRnnModuleState>)>,
    user: Option<NativeRnnModuleState>,
}

/// Detached successors of a Fast batch, kept until the caller publishes.
pub(crate) struct VisitMutation {
    states: Option<VisitStates>,
}

impl VisitMutation {
    pub(crate) fn commit(&mut self, rnn: &mut NativeRnn) {
        let Some(states) = self.states.take() else {
            return;
        };
        rnn.invalidate_gpu();
        for (kind, map) in states.keyed {
            match kind {
                StreamKind::Card => rnn.card_states.extend(map),
                StreamKind::Deck => rnn.deck_states.extend(map),
                StreamKind::Note => rnn.note_states.extend(map),
                StreamKind::Block => rnn.block_states.extend(map),
                StreamKind::Preset => rnn.preset_states.extend(map),
                StreamKind::User => {}
            }
        }
        if let Some(user) = states.user {
            rnn.global_state = Some(user);
        }
    }
}

/// The visits of each stage: runs of consecutive visits, as even as the
/// count allows.
fn stage_ranges(visits: usize, stages: usize) -> Vec<Range<usize>> {
    let stages = stages.clamp(1, visits.max(1));
    let (base, extra) = (visits / stages, visits % stages);
    let mut start = 0;
    (0..stages)
        .map(|stage| {
            let end = start + base + usize::from(stage < extra);
            let range = start..end;
            start = end;
            range
        })
        .collect()
}

fn visit_pipeline_threads(num_threads: Option<usize>, stages: usize) -> usize {
    if let Some(threads) = pipeline_threads_override() {
        return threads.max(stages + 1);
    }
    num_threads
        .unwrap_or_else(|| num_cpus::get_physical().max(1))
        .clamp(stages + 1, stages * 2)
}

/// Fast execution of encoded rows in commit order: entities, query features
/// (if the row has a query and its probability is wanted) and answer
/// features. Returns V1's unclamped `1 - P(Again)` for each row with a query,
/// and the detached successors.
pub(super) fn process_rows_visits_detached(
    rnn: &NativeRnn,
    weights: &SrsRwkvRnnWeights,
    rows: Vec<(RowEntities, Option<Vec<f32>>, Vec<f32>)>,
    num_threads: Option<usize>,
) -> PyResult<(Vec<Option<f64>>, VisitMutation)> {
    if rows.is_empty() {
        return Ok((Vec::new(), VisitMutation { states: None }));
    }
    let streams = weights.rwkv_modules.len();
    if weights.layout.kinds.len() != streams || weights.visits.is_empty() {
        return Err(py_value_error(
            "the visit pipeline needs a stream layout and its visits",
        ));
    }
    let stages = stage_ranges(weights.visits.len(), VISIT_STAGE_COUNT);
    let worker_threads = visit_pipeline_threads(num_threads, stages.len());
    let features2card = &weights.features2card;
    let lane = |features: Vec<f32>, name: &str| -> PyResult<Lane> {
        Ok(Lane {
            x: features_to_card_values(features2card, features, name)?,
            v0: vec![None; streams],
        })
    };
    let rows = with_rayon_threads(Some(worker_threads), move || {
        rows.into_par_iter()
            .enumerate()
            .map(|(index, (entities, query, answer))| {
                let query = query
                    .map(|features| lane(features, "visit_pipeline_query_features"))
                    .transpose()?;
                let answer = lane(answer, "visit_pipeline_answer_features")?;
                if query
                    .as_ref()
                    .is_some_and(|query| query.x.len() != answer.x.len())
                {
                    return Err(py_value_error(format!(
                        "visit pipeline row {index} has mismatched lane widths"
                    )));
                }
                Ok(VisitRow {
                    index,
                    entities,
                    query,
                    answer,
                })
            })
            .collect::<PyResult<Vec<_>>>()
    })?;
    let (rows, states) = execute_visit_pipeline(rnn, weights, rows, &stages, worker_threads)?;

    let mut probabilities = vec![None; rows.len()];
    let mut queried = Vec::new();
    let mut query_values = Vec::new();
    let mut channels = 0;
    for (expected, row) in rows.into_iter().enumerate() {
        if row.index != expected {
            return Err(py_value_error(format!(
                "visit pipeline returned row {} at position {expected}",
                row.index
            )));
        }
        if let Some(query) = row.query {
            channels = query.x.len();
            queried.push(expected);
            query_values.extend(query.x);
        }
    }
    if !queried.is_empty() {
        if query_values.len() != queried.len() * channels {
            return Err(py_value_error(
                "visit pipeline query rows have inconsistent widths",
            ));
        }
        let query_x = Tensor::from_vec(query_values, (queried.len(), channels), &Device::Cpu)
            .map_err(py_value_error)?;
        let values =
            bulk_prediction_probabilities(weights, &query_x, &mut None).map_err(py_value_error)?;
        if values.len() != queried.len() {
            return Err(py_value_error(format!(
                "visit pipeline head returned {} probabilities for {} query rows",
                values.len(),
                queried.len()
            )));
        }
        for (row, value) in queried.into_iter().zip(values) {
            probabilities[row] = Some(value);
        }
    }
    Ok((
        probabilities,
        VisitMutation {
            states: Some(states),
        },
    ))
}

fn features_to_card_values(
    weights: &Features2CardWeights,
    features: Vec<f32>,
    tensor_name: &str,
) -> PyResult<Vec<f32>> {
    let feature_count = features.len();
    let feature_tensor = Tensor::from_vec(features, (1usize, feature_count), &Device::Cpu)
        .map_err(py_value_error)?;
    let mut profile = None;
    let output = features2card_forward_profiled(weights, &feature_tensor, &mut profile)
        .map_err(|error| py_value_error(format!("{tensor_name} forward failed: {error}")))?;
    let data = f32_tensor_data(&output).map_err(py_value_error)?;
    data.as_slice()
        .map(|values| values.to_vec())
        .map_err(py_value_error)
}

fn execute_visit_pipeline(
    rnn: &NativeRnn,
    weights: &SrsRwkvRnnWeights,
    rows: Vec<VisitRow>,
    stages: &[Range<usize>],
    worker_threads: usize,
) -> PyResult<(Vec<VisitRow>, VisitStates)> {
    let row_count = rows.len();
    let channel_capacity = pipeline_capacity();
    let pool = rayon_pool(worker_threads)?;

    let outcome = thread::scope(|scope| {
        let (first_tx, mut stage_rx) = sync_channel::<VisitMessage>(channel_capacity);
        let producer = scope.spawn(move || produce_rows(rows, first_tx));
        let mut handles = Vec::with_capacity(stages.len());
        for (stage, range) in stages.iter().enumerate() {
            let (tx, rx) = sync_channel::<VisitMessage>(channel_capacity);
            let input = std::mem::replace(&mut stage_rx, rx);
            let visits = &weights.visits[range.clone()];
            let pool = Arc::clone(&pool);
            handles
                .push(scope.spawn(move || run_stage(stage, rnn, weights, visits, input, tx, pool)));
        }
        let output_rx = stage_rx;

        let mut output_rows = Vec::with_capacity(row_count);
        let mut receive_error = None;
        while let Ok(message) = output_rx.recv() {
            match message {
                Ok(row) => output_rows.push(row),
                Err(error) => {
                    receive_error = Some(error);
                    break;
                }
            }
        }
        // A stage that still sends must fail rather than wait for a reader.
        drop(output_rx);

        let producer_result = join_stage("producer", producer.join());
        let stage_results: Vec<_> = handles
            .into_iter()
            .enumerate()
            .map(|(stage, handle)| join_stage(&format!("stage {stage}"), handle.join()))
            .collect();
        if let Some(error) = receive_error {
            return Err(error);
        }
        producer_result?;
        let mut memories: Vec<Option<HashMap<i64, LayerMemory>>> =
            weights.visits.iter().map(|_| None).collect();
        for (range, result) in stages.iter().zip(stage_results) {
            for (visit, memory) in range.clone().zip(result?) {
                memories[visit] = Some(memory);
            }
        }
        if output_rows.len() != row_count {
            return Err(format!(
                "visit pipeline returned {} rows for {row_count} inputs",
                output_rows.len()
            ));
        }
        let states = assemble_states(weights, memories, rnn.state_precision)?;
        Ok((output_rows, states))
    });
    outcome.map_err(py_value_error)
}

fn produce_rows(
    rows: Vec<VisitRow>,
    output: SyncSender<VisitMessage>,
) -> std::result::Result<(), String> {
    for row in rows {
        output
            .send(Ok(row))
            .map_err(|_| "visit pipeline first stage closed early".to_string())?;
    }
    Ok(())
}

fn join_stage<T>(
    name: &str,
    result: thread::Result<std::result::Result<T, String>>,
) -> std::result::Result<T, String> {
    result.map_err(|_| format!("visit pipeline {name} panicked"))?
}

struct VisitBatch {
    rows: Vec<VisitRow>,
    terminal_error: Option<String>,
    disconnected: bool,
}

fn receive_batch(input: &Receiver<VisitMessage>) -> VisitBatch {
    let mut batch = VisitBatch {
        rows: Vec::with_capacity(pipeline_compute_batch()),
        terminal_error: None,
        disconnected: false,
    };
    match input.recv() {
        Ok(Ok(row)) => batch.rows.push(row),
        Ok(Err(error)) => {
            batch.terminal_error = Some(error);
            return batch;
        }
        Err(_) => {
            batch.disconnected = true;
            return batch;
        }
    }
    while batch.rows.len() < pipeline_compute_batch() {
        match input.try_recv() {
            Ok(Ok(row)) => batch.rows.push(row),
            Ok(Err(error)) => {
                batch.terminal_error = Some(error);
                break;
            }
            Err(TryRecvError::Empty) => break,
            Err(TryRecvError::Disconnected) => {
                batch.disconnected = true;
                break;
            }
        }
    }
    batch
}

/// One stage: the memories of its visits, advanced row by row. Returns each
/// visit's memory of every entity the rows touched.
fn run_stage(
    stage: usize,
    rnn: &NativeRnn,
    weights: &SrsRwkvRnnWeights,
    visits: &[(usize, usize)],
    input: Receiver<VisitMessage>,
    output: SyncSender<VisitMessage>,
    pool: Arc<ThreadPool>,
) -> std::result::Result<Vec<HashMap<i64, LayerMemory>>, String> {
    let mut working: Vec<HashMap<i64, Option<LayerMemory>>> =
        visits.iter().map(|_| HashMap::new()).collect();
    let flat =
        native_layer_values_carrier_enabled() && native_layer_time_channel_values_handoff_enabled();
    let mut zeros = Vec::new();
    loop {
        let batch = receive_batch(&input);
        if batch.rows.is_empty() {
            if let Some(error) = batch.terminal_error {
                let _ = output.send(Err(error.clone()));
                return Err(error);
            }
            break;
        }
        let processed = pool.install(|| {
            let mut processed = Vec::with_capacity(batch.rows.len());
            for mut row in batch.rows {
                if zeros.len() != row.answer.x.len() {
                    zeros = vec![0.0f32; row.answer.x.len()];
                }
                advance_row(rnn, weights, visits, &mut working, &mut row, &zeros, flat)
                    .map_err(|error| format!("visit pipeline stage {stage}: {error}"))?;
                processed.push(row);
            }
            Ok::<_, String>(processed)
        });
        let processed = match processed {
            Ok(processed) => processed,
            Err(error) => {
                let _ = output.send(Err(error.clone()));
                return Err(error);
            }
        };
        for row in processed {
            if output.send(Ok(row)).is_err() {
                return Err(format!("visit pipeline stage {stage} output closed early"));
            }
        }
        if let Some(error) = batch.terminal_error {
            let _ = output.send(Err(error.clone()));
            return Err(error);
        }
        if batch.disconnected {
            break;
        }
    }
    working
        .into_iter()
        .map(|memories| {
            memories
                .into_iter()
                .map(|(key, memory)| {
                    memory.map(|memory| (key, memory)).ok_or_else(|| {
                        format!("visit pipeline stage {stage} memory {key} was not initialized")
                    })
                })
                .collect()
        })
        .collect()
}

/// Take one row through a stage's visits.
fn advance_row(
    rnn: &NativeRnn,
    weights: &SrsRwkvRnnWeights,
    visits: &[(usize, usize)],
    working: &mut [HashMap<i64, Option<LayerMemory>>],
    row: &mut VisitRow,
    zeros: &[f32],
    flat: bool,
) -> std::result::Result<(), String> {
    let kinds = weights.layout.kinds;
    // The memories the row reads: taken from the runtime on first sight.
    let mut keys = Vec::with_capacity(visits.len());
    for (slot, &(stream, layer)) in visits.iter().enumerate() {
        let key = row.entities.key(kinds[stream]).unwrap_or(USER_KEY);
        if let Entry::Vacant(entry) = working[slot].entry(key) {
            entry.insert(stored_layer(rnn, kinds[stream], key, layer)?);
        }
        keys.push(key);
    }
    let next = {
        let old: Vec<Option<&LayerMemory>> = keys
            .iter()
            .enumerate()
            .map(|(slot, key)| working[slot].get(key).and_then(Option::as_ref))
            .collect();
        match row.query.as_mut() {
            Some(query) => {
                let answer = &mut row.answer;
                let (queried, answered) = rayon::join(
                    || run_lane(weights, visits, &old, query, false, zeros, flat),
                    || run_lane(weights, visits, &old, answer, true, zeros, flat),
                );
                queried?;
                answered?
            }
            None => run_lane(weights, visits, &old, &mut row.answer, true, zeros, flat)?,
        }
    };
    if next.len() != visits.len() {
        return Err(format!(
            "an answer lane yields one memory per visit: expected {}, got {}",
            visits.len(),
            next.len()
        ));
    }
    for (slot, (&(stream, _), mut memory)) in visits.iter().zip(next).enumerate() {
        if stream_uses_state_precision(kinds[stream]) {
            // As the row path stores it: rounded after every answer.
            round_memory(&mut memory, rnn.state_precision).map_err(|error| error.to_string())?;
        }
        working[slot].insert(keys[slot], Some(memory));
    }
    #[cfg(test)]
    tests::fail_if_asked(weights, visits, row)?;
    Ok(())
}

fn round_memory(memory: &mut LayerMemory, precision: StatePrecision) -> Result<()> {
    precision.round(&mut memory.time.x_shift_values)?;
    precision.round(&mut memory.time.state_values)?;
    precision.round(&mut memory.channel.state_values)
}

/// The stored memory of one layer of an entity, if the entity has any.
fn stored_layer(
    rnn: &NativeRnn,
    kind: StreamKind,
    key: i64,
    layer: usize,
) -> std::result::Result<Option<LayerMemory>, String> {
    let state = match rnn.stream_map(kind) {
        Some(map) => map.get(&key),
        None => rnn.global_state.as_ref(),
    };
    state
        .map(|state| layer_memory_from_native(state, layer))
        .transpose()
        .map_err(|error| format!("{kind:?} memory {key} layer {layer}: {error}"))
}

fn layer_memory_from_native(state: &NativeRnnModuleState, layer: usize) -> Result<LayerMemory> {
    let (Some(x_shift), Some(recurrent), Some(channel)) = (
        state.time_x_shift_b1c_by_layer.get(layer),
        state.time_state_b1hkk_by_layer.get(layer),
        state.channel_state_b1c_by_layer.get(layer),
    ) else {
        bail!("the stored state has no layer {layer}");
    };
    // V1's own conversion, on a state of this one layer.
    let single = NativeRnnModuleState {
        time_x_shift_b1c_by_layer: vec![x_shift.clone()],
        time_state_b1hkk_by_layer: vec![recurrent.clone()],
        channel_state_b1c_by_layer: vec![channel.clone()],
    };
    layer_memory_from_working(flat_working_module_state_from_native(&single, true)?)
}

fn layer_memory_from_working(state: BulkWorkingModuleState) -> Result<LayerMemory> {
    let mut time = state.time_state_by_layer;
    let mut channel = state
        .channel_flat_state_by_layer
        .ok_or_else(|| candle_core::Error::msg("the working state has no flat channel state"))?;
    match (time.pop(), channel.pop()) {
        (Some(time_layer), Some(channel_layer)) if time.is_empty() && channel.is_empty() => {
            Ok(LayerMemory {
                time: time_layer,
                channel: channel_layer,
            })
        }
        _ => bail!("expected the working state of one layer"),
    }
}

/// A layer's memory as the tensor layers take it: x-shift, state matrix and
/// channel shift.
fn layer_tensors(memory: &LayerMemory) -> Result<(Tensor, Tensor, Tensor)> {
    let mut state = native_module_state_from_flat_working(
        BulkWorkingModuleState {
            time_state_by_layer: vec![memory.time.clone()],
            channel_state_b1c_by_layer: None,
            channel_flat_state_by_layer: Some(vec![memory.channel.clone()]),
        },
        &Device::Cpu,
    )?;
    match (
        state.time_x_shift_b1c_by_layer.pop(),
        state.time_state_b1hkk_by_layer.pop(),
        state.channel_state_b1c_by_layer.pop(),
    ) {
        (Some(x_shift), Some(recurrent), Some(channel)) => Ok((x_shift, recurrent, channel)),
        _ => bail!("expected the tensors of one layer"),
    }
}

/// Run one lane of a row through a stage's visits. An answer lane returns the
/// next memory of each visit; a query lane returns none.
fn run_lane(
    weights: &SrsRwkvRnnWeights,
    visits: &[(usize, usize)],
    old: &[Option<&LayerMemory>],
    lane: &mut Lane,
    answer: bool,
    zeros: &[f32],
    flat: bool,
) -> std::result::Result<Vec<LayerMemory>, String> {
    if flat {
        if let Some(next) = run_lane_flat(weights, visits, old, lane, answer, zeros)
            .map_err(|error| format!("flat lane failed: {error}"))?
        {
            return Ok(next);
        }
    }
    run_lane_portable(weights, visits, old, lane, answer)
        .map_err(|error| format!("portable lane failed: {error}"))
}

/// V1's Fast layers on flat values. `None` when a layer has no native kernel
/// here: the lane is then untouched, and the portable layers take it.
fn run_lane_flat(
    weights: &SrsRwkvRnnWeights,
    visits: &[(usize, usize)],
    old: &[Option<&LayerMemory>],
    lane: &mut Lane,
    answer: bool,
    zeros: &[f32],
) -> Result<Option<Vec<LayerMemory>>> {
    let channels = lane.x.len();
    let mut x: Option<Vec<f32>> = None;
    let mut fresh_v0: Vec<(usize, Vec<f32>)> = Vec::new();
    let mut next = Vec::with_capacity(if answer { visits.len() } else { 0 });
    for (slot, &(stream, layer)) in visits.iter().enumerate() {
        let block = &weights.rwkv_modules[stream].blocks[layer];
        let input = x.as_deref().unwrap_or(&lane.x);
        let v0 = fresh_v0
            .iter()
            .find(|(fresh, _)| *fresh == stream)
            .map(|(_, values)| values.as_slice())
            .or(lane.v0[stream].as_deref())
            .unwrap_or(zeros);
        let time = old[slot].map(|memory| &memory.time);
        let channel = old[slot].map(|memory| &memory.channel);
        let (output, next_v0) = if answer {
            let Some((output, next_v0, next_time, next_channel)) =
                rwkv_layer_forward_flat_working_state_values_profiled(
                    block,
                    input,
                    1,
                    channels,
                    &Device::Cpu,
                    v0,
                    time,
                    channel,
                    None,
                )?
            else {
                return Ok(None);
            };
            next.push(LayerMemory {
                time: next_time,
                channel: next_channel,
            });
            (output, next_v0)
        } else {
            let Some(read) = rwkv_layer_predict_forward_flat_working_state_values_profiled(
                block,
                input,
                1,
                channels,
                &Device::Cpu,
                v0,
                time,
                channel,
                None,
            )?
            else {
                return Ok(None);
            };
            read
        };
        if let Some(values) = next_v0 {
            fresh_v0.retain(|(fresh, _)| *fresh != stream);
            fresh_v0.push((stream, values));
        }
        x = Some(output);
    }
    if let Some(x) = x {
        lane.x = x;
    }
    for (stream, values) in fresh_v0 {
        lane.v0[stream] = Some(values);
    }
    Ok(Some(next))
}

/// V1's tensor layers, for a build or a profile without the native kernels.
fn run_lane_portable(
    weights: &SrsRwkvRnnWeights,
    visits: &[(usize, usize)],
    old: &[Option<&LayerMemory>],
    lane: &mut Lane,
    answer: bool,
) -> Result<Vec<LayerMemory>> {
    let channels = lane.x.len();
    let values =
        |tensor: &Tensor| -> Result<Vec<f32>> { Ok(f32_tensor_data(tensor)?.as_slice()?.to_vec()) };
    let mut x = Tensor::from_vec(lane.x.clone(), (1usize, channels), &Device::Cpu)?;
    let mut next = Vec::with_capacity(if answer { visits.len() } else { 0 });
    for (slot, &(stream, layer)) in visits.iter().enumerate() {
        let block = &weights.rwkv_modules[stream].blocks[layer];
        let v0 = match &lane.v0[stream] {
            Some(values) => Tensor::from_vec(values.clone(), (1usize, channels), &Device::Cpu)?,
            None => Tensor::zeros((1usize, channels), DType::F32, &Device::Cpu)?,
        };
        let tensors = old[slot].map(layer_tensors).transpose()?;
        let time = tensors
            .as_ref()
            .map(|(x_shift, recurrent, _)| (x_shift, recurrent));
        let channel = tensors.as_ref().map(|(_, _, channel)| channel);
        let next_v0 = if answer {
            let (output, next_v0, next_x_shift, next_recurrent, next_channel) =
                rwkv_layer_forward_profiled(block, &x, &v0, time, channel, None)?;
            let state = native_module_state_from_parts(
                vec![next_x_shift],
                vec![next_recurrent],
                vec![next_channel],
                "portable visit pipeline next state",
            )?;
            next.push(layer_memory_from_working(
                flat_working_module_state_from_native(&state, true)?,
            )?);
            x = output;
            next_v0
        } else {
            let (output, next_v0) =
                rwkv_layer_predict_forward_profiled(block, &x, &v0, time, channel, None)?;
            x = output;
            next_v0
        };
        lane.v0[stream] = Some(values(&next_v0)?);
    }
    lane.x = values(&x)?;
    Ok(next)
}

/// Each stream's next memory of every entity, from its layers' memories.
fn assemble_states(
    weights: &SrsRwkvRnnWeights,
    memories: Vec<Option<HashMap<i64, LayerMemory>>>,
    precision: StatePrecision,
) -> std::result::Result<VisitStates, String> {
    let kinds = weights.layout.kinds;
    // Per stream: per entity, the layers in order.
    type Layers = (
        Vec<TimeMixerFlatLayerState>,
        Vec<ChannelMixerFlatLayerState>,
    );
    let mut by_stream: Vec<BTreeMap<i64, Layers>> = kinds.iter().map(|_| BTreeMap::new()).collect();
    for (&(stream, layer), memory) in weights.visits.iter().zip(memories) {
        let memory = memory.ok_or_else(|| "a stage returned no memory".to_string())?;
        let entities = &mut by_stream[stream];
        if layer != 0 && memory.len() != entities.len() {
            return Err(format!(
                "stream {stream} layer {layer} holds {} entities, layer 0 holds {}",
                memory.len(),
                entities.len()
            ));
        }
        for (key, memory) in memory {
            let (time, channel) = entities.entry(key).or_default();
            if time.len() != layer {
                return Err(format!(
                    "stream {stream} entity {key} reached layer {layer} with {} layers",
                    time.len()
                ));
            }
            time.push(memory.time);
            channel.push(memory.channel);
        }
    }
    let mut states = VisitStates {
        keyed: Vec::with_capacity(kinds.len()),
        user: None,
    };
    for ((&kind, module), entities) in kinds.iter().zip(&weights.rwkv_modules).zip(by_stream) {
        let layers = module.blocks.len();
        let mut map = BTreeMap::new();
        for (key, (time, channel)) in entities {
            if time.len() != layers {
                return Err(format!(
                    "{kind:?} entity {key} has {} of the stream's {layers} layers",
                    time.len()
                ));
            }
            let native = native_module_state_from_flat_working(
                BulkWorkingModuleState {
                    time_state_by_layer: time,
                    channel_state_b1c_by_layer: None,
                    channel_flat_state_by_layer: Some(channel),
                },
                &Device::Cpu,
            )
            .and_then(|state| {
                if stream_uses_state_precision(kind) {
                    state.stored(precision)
                } else {
                    Ok(state)
                }
            })
            .map_err(|error| format!("{kind:?} entity {key} final state: {error}"))?;
            map.insert(key, native);
        }
        if kind == StreamKind::User {
            states.user = map.remove(&USER_KEY);
        } else {
            states.keyed.push((kind, map));
        }
    }
    Ok(states)
}

#[cfg(test)]
mod tests {
    use super::super::visits::{predict_row_probability_visits, process_row_visits};
    use super::*;
    use crate::v2o::ENCODED_WIDTH;
    use std::path::Path;

    #[test]
    fn stages_are_consecutive_runs_that_cover_every_visit() {
        assert_eq!(
            stage_ranges(18, 6),
            vec![0..3, 3..6, 6..9, 9..12, 12..15, 15..18]
        );
        assert_eq!(
            stage_ranges(16, 6),
            vec![0..3, 3..6, 6..9, 9..12, 12..14, 14..16]
        );
        assert_eq!(stage_ranges(2, 6), vec![0..1, 1..2]);
        assert_eq!(stage_ranges(5, 1), vec![0..5]);
    }

    type Step = (RowEntities, Option<Vec<f32>>, Vec<f32>);

    /// Deterministic steps: a few cards that share notes, decks, presets
    /// and blocks, so every stream meets new and old memory. Every fourth
    /// step has no query, as a first review has none.
    fn fabricated_steps(count: usize) -> Vec<Step> {
        let mut seed = 0x1319_8a2e_0370_7344_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        };
        let mut row = || (0..ENCODED_WIDTH).map(|_| next()).collect::<Vec<f32>>();
        (0..count)
            .map(|step| {
                let card = ((step * 5) % 11) as i64;
                let entities = RowEntities {
                    ids: (
                        1_000 + card,
                        2_000 + card / 2,
                        3_000 + card % 3,
                        4_000 + card % 2,
                    ),
                    block: 9_000 + card / 4,
                };
                let query = (step % 4 != 3).then(&mut row);
                (entities, query, row())
            })
            .collect()
    }

    fn values(tensor: &Tensor) -> Vec<f32> {
        tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    fn state_values(state: &NativeRnnModuleState) -> Vec<f32> {
        state
            .time_x_shift_b1c_by_layer
            .iter()
            .chain(&state.time_state_b1hkk_by_layer)
            .chain(&state.channel_state_b1c_by_layer)
            .flat_map(values)
            .collect()
    }

    /// Every stream's stored values, entity by entity, user stream last.
    fn memory(rnn: &NativeRnn) -> Vec<(usize, i64, Vec<f32>)> {
        let maps = [
            &rnn.card_states,
            &rnn.deck_states,
            &rnn.note_states,
            &rnn.block_states,
            &rnn.preset_states,
        ];
        let mut out = Vec::new();
        for (stream, map) in maps.into_iter().enumerate() {
            for (key, state) in map {
                out.push((stream, *key, state_values(state)));
            }
        }
        let user = rnn
            .global_state
            .as_ref()
            .expect("the user stream has memory");
        out.push((maps.len(), USER_KEY, state_values(user)));
        out
    }

    fn largest_difference(a: &[(usize, i64, Vec<f32>)], b: &[(usize, i64, Vec<f32>)]) -> f32 {
        assert_eq!(a.len(), b.len());
        let mut worst = 0.0f32;
        for ((stream_a, key_a, values_a), (stream_b, key_b, values_b)) in a.iter().zip(b) {
            assert_eq!((stream_a, key_a), (stream_b, key_b));
            assert_eq!(values_a.len(), values_b.len());
            for (x, y) in values_a.iter().zip(values_b) {
                assert!(x.is_finite() && y.is_finite());
                worst = worst.max((x - y).abs());
            }
        }
        worst
    }

    /// The pipeline against the row path on V3o's weights, in two batches
    /// so that the second starts from stored memory: the same probabilities
    /// and the same memory within the Fast bound, nothing published before
    /// the commit, and a replay without queries leaves the same memory bit
    /// for bit.
    #[test]
    fn the_pipeline_follows_the_row_path_and_publishes_on_commit() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/models/rwkv-p-v3o/model/v3o-acd-sym-w1-9900.safetensors");
        let mut by_rows = NativeRnn::from_checkpoint(model.clone()).unwrap();
        let mut by_pipeline = NativeRnn::from_checkpoint(model.clone()).unwrap();
        let mut state_only = NativeRnn::from_checkpoint(model).unwrap();
        let weights = by_rows.v1_weights_handle();
        assert_eq!(weights.layout, &crate::weights::ROUND_ROBIN_SIX_STREAMS);
        let steps = fabricated_steps(60);
        let mut queries = 0;
        for part in steps.chunks(37) {
            let mut expected = Vec::new();
            for (entities, query, answer) in part {
                expected.push(query.as_ref().map(|query| {
                    predict_row_probability_visits(
                        &by_rows,
                        &weights,
                        query.clone(),
                        *entities,
                        None,
                    )
                    .unwrap()
                }));
                process_row_visits(&mut by_rows, &weights, answer.clone(), *entities, None)
                    .unwrap();
            }
            let before = by_pipeline.card_states.len();
            let (actual, mut mutation) =
                process_rows_visits_detached(&by_pipeline, &weights, part.to_vec(), None).unwrap();
            assert_eq!(by_pipeline.card_states.len(), before);
            mutation.commit(&mut by_pipeline);
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(&expected) {
                match (actual, expected) {
                    (Some(actual), Some(expected)) => {
                        assert!((actual - expected).abs() <= 1e-5, "{actual} vs {expected}");
                        queries += 1;
                    }
                    (None, None) => {}
                    other => panic!("a query row was lost or invented: {other:?}"),
                }
            }
            let answers: Vec<Step> = part
                .iter()
                .map(|(entities, _, answer)| (*entities, None, answer.clone()))
                .collect();
            let (none, mut mutation) =
                process_rows_visits_detached(&state_only, &weights, answers, None).unwrap();
            assert!(none.iter().all(Option::is_none));
            mutation.commit(&mut state_only);
        }
        assert!(queries > 40);
        assert_eq!(by_pipeline.block_states.len(), 3);
        let rows = memory(&by_rows);
        let pipeline = memory(&by_pipeline);
        assert!(largest_difference(&rows, &pipeline) <= 1e-5);
        assert_eq!(largest_difference(&pipeline, &memory(&state_only)), 0.0);
    }

    /// Cards whose rows make a stage in the middle of the pipeline fail.
    const ERROR_CARD: i64 = 77_001;
    const PANIC_CARD: i64 = 77_002;
    const FAILING_STAGE: usize = 3;

    pub(super) fn fail_if_asked(
        weights: &SrsRwkvRnnWeights,
        visits: &[(usize, usize)],
        row: &VisitRow,
    ) -> std::result::Result<(), String> {
        let stages = stage_ranges(weights.visits.len(), VISIT_STAGE_COUNT);
        if visits != &weights.visits[stages[FAILING_STAGE].clone()] {
            return Ok(());
        }
        match row.entities.ids.0 {
            ERROR_CARD => Err("asked to fail".to_string()),
            PANIC_CARD => panic!("asked to panic"),
            _ => Ok(()),
        }
    }

    /// A stage that fails or panics while the stages before it wait for room
    /// and the ones after it wait for rows: the call returns an error, and
    /// the runtime then gives what one that never saw the batch gives.
    #[test]
    fn a_failing_stage_ends_the_batch_and_leaves_the_runtime_as_it_was() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/models/rwkv-p-v3o/model/v3o-acd-sym-w1-9900.safetensors");
        // Reading a refusal's message needs an interpreter.
        pyo3::prepare_freethreaded_python();
        let (sender, receiver) = std::sync::mpsc::channel();
        // In a thread of its own, so that stages that wait for each other
        // fail the test instead of hanging it.
        thread::spawn(move || {
            let mut rnn = NativeRnn::from_checkpoint(model.clone()).unwrap();
            let mut untouched = NativeRnn::from_checkpoint(model).unwrap();
            let weights = rnn.v1_weights_handle();
            let steps = fabricated_steps(20);
            for rnn in [&mut rnn, &mut untouched] {
                process_rows_visits_detached(rnn, &weights, steps.clone(), None)
                    .unwrap()
                    .1
                    .commit(rnn);
            }
            let before = memory(&rnn);
            // More rows than the stages up to the failing one can hold: when
            // it fails on its first row, all of them are waiting for room.
            let held = pipeline_capacity() + pipeline_compute_batch();
            let count = (FAILING_STAGE + 2) * held;
            for card in [ERROR_CARD, PANIC_CARD] {
                for at in [0, count - 1] {
                    let mut rows: Vec<Step> = steps.iter().cycle().take(count).cloned().collect();
                    rows[at].0.ids.0 = card;
                    let result = process_rows_visits_detached(&rnn, &weights, rows, None);
                    let error = result.err().expect("the batch fails").to_string();
                    if card == ERROR_CARD {
                        assert!(error.contains("stage 3: asked to fail"), "{error}");
                    }
                    assert_eq!(largest_difference(&before, &memory(&rnn)), 0.0);
                }
            }
            let (after, mut mutation) =
                process_rows_visits_detached(&rnn, &weights, steps.clone(), None).unwrap();
            mutation.commit(&mut rnn);
            let (expected, mut mutation) =
                process_rows_visits_detached(&untouched, &weights, steps, None).unwrap();
            mutation.commit(&mut untouched);
            assert_eq!(after, expected);
            assert_eq!(largest_difference(&memory(&rnn), &memory(&untouched)), 0.0);
            sender.send(()).unwrap();
        });
        receiver
            .recv_timeout(std::time::Duration::from_secs(600))
            .expect("the pipeline returned every time, with the expected results");
    }
}
