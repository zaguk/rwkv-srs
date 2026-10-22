//! Bounded block-wavefront scheduling for an interleaved binary backbone.
//! Each block owns transaction-local state; no recurrence/projection math is
//! duplicated. Query and answer lanes always read the same pre-answer state.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::thread;

use super::*;
use crate::model_weights::Rwkv7RnnLayerWeights;

pub(crate) struct InterleavedReplayInput<const WIDTH: usize> {
    pub(crate) ids: [i64; BINARY_STREAMS],
    pub(crate) query: Option<[f32; WIDTH]>,
    pub(crate) answer: [f32; WIDTH],
}

pub(crate) struct InterleavedReplayOutput {
    pub(crate) logits: Vec<(Option<f32>, f32)>,
    pub(crate) states: [BTreeMap<i64, BinaryModuleState>; BINARY_STREAMS],
}

struct Row {
    index: usize,
    ids: [i64; BINARY_STREAMS],
    query: bool,
    hidden: Vec<f32>,
    v0: [Vec<f32>; BINARY_STREAMS],
}

struct Stage<'a> {
    precision: crate::state_precision::StatePrecision,
    stream: usize,
    layer: usize,
    last: bool,
    weights: &'a Rwkv7RnnLayerWeights,
    // One-layer flat modules reuse the shared borrowed-state kernel interface.
    // Original layer identity remains in weights.time_mixer.layer_id.
    states: BTreeMap<i64, BinaryCpuModuleState>,
}

impl Stage<'_> {
    fn apply(&mut self, row: &mut Row, kernel: CpuSimdKernel) -> Result<()> {
        let count = if row.query { 2 } else { 1 };
        let commit = if row.query {
            &[false, true][..]
        } else {
            &[true][..]
        };
        let previous = self
            .states
            .get(&row.ids[self.stream])
            .map(BinaryCpuModuleStateRef::Flat);
        let states = [previous, previous];
        let zeros = [0.0; BINARY_CHANNELS * 2];
        let v0 = if row.v0[self.stream].is_empty() {
            &zeros[..count * BINARY_CHANNELS]
        } else {
            &row.v0[self.stream]
        };
        let (time, v0, mut shift, mut wkv) = time_mixer_forward_batch(
            &self.weights.time_mixer,
            &row.hidden,
            v0,
            count,
            &states[..count],
            0,
            commit,
            kernel,
            HalfReadout::Off,
            false,
        )?;
        let (channel, mut channel_shift) = channel_mixer_forward_batch(
            &self.weights.channel_mixer,
            &time,
            count,
            &states[..count],
            0,
            commit,
            kernel,
            false,
        )?;
        let mut next = BinaryCpuModuleState {
            time_shift_by_layer: vec![shift.pop().flatten().expect("answer time shift")],
            wkv_by_layer: vec![wkv.pop().flatten().expect("answer WKV")],
            channel_shift_by_layer: vec![channel_shift
                .pop()
                .flatten()
                .expect("answer channel shift")],
        };
        self.precision.round(&mut next.time_shift_by_layer[0])?;
        self.precision.round(&mut next.wkv_by_layer[0])?;
        self.precision.round(&mut next.channel_shift_by_layer[0])?;
        self.states.insert(row.ids[self.stream], next);
        row.hidden = channel;
        row.v0[self.stream] = if self.last { Vec::new() } else { v0 };
        Ok(())
    }
}

type Message = std::result::Result<Row, String>;

fn run_group<'a>(
    mut stages: Vec<Stage<'a>>,
    input: Receiver<Message>,
    output: SyncSender<Message>,
    kernel: CpuSimdKernel,
) -> std::result::Result<Vec<Stage<'a>>, String> {
    with_binary_serial_row_kernels(|| {
        for message in input {
            let result = message.and_then(|mut row| {
                for stage in &mut stages {
                    stage.apply(&mut row, kernel).map_err(|error| {
                        format!(
                            "interleaved replay stream {} layer {}: {error}",
                            stage.stream, stage.layer
                        )
                    })?;
                }
                Ok(row)
            });
            match result {
                Ok(row) => output
                    .send(Ok(row))
                    .map_err(|_| "interleaved replay output closed".to_owned())?,
                Err(error) => {
                    let _ = output.send(Err(error.clone()));
                    return Err(error);
                }
            }
        }
        Ok(stages)
    })
}

fn execute<'a>(
    mut rows: Vec<Row>,
    stages: Vec<Stage<'a>>,
    kernel: CpuSimdKernel,
    threads: usize,
) -> Result<(Vec<Row>, Vec<Stage<'a>>)> {
    if stages.is_empty() {
        bail!("interleaved replay has no blocks");
    }
    let threads = threads.max(1).min(stages.len());
    if threads == 1 {
        let mut stages = stages;
        for row in &mut rows {
            for stage in &mut stages {
                stage.apply(row, kernel)?;
            }
        }
        return Ok((rows, stages));
    }
    thread::scope(|scope| {
        let (first_tx, mut input) = sync_channel::<Message>(64);
        let producer = thread::Builder::new()
            .name("v5o-replay-input".into())
            .spawn_scoped(scope, move || -> std::result::Result<(), String> {
                for row in rows {
                    first_tx
                        .send(Ok(row))
                        .map_err(|_| "interleaved replay input closed".to_owned())?;
                }
                Ok(())
            })?;
        let count = stages.len();
        let mut stages = stages.into_iter();
        let mut workers = Vec::with_capacity(threads);
        for worker in 0..threads {
            // Contiguous groups preserve the per-row interleaved schedule.
            let size = count / threads + usize::from(worker < count % threads);
            let group = stages.by_ref().take(size).collect();
            let (output, next) = sync_channel::<Message>(64);
            workers.push(
                thread::Builder::new()
                    .name(format!("v5o-replay-{worker}"))
                    .spawn_scoped(scope, move || run_group(group, input, output, kernel))?,
            );
            input = next;
        }
        // Consuming the receiver drops it on first error, unblocking upstream
        // senders before every scoped thread is joined.
        let output = input
            .into_iter()
            .collect::<std::result::Result<Vec<_>, _>>();
        let produced = producer
            .join()
            .map_err(|_| "interleaved replay producer panicked".to_owned())
            .and_then(|result| result);
        let mut states = Vec::with_capacity(count);
        let mut worker_error = None;
        for worker in workers {
            match worker.join() {
                Ok(Ok(group)) => states.extend(group),
                Ok(Err(error)) => {
                    worker_error.get_or_insert(error);
                }
                Err(_) => {
                    worker_error.get_or_insert("interleaved replay worker panicked".into());
                }
            }
        }
        let output = output.map_err(candle_core::Error::Msg)?;
        produced.map_err(candle_core::Error::Msg)?;
        if let Some(error) = worker_error {
            bail!("{error}");
        }
        Ok((output, states))
    })
}

pub(crate) fn evaluate_interleaved_replay_cpu<const WIDTH: usize>(
    weights: &BinaryBackboneWeights,
    inputs: &[InterleavedReplayInput<WIDTH>],
    initial: &[BTreeMap<i64, BinaryModuleState>; BINARY_STREAMS],
    kernel: CpuSimdKernel,
    threads: usize,
    precision: crate::state_precision::StatePrecision,
) -> Result<InterleavedReplayOutput> {
    if inputs.is_empty() || weights.rwkv_modules.len() != BINARY_STREAMS {
        bail!("interleaved replay requires rows and five streams");
    }
    let mut rows = Vec::with_capacity(inputs.len());
    for (index, input) in inputs.iter().enumerate() {
        let features: Vec<_> = input
            .query
            .iter()
            .chain(std::iter::once(&input.answer))
            .flatten()
            .copied()
            .collect();
        if features.iter().any(|value| !value.is_finite()) {
            bail!("non-finite replay features");
        }
        // Preserve the ordered executor's exact one/two-row arithmetic.
        let hidden = project_binary_cpu_features(
            weights,
            &features,
            1 + usize::from(input.query.is_some()),
            kernel,
        )?;
        rows.push(Row {
            index,
            ids: input.ids,
            query: input.query.is_some(),
            hidden,
            v0: std::array::from_fn(|_| Vec::new()),
        });
    }
    let touched: [BTreeSet<_>; BINARY_STREAMS] =
        std::array::from_fn(|stream| inputs.iter().map(|row| row.ids[stream]).collect());
    let mut stages = Vec::new();
    let rounds = weights
        .rwkv_modules
        .iter()
        .map(|m| m.blocks.len())
        .max()
        .unwrap_or(0);
    for layer in 0..rounds {
        for stream in 0..BINARY_STREAMS {
            let Some(block) = weights.rwkv_modules[stream].blocks.get(layer) else {
                continue;
            };
            let mut states = BTreeMap::new();
            for id in &touched[stream] {
                if let Some(state) = initial[stream].get(id) {
                    state.validate(weights.rwkv_modules[stream].blocks.len())?;
                    let values = |tensor| -> Result<Vec<f32>> {
                        Ok(f32_tensor_data(tensor)?.as_slice()?.to_vec())
                    };
                    states.insert(
                        *id,
                        BinaryCpuModuleState {
                            time_shift_by_layer: vec![values(&state.time_shift_by_layer[layer])?],
                            wkv_by_layer: vec![values(&state.wkv_by_layer[layer])?],
                            channel_shift_by_layer: vec![values(
                                &state.channel_shift_by_layer[layer],
                            )?],
                        },
                    );
                }
            }
            stages.push(Stage {
                precision: if precision.half_stream(stream) {
                    precision
                } else {
                    Default::default()
                },
                stream,
                layer,
                last: layer + 1 == weights.rwkv_modules[stream].blocks.len(),
                weights: block,
                states,
            });
        }
    }
    let (rows, stages) = execute(rows, stages, kernel, threads)?;
    if rows.len() != inputs.len() {
        bail!("interleaved replay lost output rows");
    }
    let mut logits = Vec::with_capacity(rows.len());
    for (index, row) in rows.into_iter().enumerate() {
        if row.index != index {
            bail!("interleaved replay changed row order");
        }
        let values =
            evaluate_binary_cpu_logits(weights, &row.hidden, 1 + usize::from(row.query), kernel)?;
        if values.iter().any(|v| !v.is_finite()) {
            bail!("interleaved replay produced a non-finite logit");
        }
        logits.push((row.query.then(|| values[0]), *values.last().unwrap()));
    }
    let mut parts: [BTreeMap<i64, NextModuleState>; BINARY_STREAMS] =
        std::array::from_fn(|_| BTreeMap::new());
    for stage in stages {
        for (id, mut state) in stage.states {
            let parts = parts[stage.stream].entry(id).or_insert_with(|| {
                NextModuleState::new(weights.rwkv_modules[stage.stream].blocks.len())
            });
            if parts.wkv.len() != stage.layer {
                bail!("interleaved replay state layers out of order");
            }
            parts
                .time_shift
                .push(state.time_shift_by_layer.pop().unwrap());
            parts.wkv.push(state.wkv_by_layer.pop().unwrap());
            parts
                .channel_shift
                .push(state.channel_shift_by_layer.pop().unwrap());
        }
    }
    let mut states = std::array::from_fn(|_| BTreeMap::new());
    for (stream, parts) in parts.into_iter().enumerate() {
        for (id, parts) in parts {
            let native = parts.finish().into_native()?;
            states[stream].insert(
                id,
                BinaryModuleState::from_parts(
                    native.time_x_shift_b1c_by_layer,
                    native.time_state_b1hkk_by_layer,
                    native.channel_state_b1c_by_layer,
                )?,
            );
        }
    }
    Ok(InterleavedReplayOutput { logits, states })
}
