//! Interleaved binary-model scheduler over the established binary model Fast kernels.
//! No projection, normalization, or recurrent equation is duplicated here.

use super::*;

mod pipeline;
pub(crate) use pipeline::{evaluate_interleaved_replay_cpu, InterleavedReplayInput};

pub(crate) struct InterleavedEvaluation {
    pub(crate) logits: Vec<f32>,
    pub(crate) next_states: Vec<Option<[BinaryModuleState; BINARY_STREAMS]>>,
}

/// Rows observe one immutable pre-row state. Only selected answer rows retain
/// successor state; independent prediction rows allocate no hypothetical state.
pub(crate) fn evaluate_interleaved_binary_cpu<const WIDTH: usize>(
    weights: &BinaryBackboneWeights,
    features: &[[f32; WIDTH]],
    states: &[[Option<&BinaryModuleState>; BINARY_STREAMS]],
    commit_rows: &[bool],
    kernel: CpuSimdKernel,
    purpose: BinaryCpuPurpose,
) -> Result<InterleavedEvaluation> {
    let rows = features.len();
    if states.len() != rows
        || commit_rows.len() != rows
        || weights.rwkv_modules.len() != BINARY_STREAMS
    {
        bail!("invalid interleaved Fast feature/state/commit/stream counts");
    }
    if features.iter().flatten().any(|value| !value.is_finite()) {
        bail!("interleaved Fast features must be finite");
    }
    if purpose == BinaryCpuPurpose::Observation && commit_rows.iter().any(|value| *value) {
        bail!("observational Fast evaluation cannot commit recurrent state");
    }
    let half_readout = if purpose != BinaryCpuPurpose::Observation
        || !binary_default_enabled("RWKV_SRS_V5O_CPU_DIRECT_HALF_STATE")
    {
        HalfReadout::Off
    } else if binary_default_enabled("RWKV_SRS_V5O_CPU_HALF_ALGEBRAIC") {
        if binary_default_enabled("RWKV_SRS_V5O_CPU_HALF_DIRECT_DOT") {
            HalfReadout::AlgebraicDirect
        } else {
            HalfReadout::Algebraic
        }
    } else {
        HalfReadout::Exact
    };
    let direct_half_shift = half_readout != HalfReadout::Off
        && binary_default_enabled("RWKV_SRS_V5O_CPU_DIRECT_HALF_SHIFT");
    if rows == 0 {
        return Ok(InterleavedEvaluation {
            logits: Vec::new(),
            next_states: Vec::new(),
        });
    }
    let borrowed: [Vec<_>; BINARY_STREAMS] = std::array::from_fn(|stream| {
        states
            .iter()
            .map(|row| row[stream].map(BinaryCpuModuleStateRef::Typed))
            .collect()
    });
    for (stream, values) in borrowed.iter().enumerate() {
        for state in values.iter().flatten() {
            state.validate(weights.rwkv_modules[stream].blocks.len())?;
        }
    }
    let features: Vec<_> = features.iter().flatten().copied().collect();
    let mut hidden = project_binary_cpu_features(weights, &features, rows, kernel)?;
    let mut v0: [Vec<f32>; BINARY_STREAMS] =
        std::array::from_fn(|_| vec![0.0; rows * BINARY_CHANNELS]);
    let mut pending: Vec<Option<[NextModuleState; BINARY_STREAMS]>> = commit_rows
        .iter()
        .map(|commit| {
            commit.then(|| {
                std::array::from_fn(|stream| {
                    NextModuleState::new(weights.rwkv_modules[stream].blocks.len())
                })
            })
        })
        .collect();
    let rounds = weights
        .rwkv_modules
        .iter()
        .map(|module| module.blocks.len())
        .max()
        .unwrap_or(0);
    for layer in 0..rounds {
        for stream in 0..BINARY_STREAMS {
            let Some(block) = weights.rwkv_modules[stream].blocks.get(layer) else {
                continue;
            };
            let (after_time, next_v0, mut shift, mut wkv) = time_mixer_forward_batch(
                &block.time_mixer,
                &hidden,
                &v0[stream],
                rows,
                &borrowed[stream],
                layer,
                commit_rows,
                kernel,
                half_readout,
                direct_half_shift,
            )?;
            let (after_channel, mut channel) = channel_mixer_forward_batch(
                &block.channel_mixer,
                &after_time,
                rows,
                &borrowed[stream],
                layer,
                commit_rows,
                kernel,
                direct_half_shift,
            )?;
            for (row, pending) in pending.iter_mut().enumerate() {
                if let Some(parts) = pending {
                    parts[stream]
                        .time_shift
                        .push(shift[row].take().expect("committed time shift"));
                    parts[stream]
                        .wkv
                        .push(wkv[row].take().expect("committed WKV state"));
                    parts[stream]
                        .channel_shift
                        .push(channel[row].take().expect("committed channel shift"));
                }
            }
            hidden = after_channel;
            v0[stream] = next_v0;
        }
    }
    let logits = evaluate_binary_cpu_logits(weights, &hidden, rows, kernel)?;
    if logits.iter().any(|logit| !logit.is_finite()) {
        bail!("interleaved Fast produced a non-finite logit");
    }
    let next_states = pending
        .into_iter()
        .map(|parts| {
            parts
                .map(|parts| {
                    parts
                        .into_iter()
                        .map(|parts| {
                            let state = parts.finish().into_native()?;
                            BinaryModuleState::from_parts(
                                state.time_x_shift_b1c_by_layer,
                                state.time_state_b1hkk_by_layer,
                                state.channel_state_b1c_by_layer,
                            )
                        })
                        .collect::<Result<Vec<_>>>()
                        .map(|states| states.try_into().expect("five streams"))
                })
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(InterleavedEvaluation {
        logits,
        next_states,
    })
}
