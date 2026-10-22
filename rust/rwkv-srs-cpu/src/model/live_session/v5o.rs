//! V5o bridge into the shared candidate index. Compatibility row fields below
//! support ranking policy/diagnostics only; learned inputs come from V5o state.

use super::*;
use crate::v5o::runtime::{CpuExecution, Query, RuntimeState};

pub(super) fn day(timestamp: i64, phase: i64) -> i64 {
    ((i128::from(timestamp) - i128::from(phase)).div_euclid(86_400_000)) as i64
}

pub(super) fn candidate_from_seed(
    seed: &LiveCandidateSeedNative,
    target: LiveTargetTimestamp,
    phase: Option<i64>,
    state: Option<&RuntimeState>,
) -> PyResult<(LiveCandidate, Option<LiveExactCandidateContext>)> {
    let state =
        state.ok_or_else(|| py_value_error("V5o Live candidate requires retained answer state"))?;
    let phase = phase.ok_or_else(|| py_value_error("V5o Live requires rollover_phase_ms"))?;
    if phase != state.rollover_phase_ms() {
        return Err(py_value_error(
            "V5o Live rollover phase differs from committed runtime phase",
        ));
    }
    let (metadata, finish) = state
        .live_card_anchor(seed.row.card_id)
        .map_err(py_value_error)?;
    let target_ms = target.milliseconds();
    let target_day = day(target_ms, phase);
    let last_day = day(finish, phase);
    let elapsed_seconds = (i128::from(target_ms) - i128::from(finish)).max(0) as f64 / 1000.0;
    let elapsed_days = (target_day - last_day).max(0) as f64;
    let maybe_id = |id: Option<i64>| id.map_or(MaybeId::Missing, MaybeId::Present);
    Ok((
        LiveCandidate {
            review_id: seed.row.review_id,
            card_id: metadata.card_id,
            note_id: maybe_id(metadata.note_id),
            deck_id: maybe_id(metadata.deck_id),
            preset_id: maybe_id(metadata.preset_id),
            has_prior_review: true,
            new_elapsed_days: elapsed_days,
            new_elapsed_seconds: elapsed_seconds,
            last_review_timestamp_seconds: Some(finish as f64 / 1000.0),
            last_review_day_offset: Some(last_day as f64),
            query_timestamp_seconds: target.seconds,
            query_day_offset: target_day as f64,
            queried_elapsed_days: elapsed_days,
            queried_elapsed_seconds: elapsed_seconds,
        },
        Some(LiveExactCandidateContext {
            review_id_known: false,
            last_review_finish_ms: Some(finish),
            query_timestamp_ms: target_ms,
            query_rollover_phase_ms: phase,
        }),
    ))
}

pub(super) fn predict(
    rnn: &mut NativeRnn,
    state: Option<&RuntimeState>,
    inputs: &[ReviewInput],
    batch_size: usize,
    num_threads: Option<usize>,
    mode: LivePredictionMode,
) -> PyResult<Vec<f64>> {
    if inputs.is_empty() {
        return Ok(Vec::new());
    }
    let state = state
        .ok_or_else(|| py_value_error("V5o Live prediction requires retained answer state"))?;
    let queries = inputs
        .iter()
        .map(|row| {
            let clock = row.exact.ok_or_else(|| {
                py_value_error("V5o Live query lacks its exact timestamp carrier")
            })?;
            if clock.rollover_phase_ms != state.rollover_phase_ms() {
                return Err(py_value_error(
                    "V5o Live rollover phase differs from committed runtime phase",
                ));
            }
            Ok(Query {
                card_id: row.card_id,
                target_timestamp_ms: clock.review_start_ms,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    super::super::runtime::with_rayon_threads(num_threads, || {
        if mode == LivePredictionMode::Gpu {
            return rnn
                .predict_v5o_gpu(state, &queries, batch_size)
                .map(|values| values.into_iter().map(f64::from).collect());
        }
        let execution = CpuExecution::parse(mode.as_str()).map_err(py_value_error)?;
        let super::super::NativeLearnedModel::V5o(model) = &rnn.weights else {
            return Err(py_value_error("V5o Live requires a V5o model"));
        };
        state
            .predict_many_with_execution(model, &queries, batch_size, execution)
            .map_err(py_value_error)
            .map(|values| {
                values
                    .into_iter()
                    .map(|p| f64::from(p.probability))
                    .collect()
            })
    })
}
