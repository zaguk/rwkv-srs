//! V2o bridge into the shared candidate index. Compatibility row fields
//! support ranking policy/diagnostics only; learned inputs come from V2o state.

use super::*;
use crate::model::v2o_runtime::{
    predict_feature_rows, predict_queries_gpu, state_query_rows, V2oExecution, V2oRuntimeState,
};

pub(super) fn candidate_from_seed(
    seed: &LiveCandidateSeedNative,
    target: LiveTargetTimestamp,
    phase: Option<i64>,
    state: Option<&V2oRuntimeState>,
) -> PyResult<(LiveCandidate, Option<LiveExactCandidateContext>)> {
    let state =
        state.ok_or_else(|| py_value_error("V2o Live candidate requires retained answer state"))?;
    let phase = phase.ok_or_else(|| py_value_error("V2o Live requires rollover_phase_ms"))?;
    if phase != state.features.rollover_phase_ms() {
        return Err(py_value_error(
            "V2o Live rollover phase differs from committed runtime phase",
        ));
    }
    let (finish, keys) = state
        .features
        .live_anchor(seed.row.card_id)
        .map_err(py_value_error)?;
    let target_ms = target.milliseconds();
    let target_day = v5o::day(target_ms, phase);
    let last_day = v5o::day(finish, phase);
    let elapsed_seconds = (i128::from(target_ms) - i128::from(finish)).max(0) as f64 / 1000.0;
    let elapsed_days = (target_day - last_day).max(0) as f64;
    Ok((
        LiveCandidate {
            review_id: seed.row.review_id,
            card_id: seed.row.card_id,
            note_id: MaybeId::Present(keys[1]),
            deck_id: MaybeId::Present(keys[2]),
            preset_id: MaybeId::Present(keys[3]),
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
    state: Option<&V2oRuntimeState>,
    inputs: &[ReviewInput],
    batch_size: usize,
    num_threads: Option<usize>,
    mode: LivePredictionMode,
) -> PyResult<Vec<f64>> {
    if inputs.is_empty() {
        return Ok(Vec::new());
    }
    let state = state
        .ok_or_else(|| py_value_error("V2o Live prediction requires retained answer state"))?;
    // Live rankings read canonical CPU state (or rebuild the GPU predictor
    // from it): publish any deferred GPU processing state first.
    super::super::gpu_process_scan::synchronize_gpu_process_state_with_state(rnn)
        .map_err(crate::gpu::py_gpu_error)?;
    let execution = match mode {
        LivePredictionMode::Oracle => Some(V2oExecution::Oracle),
        LivePredictionMode::Fast => Some(V2oExecution::Fast),
        LivePredictionMode::Gpu => None,
    };
    let mut queries = Vec::with_capacity(inputs.len());
    for row in inputs {
        let clock = row
            .exact
            .ok_or_else(|| py_value_error("V2o Live query lacks its exact timestamp carrier"))?;
        if clock.rollover_phase_ms != state.features.rollover_phase_ms() {
            return Err(py_value_error(
                "V2o Live rollover phase differs from committed runtime phase",
            ));
        }
        queries.push((row.card_id, clock.review_start_ms));
    }
    let Some(execution) = execution else {
        if state.scope.is_some() {
            state.require_scope(&state.query_ids(&queries))?;
        }
        let probabilities =
            predict_queries_gpu(rnn, &state.features, &queries, batch_size, num_threads)?;
        return Ok(probabilities
            .into_iter()
            .map(|p| f64::from(p as f32))
            .collect());
    };
    if state.scope.is_some() {
        state.require_scope(&state.query_ids(&queries))?;
    }
    let (features, ids, without_state) = state_query_rows(&state.features, &queries)?;
    rnn.materialize_flat_cpu_state().map_err(py_value_error)?;
    let weights = rnn.v1_weights_handle().map_err(py_value_error)?;
    let probabilities = predict_feature_rows(
        rnn,
        &weights,
        features,
        ids,
        &without_state,
        batch_size,
        num_threads,
        execution,
    )?;
    // Same f32 rounding as the direct API's published values.
    Ok(probabilities
        .into_iter()
        .map(|p| f64::from(p as f32))
        .collect())
}
