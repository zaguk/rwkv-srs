//! Public-runtime bridge for the V5o feature/neural state machine. Numerical
//! work owns a sparse rollback token until the existing facade transaction
//! publishes both Python results and native history metadata.

use super::live_session::{LiveIndexUndoFrame, LivePredictionMode};
use super::{py_value_error, NativeLearnedModel, NativeRnn, NativeRuntime, NativeV5oReviewBatch};
use crate::state::{ExactReviewContext, MaybeId, ReviewInput};
use crate::v5o::{
    history::HistoryState,
    runtime::{BatchUndo, CpuExecution, Query, RuntimeState},
};
use pyo3::{exceptions::PyMemoryError, prelude::*};

#[derive(Debug)]
pub(super) struct V5oMutation {
    undo: Option<BatchUndo>,
    initialized: bool,
    gpu: bool,
}

/// The shared Live index uses compatibility fields for ranking/diagnostics,
/// never for V5o learned features. Prepare these and the sparse index journal
/// before numerical mutation so answer publication remains failure-atomic.
struct LiveAnswer {
    slot: usize,
    input: ReviewInput,
    undo: LiveIndexUndoFrame,
    requeue: bool,
}

impl V5oMutation {
    pub(super) fn commit(
        &mut self,
        rnn: &mut NativeRnn,
        state: &mut Option<RuntimeState>,
    ) -> PyResult<()> {
        if self.gpu {
            let state = state
                .as_mut()
                .filter(|state| state.neural_is_deferred())
                .ok_or_else(|| {
                    py_value_error("V5o GPU mutation lost its deferred-state journal")
                })?;
            let gpu = rnn.v5o_gpu.as_mut().ok_or_else(|| {
                crate::gpu::py_gpu_state_lost_error(anyhow::anyhow!(
                    "V5o mutation lost its GPU executor"
                ))
            })?;
            gpu.commit_replay().map_err(|e| {
                if gpu.replay_poisoned() {
                    crate::gpu::py_gpu_state_lost_error(e)
                } else {
                    crate::gpu::py_gpu_error(e)
                }
            })?;
            state.finish_gpu_publication();
        }
        Ok(())
    }

    pub(super) fn patch_gpu(&self, rnn: &mut NativeRnn, state: Option<&RuntimeState>) {
        if !self.gpu && rnn.v5o_gpu.is_some() {
            rnn.patch_v5o_gpu(state, self.undo.as_ref().and_then(BatchUndo::gpu_touched));
        }
    }

    pub(super) fn restore(
        self,
        rnn: &mut NativeRnn,
        state: &mut Option<RuntimeState>,
    ) -> PyResult<()> {
        let gpu_error = if self.gpu {
            rnn.v5o_gpu
                .as_mut()
                .map_or_else(
                    || {
                        Err(crate::gpu::py_gpu_state_lost_error(anyhow::anyhow!(
                            "V5o rollback lost its GPU executor"
                        )))
                    },
                    |gpu| {
                        gpu.abort_replay()
                            .map_err(crate::gpu::py_gpu_state_lost_error)
                    },
                )
                .err()
        } else {
            None
        };
        let touched = rnn
            .v5o_gpu
            .as_ref()
            .and_then(|_| self.undo.as_ref().and_then(BatchUndo::gpu_touched));
        if let Some(undo) = self.undo {
            undo.restore(
                state
                    .as_mut()
                    .ok_or_else(|| py_value_error("V5o rollback lacks runtime state"))?,
            )
            .map_err(py_value_error)?;
        }
        if self.initialized {
            *state = None;
        }
        if !self.gpu {
            rnn.patch_v5o_gpu(state.as_ref(), touched);
        }
        gpu_error.map_or(Ok(()), Err)
    }
}

impl NativeRuntime {
    pub(super) fn v5o_predict_batch_impl(
        &mut self,
        batch: &NativeV5oReviewBatch,
        batch_size: usize,
        mode: &str,
    ) -> PyResult<Vec<f32>> {
        let execution = CpuExecution::parse(mode).map_err(py_value_error)?;
        let queries = self.v5o_prediction_queries(batch, batch_size)?;
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        self.synchronize_v5o_process_state()?;
        let NativeLearnedModel::V5o(model) = &self.rnn.weights else {
            unreachable!()
        };
        Ok(self
            .v5o_state
            .as_ref()
            .expect("validated V5o state")
            .predict_many_with_execution(model, &queries, batch_size, execution)
            .map_err(py_value_error)?
            .into_iter()
            .map(|p| p.probability)
            .collect())
    }

    pub(super) fn v5o_predict_batch_gpu_impl(
        &mut self,
        batch: &NativeV5oReviewBatch,
        batch_size: usize,
    ) -> PyResult<Vec<f32>> {
        let queries = self.v5o_prediction_queries(batch, batch_size)?;
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        self.synchronize_v5o_process_state()?;
        self.rnn.predict_v5o_gpu(
            self.v5o_state.as_ref().expect("validated V5o state"),
            &queries,
            batch_size,
        )
    }

    fn v5o_prediction_queries(
        &self,
        batch: &NativeV5oReviewBatch,
        batch_size: usize,
    ) -> PyResult<Vec<Query>> {
        // Observational queries may read a committed Live Session's state without
        // changing its ranking cache or paired answer undo. Unpublished state
        // must remain invisible until construction/answer publication completes.
        if self.pending_live_session.is_some() {
            return Err(py_value_error(
                "V5o prediction cannot observe a pending live session construction",
            ));
        }
        if self.pending_mutation.is_some() {
            return Err(py_value_error(
                "V5o prediction cannot observe a pending mutation",
            ));
        }
        let NativeLearnedModel::V5o(_) = &self.rnn.weights else {
            return Err(py_value_error("V5o prediction requires a V5o model"));
        };
        if batch_size == 0 {
            return Err(py_value_error("V5o batch_size must be positive"));
        }
        let rows = batch.queries()?;
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let state = self
            .v5o_state
            .as_ref()
            .ok_or_else(|| py_value_error("V5o prediction requires retained answer state"))?;
        if rows
            .iter()
            .any(|row| row.phase != state.rollover_phase_ms())
        {
            return Err(py_value_error(
                "V5o rollover_phase_ms differs from the committed runtime phase",
            ));
        }
        Ok(rows.iter().map(|row| row.query).collect())
    }

    pub(super) fn v5o_process_batch_impl(
        &mut self,
        batch: &NativeV5oReviewBatch,
        output: bool,
        undoable: bool,
        mode: &str,
    ) -> PyResult<(Vec<Option<f32>>, u64, Option<i64>, String)> {
        self.require_no_live_session("v5o_process_batch")?;
        self.v5o_process_batch_with_live(batch, output, undoable, mode, None)
    }

    pub(super) fn v5o_live_process_answer_impl(
        &mut self,
        token: u64,
        batch: &NativeV5oReviewBatch,
        requeue: bool,
    ) -> PyResult<(Option<f32>, u64, u64, Option<i64>, String)> {
        let rows = batch.answers()?;
        if rows.len() != 1 {
            return Err(py_value_error(
                "V5o live process_answer requires exactly one answer",
            ));
        }
        let row = &rows[0];
        let session = self.live_session_ref(token)?;
        let mode = match session.mode() {
            LivePredictionMode::Oracle => "oracle",
            // As with binary model, GPU ranks candidates; individual Live answers use
            // Fast CPU and sparsely patch the derived prediction mirror.
            LivePredictionMode::Fast | LivePredictionMode::Gpu => "fast",
        };
        let slot = session.candidate_slot(row.answer.card_id)?;
        let id = |value: Option<i64>| value.map_or(MaybeId::Missing, MaybeId::Present);
        let input = ReviewInput {
            review_id: row.answer.review_id,
            card_id: row.answer.card_id,
            note_id: id(row.metadata.note_id),
            deck_id: id(row.metadata.deck_id),
            preset_id: id(row.metadata.preset_id),
            day_offset: ((i128::from(row.answer.finish_ms) - i128::from(row.phase))
                .div_euclid(86_400_000)) as f64,
            elapsed_days: 0.0,
            elapsed_seconds: 0.0,
            rating: Some(i64::from(row.answer.rating)),
            duration: Some(row.answer.duration_ms as f64),
            state: None,
            exact: Some(ExactReviewContext {
                review_start_ms: row.answer.start_ms,
                review_finish_ms: Some(row.answer.finish_ms),
                rollover_phase_ms: row.phase,
            }),
        };
        let live = LiveAnswer {
            slot,
            input,
            undo: session.begin_answer_undo(slot),
            requeue,
        };
        let (results, count, last_id, digest) =
            self.v5o_process_batch_with_live(batch, true, true, mode, Some(live))?;
        let generation = self
            .live_session
            .as_ref()
            .expect("validated Live session")
            .generation();
        Ok((results[0], generation, count, last_id, digest))
    }

    fn v5o_process_batch_with_live(
        &mut self,
        batch: &NativeV5oReviewBatch,
        output: bool,
        undoable: bool,
        mode: &str,
        live: Option<LiveAnswer>,
    ) -> PyResult<(Vec<Option<f32>>, u64, Option<i64>, String)> {
        if !self.mutation_is_deferred()? {
            return Err(py_value_error(
                "V5o processing requires begin_mutation / commit_mutation publication",
            ));
        }
        if !matches!(self.rnn.weights, NativeLearnedModel::V5o(_)) {
            return Err(py_value_error("V5o processing requires a V5o model"));
        }
        let execution = if mode == "gpu" {
            None
        } else {
            Some(CpuExecution::parse(mode).map_err(py_value_error)?)
        };
        let rows = batch.answers()?;
        let initial_scope = if self.v5o_state.is_none() {
            self.loaded_scope
                .as_ref()
                .map(super::checkpoint_bin::v5o_scope)
        } else {
            None
        };
        if let Some(scope) = &initial_scope {
            for row in rows {
                scope.require(row.metadata).map_err(py_value_error)?;
            }
        }
        if execution.is_none() && (undoable || rows.len() > 1024) {
            return Err(py_value_error(
                "V5o GPU processing requires non-undoable batches of at most 1024 reviews",
            ));
        }
        if execution.is_some() {
            self.synchronize_v5o_process_state()?;
        }
        let NativeLearnedModel::V5o(model) = &self.rnn.weights else {
            unreachable!()
        };
        if undoable {
            if self.undo_limit == 0 || rows.len() != 1 {
                return Err(py_value_error(
                    "V5o undoable processing requires one row and a positive undo_limit",
                ));
            }
            self.undo_stack
                .try_reserve(1)
                .map_err(|e| PyMemoryError::new_err(e.to_string()))?;
        }
        let phase = rows.first().map(|row| row.phase).unwrap_or(0);
        if rows.iter().any(|row| row.phase != phase) {
            return Err(py_value_error(
                "V5o batch contains different rollover phases",
            ));
        }
        if !rows.is_empty()
            && self
                .v5o_state
                .as_ref()
                .is_some_and(|s| s.rollover_phase_ms() != phase)
        {
            return Err(py_value_error(
                "V5o rollover_phase_ms differs from the committed runtime phase",
            ));
        }
        let initialized = self.v5o_state.is_none() && !rows.is_empty();
        let answers: Vec<_> = rows.iter().map(|row| (row.metadata, row.answer)).collect();
        let mut process = |state: &mut RuntimeState| match execution {
            Some(execution) => state
                .process_many_for_deferred_execution(model, &answers, output, execution)
                .map_err(py_value_error),
            None => state
                .process_many_gpu_deferred(
                    model,
                    &answers,
                    output,
                    &mut self.rnn.v5o_gpu,
                    self.rnn.binary_prediction_state_limit_bytes,
                    self.rnn.allow_binary_prediction_state_streaming,
                    self.rnn.gpu_prediction_math,
                )
                .map_err(super::v5o_gpu::process_error),
        };
        let (results, undo) = if rows.is_empty() {
            (Vec::new(), None)
        } else if initialized {
            // Failed first input must not install even an empty phase anchor.
            let mut state =
                RuntimeState::causal(model, self.v5o_seed, phase).map_err(py_value_error)?;
            state
                .configure_state_precision(self.rnn.state_precision)
                .map_err(py_value_error)?;
            if let Some(scope) = initial_scope {
                state
                    .set_empty_checkpoint_scope(scope)
                    .map_err(py_value_error)?;
            }
            let (results, undo) = process(&mut state)?;
            self.v5o_state = Some(state);
            (results, Some(undo))
        } else {
            let (results, undo) = process(self.v5o_state.as_mut().expect("existing state"))?;
            (results, Some(undo))
        };
        // Install the journal before allocating/boxing any result metadata.
        let (live_undo, live_update) = match live {
            Some(live) => (Some(live.undo), Some((live.slot, live.input, live.requeue))),
            None => (None, None),
        };
        self.install_v5o_mutation(
            V5oMutation {
                undo,
                initialized,
                gpu: execution.is_none() && !rows.is_empty(),
            },
            undoable,
            live_undo,
        );
        if let Some((slot, input, requeue)) = live_update {
            self.live_session
                .as_mut()
                .expect("validated Live session")
                .apply_answer(slot, &input, requeue);
        }
        let history = self
            .v5o_state
            .as_ref()
            .map_or(HistoryState::default(), RuntimeState::history);
        Ok((
            results
                .into_iter()
                .map(|r| r.prediction.map(|p| p.probability))
                .collect(),
            history.count,
            history.last_review_id,
            history.hex_digest(),
        ))
    }
}
