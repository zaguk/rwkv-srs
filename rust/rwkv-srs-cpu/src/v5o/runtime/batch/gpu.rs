//! Causal V5o replay around the resident GPU neural executor. The CPU journal
//! and GPU stage both roll back on errors before native publication installs
//! their owning mutation token.

use super::*;
use crate::model::{V5oGpuFailure, V5oGpuPredictor};

struct StageGuard<'a> {
    gpu: &'a mut V5oGpuPredictor,
    armed: bool,
}

impl Drop for StageGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            // A poisoned executor remains attached and poisoned. Never drop
            // authoritative state from earlier committed public chunks.
            let _ = self.gpu.abort_replay();
        }
    }
}

impl RuntimeState {
    pub(crate) fn process_many_gpu_deferred(
        &mut self,
        model: &V5oOracle,
        answers: &[(CardMetadata, Answer)],
        output: bool,
        gpu: &mut Option<V5oGpuPredictor>,
        limit: Option<u64>,
        allow_streaming: bool,
        prediction_math: Option<crate::model::PredictionMath>,
    ) -> Result<(Vec<AnswerOutput>, BatchUndo)> {
        self.check_model(model)?;
        anyhow::ensure!(
            !answers.is_empty() && answers.len() <= 1024,
            "V5o GPU process transactions require 1..=1024 reviews"
        );
        if let Some(gpu) = gpu.as_ref() {
            gpu.validate_replay_owner(self)
                .map_err(V5oGpuFailure::StateLost)?;
        } else if self.neural_deferred {
            return Err(V5oGpuFailure::StateLost(anyhow::anyhow!(
                "V5o GPU replay lost its authoritative executor"
            ))
            .into());
        }
        let mut transaction = BatchGuard::new(self);
        let feature_start = std::time::Instant::now();
        let rows = pipeline::prepare(&mut transaction, model, answers, |stream, id| {
            gpu.as_ref()
                .is_some_and(|gpu| gpu.replay_contains(stream, id))
        })?;
        let preparation_ns = feature_start.elapsed().as_nanos();
        // Invalid causal rows fail as ordinary input errors before creating a
        // device or making an unavailable-GPU decision eligible for fallback.
        if gpu.is_none() {
            *gpu = Some(
                V5oGpuPredictor::with_state_precision(
                    model,
                    limit,
                    allow_streaming,
                    transaction.state.state_precision,
                    prediction_math,
                )
                .map_err(V5oGpuFailure::Unavailable)?,
            );
        }
        gpu.as_ref()
            .expect("GPU initialized")
            .require_process_capability()
            .map_err(V5oGpuFailure::Unavailable)?;
        let mut stage = StageGuard {
            gpu: gpu.as_mut().expect("GPU initialized"),
            armed: true,
        };
        let logits = stage
            .gpu
            .stage_replay(transaction.state, &rows, preparation_ns)
            .map_err(|e| {
                if stage.gpu.replay_poisoned() {
                    V5oGpuFailure::StateLost(e)
                } else {
                    V5oGpuFailure::Execution(e)
                }
            })?;
        let compact_start = std::time::Instant::now();
        let results = pipeline::finish(&mut transaction, model, &rows, answers, logits, output)?;
        stage
            .gpu
            .record_compact_update(compact_start.elapsed().as_nanos(), output);
        transaction
            .journal
            .as_mut()
            .expect("prepared GPU transaction")
            .neural_deferred = Some(std::mem::replace(
            &mut transaction.state.neural_deferred,
            true,
        ));
        let undo = transaction.defer();
        stage.armed = false;
        Ok((results, undo))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v5o::runtime::Query;

    #[test]
    fn unavailable_scan_aborts_causal_preparation_and_does_not_disable_prediction() {
        let _guard = crate::gpu::gpu_test_guard();
        let model = V5oOracle {
            weights: crate::v5o::weights::fabricated_weights(),
        };
        let mut gpu = match V5oGpuPredictor::new(&model, None, false) {
            Ok(mut gpu) => {
                gpu.fail_replay_scan_for_test();
                Some(gpu)
            }
            Err(e) if e.to_string().contains("no hardware GPU adapter") => return,
            Err(e) => panic!("GPU initialization failed: {e:#}"),
        };
        let mut state = RuntimeState::causal(&model, 17, 0).unwrap();
        let before = state.diagnostic_snapshot().unwrap();
        let metadata = CardMetadata {
            card_id: 1,
            note_id: Some(2),
            deck_id: Some(3),
            preset_id: Some(4),
            card_creation_ms: Some(1000),
        };
        let answer = Answer {
            review_id: 6000,
            card_id: 1,
            start_ms: 5000,
            finish_ms: 6000,
            source_ordinal: 1,
            rating: 3,
            duration_ms: 1000,
            is_original_first_review: true,
            scheduler_state: None,
        };
        let error = state
            .process_many_gpu_deferred(
                &model,
                &[(metadata, answer)],
                true,
                &mut gpu,
                None,
                false,
                None,
            )
            .err()
            .expect("unavailable scan must reject processing");
        assert!(matches!(
            error.downcast_ref::<V5oGpuFailure>(),
            Some(V5oGpuFailure::Unavailable(_))
        ));
        assert!(error
            .to_string()
            .contains("injected scan compilation failure"));
        assert_eq!(state.diagnostic_snapshot().unwrap(), before);
        assert!(!state.neural_is_deferred());
        // CPU recovery remains valid, and GPU prediction does not require the
        // optional processing scan pipeline.
        let prepared = state.prepare_answer_for(&model, metadata, answer).unwrap();
        state.publish(prepared).unwrap();
        let query = Query {
            card_id: 1,
            target_timestamp_ms: 10000,
        };
        let expected = state.predict(&model, query).unwrap().probability;
        let actual = gpu
            .as_mut()
            .unwrap()
            .predict(
                &model,
                &state,
                state.prepare_gpu_queries(&model, &[query]).unwrap(),
                1024,
                0,
            )
            .unwrap();
        assert!((actual[0] - expected).abs() <= 2e-6);
    }

    #[test]
    fn deferred_replay_rejects_stale_host_observers_and_closes_rollback_after_commit() {
        let _guard = crate::gpu::gpu_test_guard();
        let model = V5oOracle {
            weights: crate::v5o::weights::fabricated_weights(),
        };
        let mut gpu = match V5oGpuPredictor::new(&model, None, false) {
            Ok(gpu) => Some(gpu),
            Err(e) if e.to_string().contains("no hardware GPU adapter") => return,
            Err(e) => panic!("GPU initialization failed: {e:#}"),
        };
        let mut state = RuntimeState::causal(&model, 17, 0).unwrap();
        let metadata = CardMetadata {
            card_id: 1,
            note_id: Some(2),
            deck_id: Some(3),
            preset_id: Some(4),
            card_creation_ms: Some(1000),
        };
        let answer = Answer {
            review_id: 6000,
            card_id: 1,
            start_ms: 5000,
            finish_ms: 6000,
            source_ordinal: 1,
            rating: 3,
            duration_ms: 1000,
            is_original_first_review: true,
            scheduler_state: None,
        };
        let empty = state.diagnostic_snapshot().unwrap();
        let (_, undo) = state
            .process_many_gpu_deferred(
                &model,
                &[(metadata, answer)],
                true,
                &mut gpu,
                None,
                false,
                None,
            )
            .unwrap();
        assert!(state.neural_is_deferred());
        assert!(state.diagnostic_snapshot().is_err());
        assert!(crate::v5o::runtime::checkpoint::prepare(17, Some(&state)).is_err());
        let mut sink = Vec::new();
        assert!(crate::v5o::runtime::checkpoint::write(&mut sink, &[], Some(&state)).is_err());
        assert!(sink.is_empty());
        assert!(state.prepare_answer_for(&model, metadata, answer).is_err());
        assert!(state
            .predict(
                &model,
                crate::v5o::runtime::Query {
                    card_id: 1,
                    target_timestamp_ms: 10000
                }
            )
            .is_err());
        gpu.as_mut().unwrap().abort_replay().unwrap();
        undo.restore(&mut state).unwrap();
        assert_eq!(state.diagnostic_snapshot().unwrap(), empty);

        let (_, undo) = state
            .process_many_gpu_deferred(
                &model,
                &[(metadata, answer)],
                true,
                &mut gpu,
                None,
                false,
                None,
            )
            .unwrap();
        gpu.as_mut().unwrap().commit_replay().unwrap();
        state.finish_gpu_publication();
        assert!(undo.restore(&mut state).is_err());
        gpu.as_mut()
            .unwrap()
            .synchronize_replay(&mut state)
            .unwrap();
        assert!(!state.neural_is_deferred());
        assert!(state
            .predict(
                &model,
                crate::v5o::runtime::Query {
                    card_id: 1,
                    target_timestamp_ms: 10000
                }
            )
            .is_ok());
        assert_ne!(state.diagnostic_snapshot().unwrap(), empty);
    }
}
