//! Readable raw-input runtime. One detached answer contains every successor:
//! features, identities, recurrence and compact prediction-error memory. Until
//! publish(), cancelling or dropping that answer changes nothing.

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, Result};
use half::bf16;
use serde::{Deserialize, Serialize};

use super::compact::{sigmoid, CompactState, CompactUpdate};
use super::encoding::{keys, EncodedIdentity, EncodingState, EncodingUndo, PreparedEncoding};
use super::features::{encode, STORED_WIDTH};
use super::history::HistoryState;
use super::learned_state::{LearnedState, LearnedUndo, SavedNeural};
use super::oracle::{ModuleState, V5oOracle, STREAMS};
use super::retained::{
    CardMetadata, RetainedAnswer, RetainedHistoryState, RetainedStage, RetainedUndo, HISTORY_WIDTH,
};
use super::timing::{
    AnswerObservation, PreparedTiming, TimingContext, TimingStage, TimingState, TimingUndo,
};
use super::weights::{INPUT_SCHEMA, INPUT_WIDTH};

mod batch;
pub(crate) mod checkpoint;
mod cpu;
mod gpu;
#[cfg(any(test, feature = "v5o-qualification"))]
mod population;
pub(crate) use batch::BatchUndo;
pub(crate) use cpu::CpuExecution;
pub(crate) use gpu::GpuQueryRows;

static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug)]
pub(crate) struct Query {
    pub card_id: i64,
    pub target_timestamp_ms: i64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Answer {
    pub review_id: i64,
    pub card_id: i64,
    pub start_ms: i64,
    pub finish_ms: i64,
    pub source_ordinal: i64,
    pub rating: u8,
    pub duration_ms: i64,
    pub is_original_first_review: bool,
    pub scheduler_state: Option<i64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Prediction {
    pub logit: f32,
    pub probability: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AnswerOutput {
    /// The reference emits no query for a learning row or retained-prefix
    /// anchor. Those answers must not create compact prediction innovations.
    pub prediction: Option<Prediction>,
    pub answer_base_logit: f32,
}

pub(crate) struct PreparedAnswer {
    pub output: AnswerOutput,
    owner: u64,
    epoch: u64,
    encoding: PreparedEncoding,
    retained: RetainedStage,
    timing: TimingStage,
    states: [ModuleState; STREAMS],
    compact: Option<CompactUpdate>,
    history: HistoryState,
}

pub(crate) struct RuntimeUndo {
    owner: u64,
    after_head: u64,
    previous_head: u64,
    encoding: EncodingUndo,
    retained: RetainedUndo,
    timing: TimingUndo,
    learned: LearnedUndo,
    history: HistoryState,
}

/// Deterministic preparation common to scalar and pipelined replay.
struct PreparedAnswerInputs {
    context: TimingContext,
    observation: AnswerObservation,
    eligible: bool,
    encoding: PreparedEncoding,
    retained: RetainedStage,
    timing: TimingStage,
    history: HistoryState,
}

pub(crate) struct RuntimeState {
    model_sha256: String,
    encoding: EncodingState,
    retained: RetainedHistoryState,
    timing: TimingState,
    pub(super) learned: LearnedState,
    pub(crate) state_precision: crate::state_precision::StatePrecision,
    history: HistoryState,
    owner: u64,
    epoch: u64,
    // Unlike epoch, this follows the undo branch. Undoing B then A is legal;
    // a stale detached answer or an undo from another branch is not.
    head: u64,
    // A committed GPU replay may own newer recurrence than `learned.neural`.
    // Never serialize or evaluate those stale host tensors without syncing.
    neural_deferred: bool,
    // Features and identity assignments remain complete; only recurrent
    // tensors outside this scope may be absent from a selective runtime.
    partial_checkpoint: Option<checkpoint::PartialState>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DiagnosticSnapshot {
    format: String,
    input_schema: String,
    model_sha256: String,
    encoding: Vec<u8>,
    retained: RetainedHistoryState,
    timing: TimingState,
    neural: SavedNeural,
    compact: CompactState,
    history: HistoryState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    partial_checkpoint: Option<checkpoint::PartialState>,
}

impl RuntimeState {
    pub(crate) fn configure_state_precision(
        &mut self,
        precision: crate::state_precision::StatePrecision,
    ) -> Result<()> {
        for stream in [0, 2] {
            for state in self.learned.neural[stream].values_mut() {
                *state = state.stored(precision)?;
            }
        }
        self.state_precision = precision;
        Ok(())
    }

    pub fn causal(model: &V5oOracle, seed: u64, phase: i64) -> Result<Self> {
        Self::new(model, [], phase, EncodingState::causal(seed))
    }

    pub fn history(&self) -> HistoryState {
        self.history
    }

    pub fn rollover_phase_ms(&self) -> i64 {
        self.timing.rollover_phase_ms()
    }

    pub fn metadata(&self, card_id: i64) -> Result<CardMetadata> {
        let metadata = self.retained.metadata(card_id)?;
        self.require_checkpoint_scope(metadata)?;
        Ok(metadata)
    }

    pub(crate) fn live_card_anchor(&self, card_id: i64) -> Result<(CardMetadata, i64)> {
        self.metadata(card_id)?;
        self.timing.live_card_anchor(card_id)
    }

    pub fn new(
        model: &V5oOracle,
        catalog: impl IntoIterator<Item = CardMetadata>,
        rollover_phase_ms: i64,
        encoding: EncodingState,
    ) -> Result<Self> {
        Ok(Self {
            model_sha256: model.weights.artifact_sha256.clone(),
            encoding,
            retained: RetainedHistoryState::new(catalog, rollover_phase_ms)?,
            timing: TimingState::new(rollover_phase_ms)?,
            learned: LearnedState::default(),
            state_precision: Default::default(),
            history: HistoryState::default(),
            owner: NEXT_OWNER.fetch_add(1, Ordering::Relaxed),
            epoch: 0,
            head: 0,
            neural_deferred: false,
            partial_checkpoint: None,
        })
    }

    pub(crate) fn causal_with_catalog(
        model: &V5oOracle,
        catalog: impl IntoIterator<Item = CardMetadata>,
        seed: u64,
        rollover_phase_ms: i64,
    ) -> Result<Self> {
        Self::new(
            model,
            catalog,
            rollover_phase_ms,
            EncodingState::causal(seed),
        )
    }

    fn check_model(&self, model: &V5oOracle) -> Result<()> {
        if self.model_sha256 != model.weights.artifact_sha256 {
            bail!("V5o runtime belongs to a different model artifact");
        }
        Ok(())
    }

    pub(crate) fn require_host_neural(&self) -> Result<()> {
        if self.neural_deferred {
            bail!("V5o recurrent state is GPU-resident; synchronize before accessing CPU state");
        }
        Ok(())
    }

    fn features(
        &self,
        context: TimingContext,
        timing: PreparedTiming,
        identity: EncodedIdentity,
        query: bool,
    ) -> Result<[f32; INPUT_WIDTH]> {
        let history = self
            .retained
            .features_for(context.metadata, context.start_ms, query)?;
        Self::features_from_retained(&timing, identity, history)
    }

    fn features_from_retained(
        timing: &PreparedTiming,
        identity: EncodedIdentity,
        history: [f32; HISTORY_WIDTH],
    ) -> Result<[f32; INPUT_WIDTH]> {
        let stored = Self::store_features(timing, history);
        encode(
            &stored,
            &identity.codes,
            timing.day_offset,
            timing.first_day_offset,
            &identity.baselines,
        )
    }

    #[cfg(any(test, feature = "v5o-qualification"))]
    fn stored_features(
        &self,
        context: TimingContext,
        timing: &PreparedTiming,
        query: bool,
    ) -> Result<[f32; STORED_WIDTH]> {
        let history = self
            .retained
            .features_for(context.metadata, context.start_ms, query)?;
        Ok(Self::store_features(timing, history))
    }

    fn store_features(
        timing: &PreparedTiming,
        history: [f32; HISTORY_WIDTH],
    ) -> [f32; STORED_WIDTH] {
        let mut stored = [0.0; STORED_WIDTH];
        stored[..55].copy_from_slice(&timing.stored);
        for (value, history) in stored[55..].iter_mut().zip(history) {
            *value = bf16::from_f32(history).to_f32();
        }
        stored
    }

    fn query_features(&self, query: Query) -> Result<([f32; INPUT_WIDTH], EncodedIdentity)> {
        self.require_host_neural()?;
        let metadata = self.metadata(query.card_id)?;
        if !self.retained.has_answer(query.card_id) {
            bail!("V5o prediction requires a retained answer for this card");
        }
        let identity = self.encoding.prepare(keys(metadata))?.row;
        if self
            .learned
            .state_refs(identity.state_ids)
            .iter()
            .any(Option::is_none)
        {
            bail!("V5o prediction requires initialized hierarchy state");
        }
        let context = TimingContext {
            metadata,
            start_ms: query.target_timestamp_ms,
            is_original_first_review: false,
        };
        Ok((
            self.features(context, self.timing.query(context)?, identity, true)?,
            identity,
        ))
    }

    fn correct(&self, model: &V5oOracle, ids: [i64; STREAMS], base: f32) -> Result<Prediction> {
        let logit =
            self.learned
                .compact
                .corrected_logit(&model.weights.compact, ids[0], ids[4], base)?;
        Ok(Prediction {
            logit,
            probability: sigmoid(logit),
        })
    }

    pub fn predict(&self, model: &V5oOracle, query: Query) -> Result<Prediction> {
        let mut values = self.predict_many(model, &[query], 1)?;
        Ok(values.pop().expect("one query"))
    }

    /// Every row sees the same committed snapshot. Neither query ordering nor
    /// chunk size advances clocks, identities, recurrence, or compact memory.
    pub fn predict_many(
        &self,
        model: &V5oOracle,
        queries: &[Query],
        batch_size: usize,
    ) -> Result<Vec<Prediction>> {
        self.check_model(model)?;
        if batch_size == 0 {
            bail!("V5o prediction batch_size must be positive");
        }
        let mut output = Vec::with_capacity(queries.len());
        for chunk in queries.chunks(batch_size) {
            let rows: Vec<_> = chunk
                .iter()
                .map(|q| self.query_features(*q))
                .collect::<Result<_>>()?;
            let features: Vec<_> = rows.iter().map(|(f, _)| f.to_vec()).collect();
            let states: Vec<_> = rows
                .iter()
                .map(|(_, ids)| self.learned.state_refs(ids.state_ids))
                .collect();
            let logits = model.predict_batch(&features, &states)?;
            for ((_, identity), logit) in rows.into_iter().zip(logits) {
                output.push(self.correct(model, identity.state_ids, logit)?);
            }
        }
        Ok(output)
    }

    pub fn prepare_answer(&self, model: &V5oOracle, answer: Answer) -> Result<PreparedAnswer> {
        let metadata = self.retained.metadata(answer.card_id)?;
        self.prepare_answer_for(model, metadata, answer)
    }

    pub fn prepare_answer_for(
        &self,
        model: &V5oOracle,
        metadata: CardMetadata,
        answer: Answer,
    ) -> Result<PreparedAnswer> {
        self.prepare_answer_for_execution(model, metadata, answer, CpuExecution::Oracle)
    }

    fn prepare_answer_inputs(
        &self,
        model: &V5oOracle,
        metadata: CardMetadata,
        answer: Answer,
    ) -> Result<PreparedAnswerInputs> {
        self.check_model(model)?;
        self.require_checkpoint_scope(metadata)?;
        // A separate explicit paired-query protocol may persist pending state;
        // ordinary raw processing never silently consumes or ignores one.
        if self.learned.compact.pending.is_some() {
            bail!("V5o ordinary processing cannot consume an explicit paired query");
        }
        let context = TimingContext {
            metadata,
            start_ms: answer.start_ms,
            is_original_first_review: answer.is_original_first_review,
        };
        let observation = AnswerObservation {
            rating: answer.rating,
            duration_ms: answer.duration_ms,
            scheduler_state: answer.scheduler_state,
        };
        let eligible = self.retained.has_answer(answer.card_id);
        let retained = self.retained.stage_answer_for(
            metadata,
            RetainedAnswer {
                card_id: answer.card_id,
                start_ms: answer.start_ms,
                finish_ms: answer.finish_ms,
                source_ordinal: answer.source_ordinal,
                rating: answer.rating,
                duration_ms: Some(answer.duration_ms as f64),
                is_original_first_review: answer.is_original_first_review,
                interval_known: eligible,
            },
        )?;
        let timing = self.timing.stage_answer(
            context,
            observation,
            answer.finish_ms,
            answer.source_ordinal,
        )?;
        let encoding = self.encoding.prepare(keys(metadata))?;
        Ok(PreparedAnswerInputs {
            context,
            observation,
            eligible,
            encoding,
            retained,
            timing,
            history: self
                .history
                .advance(metadata, answer, self.rollover_phase_ms())?,
        })
    }

    fn prepare_answer_for_execution(
        &self,
        model: &V5oOracle,
        metadata: CardMetadata,
        answer: Answer,
        execution: CpuExecution,
    ) -> Result<PreparedAnswer> {
        self.require_host_neural()?;
        let PreparedAnswerInputs {
            context,
            observation,
            eligible,
            encoding,
            retained,
            timing,
            history,
        } = self.prepare_answer_inputs(model, metadata, answer)?;
        let (prediction, evaluated) = match execution {
            CpuExecution::Oracle => {
                let prediction = if eligible {
                    Some(self.predict(
                        model,
                        Query {
                            card_id: answer.card_id,
                            target_timestamp_ms: answer.start_ms,
                        },
                    )?)
                } else {
                    None
                };
                let features = self.features(
                    context,
                    self.timing.answer(context, observation)?,
                    encoding.row,
                    false,
                )?;
                let evaluated =
                    model.evaluate(&features, self.learned.state_refs(encoding.row.state_ids))?;
                (prediction, evaluated)
            }
            CpuExecution::Fast(kernel) => self.fast_answer_neural(
                model,
                context,
                observation,
                encoding.row,
                eligible,
                kernel,
            )?,
        };
        let compact = prediction
            .map(|p| {
                self.learned.compact.prepare_innovation(
                    &model.weights.compact,
                    encoding.row.state_ids[0],
                    encoding.row.state_ids[4],
                    p.probability,
                    answer.rating != 1,
                )
            })
            .transpose()?;
        let mut next_states = evaluated.next_states;
        for stream in [0, 2] {
            next_states[stream] = next_states[stream].stored(self.state_precision)?;
        }
        Ok(PreparedAnswer {
            output: AnswerOutput {
                prediction,
                answer_base_logit: evaluated.base_logit,
            },
            owner: self.owner,
            epoch: self.epoch,
            encoding,
            retained,
            timing,
            states: next_states,
            compact,
            history,
        })
    }

    pub fn publish(&mut self, stage: PreparedAnswer) -> Result<RuntimeUndo> {
        if stage.owner != self.owner || stage.epoch != self.epoch {
            bail!("stale or foreign V5o answer publication");
        }
        let ids = stage.encoding.row.state_ids;
        // This is the last fallible check. Remaining operations install already
        // validated, owned successors and cannot report a recoverable error.
        let encoding = self.encoding.publish(stage.encoding)?;
        let retained = self.retained.publish(stage.retained);
        let timing = self.timing.publish(stage.timing);
        let learned = self.learned.publish(ids, stage.states, stage.compact);
        let history = std::mem::replace(&mut self.history, stage.history);
        self.epoch = self.epoch.wrapping_add(1);
        let previous_head = std::mem::replace(&mut self.head, self.epoch);
        Ok(RuntimeUndo {
            owner: self.owner,
            after_head: self.head,
            previous_head,
            encoding,
            retained,
            timing,
            learned,
            history,
        })
    }

    pub fn undo(&mut self, undo: RuntimeUndo) -> Result<()> {
        if undo.owner != self.owner || undo.after_head != self.head {
            bail!("V5o undo is foreign, stale, or not the latest answer");
        }
        self.learned.undo(undo.learned);
        self.timing.undo(undo.timing);
        self.retained.undo(undo.retained);
        self.encoding.undo(undo.encoding);
        self.history = undo.history;
        self.head = undo.previous_head;
        self.epoch = self.epoch.wrapping_add(1);
        Ok(())
    }

    pub fn process(&mut self, model: &V5oOracle, answer: Answer) -> Result<AnswerOutput> {
        let prepared = self.prepare_answer(model, answer)?;
        let output = prepared.output;
        self.publish(prepared)?;
        Ok(output)
    }

    /// Diagnostic continuation only. The public native checkpoint must attach
    /// its versioned history contract and bounded/validated binary decoder.
    pub fn diagnostic_snapshot(&self) -> Result<Vec<u8>> {
        self.require_host_neural()?;
        Ok(serde_json::to_vec(&DiagnosticSnapshot {
            format: "rwkv_srs_v5o_raw_oracle_state_v1".into(),
            input_schema: INPUT_SCHEMA.into(),
            model_sha256: self.model_sha256.clone(),
            encoding: self.encoding.snapshot()?,
            retained: self.retained.clone(),
            timing: self.timing.clone(),
            neural: self.learned.save_neural()?,
            compact: self.learned.compact.clone(),
            history: self.history,
            partial_checkpoint: self.partial_checkpoint.clone(),
        })?)
    }

    pub fn from_diagnostic_snapshot(model: &V5oOracle, bytes: &[u8]) -> Result<Self> {
        let saved: DiagnosticSnapshot = serde_json::from_slice(bytes)?;
        if saved.format != "rwkv_srs_v5o_raw_oracle_state_v1"
            || saved.input_schema != INPUT_SCHEMA
            || saved.model_sha256 != model.weights.artifact_sha256
        {
            bail!("V5o raw state model/schema identity differs");
        }
        Ok(Self {
            model_sha256: saved.model_sha256,
            encoding: EncodingState::from_snapshot(&saved.encoding)?,
            retained: saved.retained,
            timing: saved.timing,
            learned: LearnedState::from_saved(saved.neural, saved.compact)?,
            state_precision: Default::default(),
            history: saved.history,
            owner: NEXT_OWNER.fetch_add(1, Ordering::Relaxed),
            epoch: 0,
            head: 0,
            neural_deferred: false,
            partial_checkpoint: saved.partial_checkpoint,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> V5oOracle {
        V5oOracle {
            weights: super::super::weights::fabricated_weights(),
        }
    }

    fn state(model: &V5oOracle) -> RuntimeState {
        RuntimeState::new(
            model,
            [1, 2, 3].map(|card_id| CardMetadata {
                card_id,
                note_id: Some(10),
                deck_id: Some(20),
                preset_id: Some(30),
                card_creation_ms: Some(1000 + card_id),
            }),
            0,
            EncodingState::causal(12345),
        )
        .unwrap()
    }

    fn answer(card_id: i64, start_ms: i64, first: bool) -> Answer {
        Answer {
            review_id: start_ms + 1000,
            card_id,
            start_ms,
            finish_ms: start_ms + 1000,
            source_ordinal: start_ms,
            rating: 3,
            duration_ms: 1000,
            is_original_first_review: first,
            scheduler_state: Some(2),
        }
    }

    #[test]
    fn detached_publication_cancellation_stale_tokens_and_lifo_undo() {
        let model = model();
        let mut state = state(&model);
        let original = state.diagnostic_snapshot().unwrap();
        let first = answer(1, 5000, true);
        let stage = state.prepare_answer(&model, first).unwrap();
        let stale = state.prepare_answer(&model, first).unwrap();
        assert!(stage.output.prediction.is_none());
        assert_eq!(state.diagnostic_snapshot().unwrap(), original);
        let undo_a = state.publish(stage).unwrap();
        let after_a = state.diagnostic_snapshot().unwrap();
        assert!(state.publish(stale).is_err());
        assert_eq!(state.diagnostic_snapshot().unwrap(), after_a);
        let second = answer(2, 7000, true);
        drop(state.prepare_answer(&model, second).unwrap());
        assert_eq!(state.diagnostic_snapshot().unwrap(), after_a);
        let stale_after_undo = state.prepare_answer(&model, second).unwrap();
        let stage = state.prepare_answer(&model, second).unwrap();
        let undo_b = state.publish(stage).unwrap();
        state.undo(undo_b).unwrap();
        assert_eq!(state.diagnostic_snapshot().unwrap(), after_a);
        assert!(state.publish(stale_after_undo).is_err());
        state.undo(undo_a).unwrap();
        assert_eq!(state.diagnostic_snapshot().unwrap(), original);
        // Even identical serialized state does not share publication authority.
        let other = RuntimeState::from_diagnostic_snapshot(&model, &original).unwrap();
        let foreign = other.prepare_answer(&model, first).unwrap();
        assert!(state.publish(foreign).is_err());
        assert_eq!(state.diagnostic_snapshot().unwrap(), original);
    }

    #[test]
    fn ranking_is_observational_and_anchor_answers_have_no_innovation() {
        let model = model();
        let mut state = state(&model);
        let query = Query {
            card_id: 1,
            target_timestamp_ms: 20_000,
        };
        assert!(state.predict(&model, query).is_err());
        // A mature retained-prefix anchor is not an original learning review.
        assert!(state
            .process(&model, answer(1, 5000, false))
            .unwrap()
            .prediction
            .is_none());
        assert!(state.learned.compact.cards.is_empty());
        assert!(state.learned.compact.users.is_empty());
        let before = state.diagnostic_snapshot().unwrap();
        let predicted = state.predict(&model, query).unwrap();
        assert_eq!(predicted.probability, 0.5);
        let many = state
            .predict_many(&model, &[query, query, query], 2)
            .unwrap();
        assert_eq!(many, vec![predicted; 3]);
        assert!(state.predict_many(&model, &[], 0).is_err());
        assert_eq!(state.diagnostic_snapshot().unwrap(), before);
        let stage = state
            .prepare_answer(&model, answer(1, 20_000, false))
            .unwrap();
        assert_eq!(stage.output.prediction, Some(predicted));
        let undo = state.publish(stage).unwrap();
        assert_eq!(state.learned.compact.cards[&0], [0.25; 8]);
        assert_eq!(state.learned.compact.users[&0], [0.25; 8]);
        assert!(state.learned.compact.pending.is_none());
        state.undo(undo).unwrap();
        assert_eq!(state.diagnostic_snapshot().unwrap(), before);
    }

    #[test]
    fn answer_validation_and_model_errors_leave_all_state_unchanged() {
        let model = model();
        let mut state = state(&model);
        state.process(&model, answer(1, 5000, true)).unwrap();
        let before = state.diagnostic_snapshot().unwrap();
        let valid = answer(1, 8000, false);
        let mut invalid = [valid; 6];
        invalid[0].rating = 0;
        invalid[1].duration_ms += 1;
        invalid[2].is_original_first_review = true;
        invalid[3].card_id = 99;
        invalid[4].start_ms = 4000;
        invalid[4].finish_ms = 5000;
        invalid[5] = answer(1, 5000, false);
        for answer in invalid {
            assert!(state.prepare_answer(&model, answer).is_err());
            assert_eq!(state.diagnostic_snapshot().unwrap(), before);
        }
        let mut wrong_model = self::model();
        wrong_model.weights.artifact_sha256 = "another model".into();
        assert!(state.prepare_answer(&wrong_model, valid).is_err());
        assert!(state
            .predict(
                &wrong_model,
                Query {
                    card_id: 1,
                    target_timestamp_ms: 8000
                }
            )
            .is_err());
        assert_eq!(state.diagnostic_snapshot().unwrap(), before);
    }

    #[test]
    fn reload_and_discarded_process_results_preserve_complete_state() {
        let model = model();
        let mut baseline = state(&model);
        let mut state_only = state(&model);
        for row in [
            answer(1, 5000, true),
            answer(2, 7000, false),
            answer(1, 9000, false),
            answer(2, 11000, false),
        ] {
            let expected = baseline.process(&model, row).unwrap();
            let stage = state_only.prepare_answer(&model, row).unwrap();
            assert_eq!(stage.output, expected);
            // Suppressing output must not skip the immediate query/innovation.
            state_only.publish(stage).unwrap();
            let checkpoint = state_only.diagnostic_snapshot().unwrap();
            assert_eq!(checkpoint, baseline.diagnostic_snapshot().unwrap());
            state_only = RuntimeState::from_diagnostic_snapshot(&model, &checkpoint).unwrap();
            assert_eq!(state_only.diagnostic_snapshot().unwrap(), checkpoint);
        }
        let original = baseline.diagnostic_snapshot().unwrap();
        let value: serde_json::Value = serde_json::from_slice(&original).unwrap();
        for key in ["format", "input_schema", "model_sha256"] {
            let mut changed = value.clone();
            changed[key] = serde_json::json!("wrong");
            assert!(RuntimeState::from_diagnostic_snapshot(
                &model,
                &serde_json::to_vec(&changed).unwrap()
            )
            .is_err());
        }
        let mut wrong_width = value;
        wrong_width["neural"][0]["0"]["time"][0] = serde_json::json!([]);
        assert!(RuntimeState::from_diagnostic_snapshot(
            &model,
            &serde_json::to_vec(&wrong_width).unwrap()
        )
        .is_err());
    }

    #[test]
    fn batch_replay_state_only_and_partial_failure_share_complete_state() {
        let model = model();
        let mut scalar = state(&model);
        let mut batch = state(&model);
        let mut state_only = state(&model);
        let answers = [
            answer(1, 5000, true),
            answer(2, 7000, false),
            answer(1, 9000, false),
            answer(2, 11000, false),
        ];
        let expected: Vec<_> = answers
            .iter()
            .map(|a| scalar.process(&model, *a).unwrap())
            .collect();
        assert_eq!(batch.process_many(&model, &answers).unwrap(), expected);
        assert_eq!(
            state_only.build_state_only(&model, &answers).unwrap(),
            answers.len()
        );
        assert_eq!(
            scalar.diagnostic_snapshot().unwrap(),
            batch.diagnostic_snapshot().unwrap()
        );
        assert_eq!(
            scalar.diagnostic_snapshot().unwrap(),
            state_only.diagnostic_snapshot().unwrap()
        );

        let before = batch.diagnostic_snapshot().unwrap();
        let mut bad = answer(1, 19000, false);
        bad.duration_ms += 1;
        let failure = [answer(1, 15000, false), answer(3, 17000, true), bad];
        assert!(batch.process_many(&model, &failure).is_err());
        assert_eq!(batch.diagnostic_snapshot().unwrap(), before);
        assert!(batch.build_state_only(&model, &failure).is_err());
        assert_eq!(batch.diagnostic_snapshot().unwrap(), before);
    }

    #[test]
    fn batch_drop_and_unwind_restore_state_and_preserve_prior_scalar_undo() {
        let model = model();
        let mut state = state(&model);
        let original = state.diagnostic_snapshot().unwrap();
        let stage = state.prepare_answer(&model, answer(1, 5000, true)).unwrap();
        let undo = state.publish(stage).unwrap();
        let before = state.diagnostic_snapshot().unwrap();
        {
            let mut transaction = batch::BatchGuard::new(&mut state);
            transaction.apply(&model, answer(2, 7000, true)).unwrap();
            transaction.apply(&model, answer(1, 9000, false)).unwrap();
        }
        assert_eq!(state.diagnostic_snapshot().unwrap(), before);
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut transaction = batch::BatchGuard::new(&mut state);
            transaction.apply(&model, answer(2, 7000, true)).unwrap();
            transaction.apply(&model, answer(1, 9000, false)).unwrap();
            panic!("simulated caller cancellation before publication");
        }));
        assert!(unwind.is_err());
        assert_eq!(state.diagnostic_snapshot().unwrap(), before);
        state.undo(undo).unwrap();
        assert_eq!(state.diagnostic_snapshot().unwrap(), original);
    }

    #[test]
    fn pipeline_worker_failure_rolls_back_prepared_features_and_preserves_prior_undo() {
        let mut model = model();
        let mut state = state(&model);
        let original = state.diagnostic_snapshot().unwrap();
        let first = state.prepare_answer(&model, answer(1, 5000, true)).unwrap();
        let undo = state.publish(first).unwrap();
        let before = state.diagnostic_snapshot().unwrap();
        // Inject a kernel error in the LAST block, after causal features and
        // earlier block stages have completed. Production weights are immutable
        // and validated; this mutation is possible only in this native test.
        model.weights.backbone.rwkv_modules[4].blocks[3]
            .channel_mixer
            .layer_norm
            .weight =
            candle_core::Tensor::zeros(127, candle_core::DType::F32, &candle_core::Device::Cpu)
                .unwrap();
        let rows: Vec<_> = (0..64)
            .map(|i| {
                let card = if i % 2 == 0 { 2 } else { 1 };
                (
                    state.retained.metadata(card).unwrap(),
                    answer(card, 7000 + i * 2000, i == 0),
                )
            })
            .collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let error = pool
            .install(|| {
                state.qualify_process_pipeline(
                    &model,
                    &rows,
                    true,
                    crate::portable_simd::CpuSimdKernel::Scalar,
                )
            })
            .unwrap_err();
        assert!(error.to_string().contains("stream 4 layer 3"), "{error}");
        assert_eq!(state.diagnostic_snapshot().unwrap(), before);
        state.undo(undo).unwrap();
        assert_eq!(state.diagnostic_snapshot().unwrap(), original);
    }

    #[test]
    fn dynamic_catalog_growth_has_sparse_deferred_undo_and_atomic_failure() {
        let model = model();
        let mut state = RuntimeState::causal(&model, 12345, 0).unwrap();
        let original = state.diagnostic_snapshot().unwrap();
        let metadata = CardMetadata {
            card_id: 1,
            note_id: Some(10),
            deck_id: Some(20),
            preset_id: Some(30),
            card_creation_ms: Some(1001),
        };
        let first = answer(1, 5000, true);
        let (outputs, undo) = state
            .process_many_for_deferred(&model, &[(metadata, first)], true)
            .unwrap();
        assert!(outputs[0].prediction.is_none());
        assert_eq!(state.metadata(1).unwrap(), metadata);
        assert_eq!(state.history().count, 1);
        assert_eq!(
            state.history().hex_digest(),
            "c8f7d00482507bfa7a5ad9a9879032ad175595bfda43931c29140f2237cb9028"
        );
        let after_first = state.diagnostic_snapshot().unwrap();
        let second_metadata = CardMetadata {
            card_id: 2,
            card_creation_ms: Some(1002),
            ..metadata
        };
        let (_, later) = state
            .process_many_for_deferred(
                &model,
                &[
                    (second_metadata, answer(2, 7000, true)),
                    (metadata, answer(1, 9000, false)),
                ],
                false,
            )
            .unwrap();
        assert_eq!(state.history().count, 3);
        later.restore(&mut state).unwrap();
        assert_eq!(state.diagnostic_snapshot().unwrap(), after_first);
        assert!(state.metadata(2).is_err());
        let changed = CardMetadata {
            deck_id: Some(99),
            ..metadata
        };
        assert!(state
            .process_many_for_deferred(
                &model,
                &[
                    (second_metadata, answer(2, 7000, true)),
                    (changed, answer(1, 9000, false))
                ],
                true
            )
            .is_err());
        assert_eq!(state.diagnostic_snapshot().unwrap(), after_first);
        let colliding = CardMetadata {
            card_id: 3,
            ..metadata
        };
        assert!(state
            .prepare_answer_for(&model, colliding, answer(3, 7000, true))
            .is_err());
        undo.restore(&mut state).unwrap();
        assert_eq!(state.diagnostic_snapshot().unwrap(), original);
        // Undo must also remove the creation collision index.
        assert!(state
            .prepare_answer_for(&model, colliding, answer(3, 5000, true))
            .is_ok());
    }
}
