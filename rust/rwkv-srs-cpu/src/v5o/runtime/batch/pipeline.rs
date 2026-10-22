//! Causal feature preparation and ordered compact updates around the block
//! wavefront. The owning guard rolls back every published component on error.

use std::collections::BTreeSet;

use super::*;
use crate::model::{evaluate_interleaved_replay_cpu, InterleavedReplayInput};
use crate::portable_simd::CpuSimdKernel;
use crate::v5o::oracle::STREAMS;
use crate::v5o::runtime::PreparedAnswerInputs;
use crate::v5o::timing::TimingContext;
use crate::v5o::weights::INPUT_WIDTH;

pub(super) fn enabled() -> bool {
    std::env::var("RWKV_SRS_V5O_FAST_PROCESS_PIPELINE")
        .map(|value| {
            !["0", "false", "no", "off"]
                .iter()
                .any(|off| value.trim().eq_ignore_ascii_case(off))
        })
        .unwrap_or(true)
}

pub(super) fn process(
    state: &mut RuntimeState,
    model: &V5oOracle,
    answers: &[(CardMetadata, Answer)],
    output: bool,
    kernel: CpuSimdKernel,
) -> Result<(Vec<AnswerOutput>, BatchUndo)> {
    let mut transaction = BatchGuard::new(state);
    let rows = prepare(&mut transaction, model, answers, |_, _| false)?;
    let evaluated = evaluate_interleaved_replay_cpu(
        &model.weights.backbone,
        &rows,
        &transaction.state.learned.neural,
        kernel,
        rayon::current_num_threads(),
        transaction.state.state_precision,
    )?;
    let mut states = evaluated.states;
    for stream in [0, 2] {
        for state in states[stream].values_mut() {
            *state = state.stored(transaction.state.state_precision)?;
        }
    }
    let results = finish(
        &mut transaction,
        model,
        &rows,
        answers,
        evaluated.logits,
        output,
    )?;
    transaction
        .journal
        .as_mut()
        .expect("prepared transaction")
        .learned
        .publish_neural(&mut transaction.state.learned, states);
    Ok((results, transaction.defer()))
}

pub(super) fn finish(
    transaction: &mut BatchGuard<'_>,
    model: &V5oOracle,
    rows: &[InterleavedReplayInput<INPUT_WIDTH>],
    answers: &[(CardMetadata, Answer)],
    logits: Vec<(Option<f32>, f32)>,
    output: bool,
) -> Result<Vec<AnswerOutput>> {
    anyhow::ensure!(
        rows.len() == answers.len() && logits.len() == rows.len(),
        "V5o replay result length changed"
    );
    let mut results = Vec::with_capacity(if output { answers.len() } else { 0 });
    for ((row, (_, answer)), (query, answer_base_logit)) in rows.iter().zip(answers).zip(logits) {
        let prediction = query
            .map(|base| transaction.state.correct(model, row.ids, base))
            .transpose()?;
        let compact = prediction
            .map(|p| {
                transaction.state.learned.compact.prepare_innovation(
                    &model.weights.compact,
                    row.ids[0],
                    row.ids[4],
                    p.probability,
                    answer.rating != 1,
                )
            })
            .transpose()?;
        transaction
            .journal
            .as_mut()
            .expect("prepared transaction")
            .learned
            .publish_compact(&mut transaction.state.learned, compact);
        if output {
            results.push(AnswerOutput {
                prediction,
                answer_base_logit,
            });
        }
    }
    Ok(results)
}

pub(super) fn prepare(
    transaction: &mut BatchGuard<'_>,
    model: &V5oOracle,
    answers: &[(CardMetadata, Answer)],
    resident: impl Fn(usize, i64) -> bool,
) -> Result<Vec<InterleavedReplayInput<INPUT_WIDTH>>> {
    let paired_retained = std::env::var("RWKV_SRS_V5O_PAIRED_RETAINED_FEATURES")
        .map(|value| {
            !["0", "false", "no", "off"]
                .iter()
                .any(|off| value.trim().eq_ignore_ascii_case(off))
        })
        .unwrap_or(true);
    prepare_with_retained_policy(transaction, model, answers, resident, paired_retained)
}

fn prepare_with_retained_policy(
    transaction: &mut BatchGuard<'_>,
    model: &V5oOracle,
    answers: &[(CardMetadata, Answer)],
    resident: impl Fn(usize, i64) -> bool,
    paired_retained: bool,
) -> Result<Vec<InterleavedReplayInput<INPUT_WIDTH>>> {
    let mut introduced: [BTreeSet<i64>; STREAMS] = std::array::from_fn(|_| BTreeSet::new());
    let mut rows = Vec::with_capacity(answers.len());
    for (metadata, answer) in answers {
        let state = &mut transaction.state;
        let PreparedAnswerInputs {
            context,
            observation,
            eligible,
            encoding,
            retained,
            timing,
            history,
        } = state.prepare_answer_inputs(model, *metadata, *answer)?;
        let identity = encoding.row;
        let mut answer_history = None;
        let query = if eligible {
            // Earlier prepared rows will initialize their real successor in
            // the wavefront. Do not synthesize zero neural state to bypass the
            // ordinary cold-card/hierarchy guard.
            if identity.state_ids.iter().enumerate().any(|(stream, id)| {
                !state.learned.neural[stream].contains_key(id)
                    && !introduced[stream].contains(id)
                    && !resident(stream, *id)
            }) {
                bail!("V5o prediction requires initialized hierarchy state");
            }
            let context = TimingContext {
                is_original_first_review: false,
                ..context
            };
            let timing = state.timing.query(context)?;
            Some(if paired_retained {
                let (query_history, history) = state
                    .retained
                    .query_answer_features_for(context.metadata, context.start_ms)?;
                answer_history = Some(history);
                RuntimeState::features_from_retained(&timing, identity, query_history)?
            } else {
                state.features(context, timing, identity, true)?
            })
        } else {
            None
        };
        let timing_features = state.timing.answer(context, observation)?;
        let features = if let Some(history) = answer_history {
            RuntimeState::features_from_retained(&timing_features, identity, history)?
        } else {
            state.features(context, timing_features, identity, false)?
        };
        rows.push(InterleavedReplayInput {
            ids: identity.state_ids,
            query,
            answer: features,
        });
        // Each staged successor has passed the same scalar validation. Journal
        // immediately, before preparing any following review that observes it.
        let journal = transaction.journal.as_mut().expect("prepared transaction");
        journal.encoding.record(state.encoding.publish(encoding)?);
        journal.retained.record(state.retained.publish(retained));
        journal.timing.record(state.timing.publish(timing));
        journal
            .history
            .get_or_insert(std::mem::replace(&mut state.history, history));
        state.epoch = state.epoch.wrapping_add(1);
        state.head = state.epoch;
        for (stream, id) in identity.state_ids.into_iter().enumerate() {
            introduced[stream].insert(id);
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_retained_pipeline_preserves_encoded_bits_and_failure_rollback() {
        let model = V5oOracle {
            weights: crate::v5o::weights::fabricated_weights(),
        };
        let rows: Vec<_> = (0..96_i64)
            .map(|i| {
                let card_id = i % 3 + 1;
                let metadata = CardMetadata {
                    card_id,
                    note_id: Some(if card_id < 3 { 10 } else { 11 }),
                    deck_id: Some(20),
                    preset_id: Some(30),
                    card_creation_ms: Some(1000 + card_id),
                };
                let finish_ms = (i / 6 + 1) * 86_400_000 + (i % 6) * 1000;
                let duration_ms = if i % 7 == 0 { 300_001 } else { 1001 };
                let answer = Answer {
                    review_id: finish_ms,
                    card_id,
                    start_ms: finish_ms - duration_ms,
                    finish_ms,
                    source_ordinal: i,
                    rating: 1 + (i % 4) as u8,
                    duration_ms,
                    is_original_first_review: i < 3,
                    scheduler_state: Some(2),
                };
                (metadata, answer)
            })
            .collect();
        for invalid in [false, true] {
            let mut inputs = rows.clone();
            if invalid {
                inputs[71].1.rating = 0;
            }
            let mut control = RuntimeState::causal(&model, 17, 0).unwrap();
            let mut candidate = RuntimeState::causal(&model, 17, 0).unwrap();
            let before = control.diagnostic_snapshot().unwrap();
            {
                let mut left = BatchGuard::new(&mut control);
                let mut right = BatchGuard::new(&mut candidate);
                let expected =
                    prepare_with_retained_policy(&mut left, &model, &inputs, |_, _| false, false);
                let actual =
                    prepare_with_retained_policy(&mut right, &model, &inputs, |_, _| false, true);
                match (expected, actual) {
                    (Ok(expected), Ok(actual)) => {
                        assert!(!invalid);
                        assert_eq!(actual.len(), expected.len());
                        for (actual, expected) in actual.iter().zip(&expected) {
                            assert_eq!(actual.ids, expected.ids);
                            assert_eq!(
                                actual.query.map(|x| x.map(f32::to_bits)),
                                expected.query.map(|x| x.map(f32::to_bits))
                            );
                            assert_eq!(
                                actual.answer.map(f32::to_bits),
                                expected.answer.map(f32::to_bits)
                            );
                        }
                    }
                    (Err(expected), Err(actual)) => {
                        assert!(invalid, "valid fixture rejected: {actual:#}");
                        assert_eq!(actual.to_string(), expected.to_string());
                    }
                    _ => panic!("paired retained preparation changed success/failure"),
                }
                assert_eq!(
                    left.state.diagnostic_snapshot().unwrap(),
                    right.state.diagnostic_snapshot().unwrap()
                );
            }
            assert_eq!(control.diagnostic_snapshot().unwrap(), before);
            assert_eq!(candidate.diagnostic_snapshot().unwrap(), before);
        }
    }
}
