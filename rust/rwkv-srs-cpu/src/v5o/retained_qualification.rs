//! Bundle-only independent checks for the raw causal history/summary block.

use std::collections::BTreeMap;
use std::{fs, path::Path};

use anyhow::{bail, Context, Result};
use half::bf16;
use serde::Deserialize;
use serde_json::{json, Value};

use super::oracle::V5oOracle;
use super::retained::{CardMetadata, RetainedAnswer, RetainedHistoryState, HISTORY_WIDTH};
use super::runtime::{Answer, Query, RuntimeState};
use super::timing::{AnswerObservation, TimingContext, TimingState};

mod cpu;

#[derive(Deserialize)]
struct CatalogFile {
    format: String,
    cases: BTreeMap<String, Catalog>,
}

#[derive(Deserialize)]
struct Catalog {
    cards: Vec<CardMetadata>,
    day_anchor: i64,
    source_reviews: Vec<RawReview>,
}

#[derive(Deserialize, PartialEq)]
struct RawReview {
    card_id: i64,
    review_start_ms_approx: i64,
    review_finish_ms: i64,
    source_review_ordinal: i64,
    rating: u8,
    state: Option<i64>,
    duration: Option<f64>,
    // The golden JSON serializes this nullable day interval as e.g. -1.0.
    // Routing IDs and millisecond timestamps above still deserialize as i64.
    elapsed_days: Option<f64>,
    is_original_first_review: bool,
}

#[derive(Deserialize)]
struct RawGolden {
    raw_retained_reviews: Vec<RawReview>,
    stored_features_bf16_as_fp32: Vec<Vec<f32>>,
    review_ths: Vec<usize>,
    is_query: Vec<bool>,
    day_offsets: Vec<i64>,
    day_offsets_first: Vec<i64>,
    membership_mask: Vec<bool>,
    probabilities: Vec<f32>,
    corrected_logits: Vec<f32>,
    answer_snapshot_model_rows_consumed: usize,
}

#[derive(Deserialize)]
struct SummaryVectors {
    query: Vec<f32>,
    answer: Vec<f32>,
}

// Integers/identities remain exact; only genuinely floating state gets a
// numerical comparison. Reference extras are schemas/provenance, not inputs.
fn compare_state(actual: &Value, expected: &Value, path: &str) -> Result<()> {
    match (actual, expected) {
        (Value::Object(a), Value::Object(b)) => {
            for (key, value) in a {
                compare_state(
                    value,
                    b.get(key)
                        .with_context(|| format!("missing {path}/{key}"))?,
                    &format!("{path}/{key}"),
                )?;
            }
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => {
            for (index, (a, b)) in a.iter().zip(b).enumerate() {
                compare_state(a, b, &format!("{path}/{index}"))?;
            }
        }
        (Value::Number(a), Value::Number(b)) if a.is_f64() && b.is_f64() => {
            if (a.as_f64().unwrap() - b.as_f64().unwrap()).abs() > 1e-12 {
                bail!("retained state float differs at {path}");
            }
        }
        _ if actual == expected => {}
        _ => bail!("retained state differs at {path}"),
    }
    Ok(())
}

fn qualify_case(model: &V5oOracle, root: &Path, catalog: Catalog) -> Result<Value> {
    let golden: RawGolden = serde_json::from_slice(&fs::read(root.join("golden_reference.json"))?)?;
    let vectors: Vec<SummaryVectors> =
        serde_json::from_slice(&fs::read(root.join("deterministic_summary_vectors.json"))?)?;
    let rows = golden.review_ths.len();
    if golden.raw_retained_reviews.len() != vectors.len()
        || golden.stored_features_bf16_as_fp32.len() != rows
        || golden.is_query.len() != rows
        || golden.day_offsets.len() != rows
        || golden.day_offsets_first.len() != rows
        || golden.probabilities.len() != rows
        || golden.corrected_logits.len() != rows
        || golden
            .stored_features_bf16_as_fp32
            .iter()
            .any(|row| row.len() != 149)
    {
        bail!("raw feature case dimensions differ");
    }
    let metadata: BTreeMap<_, _> = catalog
        .cards
        .iter()
        .map(|card| (card.card_id, *card))
        .collect();
    let encoding = super::qualification::frozen_encoding(root, &metadata)?;
    let encoding_bytes = encoding.snapshot()?;
    if super::encoding::EncodingState::from_snapshot(&encoding_bytes)?.snapshot()? != encoding_bytes
    {
        bail!("frozen identity reload differs");
    }
    let source_count = catalog.source_reviews.len();
    let membership: Vec<_> = catalog
        .source_reviews
        .iter()
        .map(|row| metadata.contains_key(&row.card_id))
        .collect();
    if membership != golden.membership_mask {
        bail!("source membership mask differs before feature construction");
    }
    let retained: Vec<_> = catalog
        .source_reviews
        .into_iter()
        .filter(|row| metadata.contains_key(&row.card_id))
        .collect();
    if retained != golden.raw_retained_reviews {
        bail!("filtered raw source differs from retained golden rows");
    }
    let mut state =
        RetainedHistoryState::new(catalog.cards, catalog.day_anchor.rem_euclid(86_400_000))?;
    let mut timing = TimingState::new(catalog.day_anchor.rem_euclid(86_400_000))?;
    let mut runtime = RuntimeState::new(
        model,
        metadata.values().copied(),
        catalog.day_anchor.rem_euclid(86_400_000),
        encoding,
    )?;
    let mut max_error = 0.0_f32;
    let mut max_raw_probability_error = 0.0_f32;
    let mut max_raw_logit_error = 0.0_f32;
    let mut max_raw_state_error = 0.0_f64;
    let mut max_raw_batch_error = 0.0_f32;
    let mut model_row = 0;
    let mut reconstructed = Vec::new();
    let mut offsets = Vec::new();
    let mut first_offsets = Vec::new();
    let mut raw_answers = Vec::new();
    let mut raw_outputs = Vec::new();
    for (index, (raw, expected)) in retained.iter().zip(vectors).enumerate() {
        let first_model_row = model_row;
        if raw
            .elapsed_days
            .is_some_and(|days| !days.is_finite() || days.fract() != 0.0 || days < -1.0)
        {
            bail!("invalid golden day interval");
        }
        if !state.contains_card(raw.card_id) {
            bail!("retained golden contains a card outside its catalog");
        }
        let duration = raw.duration.context("golden duration missing")?;
        if duration < 0.0 || duration.fract() != 0.0 || duration >= i64::MAX as f64 {
            bail!("golden duration is not an exact integer millisecond interval");
        }
        let context = TimingContext {
            metadata: metadata[&raw.card_id],
            start_ms: raw.review_start_ms_approx,
            is_original_first_review: raw.is_original_first_review,
        };
        let observation = AnswerObservation {
            rating: raw.rating,
            duration_ms: duration as i64,
            scheduler_state: raw.state,
        };
        let before = serde_json::to_vec(&state)?;
        let timing_before = serde_json::to_vec(&timing)?;
        for (query, expected) in [(true, expected.query), (false, expected.answer)] {
            let actual = state.features(raw.card_id, raw.review_start_ms_approx, query)?;
            if expected.len() != HISTORY_WIDTH {
                bail!("raw summary width mismatch");
            }
            for (column, (a, b)) in actual.iter().zip(expected).enumerate() {
                max_error = max_error.max((a - b).abs());
                if bf16::from_f32(*a) != bf16::from_f32(b) {
                    bail!("summary BF16 mismatch at source {index}, query={query}, column={column}: {a} != {b}");
                }
            }
            if model_row < golden.review_ths.len()
                && golden.review_ths[model_row] == index + 1
                && golden.is_query[model_row] == query
            {
                let stored = &golden.stored_features_bf16_as_fp32[model_row];
                let first = if query {
                    timing.query(context)?
                } else {
                    timing.answer(context, observation)?
                };
                for (column, (a, b)) in first.stored.iter().zip(stored).enumerate() {
                    if a != b {
                        bail!("raw timing mismatch at model row {model_row}, column {column}: {a} != {b}");
                    }
                }
                if first.day_offset != golden.day_offsets[model_row]
                    || first.first_day_offset != golden.day_offsets_first[model_row]
                {
                    bail!("raw calendar offsets differ at model row {model_row}");
                }
                if stored.len() != 149
                    || actual
                        .iter()
                        .zip(&stored[55..])
                        .any(|(a, b)| bf16::from_f32(*a).to_f32() != *b)
                {
                    bail!("stored history features differ at model row {model_row}");
                }
                reconstructed.push(
                    first
                        .stored
                        .into_iter()
                        .chain(actual.map(|v| bf16::from_f32(v).to_f32()))
                        .collect(),
                );
                offsets.push(first.day_offset);
                first_offsets.push(first.first_day_offset);
                model_row += 1;
            }
        }
        if serde_json::to_vec(&state)? != before {
            bail!("summary queries mutated state");
        }
        if serde_json::to_vec(&timing)? != timing_before {
            bail!("timing preparation mutated state");
        }
        let answer = RetainedAnswer {
            card_id: raw.card_id,
            start_ms: raw.review_start_ms_approx,
            finish_ms: raw.review_finish_ms,
            source_ordinal: raw.source_review_ordinal,
            rating: raw.rating,
            duration_ms: raw.duration,
            is_original_first_review: raw.is_original_first_review,
            interval_known: !raw.is_original_first_review && raw.elapsed_days.is_some(),
        };
        let undo = state.commit_answer(answer)?;
        let after = serde_json::to_vec(&state)?;
        state.undo(undo);
        if serde_json::to_vec(&state)? != before {
            bail!("sparse summary undo differs");
        }
        state.commit_answer(answer)?;
        if serde_json::to_vec(&state)? != after {
            bail!("summary replay differs");
        }
        let restored: RetainedHistoryState = serde_json::from_slice(&after)?;
        if restored != state {
            bail!("internal summary snapshot differs");
        }
        state = restored;
        let undo = timing.commit(
            context,
            observation,
            raw.review_finish_ms,
            raw.source_review_ordinal,
        )?;
        let timing_after = serde_json::to_vec(&timing)?;
        timing.undo(undo);
        if serde_json::to_vec(&timing)? != timing_before {
            bail!("timing sparse undo differs");
        }
        timing.commit(
            context,
            observation,
            raw.review_finish_ms,
            raw.source_review_ordinal,
        )?;
        if serde_json::to_vec(&timing)? != timing_after {
            bail!("timing replay differs");
        }
        let restored: TimingState = serde_json::from_slice(&timing_after)?;
        if restored != timing {
            bail!("timing snapshot differs");
        }
        timing = restored;

        // Replay the same raw row through the composed Oracle. This closes the
        // seam between independently correct features/IDs and learned state.
        let raw_answer = Answer {
            review_id: raw.review_finish_ms,
            card_id: raw.card_id,
            start_ms: raw.review_start_ms_approx,
            finish_ms: raw.review_finish_ms,
            source_ordinal: raw.source_review_ordinal,
            rating: raw.rating,
            duration_ms: duration as i64,
            is_original_first_review: raw.is_original_first_review,
            scheduler_state: raw.state,
        };
        let before = runtime.diagnostic_snapshot()?;
        let stage = runtime.prepare_answer(model, raw_answer)?;
        let output = stage.output;
        raw_answers.push(raw_answer);
        raw_outputs.push(output);
        if runtime.diagnostic_snapshot()? != before {
            bail!("raw answer preparation changed committed state");
        }
        if golden.is_query[first_model_row] != output.prediction.is_some() {
            bail!("raw query eligibility differs at review {index}");
        }
        if let Some(prediction) = output.prediction {
            max_raw_probability_error = max_raw_probability_error
                .max((prediction.probability - golden.probabilities[first_model_row]).abs());
            max_raw_logit_error = max_raw_logit_error
                .max((prediction.logit - golden.corrected_logits[first_model_row]).abs());
            let query = Query {
                card_id: raw.card_id,
                target_timestamp_ms: raw.review_start_ms_approx,
            };
            let scalar = runtime.predict(model, query)?;
            if scalar != prediction {
                bail!("raw ranking and immediate-answer prediction differ");
            }
            let batch = runtime.predict_many(model, &[query, query], 2)?;
            for value in batch {
                let error = (value.probability - prediction.probability).abs();
                if error > 2e-6 {
                    bail!("raw batch/scalar probability differs at review {index}");
                }
                max_raw_batch_error = max_raw_batch_error.max(error);
            }
            if runtime.diagnostic_snapshot()? != before {
                bail!("raw ranking query changed committed state");
            }
        }
        max_raw_logit_error = max_raw_logit_error
            .max((output.answer_base_logit - golden.corrected_logits[model_row - 1]).abs());
        if max_raw_probability_error > 2e-6 || max_raw_logit_error > 1e-5 {
            bail!("raw Oracle output differs at review {index}: probability {max_raw_probability_error}, logit {max_raw_logit_error}");
        }
        let undo = runtime.publish(stage)?;
        let after = runtime.diagnostic_snapshot()?;
        runtime.undo(undo)?;
        if runtime.diagnostic_snapshot()? != before {
            bail!("composed sparse undo differs at review {index}");
        }
        if runtime.process(model, raw_answer)? != output || runtime.diagnostic_snapshot()? != after
        {
            bail!("composed raw replay differs at review {index}");
        }
        runtime = RuntimeState::from_diagnostic_snapshot(model, &after)?;
        if runtime.diagnostic_snapshot()? != after {
            bail!("composed raw snapshot continuation differs at review {index}");
        }
        let features = super::runtime::checkpoint::prepare(5489, Some(&runtime))?;
        let mut binary = Vec::new();
        super::runtime::checkpoint::write(&mut binary, &features, Some(&runtime))?;
        let (_, restored) =
            super::runtime::checkpoint::read(&mut std::io::Cursor::new(&binary), model)?;
        runtime = restored.context("populated V5o checkpoint restored empty state")?;
        if runtime.diagnostic_snapshot()? != after {
            bail!("composed raw binary checkpoint continuation differs at review {index}");
        }
        if model_row == golden.answer_snapshot_model_rows_consumed {
            max_raw_state_error = max_raw_state_error.max(super::qualification::compare_snapshot(
                &runtime.learned,
                &root.join("state_after_answer"),
                false,
            )?);
        }
    }
    if model_row != golden.review_ths.len() {
        bail!("not all stored history rows were checked");
    }
    super::qualification::verify_raw_encoding(root, reconstructed, offsets, first_offsets)?;
    let expected: Value = serde_json::from_slice(&fs::read(
        root.join("deterministic_feature_state_final.json"),
    )?)?;
    compare_state(
        &state.qualification_snapshot(catalog.day_anchor),
        &expected,
        "state",
    )?;
    max_raw_state_error = max_raw_state_error.max(super::qualification::compare_snapshot(
        &runtime.learned,
        &root.join("state_final"),
        false,
    )?);
    let new_runtime = || {
        RuntimeState::new(
            model,
            metadata.values().copied(),
            catalog.day_anchor.rem_euclid(86_400_000),
            super::encoding::EncodingState::from_snapshot(&encoding_bytes)?,
        )
    };
    let mut batched = new_runtime()?;
    if batched.process_many(model, &raw_answers)? != raw_outputs {
        bail!("raw batch replay outputs differ");
    }
    let expected_state = runtime.diagnostic_snapshot()?;
    if batched.diagnostic_snapshot()? != expected_state {
        bail!("raw batch replay final state differs");
    }
    let mut state_only = new_runtime()?;
    for chunk in raw_answers.chunks(3) {
        if state_only.build_state_only(model, chunk)? != chunk.len() {
            bail!("raw state-only processed count differs");
        }
    }
    if state_only.diagnostic_snapshot()? != expected_state {
        bail!("raw state-only final state differs");
    }
    if let Some(last) = raw_answers.last() {
        let mut failed = new_runtime()?;
        let before = failed.diagnostic_snapshot()?;
        let mut invalid = *last;
        invalid.rating = 0;
        let mut input = raw_answers.clone();
        input.push(invalid);
        if failed.process_many(model, &input).is_ok() || failed.diagnostic_snapshot()? != before {
            bail!("raw batch failure did not roll back all state");
        }
    }
    let fast = cpu::qualify(
        model,
        root,
        &metadata,
        &raw_answers,
        &raw_outputs,
        &golden,
        new_runtime,
    )?;
    let mut result = json!({"reviews": golden.raw_retained_reviews.len(), "model_rows": model_row,
        "stored_history_width": HISTORY_WIDTH, "bf16_features_exact": true,
        "source_membership_exact": true, "deleted_rows_removed": source_count - retained.len(),
        "unfiltered_source_rows": source_count,
        "all_149_stored_features_exact": true, "all_275_encoded_features_exact": true,
        "native_identity_and_calendar_draws_exact": true,
        "composed_raw_oracle_outputs_match": true,
        "max_raw_probability_error": max_raw_probability_error,
        "max_raw_logit_error": max_raw_logit_error,
        "max_raw_state_error": max_raw_state_error,
        "max_raw_batch_probability_error": max_raw_batch_error,
        "composed_detached_publication_and_sparse_undo_exact": true,
        "composed_raw_snapshot_continuation_exact": true,
        "composed_raw_binary_checkpoint_continuation_exact": true,
        "composed_raw_batch_replay_exact": true,
        "composed_raw_state_only_exact": true,
        "composed_raw_batch_failure_atomic": true,
        "raw_calendar_offsets_exact": true, "timing_sparse_undo_and_continuation_exact": true,
        "max_unrounded_feature_error": max_error, "state_float_tolerance": 1e-12,
        "final_deterministic_state_matches": true, "observational_queries": true,
        "sparse_undo_replay_exact": true, "internal_snapshot_continuation_exact": true});
    result["fast_cpu"] = fast;
    Ok(result)
}

pub fn qualify_retained_summaries(bundle: &Path, catalogs: &Path) -> Result<Value> {
    let mut catalogs: CatalogFile = serde_json::from_slice(&fs::read(catalogs)?)?;
    if catalogs.format != "rwkv_srs_v5o_raw_inputs_v3" {
        bail!("wrong catalog input format");
    }
    super::normalization::verify_reference(&serde_json::from_slice(&fs::read(
        bundle.join("model/temporal_statistics.json"),
    )?)?)?;
    let mut cases = BTreeMap::new();
    let model = V5oOracle::load(&bundle.join("model/rwkv-v5o-runtime-fp32.safetensors"))?;
    for name in ["synthetic", "user_9803", "user_9155"] {
        let catalog = catalogs
            .cases
            .remove(name)
            .with_context(|| format!("missing catalog {name}"))?;
        let result = qualify_case(&model, &bundle.join("golden/cases").join(name), catalog)
            .with_context(|| format!("raw summaries {name}"))?;
        cases.insert(name, result);
    }
    Ok(
        json!({"passed": true, "scope": "raw retained features, native frozen identity draws and composed transactional Oracle/Fast CPU", "cases": cases}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the local V5o bundle and generated raw catalogs; run explicitly"]
    fn supplied_retained_goldens_and_states_match() {
        let bundle = std::env::var_os("RWKV_SRS_V5O_BUNDLE")
            .map(std::path::PathBuf::from)
            .expect("set RWKV_SRS_V5O_BUNDLE");
        let catalogs = std::env::var_os("RWKV_SRS_V5O_CATALOGS")
            .map(std::path::PathBuf::from)
            .expect("set RWKV_SRS_V5O_CATALOGS to the local generated catalogs.json");
        let report = qualify_retained_summaries(&bundle, &catalogs).unwrap();
        assert_eq!(report["passed"], true);
        assert_eq!(report["cases"].as_object().unwrap().len(), 3);
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    }
}
