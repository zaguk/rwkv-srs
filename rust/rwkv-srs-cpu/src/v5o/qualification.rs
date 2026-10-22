//! Local encoded-row qualification. No source review records are embedded in
//! the crate or needed by distributed inference wheels.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::compact::{sigmoid, CompactState, PendingPrediction};
use super::learned_state::{LearnedState as EncodedState, SavedNeural};
use super::oracle::{V5oOracle, DEPTHS, STREAMS};
use super::weights::{INPUT_SCHEMA, INPUT_WIDTH, MODEL_FORMAT, PARAMETER_COUNT};

const STREAM_NAMES: [&str; STREAMS] = ["card_id", "deck_id", "note_id", "preset_id", "user_id"];
const PROBABILITY_TOLERANCE: f64 = 2e-6;
const LOGIT_TOLERANCE: f64 = 1e-5;
const STATE_ATOL: f64 = 1e-5;
const STATE_RTOL: f64 = 0.0;

mod gpu;
mod state;
pub use gpu::qualify_gpu_bundle;

#[derive(Clone, Deserialize)]
struct Golden {
    user_id: i64,
    encoded_features_bf16_as_fp32: Vec<Vec<f32>>,
    stored_features_bf16_as_fp32: Vec<Vec<f32>>,
    day_offsets: Vec<i64>,
    day_offsets_first: Vec<i64>,
    encoding_choices: EncodingChoices,
    corrected_logits: Vec<f32>,
    probabilities: Vec<f32>,
    ids: BTreeMap<String, Vec<i64>>,
    is_query: Vec<bool>,
    review_ths: Vec<i64>,
    global_labels: Vec<[f32; 7]>,
    pending_snapshot_model_rows_consumed: usize,
    answer_snapshot_model_rows_consumed: usize,
    raw_retained_reviews: Vec<Value>,
    query_context_ms: Vec<i64>,
}

#[derive(Clone, Deserialize)]
struct IdentityCode {
    id: i64,
    values: Vec<f32>,
}

#[derive(Clone, Deserialize)]
struct CalendarBaseline {
    period: i64,
    baseline: i64,
}

#[derive(Clone, Deserialize)]
struct EncodingChoices {
    seed: u64,
    identity_codes_in_actual_draw_order: BTreeMap<String, Vec<IdentityCode>>,
    calendar_baselines: Vec<CalendarBaseline>,
}

pub(super) fn frozen_encoding(
    root: &Path,
    metadata: &BTreeMap<i64, super::retained::CardMetadata>,
) -> Result<super::encoding::EncodingState> {
    use super::encoding::{keys, EncodingState, EntityKey};
    let golden: Golden = serde_json::from_slice(&fs::read(root.join("golden_reference.json"))?)?;
    golden.validate()?;
    let names = ["card_id", "note_id", "deck_id", "preset_id"];
    let mut identities: [BTreeMap<i64, EntityKey>; 4] = std::array::from_fn(|_| BTreeMap::new());
    for row in 0..golden.is_query.len() {
        let raw = &golden.raw_retained_reviews[golden.review_ths[row] as usize - 1];
        let card = raw["card_id"].as_i64().context("missing raw card ID")?;
        let row_keys = keys(*metadata.get(&card).context("raw card outside catalog")?);
        for stream in 0..4 {
            let id = golden.ids[names[stream]][row];
            if identities[stream]
                .insert(id, row_keys[stream])
                .is_some_and(|old| old != row_keys[stream])
            {
                bail!("golden dense ID crosses identity namespaces");
            }
        }
    }
    let mut ordered: [Vec<EntityKey>; 4] = std::array::from_fn(|_| Vec::new());
    for stream in 0..4 {
        let codes = &golden.encoding_choices.identity_codes_in_actual_draw_order[names[stream]];
        for (slot, code) in codes.iter().enumerate() {
            if code.id != slot as i64 {
                bail!("frozen draw order is not dense slot order");
            }
            ordered[stream].push(
                *identities[stream]
                    .get(&code.id)
                    .context("encoding draw without raw identity")?,
            );
        }
        if ordered[stream].len() != identities[stream].len() {
            bail!("incomplete explicit identity universe");
        }
    }
    let state = EncodingState::frozen(golden.encoding_choices.seed, ordered)?;
    for row in 0..golden.is_query.len() {
        let raw = &golden.raw_retained_reviews[golden.review_ths[row] as usize - 1];
        let card = raw["card_id"].as_i64().unwrap();
        let actual = state.prepare(keys(metadata[&card]))?.row;
        if actual.state_ids != golden.row_ids(row)? {
            bail!("native dense identity assignment differs");
        }
        let mut offset = 0;
        for (stream, width) in [12, 12, 8, 8].into_iter().enumerate() {
            let id = golden.ids[names[stream]][row] as usize;
            let expected = &golden.encoding_choices.identity_codes_in_actual_draw_order
                [names[stream]][id]
                .values;
            if actual.codes[offset..offset + width] != expected[..] {
                bail!("native MT19937 identity draws differ from reference");
            }
            offset += width;
        }
        if actual.baselines
            != golden
                .encoding_choices
                .calendar_baselines
                .iter()
                .map(|value| value.baseline)
                .collect::<Vec<_>>()
                .as_slice()
        {
            bail!("native calendar draws differ from reference");
        }
    }
    Ok(state)
}

#[derive(Serialize, Deserialize)]
struct EncodedSnapshot {
    format: String,
    input_schema: String,
    model_sha256: String,
    neural: SavedNeural,
    compact: CompactState,
}

impl EncodedState {
    fn run_row(
        &mut self,
        model: &V5oOracle,
        golden: &Golden,
        row: usize,
        live: bool,
    ) -> Result<(f32, f32)> {
        let ids = golden.row_ids(row)?;
        let event_id = golden.review_ths[row];
        let query = golden.is_query[row];
        if query && self.compact.pending.is_some() {
            bail!("V5o query already pending");
        }
        if query && self.state_refs(ids).iter().any(Option::is_none) {
            bail!("V5o query requires initialized hierarchy state");
        }
        let passed = if !query && live && self.compact.pending.is_some() {
            let source = &golden.raw_retained_reviews[event_id as usize - 1];
            Some(source["rating"].as_i64().context("missing answer rating")? != 1)
        } else {
            None
        };
        let update = if query {
            None
        } else {
            self.compact
                .prepare_answer(&model.weights.compact, ids[0], ids[4], event_id, passed)?
        };
        let evaluated = model.evaluate(
            &golden.encoded_features_bf16_as_fp32[row],
            self.state_refs(ids),
        )?;
        let logit = if query {
            self.compact.corrected_logit(
                &model.weights.compact,
                ids[0],
                ids[4],
                evaluated.base_logit,
            )?
        } else {
            evaluated.base_logit
        };
        let probability = sigmoid(logit);
        if query {
            let label = if live {
                None
            } else {
                Some(match golden.global_labels[row][2] {
                    0.0 => false,
                    1.0 => true,
                    _ => bail!("invalid frozen query label"),
                })
            };
            self.compact.begin_query(PendingPrediction {
                card_id: ids[0],
                user_id: ids[4],
                event_id,
                probability,
                label,
            })?;
        } else {
            // All numerical work and compact pairing checks have succeeded.
            // Public integration will attach these touched-state candidates
            // to the runtime's two-phase publication journal.
            for (stream, next) in evaluated.next_states.into_iter().enumerate() {
                self.neural[stream].insert(ids[stream], next);
            }
            self.compact.commit_answer(update);
        }
        Ok((logit, probability))
    }

    fn snapshot_bytes(&self, model: &V5oOracle) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec(&EncodedSnapshot {
            format: "v5o_encoded_qualification_state_v1".into(),
            input_schema: INPUT_SCHEMA.into(),
            model_sha256: model.weights.artifact_sha256.clone(),
            neural: self.save_neural()?,
            compact: self.compact.clone(),
        })?)
    }

    fn from_snapshot(bytes: &[u8], model: &V5oOracle) -> Result<Self> {
        let saved: EncodedSnapshot = serde_json::from_slice(bytes)?;
        if saved.format != "v5o_encoded_qualification_state_v1"
            || saved.input_schema != INPUT_SCHEMA
            || saved.model_sha256 != model.weights.artifact_sha256
        {
            bail!("V5o encoded state model/schema identity differs");
        }
        Self::from_saved(saved.neural, saved.compact)
    }
}

impl Golden {
    fn row_ids(&self, row: usize) -> Result<[i64; STREAMS]> {
        let mut ids = [0; STREAMS];
        for (stream, name) in STREAM_NAMES.iter().enumerate() {
            ids[stream] = *self
                .ids
                .get(*name)
                .and_then(|ids| ids.get(row))
                .context("missing golden routing ID")?;
        }
        Ok(ids)
    }

    fn validate(&self) -> Result<()> {
        let rows = self.is_query.len();
        if rows == 0
            || self.encoded_features_bf16_as_fp32.len() != rows
            || self.corrected_logits.len() != rows
            || self.probabilities.len() != rows
            || self.review_ths.len() != rows
            || self.global_labels.len() != rows
            || self.stored_features_bf16_as_fp32.len() != rows
            || self.day_offsets.len() != rows
            || self.day_offsets_first.len() != rows
            || self
                .encoded_features_bf16_as_fp32
                .iter()
                .any(|r| r.len() != INPUT_WIDTH)
            || self.query_context_ms.len() != self.raw_retained_reviews.len()
        {
            bail!("inconsistent V5o golden dimensions");
        }
        let mut previous = None;
        for (row, expected) in self.raw_retained_reviews.iter().zip(&self.query_context_ms) {
            let start = row["review_start_ms_approx"]
                .as_i64()
                .context("missing golden start")?;
            if super::query_context_time(start, previous) != *expected {
                bail!("V5o protected query clock differs from golden");
            }
            previous = Some(
                row["review_finish_ms"]
                    .as_i64()
                    .context("missing golden finish")?,
            );
        }
        for row in 0..rows {
            self.row_ids(row)?;
            if (self.global_labels[row][6] != 0.0) != self.is_query[row] {
                bail!("golden query marker differs from labels");
            }
            if self.review_ths[row] <= 0
                || self.review_ths[row] as usize > self.raw_retained_reviews.len()
            {
                bail!("golden review index is outside retained history");
            }
            let mut codes = [0.0; 40];
            let mut offset = 0;
            for (name, width) in [
                ("card_id", 12),
                ("note_id", 12),
                ("deck_id", 8),
                ("preset_id", 8),
            ] {
                let id = self.ids[name][row];
                let code = self
                    .encoding_choices
                    .identity_codes_in_actual_draw_order
                    .get(name)
                    .and_then(|codes| codes.iter().find(|code| code.id == id))
                    .context("missing explicit identity draw")?;
                if code.values.len() != width {
                    bail!("invalid identity encoding width");
                }
                codes[offset..offset + width].copy_from_slice(&code.values);
                offset += width;
            }
            let mut baselines = [0; 7];
            if self.encoding_choices.calendar_baselines.len() != 7 {
                bail!("invalid calendar baseline count");
            }
            for (index, period) in [3, 7, 30, 100, 365, 3650, 36500].iter().enumerate() {
                let value = &self.encoding_choices.calendar_baselines[index];
                if value.period != *period {
                    bail!("calendar period order differs");
                }
                baselines[index] = value.baseline;
            }
            let encoded = super::features::encode(
                &self.stored_features_bf16_as_fp32[row],
                &codes,
                self.day_offsets[row],
                self.day_offsets_first[row],
                &baselines,
            )?;
            if encoded.as_slice() != self.encoded_features_bf16_as_fp32[row] {
                let first = encoded
                    .iter()
                    .zip(&self.encoded_features_bf16_as_fp32[row])
                    .position(|(a, b)| a != b)
                    .unwrap();
                bail!(
                    "encoded feature mismatch row {row} coordinate {first}: {} != {}",
                    encoded[first],
                    self.encoded_features_bf16_as_fp32[row][first]
                );
            }
        }
        Ok(())
    }
}

pub(super) use state::{compare_snapshot, diagnose_snapshot};

pub(super) fn verify_raw_encoding(
    root: &Path,
    stored: Vec<Vec<f32>>,
    day_offsets: Vec<i64>,
    first_day_offsets: Vec<i64>,
) -> Result<()> {
    let mut golden: Golden =
        serde_json::from_slice(&fs::read(root.join("golden_reference.json"))?)?;
    golden.stored_features_bf16_as_fp32 = stored;
    golden.day_offsets = day_offsets;
    golden.day_offsets_first = first_day_offsets;
    golden.validate()
}

fn qualify_case(model: &V5oOracle, root: &Path) -> Result<Value> {
    let golden: Golden = serde_json::from_slice(&fs::read(root.join("golden_reference.json"))?)?;
    golden.validate()?;
    let mut state = EncodedState::default();
    let mut max_probability_error = 0.0f64;
    let mut max_logit_error = 0.0f64;
    let mut max_state_error = 0.0f64;
    let mut max_batch_error = 0.0f64;
    let mut actual_outputs = Vec::new();
    let mut snapshots = Vec::new();
    for row in 0..golden.is_query.len() {
        if golden.is_query[row] {
            let refs = state.state_refs(golden.row_ids(row)?);
            let features = vec![golden.encoded_features_bf16_as_fp32[row].clone(); 4];
            let logits = model.predict_batch(&features, &[refs; 4])?;
            let scalar = model.evaluate(&features[0], refs)?.base_logit;
            for logit in logits {
                let delta = f64::from((sigmoid(logit) - sigmoid(scalar)).abs());
                if delta > PROBABILITY_TOLERANCE {
                    bail!("Oracle batch probability differs by {delta}");
                }
                max_batch_error = max_batch_error.max(delta);
            }
        }
        let (logit, probability) = state.run_row(model, &golden, row, false)?;
        let error = f64::from((probability - golden.probabilities[row]).abs());
        let logit_error = f64::from((logit - golden.corrected_logits[row]).abs());
        max_logit_error = max_logit_error.max(logit_error);
        max_probability_error = max_probability_error.max(error);
        if error > PROBABILITY_TOLERANCE {
            bail!(
                "user {} row {row}: probability {probability} != {}, error {error}",
                golden.user_id,
                golden.probabilities[row]
            );
        }
        if logit_error > LOGIT_TOLERANCE {
            bail!(
                "user {} row {row}: logit error {logit_error}",
                golden.user_id
            );
        }
        actual_outputs.push((logit, probability));
        for (stop, name) in [
            (
                golden.pending_snapshot_model_rows_consumed,
                "state_pending_query",
            ),
            (
                golden.answer_snapshot_model_rows_consumed,
                "state_after_answer",
            ),
            (golden.is_query.len(), "state_final"),
        ] {
            if row + 1 == stop {
                max_state_error =
                    max_state_error.max(compare_snapshot(&state, &root.join(name), false)?);
                let snapshot = state.snapshot_bytes(model)?;
                let restored = EncodedState::from_snapshot(&snapshot, model)?;
                if restored.snapshot_bytes(model)? != snapshot {
                    bail!("encoded state reload is not exact");
                }
                let mut wrong_identity: Value = serde_json::from_slice(&snapshot)?;
                wrong_identity["model_sha256"] = json!("wrong model");
                if EncodedState::from_snapshot(&serde_json::to_vec(&wrong_identity)?, model).is_ok()
                {
                    bail!("wrong-model encoded state was accepted");
                }
                if state.compact.pending.is_some() {
                    let mut wrong_event = golden.clone();
                    wrong_event.review_ths[stop] += 1;
                    if state.run_row(model, &wrong_event, stop, false).is_ok()
                        || state.snapshot_bytes(model)? != snapshot
                    {
                        bail!("mismatched pending answer changed state");
                    }
                }
                snapshots.push((stop, snapshot));
            }
        }
    }
    for (start, snapshot) in snapshots {
        let mut restored = EncodedState::from_snapshot(&snapshot, model)?;
        for (row, expected) in actual_outputs.iter().enumerate().skip(start) {
            if restored.run_row(model, &golden, row, false)? != *expected {
                bail!("continuation is not exact");
            }
        }
        if restored.snapshot_bytes(model)? != state.snapshot_bytes(model)? {
            bail!("continued state differs");
        }
    }
    let mut live = EncodedState::default();
    for row in 0..golden.is_query.len() {
        let before = live.snapshot_bytes(model)?;
        let output = live.run_row(model, &golden, row, true)?;
        if f64::from((output.1 - golden.probabilities[row]).abs()) > PROBABILITY_TOLERANCE {
            bail!("live probability differs");
        }
        // Qualify exact undo/replay using a snapshot, independently of the
        // public runtime's later sparse-journal integration.
        let after = live.snapshot_bytes(model)?;
        live = EncodedState::from_snapshot(&before, model)?;
        if live.run_row(model, &golden, row, true)? != output
            || live.snapshot_bytes(model)? != after
        {
            bail!("encoded live undo/replay differs");
        }
        if row + 1 == golden.pending_snapshot_model_rows_consumed {
            max_state_error = max_state_error.max(compare_snapshot(
                &live,
                &root.join("state_live_pending"),
                true,
            )?);
            live = EncodedState::from_snapshot(&after, model)?;
        }
    }
    Ok(json!({
        "user": golden.user_id, "model_rows": golden.is_query.len(),
        "queries": golden.is_query.iter().filter(|v| **v).count(),
        "max_probability_error": max_probability_error, "max_logit_error": max_logit_error,
        "max_state_error": max_state_error, "max_observational_batch_probability_error": max_batch_error,
        "encoded_continuation_exact": true, "encoded_live_undo_replay_exact": true,
        "live_pending_reload_exact": true, "protected_query_clocks_exact": true,
        "stored_to_encoded_features_exact": true,
        "wrong_model_and_wrong_event_rejected": true,
    }))
}

pub fn qualify_bundle(bundle: &Path) -> Result<Value> {
    let model = V5oOracle::load(&bundle.join("model/rwkv-v5o-runtime-fp32.safetensors"))?;
    let mut cases = Vec::new();
    for case in ["synthetic", "user_9803", "user_9155"] {
        cases.push(
            qualify_case(&model, &bundle.join("golden/cases").join(case))
                .with_context(|| format!("qualifying {case}"))?,
        );
    }
    Ok(json!({
        "format": "rwkv_srs_v5o_encoded_oracle_qualification_v1", "passed": true,
        "scope": "encoded Oracle and compact state; raw features/public APIs/optimized execution pending",
        "model_format": MODEL_FORMAT, "model_sha256": model.weights.artifact_sha256,
        "feature_width": INPUT_WIDTH, "parameter_count": PARAMETER_COUNT,
        "compatibility_markers": model.weights.markers.len(),
        "probability_tolerance": PROBABILITY_TOLERANCE,
        "logit_tolerance": LOGIT_TOLERANCE,
        "state_atol": STATE_ATOL, "state_rtol": STATE_RTOL, "cases": cases,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the local V5o port bundle; run explicitly for qualification"]
    fn supplied_encoded_goldens_and_states_match() {
        let root = std::env::var_os("RWKV_SRS_V5O_BUNDLE")
            .map(std::path::PathBuf::from)
            .expect("set RWKV_SRS_V5O_BUNDLE");
        let result = qualify_bundle(&root).unwrap();
        println!("{}", serde_json::to_string_pretty(&result).unwrap());
    }
}
