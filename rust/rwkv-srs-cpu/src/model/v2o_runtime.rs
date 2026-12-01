//! V2o execution on the shared four-rating network.
//!
//! V2o is V1's network with a 166-wide first layer and no curve heads, so its
//! rows run through the same CPU executors as V1 (and later its GPU ones).
//! Only the input front end (`crate::v2o`), the output clamp and the public
//! lifecycle differ.
//!
//! Every state change is prepared detached or journaled, then published by the
//! facade's two-phase transaction (`begin_mutation` / `commit_mutation`).

use std::collections::BTreeMap;

use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use sha2::{Digest, Sha256};

use super::pipeline::PipelineMutation;
use super::runtime::{
    append_predict_feature_batch, predict_feature_batch_lightning, predict_feature_row_probability,
    process_features_with_state, with_rayon_threads, PREDICT_MANY_LIGHTNING_PARALLEL_MIN_ROWS,
};
use super::state::{FlatNativeRnnState, NativeRnnModuleState, ReviewIds};
use super::state_builder::StateBuildMutation;
use super::undo::BatchRecurrentUndoFrame;
use super::{py_value_error, NativeRnn, NativeRuntime, PredictManyForwardMode};
use crate::model_weights::SrsRwkvRnnWeights;
use crate::state::{ExactReviewContext, FeatureState, MaybeId, ReviewInput};
use crate::v2o::catalog::{placements, CardRow, DeckRow, Placement};
use crate::v2o::encoding::IdentityTable;
use crate::v2o::raw::RawRevlogRow;
use crate::v2o::state::{RowOutcome, Step, V2oState, V2oUndo};
use crate::v2o::{DAY_MS, ENCODED_WIDTH};
use crate::weights::ModelVersion;

pub(crate) const CANONICALIZATION: &str = "rwkv-p-v2o-revlog-le-v1";
pub(crate) const CATALOG_CANONICALIZATION: &str = "rwkv-p-v2o-catalog-le-v1";

/// P(recall) of a V2o query row: clamp(1 - softmax(logits)[Again], 1e-5,
/// 1 - 1e-5), applied in float32 as the reference evaluator does.
#[inline]
pub(crate) fn clamp_v2o_probability(probability: f64) -> f64 {
    let p = probability as f32;
    f64::from(p.clamp(1e-5_f32, (1.0_f64 - 1e-5) as f32))
}

/// The history fingerprint: two versioned chains.
///
/// `digest` covers every raw revlog row a runtime has consumed.
/// `catalog_digest` covers the catalog placement each committed row was
/// processed under (`Placement`, `CommittedRows`). A snapshot with the same
/// rows does not match if it puts a reviewed card in another deck or note,
/// gives its deck another preset, or changes its order among its note's
/// cards: the state is then not the one a rebuild of that snapshot builds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct V2oHistory {
    pub(crate) digest: [u8; 32],
    pub(crate) catalog_digest: [u8; 32],
    pub(crate) count: u64,
    pub(crate) last_review_id: Option<i64>,
}

impl V2oHistory {
    /// Consume one raw row. `placement` is the catalog placement the row was
    /// committed under, for a row that has one.
    pub(crate) fn advance(
        &mut self,
        row: &RawRevlogRow,
        placement: Option<Placement>,
    ) -> Result<(), String> {
        self.count = self
            .count
            .checked_add(1)
            .ok_or("V2o history count exceeds the unsigned-64-bit range")?;
        let mut hash = Sha256::new();
        hash.update(self.digest);
        hash.update(CANONICALIZATION.as_bytes());
        for value in [row.id, row.cid, row.ease, row.time, row.kind, row.factor] {
            hash.update(value.to_le_bytes());
        }
        self.digest = hash.finalize().into();
        if let Some(placement) = placement {
            let mut hash = Sha256::new();
            hash.update(self.catalog_digest);
            hash.update(CATALOG_CANONICALIZATION.as_bytes());
            for value in [row.id, row.cid].into_iter().chain(placement) {
                hash.update(value.to_le_bytes());
            }
            self.catalog_digest = hash.finalize().into();
        }
        self.last_review_id = Some(row.id);
        Ok(())
    }

    pub(crate) fn hex_digest(&self) -> String {
        hex(&self.digest)
    }

    pub(crate) fn hex_catalog_digest(&self) -> String {
        hex(&self.catalog_digest)
    }

    pub(crate) fn metadata(&self) -> (u64, Option<i64>, String) {
        (self.count, self.last_review_id, self.hex_digest())
    }

    /// The fingerprint of a snapshot's rows, already in processing order
    /// (revlog ID, then input position), under that snapshot's cards and
    /// decks tables. This is what a rebuild stores and what a later check
    /// compares with.
    pub(crate) fn of_snapshot<'a>(
        rows: impl Iterator<Item = &'a RawRevlogRow>,
        cards: &[CardRow],
        decks: &[DeckRow],
    ) -> Result<Self, String> {
        let placements = placements(cards, decks)?;
        let mut history = Self::default();
        let mut committed = CommittedRows::default();
        for row in rows {
            let placement = if committed.next(row) {
                placements.get(&row.cid).copied()
            } else {
                None
            };
            history.advance(row, placement)?;
        }
        Ok(history)
    }
}

fn hex(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut result = String::with_capacity(64);
    for byte in bytes {
        result.push(HEX[(byte >> 4) as usize] as char);
        result.push(HEX[(byte & 15) as usize] as char);
    }
    result
}

/// Which rows of a history carry a placement in the fingerprint: the rated
/// rows of a card from its first learning row on. These are the rows that
/// online processing commits to recurrent state (`RowOutcome::Retained`), so
/// the rule gives a replayed snapshot and an incrementally built runtime the
/// same chain. An unrated row, a cram row and a rated row of a card that
/// never started learning touch no entity and encode no input, so the card's
/// placement does not matter for them.
#[derive(Default)]
pub(crate) struct CommittedRows {
    started: crate::v2o::HashSet<i64>,
}

impl CommittedRows {
    /// Whether `row`, the next row in processing order, is committed.
    pub(crate) fn next(&mut self, row: &RawRevlogRow) -> bool {
        if !row.is_rated() {
            return false;
        }
        if row.kind == 0 {
            self.started.insert(row.cid);
            return true;
        }
        self.started.contains(&row.cid)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct V2oRuntimeState {
    pub(crate) features: V2oState,
    pub(crate) history: V2oHistory,
    /// Entity keys whose recurrent state a selective checkpoint load
    /// provided; rows, queries and Live rankings must stay inside it.
    pub(crate) scope: Option<super::checkpoint_bin::CheckpointScope>,
}

impl V2oRuntimeState {
    /// Refuse work that would read or write recurrent state outside a
    /// selectively loaded scope (V1's rule for `cards=` runtimes).
    pub(crate) fn require_scope(&self, ids: &[ReviewIds]) -> PyResult<()> {
        let Some(scope) = self.scope.as_ref() else {
            return Ok(());
        };
        for &(card, note, deck, preset) in ids {
            if !(scope.card_ids.contains(&card)
                && scope.note_ids.contains(&note)
                && scope.deck_ids.contains(&deck)
                && scope.preset_ids.contains(&preset))
            {
                return Err(py_value_error(format!(
                    "V2o work routes to recurrent state outside the selectively loaded checkpoint scope (card {card}, note {note}, deck {deck}, preset {preset}). Reload the checkpoint with this card included or omit cards= to load the full state."
                )));
            }
        }
        Ok(())
    }

    /// Refuse Live candidates whose rows and queries would route outside a
    /// selectively loaded scope. Seeds name only a card; its entity keys come
    /// from the committed state, by the rule that resolved `cards=` at load.
    pub(crate) fn require_live_scope(&self, card_ids: impl Iterator<Item = i64>) -> PyResult<()> {
        let Some(scope) = self.scope.as_ref() else {
            return Ok(());
        };
        for cid in card_ids {
            let [card, note, deck, preset] = self.features.routing_keys(cid);
            if !(scope.card_ids.contains(&card)
                && scope.note_ids.contains(&note)
                && scope.deck_ids.contains(&deck)
                && scope.preset_ids.contains(&preset))
            {
                return Err(py_value_error(format!(
                    "V2o Live candidate card_id={cid} is outside the selectively loaded checkpoint scope. Reload the checkpoint with this card included or omit cards= to load the full state."
                )));
            }
        }
        Ok(())
    }

    /// Entity keys of prediction queries (cards with a retained answer).
    pub(crate) fn query_ids(&self, queries: &[(i64, i64)]) -> Vec<ReviewIds> {
        queries
            .iter()
            .filter_map(|&(cid, _)| self.features.live_anchor(cid).ok())
            .map(|(_, k)| (k[0], k[1], k[2], k[3]))
            .collect()
    }
}

/// Journal of one prepared process call: undo of the feature state, the
/// recurrent entries it touched, and the previous history fingerprint.
/// Recurrent successors computed detached by a Fast executor.
pub(crate) enum V2oDeferred {
    Pipeline(PipelineMutation),
    StateBuild(StateBuildMutation),
}

impl std::fmt::Debug for V2oDeferred {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Pipeline(_) => "V2oDeferred::Pipeline",
            Self::StateBuild(_) => "V2oDeferred::StateBuild",
        })
    }
}

#[derive(Debug)]
pub(crate) struct V2oMutation {
    features: V2oUndo,
    recurrent: BatchRecurrentUndoFrame,
    history: V2oHistory,
    deferred: Option<V2oDeferred>,
}

impl V2oMutation {
    /// Publish detached Fast successors into the canonical maps.
    pub(crate) fn commit(&mut self, rnn: &mut NativeRnn) {
        match self.deferred.take() {
            Some(V2oDeferred::Pipeline(mut mutation)) => mutation.commit(rnn),
            Some(V2oDeferred::StateBuild(mut mutation)) => mutation.commit(rnn),
            None => {}
        }
    }

    pub(crate) fn restore(
        self,
        rnn: &mut NativeRnn,
        state: &mut Option<V2oRuntimeState>,
    ) -> Result<(), String> {
        self.recurrent.restore_patching_gpu(rnn);
        let state = state.as_mut().ok_or("V2o rollback lacks runtime state")?;
        state.features.restore(self.features);
        state.features.ensure_statics();
        state.history = self.history;
        Ok(())
    }
}

/// The recurrent maps a detached rebuild replaces.
#[derive(Debug, Default)]
pub(crate) struct RecurrentMaps {
    card: BTreeMap<i64, NativeRnnModuleState>,
    note: BTreeMap<i64, NativeRnnModuleState>,
    deck: BTreeMap<i64, NativeRnnModuleState>,
    preset: BTreeMap<i64, NativeRnnModuleState>,
    global: Option<NativeRnnModuleState>,
    flat: FlatNativeRnnState,
}

impl RecurrentMaps {
    fn take(rnn: &mut NativeRnn) -> Self {
        rnn.invalidate_gpu();
        Self {
            card: std::mem::take(&mut rnn.card_states),
            note: std::mem::take(&mut rnn.note_states),
            deck: std::mem::take(&mut rnn.deck_states),
            preset: std::mem::take(&mut rnn.preset_states),
            global: rnn.global_state.take(),
            flat: std::mem::take(&mut rnn.flat_cpu_state),
        }
    }

    pub(crate) fn put_back(self, rnn: &mut NativeRnn) {
        rnn.invalidate_gpu();
        rnn.card_states = self.card;
        rnn.note_states = self.note;
        rnn.deck_states = self.deck;
        rnn.preset_states = self.preset;
        rnn.global_state = self.global;
        rnn.flat_cpu_state = self.flat;
    }
}

/// A rebuild publishes the new state in place; abort puts the old one back.
#[derive(Debug)]
pub(crate) struct V2oRebuild {
    pub(crate) previous_state: Option<V2oRuntimeState>,
    pub(crate) previous_maps: RecurrentMaps,
}

/// A Live answer's slot, compatibility row, index journal and requeue flag.
pub(super) struct LiveAnswer {
    slot: usize,
    input: ReviewInput,
    undo: super::live_session::LiveIndexUndoFrame,
    requeue: bool,
}

/// Execution of encoded steps on the shared network.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum V2oExecution {
    Oracle,
    Fast,
}

impl V2oExecution {
    pub(crate) fn parse(mode: &str) -> PyResult<Self> {
        match mode {
            "oracle" => Ok(Self::Oracle),
            "fast" => Ok(Self::Fast),
            "gpu" => Err(py_value_error("V2o GPU execution is not available yet")),
            other => Err(py_value_error(format!(
                "unknown V2o execution mode {other:?}"
            ))),
        }
    }
}

/// Run steps in order: each query row reads the pre-answer state, each answer
/// row commits all five streams. Returns each step's query probability.
pub(crate) fn execute_steps(
    rnn: &mut NativeRnn,
    weights: &SrsRwkvRnnWeights,
    steps: Vec<Step>,
    predict: bool,
    execution: V2oExecution,
    num_threads: Option<usize>,
) -> PyResult<Vec<Option<f32>>> {
    // Per-row execution (Oracle, and Fast single answers) uses V1's
    // readable forward, as V1's own single-row process does in both modes.
    let _ = execution;
    let mode = PredictManyForwardMode::Oracle;
    rnn.materialize_flat_cpu_state().map_err(py_value_error)?;
    let mut deterministic = FeatureState::default();
    let mut results = Vec::with_capacity(steps.len());
    for step in steps {
        let probability = match (predict, step.query) {
            (true, Some(query)) => {
                let p = predict_feature_row_probability(
                    rnn,
                    weights,
                    query,
                    step.ids,
                    mode,
                    num_threads,
                    &mut None,
                )?;
                Some(clamp_v2o_probability(p) as f32)
            }
            _ => None,
        };
        process_features_with_state(
            rnn,
            weights,
            &mut deterministic,
            step.answer,
            None,
            step.ids,
            false,
            num_threads,
            &mut None,
        )?;
        results.push(probability);
    }
    Ok(results)
}

/// Fast detached execution of steps: the module pipeline when predictions
/// are returned, the state-only builder otherwise. A genuine first review has
/// no query row; its answer row stands in as an ignored query lane (V1 always
/// runs a query lane, so this costs no more than V1).
pub(crate) fn execute_steps_detached(
    rnn: &NativeRnn,
    weights: &SrsRwkvRnnWeights,
    steps: Vec<Step>,
    predict: bool,
    num_threads: Option<usize>,
) -> PyResult<(Vec<Option<f32>>, Option<V2oDeferred>)> {
    if !predict {
        let rows = steps.into_iter().map(|s| (s.ids, s.answer)).collect();
        let mutation =
            super::state_builder::build_state_feature_rows(rnn, weights, rows, num_threads)?;
        return Ok((Vec::new(), Some(V2oDeferred::StateBuild(mutation))));
    }
    let has_query: Vec<bool> = steps.iter().map(|s| s.query.is_some()).collect();
    let rows = steps
        .into_iter()
        .map(|s| {
            let query = s.query.unwrap_or_else(|| s.answer.clone());
            (s.ids, query, s.answer)
        })
        .collect();
    let (probabilities, mutation) =
        super::pipeline::process_feature_rows_pipeline(rnn, weights, rows, num_threads, true)?;
    let results = has_query
        .into_iter()
        .zip(probabilities)
        .map(|(query, p)| query.then(|| clamp_v2o_probability(p) as f32))
        .collect();
    Ok((results, Some(V2oDeferred::Pipeline(mutation))))
}

/// Remove the rows at the ascending indices `without_state` from a flat
/// feature buffer (`stride` values per row) and its entity keys, keeping the
/// order of the rest. Returns the removed rows' encoded inputs and keys.
fn take_rows(
    features: &mut Vec<f32>,
    ids: &mut Vec<ReviewIds>,
    without_state: &[usize],
    stride: usize,
) -> Vec<(Vec<f32>, ReviewIds)> {
    let mut taken = Vec::with_capacity(without_state.len());
    let mut next = without_state.iter().copied().peekable();
    let mut kept = 0;
    for row in 0..ids.len() {
        let start = row * stride;
        if next.peek() == Some(&row) {
            next.next();
            taken.push((features[start..start + ENCODED_WIDTH].to_vec(), ids[row]));
        } else {
            if kept != row {
                features.copy_within(start..start + stride, kept * stride);
                ids[kept] = ids[row];
            }
            kept += 1;
        }
    }
    features.truncate(kept * stride);
    ids.truncate(kept);
    taken
}

/// Undo `take_rows` on the results: `single[i]` returns to row
/// `without_state[i]`, and the batched results fill the other rows in order.
fn merge_rows(batched: Vec<f64>, single: Vec<f64>, without_state: &[usize]) -> Vec<f64> {
    let rows = batched.len() + single.len();
    let mut batched = batched.into_iter();
    let mut single = single.into_iter().zip(without_state).peekable();
    (0..rows)
        .map(|row| match single.peek() {
            Some(&(_, &at)) if at == row => single.next().expect("peeked").0,
            _ => batched
                .next()
                .expect("one batched result per remaining row"),
        })
        .collect()
}

/// Query rows of cards whose note, deck or preset has no recurrent state
/// yet: a catalog update moved the card there and no retained row has
/// followed. The batch kernels need all four states, so these rows take
/// V1's one-row path, as V1's `predict_many` does for them. A missing state
/// is an empty one there. The result is what scalar `predict()` returns and
/// what the card's next review reports, in every mode.
fn predict_rows_without_state(
    rnn: &NativeRnn,
    weights: &SrsRwkvRnnWeights,
    rows: Vec<(Vec<f32>, ReviewIds)>,
    num_threads: Option<usize>,
) -> PyResult<Vec<f64>> {
    rows.into_iter()
        .map(|(features, ids)| {
            predict_feature_row_probability(
                rnn,
                weights,
                features,
                ids,
                PredictManyForwardMode::Oracle,
                num_threads,
                &mut None,
            )
            .map(clamp_v2o_probability)
        })
        .collect()
}

/// Observational probabilities of encoded query rows, batched as V1 does:
/// Oracle in sequential batches, Fast in parallel lightning batches for large
/// calls (sequential lightning batches otherwise). The rows at the ascending
/// indices `without_state` leave the batches (`predict_rows_without_state`).
pub(crate) fn predict_feature_rows(
    rnn: &NativeRnn,
    weights: &SrsRwkvRnnWeights,
    mut features: Vec<f32>,
    mut ids: Vec<ReviewIds>,
    without_state: &[usize],
    batch_size: usize,
    num_threads: Option<usize>,
    execution: V2oExecution,
) -> PyResult<Vec<f64>> {
    if !without_state.is_empty() {
        let single = take_rows(&mut features, &mut ids, without_state, ENCODED_WIDTH);
        let batched = predict_feature_rows(
            rnn,
            weights,
            features,
            ids,
            &[],
            batch_size,
            num_threads,
            execution,
        )?;
        let single = predict_rows_without_state(rnn, weights, single, num_threads)?;
        return Ok(merge_rows(batched, single, without_state));
    }
    let rows = ids.len();
    if rows == 0 {
        return Ok(Vec::new());
    }
    debug_assert_eq!(features.len(), rows * ENCODED_WIDTH);
    let tensor =
        candle_core::Tensor::from_vec(features, (rows, ENCODED_WIDTH), &candle_core::Device::Cpu)
            .map_err(py_value_error)?;
    let parallel = execution == V2oExecution::Fast
        && rows >= PREDICT_MANY_LIGHTNING_PARALLEL_MIN_ROWS
        && rows > batch_size
        && num_threads != Some(1)
        && crate::cpu_config::predict_many_lightning_parallel_batches_enabled();
    let raw = if parallel {
        use rayon::prelude::*;
        let batches = with_rayon_threads(num_threads, || {
            ids.par_chunks(batch_size)
                .enumerate()
                .map(|(index, chunk)| {
                    let rows = tensor
                        .narrow(0, index * batch_size, chunk.len())
                        .map_err(py_value_error)?;
                    predict_feature_batch_lightning(rnn, weights, &rows, chunk, None)
                })
                .collect::<PyResult<Vec<_>>>()
        })?;
        batches.into_iter().flatten().collect()
    } else {
        let mode = match execution {
            V2oExecution::Oracle => PredictManyForwardMode::Oracle,
            V2oExecution::Fast => PredictManyForwardMode::Lightning,
        };
        let mut out = Vec::with_capacity(rows);
        for (index, chunk) in ids.chunks(batch_size).enumerate() {
            let batch = tensor
                .narrow(0, index * batch_size, chunk.len())
                .map_err(py_value_error)?;
            append_predict_feature_batch(
                rnn,
                weights,
                &batch,
                chunk,
                &mut out,
                true,
                mode,
                num_threads,
                &mut None,
            )?;
        }
        out
    };
    Ok(raw.into_iter().map(clamp_v2o_probability).collect())
}

fn parse_i64s(bytes: &[u8], width: usize, name: &str) -> PyResult<Vec<i64>> {
    if bytes.len() % (8 * width) != 0 {
        return Err(py_value_error(format!(
            "{name} must hold little-endian int64 rows of {width} values"
        )));
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().expect("8-byte chunk")))
        .collect())
}

/// Online rows arrive in revlog-id order (D35). V2o derives every clock from
/// the IDs in arrival order, so an older row would be committed as the newest
/// event and set the note, deck, preset and collection clocks back. Equal IDs
/// pass: input order breaks ties, as in a rebuild.
fn require_id_order(last: Option<i64>, rows: &[RawRevlogRow]) -> PyResult<()> {
    let mut last = last;
    for row in rows {
        if let Some(previous) = last.filter(|&previous| row.id < previous) {
            return Err(py_value_error(format!(
                "V2o revlog row id={} is older than the last processed row id={previous}. Rows are processed in id order; call rebuild_collection with the complete history.",
                row.id
            )));
        }
        last = Some(row.id);
    }
    Ok(())
}

/// Raw revlog rows: id, cid, ease, time, type, factor (6 x int64 per row).
pub(crate) fn parse_revlog(bytes: &[u8]) -> PyResult<Vec<RawRevlogRow>> {
    let values = parse_i64s(bytes, 6, "revlog rows")?;
    Ok(values
        .chunks_exact(6)
        .map(|r| RawRevlogRow {
            id: r[0],
            cid: r[1],
            ease: r[2],
            time: r[3],
            kind: r[4],
            factor: r[5],
        })
        .collect())
}

pub(crate) fn parse_cards(bytes: &[u8]) -> PyResult<Vec<CardRow>> {
    let values = parse_i64s(bytes, 3, "cards")?;
    Ok(values
        .chunks_exact(3)
        .map(|c| CardRow {
            id: c[0],
            note: c[1],
            deck: c[2],
        })
        .collect())
}

pub(crate) fn parse_decks(bytes: &[u8]) -> PyResult<Vec<DeckRow>> {
    let values = parse_i64s(bytes, 3, "decks")?;
    Ok(values
        .chunks_exact(3)
        .map(|d| DeckRow {
            id: d[0],
            preset: d[1],
            parent: d[2],
        })
        .collect())
}

pub(crate) fn parse_queries(bytes: &[u8]) -> PyResult<Vec<(i64, i64)>> {
    let values = parse_i64s(bytes, 2, "queries")?;
    Ok(values.chunks_exact(2).map(|q| (q[0], q[1])).collect())
}

/// Encoded rows for the GPU scan: per step the query row (the answer row
/// stands in for a first review's missing query, its output ignored) and the
/// answer row with `predict`, else the answer row alone, each padded to
/// `GPU_FEATURE_STRIDE`.
fn gpu_step_rows(steps: Vec<Step>, predict: bool) -> (Vec<f32>, Vec<ReviewIds>, Vec<bool>) {
    let per = if predict { 2 } else { 1 };
    let mut features = vec![0.0f32; steps.len() * per * GPU_FEATURE_STRIDE];
    let mut ids = Vec::with_capacity(steps.len());
    let mut has_query = Vec::with_capacity(steps.len());
    for (index, step) in steps.into_iter().enumerate() {
        let base = index * per * GPU_FEATURE_STRIDE;
        if predict {
            let query = step.query.as_ref().unwrap_or(&step.answer);
            features[base..base + ENCODED_WIDTH].copy_from_slice(query);
            features[base + GPU_FEATURE_STRIDE..base + GPU_FEATURE_STRIDE + ENCODED_WIDTH]
                .copy_from_slice(&step.answer);
        } else {
            features[base..base + ENCODED_WIDTH].copy_from_slice(&step.answer);
        }
        has_query.push(step.query.is_some());
        ids.push(step.ids);
    }
    (features, ids, has_query)
}

/// Whole-history replay on the GPU scan into the runtime's (fresh) maps.
fn gpu_replay(rnn: &mut NativeRnn, steps: Vec<Step>, predict: bool) -> PyResult<Vec<Option<f32>>> {
    // V1's facade uses the fully resident arena for complete calls of at
    // least 200,000 reviews (DEFAULT_GPU_FULLY_RESIDENT_MIN_REVIEWS).
    let large = steps.len() >= 200_000;
    let (features, ids, has_query) = gpu_step_rows(steps, predict);
    let fp16 = rnn.state_precision == crate::state_precision::StatePrecision::Fp16 || large;
    let mut committed = 0;
    let mut probabilities = Vec::new();
    super::gpu_process_scan::process_feature_rows_gpu_scan(
        rnn,
        &ids,
        &features,
        predict,
        true,
        fp16,
        &mut committed,
        &mut probabilities,
    )?;
    if !predict {
        return Ok(Vec::new());
    }
    Ok(has_query
        .into_iter()
        .zip(probabilities)
        .map(|(query, p)| query.then(|| clamp_v2o_probability(p) as f32))
        .collect())
}

/// GPU feature rows: the 166 encoded inputs padded with zeros to the
/// predictor's four-coordinate packing.
pub(crate) const GPU_FEATURE_STRIDE: usize = ENCODED_WIDTH.next_multiple_of(4);

/// Query rows for the GPU (`GPU_FEATURE_STRIDE` per row), entity keys and
/// the ascending indices of rows without full recurrent state, built in
/// parallel for large chunks.
fn gpu_query_rows(
    state: &V2oState,
    queries: &[(i64, i64)],
    num_threads: Option<usize>,
) -> PyResult<(Vec<f32>, Vec<ReviewIds>, Vec<usize>)> {
    use rayon::prelude::*;
    let mut features = vec![0.0f32; queries.len() * GPU_FEATURE_STRIDE];
    let mut ids = vec![((0i64, 0i64, 0i64, 0i64), true); queries.len()];
    let fill =
        |(&(cid, target_ms), (out, id)): (&(i64, i64), (&mut [f32], &mut (ReviewIds, bool)))| {
            *id = state
                .query_into(cid, target_ms, &mut out[..ENCODED_WIDTH])
                .map_err(py_value_error)?;
            Ok::<_, PyErr>(())
        };
    if queries.len() >= 256 && num_threads != Some(1) {
        with_rayon_threads(num_threads, || {
            queries
                .par_iter()
                .zip(
                    features
                        .par_chunks_mut(GPU_FEATURE_STRIDE)
                        .zip(ids.par_iter_mut()),
                )
                .try_for_each(fill)
        })?;
    } else {
        queries
            .iter()
            .zip(features.chunks_mut(GPU_FEATURE_STRIDE).zip(ids.iter_mut()))
            .try_for_each(fill)?;
    }
    let without_state = rows_without_state(&ids);
    Ok((
        features,
        ids.into_iter().map(|(ids, _)| ids).collect(),
        without_state,
    ))
}

fn rows_without_state(ids: &[(ReviewIds, bool)]) -> Vec<usize> {
    ids.iter()
        .enumerate()
        .filter_map(|(row, &(_, has_states))| (!has_states).then_some(row))
        .collect()
}

/// Observational GPU prediction on V1's resident predictor. Large calls
/// overlap the next chunk's CPU query rows with the previous chunk's GPU
/// work, as V1's pipelined path does; out-of-memory chunks split adaptively.
pub(crate) fn predict_queries_gpu(
    rnn: &mut NativeRnn,
    state: &V2oState,
    queries: &[(i64, i64)],
    batch_size: usize,
    num_threads: Option<usize>,
) -> PyResult<Vec<f64>> {
    use super::gpu::GpuPredictionFeatures;
    use super::runtime::{
        drain_gpu_prediction_pipeline, predict_gpu_adaptive,
        submit_gpu_prediction_pipeline_features,
    };
    use crate::gpu::py_gpu_error;
    if queries.is_empty() {
        return Ok(Vec::new());
    }
    rnn.reset_gpu_prediction_pipeline_last();
    let mut probabilities = Vec::with_capacity(queries.len());
    // Rows without full recurrent state stay off the GPU: (query index, row).
    let mut single = Vec::new();
    let mut set_aside = |chunk: usize,
                         features: &mut Vec<f32>,
                         ids: &mut Vec<ReviewIds>,
                         without_state: &[usize]| {
        if !without_state.is_empty() {
            let rows = take_rows(features, ids, without_state, GPU_FEATURE_STRIDE);
            single.extend(
                without_state
                    .iter()
                    .map(|row| chunk * batch_size + row)
                    .zip(rows),
            );
        }
    };
    let pipelined = queries.len() > batch_size
        && super::gpu::gpu_prediction_pipeline_enabled().map_err(py_value_error)?;
    if pipelined {
        rnn.begin_gpu_prediction_pipeline_with(|| {
            queries
                .iter()
                .filter_map(|&(cid, _)| state.live_anchor(cid).ok())
                .filter(|(_, k)| state.has_states(k))
                .map(|(_, k)| (k[0], k[1], k[2], k[3]))
                .collect()
        })
        .map_err(py_gpu_error)?;
        let start = std::time::Instant::now();
        let mut pending = std::collections::VecDeque::with_capacity(2);
        let mut pending_bytes = 0u64;
        let result = (|| {
            for (index, chunk) in queries.chunks(batch_size).enumerate() {
                let (mut features, mut ids, without_state) =
                    gpu_query_rows(state, chunk, num_threads)?;
                set_aside(index, &mut features, &mut ids, &without_state);
                if ids.is_empty() {
                    continue;
                }
                submit_gpu_prediction_pipeline_features(
                    rnn,
                    GpuPredictionFeatures::Strided(&features, GPU_FEATURE_STRIDE),
                    &ids,
                    &mut pending,
                    &mut pending_bytes,
                    &mut probabilities,
                )?;
            }
            drain_gpu_prediction_pipeline(rnn, &mut pending, &mut pending_bytes, &mut probabilities)
        })();
        rnn.finish_gpu_prediction_pipeline(start.elapsed().as_nanos(), result.is_ok());
        result?;
    } else {
        for (index, chunk) in queries.chunks(batch_size).enumerate() {
            let (mut features, mut ids, without_state) = gpu_query_rows(state, chunk, num_threads)?;
            set_aside(index, &mut features, &mut ids, &without_state);
            if ids.is_empty() {
                continue;
            }
            predict_gpu_adaptive(
                rnn,
                GpuPredictionFeatures::Strided(&features, GPU_FEATURE_STRIDE),
                &ids,
                &mut probabilities,
            )?;
        }
    }
    if probabilities.len() + single.len() != queries.len() {
        return Err(py_value_error(format!(
            "GPU predict returned {} probabilities for {} queries",
            probabilities.len() + single.len(),
            queries.len()
        )));
    }
    let probabilities = probabilities.into_iter().map(clamp_v2o_probability);
    if single.is_empty() {
        return Ok(probabilities.collect());
    }
    // As V1's GPU `predict_many` does for rows it cannot batch: the CPU
    // one-row path, after the GPU work of the call.
    let (without_state, rows): (Vec<usize>, Vec<_>) = single.into_iter().unzip();
    rnn.materialize_flat_cpu_state().map_err(py_value_error)?;
    let weights = rnn.v1_weights_handle().map_err(py_value_error)?;
    let single = predict_rows_without_state(rnn, &weights, rows, num_threads)?;
    Ok(merge_rows(probabilities.collect(), single, &without_state))
}

/// Encoded query rows (flat, 166 per row), entity keys and the ascending
/// indices of rows without full recurrent state.
pub(crate) fn state_query_rows(
    state: &V2oState,
    queries: &[(i64, i64)],
) -> PyResult<(Vec<f32>, Vec<ReviewIds>, Vec<usize>)> {
    let mut features = vec![0.0f32; queries.len() * ENCODED_WIDTH];
    let mut ids = Vec::with_capacity(queries.len());
    let mut without_state = Vec::new();
    for (row, (&(cid, target_ms), out)) in queries
        .iter()
        .zip(features.chunks_exact_mut(ENCODED_WIDTH))
        .enumerate()
    {
        let (keys, has_states) = state
            .query_into(cid, target_ms, out)
            .map_err(py_value_error)?;
        ids.push(keys);
        if !has_states {
            without_state.push(row);
        }
    }
    Ok((features, ids, without_state))
}

impl NativeRuntime {
    /// Publish GPU-resident processing state into the canonical CPU maps
    /// before CPU execution, CPU or GPU prediction, or checkpointing.
    pub(super) fn v2o_sync_gpu_process(&mut self) -> PyResult<()> {
        super::gpu_process_scan::synchronize_gpu_process_state_with_state(&mut self.rnn)
            .map(|_| ())
            .map_err(crate::gpu::py_gpu_error)
    }

    /// GPU processing with input construction overlapped: a producer thread
    /// appends rows and encodes chunk k+1 while the GPU scan executes chunk k.
    /// As in V1, chunks commit as they complete; on any failure the input
    /// state is rewound to the committed prefix (see `v2o_rewind_to_prefix`).
    fn v2o_process_gpu_pipelined(
        &mut self,
        rows: &[RawRevlogRow],
        output: bool,
        fully_resident: bool,
    ) -> PyResult<(Vec<Option<f32>>, u64, Option<i64>, String)> {
        const CHUNK_ROWS: usize = 8192;
        // Input errors are found before anything is committed.
        for row in rows {
            row.check_duration().map_err(py_value_error)?;
        }
        let fp16 = self.rnn.state_precision == crate::state_precision::StatePrecision::Fp16;
        let resident = fp16 || fully_resident;
        // Without the fully resident arena, each scan call keeps only its own
        // keys on the GPU and reads the rest back, so splitting a call would
        // multiply that readback. Such calls run as one scan, as V1's do.
        let chunk_rows = if resident {
            CHUNK_ROWS
        } else {
            rows.len().max(1)
        };
        let state = self.v2o_state.as_mut().expect("checked by the caller");
        let history_before = state.history;
        let rnn = &mut self.rnn;
        let mut results = vec![None; rows.len()];
        type Chunk = (usize, Vec<usize>, Vec<f32>, Vec<ReviewIds>, Vec<bool>);
        let (undo, produced, committed_rows, gpu_error) = std::thread::scope(|scope| {
            let (sender, receiver) = std::sync::mpsc::sync_channel::<Chunk>(1);
            let producer = scope.spawn(move || {
                let mut undo = V2oUndo::default();
                for (index, chunk) in rows.chunks(chunk_rows).enumerate() {
                    let base = index * chunk_rows;
                    let mut steps = Vec::new();
                    let mut step_rows = Vec::new();
                    for (offset, row) in chunk.iter().enumerate() {
                        let outcome = state
                            .features
                            .append(row, base + offset, Some(&mut undo))
                            .and_then(|outcome| {
                                state
                                    .history
                                    .advance(row, outcome.placement())
                                    .map(|()| outcome)
                            });
                        match outcome {
                            Ok(RowOutcome::Retained(step, _)) => {
                                step_rows.push(base + offset);
                                steps.push(step);
                            }
                            Ok(_) => {}
                            Err(error) => return (undo, Err(py_value_error(error))),
                        }
                    }
                    let (features, ids, has_query) = gpu_step_rows(steps, output);
                    let end = base + chunk.len();
                    if sender
                        .send((end, step_rows, features, ids, has_query))
                        .is_err()
                    {
                        break; // the GPU side stopped
                    }
                }
                (undo, Ok(()))
            });
            let mut committed_rows = 0usize;
            let mut gpu_error = None;
            // Test hook: fail after N reviews to exercise prefix recovery.
            let mut fail_after = std::env::var("RWKV_SRS_V2O_TEST_GPU_FAIL_AFTER")
                .ok()
                .and_then(|value| value.parse::<usize>().ok());
            for (end, step_rows, features, ids, has_query) in receiver {
                let mut committed = 0;
                let mut probabilities = Vec::new();
                let limit = fail_after.filter(|&n| n < ids.len());
                let run = limit.unwrap_or(ids.len());
                let row_values = if ids.is_empty() {
                    0
                } else {
                    features.len() / ids.len()
                };
                let mut executed = super::gpu_process_scan::process_feature_rows_gpu_scan(
                    rnn,
                    &ids[..run],
                    &features[..run * row_values],
                    output,
                    true,
                    resident,
                    &mut committed,
                    &mut probabilities,
                );
                if let Some(n) = limit {
                    if executed.is_ok() {
                        executed = Err(crate::gpu::py_gpu_unavailable_error(anyhow::anyhow!(
                            "injected V2o GPU failure after {n} reviews"
                        )));
                    }
                }
                fail_after = fail_after.map(|n| n.saturating_sub(ids.len()));
                if output {
                    for (index, &row) in step_rows.iter().enumerate().take(committed) {
                        if has_query[index] {
                            results[row] = Some(clamp_v2o_probability(probabilities[index]) as f32);
                        }
                    }
                }
                match executed {
                    Ok(()) => committed_rows = end,
                    Err(error) => {
                        committed_rows = step_rows.get(committed).copied().unwrap_or(end);
                        gpu_error = Some(error);
                        break;
                    }
                }
            }
            let (undo, produced) = producer.join().expect("V2o input producer panicked");
            (undo, produced, committed_rows, gpu_error)
        });
        let error = gpu_error.or(produced.err());
        if let Some(error) = error {
            self.v2o_rewind_to_prefix(rows, committed_rows, undo, history_before)?;
            if committed_rows > 0 {
                self.install_committed_v2o_gpu();
            }
            self.gpu_process_committed_rows = committed_rows;
            self.gpu_process_output = (
                results[..committed_rows]
                    .iter()
                    .map(|p| p.map_or(f64::NAN, f64::from))
                    .collect(),
                None,
                None,
            );
            return Err(error);
        }
        if let Some(state) = self.v2o_state.as_mut() {
            state.features.ensure_statics();
        }
        self.install_committed_v2o_gpu();
        let history = self.v2o_history();
        Ok((
            results,
            history.count,
            history.last_review_id,
            history.hex_digest(),
        ))
    }

    /// Rewind the input state and history to before a call, then re-apply
    /// only `rows[..committed_rows]` (whose recurrent work the GPU committed).
    fn v2o_rewind_to_prefix(
        &mut self,
        rows: &[RawRevlogRow],
        committed_rows: usize,
        undo: V2oUndo,
        history_before: V2oHistory,
    ) -> PyResult<()> {
        let state = self.v2o_state.as_mut().expect("V2o state checked");
        state.features.restore(undo);
        state.history = history_before;
        for (ordinal, row) in rows[..committed_rows].iter().enumerate() {
            state
                .features
                .append(row, ordinal, None)
                .and_then(|outcome| state.history.advance(row, outcome.placement()))
                .map_err(|e| py_value_error(format!("V2o GPU prefix recovery failed: {e}")))?;
        }
        state.features.ensure_statics();
        Ok(())
    }

    /// Run prepared steps on the GPU scan. As in V1, successful chunks are
    /// committed as they complete. If a later chunk fails, the input state is
    /// rewound and only the raw rows before the first uncommitted step are
    /// re-applied, so input state, recurrent state and history agree; the
    /// committed rows and their results are left for `take_gpu_process_progress`.
    fn v2o_execute_gpu(
        &mut self,
        rows: &[RawRevlogRow],
        steps: Vec<Step>,
        step_rows: Vec<usize>,
        undo: V2oUndo,
        history_before: V2oHistory,
        output: bool,
        fully_resident: bool,
    ) -> PyResult<(Vec<Option<f32>>, u64, Option<i64>, String)> {
        let (features, ids, has_query) = gpu_step_rows(steps, output);
        let fp16 = self.rnn.state_precision == crate::state_precision::StatePrecision::Fp16;
        let resident = fp16 || fully_resident;
        let mut committed = 0;
        let mut probabilities = Vec::new();
        // Test hook: fail after N reviews to exercise prefix recovery.
        let fail_after = std::env::var("RWKV_SRS_V2O_TEST_GPU_FAIL_AFTER")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&n| n < ids.len());
        let executed = match fail_after {
            Some(n) => {
                let row_values = features.len() / ids.len();
                super::gpu_process_scan::process_feature_rows_gpu_scan(
                    &mut self.rnn,
                    &ids[..n],
                    &features[..n * row_values],
                    output,
                    true,
                    resident,
                    &mut committed,
                    &mut probabilities,
                )
                .and_then(|()| {
                    Err(crate::gpu::py_gpu_unavailable_error(anyhow::anyhow!(
                        "injected V2o GPU failure after {n} reviews"
                    )))
                })
            }
            None => super::gpu_process_scan::process_feature_rows_gpu_scan(
                &mut self.rnn,
                &ids,
                &features,
                output,
                true,
                resident,
                &mut committed,
                &mut probabilities,
            ),
        };
        let mut results = vec![None; rows.len()];
        if output {
            for (index, &row) in step_rows.iter().enumerate().take(committed) {
                if has_query[index] {
                    results[row] = Some(clamp_v2o_probability(probabilities[index]) as f32);
                }
            }
        }
        match executed {
            Ok(()) => {
                if let Some(state) = self.v2o_state.as_mut() {
                    state.features.ensure_statics();
                }
                self.install_committed_v2o_gpu();
                let history = self.v2o_history();
                Ok((
                    results,
                    history.count,
                    history.last_review_id,
                    history.hex_digest(),
                ))
            }
            Err(error) => {
                let committed_rows = step_rows.get(committed).copied().unwrap_or(rows.len());
                self.v2o_rewind_to_prefix(rows, committed_rows, undo, history_before)?;
                if committed_rows > 0 {
                    self.install_committed_v2o_gpu();
                }
                self.gpu_process_committed_rows = committed_rows;
                self.gpu_process_output = (
                    results[..committed_rows]
                        .iter()
                        .map(|p| p.map_or(f64::NAN, f64::from))
                        .collect(),
                    None,
                    None,
                );
                Err(error)
            }
        }
    }

    fn require_v2o(&self) -> PyResult<()> {
        if self.rnn.model_version() != ModelVersion::V2o {
            return Err(py_value_error("this operation requires a V2o model"));
        }
        Ok(())
    }

    fn require_v2o_transaction(&self) -> PyResult<()> {
        self.require_v2o()?;
        if !self.mutation_is_deferred()? {
            return Err(py_value_error(
                "V2o state changes require begin_mutation / commit_mutation publication",
            ));
        }
        Ok(())
    }

    pub(super) fn v2o_history(&self) -> V2oHistory {
        self.v2o_state
            .as_ref()
            .map_or(V2oHistory::default(), |s| s.history)
    }

    /// Replace all state by a replay of a complete raw snapshot (reference
    /// semantics). Detached: the old state returns on abort.
    /// Replace all state by a whole-history replay. `identity` injects frozen
    /// draws (qualification only). With `output`, returns the replay's query
    /// probabilities in model-row order.
    pub(super) fn v2o_rebuild_impl(
        &mut self,
        revlog: Vec<RawRevlogRow>,
        cards: Vec<CardRow>,
        decks: Vec<DeckRow>,
        rollover_phase_ms: i64,
        mode: &str,
        output: bool,
        identity: Option<IdentityTable>,
        num_threads: Option<usize>,
    ) -> PyResult<((u64, Option<i64>, String), Option<Vec<f32>>)> {
        self.require_v2o_transaction()?;
        self.require_no_live_session("V2o rebuild_collection")?;
        let gpu = mode == "gpu";
        let execution = if gpu {
            V2oExecution::Fast
        } else {
            V2oExecution::parse(mode)?
        };
        if !(0..DAY_MS).contains(&rollover_phase_ms) {
            return Err(py_value_error(
                "rollover_phase_ms must lie in [0, 86400000)",
            ));
        }
        let identity = identity.unwrap_or_else(|| IdentityTable::seeded(self.v5o_seed));
        let (features, steps) =
            V2oState::from_snapshot(&revlog, &cards, &decks, rollover_phase_ms, identity)
                .map_err(py_value_error)?;
        let mut order: Vec<usize> = (0..revlog.len()).collect();
        order.sort_by_key(|&i| (revlog[i].id, i));
        let history = V2oHistory::of_snapshot(order.iter().map(|&i| &revlog[i]), &cards, &decks)
            .map_err(py_value_error)?;
        let weights = self.rnn.v1_weights_handle().map_err(py_value_error)?;
        // The replacement starts from empty maps: publish any deferred GPU
        // state into the maps being set aside, and drop the GPU caches.
        self.v2o_sync_gpu_process()?;
        self.rnn.gpu_process_scan = None;
        self.rnn.invalidate_gpu();
        let previous_maps = RecurrentMaps::take(&mut self.rnn);
        let previous_state = self.v2o_state.take();
        let executed = if gpu && !steps.is_empty() {
            gpu_replay(&mut self.rnn, steps, output)
        } else if execution == V2oExecution::Fast && !steps.is_empty() {
            // Fast replay into the (now empty) detached maps: the state-only
            // builder, or the module pipeline when predictions are returned.
            execute_steps_detached(&self.rnn, &weights, steps, output, num_threads).map(
                |(values, deferred)| {
                    match deferred {
                        Some(V2oDeferred::StateBuild(mut mutation)) => {
                            mutation.commit(&mut self.rnn)
                        }
                        Some(V2oDeferred::Pipeline(mut mutation)) => mutation.commit(&mut self.rnn),
                        None => {}
                    }
                    values
                },
            )
        } else {
            execute_steps(
                &mut self.rnn,
                &weights,
                steps,
                output,
                execution,
                num_threads,
            )
        };
        let values = match executed {
            Ok(values) => values,
            Err(error) => {
                self.rnn.gpu_process_scan = None;
                self.rnn.invalidate_gpu();
                RecurrentMaps::take(&mut self.rnn);
                previous_maps.put_back(&mut self.rnn);
                self.v2o_state = previous_state;
                return Err(error);
            }
        };
        self.v2o_state = Some(V2oRuntimeState {
            features,
            history,
            scope: None,
        });
        self.install_v2o_rebuild(V2oRebuild {
            previous_state,
            previous_maps,
        });
        let predictions = output.then(|| values.into_iter().flatten().collect());
        Ok((history.metadata(), predictions))
    }

    /// Append raw rows (V1-style online rules). Returns, per row, the
    /// probability of a retained non-first review (`None` otherwise).
    pub(super) fn v2o_process_impl(
        &mut self,
        rows: Vec<RawRevlogRow>,
        output: bool,
        undoable: bool,
        mode: &str,
        fully_resident: bool,
        num_threads: Option<usize>,
    ) -> PyResult<(Vec<Option<f32>>, u64, Option<i64>, String)> {
        self.require_no_live_session("V2o processing")?;
        self.v2o_process_with_live(
            rows,
            output,
            undoable,
            mode,
            None,
            fully_resident,
            num_threads,
        )
    }

    /// One Live answer: processed undoably with the paired Live index frame.
    pub(super) fn v2o_live_process_answer_impl(
        &mut self,
        token: u64,
        row: RawRevlogRow,
        requeue: bool,
        num_threads: Option<usize>,
    ) -> PyResult<(Option<f32>, u64, u64, Option<i64>, String)> {
        self.require_v2o()?;
        let session = self.live_session_ref(token)?;
        let mode = match session.mode() {
            super::live_session::LivePredictionMode::Oracle => "oracle",
            // GPU ranks candidates; individual answers use the Fast CPU path.
            super::live_session::LivePredictionMode::Fast
            | super::live_session::LivePredictionMode::Gpu => "fast",
        };
        let slot = session.candidate_slot(row.cid)?;
        let state = self
            .v2o_state
            .as_ref()
            .ok_or_else(|| py_value_error("the V2o runtime has no collection yet"))?;
        let ctx = state.features.catalog.context(row.cid);
        let phase = state.features.rollover_phase_ms();
        let input = ReviewInput {
            review_id: row.id,
            card_id: row.cid,
            note_id: MaybeId::Present(ctx.note_key),
            deck_id: MaybeId::Present(ctx.deck_key),
            preset_id: MaybeId::Present(ctx.preset_key),
            day_offset: ((i128::from(row.id) - i128::from(phase)).div_euclid(i128::from(DAY_MS)))
                as f64,
            elapsed_days: 0.0,
            elapsed_seconds: 0.0,
            rating: Some(row.ease),
            duration: Some(row.time as f64),
            state: None,
            exact: Some(ExactReviewContext {
                review_start_ms: row.id - row.time,
                review_finish_ms: Some(row.id),
                rollover_phase_ms: phase,
            }),
        };
        let live = LiveAnswer {
            slot,
            input,
            undo: session.begin_answer_undo(slot),
            requeue,
        };
        let (results, count, last_id, digest) = self.v2o_process_with_live(
            vec![row],
            true,
            true,
            mode,
            Some(live),
            false,
            num_threads,
        )?;
        let generation = self
            .live_session
            .as_ref()
            .expect("validated Live session")
            .generation();
        Ok((results[0], generation, count, last_id, digest))
    }

    fn v2o_process_with_live(
        &mut self,
        rows: Vec<RawRevlogRow>,
        output: bool,
        undoable: bool,
        mode: &str,
        live: Option<LiveAnswer>,
        fully_resident: bool,
        num_threads: Option<usize>,
    ) -> PyResult<(Vec<Option<f32>>, u64, Option<i64>, String)> {
        self.require_v2o_transaction()?;
        let gpu = mode == "gpu";
        let execution = if gpu {
            V2oExecution::Fast
        } else {
            V2oExecution::parse(mode)?
        };
        if self.v2o_state.is_none() {
            return Err(py_value_error(
                "a V2o runtime starts from rebuild_collection (cards, decks, rollover phase and history)",
            ));
        }
        if gpu && (undoable || live.is_some()) {
            return Err(py_value_error(
                "V2o undoable and Live answers run on the CPU",
            ));
        }
        // Found before anything is committed, on every online path.
        require_id_order(self.v2o_history().last_review_id, &rows)?;
        if !gpu {
            // CPU execution reads and writes canonical CPU state.
            self.v2o_sync_gpu_process()?;
        }
        if undoable {
            if self.undo_limit == 0 || rows.len() != 1 {
                return Err(py_value_error(
                    "V2o undoable processing requires one row and a positive undo_limit",
                ));
            }
            self.undo_stack
                .try_reserve(1)
                .map_err(|e| PyMemoryError::new_err(e.to_string()))?;
        }
        if gpu && self.v2o_state.as_ref().is_some_and(|s| s.scope.is_none()) {
            return self.v2o_process_gpu_pipelined(&rows, output, fully_resident);
        }
        let state = self.v2o_state.as_mut().expect("checked above");
        let history_before = state.history;
        let mut undo = V2oUndo::default();
        let mut steps = Vec::new();
        let mut step_rows = Vec::new();
        let prepared: Result<(), String> = (|| {
            for (ordinal, row) in rows.iter().enumerate() {
                let outcome = state.features.append(row, ordinal, Some(&mut undo))?;
                state.history.advance(row, outcome.placement())?;
                if let RowOutcome::Retained(step, _) = outcome {
                    step_rows.push(ordinal);
                    steps.push(step);
                }
            }
            Ok(())
        })();
        let scoped = match prepared {
            Err(error) => Err(py_value_error(error)),
            Ok(()) => {
                let ids: Vec<ReviewIds> = steps.iter().map(|s| s.ids).collect();
                state.require_scope(&ids)
            }
        };
        if let Err(error) = scoped {
            state.features.restore(undo);
            state.features.ensure_statics();
            state.history = history_before;
            return Err(error);
        }
        if gpu {
            return self.v2o_execute_gpu(
                &rows,
                steps,
                step_rows,
                undo,
                history_before,
                output,
                fully_resident,
            );
        }
        if let Err(error) = self.rnn.materialize_flat_cpu_state() {
            let state = self.v2o_state.as_mut().expect("checked above");
            state.features.restore(undo);
            state.features.ensure_statics();
            state.history = history_before;
            return Err(py_value_error(error));
        }
        let weights = self.rnn.v1_weights_handle().map_err(py_value_error)?;
        // Fast batches use V1's detached module pipeline (or its state-only
        // builder); scalar and undoable answers keep the per-row executor.
        let detached = execution == V2oExecution::Fast && !undoable && steps.len() > 1;
        let (recurrent, executed) = if detached {
            let executed = execute_steps_detached(&self.rnn, &weights, steps, output, num_threads);
            (BatchRecurrentUndoFrame::capture(&self.rnn, &[]), executed)
        } else {
            let ids: Vec<ReviewIds> = steps.iter().map(|s| s.ids).collect();
            let recurrent = BatchRecurrentUndoFrame::capture(&self.rnn, &ids);
            let executed = execute_steps(
                &mut self.rnn,
                &weights,
                steps,
                output,
                execution,
                num_threads,
            )
            .map(|r| (r, None));
            (recurrent, executed)
        };
        let mut mutation = V2oMutation {
            features: undo,
            recurrent,
            history: history_before,
            deferred: None,
        };
        let probabilities = match executed {
            Ok((values, deferred)) => {
                mutation.deferred = deferred;
                values
            }
            Err(error) => {
                mutation
                    .restore(&mut self.rnn, &mut self.v2o_state)
                    .map_err(py_value_error)?;
                return Err(error);
            }
        };
        let mut results = vec![None; rows.len()];
        for (row, probability) in step_rows.into_iter().zip(probabilities) {
            results[row] = probability;
        }
        if let Some(state) = self.v2o_state.as_mut() {
            state.features.ensure_statics();
        }
        let history = self.v2o_history();
        let (live_undo, live_update) = match live {
            Some(live) => (Some(live.undo), Some((live.slot, live.input, live.requeue))),
            None => (None, None),
        };
        self.install_v2o_mutation(mutation, undoable, live_undo);
        if let Some((slot, input, requeue)) = live_update {
            self.live_session
                .as_mut()
                .expect("validated Live session")
                .apply_answer(slot, &input, requeue);
        }
        Ok((
            results,
            history.count,
            history.last_review_id,
            history.hex_digest(),
        ))
    }

    /// Scalar `predict()`: one query on V1's scalar path (the readable
    /// per-row forward under the constructor's CPU profile), as V1's
    /// `predict()` does.
    pub(super) fn v2o_predict_one_impl(
        &mut self,
        cid: i64,
        target_ms: i64,
        num_threads: Option<usize>,
    ) -> PyResult<f32> {
        self.require_v2o()?;
        if self
            .pending_mutation
            .as_ref()
            .is_some_and(|t| t.has_mutation())
            || self.pending_live_session.is_some()
        {
            return Err(py_value_error(
                "V2o prediction cannot observe an unpublished mutation",
            ));
        }
        self.v2o_state
            .as_mut()
            .ok_or_else(|| py_value_error("the V2o runtime has no collection yet"))?
            .features
            .ensure_statics();
        self.v2o_sync_gpu_process()?;
        let state = self.v2o_state.as_ref().expect("checked above");
        let mut row = vec![0.0f32; ENCODED_WIDTH];
        let (ids, _) = state
            .features
            .query_into(cid, target_ms, &mut row)
            .map_err(py_value_error)?;
        state.require_scope(&[ids])?;
        self.rnn
            .materialize_flat_cpu_state()
            .map_err(py_value_error)?;
        let weights = self.rnn.v1_weights_handle().map_err(py_value_error)?;
        let p = predict_feature_row_probability(
            &self.rnn,
            &weights,
            row,
            ids,
            PredictManyForwardMode::Oracle,
            num_threads,
            &mut None,
        )?;
        Ok(clamp_v2o_probability(p) as f32)
    }

    /// Observational probabilities for (card ID, target time in ms) queries.
    pub(super) fn v2o_predict_impl(
        &mut self,
        queries: &[(i64, i64)],
        mode: &str,
        batch_size: usize,
        num_threads: Option<usize>,
    ) -> PyResult<Vec<f32>> {
        self.require_v2o()?;
        let gpu = mode == "gpu";
        let execution = if gpu {
            V2oExecution::Oracle
        } else {
            V2oExecution::parse(mode)?
        };
        if batch_size == 0 {
            return Err(py_value_error("batch_size must be at least 1"));
        }
        if self
            .pending_mutation
            .as_ref()
            .is_some_and(|t| t.has_mutation())
            || self.pending_live_session.is_some()
        {
            return Err(py_value_error(
                "V2o prediction cannot observe an unpublished mutation",
            ));
        }
        self.v2o_state
            .as_mut()
            .ok_or_else(|| py_value_error("the V2o runtime has no collection yet"))?
            .features
            .ensure_statics();
        self.v2o_sync_gpu_process()?;
        let state = self.v2o_state.as_ref().expect("checked above");
        if state.scope.is_some() {
            state.require_scope(&state.query_ids(queries))?;
        }
        if gpu {
            let probabilities = predict_queries_gpu(
                &mut self.rnn,
                &state.features,
                queries,
                batch_size,
                num_threads,
            )?;
            return Ok(probabilities.into_iter().map(|p| p as f32).collect());
        }
        let (features, ids, without_state) = state_query_rows(&state.features, queries)?;
        self.rnn
            .materialize_flat_cpu_state()
            .map_err(py_value_error)?;
        let weights = self.rnn.v1_weights_handle().map_err(py_value_error)?;
        let probabilities = predict_feature_rows(
            &self.rnn,
            &weights,
            features,
            ids,
            &without_state,
            batch_size,
            num_threads,
            execution,
        )?;
        Ok(probabilities.into_iter().map(|p| p as f32).collect())
    }

    /// Upsert cards and decks and remove deleted cards for later rows. Not
    /// undoable: clears the undo history.
    pub(super) fn v2o_update_catalog_impl(
        &mut self,
        cards: Vec<CardRow>,
        decks: Vec<DeckRow>,
        deleted: Vec<i64>,
    ) -> PyResult<()> {
        self.require_v2o()?;
        if self.pending_mutation.is_some() {
            return Err(py_value_error(
                "catalog updates cannot overlap a pending mutation",
            ));
        }
        if self.live_session.is_some() {
            return Err(py_value_error(
                "close the Live session before updating the catalog",
            ));
        }
        let state = self
            .v2o_state
            .as_mut()
            .ok_or_else(|| py_value_error("the V2o runtime has no collection yet"))?;
        state
            .features
            .update_catalog(&cards, &decks, &deleted)
            .map_err(py_value_error)?;
        state.features.ensure_statics();
        self.undo_stack.clear();
        Ok(())
    }

    /// Count, last row ID, rows digest and catalog digest of the committed
    /// history.
    pub(super) fn v2o_history_metadata_impl(&self) -> PyResult<(u64, Option<i64>, String, String)> {
        self.require_v2o()?;
        if self.pending_mutation.is_some() {
            return Err(py_value_error(
                "V2o history inspection requires a committed runtime",
            ));
        }
        let history = self.v2o_history();
        Ok((
            history.count,
            history.last_review_id,
            history.hex_digest(),
            history.hex_catalog_digest(),
        ))
    }
}

/// The history fingerprint of a snapshot, without a runtime: the first
/// `limit` revlog rows as listed, put in processing order (revlog ID, then
/// input position), under the snapshot's cards and decks tables. Returns the
/// count, the last row ID, the rows digest and the catalog digest, as a
/// runtime rebuilt from those rows and tables reports them.
#[pyfunction]
pub(crate) fn v2o_history_fingerprint(
    py: Python<'_>,
    revlog: &[u8],
    limit: u64,
    cards: &[u8],
    decks: &[u8],
) -> PyResult<(u64, Option<i64>, String, String)> {
    const ROW_BYTES: usize = 48;
    if revlog.len() % ROW_BYTES != 0 {
        return Err(py_value_error(
            "revlog rows must hold little-endian int64 rows of 6 values",
        ));
    }
    let cards = parse_cards(cards)?;
    let decks = parse_decks(decks)?;
    py.allow_threads(|| {
        let count = (revlog.len() / ROW_BYTES).min(usize::try_from(limit).unwrap_or(usize::MAX));
        let value = |row: usize, field: usize| {
            let at = row * ROW_BYTES + field * 8;
            i64::from_le_bytes(revlog[at..at + 8].try_into().expect("8-byte field"))
        };
        let mut rows: Vec<RawRevlogRow> = (0..count)
            .map(|row| RawRevlogRow {
                id: value(row, 0),
                cid: value(row, 1),
                ease: value(row, 2),
                time: value(row, 3),
                kind: value(row, 4),
                factor: value(row, 5),
            })
            .collect();
        if rows.windows(2).any(|pair| pair[0].id > pair[1].id) {
            rows.sort_by_key(|row| row.id); // stable: input order breaks ties
        }
        let history =
            V2oHistory::of_snapshot(rows.iter(), &cards, &decks).map_err(py_value_error)?;
        Ok((
            history.count,
            history.last_review_id,
            history.hex_digest(),
            history.hex_catalog_digest(),
        ))
    })
}

/// Qualification hook (not public API): replay encoded V2o rows through the
/// readable Oracle path, row by row, and return the query-row probabilities.
/// `keys` holds card, note, deck and preset entity keys per row.
#[pyfunction]
pub(crate) fn v2o_qualification_oracle(
    model_path: std::path::PathBuf,
    encoded: &[u8],
    keys: Vec<i64>,
    is_query: Vec<bool>,
) -> PyResult<Vec<f64>> {
    let mut rnn =
        NativeRnn::from_checkpoint(model_path).map_err(|e| PyValueError::new_err(e.to_string()))?;
    if rnn.model_version() != ModelVersion::V2o {
        return Err(PyValueError::new_err(
            "the qualification oracle requires a V2o model",
        ));
    }
    let weights = rnn
        .v1_weights_handle()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let values: &[f32] = bytemuck::try_cast_slice(encoded)
        .map_err(|_| PyValueError::new_err("encoded rows must be little-endian float32"))?;
    let rows = is_query.len();
    if values.len() != rows * ENCODED_WIDTH || keys.len() != rows * 4 {
        return Err(PyValueError::new_err(
            "encoded rows, keys and query flags must align",
        ));
    }
    let mut deterministic = FeatureState::default();
    let mut probabilities = Vec::new();
    for row in 0..rows {
        let features = values[row * ENCODED_WIDTH..(row + 1) * ENCODED_WIDTH].to_vec();
        let k = &keys[row * 4..row * 4 + 4];
        let ids = (k[0], k[1], k[2], k[3]);
        if is_query[row] {
            let p = predict_feature_row_probability(
                &rnn,
                &weights,
                features,
                ids,
                PredictManyForwardMode::Oracle,
                None,
                &mut None,
            )?;
            probabilities.push(clamp_v2o_probability(p));
        } else {
            process_features_with_state(
                &mut rnn,
                &weights,
                &mut deterministic,
                features,
                None,
                ids,
                false,
                None,
                &mut None,
            )?;
        }
    }
    Ok(probabilities)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows of every kind for 40 cards: learning, review, relearn, filtered
    /// with and without rescheduling (cram), unrated, and IDs Anki cannot
    /// write. Cards come in pairs that share a note, every other pair created
    /// more than a second apart. Card 7 of every 8 has no cards row; card 5
    /// of every 8 never starts learning.
    fn fabricated() -> (Vec<RawRevlogRow>, Vec<CardRow>, Vec<DeckRow>) {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = |n: u64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % n
        };
        let base = 1_700_000_000_000_i64;
        // Pairs 600 ms apart (one creation batch) and 1,500 ms apart (two).
        let card_id = |card: i64| {
            base + card * 1_000
                + match card % 4 {
                    1 => -400,
                    3 => 500,
                    _ => 0,
                }
        };
        let cards: Vec<CardRow> = (0..40)
            .filter(|card| card % 8 != 7)
            .map(|card| CardRow {
                id: card_id(card),
                note: base + (card / 2) * 2_000,
                deck: base - 10 + card % 3,
            })
            .collect();
        // The third deck has no decks row: its preset is unknown.
        let decks = vec![
            DeckRow {
                id: base - 10,
                preset: base - 20,
                parent: 0,
            },
            DeckRow {
                id: base - 9,
                preset: base - 19,
                parent: 0,
            },
        ];
        let mut rows = Vec::new();
        let mut id = base + 100_000;
        for _ in 0..1_200 {
            id += 1 + next(90_000) as i64;
            let card = next(40) as i64;
            let kind = if card % 8 == 5 {
                1 + next(3) as i64
            } else {
                next(4) as i64
            };
            rows.push(RawRevlogRow {
                id,
                cid: match next(60) {
                    0 => 0,
                    1 => -5,
                    _ => card_id(card),
                },
                ease: next(5) as i64,
                time: next(20_000) as i64,
                kind,
                factor: if next(3) == 0 { 0 } else { 2_500 },
            });
        }
        (rows, cards, decks)
    }

    fn online(
        rows: &[RawRevlogRow],
        cards: &[CardRow],
        decks: &[DeckRow],
        replayed: usize,
    ) -> V2oHistory {
        let (mut state, _) = V2oState::from_snapshot(
            &rows[..replayed],
            cards,
            decks,
            0,
            IdentityTable::seeded(5489),
        )
        .expect("replay");
        let mut history =
            V2oHistory::of_snapshot(rows[..replayed].iter(), cards, decks).expect("chain");
        for (ordinal, row) in rows.iter().enumerate().skip(replayed) {
            let outcome = state.append(row, ordinal, None).expect("append");
            history.advance(row, outcome.placement()).expect("advance");
        }
        history
    }

    #[test]
    fn replayed_and_online_histories_have_one_fingerprint() {
        let (rows, cards, decks) = fabricated();
        let checked = V2oHistory::of_snapshot(rows.iter(), &cards, &decks).expect("chain");
        assert_ne!(checked.catalog_digest, [0; 32]);
        for replayed in [0, 1, rows.len() / 3, rows.len() - 1, rows.len()] {
            assert_eq!(
                online(&rows, &cards, &decks, replayed),
                checked,
                "{replayed} rows replayed"
            );
        }
    }

    #[test]
    fn the_catalog_chain_follows_the_cards_with_committed_rows() {
        let (rows, cards, decks) = fabricated();
        let chain = |cards: &[CardRow], decks: &[DeckRow]| {
            V2oHistory::of_snapshot(rows.iter(), cards, decks).expect("chain")
        };
        let base = chain(&cards, &decks);
        let differs = |other: V2oHistory| {
            assert_eq!(other.digest, base.digest);
            other.catalog_digest != base.catalog_digest
        };
        let moved = |index: usize| {
            let mut cards = cards.clone();
            cards[index].deck += 1;
            chain(&cards, &decks)
        };
        // Card 0 has committed rows; card 5 never starts learning.
        assert!(differs(moved(0)));
        assert_eq!(moved(5), base);
        // A deck's preset, a deck gaining its row, a card losing its row.
        let mut changed = decks.clone();
        changed[0].preset += 1;
        assert!(differs(chain(&cards, &changed)));
        let mut known = decks.clone();
        known.push(DeckRow {
            id: decks[0].id + 2,
            preset: decks[0].preset,
            parent: 0,
        });
        assert!(differs(chain(&cards, &known)));
        assert!(differs(chain(&cards[1..], &decks)));
        // An earlier card of a reviewed card's note: its rank moves. A later
        // one within a second, or more than a second later, changes nothing.
        let sibling = |offset: i64| {
            let mut cards = cards.clone();
            cards.push(CardRow {
                id: cards[0].id + offset,
                note: cards[0].note,
                deck: decks[1].id,
            });
            chain(&cards, &decks)
        };
        assert!(differs(sibling(-500)));
        assert_eq!(sibling(1_900), base);
        assert_eq!(sibling(86_400_000), base);
        // An earlier card more than a second before also ends its first batch.
        assert_ne!(sibling(-500).catalog_digest, sibling(-5_000).catalog_digest);
        // The parent, an unused deck and a card of another note change nothing.
        let mut reparented = decks.clone();
        reparented[0].parent = 77;
        reparented.push(DeckRow {
            id: decks[0].id - 50,
            preset: decks[0].preset - 50,
            parent: 0,
        });
        let mut grown = cards.clone();
        grown.push(CardRow {
            id: cards[0].id - 500,
            note: cards[0].note - 500,
            deck: decks[1].id,
        });
        assert_eq!(chain(&grown, &reparented), base);
    }
}
