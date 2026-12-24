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
use super::visit_pipeline::VisitMutation;
use super::visits::{
    predict_row_probability_visits, predict_rows_visits, process_row_visits, RowEntities,
};
use super::{py_value_error, NativeRnn, NativeRuntime, PredictManyForwardMode};
use crate::model_weights::SrsRwkvRnnWeights;
use crate::state::{ExactReviewContext, FeatureState, MaybeId, ReviewInput};
use crate::v2o::catalog::{placements, CardRow, DeckRow, Placement};
use crate::v2o::encoding::IdentityTable;
use crate::v2o::raw::{CommittedRows, RawRevlogRow};
use crate::v2o::state::{RowOutcome, Step, V2oState, V2oUndo};
use crate::v2o::{DAY_MS, ENCODED_WIDTH};
use crate::v3o::blocks::{BlockPopulation, BlockState};
use crate::weights::{ModelVersion, StreamKind};

pub(crate) const CANONICALIZATION: &str = "rwkv-p-v2o-revlog-le-v1";
pub(crate) const CATALOG_CANONICALIZATION: &str = "rwkv-p-v2o-catalog-le-v1";
pub(crate) const V3O_CANONICALIZATION: &str = "rwkv-p-v3o-revlog-le-v1";
pub(crate) const V3O_CATALOG_CANONICALIZATION: &str = "rwkv-p-v3o-catalog-le-v1";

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
///
/// V3o's chains have their own names, and its catalog chain also covers the
/// creation block of every committed row (`blocks`). A block's key is the
/// first card that committed a row in it, so two histories of the same rows
/// have the same keys exactly when they group the cards with committed rows
/// the same way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct V2oHistory {
    pub(crate) digest: [u8; 32],
    pub(crate) catalog_digest: [u8; 32],
    pub(crate) count: u64,
    pub(crate) last_review_id: Option<i64>,
    /// V3o's chains.
    pub(crate) blocks: bool,
}

impl V2oHistory {
    /// The history of a runtime that has consumed no row.
    pub(crate) fn empty(blocks: bool) -> Self {
        Self {
            blocks,
            ..Self::default()
        }
    }

    pub(crate) fn canonicalization(&self) -> &'static str {
        if self.blocks {
            V3O_CANONICALIZATION
        } else {
            CANONICALIZATION
        }
    }

    pub(crate) fn catalog_canonicalization(&self) -> &'static str {
        if self.blocks {
            V3O_CATALOG_CANONICALIZATION
        } else {
            CATALOG_CANONICALIZATION
        }
    }

    /// Consume one raw row. `placement` is the catalog placement the row was
    /// committed under, for a row that has one. `block` is the creation-block
    /// key of a committed V3o row.
    pub(crate) fn advance(
        &mut self,
        row: &RawRevlogRow,
        placement: Option<Placement>,
        block: Option<i64>,
    ) -> Result<(), String> {
        self.count = self.count.checked_add(1).ok_or(if self.blocks {
            "V3o history count exceeds the unsigned-64-bit range"
        } else {
            "V2o history count exceeds the unsigned-64-bit range"
        })?;
        let mut hash = Sha256::new();
        hash.update(self.digest);
        hash.update(self.canonicalization().as_bytes());
        for value in [row.id, row.cid, row.ease, row.time, row.kind, row.factor] {
            hash.update(value.to_le_bytes());
        }
        self.digest = hash.finalize().into();
        if self.blocks {
            // Every committed row has a block, a deleted card's too, so the
            // chain says whether the row had a placement.
            if let Some(block) = block {
                let mut hash = Sha256::new();
                hash.update(self.catalog_digest);
                hash.update(V3O_CATALOG_CANONICALIZATION.as_bytes());
                let placed = i64::from(placement.is_some());
                for value in [row.id, row.cid, block, placed]
                    .into_iter()
                    .chain(placement.unwrap_or_default())
                {
                    hash.update(value.to_le_bytes());
                }
                self.catalog_digest = hash.finalize().into();
            }
        } else if let Some(placement) = placement {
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
    /// compares with. `blocks` (V3o) holds the block keys a rebuild of the
    /// snapshot assigns (`crate::v2o::state::snapshot_blocks`).
    pub(crate) fn of_snapshot<'a>(
        rows: impl Iterator<Item = &'a RawRevlogRow>,
        cards: &[CardRow],
        decks: &[DeckRow],
        blocks: Option<&BlockState>,
    ) -> Result<Self, String> {
        let placements = placements(cards, decks)?;
        let mut history = Self::empty(blocks.is_some());
        let mut committed = CommittedRows::default();
        for row in rows {
            let committed = committed.next(row);
            let placement = if committed {
                placements.get(&row.cid).copied()
            } else {
                None
            };
            let block = match blocks {
                Some(blocks) if committed => Some(
                    blocks
                        .key(row.cid)
                        .ok_or_else(|| format!("card {} has no creation block", row.cid))?,
                ),
                _ => None,
            };
            history.advance(row, placement, block)?;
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

#[derive(Clone, Debug)]
pub(crate) struct V2oRuntimeState {
    pub(crate) features: V2oState,
    pub(crate) history: V2oHistory,
    /// Entity keys whose recurrent state a selective checkpoint load
    /// provided; rows, queries and Live rankings must stay inside it.
    pub(crate) scope: Option<super::checkpoint_bin::CheckpointScope>,
    /// The creation-block keys of that scope (V3o; set with `scope`).
    pub(crate) block_scope: Option<std::collections::BTreeSet<i64>>,
}

impl V2oRuntimeState {
    /// The model's name in messages.
    pub(crate) fn label(&self) -> &'static str {
        if self.features.blocks.is_some() {
            "V3o"
        } else {
            "V2o"
        }
    }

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
                    "{} work routes to recurrent state outside the selectively loaded checkpoint scope (card {card}, note {note}, deck {deck}, preset {preset}). Reload the checkpoint with this card included or omit cards= to load the full state.",
                    self.label()
                )));
            }
        }
        Ok(())
    }

    /// `require_scope` for creation-block memories (V3o).
    pub(crate) fn require_block_scope(&self, blocks: impl Iterator<Item = i64>) -> PyResult<()> {
        let Some(scope) = self.block_scope.as_ref() else {
            return Ok(());
        };
        for block in blocks {
            if !scope.contains(&block) {
                return Err(py_value_error(format!(
                    "V3o work routes to creation-block state outside the selectively loaded checkpoint scope (block {block}). Reload the checkpoint with this card included or omit cards= to load the full state."
                )));
            }
        }
        Ok(())
    }

    /// The creation-block key of a query on `cid` (V3o; `None` for V2o). A
    /// card that can be queried has a committed row, and so a key.
    pub(crate) fn query_block(&self, cid: i64) -> PyResult<Option<i64>> {
        match self.features.blocks.as_ref() {
            None => Ok(None),
            Some(blocks) => blocks.key(cid).map(Some).ok_or_else(|| {
                py_value_error(format!("card {cid} has no committed creation block"))
            }),
        }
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
                    "{} Live candidate card_id={cid} is outside the selectively loaded checkpoint scope. Reload the checkpoint with this card included or omit cards= to load the full state.",
                    self.label()
                )));
            }
            let block = self.features.blocks.as_ref().and_then(|b| b.key(cid));
            self.require_block_scope(block.into_iter())?;
        }
        Ok(())
    }

    /// Refuse queries that would read recurrent state outside a selectively
    /// loaded scope.
    pub(crate) fn require_query_scope(&self, queries: &[(i64, i64)]) -> PyResult<()> {
        if self.scope.is_none() {
            return Ok(());
        }
        self.require_scope(&self.query_ids(queries))?;
        let blocks = self.features.blocks.as_ref();
        self.require_block_scope(
            queries
                .iter()
                .filter_map(|&(cid, _)| blocks.and_then(|b| b.key(cid))),
        )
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
    /// V3o: either kind of Fast batch, from the pipeline of visits.
    Visits(VisitMutation),
}

impl V2oDeferred {
    /// Publish the detached successors into the canonical maps.
    fn commit(self, rnn: &mut NativeRnn) {
        match self {
            Self::Pipeline(mut mutation) => mutation.commit(rnn),
            Self::StateBuild(mut mutation) => mutation.commit(rnn),
            Self::Visits(mut mutation) => mutation.commit(rnn),
        }
    }
}

impl std::fmt::Debug for V2oDeferred {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Pipeline(_) => "V2oDeferred::Pipeline",
            Self::StateBuild(_) => "V2oDeferred::StateBuild",
            Self::Visits(_) => "V2oDeferred::Visits",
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
        if let Some(deferred) = self.deferred.take() {
            deferred.commit(rnn);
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
    block: BTreeMap<i64, NativeRnnModuleState>,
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
            block: std::mem::take(&mut rnn.block_states),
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
        rnn.block_states = self.block;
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

/// The entities of a V3o step.
fn step_entities(ids: ReviewIds, block: Option<i64>) -> PyResult<RowEntities> {
    Ok(RowEntities {
        ids,
        block: block.ok_or_else(|| py_value_error("a V3o row needs its creation block"))?,
    })
}

/// Run steps in order: each query row reads the pre-answer state, each answer
/// row commits every stream. Returns each step's query probability.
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
    // Interleaved streams (V3o): the same layers in the order of visits.
    let visits = weights.layout.stream(StreamKind::Block).is_some();
    for step in steps {
        if visits {
            let row = step_entities(step.ids, step.block)?;
            let probability = match (predict, step.query) {
                (true, Some(query)) => {
                    let p = predict_row_probability_visits(rnn, weights, query, row, num_threads)?;
                    Some(clamp_v2o_probability(p) as f32)
                }
                _ => None,
            };
            process_row_visits(rnn, weights, step.answer, row, num_threads)?;
            results.push(probability);
            continue;
        }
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
///
/// V3o runs both kinds through the pipeline of visits, which runs a query
/// lane only for a row that has a query.
pub(crate) fn execute_steps_detached(
    rnn: &NativeRnn,
    weights: &SrsRwkvRnnWeights,
    steps: Vec<Step>,
    predict: bool,
    num_threads: Option<usize>,
) -> PyResult<(Vec<Option<f32>>, Option<V2oDeferred>)> {
    if weights.layout.stream(StreamKind::Block).is_some() {
        let rows = steps
            .into_iter()
            .map(|step| {
                let entities = step_entities(step.ids, step.block)?;
                Ok((entities, step.query.filter(|_| predict), step.answer))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let (probabilities, mutation) =
            super::visit_pipeline::process_rows_visits_detached(rnn, weights, rows, num_threads)?;
        let results = if predict {
            probabilities
                .into_iter()
                .map(|p| p.map(|p| clamp_v2o_probability(p) as f32))
                .collect()
        } else {
            Vec::new()
        };
        return Ok((results, Some(V2oDeferred::Visits(mutation))));
    }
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
fn require_id_order(label: &str, last: Option<i64>, rows: &[RawRevlogRow]) -> PyResult<()> {
    let mut last = last;
    for row in rows {
        if let Some(previous) = last.filter(|&previous| row.id < previous) {
            return Err(py_value_error(format!(
                "{label} revlog row id={} is older than the last processed row id={previous}. Rows are processed in id order; call rebuild_collection with the complete history.",
                row.id
            )));
        }
        last = Some(row.id);
    }
    Ok(())
}

/// A rebuild's qualification setting for creation blocks: a table of int64
/// (card ID, label) pairs that gives each card's block. Without one the
/// model's own rule applies.
pub(crate) fn parse_block_table(table: Option<&[u8]>) -> PyResult<Option<BlockPopulation>> {
    let Some(table) = table else {
        return Ok(None);
    };
    let values = parse_i64s(table, 2, "block table")?;
    let mut pairs: Vec<(i64, i64)> = values.chunks_exact(2).map(|p| (p[0], p[1])).collect();
    pairs.sort_unstable();
    if pairs.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err(py_value_error("the block table repeats a card"));
    }
    Ok(Some(BlockPopulation::Injected(pairs)))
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
/// `GPU_FEATURE_STRIDE`. With them the steps' entity keys: card, note, deck
/// and preset, and each step's creation block when the steps carry one (V3o).
fn gpu_step_rows(steps: Vec<Step>, predict: bool) -> GpuStepRows {
    let per = if predict { 2 } else { 1 };
    let mut features = vec![0.0f32; steps.len() * per * GPU_FEATURE_STRIDE];
    let mut ids = Vec::with_capacity(steps.len());
    let mut blocks = Vec::new();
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
        blocks.extend(step.block);
    }
    GpuStepRows {
        features,
        // All steps of a model carry a block or none does; the scan checks
        // the count against its streams.
        blocks: (!blocks.is_empty()).then_some(blocks),
        ids,
        has_query,
    }
}

/// Steps as the GPU scan takes them (see `gpu_step_rows`).
struct GpuStepRows {
    features: Vec<f32>,
    ids: Vec<ReviewIds>,
    blocks: Option<Vec<i64>>,
    has_query: Vec<bool>,
}

/// Whole-history replay on the GPU scan into the runtime's (fresh) maps.
fn gpu_replay(rnn: &mut NativeRnn, steps: Vec<Step>, predict: bool) -> PyResult<Vec<Option<f32>>> {
    // V1's facade uses the fully resident arena for complete calls of at
    // least 200,000 reviews (DEFAULT_GPU_FULLY_RESIDENT_MIN_REVIEWS).
    let large = steps.len() >= 200_000;
    let GpuStepRows {
        features,
        ids,
        blocks,
        has_query,
    } = gpu_step_rows(steps, predict);
    let fp16 = rnn.state_precision == crate::state_precision::StatePrecision::Fp16 || large;
    let mut committed = 0;
    let mut probabilities = Vec::new();
    super::gpu_process_scan::process_feature_rows_gpu_scan(
        rnn,
        &ids,
        blocks.as_deref(),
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

/// Query rows as the GPU predictor takes them (see `gpu_query_rows`).
struct GpuQueryRows {
    /// `GPU_FEATURE_STRIDE` values per row.
    features: Vec<f32>,
    ids: Vec<ReviewIds>,
    /// Each row's creation block (V3o).
    blocks: Option<Vec<i64>>,
    /// Ascending indices of the rows without full recurrent state.
    without_state: Vec<usize>,
}

impl GpuQueryRows {
    fn keys(&self) -> super::gpu::GpuRowKeys<'_> {
        super::gpu::GpuRowKeys {
            ids: &self.ids,
            blocks: self.blocks.as_deref(),
        }
    }

    /// Remove the rows without full recurrent state, keeping the order of
    /// the rest. Returns the removed rows' encoded inputs and keys.
    fn take_without_state(&mut self) -> Vec<(Vec<f32>, ReviewIds, Option<i64>)> {
        let rows = take_rows(
            &mut self.features,
            &mut self.ids,
            &self.without_state,
            GPU_FEATURE_STRIDE,
        );
        let mut taken_blocks = Vec::with_capacity(rows.len());
        if let Some(blocks) = self.blocks.as_mut() {
            let mut next = self.without_state.iter().copied().peekable();
            let mut row = 0;
            blocks.retain(|&block| {
                let taken = next.next_if_eq(&row).is_some();
                if taken {
                    taken_blocks.push(block);
                }
                row += 1;
                !taken
            });
        }
        let mut taken_blocks = taken_blocks.into_iter();
        rows.into_iter()
            .map(|(features, ids)| (features, ids, taken_blocks.next()))
            .collect()
    }
}

/// Query rows for the GPU (`GPU_FEATURE_STRIDE` per row), entity keys and
/// the ascending indices of rows without full recurrent state, built in
/// parallel for large chunks.
fn gpu_query_rows(
    state: &V2oState,
    queries: &[(i64, i64)],
    num_threads: Option<usize>,
) -> PyResult<GpuQueryRows> {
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
    // A card that can be queried has a committed row, and so a block key.
    let blocks = state
        .blocks
        .as_ref()
        .map(|blocks| {
            queries
                .iter()
                .map(|&(cid, _)| {
                    blocks.key(cid).ok_or_else(|| {
                        py_value_error(format!("card {cid} has no committed creation block"))
                    })
                })
                .collect::<PyResult<Vec<i64>>>()
        })
        .transpose()?;
    Ok(GpuQueryRows {
        features,
        ids: ids.into_iter().map(|(ids, _)| ids).collect(),
        blocks,
        without_state,
    })
}

fn rows_without_state(ids: &[(ReviewIds, bool)]) -> Vec<usize> {
    ids.iter()
        .enumerate()
        .filter_map(|(row, &(_, has_states))| (!has_states).then_some(row))
        .collect()
}

/// GPU prediction for every caller: `predict_many` and the Live Session.
/// Half arithmetic is checked here, as V1's GPU prediction checks it
/// (`predict_review_inputs_gpu`): a call with an invalid result, or whose
/// sampled rows disagree with the CPU, is answered once more with FP32 GPU
/// arithmetic, which the runtime keeps from then on.
pub(crate) fn predict_queries_gpu(
    rnn: &mut NativeRnn,
    state: &V2oRuntimeState,
    queries: &[(i64, i64)],
    batch_size: usize,
    num_threads: Option<usize>,
) -> PyResult<Vec<f64>> {
    let predict = |rnn: &mut NativeRnn| {
        predict_queries_gpu_unchecked(rnn, &state.features, queries, batch_size, num_threads)
    };
    let values = match predict(rnn) {
        Ok(values) => values,
        Err(error) => {
            let Some(reason) = rnn.take_gpu_half_math_rejection() else {
                return Err(error);
            };
            rnn.reject_gpu_half_math(reason);
            return predict(rnn);
        }
    };
    let Some(rows) = rnn.gpu_half_math_check_rows(values.len()) else {
        return Ok(values);
    };
    let sampled: Vec<(i64, i64)> = rows.iter().map(|&row| queries[row]).collect();
    let cpu = predict_queries_cpu(
        rnn,
        state,
        &sampled,
        batch_size,
        num_threads,
        V2oExecution::Fast,
    )?;
    let sample = |values: &[f64]| rows.iter().map(|&row| values[row]).collect::<Vec<f64>>();
    let Some(reason) = rnn.gpu_half_math_verdict(&sample(&values), &cpu) else {
        return Ok(values);
    };
    rnn.reject_gpu_half_math(reason);
    let values = predict(rnn)?;
    super::gpu::require_gpu_agreement(&sample(&values), &cpu).map_err(crate::gpu::py_gpu_error)?;
    Ok(values)
}

/// Observational GPU prediction on V1's resident predictor. Large calls
/// overlap the next chunk's CPU query rows with the previous chunk's GPU
/// work, as V1's pipelined path does; out-of-memory chunks split adaptively.
/// Private: callers go through `predict_queries_gpu`, which checks half
/// arithmetic.
fn predict_queries_gpu_unchecked(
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
    let mut set_aside = |chunk: usize, rows: &mut GpuQueryRows| {
        if !rows.without_state.is_empty() {
            let taken = rows.take_without_state();
            single.extend(
                rows.without_state
                    .iter()
                    .map(|row| chunk * batch_size + row)
                    .zip(taken),
            );
        }
    };
    let pipelined = queries.len() > batch_size
        && super::gpu::gpu_prediction_pipeline_enabled().map_err(py_value_error)?;
    if pipelined {
        rnn.begin_gpu_prediction_pipeline_with(|| {
            let (ids, blocks): (Vec<ReviewIds>, Vec<i64>) = queries
                .iter()
                .filter_map(|&(cid, _)| {
                    let (_, k) = state.live_anchor(cid).ok()?;
                    let block = match state.blocks.as_ref() {
                        Some(blocks) => blocks.key(cid)?,
                        None => 0,
                    };
                    state
                        .has_states(&k)
                        .then_some(((k[0], k[1], k[2], k[3]), block))
                })
                .unzip();
            (ids, state.blocks.is_some().then_some(blocks))
        })
        .map_err(py_gpu_error)?;
        let start = std::time::Instant::now();
        let mut pending = std::collections::VecDeque::with_capacity(2);
        let mut pending_bytes = 0u64;
        let result = (|| {
            for (index, chunk) in queries.chunks(batch_size).enumerate() {
                let mut rows = gpu_query_rows(state, chunk, num_threads)?;
                set_aside(index, &mut rows);
                if rows.ids.is_empty() {
                    continue;
                }
                submit_gpu_prediction_pipeline_features(
                    rnn,
                    GpuPredictionFeatures::Strided(&rows.features, GPU_FEATURE_STRIDE),
                    rows.keys(),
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
            let mut rows = gpu_query_rows(state, chunk, num_threads)?;
            set_aside(index, &mut rows);
            if rows.ids.is_empty() {
                continue;
            }
            predict_gpu_adaptive(
                rnn,
                GpuPredictionFeatures::Strided(&rows.features, GPU_FEATURE_STRIDE),
                rows.keys(),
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
    // one-row path, after the GPU work of the call. V3o's is the readable
    // path over its order of visits.
    let (without_state, rows): (Vec<usize>, Vec<_>) = single.into_iter().unzip();
    rnn.materialize_flat_cpu_state().map_err(py_value_error)?;
    let weights = rnn.v1_weights_handle();
    let single = if state.blocks.is_some() {
        rows.into_iter()
            .map(|(features, ids, block)| {
                predict_row_probability_visits(
                    rnn,
                    &weights,
                    features,
                    step_entities(ids, block)?,
                    num_threads,
                )
                .map(clamp_v2o_probability)
            })
            .collect::<PyResult<Vec<f64>>>()?
    } else {
        let rows = rows
            .into_iter()
            .map(|(features, ids, _)| (features, ids))
            .collect();
        predict_rows_without_state(rnn, &weights, rows, num_threads)?
    };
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

/// Observational probabilities of (card, target time) queries on the CPU,
/// clamped. V2o runs V1's batches; V3o the readable batches over the order
/// of visits.
pub(crate) fn predict_queries_cpu(
    rnn: &mut NativeRnn,
    state: &V2oRuntimeState,
    queries: &[(i64, i64)],
    batch_size: usize,
    num_threads: Option<usize>,
    execution: V2oExecution,
) -> PyResult<Vec<f64>> {
    let (features, ids, without_state) = state_query_rows(&state.features, queries)?;
    rnn.materialize_flat_cpu_state().map_err(py_value_error)?;
    let weights = rnn.v1_weights_handle();
    if state.features.blocks.is_none() {
        return predict_feature_rows(
            rnn,
            &weights,
            features,
            ids,
            &without_state,
            batch_size,
            num_threads,
            execution,
        );
    }
    let rows = queries
        .iter()
        .zip(ids)
        .map(|(&(cid, _), ids)| step_entities(ids, state.query_block(cid)?))
        .collect::<PyResult<Vec<RowEntities>>>()?;
    // Read from the memories themselves: a row with a missing one (a card
    // moved to a note, deck or preset without rows yet) leaves the batches.
    let without_state: Vec<usize> = rows
        .iter()
        .enumerate()
        .filter(|(_, &row)| !rnn.has_stream_states(weights.layout, row))
        .map(|(index, _)| index)
        .collect();
    let probabilities = predict_rows_visits(
        rnn,
        &weights,
        &features,
        ENCODED_WIDTH,
        &rows,
        &without_state,
        batch_size,
        num_threads,
        execution == V2oExecution::Fast,
    )?;
    Ok(probabilities
        .into_iter()
        .map(clamp_v2o_probability)
        .collect())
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
        type Chunk = (usize, Vec<usize>, GpuStepRows);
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
                                    .advance(row, outcome.placement(), outcome.block())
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
                    let end = base + chunk.len();
                    if sender
                        .send((end, step_rows, gpu_step_rows(steps, output)))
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
            for (end, step_rows, step_inputs) in receiver {
                let GpuStepRows {
                    features,
                    ids,
                    blocks,
                    has_query,
                } = step_inputs;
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
                    blocks.as_deref().map(|blocks| &blocks[..run]),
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
                .and_then(|outcome| {
                    state
                        .history
                        .advance(row, outcome.placement(), outcome.block())
                })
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
        let GpuStepRows {
            features,
            ids,
            blocks,
            has_query,
        } = gpu_step_rows(steps, output);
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
                    blocks.as_deref().map(|blocks| &blocks[..n]),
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
                blocks.as_deref(),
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

    /// V2o's runtime serves the models that read its inputs: V2o and V3o.
    fn require_v2o(&self) -> PyResult<()> {
        if !self.rnn.model_version().reads_raw_collection() {
            return Err(py_value_error("this operation requires a V2o model"));
        }
        Ok(())
    }

    /// The model's name in messages ("V2o" or "V3o").
    fn v2o_label(&self) -> &'static str {
        self.rnn.model_version().label()
    }

    fn require_v2o_transaction(&self) -> PyResult<()> {
        self.require_v2o()?;
        if !self.mutation_is_deferred()? {
            return Err(py_value_error(format!(
                "{} state changes require begin_mutation / commit_mutation publication",
                self.v2o_label()
            )));
        }
        Ok(())
    }

    pub(super) fn v2o_history(&self) -> V2oHistory {
        self.v2o_state.as_ref().map_or(
            V2oHistory::empty(self.rnn.model_version() == ModelVersion::V3o),
            |s| s.history,
        )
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
        blocks: Option<BlockPopulation>,
        num_threads: Option<usize>,
    ) -> PyResult<((u64, Option<i64>, String), Option<Vec<f32>>)> {
        self.require_v2o_transaction()?;
        let version = self.rnn.model_version();
        self.require_no_live_session(match version {
            ModelVersion::V3o => "V3o rebuild_collection",
            _ => "V2o rebuild_collection",
        })?;
        // The product groups every card (B1). `blocks` is a qualification
        // setting: blocks given per card.
        let population = match (version, blocks) {
            (ModelVersion::V3o, population) => {
                Some(population.unwrap_or(BlockPopulation::AllCards))
            }
            (_, None) => None,
            (_, Some(_)) => {
                return Err(py_value_error("creation blocks belong to a V3o model"));
            }
        };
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
        let identity = identity.unwrap_or_else(|| IdentityTable::seeded(self.id_encoding_seed));
        let (features, steps) = V2oState::from_snapshot_with_blocks(
            &revlog,
            &cards,
            &decks,
            rollover_phase_ms,
            identity,
            population,
        )
        .map_err(py_value_error)?;
        let mut order: Vec<usize> = (0..revlog.len()).collect();
        order.sort_by_key(|&i| (revlog[i].id, i));
        let history = V2oHistory::of_snapshot(
            order.iter().map(|&i| &revlog[i]),
            &cards,
            &decks,
            features.blocks.as_ref(),
        )
        .map_err(py_value_error)?;
        let weights = self.rnn.v1_weights_handle();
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
                    if let Some(deferred) = deferred {
                        deferred.commit(&mut self.rnn);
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
            block_scope: None,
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
        self.require_no_live_session(match self.rnn.model_version() {
            ModelVersion::V3o => "V3o processing",
            _ => "V2o processing",
        })?;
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
        let label = self.v2o_label();
        let state = self
            .v2o_state
            .as_ref()
            .ok_or_else(|| py_value_error(format!("the {label} runtime has no collection yet")))?;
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
        let label = self.v2o_label();
        let gpu = mode == "gpu";
        let execution = if gpu {
            V2oExecution::Fast
        } else {
            V2oExecution::parse(mode)?
        };
        if self.v2o_state.is_none() {
            return Err(py_value_error(format!(
                "a {label} runtime starts from rebuild_collection (cards, decks, rollover phase and history)"
            )));
        }
        if gpu && (undoable || live.is_some()) {
            return Err(py_value_error(format!(
                "{label} undoable and Live answers run on the CPU"
            )));
        }
        // Found before anything is committed, on every online path.
        require_id_order(label, self.v2o_history().last_review_id, &rows)?;
        if !gpu {
            // CPU execution reads and writes canonical CPU state.
            self.v2o_sync_gpu_process()?;
        }
        if undoable {
            if self.undo_limit == 0 || rows.len() != 1 {
                return Err(py_value_error(format!(
                    "{label} undoable processing requires one row and a positive undo_limit"
                )));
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
                state
                    .history
                    .advance(row, outcome.placement(), outcome.block())?;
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
                state
                    .require_scope(&ids)
                    .and_then(|()| state.require_block_scope(steps.iter().filter_map(|s| s.block)))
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
        let weights = self.rnn.v1_weights_handle();
        // Fast batches use V1's detached module pipeline (or its state-only
        // builder); scalar and undoable answers keep the per-row executor.
        let detached = execution == V2oExecution::Fast && !undoable && steps.len() > 1;
        let (recurrent, executed) = if detached {
            let executed = execute_steps_detached(&self.rnn, &weights, steps, output, num_threads);
            (BatchRecurrentUndoFrame::capture(&self.rnn, &[]), executed)
        } else {
            let ids: Vec<ReviewIds> = steps.iter().map(|s| s.ids).collect();
            let blocks: Vec<i64> = steps.iter().filter_map(|s| s.block).collect();
            let recurrent = BatchRecurrentUndoFrame::capture_with_blocks(&self.rnn, &ids, &blocks);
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
        let label = self.v2o_label();
        if self
            .pending_mutation
            .as_ref()
            .is_some_and(|t| t.has_mutation())
            || self.pending_live_session.is_some()
        {
            return Err(py_value_error(format!(
                "{label} prediction cannot observe an unpublished mutation"
            )));
        }
        self.v2o_state
            .as_mut()
            .ok_or_else(|| py_value_error(format!("the {label} runtime has no collection yet")))?
            .features
            .ensure_statics();
        self.v2o_sync_gpu_process()?;
        let state = self.v2o_state.as_ref().expect("checked above");
        let mut row = vec![0.0f32; ENCODED_WIDTH];
        let (ids, _) = state
            .features
            .query_into(cid, target_ms, &mut row)
            .map_err(py_value_error)?;
        let block = state.query_block(cid)?;
        state.require_scope(&[ids])?;
        state.require_block_scope(block.into_iter())?;
        self.rnn
            .materialize_flat_cpu_state()
            .map_err(py_value_error)?;
        let weights = self.rnn.v1_weights_handle();
        let p = match block {
            Some(block) => predict_row_probability_visits(
                &self.rnn,
                &weights,
                row,
                RowEntities { ids, block },
                num_threads,
            )?,
            None => predict_feature_row_probability(
                &self.rnn,
                &weights,
                row,
                ids,
                PredictManyForwardMode::Oracle,
                num_threads,
                &mut None,
            )?,
        };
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
        let label = self.v2o_label();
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
            return Err(py_value_error(format!(
                "{label} prediction cannot observe an unpublished mutation"
            )));
        }
        self.v2o_state
            .as_mut()
            .ok_or_else(|| py_value_error(format!("the {label} runtime has no collection yet")))?
            .features
            .ensure_statics();
        self.v2o_sync_gpu_process()?;
        let state = self.v2o_state.as_ref().expect("checked above");
        state.require_query_scope(queries)?;
        if gpu {
            let values =
                predict_queries_gpu(&mut self.rnn, state, queries, batch_size, num_threads)?;
            return Ok(values.into_iter().map(|p| p as f32).collect());
        }
        let probabilities = predict_queries_cpu(
            &mut self.rnn,
            state,
            queries,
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
        let label = self.v2o_label();
        let state = self
            .v2o_state
            .as_mut()
            .ok_or_else(|| py_value_error(format!("the {label} runtime has no collection yet")))?;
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
            return Err(py_value_error(format!(
                "{} history inspection requires a committed runtime",
                self.v2o_label()
            )));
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
///
/// With `blocks` the fingerprint is V3o's: its chains, with the creation
/// block of every committed row as a rebuild of those rows and tables
/// assigns it (the product's rule over every card).
#[pyfunction]
#[pyo3(signature = (revlog, limit, cards, decks, blocks=false))]
pub(crate) fn v2o_history_fingerprint(
    py: Python<'_>,
    revlog: &[u8],
    limit: u64,
    cards: &[u8],
    decks: &[u8],
    blocks: bool,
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
        let blocks = if blocks {
            Some(
                crate::v2o::state::snapshot_blocks_in_order(
                    rows.iter(),
                    &cards,
                    BlockPopulation::AllCards,
                )
                .map_err(py_value_error)?,
            )
        } else {
            None
        };
        let history = V2oHistory::of_snapshot(rows.iter(), &cards, &decks, blocks.as_ref())
            .map_err(py_value_error)?;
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
    let weights = rnn.v1_weights_handle();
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
            V2oHistory::of_snapshot(rows[..replayed].iter(), cards, decks, None).expect("chain");
        for (ordinal, row) in rows.iter().enumerate().skip(replayed) {
            let outcome = state.append(row, ordinal, None).expect("append");
            history
                .advance(row, outcome.placement(), outcome.block())
                .expect("advance");
        }
        history
    }

    #[test]
    fn replayed_and_online_histories_have_one_fingerprint() {
        let (rows, cards, decks) = fabricated();
        let checked = V2oHistory::of_snapshot(rows.iter(), &cards, &decks, None).expect("chain");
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
            V2oHistory::of_snapshot(rows.iter(), cards, decks, None).expect("chain")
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

    // ---- V3o: the chains cover creation blocks ----

    const T0: i64 = 1_700_000_000_000;
    const MINUTE: i64 = 60_000;

    fn card(id: i64) -> CardRow {
        CardRow {
            id,
            note: id - 10,
            deck: T0 - 1_000,
        }
    }

    fn one_deck() -> Vec<DeckRow> {
        vec![DeckRow {
            id: T0 - 1_000,
            preset: T0 - 2_000,
            parent: 0,
        }]
    }

    fn review(id: i64, cid: i64, kind: i64) -> RawRevlogRow {
        RawRevlogRow {
            id,
            cid,
            ease: 3,
            time: 4_000,
            kind,
            factor: 2_500,
        }
    }

    /// What a rebuild of the snapshot stores, as the history check computes it.
    fn v3o_snapshot(rows: &[RawRevlogRow], cards: &[CardRow], decks: &[DeckRow]) -> V2oHistory {
        let blocks = crate::v2o::state::snapshot_blocks_in_order(
            rows.iter(),
            cards,
            BlockPopulation::AllCards,
        )
        .expect("blocks");
        V2oHistory::of_snapshot(rows.iter(), cards, decks, Some(&blocks)).expect("chain")
    }

    /// A rebuild of `rows[..replayed]`, then the rest online.
    fn v3o_online(
        rows: &[RawRevlogRow],
        cards: &[CardRow],
        decks: &[DeckRow],
        replayed: usize,
    ) -> (V2oHistory, V2oState) {
        let (mut state, _) = V2oState::from_snapshot_with_blocks(
            &rows[..replayed],
            cards,
            decks,
            0,
            IdentityTable::seeded(5489),
            Some(BlockPopulation::AllCards),
        )
        .expect("replay");
        let mut history =
            V2oHistory::of_snapshot(rows[..replayed].iter(), cards, decks, state.blocks.as_ref())
                .expect("chain");
        for (ordinal, row) in rows.iter().enumerate().skip(replayed) {
            let outcome = state.append(row, ordinal, None).expect("append");
            history
                .advance(row, outcome.placement(), outcome.block())
                .expect("advance");
        }
        (history, state)
    }

    /// 60 cards made 30 seconds apart (pieces of 25), all before the first
    /// review; reviews of 45 of them in a scrambled order, with later learn
    /// starts, unrated rows and cram rows among them.
    fn v3o_fabricated() -> (Vec<RawRevlogRow>, Vec<CardRow>, Vec<DeckRow>) {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = |n: u64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % n
        };
        let cards: Vec<CardRow> = (0..60).map(|i| card(T0 + i * 30_000)).collect();
        let mut rows = Vec::new();
        let mut id = T0 + 86_400_000;
        for _ in 0..600 {
            id += 1 + next(50_000) as i64;
            let cid = cards[next(45) as usize].id;
            rows.push(RawRevlogRow {
                id,
                cid,
                ease: next(5) as i64,
                time: next(20_000) as i64,
                kind: next(4) as i64,
                factor: if next(4) == 0 { 0 } else { 2_500 },
            });
        }
        (rows, cards, one_deck())
    }

    #[test]
    fn v3o_replayed_and_online_histories_have_one_fingerprint() {
        let (rows, cards, decks) = v3o_fabricated();
        let checked = v3o_snapshot(&rows, &cards, &decks);
        assert!(checked.blocks);
        assert_ne!(checked.catalog_digest, [0; 32]);
        for replayed in [0, 1, rows.len() / 3, rows.len() - 1, rows.len()] {
            let (history, state) = v3o_online(&rows, &cards, &decks, replayed);
            assert_eq!(history, checked, "{replayed} rows replayed");
            // More than one card shares a block, and more than one block is used.
            let assigned = &state.blocks.as_ref().expect("blocks").assigned;
            let keys: std::collections::BTreeSet<i64> = assigned.values().copied().collect();
            assert!(keys.len() > 1 && keys.len() < assigned.len());
        }
    }

    #[test]
    fn v3o_chains_are_not_v2o_chains() {
        let (rows, cards, decks) = v3o_fabricated();
        let v3o = v3o_snapshot(&rows, &cards, &decks);
        let v2o = V2oHistory::of_snapshot(rows.iter(), &cards, &decks, None).expect("chain");
        assert_eq!(
            (v3o.count, v3o.last_review_id),
            (v2o.count, v2o.last_review_id)
        );
        assert_ne!(v3o.digest, v2o.digest);
        assert_ne!(v3o.catalog_digest, v2o.catalog_digest);
    }

    /// B6: the check follows the grouping of the cards with committed rows,
    /// and nothing else about the blocks.
    #[test]
    fn the_v3o_catalog_chain_follows_the_grouping_of_reviewed_cards() {
        // A, then U five minutes later, then B seven minutes after U: one
        // sitting. Without U the gap from A to B is twelve minutes, over the
        // first-gap limit of ten, so A and B part. W is hours away.
        let (a, u, b, w) = (T0, T0 + 5 * MINUTE, T0 + 12 * MINUTE, T0 + 600 * MINUTE);
        let all = vec![card(a), card(u), card(b), card(w)];
        let later = T0 + 86_400_000;
        let rows = vec![
            review(later, a, 0),
            review(later + 1_000, b, 0),
            review(later + 2_000, a, 1),
        ];
        let decks = one_deck();
        let base = v3o_snapshot(&rows, &all, &decks);
        let without = |gone: i64| {
            let cards: Vec<CardRow> = all.iter().copied().filter(|c| c.id != gone).collect();
            v3o_snapshot(&rows, &cards, &decks)
        };
        // Deleting the unreviewed card between them regroups A and B.
        assert_eq!(without(u).digest, base.digest);
        assert_ne!(without(u).catalog_digest, base.catalog_digest);
        // Deleting an unreviewed card elsewhere changes nothing.
        assert_eq!(without(w), base);
        // An unreviewed card added inside the sitting changes nothing either.
        let mut grown = all.clone();
        grown.push(card(T0 + 2 * MINUTE));
        assert_eq!(v3o_snapshot(&rows, &grown, &decks), base);
        // The state that processed the rows before U went away still holds
        // the old grouping: the check of the new snapshot fails for it.
        let (history, _) = v3o_online(&rows, &all, &decks, 1);
        assert_eq!(history, base);
        assert_ne!(history, without(u));
    }

    /// A rebuild names a block after the first card that online processing
    /// committed in it, also when the rebuild retains that card's rows only
    /// from a later learn start.
    #[test]
    fn a_rebuild_names_blocks_as_online_processing_does() {
        let (a, b) = (T0, T0 + MINUTE);
        let cards = vec![card(a), card(b)];
        let decks = one_deck();
        let later = T0 + 86_400_000;
        // A learns and is reviewed, B learns, then A starts learning again:
        // the replay keeps A's rows from its last learn start, after B's.
        let rows = vec![
            review(later, a, 0),
            review(later + 1_000, a, 1),
            review(later + 2_000, b, 0),
            review(later + 3_000, a, 0),
            review(later + 4_000, b, 1),
        ];
        let checked = v3o_snapshot(&rows, &cards, &decks);
        for replayed in 0..=rows.len() {
            let (history, state) = v3o_online(&rows, &cards, &decks, replayed);
            let blocks = state.blocks.as_ref().expect("blocks");
            assert_eq!(
                (blocks.key(a), blocks.key(b)),
                (Some(a), Some(a)),
                "{replayed} rows replayed"
            );
            assert_eq!(history, checked, "{replayed} rows replayed");
        }
    }
}
