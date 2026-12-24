//! Rust-owned candidate index and state machine for compact live prediction.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

use pyo3::prelude::*;

use super::gpu_process_scan::synchronize_gpu_process_state_with_state;
use super::runtime::{predict_review_inputs_cpu, predict_review_inputs_gpu};
use super::{py_value_error, NativeRnn};
use crate::gpu::py_gpu_error;
use crate::state::{ExactReviewContext, FeatureState, MaybeId, ReviewInput};
use crate::weights::ModelVersion;

mod v2o;

/// Borrow model-owned feature state without copying history into the index.
#[derive(Clone, Copy, Default)]
pub(crate) struct LiveModelFeatures<'a> {
    pub(crate) v2o: Option<&'a super::v2o_runtime::V2oRuntimeState>,
}

impl LiveModelFeatures<'_> {
    fn validate_phase(self, model: ModelVersion, phase: Option<i64>) -> PyResult<()> {
        if model.reads_raw_collection()
            && self
                .v2o
                .is_some_and(|state| Some(state.features.rollover_phase_ms()) != phase)
        {
            return Err(py_value_error(format!(
                "{} Live rollover phase differs from committed runtime phase",
                model.label()
            )));
        }
        Ok(())
    }
}

// Optimized 20k-slot measurements put the merge/full-sort crossover at about
// 95% updated membership (see the ignored benchmark at the end of this file).
const PARTIAL_REFRESH_REBUILD_NUMERATOR: usize = 19;
const PARTIAL_REFRESH_REBUILD_DENOMINATOR: usize = 20;
/// Old slots a partial merge compares one by one before it gallops (D25). A
/// dense refresh places almost every entry within this many slots, where the
/// element-by-element merge makes the fewest comparisons.
const LINEAR_MERGE_PROBES: usize = 8;
const UNDO_SLOT_UNRECORDED: u8 = 0;
const UNDO_SLOT_REFRESH_DELTA: u8 = 1;
const UNDO_SLOT_FULL_DELTA: u8 = 2;
const ROLLOVER_PHASE_PERIOD_MS: i64 = 86_400_000;

/// Model-specific exact target time for one live prediction operation.
///
/// V1's learned contract is expressed in floating-point seconds. V2o's and
/// V3o's is expressed in integer milliseconds; `seconds` is only a
/// derived compatibility/diagnostic view for the generic candidate surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LiveTargetTimestamp {
    seconds: f64,
    milliseconds: Option<i64>,
}

impl LiveTargetTimestamp {
    pub(crate) fn from_api(
        model_version: ModelVersion,
        seconds: Option<f64>,
        milliseconds: Option<i64>,
        initial: bool,
    ) -> PyResult<Self> {
        let seconds_field = if initial {
            "initial_target_timestamp_seconds"
        } else {
            "target_timestamp_seconds"
        };
        let milliseconds_field = if initial {
            "initial_target_timestamp_ms"
        } else {
            "target_timestamp_ms"
        };
        match model_version {
            ModelVersion::V1 => {
                if milliseconds.is_some() {
                    return Err(py_value_error(format!(
                        "V1 live prediction accepts {seconds_field}, not {milliseconds_field}"
                    )));
                }
                let seconds = seconds.ok_or_else(|| {
                    py_value_error(format!("V1 live prediction requires {seconds_field}"))
                })?;
                Ok(Self {
                    seconds,
                    milliseconds: None,
                })
            }
            ModelVersion::V2o | ModelVersion::V3o => {
                let model = model_version.label();
                if seconds.is_some() {
                    return Err(py_value_error(format!(
                        "{model} live prediction accepts {milliseconds_field}, not {seconds_field}"
                    )));
                }
                let milliseconds = milliseconds.ok_or_else(|| {
                    py_value_error(format!(
                        "{model} live prediction requires {milliseconds_field}"
                    ))
                })?;
                Ok(Self {
                    seconds: milliseconds as f64 / 1_000.0,
                    milliseconds: Some(milliseconds),
                })
            }
        }
    }

    fn milliseconds(self) -> i64 {
        self.milliseconds
            .expect("validated exact Live target has integer milliseconds")
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LiveOrder {
    RetrievabilityAscending,
    RetrievabilityDescending,
    RelativeOverdueness,
    Random,
}

impl LiveOrder {
    pub(crate) fn parse(value: &str) -> PyResult<Self> {
        match value {
            "retrievability_ascending" => Ok(Self::RetrievabilityAscending),
            "retrievability_descending" => Ok(Self::RetrievabilityDescending),
            "relative_overdueness" => Ok(Self::RelativeOverdueness),
            "random" => Ok(Self::Random),
            _ => Err(py_value_error(format!(
                "order must be 'retrievability_ascending', \
                 'retrievability_descending', 'relative_overdueness', or 'random'; \
                 got {value:?}"
            ))),
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::RetrievabilityAscending => "retrievability_ascending",
            Self::RetrievabilityDescending => "retrievability_descending",
            Self::RelativeOverdueness => "relative_overdueness",
            Self::Random => "random",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LivePredictionMode {
    Oracle,
    Fast,
    Gpu,
}

impl LivePredictionMode {
    pub(crate) fn parse(value: &str) -> PyResult<Self> {
        match value {
            "oracle" => Ok(Self::Oracle),
            "fast" => Ok(Self::Fast),
            "gpu" => Ok(Self::Gpu),
            _ => Err(py_value_error(format!(
                "mode must be 'oracle', 'fast', or 'gpu'; got {value:?}"
            ))),
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Oracle => "oracle",
            Self::Fast => "fast",
            Self::Gpu => "gpu",
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct LiveCandidateSeedNative {
    pub(crate) row: ReviewInput,
    pub(crate) target_retrievability: f64,
    pub(crate) intraday_target_retrievability: f64,
    pub(crate) tie_breaker: u64,
    pub(crate) random_key: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CandidateStatus {
    Active,
    Excluded,
    PendingRefresh,
    ExcludedPendingRefresh,
    Removed,
}

impl CandidateStatus {
    fn is_included(self) -> bool {
        matches!(self, Self::Active | Self::PendingRefresh)
    }

    fn is_excluded(self) -> bool {
        matches!(self, Self::Excluded | Self::ExcludedPendingRefresh)
    }

    fn prediction_is_usable(self) -> bool {
        matches!(self, Self::Active | Self::Excluded)
    }

    fn excluded(self) -> Self {
        match self {
            Self::Active => Self::Excluded,
            Self::PendingRefresh => Self::ExcludedPendingRefresh,
            other => other,
        }
    }

    fn included(self) -> Self {
        match self {
            Self::Excluded => Self::Active,
            Self::ExcludedPendingRefresh => Self::PendingRefresh,
            other => other,
        }
    }

    fn refreshed(self) -> Self {
        match self {
            Self::PendingRefresh => Self::Active,
            Self::ExcludedPendingRefresh => Self::Excluded,
            other => other,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Excluded => "excluded",
            Self::PendingRefresh => "pending_refresh",
            Self::ExcludedPendingRefresh => "excluded_pending_refresh",
            Self::Removed => "removed",
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct LiveCandidate {
    pub(crate) review_id: i64,
    pub(crate) card_id: i64,
    pub(crate) note_id: MaybeId,
    pub(crate) deck_id: MaybeId,
    pub(crate) preset_id: MaybeId,
    pub(crate) has_prior_review: bool,
    pub(crate) new_elapsed_days: f64,
    pub(crate) new_elapsed_seconds: f64,
    pub(crate) last_review_timestamp_seconds: Option<f64>,
    pub(crate) last_review_day_offset: Option<f64>,
    pub(crate) query_timestamp_seconds: f64,
    pub(crate) query_day_offset: f64,
    pub(crate) queried_elapsed_days: f64,
    pub(crate) queried_elapsed_seconds: f64,
}

/// Exact context for V2o and V3o Live candidates.
///
/// This lives in a session-level optional parallel vector instead of inside
/// `LiveCandidate`. V1 ranking consequently keeps its established compact
/// candidate stride and does not pay a cache or allocation cost for fields it
/// never reads.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct LiveExactCandidateContext {
    // Identity-only seeds do not supply a historical review identifier. Do not
    // expose the compatibility carrier's zero as an invented ID.
    review_id_known: bool,
    last_review_finish_ms: Option<i64>,
    query_timestamp_ms: i64,
    query_rollover_phase_ms: i64,
}

impl LiveCandidate {
    fn from_seed(
        seed: &LiveCandidateSeedNative,
        target_timestamp: LiveTargetTimestamp,
        target_day_offset: f64,
        model_version: ModelVersion,
        target_rollover_phase_ms: Option<i64>,
        features: LiveModelFeatures<'_>,
    ) -> PyResult<(Self, Option<LiveExactCandidateContext>)> {
        let (
            elapsed_days,
            elapsed_seconds,
            has_prior_review,
            last_review_timestamp_seconds,
            last_review_day_offset,
            exact,
        ) = match model_version {
            ModelVersion::V2o | ModelVersion::V3o => {
                return v2o::candidate_from_seed(
                    seed,
                    target_timestamp,
                    target_rollover_phase_ms,
                    features.v2o,
                    model_version.label(),
                );
            }
            ModelVersion::V1 => {
                if seed.row.exact.is_some() {
                    return Err(py_value_error(format!(
                        "V1 live candidate {} must not provide exact timestamp context",
                        seed.row.card_id
                    )));
                }
                let elapsed_days = seed.row.elapsed_days;
                let elapsed_seconds = seed.row.elapsed_seconds;
                if !elapsed_days.is_finite() || !elapsed_seconds.is_finite() {
                    return Err(py_value_error(format!(
                        "candidate {} elapsed values must be finite",
                        seed.row.card_id
                    )));
                }
                let day_is_new = elapsed_days == -1.0;
                let seconds_is_new = elapsed_seconds == -1.0;
                if day_is_new != seconds_is_new {
                    return Err(py_value_error(format!(
                        "candidate {} must use the new-card sentinel for both elapsed_days and \
                         elapsed_seconds",
                        seed.row.card_id
                    )));
                }
                if !day_is_new && (elapsed_days < 0.0 || elapsed_seconds < 0.0) {
                    return Err(py_value_error(format!(
                        "candidate {} elapsed values must be non-negative or exactly -1",
                        seed.row.card_id
                    )));
                }
                let (last_timestamp, last_day) = if day_is_new {
                    (None, None)
                } else {
                    let timestamp_anchor = target_timestamp.seconds - elapsed_seconds;
                    let day_anchor = target_day_offset - elapsed_days;
                    if !timestamp_anchor.is_finite() || !day_anchor.is_finite() {
                        return Err(py_value_error(format!(
                            "candidate {} cannot derive finite last-review anchors from the initial target",
                            seed.row.card_id
                        )));
                    }
                    (Some(timestamp_anchor), Some(day_anchor))
                };
                (
                    elapsed_days,
                    elapsed_seconds,
                    !day_is_new,
                    last_timestamp,
                    last_day,
                    None,
                )
            }
        };
        Ok((
            Self {
                review_id: seed.row.review_id,
                card_id: seed.row.card_id,
                note_id: seed.row.note_id,
                deck_id: seed.row.deck_id,
                preset_id: seed.row.preset_id,
                has_prior_review,
                new_elapsed_days: elapsed_days,
                new_elapsed_seconds: elapsed_seconds,
                last_review_timestamp_seconds,
                last_review_day_offset,
                query_timestamp_seconds: target_timestamp.seconds,
                query_day_offset: target_day_offset,
                queried_elapsed_days: elapsed_days,
                queried_elapsed_seconds: elapsed_seconds,
            },
            exact,
        ))
    }

    fn prediction_input(
        &self,
        exact: Option<&LiveExactCandidateContext>,
        target_timestamp: LiveTargetTimestamp,
        target_day_offset: f64,
        target_rollover_phase_ms: Option<i64>,
    ) -> PyResult<ReviewInput> {
        match exact {
            Some(exact) => self.prediction_input_exact(
                exact,
                target_timestamp.milliseconds(),
                target_day_offset,
                target_rollover_phase_ms,
            ),
            None => Ok(self.prediction_input_v1(target_timestamp.seconds, target_day_offset)),
        }
    }

    /// Preserve the established allocation-free V1 hot-path body. In
    /// particular, V1 refresh does not enter exact-millisecond validation or
    /// construct any exact context.
    fn prediction_input_v1(
        &self,
        target_timestamp_seconds: f64,
        target_day_offset: f64,
    ) -> ReviewInput {
        let (elapsed_days, elapsed_seconds) = if self.has_prior_review {
            (
                target_day_offset
                    - self
                        .last_review_day_offset
                        .expect("reviewed candidate has a day anchor"),
                target_timestamp_seconds
                    - self
                        .last_review_timestamp_seconds
                        .expect("reviewed candidate has a timestamp anchor"),
            )
        } else {
            (self.new_elapsed_days, self.new_elapsed_seconds)
        };
        self.review_input(target_day_offset, elapsed_days, elapsed_seconds, None)
    }

    fn prediction_input_exact(
        &self,
        exact: &LiveExactCandidateContext,
        target_timestamp_ms: i64,
        target_day_offset: f64,
        target_rollover_phase_ms: Option<i64>,
    ) -> PyResult<ReviewInput> {
        let (elapsed_days, elapsed_seconds) = if self.has_prior_review {
            let elapsed_ms = (i128::from(target_timestamp_ms)
                - i128::from(
                    exact
                        .last_review_finish_ms
                        .expect("reviewed exact-clock candidate"),
                ))
            .max(0) as f64;
            (
                (target_day_offset
                    - self
                        .last_review_day_offset
                        .expect("reviewed candidate has a day anchor"))
                .max(0.0),
                elapsed_ms / 1_000.0,
            )
        } else {
            (self.new_elapsed_days, self.new_elapsed_seconds)
        };
        Ok(self.review_input(
            target_day_offset,
            elapsed_days,
            elapsed_seconds,
            Some(ExactReviewContext {
                review_start_ms: target_timestamp_ms,
                review_finish_ms: None,
                rollover_phase_ms: target_rollover_phase_ms.ok_or_else(|| {
                    py_value_error("this model's live refresh requires rollover_phase_ms")
                })?,
            }),
        ))
    }

    fn initial_prediction_input(&self, exact: Option<&LiveExactCandidateContext>) -> ReviewInput {
        self.review_input(
            self.query_day_offset,
            self.queried_elapsed_days,
            self.queried_elapsed_seconds,
            exact.map(|exact| ExactReviewContext {
                review_start_ms: exact.query_timestamp_ms,
                review_finish_ms: None,
                rollover_phase_ms: exact.query_rollover_phase_ms,
            }),
        )
    }

    fn review_input(
        &self,
        target_day_offset: f64,
        elapsed_days: f64,
        elapsed_seconds: f64,
        exact: Option<ExactReviewContext>,
    ) -> ReviewInput {
        ReviewInput {
            review_id: self.review_id,
            card_id: self.card_id,
            note_id: self.note_id,
            deck_id: self.deck_id,
            preset_id: self.preset_id,
            day_offset: target_day_offset,
            elapsed_days,
            elapsed_seconds,
            rating: None,
            duration: None,
            state: None,
            exact,
        }
    }

    fn answer_timestamp_seconds(&self, target_timestamp_seconds: f64, elapsed_seconds: f64) -> f64 {
        if self.has_prior_review {
            self.last_review_timestamp_seconds
                .expect("reviewed candidate has a timestamp anchor")
                + elapsed_seconds
        } else {
            target_timestamp_seconds
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct LiveCandidateValue {
    candidate: LiveCandidate,
    exact: Option<LiveExactCandidateContext>,
    prediction: f64,
    normal_target: f64,
    intraday_target: f64,
    tie_breaker: u64,
    random_key: u64,
    status: CandidateStatus,
    eligible: bool,
    /// Prediction epoch of `prediction`; zero when it was never current.
    epoch: u64,
}

#[derive(Clone, Copy, Debug)]
struct LiveRefreshUndoValue {
    query_timestamp_seconds: f64,
    query_day_offset: f64,
    queried_elapsed_days: f64,
    queried_elapsed_seconds: f64,
    exact_query: Option<(i64, i64)>,
    prediction: f64,
    status: CandidateStatus,
    eligible: bool,
    epoch: u64,
}

#[derive(Debug)]
pub(crate) struct LiveIndexUndoFrame {
    pub(crate) session_token: u64,
    previous_generation: u64,
    previous_prediction_epoch: u64,
    previous_retention_extra: f64,
    previous_target_timestamp: LiveTargetTimestamp,
    previous_target_day_offset: f64,
    previous_target_rollover_phase_ms: Option<i64>,
    candidate_deltas: Vec<(usize, Option<LiveCandidateValue>)>,
    refresh_deltas: Vec<(usize, LiveRefreshUndoValue)>,
    recorded_slots: Vec<u8>,
    pre_reconciliation_state: Option<Box<LiveReconciliationUndoState>>,
}

/// Logical live-session state retained across a full-universe reconciliation.
///
/// Runtime configuration, profiling, diagnostics, and reusable scratch buffers
/// deliberately remain on the active session. Undo only needs the candidate
/// slot space and its rank/query state; retaining every scratch allocation in
/// each undo frame would multiply memory by the configured undo depth.
#[derive(Debug)]
struct LiveReconciliationUndoState {
    candidates: Vec<LiveCandidate>,
    exact_contexts: Option<Vec<LiveExactCandidateContext>>,
    slot_by_card_id: HashMap<i64, usize>,
    predictions: Vec<f64>,
    normal_targets: Vec<f64>,
    intraday_targets: Vec<f64>,
    tie_breakers: Vec<u64>,
    random_keys: Vec<u64>,
    statuses: Vec<CandidateStatus>,
    eligibilities: Vec<bool>,
    ordered_slots: Vec<usize>,
    slot_epochs: Vec<u64>,
    prediction_epoch: u64,
    retention_extra: f64,
    target_timestamp: LiveTargetTimestamp,
    target_day_offset: f64,
    target_rollover_phase_ms: Option<i64>,
}

impl LiveReconciliationUndoState {
    fn candidate_count(&self) -> usize {
        self.candidates.len()
    }

    fn tracked_capacity_bytes(&self) -> usize {
        tracked_candidate_capacity_bytes(
            &self.candidates,
            self.exact_contexts.as_ref(),
            &self.slot_by_card_id,
            &self.predictions,
            &self.normal_targets,
            &self.intraday_targets,
            &self.tie_breakers,
            &self.random_keys,
            &self.statuses,
            &self.eligibilities,
            &self.ordered_slots,
            &self.slot_epochs,
        )
    }
}

impl LiveIndexUndoFrame {
    fn capture(state: &LivePredictionSessionState, answered_slot: usize) -> Self {
        // The normal answer/refresh path needs one full delta for the answered
        // card and compact deltas for refreshed cards. Leave room for a few
        // uncommon include/remove/upsert mutations without reserving thousands
        // of full candidate snapshots on every answer.
        let mut candidate_deltas = Vec::with_capacity(4);
        candidate_deltas.push((answered_slot, Some(state.value(answered_slot))));
        let mut recorded_slots = vec![UNDO_SLOT_UNRECORDED; state.candidates.len()];
        recorded_slots[answered_slot] = UNDO_SLOT_FULL_DELTA;
        Self {
            session_token: state.token,
            previous_generation: state.generation,
            previous_prediction_epoch: state.prediction_epoch,
            previous_retention_extra: state.retention_extra,
            previous_target_timestamp: state.target_timestamp,
            previous_target_day_offset: state.target_day_offset,
            previous_target_rollover_phase_ms: state.target_rollover_phase_ms,
            candidate_deltas,
            refresh_deltas: Vec::with_capacity(state.refresh_limit.min(state.candidates.len())),
            recorded_slots,
            pre_reconciliation_state: None,
        }
    }

    pub(crate) fn record_slot(&mut self, state: &LivePredictionSessionState, slot: usize) {
        if self.pre_reconciliation_state.is_some() {
            return;
        }
        self.ensure_recorded_slot(slot);
        match self.recorded_slots[slot] {
            UNDO_SLOT_UNRECORDED => {
                self.candidate_deltas.push((slot, Some(state.value(slot))));
                self.recorded_slots[slot] = UNDO_SLOT_FULL_DELTA;
            }
            UNDO_SLOT_REFRESH_DELTA => {
                let refresh_value = self
                    .refresh_deltas
                    .iter()
                    .find_map(|(recorded_slot, value)| (*recorded_slot == slot).then_some(*value))
                    .expect("refresh-recorded live slot has a refresh delta");
                let mut value = state.value(slot);
                refresh_value.restore_full_value(&mut value);
                self.candidate_deltas.push((slot, Some(value)));
                self.recorded_slots[slot] = UNDO_SLOT_FULL_DELTA;
            }
            _ => {}
        }
    }

    pub(crate) fn record_refresh_slot(&mut self, state: &LivePredictionSessionState, slot: usize) {
        if self.pre_reconciliation_state.is_some() {
            return;
        }
        self.ensure_recorded_slot(slot);
        if self.recorded_slots[slot] == UNDO_SLOT_UNRECORDED {
            self.refresh_deltas
                .push((slot, state.refresh_undo_value(slot)));
            self.recorded_slots[slot] = UNDO_SLOT_REFRESH_DELTA;
        }
    }

    /// Position to which `discard_refresh_records_since` can return.
    fn refresh_record_mark(&self) -> usize {
        self.refresh_deltas.len()
    }

    /// Forget the refresh records of a call that failed and was rolled back.
    ///
    /// A refresh or selection call only adds refresh deltas for slots that
    /// were unrecorded, so every delta after `mark` belongs to that call.
    fn discard_refresh_records_since(&mut self, mark: usize) {
        for (slot, _) in self.refresh_deltas.drain(mark..) {
            self.recorded_slots[slot] = UNDO_SLOT_UNRECORDED;
        }
    }

    pub(crate) fn record_new_slot(&mut self, slot: usize) {
        if self.pre_reconciliation_state.is_some() {
            return;
        }
        self.ensure_recorded_slot(slot);
        if self.recorded_slots[slot] == UNDO_SLOT_UNRECORDED {
            self.candidate_deltas.push((slot, None));
            self.recorded_slots[slot] = UNDO_SLOT_FULL_DELTA;
        }
    }

    fn ensure_recorded_slot(&mut self, slot: usize) {
        if slot >= self.recorded_slots.len() {
            self.recorded_slots.resize(slot + 1, UNDO_SLOT_UNRECORDED);
        }
    }

    pub(crate) fn record_reconciliation_state(&mut self, state: LivePredictionSessionState) {
        // The first complete replacement after an answer is the only boundary
        // that matters to that answer's undo. Later mutations and replacements
        // are discarded when this snapshot is restored, so recording their
        // slot deltas would both waste memory and refer to the wrong slot space.
        if self.pre_reconciliation_state.is_none() {
            self.pre_reconciliation_state = Some(Box::new(state.into_reconciliation_undo_state()));
        }
    }

    pub(crate) fn reconciliation_snapshot_candidate_count(&self) -> usize {
        self.pre_reconciliation_state
            .as_deref()
            .map_or(0, LiveReconciliationUndoState::candidate_count)
    }

    pub(crate) fn has_reconciliation_snapshot(&self) -> bool {
        self.pre_reconciliation_state.is_some()
    }

    pub(crate) fn reconciliation_snapshot_tracked_capacity_bytes(&self) -> usize {
        self.pre_reconciliation_state
            .as_deref()
            .map_or(0, LiveReconciliationUndoState::tracked_capacity_bytes)
    }
}

impl LiveRefreshUndoValue {
    fn restore_full_value(self, value: &mut LiveCandidateValue) {
        value.candidate.query_timestamp_seconds = self.query_timestamp_seconds;
        value.candidate.query_day_offset = self.query_day_offset;
        value.candidate.queried_elapsed_days = self.queried_elapsed_days;
        value.candidate.queried_elapsed_seconds = self.queried_elapsed_seconds;
        if let Some((query_timestamp_ms, query_rollover_phase_ms)) = self.exact_query {
            let exact = value
                .exact
                .as_mut()
                .expect("exact-clock refresh delta restores an exact-clock candidate");
            exact.query_timestamp_ms = query_timestamp_ms;
            exact.query_rollover_phase_ms = query_rollover_phase_ms;
        }
        value.prediction = self.prediction;
        value.status = self.status;
        value.eligible = self.eligible;
        value.epoch = self.epoch;
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LiveRefreshProfile {
    pub(crate) card_id_parse_ns: u128,
    pub(crate) seed_parse_ns: u128,
    pub(crate) scope_validation_ns: u128,
    /// Native reconciliation wall time from boundary parsing through final selection.
    pub(crate) native_total_ns: u128,
    pub(crate) membership_selection_ns: u128,
    pub(crate) input_construction_ns: u128,
    pub(crate) prediction_ns: u128,
    pub(crate) application_ns: u128,
    pub(crate) ordering_ns: u128,
    /// Replacement swap plus optional first reconciliation undo snapshot.
    pub(crate) commit_snapshot_ns: u128,
    pub(crate) final_selection_ns: u128,
    /// Re-predicting picks whose values were not current, and choosing again.
    pub(crate) verification_ns: u128,
    pub(crate) python_result_ns: u128,
    pub(crate) refreshed_count: u64,
    /// Cards re-predicted after the refresh so every pick rests on a current value.
    pub(crate) verified_count: u64,
    pub(crate) verification_rounds: u64,
    pub(crate) selected_count: u64,
    pub(crate) partial_merge_count: u64,
    pub(crate) full_rebuild_count: u64,
}

impl LiveRefreshProfile {
    fn add_assign(&mut self, other: Self) {
        self.card_id_parse_ns += other.card_id_parse_ns;
        self.seed_parse_ns += other.seed_parse_ns;
        self.scope_validation_ns += other.scope_validation_ns;
        self.native_total_ns += other.native_total_ns;
        self.membership_selection_ns += other.membership_selection_ns;
        self.input_construction_ns += other.input_construction_ns;
        self.prediction_ns += other.prediction_ns;
        self.application_ns += other.application_ns;
        self.ordering_ns += other.ordering_ns;
        self.commit_snapshot_ns += other.commit_snapshot_ns;
        self.final_selection_ns += other.final_selection_ns;
        self.verification_ns += other.verification_ns;
        self.python_result_ns += other.python_result_ns;
        self.refreshed_count += other.refreshed_count;
        self.verified_count += other.verified_count;
        self.verification_rounds += other.verification_rounds;
        self.selected_count += other.selected_count;
        self.partial_merge_count += other.partial_merge_count;
        self.full_rebuild_count += other.full_rebuild_count;
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct LiveSessionProfile {
    pub(crate) enabled: bool,
    pub(crate) refresh_calls: u64,
    pub(crate) failed_refresh_calls: u64,
    pub(crate) cumulative: LiveRefreshProfile,
    pub(crate) last: LiveRefreshProfile,
    pub(crate) reconcile_calls: u64,
    pub(crate) failed_reconcile_calls: u64,
    pub(crate) reconcile_cumulative: LiveRefreshProfile,
    pub(crate) reconcile_last: LiveRefreshProfile,
    pub(crate) failed_reconcile_cumulative: LiveRefreshProfile,
    pub(crate) failed_reconcile_last: LiveRefreshProfile,
    /// `current_selection` and `mixed_selection` calls that re-predicted picks.
    pub(crate) selection_verification_calls: u64,
    pub(crate) failed_selection_verification_calls: u64,
    pub(crate) selection_verified_count: u64,
    pub(crate) selection_verification_rounds: u64,
}

#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
struct RankKey {
    class: u8,
    order_key: u64,
}

#[derive(Clone, Copy, Debug)]
struct RankEntry {
    key: RankKey,
    slot: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct LiveSelectionValue {
    pub(crate) card_id: i64,
    pub(crate) retrievability: f64,
    pub(crate) target_retrievability: f64,
    pub(crate) randomly_selected: bool,
}

#[derive(Debug)]
pub(crate) struct LiveRefreshOutput {
    pub(crate) generation: u64,
    pub(crate) refreshed_count: usize,
    /// Extra predictions made so that every pick rests on a current value.
    pub(crate) verified_count: usize,
    pub(crate) eligible_count: usize,
    pub(crate) active_count: usize,
    pub(crate) selected: Vec<LiveSelectionValue>,
    pub(crate) next_retention_extra: Option<f64>,
}

#[derive(Clone, Debug)]
pub(crate) struct LiveCandidateSnapshot {
    pub(crate) card_id: i64,
    pub(crate) review_id: Option<i64>,
    pub(crate) note_id: MaybeId,
    pub(crate) deck_id: MaybeId,
    pub(crate) preset_id: MaybeId,
    pub(crate) retrievability: f64,
    pub(crate) target_retrievability: f64,
    pub(crate) intraday_target_retrievability: f64,
    pub(crate) applicable_target_retrievability: f64,
    pub(crate) tie_breaker: u64,
    pub(crate) random_key: u64,
    pub(crate) status: CandidateStatus,
    pub(crate) eligible: bool,
    pub(crate) has_prior_review: bool,
    pub(crate) last_review_timestamp_seconds: Option<f64>,
    pub(crate) last_review_finish_ms: Option<i64>,
    pub(crate) last_review_day_offset: Option<f64>,
    pub(crate) query_timestamp_seconds: f64,
    pub(crate) query_timestamp_ms: Option<i64>,
    pub(crate) query_day_offset: f64,
    pub(crate) elapsed_seconds: f64,
    pub(crate) elapsed_days: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct LivePredictionSessionState {
    pub(crate) token: u64,
    model_version: ModelVersion,
    candidates: Vec<LiveCandidate>,
    exact_contexts: Option<Vec<LiveExactCandidateContext>>,
    slot_by_card_id: HashMap<i64, usize>,
    predictions: Vec<f64>,
    normal_targets: Vec<f64>,
    intraday_targets: Vec<f64>,
    tie_breakers: Vec<u64>,
    random_keys: Vec<u64>,
    statuses: Vec<CandidateStatus>,
    eligibilities: Vec<bool>,
    ordered_slots: Vec<usize>,
    transport_slots: Vec<usize>,
    generation: u64,
    /// A prediction is current when its slot epoch equals this value. An
    /// answer, or a refresh at a different target, moves to a new epoch.
    prediction_epoch: u64,
    /// Last epoch issued. Never moves back, so undo cannot reissue an epoch.
    epoch_counter: u64,
    slot_epochs: Vec<u64>,
    retention_extra: f64,
    target_timestamp: LiveTargetTimestamp,
    target_day_offset: f64,
    target_rollover_phase_ms: Option<i64>,
    order: LiveOrder,
    mode: LivePredictionMode,
    batch_size: usize,
    refresh_limit: usize,
    num_threads: Option<usize>,
    selected_scratch: Vec<usize>,
    updated_entry_scratch: Vec<RankEntry>,
    merge_scratch: Vec<usize>,
    input_scratch: Vec<ReviewInput>,
    commit_slots_scratch: Vec<usize>,
    update_marks: Vec<u64>,
    update_mark_generation: u64,
    last_membership_slots: Vec<usize>,
    last_transport_slots: Vec<usize>,
    verification_slots_scratch: Vec<usize>,
    /// Pre-call values of every slot a refresh or selection call predicted,
    /// so a failed verification round can return the session unchanged.
    call_journal: Vec<(usize, LiveRefreshUndoValue)>,
    pub(crate) profile: LiveSessionProfile,
}

impl LivePredictionSessionState {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_unranked(
        token: u64,
        seeds: &[LiveCandidateSeedNative],
        model_version: ModelVersion,
        target_timestamp: LiveTargetTimestamp,
        target_day_offset: f64,
        target_rollover_phase_ms: Option<i64>,
        order: LiveOrder,
        mode: LivePredictionMode,
        batch_size: usize,
        refresh_limit: usize,
        num_threads: Option<usize>,
        profiling: bool,
        features: LiveModelFeatures<'_>,
    ) -> PyResult<Self> {
        features.validate_phase(model_version, target_rollover_phase_ms)?;
        let mut state = Self::new_empty(
            token,
            seeds.len(),
            model_version,
            target_timestamp,
            target_day_offset,
            target_rollover_phase_ms,
            order,
            mode,
            batch_size,
            refresh_limit,
            num_threads,
            profiling,
        )?;
        for seed in seeds {
            state.push_seed(seed, target_timestamp, target_day_offset, features)?;
        }
        Ok(state)
    }

    #[allow(clippy::too_many_arguments)]
    fn new_empty(
        token: u64,
        candidate_capacity: usize,
        model_version: ModelVersion,
        target_timestamp: LiveTargetTimestamp,
        target_day_offset: f64,
        target_rollover_phase_ms: Option<i64>,
        order: LiveOrder,
        mode: LivePredictionMode,
        batch_size: usize,
        refresh_limit: usize,
        num_threads: Option<usize>,
        profiling: bool,
    ) -> PyResult<Self> {
        validate_target_time(target_timestamp, target_day_offset)?;
        validate_model_target(
            model_version,
            target_timestamp,
            target_day_offset,
            target_rollover_phase_ms,
            true,
        )?;
        if batch_size == 0 {
            return Err(py_value_error("batch_size must be at least 1"));
        }
        if refresh_limit == 0 {
            return Err(py_value_error("refresh_limit must be at least 1"));
        }

        let refresh_capacity = refresh_limit.min(candidate_capacity);
        Ok(Self {
            token,
            model_version,
            candidates: Vec::with_capacity(candidate_capacity),
            exact_contexts: (model_version != ModelVersion::V1)
                .then(|| Vec::with_capacity(candidate_capacity)),
            slot_by_card_id: HashMap::with_capacity(candidate_capacity),
            predictions: Vec::with_capacity(candidate_capacity),
            normal_targets: Vec::with_capacity(candidate_capacity),
            intraday_targets: Vec::with_capacity(candidate_capacity),
            tie_breakers: Vec::with_capacity(candidate_capacity),
            random_keys: Vec::with_capacity(candidate_capacity),
            statuses: Vec::with_capacity(candidate_capacity),
            eligibilities: Vec::with_capacity(candidate_capacity),
            ordered_slots: Vec::with_capacity(candidate_capacity),
            transport_slots: Vec::with_capacity(refresh_capacity),
            generation: 1,
            prediction_epoch: 1,
            epoch_counter: 1,
            slot_epochs: Vec::with_capacity(candidate_capacity),
            retention_extra: 0.0,
            target_timestamp,
            target_day_offset,
            target_rollover_phase_ms,
            order,
            mode,
            batch_size,
            refresh_limit,
            num_threads,
            selected_scratch: Vec::with_capacity(refresh_capacity),
            updated_entry_scratch: Vec::with_capacity(refresh_capacity),
            merge_scratch: Vec::with_capacity(candidate_capacity),
            input_scratch: Vec::with_capacity(refresh_capacity),
            commit_slots_scratch: Vec::with_capacity(refresh_capacity),
            update_marks: Vec::with_capacity(candidate_capacity),
            update_mark_generation: 0,
            last_membership_slots: Vec::with_capacity(refresh_capacity),
            last_transport_slots: Vec::with_capacity(refresh_capacity),
            verification_slots_scratch: Vec::new(),
            call_journal: Vec::with_capacity(refresh_capacity),
            profile: LiveSessionProfile {
                enabled: profiling,
                ..LiveSessionProfile::default()
            },
        })
    }

    fn into_reconciliation_undo_state(self) -> LiveReconciliationUndoState {
        LiveReconciliationUndoState {
            candidates: self.candidates,
            exact_contexts: self.exact_contexts,
            slot_by_card_id: self.slot_by_card_id,
            predictions: self.predictions,
            normal_targets: self.normal_targets,
            intraday_targets: self.intraday_targets,
            tie_breakers: self.tie_breakers,
            random_keys: self.random_keys,
            statuses: self.statuses,
            eligibilities: self.eligibilities,
            ordered_slots: self.ordered_slots,
            slot_epochs: self.slot_epochs,
            prediction_epoch: self.prediction_epoch,
            retention_extra: self.retention_extra,
            target_timestamp: self.target_timestamp,
            target_day_offset: self.target_day_offset,
            target_rollover_phase_ms: self.target_rollover_phase_ms,
        }
    }

    /// The restored universe keeps its epochs; `epoch_counter` stays where it
    /// is, so no epoch issued after the snapshot can be reissued.
    fn restore_reconciliation_undo_state(&mut self, previous: LiveReconciliationUndoState) {
        self.candidates = previous.candidates;
        self.exact_contexts = previous.exact_contexts;
        self.slot_by_card_id = previous.slot_by_card_id;
        self.predictions = previous.predictions;
        self.normal_targets = previous.normal_targets;
        self.intraday_targets = previous.intraday_targets;
        self.tie_breakers = previous.tie_breakers;
        self.random_keys = previous.random_keys;
        self.statuses = previous.statuses;
        self.eligibilities = previous.eligibilities;
        self.ordered_slots = previous.ordered_slots;
        self.slot_epochs = previous.slot_epochs;
        self.prediction_epoch = previous.prediction_epoch;
        self.retention_extra = previous.retention_extra;
        self.target_timestamp = previous.target_timestamp;
        self.target_day_offset = previous.target_day_offset;
        self.target_rollover_phase_ms = previous.target_rollover_phase_ms;

        // Keep the active session's reusable allocations, but discard every
        // slot-indexed scratch value from the replaced universe.
        let candidate_count = self.candidates.len();
        let refresh_capacity = self.refresh_limit.min(candidate_count);
        self.verification_slots_scratch.clear();
        self.call_journal.clear();
        self.transport_slots.clear();
        self.transport_slots.reserve(refresh_capacity);
        self.selected_scratch.clear();
        self.selected_scratch.reserve(refresh_capacity);
        self.updated_entry_scratch.clear();
        self.updated_entry_scratch.reserve(refresh_capacity);
        self.merge_scratch.clear();
        self.merge_scratch.reserve(candidate_count);
        self.input_scratch.clear();
        self.input_scratch.reserve(refresh_capacity);
        self.commit_slots_scratch.clear();
        self.commit_slots_scratch.reserve(refresh_capacity);
        self.update_marks.clear();
        self.update_marks.resize(candidate_count, 0);
        self.update_mark_generation = 0;
        self.last_membership_slots.clear();
        self.last_membership_slots.reserve(refresh_capacity);
        self.last_transport_slots.clear();
        self.last_transport_slots.reserve(refresh_capacity);
    }

    fn push_seed(
        &mut self,
        seed: &LiveCandidateSeedNative,
        target_timestamp: LiveTargetTimestamp,
        target_day_offset: f64,
        features: LiveModelFeatures<'_>,
    ) -> PyResult<usize> {
        let (candidate, exact) = LiveCandidate::from_seed(
            seed,
            target_timestamp,
            target_day_offset,
            self.model_version,
            self.target_rollover_phase_ms,
            features,
        )?;
        self.push_value(LiveCandidateValue {
            candidate,
            exact,
            prediction: f64::NAN,
            normal_target: seed.target_retrievability,
            intraday_target: seed.intraday_target_retrievability,
            tie_breaker: seed.tie_breaker,
            random_key: seed.random_key,
            status: CandidateStatus::PendingRefresh,
            eligible: false,
            epoch: 0,
        })
    }

    fn push_reused_candidate(
        &mut self,
        source: &Self,
        source_slot: usize,
        target_timestamp: LiveTargetTimestamp,
        target_day_offset: f64,
        target_rollover_phase_ms: Option<i64>,
    ) -> PyResult<usize> {
        let mut value = source.value(source_slot);
        let input = value.candidate.prediction_input(
            value.exact.as_ref(),
            target_timestamp,
            target_day_offset,
            target_rollover_phase_ms,
        )?;
        if let Some(error) = live_prediction_input_error(&input) {
            return Err(error);
        }
        value.candidate.query_timestamp_seconds = target_timestamp.seconds;
        value.candidate.query_day_offset = target_day_offset;
        value.candidate.queried_elapsed_days = input.elapsed_days;
        value.candidate.queried_elapsed_seconds = input.elapsed_seconds;
        if let (Some(value_exact), Some(input_exact)) = (value.exact.as_mut(), input.exact) {
            value_exact.query_timestamp_ms = input_exact.review_start_ms;
            value_exact.query_rollover_phase_ms = input_exact.rollover_phase_ms;
        }
        value.prediction = f64::NAN;
        value.status = CandidateStatus::PendingRefresh;
        value.eligible = false;
        value.epoch = 0;
        self.push_value(value)
    }

    fn push_value(&mut self, value: LiveCandidateValue) -> PyResult<usize> {
        let slot = self.candidates.len();
        match self.slot_by_card_id.entry(value.candidate.card_id) {
            std::collections::hash_map::Entry::Occupied(_) => {
                return Err(py_value_error(format!(
                    "duplicate live candidate card_id={}",
                    value.candidate.card_id
                )));
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(slot);
            }
        }
        self.candidates.push(value.candidate);
        match (&mut self.exact_contexts, value.exact) {
            (Some(contexts), Some(exact)) => contexts.push(exact),
            (None, None) => {}
            _ => unreachable!("live candidate context matches session model version"),
        }
        self.predictions.push(value.prediction);
        self.normal_targets.push(value.normal_target);
        self.intraday_targets.push(value.intraday_target);
        self.tie_breakers.push(value.tie_breaker);
        self.random_keys.push(value.random_key);
        self.statuses.push(value.status);
        self.eligibilities.push(value.eligible);
        self.slot_epochs.push(value.epoch);
        self.update_marks.push(0);
        Ok(slot)
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    pub(crate) fn candidate_count(&self) -> usize {
        self.candidates.len()
    }

    pub(crate) fn tracked_candidate_capacity_bytes(&self) -> usize {
        tracked_candidate_capacity_bytes(
            &self.candidates,
            self.exact_contexts.as_ref(),
            &self.slot_by_card_id,
            &self.predictions,
            &self.normal_targets,
            &self.intraday_targets,
            &self.tie_breakers,
            &self.random_keys,
            &self.statuses,
            &self.eligibilities,
            &self.ordered_slots,
            &self.slot_epochs,
        )
    }

    pub(crate) fn advance_generation(&mut self) -> u64 {
        self.generation = self.generation.wrapping_add(1);
        self.generation
    }

    /// Make every stored prediction out of date: a later one is current.
    fn advance_prediction_epoch(&mut self) {
        self.epoch_counter += 1;
        self.prediction_epoch = self.epoch_counter;
    }

    /// Give a freshly built replacement universe an epoch never issued before.
    fn continue_epochs_from(&mut self, previous: &Self) {
        self.epoch_counter = previous.epoch_counter;
        self.advance_prediction_epoch();
    }

    fn target_differs(
        &self,
        target_timestamp: LiveTargetTimestamp,
        target_day_offset: f64,
        target_rollover_phase_ms: Option<i64>,
    ) -> bool {
        self.target_timestamp.seconds.to_bits() != target_timestamp.seconds.to_bits()
            || self.target_timestamp.milliseconds != target_timestamp.milliseconds
            || self.target_day_offset.to_bits() != target_day_offset.to_bits()
            || self.target_rollover_phase_ms != target_rollover_phase_ms
    }

    pub(crate) fn order(&self) -> LiveOrder {
        self.order
    }

    pub(crate) fn mode(&self) -> LivePredictionMode {
        self.mode
    }

    pub(crate) fn set_mode(&mut self, mode: LivePredictionMode) -> PyResult<u64> {
        self.mode = mode;
        Ok(self.advance_generation())
    }

    /// Switch prediction executors as part of one transactional GPU fallback.
    ///
    /// The enclosing refresh/reconciliation is the caller-visible mutation and
    /// advances generation only after its prediction and index commit succeed.
    /// A failed CPU retry restores the previous mode through this same helper,
    /// so neither half of the internal recovery attempt may advance generation.
    pub(crate) fn set_mode_for_fallback(&mut self, mode: LivePredictionMode) -> PyResult<()> {
        self.mode = mode;
        Ok(())
    }

    pub(crate) fn batch_size(&self) -> usize {
        self.batch_size
    }

    pub(crate) fn refresh_limit(&self) -> usize {
        self.refresh_limit
    }

    pub(crate) fn num_threads(&self) -> Option<usize> {
        self.num_threads
    }

    pub(crate) fn retention_extra(&self) -> f64 {
        self.retention_extra
    }

    pub(crate) fn candidate_slot(&self, card_id: i64) -> PyResult<usize> {
        self.slot_by_card_id.get(&card_id).copied().ok_or_else(|| {
            py_value_error(format!("live candidate card_id={card_id} does not exist"))
        })
    }

    pub(crate) fn begin_answer_undo(&self, slot: usize) -> LiveIndexUndoFrame {
        LiveIndexUndoFrame::capture(self, slot)
    }

    pub(crate) fn apply_answer(
        &mut self,
        slot: usize,
        input: &ReviewInput,
        requeue_after_prediction: bool,
    ) {
        let answer_timestamp_seconds = match self.model_version {
            ModelVersion::V1 => self.candidates[slot]
                .answer_timestamp_seconds(self.target_timestamp.seconds, input.elapsed_seconds),
            ModelVersion::V2o | ModelVersion::V3o => {
                input
                    .exact
                    .and_then(|context| context.review_finish_ms)
                    .expect("validated exact answer has an integer finish timestamp")
                    as f64
                    / 1_000.0
            }
        };
        let candidate = &mut self.candidates[slot];
        candidate.review_id = input.review_id;
        candidate.note_id = input.note_id;
        candidate.deck_id = input.deck_id;
        candidate.preset_id = input.preset_id;
        candidate.last_review_timestamp_seconds = Some(answer_timestamp_seconds);
        candidate.last_review_day_offset = Some(input.day_offset);
        candidate.has_prior_review = true;
        if let Some(context) = input.exact {
            let exact = &mut self
                .exact_contexts
                .as_mut()
                .expect("validated exact answer belongs to an exact-clock session")[slot];

            exact.review_id_known = true;
            exact.last_review_finish_ms = context.review_finish_ms;
        }

        self.predictions[slot] = f64::NAN;
        self.eligibilities[slot] = false;
        self.slot_epochs[slot] = 0;
        if requeue_after_prediction {
            self.statuses[slot] = if self.statuses[slot].is_excluded() {
                CandidateStatus::ExcludedPendingRefresh
            } else {
                CandidateStatus::PendingRefresh
            };
        } else {
            self.statuses[slot] = CandidateStatus::Removed;
            self.slot_by_card_id.remove(&candidate.card_id);
        }
        // The answer changed the model state, so every stored prediction is
        // now older than the latest answer.
        self.advance_prediction_epoch();
        self.generation = self.generation.wrapping_add(1);
        self.update_order_after_refresh(&[slot], false);
    }

    /// Validate the compatibility timestamp reconstructed only by V1 Live.
    ///
    /// V2o and V3o deliberately do not enter this helper: their answers carry
    /// an exact clock.
    pub(crate) fn validate_v1_answer_update(
        &self,
        slot: usize,
        input: &ReviewInput,
    ) -> PyResult<()> {
        debug_assert_eq!(self.model_version, ModelVersion::V1);
        if input.exact.is_some() {
            return Err(py_value_error(
                "V1 live answer must not provide exact timestamp context",
            ));
        }
        let timestamp = self.candidates[slot]
            .answer_timestamp_seconds(self.target_timestamp.seconds, input.elapsed_seconds);
        if !timestamp.is_finite() || !input.day_offset.is_finite() {
            return Err(py_value_error(format!(
                "answer for candidate {} cannot derive finite last-review anchors",
                input.card_id
            )));
        }
        Ok(())
    }

    pub(crate) fn restore_undo(&mut self, mut frame: LiveIndexUndoFrame) -> PyResult<()> {
        if frame.session_token != self.token {
            return Err(py_value_error(
                "latest undo frame belongs to a different live prediction session",
            ));
        }
        let next_generation = self.generation.wrapping_add(1);
        if let Some(previous_state) = frame.pre_reconciliation_state.take() {
            self.restore_reconciliation_undo_state(*previous_state);
        }
        let retention_changed =
            self.retention_extra.to_bits() != frame.previous_retention_extra.to_bits();
        self.retention_extra = frame.previous_retention_extra;
        self.target_timestamp = frame.previous_target_timestamp;
        self.target_day_offset = frame.previous_target_day_offset;
        self.target_rollover_phase_ms = frame.previous_target_rollover_phase_ms;
        let mut restored_slots = std::mem::take(&mut self.commit_slots_scratch);
        restored_slots.clear();
        restored_slots.reserve(frame.candidate_deltas.len() + frame.refresh_deltas.len());
        for (slot, previous) in frame.refresh_deltas {
            if frame.recorded_slots[slot] != UNDO_SLOT_REFRESH_DELTA {
                continue;
            }
            restored_slots.push(slot);
            self.restore_refresh_value(slot, previous);
        }
        for (slot, previous) in frame.candidate_deltas {
            restored_slots.push(slot);
            match previous {
                Some(value) => self.restore_value(slot, value),
                None => {
                    if slot < self.statuses.len() {
                        let card_id = self.candidates[slot].card_id;
                        if self.slot_by_card_id.get(&card_id).copied() == Some(slot) {
                            self.slot_by_card_id.remove(&card_id);
                        }
                        self.statuses[slot] = CandidateStatus::Removed;
                        self.eligibilities[slot] = false;
                    }
                }
            }
        }
        // The model state and the target are back to before the answer, so
        // the predictions current then are current again.
        self.prediction_epoch = frame.previous_prediction_epoch;
        self.generation = next_generation.max(frame.previous_generation.wrapping_add(1));
        if retention_changed {
            self.recompute_all_eligibilities();
            self.rebuild_order();
        } else {
            // A slot's eligibility was recorded under the `retention_extra` in
            // force at that moment. That value can have changed after the
            // answer and come back, so the recorded flags are not restored as
            // they are. Every other slot already follows the current value.
            for &slot in &restored_slots {
                self.eligibilities[slot] = self.calculate_eligibility(slot);
            }
            self.update_order_after_refresh(&restored_slots, false);
        }
        restored_slots.clear();
        self.commit_slots_scratch = restored_slots;
        self.last_membership_slots.clear();
        self.last_transport_slots.clear();
        self.call_journal.clear();
        Ok(())
    }

    /// Roll back an answer which never crossed the public publication point.
    ///
    /// A user-requested undo deliberately advances the generation so cached
    /// selections become stale.  A failed result delivery is different: the
    /// answer was never published, so restore the exact prior generation after
    /// reusing the ordinary structural restoration logic.
    pub(crate) fn rollback_unpublished(&mut self, frame: LiveIndexUndoFrame) -> PyResult<()> {
        let previous_generation = frame.previous_generation;
        self.restore_undo(frame)?;
        self.generation = previous_generation;
        Ok(())
    }

    pub(crate) fn exclude_card(
        &mut self,
        card_id: i64,
        undo: Option<&mut LiveIndexUndoFrame>,
    ) -> PyResult<u64> {
        let slot = self.candidate_slot(card_id)?;
        if let Some(undo) = undo {
            undo.record_slot(self, slot);
        }
        self.statuses[slot] = self.statuses[slot].excluded();
        self.generation = self.generation.wrapping_add(1);
        Ok(self.generation)
    }

    pub(crate) fn include_card(
        &mut self,
        card_id: i64,
        undo: Option<&mut LiveIndexUndoFrame>,
    ) -> PyResult<u64> {
        let slot = self.candidate_slot(card_id)?;
        if let Some(undo) = undo {
            undo.record_slot(self, slot);
        }
        self.statuses[slot] = self.statuses[slot].included();
        self.generation = self.generation.wrapping_add(1);
        Ok(self.generation)
    }

    pub(crate) fn remove_card(
        &mut self,
        card_id: i64,
        undo: Option<&mut LiveIndexUndoFrame>,
    ) -> PyResult<u64> {
        let slot = self.candidate_slot(card_id)?;
        if let Some(undo) = undo {
            undo.record_slot(self, slot);
        }
        self.statuses[slot] = CandidateStatus::Removed;
        self.eligibilities[slot] = false;
        self.slot_by_card_id.remove(&card_id);
        self.generation = self.generation.wrapping_add(1);
        self.update_order_after_refresh(&[slot], false);
        Ok(self.generation)
    }

    pub(crate) fn upsert_candidates(
        &mut self,
        seeds: &[LiveCandidateSeedNative],
        features: LiveModelFeatures<'_>,
        mut undo: Option<&mut LiveIndexUndoFrame>,
    ) -> PyResult<u64> {
        let mut seen = HashSet::with_capacity(seeds.len());
        for seed in seeds {
            if !seen.insert(seed.row.card_id) {
                return Err(py_value_error(format!(
                    "duplicate live candidate card_id={}",
                    seed.row.card_id
                )));
            }
        }
        let target_rollover_phase_ms = self.target_rollover_phase_ms;
        let values = seeds
            .iter()
            .map(|seed| {
                candidate_value_from_seed(
                    seed,
                    self.target_timestamp,
                    self.target_day_offset,
                    self.model_version,
                    target_rollover_phase_ms,
                    self.retention_extra,
                    features,
                )
            })
            .collect::<PyResult<Vec<_>>>()?;
        for mut value in values {
            let card_id = value.candidate.card_id;
            if let Some(slot) = self.slot_by_card_id.get(&card_id).copied() {
                if let Some(undo) = undo.as_deref_mut() {
                    undo.record_slot(self, slot);
                }
                if self.statuses[slot].is_excluded() {
                    value.status = CandidateStatus::ExcludedPendingRefresh;
                }
                self.restore_value(slot, value);
            } else {
                let slot = self.candidates.len();
                if let Some(undo) = undo.as_deref_mut() {
                    undo.record_new_slot(slot);
                }
                self.slot_by_card_id.insert(card_id, slot);
                self.candidates.push(value.candidate);
                match (&mut self.exact_contexts, value.exact) {
                    (Some(contexts), Some(exact)) => contexts.push(exact),
                    (None, None) => {}
                    _ => unreachable!("live candidate context matches session model version"),
                }
                self.predictions.push(value.prediction);
                self.normal_targets.push(value.normal_target);
                self.intraday_targets.push(value.intraday_target);
                self.tie_breakers.push(value.tie_breaker);
                self.random_keys.push(value.random_key);
                self.statuses.push(value.status);
                self.eligibilities.push(value.eligible);
                self.slot_epochs.push(value.epoch);
                self.update_marks.push(0);
            }
        }
        self.target_rollover_phase_ms = target_rollover_phase_ms;
        self.generation = self.generation.wrapping_add(1);
        self.rebuild_order();
        Ok(self.generation)
    }

    pub(crate) fn set_retention_extra(
        &mut self,
        value: f64,
        _undo: Option<&mut LiveIndexUndoFrame>,
    ) -> PyResult<u64> {
        validate_retention_extra(value)?;
        self.retention_extra = value;
        self.recompute_all_eligibilities();
        self.rebuild_order();
        self.generation = self.generation.wrapping_add(1);
        Ok(self.generation)
    }

    pub(crate) fn candidate(&self, card_id: i64) -> Option<LiveCandidateSnapshot> {
        let slot = self.slot_by_card_id.get(&card_id).copied()?;
        Some(self.snapshot_slot(slot))
    }

    pub(crate) fn snapshot(&self) -> Vec<LiveCandidateSnapshot> {
        self.ordered_slots
            .iter()
            .copied()
            .filter(|&slot| self.statuses[slot] != CandidateStatus::Removed)
            .map(|slot| self.snapshot_slot(slot))
            .collect()
    }

    pub(crate) fn last_refresh_debug(&self) -> (Vec<i64>, Vec<i64>) {
        (
            self.last_membership_slots
                .iter()
                .map(|&slot| self.candidates[slot].card_id)
                .collect(),
            self.last_transport_slots
                .iter()
                .map(|&slot| self.candidates[slot].card_id)
                .collect(),
        )
    }

    pub(crate) fn record_python_result_ns(&mut self, value: u128) {
        if !self.profile.enabled {
            return;
        }
        self.profile.last.python_result_ns += value;
        self.profile.cumulative.python_result_ns += value;
    }

    pub(crate) fn record_reconcile_python_result_ns(&mut self, value: u128) {
        if !self.profile.enabled {
            return;
        }
        self.profile.reconcile_last.python_result_ns += value;
        self.profile.reconcile_cumulative.python_result_ns += value;
    }

    pub(crate) fn record_reconcile_boundary_ns(
        &mut self,
        card_id_parse_ns: u128,
        seed_parse_ns: u128,
        scope_validation_ns: u128,
        native_total_ns: u128,
    ) {
        if !self.profile.enabled {
            return;
        }
        self.profile.reconcile_last.card_id_parse_ns += card_id_parse_ns;
        self.profile.reconcile_last.seed_parse_ns += seed_parse_ns;
        self.profile.reconcile_last.scope_validation_ns += scope_validation_ns;
        self.profile.reconcile_last.native_total_ns += native_total_ns;
        self.profile.reconcile_cumulative.card_id_parse_ns += card_id_parse_ns;
        self.profile.reconcile_cumulative.seed_parse_ns += seed_parse_ns;
        self.profile.reconcile_cumulative.scope_validation_ns += scope_validation_ns;
        self.profile.reconcile_cumulative.native_total_ns += native_total_ns;
    }

    pub(crate) fn record_failed_reconcile(&mut self, profile: LiveRefreshProfile) {
        self.profile.failed_reconcile_calls += 1;
        if !self.profile.enabled {
            return;
        }
        self.profile.failed_reconcile_last = profile;
        self.profile.failed_reconcile_cumulative.add_assign(profile);
    }

    fn value(&self, slot: usize) -> LiveCandidateValue {
        LiveCandidateValue {
            candidate: self.candidates[slot].clone(),
            exact: self.exact_contexts.as_ref().map(|contexts| contexts[slot]),
            prediction: self.predictions[slot],
            normal_target: self.normal_targets[slot],
            intraday_target: self.intraday_targets[slot],
            tie_breaker: self.tie_breakers[slot],
            random_key: self.random_keys[slot],
            status: self.statuses[slot],
            eligible: self.eligibilities[slot],
            epoch: self.slot_epochs[slot],
        }
    }

    fn refresh_undo_value(&self, slot: usize) -> LiveRefreshUndoValue {
        let candidate = &self.candidates[slot];
        LiveRefreshUndoValue {
            query_timestamp_seconds: candidate.query_timestamp_seconds,
            query_day_offset: candidate.query_day_offset,
            queried_elapsed_days: candidate.queried_elapsed_days,
            queried_elapsed_seconds: candidate.queried_elapsed_seconds,
            exact_query: self.exact_contexts.as_ref().map(|contexts| {
                let context = contexts[slot];
                (context.query_timestamp_ms, context.query_rollover_phase_ms)
            }),
            prediction: self.predictions[slot],
            status: self.statuses[slot],
            eligible: self.eligibilities[slot],
            epoch: self.slot_epochs[slot],
        }
    }

    fn restore_refresh_value(&mut self, slot: usize, value: LiveRefreshUndoValue) {
        let candidate = &mut self.candidates[slot];
        candidate.query_timestamp_seconds = value.query_timestamp_seconds;
        candidate.query_day_offset = value.query_day_offset;
        candidate.queried_elapsed_days = value.queried_elapsed_days;
        candidate.queried_elapsed_seconds = value.queried_elapsed_seconds;
        if let Some((query_timestamp_ms, query_rollover_phase_ms)) = value.exact_query {
            let context = &mut self
                .exact_contexts
                .as_mut()
                .expect("exact-clock refresh delta restores an exact-clock session")[slot];
            context.query_timestamp_ms = query_timestamp_ms;
            context.query_rollover_phase_ms = query_rollover_phase_ms;
        }
        self.predictions[slot] = value.prediction;
        self.statuses[slot] = value.status;
        self.eligibilities[slot] = value.eligible;
        self.slot_epochs[slot] = value.epoch;
    }

    fn restore_value(&mut self, slot: usize, value: LiveCandidateValue) {
        if let Some(current) = self.candidates.get(slot) {
            self.slot_by_card_id.remove(&current.card_id);
        }
        if value.status != CandidateStatus::Removed {
            self.slot_by_card_id.insert(value.candidate.card_id, slot);
        }
        self.candidates[slot] = value.candidate;
        match (&mut self.exact_contexts, value.exact) {
            (Some(contexts), Some(exact)) => contexts[slot] = exact,
            (None, None) => {}
            _ => unreachable!("live candidate context matches session model version"),
        }
        self.predictions[slot] = value.prediction;
        self.normal_targets[slot] = value.normal_target;
        self.intraday_targets[slot] = value.intraday_target;
        self.tie_breakers[slot] = value.tie_breaker;
        self.random_keys[slot] = value.random_key;
        self.statuses[slot] = value.status;
        self.eligibilities[slot] = value.eligible;
        self.slot_epochs[slot] = value.epoch;
    }

    fn snapshot_slot(&self, slot: usize) -> LiveCandidateSnapshot {
        let candidate = &self.candidates[slot];
        let exact = self.exact_contexts.as_ref().map(|contexts| contexts[slot]);
        LiveCandidateSnapshot {
            card_id: candidate.card_id,
            review_id: exact
                .map_or(true, |context| context.review_id_known)
                .then_some(candidate.review_id),
            note_id: candidate.note_id,
            deck_id: candidate.deck_id,
            preset_id: candidate.preset_id,
            retrievability: self.predictions[slot],
            target_retrievability: self.normal_targets[slot],
            intraday_target_retrievability: self.intraday_targets[slot],
            applicable_target_retrievability: self.applicable_target(slot),
            tie_breaker: self.tie_breakers[slot],
            random_key: self.random_keys[slot],
            status: self.statuses[slot],
            eligible: self.eligibilities[slot],
            has_prior_review: candidate.has_prior_review,
            last_review_timestamp_seconds: candidate.last_review_timestamp_seconds,
            last_review_finish_ms: exact.and_then(|context| context.last_review_finish_ms),
            last_review_day_offset: candidate.last_review_day_offset,
            query_timestamp_seconds: candidate.query_timestamp_seconds,
            query_timestamp_ms: exact.map(|context| context.query_timestamp_ms),
            query_day_offset: candidate.query_day_offset,
            elapsed_seconds: candidate.queried_elapsed_seconds,
            elapsed_days: candidate.queried_elapsed_days,
        }
    }

    fn select_refresh_membership(&mut self, excluded_card_ids: &[i64]) {
        if excluded_card_ids.is_empty() {
            self.select_refresh_membership_unexcluded();
            return;
        }

        self.selected_scratch.clear();
        self.advance_update_mark();
        let excluded_slots = excluded_card_ids
            .iter()
            .filter_map(|card_id| self.slot_by_card_id.get(card_id).copied())
            .collect::<HashSet<_>>();
        for slot in 0..self.candidates.len() {
            if self.selected_scratch.len() >= self.refresh_limit {
                break;
            }
            if self.statuses[slot] == CandidateStatus::PendingRefresh
                && !excluded_slots.contains(&slot)
            {
                self.selected_scratch.push(slot);
                self.update_marks[slot] = self.update_mark_generation;
            }
        }
        for &slot in &self.ordered_slots {
            if self.selected_scratch.len() >= self.refresh_limit {
                break;
            }
            if !self.statuses[slot].is_included()
                || excluded_slots.contains(&slot)
                || self.update_marks[slot] == self.update_mark_generation
            {
                continue;
            }
            self.selected_scratch.push(slot);
            self.update_marks[slot] = self.update_mark_generation;
        }
        self.transport_slots.clear();
        self.transport_slots.extend(
            (0..self.candidates.len())
                .filter(|&slot| self.update_marks[slot] == self.update_mark_generation),
        );
    }

    fn select_refresh_membership_unexcluded(&mut self) {
        self.selected_scratch.clear();
        self.advance_update_mark();
        for slot in 0..self.candidates.len() {
            if self.selected_scratch.len() >= self.refresh_limit {
                break;
            }
            if self.statuses[slot] == CandidateStatus::PendingRefresh {
                self.selected_scratch.push(slot);
                self.update_marks[slot] = self.update_mark_generation;
            }
        }
        for &slot in &self.ordered_slots {
            if self.selected_scratch.len() >= self.refresh_limit {
                break;
            }
            if !self.statuses[slot].is_included()
                || self.update_marks[slot] == self.update_mark_generation
            {
                continue;
            }
            self.selected_scratch.push(slot);
            self.update_marks[slot] = self.update_mark_generation;
        }
        self.transport_slots.clear();
        self.transport_slots.extend(
            (0..self.candidates.len())
                .filter(|&slot| self.update_marks[slot] == self.update_mark_generation),
        );
    }

    fn commit_refresh_debug(&mut self) {
        std::mem::swap(&mut self.selected_scratch, &mut self.last_membership_slots);
        std::mem::swap(&mut self.transport_slots, &mut self.last_transport_slots);
    }

    fn advance_update_mark(&mut self) {
        self.update_mark_generation = self.update_mark_generation.wrapping_add(1);
        if self.update_mark_generation == 0 {
            self.update_marks.fill(0);
            self.update_mark_generation = 1;
        }
    }

    fn recompute_all_eligibilities(&mut self) {
        for slot in 0..self.candidates.len() {
            self.eligibilities[slot] = self.calculate_eligibility(slot);
        }
    }

    fn calculate_eligibility(&self, slot: usize) -> bool {
        let prediction = self.predictions[slot];
        let target = self.applicable_target(slot);
        self.statuses[slot].prediction_is_usable()
            && prediction.is_finite()
            && target.is_finite()
            && prediction < (target + self.retention_extra).clamp(0.0, 1.0)
    }

    fn applicable_target(&self, slot: usize) -> f64 {
        let elapsed_days = self.candidates[slot].queried_elapsed_days;
        if (0.0..1.0).contains(&elapsed_days) {
            self.intraday_targets[slot]
        } else {
            self.normal_targets[slot]
        }
    }

    fn rebuild_order(&mut self) {
        let mut ordered = std::mem::take(&mut self.ordered_slots);
        ordered.clear();
        ordered.extend(
            self.statuses
                .iter()
                .enumerate()
                .filter_map(|(slot, status)| (*status != CandidateStatus::Removed).then_some(slot)),
        );
        let order = self.order;
        let predictions = &self.predictions;
        let eligibilities = &self.eligibilities;
        let normal_targets = &self.normal_targets;
        let intraday_targets = &self.intraday_targets;
        let tie_breakers = &self.tie_breakers;
        let random_keys = &self.random_keys;
        let candidates = &self.candidates;
        ordered.sort_unstable_by(|&left, &right| {
            compare_slots(
                left,
                right,
                order,
                predictions,
                eligibilities,
                normal_targets,
                intraday_targets,
                tie_breakers,
                random_keys,
                candidates,
            )
        });
        self.ordered_slots = ordered;
    }

    fn update_order_after_refresh(&mut self, updated_slots: &[usize], force_rebuild: bool) -> bool {
        if force_rebuild
            || self.ordered_slots.is_empty()
            || updated_slots.len() * PARTIAL_REFRESH_REBUILD_DENOMINATOR
                >= self.ordered_slots.len() * PARTIAL_REFRESH_REBUILD_NUMERATOR
        {
            self.rebuild_order();
            return true;
        }

        self.merge_updated_order(updated_slots);
        false
    }

    fn merge_updated_order(&mut self, updated_slots: &[usize]) {
        self.advance_update_mark();
        for &slot in updated_slots {
            self.update_marks[slot] = self.update_mark_generation;
        }

        let mut remaining = std::mem::take(&mut self.merge_scratch);
        remaining.clear();
        remaining.extend(
            self.ordered_slots
                .iter()
                .copied()
                .filter(|&slot| self.update_marks[slot] != self.update_mark_generation),
        );
        let order = self.order;
        let predictions = &self.predictions;
        let eligibilities = &self.eligibilities;
        let normal_targets = &self.normal_targets;
        let intraday_targets = &self.intraday_targets;
        let tie_breakers = &self.tie_breakers;
        let random_keys = &self.random_keys;
        let candidates = &self.candidates;
        let mut updated = std::mem::take(&mut self.updated_entry_scratch);
        updated.clear();
        updated.extend(
            updated_slots
                .iter()
                .copied()
                .filter(|&slot| self.statuses[slot] != CandidateStatus::Removed)
                .map(|slot| RankEntry {
                    key: rank_key(
                        slot,
                        order,
                        predictions,
                        eligibilities,
                        normal_targets,
                        intraday_targets,
                        random_keys,
                        candidates,
                    ),
                    slot,
                }),
        );
        updated.sort_unstable_by(|left, right| {
            left.key
                .cmp(&right.key)
                .then_with(|| tie_breakers[left.slot].cmp(&tie_breakers[right.slot]))
                .then_with(|| {
                    candidates[left.slot]
                        .card_id
                        .cmp(&candidates[right.slot].card_id)
                })
        });

        let mut merged = std::mem::take(&mut self.ordered_slots);
        merged.clear();
        // Element-by-element merge, as a dense refresh needs (its entries sit
        // a slot or so apart). `remaining` keeps the full order's strict total
        // ranking, so the old slots placed before an updated entry form a
        // prefix of what is left: once LINEAR_MERGE_PROBES old slots in a row
        // precede the entry, gallop to that prefix's end. An answer or undo
        // then costs O(log n) comparisons wherever its card ranks. The result
        // is the element-by-element merge's either way. The loop calls the
        // comparison directly so that it inlines there; only the rarer gallop
        // goes through a closure.
        let (mut old_index, mut updated_index) = (0, 0);
        let mut old_run = 0;
        while old_index < remaining.len() && updated_index < updated.len() {
            let old_slot = remaining[old_index];
            let entry = &updated[updated_index];
            let comparison = compare_slot_to_rank_entry(
                old_slot,
                entry,
                order,
                predictions,
                eligibilities,
                normal_targets,
                intraday_targets,
                tie_breakers,
                random_keys,
                candidates,
            );
            if comparison != Ordering::Greater {
                merged.push(old_slot);
                old_index += 1;
                old_run += 1;
                if old_run == LINEAR_MERGE_PROBES {
                    old_run = 0;
                    let split = gallop_prefix_end(&remaining, old_index, |old_slot| {
                        compare_slot_to_rank_entry(
                            old_slot,
                            entry,
                            order,
                            predictions,
                            eligibilities,
                            normal_targets,
                            intraday_targets,
                            tie_breakers,
                            random_keys,
                            candidates,
                        ) != Ordering::Greater
                    });
                    merged.extend_from_slice(&remaining[old_index..split]);
                    old_index = split;
                    if split < remaining.len() {
                        // remaining[split] ranks after the entry.
                        merged.push(entry.slot);
                        updated_index += 1;
                    }
                }
            } else {
                merged.push(entry.slot);
                updated_index += 1;
                old_run = 0;
            }
        }
        merged.extend_from_slice(&remaining[old_index..]);
        merged.extend(updated[updated_index..].iter().map(|entry| entry.slot));
        self.ordered_slots = merged;
        remaining.clear();
        updated.clear();
        self.merge_scratch = remaining;
        self.updated_entry_scratch = updated;
    }

    #[cfg(test)]
    fn final_selection(
        &self,
        select_limit: usize,
        excluded_card_ids: &HashSet<i64>,
    ) -> (usize, usize, Vec<LiveSelectionValue>, Option<f64>) {
        self.final_selection_by(select_limit, |_, card_id| {
            excluded_card_ids.contains(&card_id)
        })
    }

    #[cfg(test)]
    fn final_selection_small_exclusion(
        &self,
        select_limit: usize,
        excluded_card_ids: &[i64],
    ) -> (usize, usize, Vec<LiveSelectionValue>, Option<f64>) {
        self.final_selection_by(select_limit, |_, card_id| {
            excluded_card_ids.contains(&card_id)
        })
    }

    fn final_selection_marked_exclusion(
        &mut self,
        select_limit: usize,
        excluded_card_ids: &[i64],
    ) -> (usize, usize, Vec<LiveSelectionValue>, Option<f64>) {
        self.advance_update_mark();
        let mark = self.update_mark_generation;
        for card_id in excluded_card_ids {
            if let Some(&slot) = self.slot_by_card_id.get(card_id) {
                self.update_marks[slot] = mark;
            }
        }
        let update_marks = &self.update_marks;
        self.final_selection_by(select_limit, |slot, _| update_marks[slot] == mark)
    }

    fn final_selection_no_exclusion(
        &self,
        select_limit: usize,
    ) -> (usize, usize, Vec<LiveSelectionValue>, Option<f64>) {
        self.final_selection_by(select_limit, |_, _| false)
    }

    pub(crate) fn initial_output(&self, select_limit: usize) -> LiveRefreshOutput {
        let (eligible_count, active_count, selected, next_retention_extra) =
            self.final_selection_no_exclusion(select_limit);
        LiveRefreshOutput {
            generation: self.generation,
            refreshed_count: self.candidates.len(),
            verified_count: 0,
            eligible_count,
            active_count,
            selected,
            next_retention_extra,
        }
    }

    /// Picks from the stored ranking as it stands, without predicting.
    /// `current_selection_live` is the public read: it makes the picks current.
    pub(crate) fn current_selection_output(
        &mut self,
        select_limit: usize,
        excluded_card_ids: &[i64],
    ) -> LiveRefreshOutput {
        let (eligible_count, active_count, selected, next_retention_extra) =
            if excluded_card_ids.is_empty() {
                self.final_selection_no_exclusion(select_limit)
            } else {
                self.final_selection_marked_exclusion(select_limit, excluded_card_ids)
            };
        LiveRefreshOutput {
            generation: self.generation,
            refreshed_count: 0,
            verified_count: 0,
            eligible_count,
            active_count,
            selected,
            next_retention_extra,
        }
    }

    /// Stateless exploration keyed by session seed and review position. Reading
    /// a look-ahead buffer again (including after undo) does not consume RNG state.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mixed_selection_output(
        &mut self,
        select_limit: usize,
        excluded_card_ids: &[i64],
        priority_card_ids: &[i64],
        probability: f64,
        seed: u64,
        selection_index: u64,
    ) -> PyResult<LiveRefreshOutput> {
        if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
            return Err(py_value_error(
                "random_card_probability must be between 0 and 1",
            ));
        }
        let mut output = self.current_selection_output(select_limit, excluded_card_ids);
        if probability == 0.0 || select_limit == 0 {
            return Ok(output);
        }
        let excluded: HashSet<i64> = excluded_card_ids.iter().copied().collect();
        let available = |slot: usize| {
            self.statuses[slot].is_included()
                && self.statuses[slot].prediction_is_usable()
                && self.predictions[slot].is_finite()
                && !excluded.contains(&self.candidates[slot].card_id)
        };
        let mut priority: Vec<usize> = priority_card_ids
            .iter()
            .filter_map(|id| self.slot_by_card_id.get(id).copied())
            .filter(|&slot| available(slot) && self.eligibilities[slot])
            .collect();
        priority.sort_unstable_by(|&a, &b| {
            self.predictions[a]
                .total_cmp(&self.predictions[b])
                .then(self.candidates[a].card_id.cmp(&self.candidates[b].card_id))
        });
        priority.dedup();
        let priority_set: HashSet<usize> = priority.iter().copied().collect();
        let mut normal = priority;
        normal.extend(
            self.ordered_slots
                .iter()
                .copied()
                .filter(|&slot| {
                    available(slot) && self.eligibilities[slot] && !priority_set.contains(&slot)
                })
                .take(select_limit),
        );
        let mut normal = normal.into_iter();
        // Use current operation day and committed last-review anchors, never a
        // stale prediction's elapsed-day cache. New cards are outside this pool.
        let mut pool: Vec<usize> = (0..self.candidates.len())
            .filter(|&slot| {
                available(slot)
                    && self.candidates[slot].has_prior_review
                    && self.candidates[slot]
                        .last_review_day_offset
                        .is_some_and(|last| self.target_day_offset - last >= 1.0)
            })
            .collect();
        let mut chosen = HashSet::new();
        output.selected.clear();
        for offset in 0..select_limit.min(self.candidates.len()) {
            let mut rng = SelectionRng(
                seed ^ selection_index
                    .wrapping_add(offset as u64)
                    .wrapping_mul(0xd1342543de82ef95),
            );
            let random = (rng.next() >> 11) as f64 / ((1u64 << 53) as f64) < probability;
            let (slot, randomly_selected) = if random && !pool.is_empty() {
                (pool.remove(rng.index(pool.len())), true)
            } else if let Some(slot) = normal.find(|slot| !chosen.contains(slot)) {
                if let Ok(index) = pool.binary_search(&slot) {
                    pool.remove(index);
                }
                (slot, false)
            } else {
                break;
            };
            chosen.insert(slot);
            output.selected.push(LiveSelectionValue {
                card_id: self.candidates[slot].card_id,
                retrievability: self.predictions[slot],
                target_retrievability: self.applicable_target(slot),
                randomly_selected,
            });
        }
        Ok(output)
    }

    fn final_selection_by(
        &self,
        select_limit: usize,
        mut is_excluded: impl FnMut(usize, i64) -> bool,
    ) -> (usize, usize, Vec<LiveSelectionValue>, Option<f64>) {
        let mut active_count = 0usize;
        let mut eligible_count = 0usize;
        let mut selected = Vec::with_capacity(select_limit.min(16));
        let mut next_retention_extra: Option<f64> = None;
        for &slot in &self.ordered_slots {
            let status = self.statuses[slot];
            let card_id = self.candidates[slot].card_id;
            if !status.is_included() || is_excluded(slot, card_id) {
                continue;
            }
            active_count += 1;
            if self.eligibilities[slot] {
                eligible_count += 1;
                if selected.len() < select_limit {
                    selected.push(LiveSelectionValue {
                        card_id,
                        retrievability: self.predictions[slot],
                        target_retrievability: self.applicable_target(slot),
                        randomly_selected: false,
                    });
                }
            } else if let Some(boundary) = self.next_boundary(slot) {
                next_retention_extra = Some(match next_retention_extra {
                    Some(current) => current.min(boundary),
                    None => boundary,
                });
            }
        }
        (eligible_count, active_count, selected, next_retention_extra)
    }

    fn next_boundary(&self, slot: usize) -> Option<f64> {
        if !self.statuses[slot].prediction_is_usable() {
            return None;
        }
        let prediction = self.predictions[slot];
        let target = self.applicable_target(slot);
        if !prediction.is_finite() || !target.is_finite() || prediction >= 1.0 {
            return None;
        }
        let mut required = next_up(prediction) - target;
        if required <= prediction - target {
            required = next_up(required);
        }
        while prediction >= (target + required).clamp(0.0, 1.0) {
            required = next_up(required);
        }
        (required > self.retention_extra).then_some(required)
    }

    fn prediction_is_current(&self, slot: usize) -> bool {
        self.slot_epochs[slot] == self.prediction_epoch
    }

    /// Start journaling a refresh or selection call that may predict.
    fn begin_call(&mut self, undo: Option<&LiveIndexUndoFrame>) -> LiveCallStart {
        self.call_journal.clear();
        LiveCallStart {
            retention_extra: self.retention_extra,
            target_timestamp: self.target_timestamp,
            target_day_offset: self.target_day_offset,
            target_rollover_phase_ms: self.target_rollover_phase_ms,
            prediction_epoch: self.prediction_epoch,
            undo_mark: undo.map(LiveIndexUndoFrame::refresh_record_mark),
        }
    }

    /// Record a slot's value before the current call first predicts it.
    fn journal_slot(&mut self, slot: usize) {
        let value = self.refresh_undo_value(slot);
        self.call_journal.push((slot, value));
    }

    /// Return the session to where `start` found it after a failed call.
    ///
    /// The journal holds the pre-call value of every slot the call predicted.
    /// Eligibility depends on `retention_extra`, which the call may have
    /// changed, so it is recomputed; the ranking is a total order of those
    /// values, so a rebuild reproduces the pre-call order exactly.
    /// `epoch_counter` keeps the epochs the failed call issued.
    fn roll_back_call(&mut self, start: &LiveCallStart, undo: Option<&mut LiveIndexUndoFrame>) {
        let mut journal = std::mem::take(&mut self.call_journal);
        for &(slot, value) in journal.iter().rev() {
            self.restore_refresh_value(slot, value);
        }
        journal.clear();
        self.call_journal = journal;
        self.retention_extra = start.retention_extra;
        self.target_timestamp = start.target_timestamp;
        self.target_day_offset = start.target_day_offset;
        self.target_rollover_phase_ms = start.target_rollover_phase_ms;
        self.prediction_epoch = start.prediction_epoch;
        self.recompute_all_eligibilities();
        self.rebuild_order();
        if let (Some(undo), Some(mark)) = (undo, start.undo_mark) {
            undo.discard_refresh_records_since(mark);
        }
    }

    /// Prediction rows for `slots` at the session's stored target.
    fn build_prediction_inputs(
        &self,
        slots: &[usize],
        inputs: &mut Vec<ReviewInput>,
    ) -> PyResult<()> {
        inputs.clear();
        if let Some(contexts) = self.exact_contexts.as_ref() {
            let target_timestamp_ms = self.target_timestamp.milliseconds();
            for &slot in slots {
                inputs.push(self.candidates[slot].prediction_input_exact(
                    &contexts[slot],
                    target_timestamp_ms,
                    self.target_day_offset,
                    self.target_rollover_phase_ms,
                )?);
            }
        } else {
            inputs.extend(slots.iter().map(|&slot| {
                self.candidates[slot]
                    .prediction_input_v1(self.target_timestamp.seconds, self.target_day_offset)
            }));
        }
        if let Some(error) = inputs.iter().find_map(live_prediction_input_error) {
            return Err(error);
        }
        Ok(())
    }

    /// Store predictions made at the session's stored target as current.
    fn apply_predictions(&mut self, slots: &[usize], predictions: &[f64], inputs: &[ReviewInput]) {
        let epoch = self.prediction_epoch;
        let query_timestamp_seconds = self.target_timestamp.seconds;
        let query_day_offset = self.target_day_offset;
        for ((&slot, &prediction), input) in slots.iter().zip(predictions).zip(inputs) {
            let candidate = &mut self.candidates[slot];
            candidate.query_timestamp_seconds = query_timestamp_seconds;
            candidate.query_day_offset = query_day_offset;
            candidate.queried_elapsed_days = input.elapsed_days;
            candidate.queried_elapsed_seconds = input.elapsed_seconds;
            if let Some(input_exact) = input.exact {
                let context = &mut self
                    .exact_contexts
                    .as_mut()
                    .expect("exact-clock prediction input belongs to an exact-clock session")[slot];
                context.query_timestamp_ms = input_exact.review_start_ms;
                context.query_rollover_phase_ms = input_exact.rollover_phase_ms;
            }
            self.predictions[slot] = prediction;
            self.statuses[slot] = self.statuses[slot].refreshed();
            self.slot_epochs[slot] = epoch;
        }
        for &slot in slots {
            self.eligibilities[slot] = self.calculate_eligibility(slot);
        }
    }

    /// The slots one verification round predicts; empty when every pick is
    /// current.
    ///
    /// The round takes the stale picks in pick order, then the next stale
    /// active candidates in rank order (the likeliest picks once the stale
    /// ones move), up to a limit that starts at `refresh_limit` (or the
    /// number of picks, if larger) and doubles each round (D30). Prediction
    /// costs less per row in larger batches, so a long walk takes a few large
    /// rounds rather than many small ones; a round predicts at most about
    /// twice the rows the walk needs.
    fn collect_verification_batch(
        &mut self,
        output: &LiveRefreshOutput,
        round: usize,
        excluded_card_ids: &[i64],
        excluded: &mut Option<HashSet<i64>>,
        batch: &mut Vec<usize>,
    ) {
        batch.clear();
        for selection in &output.selected {
            if let Some(&slot) = self.slot_by_card_id.get(&selection.card_id) {
                if !self.prediction_is_current(slot) {
                    batch.push(slot);
                }
            }
        }
        if batch.is_empty() {
            return;
        }
        let mut limit = self.refresh_limit.max(output.selected.len()).max(1);
        for _ in 0..round {
            limit = limit.saturating_mul(2);
        }
        if batch.len() >= limit {
            return;
        }
        self.advance_update_mark();
        let mark = self.update_mark_generation;
        for &slot in batch.iter() {
            self.update_marks[slot] = mark;
        }
        if excluded.is_none() && !excluded_card_ids.is_empty() {
            *excluded = Some(excluded_card_ids.iter().copied().collect());
        }
        let epoch = self.prediction_epoch;
        for &slot in &self.ordered_slots {
            if batch.len() >= limit {
                break;
            }
            if self.statuses[slot] != CandidateStatus::Active
                || self.slot_epochs[slot] == epoch
                || self.update_marks[slot] == mark
                || excluded
                    .as_ref()
                    .is_some_and(|set| set.contains(&self.candidates[slot].card_id))
            {
                continue;
            }
            batch.push(slot);
        }
    }
}

/// What a refresh or selection call restores if it fails part way.
struct LiveCallStart {
    retention_extra: f64,
    target_timestamp: LiveTargetTimestamp,
    target_day_offset: f64,
    target_rollover_phase_ms: Option<i64>,
    prediction_epoch: u64,
    /// Refresh records in the paired undo frame before the call.
    undo_mark: Option<usize>,
}

/// Work done to make every pick rest on a current prediction.
#[derive(Clone, Copy, Debug, Default)]
struct LiveVerification {
    rows: usize,
    rounds: usize,
    ns: u128,
}

/// Choose with `select`, then re-predict every pick whose prediction is not
/// current at the session's stored target, and choose again, until every pick
/// rests on a current prediction.
///
/// A stored prediction is current when no answer was processed and the target
/// did not change since it was made. A ranking built from older values can
/// pick a card that a current value would not rank there; re-predicting the
/// picks before returning them means a caller never receives, nor records, an
/// out-of-date value. Each round makes at least one stale pick current and no
/// prediction goes stale inside the loop, so it ends. On error the caller rolls
/// the call back through its journal.
fn select_with_current_predictions<P, S>(
    state: &mut LivePredictionSessionState,
    predict: &mut P,
    mut undo: Option<&mut LiveIndexUndoFrame>,
    excluded_card_ids: &[i64],
    mut select: S,
) -> PyResult<(LiveRefreshOutput, LiveVerification)>
where
    P: FnMut(&LivePredictionSessionState, &[ReviewInput]) -> PyResult<Vec<f64>>,
    S: FnMut(&mut LivePredictionSessionState) -> PyResult<LiveRefreshOutput>,
{
    let mut verification = LiveVerification::default();
    let mut excluded = None;
    let mut started: Option<Instant> = None;
    loop {
        let output = select(state)?;
        let mut batch = std::mem::take(&mut state.verification_slots_scratch);
        state.collect_verification_batch(
            &output,
            verification.rounds,
            excluded_card_ids,
            &mut excluded,
            &mut batch,
        );
        if batch.is_empty() {
            state.verification_slots_scratch = batch;
            if let Some(started) = started {
                verification.ns = started.elapsed().as_nanos();
            }
            return Ok((output, verification));
        }
        started.get_or_insert_with(Instant::now);
        // Same stable session order as a refresh's transport.
        batch.sort_unstable();
        let mut inputs = std::mem::take(&mut state.input_scratch);
        let predicted = state
            .build_prediction_inputs(&batch, &mut inputs)
            .and_then(|()| predict(state, &inputs))
            .and_then(|predictions| {
                if predictions.len() == batch.len() {
                    Ok(predictions)
                } else {
                    Err(py_value_error(format!(
                        "live verification returned {} predictions for {} candidates",
                        predictions.len(),
                        batch.len()
                    )))
                }
            });
        let predictions = match predicted {
            Ok(predictions) => predictions,
            Err(error) => {
                inputs.clear();
                state.input_scratch = inputs;
                batch.clear();
                state.verification_slots_scratch = batch;
                return Err(error);
            }
        };
        if let Some(undo) = undo.as_deref_mut() {
            for &slot in &batch {
                undo.record_refresh_slot(state, slot);
            }
        }
        for &slot in &batch {
            state.journal_slot(slot);
        }
        state.apply_predictions(&batch, &predictions, &inputs);
        inputs.clear();
        state.input_scratch = inputs;
        state.update_order_after_refresh(&batch, false);
        verification.rows += batch.len();
        verification.rounds += 1;
        batch.clear();
        state.verification_slots_scratch = batch;
    }
}

/// Run a read-only selection, making its picks current first.
#[allow(clippy::too_many_arguments)]
fn selection_with_current_predictions<S>(
    state: &mut LivePredictionSessionState,
    rnn: &mut NativeRnn,
    deterministic: &mut FeatureState,
    features: LiveModelFeatures<'_>,
    excluded_card_ids: &[i64],
    mut undo: Option<&mut LiveIndexUndoFrame>,
    select: S,
) -> PyResult<LiveRefreshOutput>
where
    S: FnMut(&mut LivePredictionSessionState) -> PyResult<LiveRefreshOutput>,
{
    let call_start = state.begin_call(undo.as_deref());
    // A selection fails only on invalid arguments, so on the first call or
    // never; an error after a selection succeeded is a failed verification.
    let mut select = select;
    let mut selected = false;
    let select = |state: &mut LivePredictionSessionState| {
        let output = select(state);
        selected |= output.is_ok();
        output
    };
    let mut predict = |state: &LivePredictionSessionState, inputs: &[ReviewInput]| {
        predict_live_inputs(
            state.model_version,
            state.mode,
            state.batch_size,
            state.num_threads,
            rnn,
            deterministic,
            features,
            inputs,
        )
    };
    match select_with_current_predictions(
        state,
        &mut predict,
        undo.as_deref_mut(),
        excluded_card_ids,
        select,
    ) {
        Ok((mut output, verification)) => {
            state.call_journal.clear();
            if verification.rows > 0 {
                state.generation = state.generation.wrapping_add(1);
                output.generation = state.generation;
                state.profile.selection_verification_calls += 1;
                state.profile.selection_verified_count += verification.rows as u64;
                state.profile.selection_verification_rounds += verification.rounds as u64;
            }
            output.verified_count = verification.rows;
            Ok(output)
        }
        Err(error) => {
            if !state.call_journal.is_empty() {
                state.roll_back_call(&call_start, undo);
            }
            if selected {
                state.profile.failed_selection_verification_calls += 1;
            }
            Err(error)
        }
    }
}

/// `current_selection`: the stored ranking's picks, each re-predicted at the
/// stored target first if its prediction is not current.
#[allow(clippy::too_many_arguments)]
pub(crate) fn current_selection_live(
    state: &mut LivePredictionSessionState,
    rnn: &mut NativeRnn,
    deterministic: &mut FeatureState,
    features: LiveModelFeatures<'_>,
    select_limit: usize,
    excluded_card_ids: &[i64],
    undo: Option<&mut LiveIndexUndoFrame>,
) -> PyResult<LiveRefreshOutput> {
    selection_with_current_predictions(
        state,
        rnn,
        deterministic,
        features,
        excluded_card_ids,
        undo,
        |state| Ok(state.current_selection_output(select_limit, excluded_card_ids)),
    )
}

/// `mixed_selection` with every normal and random pick current.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mixed_selection_live(
    state: &mut LivePredictionSessionState,
    rnn: &mut NativeRnn,
    deterministic: &mut FeatureState,
    features: LiveModelFeatures<'_>,
    select_limit: usize,
    excluded_card_ids: &[i64],
    priority_card_ids: &[i64],
    probability: f64,
    seed: u64,
    selection_index: u64,
    undo: Option<&mut LiveIndexUndoFrame>,
) -> PyResult<LiveRefreshOutput> {
    selection_with_current_predictions(
        state,
        rnn,
        deterministic,
        features,
        excluded_card_ids,
        undo,
        |state| {
            state.mixed_selection_output(
                select_limit,
                excluded_card_ids,
                priority_card_ids,
                probability,
                seed,
                selection_index,
            )
        },
    )
}

// SplitMix64, isolated from model RNG. Rejection keeps sampling uniform even
// when the pool size does not divide 2^64.
struct SelectionRng(u64);
impl SelectionRng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn index(&mut self, len: usize) -> usize {
        let n = len as u64;
        let threshold = n.wrapping_neg() % n;
        loop {
            let value = self.next();
            if value >= threshold {
                return (value % n) as usize;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tracked_candidate_capacity_bytes(
    candidates: &Vec<LiveCandidate>,
    exact_contexts: Option<&Vec<LiveExactCandidateContext>>,
    slot_by_card_id: &HashMap<i64, usize>,
    predictions: &Vec<f64>,
    normal_targets: &Vec<f64>,
    intraday_targets: &Vec<f64>,
    tie_breakers: &Vec<u64>,
    random_keys: &Vec<u64>,
    statuses: &Vec<CandidateStatus>,
    eligibilities: &Vec<bool>,
    ordered_slots: &Vec<usize>,
    slot_epochs: &Vec<u64>,
) -> usize {
    let vector_bytes = [
        candidates
            .capacity()
            .saturating_mul(std::mem::size_of::<LiveCandidate>()),
        exact_contexts.map_or(0, |contexts| {
            contexts
                .capacity()
                .saturating_mul(std::mem::size_of::<LiveExactCandidateContext>())
        }),
        predictions
            .capacity()
            .saturating_mul(std::mem::size_of::<f64>()),
        normal_targets
            .capacity()
            .saturating_mul(std::mem::size_of::<f64>()),
        intraday_targets
            .capacity()
            .saturating_mul(std::mem::size_of::<f64>()),
        tie_breakers
            .capacity()
            .saturating_mul(std::mem::size_of::<u64>()),
        random_keys
            .capacity()
            .saturating_mul(std::mem::size_of::<u64>()),
        statuses
            .capacity()
            .saturating_mul(std::mem::size_of::<CandidateStatus>()),
        eligibilities
            .capacity()
            .saturating_mul(std::mem::size_of::<bool>()),
        ordered_slots
            .capacity()
            .saturating_mul(std::mem::size_of::<usize>()),
        slot_epochs
            .capacity()
            .saturating_mul(std::mem::size_of::<u64>()),
    ]
    .into_iter()
    .fold(0usize, usize::saturating_add);
    let slot_map_entry_bytes = slot_by_card_id
        .capacity()
        .saturating_mul(std::mem::size_of::<(i64, usize)>());
    vector_bytes.saturating_add(slot_map_entry_bytes)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn refresh_live_session(
    state: &mut LivePredictionSessionState,
    rnn: &mut NativeRnn,
    deterministic: &mut FeatureState,
    features: LiveModelFeatures<'_>,
    target_timestamp: LiveTargetTimestamp,
    target_day_offset: f64,
    rollover_phase_ms: Option<i64>,
    select_limit: usize,
    excluded_card_ids: &[i64],
    excluded_refresh_card_ids: &[i64],
    retention_extra: f64,
    mut undo: Option<&mut LiveIndexUndoFrame>,
) -> PyResult<LiveRefreshOutput> {
    features.validate_phase(state.model_version, rollover_phase_ms)?;
    validate_target_time(target_timestamp, target_day_offset)?;
    validate_model_target(
        state.model_version,
        target_timestamp,
        target_day_offset,
        rollover_phase_ms,
        true,
    )?;
    validate_retention_extra(retention_extra)?;
    let target_rollover_phase_ms = match state.model_version {
        ModelVersion::V1 => None,
        ModelVersion::V2o | ModelVersion::V3o => rollover_phase_ms,
    };

    let membership_start = Instant::now();
    state.select_refresh_membership(excluded_refresh_card_ids);
    let membership_ns = membership_start.elapsed().as_nanos();

    let input_start = Instant::now();
    let mut inputs = std::mem::take(&mut state.input_scratch);
    inputs.clear();
    if let Some(contexts) = state.exact_contexts.as_ref() {
        let target_timestamp_ms = target_timestamp.milliseconds();
        for &slot in &state.transport_slots {
            match state.candidates[slot].prediction_input_exact(
                &contexts[slot],
                target_timestamp_ms,
                target_day_offset,
                target_rollover_phase_ms,
            ) {
                Ok(input) => inputs.push(input),
                Err(error) => {
                    inputs.clear();
                    state.input_scratch = inputs;
                    return Err(error);
                }
            }
        }
    } else {
        inputs.extend(state.transport_slots.iter().map(|&slot| {
            state.candidates[slot].prediction_input_v1(target_timestamp.seconds, target_day_offset)
        }));
    }
    if let Some(error) = inputs.iter().find_map(live_prediction_input_error) {
        state.input_scratch = inputs;
        return Err(error);
    }
    // Identity-changing operations validate the selective checkpoint scope
    // before committing to the session. Refresh only adjusts query time, so
    // repeating those HashSet lookups here would be redundant hot-path work.
    let input_ns = input_start.elapsed().as_nanos();

    let prediction_start = Instant::now();
    let prediction_result = predict_live_inputs(
        state.model_version,
        state.mode,
        state.batch_size,
        state.num_threads,
        rnn,
        deterministic,
        features,
        &inputs,
    );
    let predictions = match prediction_result {
        Ok(predictions) => predictions,
        Err(error) => {
            state.input_scratch = inputs;
            state.profile.failed_refresh_calls += 1;
            return Err(error);
        }
    };
    let prediction_ns = prediction_start.elapsed().as_nanos();
    if predictions.len() != state.transport_slots.len() {
        state.input_scratch = inputs;
        state.profile.failed_refresh_calls += 1;
        return Err(py_value_error(format!(
            "live refresh returned {} predictions for {} candidates",
            predictions.len(),
            state.transport_slots.len()
        )));
    }

    let application_start = Instant::now();
    let call_start = state.begin_call(undo.as_deref());
    let retention_changed = state.retention_extra.to_bits() != retention_extra.to_bits();
    let transport = std::mem::take(&mut state.transport_slots);
    if let Some(undo) = undo.as_deref_mut() {
        for &slot in &transport {
            undo.record_refresh_slot(state, slot);
        }
    }
    for &slot in &transport {
        state.journal_slot(slot);
    }
    if state.target_differs(
        target_timestamp,
        target_day_offset,
        target_rollover_phase_ms,
    ) {
        // Every prediction made at another target is out of date.
        state.advance_prediction_epoch();
    }
    state.retention_extra = retention_extra;
    state.target_timestamp = target_timestamp;
    state.target_day_offset = target_day_offset;
    state.target_rollover_phase_ms = target_rollover_phase_ms;
    state.apply_predictions(&transport, &predictions, &inputs);
    state.transport_slots = transport;
    inputs.clear();
    state.input_scratch = inputs;
    if retention_changed {
        state.recompute_all_eligibilities();
    }
    let mut updated_slots = std::mem::take(&mut state.commit_slots_scratch);
    updated_slots.clear();
    updated_slots.extend_from_slice(&state.transport_slots);
    let application_ns = application_start.elapsed().as_nanos();

    let ordering_start = Instant::now();
    let full_rebuild = state.update_order_after_refresh(&updated_slots, retention_changed);
    updated_slots.clear();
    state.commit_slots_scratch = updated_slots;
    let ordering_ns = ordering_start.elapsed().as_nanos();

    // Membership came from the previous ranking, so a candidate outside it
    // can now rank first on a value from before this refresh. Re-predict
    // such picks before returning them.
    let final_start = Instant::now();
    let mut predict = |state: &LivePredictionSessionState, inputs: &[ReviewInput]| {
        predict_live_inputs(
            state.model_version,
            state.mode,
            state.batch_size,
            state.num_threads,
            rnn,
            deterministic,
            features,
            inputs,
        )
    };
    let (output, verification) = match select_with_current_predictions(
        state,
        &mut predict,
        undo.as_deref_mut(),
        excluded_card_ids,
        |state| Ok(state.current_selection_output(select_limit, excluded_card_ids)),
    ) {
        Ok(result) => result,
        Err(error) => {
            state.roll_back_call(&call_start, undo);
            state.profile.failed_refresh_calls += 1;
            return Err(error);
        }
    };
    let final_selection_ns = final_start
        .elapsed()
        .as_nanos()
        .saturating_sub(verification.ns);
    state.call_journal.clear();
    state.commit_refresh_debug();
    state.generation = state.generation.wrapping_add(1);

    let last = LiveRefreshProfile {
        membership_selection_ns: membership_ns,
        input_construction_ns: input_ns,
        prediction_ns,
        application_ns,
        ordering_ns,
        final_selection_ns,
        verification_ns: verification.ns,
        python_result_ns: 0,
        refreshed_count: predictions.len() as u64,
        verified_count: verification.rows as u64,
        verification_rounds: verification.rounds as u64,
        selected_count: output.selected.len() as u64,
        partial_merge_count: u64::from(!full_rebuild),
        full_rebuild_count: u64::from(full_rebuild),
        ..LiveRefreshProfile::default()
    };
    state.profile.refresh_calls += 1;
    if state.profile.enabled {
        state.profile.last = last;
        state.profile.cumulative.add_assign(last);
    }

    Ok(LiveRefreshOutput {
        generation: state.generation,
        refreshed_count: predictions.len(),
        verified_count: verification.rows,
        ..output
    })
}

pub(crate) fn initialize_live_session_predictions(
    state: &mut LivePredictionSessionState,
    rnn: &mut NativeRnn,
    deterministic: &mut FeatureState,
    features: LiveModelFeatures<'_>,
) -> PyResult<LiveRefreshProfile> {
    let input_start = Instant::now();
    let inputs = state
        .candidates
        .iter()
        .enumerate()
        .map(|(slot, candidate)| {
            candidate.initial_prediction_input(
                state
                    .exact_contexts
                    .as_ref()
                    .map(|contexts| &contexts[slot]),
            )
        })
        .collect::<Vec<_>>();
    if let Some(error) = inputs.iter().find_map(live_prediction_input_error) {
        return Err(error);
    }
    let input_construction_ns = input_start.elapsed().as_nanos();
    // Seeds have already passed selective-scope validation in the binding.
    let prediction_start = Instant::now();
    let predictions = predict_live_inputs(
        state.model_version,
        state.mode,
        state.batch_size,
        state.num_threads,
        rnn,
        deterministic,
        features,
        &inputs,
    )?;
    let prediction_ns = prediction_start.elapsed().as_nanos();
    if predictions.len() != state.candidates.len() {
        return Err(py_value_error(format!(
            "live session initialization returned {} predictions for {} candidates",
            predictions.len(),
            state.candidates.len()
        )));
    }
    let application_start = Instant::now();
    let epoch = state.prediction_epoch;
    for (slot, prediction) in predictions.into_iter().enumerate() {
        state.predictions[slot] = prediction;
        state.statuses[slot] = CandidateStatus::Active;
        state.slot_epochs[slot] = epoch;
    }
    state.recompute_all_eligibilities();
    let application_ns = application_start.elapsed().as_nanos();
    let ordering_start = Instant::now();
    state.rebuild_order();
    let ordering_ns = ordering_start.elapsed().as_nanos();
    Ok(LiveRefreshProfile {
        input_construction_ns,
        prediction_ns,
        application_ns,
        ordering_ns,
        refreshed_count: state.candidates.len() as u64,
        full_rebuild_count: 1,
        ..LiveRefreshProfile::default()
    })
}

#[allow(clippy::too_many_arguments)]
fn predicted_replacement_from_state(
    state: &LivePredictionSessionState,
    seeds: &[LiveCandidateSeedNative],
    rnn: &mut NativeRnn,
    deterministic: &mut FeatureState,
    features: LiveModelFeatures<'_>,
    target_timestamp: LiveTargetTimestamp,
    target_day_offset: f64,
    target_rollover_phase_ms: Option<i64>,
    retention_extra: f64,
) -> PyResult<(LivePredictionSessionState, LiveRefreshProfile)> {
    let construction_start = Instant::now();
    let mut replacement = LivePredictionSessionState::new_unranked(
        state.token,
        seeds,
        state.model_version,
        target_timestamp,
        target_day_offset,
        target_rollover_phase_ms,
        state.order,
        state.mode,
        state.batch_size,
        state.refresh_limit,
        state.num_threads,
        state.profile.enabled,
        features,
    )?;
    replacement.retention_extra = retention_extra;
    replacement.continue_epochs_from(state);
    let candidate_construction_ns = construction_start.elapsed().as_nanos();
    let mut profile =
        initialize_live_session_predictions(&mut replacement, rnn, deterministic, features)?;
    profile.input_construction_ns += candidate_construction_ns;
    Ok((replacement, profile))
}

#[allow(clippy::too_many_arguments)]
fn predicted_membership_replacement_from_state(
    state: &LivePredictionSessionState,
    card_ids: &[i64],
    changed_candidates: &[LiveCandidateSeedNative],
    rnn: &mut NativeRnn,
    deterministic: &mut FeatureState,
    features: LiveModelFeatures<'_>,
    target_timestamp: LiveTargetTimestamp,
    target_day_offset: f64,
    target_rollover_phase_ms: Option<i64>,
    retention_extra: f64,
) -> PyResult<(LivePredictionSessionState, LiveRefreshProfile)> {
    features.validate_phase(state.model_version, target_rollover_phase_ms)?;
    let construction_start = Instant::now();
    let mut replacement = LivePredictionSessionState::new_empty(
        state.token,
        card_ids.len(),
        state.model_version,
        target_timestamp,
        target_day_offset,
        target_rollover_phase_ms,
        state.order,
        state.mode,
        state.batch_size,
        state.refresh_limit,
        state.num_threads,
        state.profile.enabled,
    )?;
    replacement.retention_extra = retention_extra;
    replacement.continue_epochs_from(state);

    let mut changed_by_card_id = HashMap::with_capacity(changed_candidates.len());
    for (index, seed) in changed_candidates.iter().enumerate() {
        if changed_by_card_id
            .insert(seed.row.card_id, (index, seed))
            .is_some()
        {
            return Err(py_value_error(format!(
                "duplicate changed candidate card_id={}",
                seed.row.card_id
            )));
        }
    }
    for (index, &card_id) in card_ids.iter().enumerate() {
        if let Some((_changed_index, seed)) = changed_by_card_id.remove(&card_id) {
            replacement.push_seed(seed, target_timestamp, target_day_offset, features)?;
            continue;
        }
        let source_slot = state
            .slot_by_card_id
            .get(&card_id)
            .copied()
            .ok_or_else(|| {
                if replacement.slot_by_card_id.contains_key(&card_id) {
                    return py_value_error(format!("duplicate live candidate card_id={card_id}"));
                }
                py_value_error(format!(
                    "card_ids[{index}]={card_id} is not an active live candidate; provide a \
                 changed_candidates seed."
                ))
            })?;
        replacement.push_reused_candidate(
            state,
            source_slot,
            target_timestamp,
            target_day_offset,
            target_rollover_phase_ms,
        )?;
    }
    if let Some((card_id, (index, _seed))) = changed_by_card_id
        .into_iter()
        .min_by_key(|(_card_id, (index, _seed))| *index)
    {
        return Err(py_value_error(format!(
            "changed_candidates[{index}].row.card_id={card_id} is not present in card_ids."
        )));
    }
    let candidate_construction_ns = construction_start.elapsed().as_nanos();
    let mut profile =
        initialize_live_session_predictions(&mut replacement, rnn, deterministic, features)?;
    profile.input_construction_ns += candidate_construction_ns;
    Ok((replacement, profile))
}

pub(crate) fn replace_live_session_candidates(
    state: &mut LivePredictionSessionState,
    seeds: &[LiveCandidateSeedNative],
    rnn: &mut NativeRnn,
    deterministic: &mut FeatureState,
    features: LiveModelFeatures<'_>,
) -> PyResult<u64> {
    let (mut replacement, _profile) = predicted_replacement_from_state(
        state,
        seeds,
        rnn,
        deterministic,
        features,
        state.target_timestamp,
        state.target_day_offset,
        state.target_rollover_phase_ms,
        state.retention_extra,
    )?;
    replacement.generation = state.generation.wrapping_add(1);
    replacement.profile = std::mem::take(&mut state.profile);
    let generation = replacement.generation;
    *state = replacement;
    Ok(generation)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn reconcile_live_session_candidates(
    state: &mut LivePredictionSessionState,
    seeds: &[LiveCandidateSeedNative],
    rnn: &mut NativeRnn,
    deterministic: &mut FeatureState,
    features: LiveModelFeatures<'_>,
    target_timestamp: LiveTargetTimestamp,
    target_day_offset: f64,
    rollover_phase_ms: Option<i64>,
    select_limit: usize,
    excluded_card_ids: &[i64],
    retention_extra: f64,
    undo: Option<&mut LiveIndexUndoFrame>,
) -> PyResult<LiveRefreshOutput> {
    // Construct and predict the replacement completely before touching the
    // active session. A validation or inference failure therefore leaves the
    // candidate universe, generation, and paired undo frames unchanged.
    let replacement_result = (|| {
        validate_target_time(target_timestamp, target_day_offset)?;
        validate_model_target(
            state.model_version,
            target_timestamp,
            target_day_offset,
            rollover_phase_ms,
            true,
        )?;
        validate_retention_extra(retention_extra)?;
        predicted_replacement_from_state(
            state,
            seeds,
            rnn,
            deterministic,
            features,
            target_timestamp,
            target_day_offset,
            match state.model_version {
                ModelVersion::V1 => None,
                ModelVersion::V2o | ModelVersion::V3o => rollover_phase_ms,
            },
            retention_extra,
        )
    })();
    commit_reconciled_live_session_replacement(
        state,
        replacement_result,
        select_limit,
        excluded_card_ids,
        undo,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn reconcile_live_session_membership(
    state: &mut LivePredictionSessionState,
    card_ids: &[i64],
    changed_candidates: &[LiveCandidateSeedNative],
    rnn: &mut NativeRnn,
    deterministic: &mut FeatureState,
    features: LiveModelFeatures<'_>,
    target_timestamp: LiveTargetTimestamp,
    target_day_offset: f64,
    rollover_phase_ms: Option<i64>,
    select_limit: usize,
    excluded_card_ids: &[i64],
    retention_extra: f64,
    undo: Option<&mut LiveIndexUndoFrame>,
) -> PyResult<LiveRefreshOutput> {
    // Existing candidates retain their exact last-review anchors. Only
    // explicitly changed/new candidates are rebuilt from Python-supplied rows.
    let replacement_result = (|| {
        validate_target_time(target_timestamp, target_day_offset)?;
        validate_model_target(
            state.model_version,
            target_timestamp,
            target_day_offset,
            rollover_phase_ms,
            true,
        )?;
        validate_retention_extra(retention_extra)?;
        predicted_membership_replacement_from_state(
            state,
            card_ids,
            changed_candidates,
            rnn,
            deterministic,
            features,
            target_timestamp,
            target_day_offset,
            match state.model_version {
                ModelVersion::V1 => None,
                ModelVersion::V2o | ModelVersion::V3o => rollover_phase_ms,
            },
            retention_extra,
        )
    })();
    commit_reconciled_live_session_replacement(
        state,
        replacement_result,
        select_limit,
        excluded_card_ids,
        undo,
    )
}

fn commit_reconciled_live_session_replacement(
    state: &mut LivePredictionSessionState,
    replacement_result: PyResult<(LivePredictionSessionState, LiveRefreshProfile)>,
    select_limit: usize,
    excluded_card_ids: &[i64],
    undo: Option<&mut LiveIndexUndoFrame>,
) -> PyResult<LiveRefreshOutput> {
    let (mut replacement, mut last) = replacement_result?;
    let commit_start = Instant::now();
    replacement.generation = state.generation.wrapping_add(1);
    replacement.profile = state.profile.clone();
    replacement.last_membership_slots = (0..replacement.candidates.len()).collect();
    replacement.last_transport_slots = (0..replacement.candidates.len()).collect();

    let previous_state = std::mem::replace(state, replacement);
    if let Some(undo) = undo {
        undo.record_reconciliation_state(previous_state);
    }
    last.commit_snapshot_ns = commit_start.elapsed().as_nanos();

    let final_start = Instant::now();
    let mut output = state.current_selection_output(select_limit, excluded_card_ids);
    last.final_selection_ns = final_start.elapsed().as_nanos();
    last.selected_count = output.selected.len() as u64;
    output.refreshed_count = state.candidates.len();
    state.profile.reconcile_calls += 1;
    if state.profile.enabled {
        state.profile.reconcile_last = last;
        state.profile.reconcile_cumulative.add_assign(last);
    }
    Ok(output)
}

fn candidate_value_from_seed(
    seed: &LiveCandidateSeedNative,
    target_timestamp: LiveTargetTimestamp,
    target_day_offset: f64,
    model_version: ModelVersion,
    target_rollover_phase_ms: Option<i64>,
    _retention_extra: f64,
    features: LiveModelFeatures<'_>,
) -> PyResult<LiveCandidateValue> {
    let (candidate, exact) = LiveCandidate::from_seed(
        seed,
        target_timestamp,
        target_day_offset,
        model_version,
        target_rollover_phase_ms,
        features,
    )?;
    let prediction = f64::NAN;
    let eligible = false;
    Ok(LiveCandidateValue {
        candidate,
        exact,
        prediction,
        normal_target: seed.target_retrievability,
        intraday_target: seed.intraday_target_retrievability,
        tie_breaker: seed.tie_breaker,
        random_key: seed.random_key,
        status: CandidateStatus::PendingRefresh,
        eligible,
        epoch: 0,
    })
}

fn compare_slots(
    left: usize,
    right: usize,
    order: LiveOrder,
    predictions: &[f64],
    eligibilities: &[bool],
    normal_targets: &[f64],
    intraday_targets: &[f64],
    tie_breakers: &[u64],
    random_keys: &[u64],
    candidates: &[LiveCandidate],
) -> Ordering {
    rank_key(
        left,
        order,
        predictions,
        eligibilities,
        normal_targets,
        intraday_targets,
        random_keys,
        candidates,
    )
    .cmp(&rank_key(
        right,
        order,
        predictions,
        eligibilities,
        normal_targets,
        intraday_targets,
        random_keys,
        candidates,
    ))
    .then_with(|| tie_breakers[left].cmp(&tie_breakers[right]))
    .then_with(|| candidates[left].card_id.cmp(&candidates[right].card_id))
}

#[allow(clippy::too_many_arguments)]
fn rank_key(
    slot: usize,
    order: LiveOrder,
    predictions: &[f64],
    eligibilities: &[bool],
    normal_targets: &[f64],
    intraday_targets: &[f64],
    random_keys: &[u64],
    candidates: &[LiveCandidate],
) -> RankKey {
    // Random ordering is caller-seeded and intentionally independent of the
    // prediction value after the eligibility partition. The other orders put
    // unusable numeric values last, then encode their finite f64 sort value as
    // one comparable integer. Normalize signed zero because IEEE partial_cmp
    // treats -0.0 and 0.0 as equal.
    if order == LiveOrder::Random {
        return RankKey {
            class: u8::from(!eligibilities[slot]),
            order_key: random_keys[slot],
        };
    }

    let prediction = predictions[slot];
    let value = match order {
        LiveOrder::RetrievabilityAscending | LiveOrder::RetrievabilityDescending => {
            prediction.is_finite().then_some(prediction)
        }
        LiveOrder::RelativeOverdueness => {
            let target =
                applicable_target_from_parts(slot, candidates, normal_targets, intraday_targets);
            if prediction.is_finite() && target.is_finite() {
                let score = prediction.max(0.0001) / target.max(0.0001);
                score.is_finite().then_some(score)
            } else {
                None
            }
        }
        LiveOrder::Random => unreachable!("random order returned above"),
    };
    let class = (u8::from(!eligibilities[slot]) << 1) | u8::from(value.is_none());
    let order_key = if let Some(value) = value {
        let ascending_key = ordered_f64_key(value);
        if order == LiveOrder::RetrievabilityDescending {
            !ascending_key
        } else {
            ascending_key
        }
    } else {
        0
    };
    RankKey { class, order_key }
}

fn applicable_target_from_parts(
    slot: usize,
    candidates: &[LiveCandidate],
    normal_targets: &[f64],
    intraday_targets: &[f64],
) -> f64 {
    if (0.0..1.0).contains(&candidates[slot].queried_elapsed_days) {
        intraday_targets[slot]
    } else {
        normal_targets[slot]
    }
}

fn ordered_f64_key(value: f64) -> u64 {
    debug_assert!(value.is_finite());
    let normalized = if value == 0.0 { 0.0 } else { value };
    let bits = normalized.to_bits();
    if bits >> 63 == 0 {
        bits ^ (1 << 63)
    } else {
        !bits
    }
}

/// The first index at or after `start` whose slot fails `before`, where
/// `before` holds on a prefix of `slots[start..]` and fails on the rest.
/// Exponential probes bound the prefix end, then a binary search finds it, so
/// a prefix of length g costs about 2 log2(g) + 1 calls instead of g + 1.
fn gallop_prefix_end(
    slots: &[usize],
    start: usize,
    mut before: impl FnMut(usize) -> bool,
) -> usize {
    let (mut low, mut high, mut step) = (start, slots.len(), 1);
    // Invariant: every slot in slots[start..low] satisfies `before`.
    while low < high {
        let probe = (low + step - 1).min(high - 1);
        if before(slots[probe]) {
            low = probe + 1;
            step = step.saturating_mul(2);
        } else {
            high = probe;
            break;
        }
    }
    low + slots[low..high].partition_point(|&slot| before(slot))
}

#[inline(always)]
fn compare_slot_to_rank_entry(
    left_slot: usize,
    right: &RankEntry,
    order: LiveOrder,
    predictions: &[f64],
    eligibilities: &[bool],
    normal_targets: &[f64],
    intraday_targets: &[f64],
    tie_breakers: &[u64],
    random_keys: &[u64],
    candidates: &[LiveCandidate],
) -> Ordering {
    compare_key_to_rank_entry(
        rank_key(
            left_slot,
            order,
            predictions,
            eligibilities,
            normal_targets,
            intraday_targets,
            random_keys,
            candidates,
        ),
        left_slot,
        right,
        tie_breakers,
        candidates,
    )
}

#[inline(always)]
fn compare_key_to_rank_entry(
    left_key: RankKey,
    left_slot: usize,
    right: &RankEntry,
    tie_breakers: &[u64],
    candidates: &[LiveCandidate],
) -> Ordering {
    left_key
        .cmp(&right.key)
        .then_with(|| tie_breakers[left_slot].cmp(&tie_breakers[right.slot]))
        .then_with(|| {
            candidates[left_slot]
                .card_id
                .cmp(&candidates[right.slot].card_id)
        })
}

fn predict_live_inputs(
    model_version: ModelVersion,
    mode: LivePredictionMode,
    batch_size: usize,
    num_threads: Option<usize>,
    rnn: &mut NativeRnn,
    deterministic: &mut FeatureState,
    features: LiveModelFeatures<'_>,
    inputs: &[ReviewInput],
) -> PyResult<Vec<f64>> {
    match model_version {
        ModelVersion::V2o | ModelVersion::V3o => {
            v2o::predict(rnn, features.v2o, inputs, batch_size, num_threads, mode)
        }
        ModelVersion::V1 => match mode {
            LivePredictionMode::Oracle | LivePredictionMode::Fast => predict_review_inputs_cpu(
                rnn,
                deterministic,
                inputs,
                batch_size,
                num_threads,
                mode == LivePredictionMode::Fast,
                None,
            ),
            LivePredictionMode::Gpu => {
                synchronize_gpu_process_state_with_state(rnn).map_err(py_gpu_error)?;
                rnn.release_gpu_process_cache();
                predict_review_inputs_gpu(
                    rnn,
                    deterministic,
                    None,
                    inputs,
                    batch_size,
                    num_threads,
                    0,
                )
            }
        },
    }
}

fn validate_model_target(
    model_version: ModelVersion,
    timestamp: LiveTargetTimestamp,
    day_offset: f64,
    rollover_phase_ms: Option<i64>,
    _require_rollover_phase: bool,
) -> PyResult<()> {
    if model_version == ModelVersion::V1 {
        return Ok(());
    }
    let label = model_version.label();
    let phase = rollover_phase_ms
        .ok_or_else(|| py_value_error(format!("{label} Live requires rollover_phase_ms")))?;
    if !(0..ROLLOVER_PHASE_PERIOD_MS).contains(&phase)
        || day_offset != v2o::day(timestamp.milliseconds(), phase) as f64
    {
        return Err(py_value_error(format!(
            "{label} Live day must be derived from the exact target and canonical rollover phase"
        )));
    }
    Ok(())
}

fn validate_target_time(timestamp: LiveTargetTimestamp, day_offset: f64) -> PyResult<()> {
    if !timestamp.seconds.is_finite() {
        return Err(py_value_error("target_timestamp_seconds must be finite"));
    }
    if !day_offset.is_finite() {
        return Err(py_value_error("target_day_offset must be finite"));
    }
    Ok(())
}

fn validate_retention_extra(value: f64) -> PyResult<()> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(py_value_error("retention_extra must be finite"))
    }
}

fn live_prediction_input_error(input: &ReviewInput) -> Option<PyErr> {
    if input.day_offset.is_finite()
        && input.elapsed_days.is_finite()
        && input.elapsed_seconds.is_finite()
    {
        return None;
    }
    Some(py_value_error(format!(
        "candidate {} produced non-finite time-adjusted prediction values",
        input.card_id
    )))
}

fn next_up(value: f64) -> f64 {
    if value.is_nan() || value == f64::INFINITY {
        return value;
    }
    if value == -0.0 {
        return f64::from_bits(1);
    }
    let bits = value.to_bits();
    if value >= 0.0 {
        f64::from_bits(bits + 1)
    } else {
        f64::from_bits(bits - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v1_target(seconds: f64) -> LiveTargetTimestamp {
        LiveTargetTimestamp {
            seconds,
            milliseconds: None,
        }
    }

    fn seed(
        card_id: i64,
        elapsed_days: f64,
        normal: f64,
        intraday: f64,
        tie: u64,
    ) -> LiveCandidateSeedNative {
        LiveCandidateSeedNative {
            row: ReviewInput {
                review_id: card_id,
                card_id,
                note_id: MaybeId::Present(card_id + 100),
                deck_id: MaybeId::Present(1),
                preset_id: MaybeId::Present(2),
                day_offset: 10.0,
                elapsed_days,
                elapsed_seconds: if elapsed_days == -1.0 {
                    -1.0
                } else {
                    elapsed_days * 86_400.0
                },
                rating: None,
                duration: None,
                state: None,
                exact: None,
            },
            target_retrievability: normal,
            intraday_target_retrievability: intraday,
            tie_breaker: tie,
            random_key: card_id as u64,
        }
    }

    fn state(
        seeds: &[LiveCandidateSeedNative],
        order: LiveOrder,
        refresh_limit: usize,
    ) -> LivePredictionSessionState {
        LivePredictionSessionState::new_unranked(
            1,
            seeds,
            ModelVersion::V1,
            v1_target(1_000_000.0),
            10.0,
            None,
            order,
            LivePredictionMode::Oracle,
            8,
            refresh_limit,
            Some(1),
            false,
            LiveModelFeatures::default(),
        )
        .unwrap()
    }

    fn activate(state: &mut LivePredictionSessionState, predictions: &[f64]) {
        for (slot, &prediction) in predictions.iter().enumerate() {
            state.predictions[slot] = prediction;
            state.statuses[slot] = CandidateStatus::Active;
        }
        state.recompute_all_eligibilities();
        state.rebuild_order();
    }

    fn ordered_cards(state: &LivePredictionSessionState) -> Vec<i64> {
        state
            .ordered_slots
            .iter()
            .map(|&slot| state.candidates[slot].card_id)
            .collect()
    }

    #[test]
    fn exact_ordering_keeps_non_finite_values_last_and_ties_deterministic() {
        let seeds = [
            seed(10, 2.0, 0.9, 0.9, 0),
            seed(11, 2.0, 0.9, 0.9, 5),
            seed(12, 2.0, 0.9, 0.9, 0),
            seed(13, 2.0, 0.9, 0.9, 0),
            seed(9, 2.0, 0.9, 0.9, 5),
        ];
        let predictions = [0.4, 0.2, f64::NAN, f64::INFINITY, 0.2];

        let mut ascending = state(&seeds, LiveOrder::RetrievabilityAscending, 5);
        activate(&mut ascending, &predictions);
        assert_eq!(ordered_cards(&ascending), vec![9, 11, 10, 12, 13]);

        let mut descending = state(&seeds, LiveOrder::RetrievabilityDescending, 5);
        activate(&mut descending, &predictions);
        assert_eq!(ordered_cards(&descending), vec![10, 9, 11, 12, 13]);
    }

    #[test]
    fn mixed_selection_bypasses_only_retention_and_keeps_zero_exact() {
        let seeds: Vec<_> = (1..=8).map(|id| seed(id, 2.0, 0.7, 0.7, 0)).collect();
        let mut live = state(&seeds, LiveOrder::RetrievabilityAscending, 8);
        activate(&mut live, &[0.95, 0.96, 0.1, 0.97, 0.2, f64::NAN, 0.3, 0.4]);
        live.candidates[2].last_review_day_offset = Some(live.target_day_offset);
        live.candidates[4].has_prior_review = false;
        live.statuses[6] = CandidateStatus::Excluded;
        live.statuses[7] = CandidateStatus::PendingRefresh;
        live.recompute_all_eligibilities();
        let ordinary = live.current_selection_output(8, &[4]);
        let zero = live
            .mixed_selection_output(8, &[4], &[], 0.0, 1, 0)
            .unwrap();
        assert_eq!(format!("{:?}", ordinary), format!("{:?}", zero));
        let all = live
            .mixed_selection_output(2, &[4], &[], 1.0, 1, 0)
            .unwrap();
        let ids: HashSet<_> = all.selected.iter().map(|v| v.card_id).collect();
        assert_eq!(ids, HashSet::from([1, 2]));
        assert!(all.selected.iter().all(|v| v.randomly_selected));
        // Stale cached elapsed days must not determine today's pool.
        live.target_day_offset += 1.0;
        let next_day = live
            .mixed_selection_output(3, &[4], &[], 1.0, 1, 0)
            .unwrap();
        assert!(next_day.selected.iter().any(|v| v.card_id == 3));
        for invalid in [-0.1, 1.1, f64::NAN] {
            assert!(live
                .mixed_selection_output(2, &[], &[], invalid, 1, 0)
                .is_err());
        }
    }

    #[test]
    fn mixed_selection_is_uniform_and_repeated_reads_do_not_reroll() {
        let seeds: Vec<_> = (1..=10).map(|id| seed(id, 2.0, 0.7, 0.7, 0)).collect();
        let mut live = state(&seeds, LiveOrder::RetrievabilityAscending, 10);
        activate(&mut live, &[0.1; 10]);
        let mut draws = [0usize; 10];
        let mut random_count = 0;
        for index in 0..10_000 {
            let output = live
                .mixed_selection_output(1, &[], &[], 0.2, 5489, index)
                .unwrap();
            let value = &output.selected[0];
            if value.randomly_selected {
                random_count += 1;
                draws[value.card_id as usize - 1] += 1;
            } else {
                assert_eq!(value.card_id, 1);
            }
        }
        assert!((1800..2200).contains(&random_count), "{random_count}");
        assert!(draws.iter().all(|&n| (140..260).contains(&n)), "{draws:?}");
        let a = live
            .mixed_selection_output(2, &[], &[], 1.0, 5489, 42)
            .unwrap();
        let b = live
            .mixed_selection_output(2, &[], &[], 1.0, 5489, 42)
            .unwrap();
        assert_eq!(format!("{:?}", a), format!("{:?}", b));
        assert_ne!(a.selected[0].card_id, a.selected[1].card_id);
        let continuation = live
            .mixed_selection_output(1, &[a.selected[0].card_id], &[], 1.0, 5489, 43)
            .unwrap();
        assert_eq!(a.selected[1].card_id, continuation.selected[0].card_id);
        assert!(live
            .mixed_selection_output(0, &[], &[], 1.0, 1, 0)
            .unwrap()
            .selected
            .is_empty());
    }

    #[test]
    fn mixed_selection_keeps_hot_priority_on_normal_draws_and_handles_empty_pool() {
        let seeds = [seed(1, 0.0, 0.7, 0.7, 0), seed(2, 0.0, 0.7, 0.7, 0)];
        let mut live = state(&seeds, LiveOrder::RetrievabilityAscending, 2);
        activate(&mut live, &[0.1, 0.2]);
        let output = live
            .mixed_selection_output(2, &[], &[2], 1.0, 1, 0)
            .unwrap();
        assert_eq!(
            output
                .selected
                .iter()
                .map(|v| v.card_id)
                .collect::<Vec<_>>(),
            vec![2, 1]
        );
        assert!(output.selected.iter().all(|v| !v.randomly_selected));
        let empty = live
            .mixed_selection_output(2, &[1, 2], &[2], 1.0, 1, 0)
            .unwrap();
        assert!(empty.selected.is_empty());
    }

    #[test]
    fn relative_overdueness_uses_the_applicable_target() {
        let seeds = [
            seed(1, 2.0, 0.9, 0.5, 30),
            seed(2, 2.0, 0.8, 0.5, 20),
            seed(3, 0.5, 0.9, 0.7, 10),
        ];
        let mut state = state(&seeds, LiveOrder::RelativeOverdueness, 3);
        activate(&mut state, &[0.81, 0.68, 0.63]);

        // 0.68 / 0.80 = 0.85, while the interday and intraday candidates
        // both score 0.90 and therefore fall back to the caller tie breaker.
        assert_eq!(ordered_cards(&state), vec![2, 3, 1]);
    }

    #[test]
    fn random_order_uses_caller_keys_after_eligibility() {
        let mut seeds = [
            seed(1, 2.0, 0.9, 0.9, 3),
            seed(2, 2.0, 0.9, 0.9, 2),
            seed(3, 2.0, 0.9, 0.9, 1),
        ];
        seeds[0].random_key = 30;
        seeds[1].random_key = 10;
        seeds[2].random_key = 0;
        let mut state = state(&seeds, LiveOrder::Random, 3);
        activate(&mut state, &[0.3, 0.2, 0.95]);

        // Card 3 has the smallest random key, but remains after both eligible
        // cards. Prediction changes do not reshuffle the stable caller keys.
        assert_eq!(ordered_cards(&state), vec![2, 1, 3]);
        activate(&mut state, &[0.1, 0.8, 0.95]);
        assert_eq!(ordered_cards(&state), vec![2, 1, 3]);
    }

    #[test]
    fn compact_rank_entry_matches_canonical_comparator_on_edge_values() {
        let predictions = [
            f64::NEG_INFINITY,
            -f64::MAX,
            -1.0,
            -0.0,
            0.0,
            f64::MIN_POSITIVE,
            0.4,
            0.4,
            1.0,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
        ];
        let seeds = (0..predictions.len())
            .map(|index| seed(100 + index as i64, 2.0, 0.5, 0.5, (index % 3) as u64))
            .collect::<Vec<_>>();

        for order in [
            LiveOrder::RetrievabilityAscending,
            LiveOrder::RetrievabilityDescending,
            LiveOrder::RelativeOverdueness,
            LiveOrder::Random,
        ] {
            let mut state = state(&seeds, order, predictions.len());
            activate(&mut state, &predictions);
            for left in 0..predictions.len() {
                for right in 0..predictions.len() {
                    let canonical = compare_slots(
                        left,
                        right,
                        order,
                        &state.predictions,
                        &state.eligibilities,
                        &state.normal_targets,
                        &state.intraday_targets,
                        &state.tie_breakers,
                        &state.random_keys,
                        &state.candidates,
                    );
                    let right_entry = RankEntry {
                        key: rank_key(
                            right,
                            order,
                            &state.predictions,
                            &state.eligibilities,
                            &state.normal_targets,
                            &state.intraday_targets,
                            &state.random_keys,
                            &state.candidates,
                        ),
                        slot: right,
                    };
                    assert_eq!(
                        compare_slot_to_rank_entry(
                            left,
                            &right_entry,
                            order,
                            &state.predictions,
                            &state.eligibilities,
                            &state.normal_targets,
                            &state.intraday_targets,
                            &state.tie_breakers,
                            &state.random_keys,
                            &state.candidates,
                        ),
                        canonical,
                        "left={left}, right={right}, order={order:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn eligibility_is_strict_clamped_and_uses_intraday_target() {
        let seeds = [
            seed(1, 2.0, 0.9, 0.1, 0),
            seed(2, 2.0, 2.0, 0.1, 0),
            seed(3, 0.5, 0.99, 0.4, 0),
            seed(4, 2.0, f64::NAN, 0.9, 0),
        ];
        let mut state = state(&seeds, LiveOrder::RetrievabilityAscending, 4);
        activate(&mut state, &[0.9, 0.99, 0.5, 0.1]);
        assert_eq!(state.eligibilities, vec![false, true, false, false]);
        state.retention_extra = 0.1;
        state.recompute_all_eligibilities();
        assert_eq!(state.eligibilities, vec![true, true, false, false]);
    }

    #[test]
    fn partial_merge_matches_an_independent_full_sort() {
        let seeds = (0..100)
            .map(|card_id| seed(card_id, 2.0, 0.8, 0.8, (card_id % 7) as u64))
            .collect::<Vec<_>>();
        let mut state = state(&seeds, LiveOrder::RetrievabilityAscending, 16);
        let initial = (0..100)
            .map(|index| ((index * 37) % 101) as f64 / 101.0)
            .collect::<Vec<_>>();
        activate(&mut state, &initial);
        let updated = [3usize, 9, 17, 22, 41, 58, 63, 77, 88, 96];
        for (offset, &slot) in updated.iter().enumerate() {
            state.predictions[slot] = 0.001 * offset as f64;
            state.eligibilities[slot] = state.calculate_eligibility(slot);
        }
        state.update_order_after_refresh(&updated, false);

        let mut expected = (0..100).collect::<Vec<_>>();
        expected.sort_by(|&left, &right| {
            compare_slots(
                left,
                right,
                state.order,
                &state.predictions,
                &state.eligibilities,
                &state.normal_targets,
                &state.intraday_targets,
                &state.tie_breakers,
                &state.random_keys,
                &state.candidates,
            )
        });
        assert_eq!(state.ordered_slots, expected);
    }

    #[test]
    fn gallop_prefix_end_finds_every_prefix_length() {
        for len in 0..70usize {
            let slots = (0..len).collect::<Vec<_>>();
            for start in 0..=len {
                for prefix_end in start..=len {
                    let mut calls = 0usize;
                    let found = gallop_prefix_end(&slots, start, |slot| {
                        calls += 1;
                        slot < prefix_end
                    });
                    assert_eq!(found, prefix_end, "len {len} start {start}");
                    let gap = prefix_end - start;
                    let bound = 2 * (usize::BITS - gap.leading_zeros()) as usize + 2;
                    assert!(calls <= bound, "gap {gap}: {calls} calls");
                }
            }
        }
    }

    #[test]
    fn galloping_merge_matches_a_full_sort_wherever_updates_land() {
        // Deterministic xorshift so the cases are reproducible.
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let orders = [
            LiveOrder::RetrievabilityAscending,
            LiveOrder::RetrievabilityDescending,
            LiveOrder::RelativeOverdueness,
            LiveOrder::Random,
        ];
        for &n in &[1usize, 2, 3, 8, 100, 1_000] {
            for &order in &orders {
                for case in 0..15 {
                    // Few distinct values and tie-breakers, so ties between old
                    // and updated slots fall back to tie-breaker and card id.
                    let seeds = (0..n as i64)
                        .map(|card_id| seed(card_id, 2.0, 0.8, 0.6, next() % 3))
                        .collect::<Vec<_>>();
                    let mut state = state(&seeds, order, 16);
                    let value = |r: u64| match r % 12 {
                        0 => f64::NAN,
                        k => (k as f64) / 12.0,
                    };
                    let initial = (0..n).map(|_| value(next())).collect::<Vec<_>>();
                    activate(&mut state, &initial);
                    // One to three updates gallop; a quarter of the slots
                    // merges element by element; one in ten switches between
                    // the two around LINEAR_MERGE_PROBES.
                    let count = match case % 5 {
                        0 => 1,
                        1 => 2.min(n),
                        2 => 3.min(n),
                        3 => (n / 4).max(1),
                        _ => (n / 10).max(1),
                    };
                    let mut updated = Vec::new();
                    while updated.len() < count {
                        let slot = (next() % n as u64) as usize;
                        if !updated.contains(&slot) {
                            updated.push(slot);
                        }
                    }
                    for (index, &slot) in updated.iter().enumerate() {
                        // Land at the start, at the end, or anywhere.
                        state.predictions[slot] = match (case + index) % 3 {
                            0 => 0.0,
                            1 => 0.99,
                            _ => value(next()),
                        };
                        state.eligibilities[slot] = state.calculate_eligibility(slot);
                    }
                    state.merge_updated_order(&updated);

                    let mut expected = (0..n).collect::<Vec<_>>();
                    expected.sort_by(|&left, &right| {
                        compare_slots(
                            left,
                            right,
                            state.order,
                            &state.predictions,
                            &state.eligibilities,
                            &state.normal_targets,
                            &state.intraday_targets,
                            &state.tie_breakers,
                            &state.random_keys,
                            &state.candidates,
                        )
                    });
                    assert_eq!(state.ordered_slots, expected, "n {n} {order:?} case {case}");
                }
            }
        }
    }

    #[test]
    fn membership_uses_rank_but_transport_uses_stable_slot_order() {
        let seeds = (0..6)
            .map(|card_id| seed(card_id, 2.0, 0.9, 0.9, 0))
            .collect::<Vec<_>>();
        let mut state = state(&seeds, LiveOrder::RetrievabilityAscending, 3);
        activate(&mut state, &[0.6, 0.5, 0.4, 0.3, 0.2, 0.1]);
        state.statuses[4] = CandidateStatus::PendingRefresh;
        state.eligibilities[4] = false;
        state.rebuild_order();
        state.select_refresh_membership(&[]);
        state.commit_refresh_debug();
        let (membership, transport) = state.last_refresh_debug();
        assert_eq!(membership, vec![4, 5, 3]);
        assert_eq!(transport, vec![3, 4, 5]);
    }

    #[test]
    fn next_boundary_uses_the_next_representable_strict_value() {
        let seeds = [seed(1, 2.0, 0.9, 0.9, 0)];
        let mut state = state(&seeds, LiveOrder::RetrievabilityAscending, 1);
        activate(&mut state, &[0.91]);
        let boundary = state.next_boundary(0).unwrap();
        assert!(boundary > 0.01);
        state.retention_extra = boundary;
        state.recompute_all_eligibilities();
        assert!(state.eligibilities[0]);
    }

    #[test]
    fn initial_prediction_input_preserves_seed_elapsed_values_exactly() {
        let seed = seed(1, 0.1, 0.9, 0.9, 0);
        let (candidate, exact) = LiveCandidate::from_seed(
            &seed,
            v1_target(10_000_000_000_000_000.0),
            10.0,
            ModelVersion::V1,
            None,
            LiveModelFeatures::default(),
        )
        .unwrap();
        let input = candidate.initial_prediction_input(exact.as_ref());
        assert_eq!(
            input.elapsed_days.to_bits(),
            seed.row.elapsed_days.to_bits()
        );
        assert_eq!(
            input.elapsed_seconds.to_bits(),
            seed.row.elapsed_seconds.to_bits()
        );
    }

    #[test]
    fn membership_reuse_preserves_exact_anchors_and_slot_map_detects_duplicates() {
        pyo3::prepare_freethreaded_python();
        let source_seeds = [seed(1, 2.0, 0.91, 0.81, 11), seed(2, 3.0, 0.92, 0.82, 12)];
        let source = state(&source_seeds, LiveOrder::RetrievabilityAscending, 2);
        let source_anchor = source.candidates[0].last_review_timestamp_seconds;
        let source_day_anchor = source.candidates[0].last_review_day_offset;
        let target_timestamp = v1_target(1_000_123.25);
        let target_day = 10.5;
        let mut replacement = LivePredictionSessionState::new_empty(
            1,
            2,
            ModelVersion::V1,
            target_timestamp,
            target_day,
            None,
            LiveOrder::RetrievabilityAscending,
            LivePredictionMode::Oracle,
            8,
            2,
            Some(1),
            false,
        )
        .unwrap();

        replacement
            .push_reused_candidate(&source, 0, target_timestamp, target_day, None)
            .unwrap();
        assert_eq!(
            replacement.candidates[0].last_review_timestamp_seconds,
            source_anchor
        );
        assert_eq!(
            replacement.candidates[0].last_review_day_offset,
            source_day_anchor
        );
        assert_eq!(replacement.normal_targets, vec![0.91]);
        assert_eq!(replacement.intraday_targets, vec![0.81]);
        assert_eq!(replacement.tie_breakers, vec![11]);

        let error = replacement
            .push_reused_candidate(&source, 0, target_timestamp, target_day, None)
            .unwrap_err();
        assert!(error
            .to_string()
            .contains("duplicate live candidate card_id=1"));
        assert_eq!(replacement.candidates.len(), 1);
        assert_eq!(replacement.slot_by_card_id.get(&1), Some(&0));
    }

    #[test]
    fn reconciliation_snapshot_restores_only_logical_candidate_state() {
        let old_seeds = (0..6)
            .map(|card_id| seed(card_id, 2.0, 0.9, 0.9, card_id as u64))
            .collect::<Vec<_>>();
        let mut previous = state(&old_seeds, LiveOrder::RetrievabilityAscending, 4);
        activate(&mut previous, &[0.6, 0.5, 0.4, 0.3, 0.2, 0.1]);
        previous.retention_extra = 0.03;
        previous.target_timestamp = v1_target(1_000_030.0);
        previous.target_day_offset = 10.5;
        let previous_order = ordered_cards(&previous);
        let snapshot = previous.into_reconciliation_undo_state();

        let current_seeds = [seed(100, 2.0, 0.9, 0.9, 0)];
        let mut current = state(&current_seeds, LiveOrder::RetrievabilityAscending, 4);
        activate(&mut current, &[0.7]);
        current.generation = 77;
        current.profile.reconcile_calls = 5;
        current.transport_slots.push(0);
        current.selected_scratch.push(0);
        current.merge_scratch.push(0);
        current.commit_slots_scratch.push(0);
        current.last_membership_slots.push(0);
        current.last_transport_slots.push(0);

        current.restore_reconciliation_undo_state(snapshot);

        assert_eq!(ordered_cards(&current), previous_order);
        assert_eq!(current.generation, 77);
        assert_eq!(current.profile.reconcile_calls, 5);
        assert_eq!(current.retention_extra, 0.03);
        assert_eq!(current.target_timestamp, v1_target(1_000_030.0));
        assert_eq!(current.target_day_offset, 10.5);
        assert!(current.transport_slots.is_empty());
        assert!(current.selected_scratch.is_empty());
        assert!(current.updated_entry_scratch.is_empty());
        assert!(current.merge_scratch.is_empty());
        assert!(current.input_scratch.is_empty());
        assert!(current.commit_slots_scratch.is_empty());
        assert_eq!(current.update_marks, vec![0; old_seeds.len()]);
        assert!(current.last_membership_slots.is_empty());
        assert!(current.last_transport_slots.is_empty());
    }

    /// `activate`, with every prediction current at the session's epoch.
    fn activate_current(state: &mut LivePredictionSessionState, predictions: &[f64]) {
        activate(state, predictions);
        let epoch = state.prediction_epoch;
        state.slot_epochs.fill(epoch);
    }

    /// The membership step of `refresh_live_session` at the stored target.
    fn refresh_cards(state: &mut LivePredictionSessionState, fresh: &[(i64, f64)]) {
        let slots: Vec<usize> = fresh
            .iter()
            .map(|(card_id, _)| state.slot_by_card_id[card_id])
            .collect();
        let values: Vec<f64> = fresh.iter().map(|&(_, value)| value).collect();
        let mut inputs = Vec::new();
        state.build_prediction_inputs(&slots, &mut inputs).unwrap();
        state.apply_predictions(&slots, &values, &inputs);
        state.update_order_after_refresh(&slots, false);
    }

    fn picks(output: &LiveRefreshOutput) -> Vec<(i64, f64)> {
        output
            .selected
            .iter()
            .map(|selection| (selection.card_id, selection.retrievability))
            .collect()
    }

    #[test]
    fn a_pick_on_a_value_from_before_the_latest_answer_is_repredicted() {
        // Ascending order picks the lowest retrievability below 0.9.
        let seeds: Vec<_> = (1..=4).map(|id| seed(id, 2.0, 0.9, 0.9, 0)).collect();
        let mut live = state(&seeds, LiveOrder::RetrievabilityAscending, 2);
        activate_current(&mut live, &[0.50, 0.55, 0.60, 0.65]);
        // An answer leaves every stored value out of date. The refresh then
        // re-predicts only cards 2 and 3, which rise past card 1's old value,
        // so the stored ranking picks card 1 on its value from before.
        live.advance_prediction_epoch();
        refresh_cards(&mut live, &[(2, 0.70), (3, 0.75)]);
        assert_eq!(
            picks(&live.current_selection_output(1, &[])),
            vec![(1, 0.50)]
        );

        // After the answer, card 1 is 0.80 and card 4 0.68: card 4 is the pick.
        let fresh = HashMap::from([(1, 0.80), (4, 0.68)]);
        let mut calls = Vec::new();
        let mut predict = |_: &LivePredictionSessionState, inputs: &[ReviewInput]| {
            calls.push(inputs.iter().map(|input| input.card_id).collect::<Vec<_>>());
            Ok(inputs.iter().map(|input| fresh[&input.card_id]).collect())
        };
        let (output, verification) =
            select_with_current_predictions(&mut live, &mut predict, None, &[], |state| {
                Ok(state.current_selection_output(1, &[]))
            })
            .unwrap();
        assert_eq!(picks(&output), vec![(4, 0.68)]);
        // One round of refresh_limit (2) rows: the stale pick, then the next
        // stale card in rank order.
        assert_eq!(calls, vec![vec![1, 4]]);
        assert_eq!((verification.rows, verification.rounds), (2, 1));
        assert!((0..4).all(|slot| live.prediction_is_current(slot)));
        assert_eq!(
            live.candidate(4).unwrap().query_timestamp_seconds,
            live.target_timestamp.seconds
        );
    }

    #[test]
    fn current_picks_are_returned_without_predicting() {
        let seeds: Vec<_> = (1..=4).map(|id| seed(id, 2.0, 0.9, 0.9, 0)).collect();
        let mut live = state(&seeds, LiveOrder::RetrievabilityAscending, 2);
        activate_current(&mut live, &[0.50, 0.55, 0.60, 0.65]);
        live.advance_prediction_epoch();
        refresh_cards(&mut live, &[(1, 0.52), (2, 0.56)]);
        let mut predict =
            |_: &LivePredictionSessionState, _: &[ReviewInput]| -> PyResult<Vec<f64>> {
                panic!("current picks must not be predicted again")
            };
        let (output, verification) =
            select_with_current_predictions(&mut live, &mut predict, None, &[], |state| {
                Ok(state.current_selection_output(2, &[]))
            })
            .unwrap();
        assert_eq!(picks(&output), vec![(1, 0.52), (2, 0.56)]);
        assert_eq!((verification.rows, verification.rounds), (0, 0));
    }

    #[test]
    fn verification_rounds_start_at_the_refresh_limit_and_double_past_it() {
        // Only card 12 is current; every other card's fresh value ranks after it.
        let seeds: Vec<_> = (1..=12).map(|id| seed(id, 2.0, 0.95, 0.95, 0)).collect();
        let mut live = state(&seeds, LiveOrder::RetrievabilityAscending, 3);
        let mut values: Vec<f64> = (1..=11).map(|id| id as f64 / 20.0).collect();
        values.push(0.85);
        activate_current(&mut live, &values);
        live.advance_prediction_epoch();
        refresh_cards(&mut live, &[(12, 0.85)]);
        let mut batches = Vec::new();
        let mut predict = |_: &LivePredictionSessionState, inputs: &[ReviewInput]| {
            batches.push(inputs.iter().map(|input| input.card_id).collect::<Vec<_>>());
            Ok(inputs
                .iter()
                .map(|input| 0.86 + input.card_id as f64 / 1_000.0)
                .collect())
        };
        let (output, verification) =
            select_with_current_predictions(&mut live, &mut predict, None, &[], |state| {
                Ok(state.current_selection_output(1, &[]))
            })
            .unwrap();
        assert_eq!(picks(&output), vec![(12, 0.85)]);
        // The stale pick plus the next stale cards in rank order, in rounds of
        // refresh_limit (3), then 6, then up to 12, of which two cards remain.
        assert_eq!(
            batches,
            vec![vec![1, 2, 3], vec![4, 5, 6, 7, 8, 9], vec![10, 11]]
        );
        assert_eq!((verification.rows, verification.rounds), (11, 3));
    }

    #[test]
    fn verification_extension_skips_caller_exclusions_and_inactive_cards() {
        let seeds: Vec<_> = (1..=6).map(|id| seed(id, 2.0, 0.9, 0.9, 0)).collect();
        let mut live = state(&seeds, LiveOrder::RetrievabilityAscending, 2);
        activate_current(&mut live, &[0.10, 0.20, 0.30, 0.40, 0.50, 0.60]);
        live.advance_prediction_epoch();
        refresh_cards(&mut live, &[(1, 0.10)]);
        live.statuses[2] = CandidateStatus::Excluded;
        let mut batches = Vec::new();
        let mut predict = |_: &LivePredictionSessionState, inputs: &[ReviewInput]| {
            batches.push(inputs.iter().map(|input| input.card_id).collect::<Vec<_>>());
            Ok(inputs
                .iter()
                .map(|input| input.card_id as f64 / 100.0)
                .collect())
        };
        // Picks: card 1 (current) and card 4 (stale). The round's second place
        // goes past card 2 (excluded by the caller) and card 3 (excluded
        // status) to card 5.
        let (output, _) =
            select_with_current_predictions(&mut live, &mut predict, None, &[2], |state| {
                Ok(state.current_selection_output(2, &[2]))
            })
            .unwrap();
        assert_eq!(picks(&output), vec![(4, 0.04), (5, 0.05)]);
        assert_eq!(batches, vec![vec![4, 5]]);
        assert!(!live.prediction_is_current(1));
        assert!(!live.prediction_is_current(2));
        assert!(!live.prediction_is_current(5));
    }

    #[test]
    fn random_picks_are_repredicted_and_still_drawn() {
        let seeds: Vec<_> = (1..=6).map(|id| seed(id, 2.0, 0.9, 0.9, 0)).collect();
        let mut live = state(&seeds, LiveOrder::RetrievabilityAscending, 6);
        activate_current(&mut live, &[0.50, 0.55, 0.60, 0.65, 0.70, 0.75]);
        live.advance_prediction_epoch();
        let before = live
            .mixed_selection_output(2, &[], &[], 1.0, 5489, 7)
            .unwrap();
        assert!(before.selected.iter().all(|value| value.randomly_selected));
        let mut predict = |_: &LivePredictionSessionState, inputs: &[ReviewInput]| {
            Ok(inputs
                .iter()
                .map(|input| 0.30 + input.card_id as f64 / 100.0)
                .collect())
        };
        let (output, verification) =
            select_with_current_predictions(&mut live, &mut predict, None, &[], |state| {
                state.mixed_selection_output(2, &[], &[], 1.0, 5489, 7)
            })
            .unwrap();
        let drawn: Vec<i64> = before.selected.iter().map(|value| value.card_id).collect();
        assert_eq!(
            output
                .selected
                .iter()
                .map(|value| value.card_id)
                .collect::<Vec<_>>(),
            drawn
        );
        for value in &output.selected {
            assert!(value.randomly_selected);
            assert_eq!(value.retrievability, 0.30 + value.card_id as f64 / 100.0);
            assert!(live.prediction_is_current(live.slot_by_card_id[&value.card_id]));
        }
        // The round fills up to refresh_limit (6) with the other stale cards.
        assert_eq!((verification.rows, verification.rounds), (6, 1));
    }

    #[test]
    fn answer_makes_values_stale_and_undo_makes_them_current_again() {
        let seeds: Vec<_> = (1..=4).map(|id| seed(id, 2.0, 0.9, 0.9, 0)).collect();
        let mut live = state(&seeds, LiveOrder::RetrievabilityAscending, 4);
        activate_current(&mut live, &[0.50, 0.55, 0.60, 0.65]);
        let original_predictions = live.predictions.clone();
        let original_order = live.ordered_slots.clone();
        let original_epoch = live.prediction_epoch;

        let mut frame = live.begin_answer_undo(0);
        live.apply_answer(0, &seeds[0].row, true);
        assert_ne!(live.prediction_epoch, original_epoch);
        assert!((0..4).all(|slot| !live.prediction_is_current(slot)));
        // A selection after the answer re-predicts its picks and records them.
        let mut predict = |_: &LivePredictionSessionState, inputs: &[ReviewInput]| {
            Ok(inputs.iter().map(|_| 0.40).collect())
        };
        let (output, _) = select_with_current_predictions(
            &mut live,
            &mut predict,
            Some(&mut frame),
            &[],
            |state| Ok(state.current_selection_output(2, &[])),
        )
        .unwrap();
        assert_eq!(picks(&output), vec![(2, 0.40), (3, 0.40)]);
        let answered_epoch = live.prediction_epoch;

        live.restore_undo(frame).unwrap();
        assert_eq!(live.prediction_epoch, original_epoch);
        assert!((0..4).all(|slot| live.prediction_is_current(slot)));
        assert_eq!(live.predictions, original_predictions);
        assert_eq!(live.ordered_slots, original_order);

        // A later answer never reissues an epoch from before the undo.
        let _frame = live.begin_answer_undo(1);
        live.apply_answer(1, &seeds[1].row, true);
        assert!(live.prediction_epoch > answered_epoch);
    }

    #[test]
    fn undo_recomputes_eligibility_recorded_under_another_retention_extra() {
        // One value makes every card eligible and the other makes none.
        for (target, other) in [(0.9, -0.9), (0.0, 0.9)] {
            let seeds: Vec<_> = (1..=6).map(|id| seed(id, 2.0, target, target, 0)).collect();
            let mut live = state(&seeds, LiveOrder::RetrievabilityAscending, 6);
            activate_current(&mut live, &[0.50, 0.55, 0.60, 0.65, 0.70, 0.75]);
            let original_flags = live.eligibilities.clone();
            let original_order = live.ordered_slots.clone();
            assert_eq!(original_flags, vec![target > 0.0; 6]);

            let mut frame = live.begin_answer_undo(0);
            live.apply_answer(0, &seeds[0].row, true);
            live.set_retention_extra(other, Some(&mut frame)).unwrap();
            // Slot 1 is recorded as a refreshed card, slot 2 as a full
            // candidate, and slot 3 as the first and then the second.
            frame.record_refresh_slot(&live, 1);
            frame.record_slot(&live, 2);
            frame.record_refresh_slot(&live, 3);
            frame.record_slot(&live, 3);
            live.set_retention_extra(0.0, Some(&mut frame)).unwrap();
            let mut inputs = Vec::new();
            live.build_prediction_inputs(&[1, 2, 3], &mut inputs)
                .unwrap();
            live.apply_predictions(&[1, 2, 3], &[0.95, 0.96, 0.97], &inputs);
            live.rebuild_order();

            live.restore_undo(frame).unwrap();
            assert_eq!(live.eligibilities, original_flags);
            assert_eq!(live.ordered_slots, original_order);
        }
    }

    #[test]
    fn a_failed_verification_round_rolls_the_whole_call_back() {
        let seeds: Vec<_> = (1..=4).map(|id| seed(id, 2.0, 0.9, 0.9, 0)).collect();
        let mut live = state(&seeds, LiveOrder::RetrievabilityAscending, 2);
        activate_current(&mut live, &[0.50, 0.55, 0.60, 0.65]);
        let mut frame = live.begin_answer_undo(3);
        live.apply_answer(3, &seeds[3].row, true);
        let observe = |live: &LivePredictionSessionState| {
            (
                live.predictions
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                live.slot_epochs.clone(),
                live.eligibilities.clone(),
                live.statuses.clone(),
                live.ordered_slots.clone(),
                live.prediction_epoch,
                live.retention_extra.to_bits(),
                live.target_day_offset.to_bits(),
                live.target_timestamp,
            )
        };
        let before = observe(&live);
        let records_before = frame.refresh_record_mark();

        // As refresh_live_session does: journal the membership, move to a new
        // target and retention, store the membership's values, then verify.
        let start = live.begin_call(Some(&frame));
        for slot in [1, 2] {
            frame.record_refresh_slot(&live, slot);
            live.journal_slot(slot);
        }
        live.advance_prediction_epoch();
        live.retention_extra = 0.05;
        live.target_day_offset += 0.5;
        live.target_timestamp = v1_target(live.target_timestamp.seconds + 43_200.0);
        let mut inputs = Vec::new();
        live.build_prediction_inputs(&[1, 2], &mut inputs).unwrap();
        live.apply_predictions(&[1, 2], &[0.70, 0.75], &inputs);
        live.recompute_all_eligibilities();
        live.rebuild_order();
        // Card 1 is now picked on its old value, and predicting it fails.
        let mut predict = |_: &LivePredictionSessionState,
                           _: &[ReviewInput]|
         -> PyResult<Vec<f64>> { Err(py_value_error("device lost")) };
        let failed = select_with_current_predictions(
            &mut live,
            &mut predict,
            Some(&mut frame),
            &[],
            |state| Ok(state.current_selection_output(1, &[])),
        );
        assert!(failed.is_err());
        live.roll_back_call(&start, Some(&mut frame));

        assert_eq!(observe(&live), before);
        assert_eq!(frame.refresh_record_mark(), records_before);
        assert!(live.call_journal.is_empty());
    }

    #[test]
    fn replacement_universes_never_reuse_an_epoch() {
        let seeds: Vec<_> = (1..=3).map(|id| seed(id, 2.0, 0.9, 0.9, 0)).collect();
        let mut previous = state(&seeds, LiveOrder::RetrievabilityAscending, 3);
        previous.advance_prediction_epoch();
        previous.advance_prediction_epoch();
        let mut replacement = state(&seeds, LiveOrder::RetrievabilityAscending, 3);
        replacement.continue_epochs_from(&previous);
        assert!(replacement.prediction_epoch > previous.epoch_counter);
        // Undoing the replacement restores the old universe's epochs but keeps
        // the counter, so the next answer gets an epoch never issued before.
        let issued = replacement.epoch_counter;
        let previous_epoch = previous.prediction_epoch;
        replacement.restore_reconciliation_undo_state(previous.into_reconciliation_undo_state());
        assert_eq!(replacement.prediction_epoch, previous_epoch);
        replacement.advance_prediction_epoch();
        assert!(replacement.prediction_epoch > issued);
    }

    #[test]
    fn measured_mostly_full_cutoff_selects_full_rebuild() {
        let seeds = (0..20)
            .map(|card_id| seed(card_id, 2.0, 0.9, 0.9, 0))
            .collect::<Vec<_>>();
        let mut state = state(&seeds, LiveOrder::RetrievabilityAscending, 20);
        activate(&mut state, &[0.5; 20]);
        assert!(!state.update_order_after_refresh(&(0..18).collect::<Vec<_>>(), false));
        assert!(state.update_order_after_refresh(&(0..19).collect::<Vec<_>>(), false));
    }

    #[test]
    fn marked_exclusions_match_hash_reference() {
        let seeds = (0..512)
            .map(|card_id| seed(card_id, 2.0, 0.9, 0.9, (card_id % 31) as u64))
            .collect::<Vec<_>>();
        let mut state = state(&seeds, LiveOrder::RetrievabilityAscending, 512);
        let predictions = (0..512)
            .map(|index| ((index * 257) % 521) as f64 / 521.0)
            .collect::<Vec<_>>();
        activate(&mut state, &predictions);

        for excluded_count in [0usize, 1, 2, 32, 33, 256, 512] {
            let mut excluded = state
                .candidates
                .iter()
                .take(excluded_count)
                .map(|candidate| candidate.card_id)
                .collect::<Vec<_>>();
            excluded.extend([i64::MAX, i64::MAX]);
            let excluded_set = excluded.iter().copied().collect::<HashSet<_>>();
            let expected = state.final_selection(2, &excluded_set);
            let actual = state.final_selection_marked_exclusion(2, &excluded);
            assert_eq!(actual.0, expected.0);
            assert_eq!(actual.1, expected.1);
            assert_eq!(actual.3, expected.3);
            assert_eq!(
                actual
                    .2
                    .iter()
                    .map(|selection| {
                        (
                            selection.card_id,
                            selection.retrievability.to_bits(),
                            selection.target_retrievability.to_bits(),
                        )
                    })
                    .collect::<Vec<_>>(),
                expected
                    .2
                    .iter()
                    .map(|selection| {
                        (
                            selection.card_id,
                            selection.retrievability.to_bits(),
                            selection.target_retrievability.to_bits(),
                        )
                    })
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    #[ignore = "manual 20k-slot full-sort versus partial-merge crossover benchmark"]
    fn benchmark_live_index_crossover() {
        let seeds = (0..20_000)
            .map(|card_id| seed(card_id, 2.0, 0.9, 0.9, (card_id % 31) as u64))
            .collect::<Vec<_>>();
        let mut base = state(&seeds, LiveOrder::RetrievabilityAscending, 20_000);
        let predictions = (0..20_000)
            .map(|index| ((index * 7_919) % 20_011) as f64 / 20_011.0)
            .collect::<Vec<_>>();
        activate(&mut base, &predictions);

        eprintln!("updated_slots,partial_merge_ns,full_rebuild_ns");
        for updated_count in [128usize, 512, 2_048, 4_096, 8_192, 12_000, 16_000, 19_000] {
            let updated = (0..updated_count)
                .map(|index| (index * 37) % 20_000)
                .collect::<Vec<_>>();
            let mut partial = base.clone();
            let mut full = base.clone();
            for (offset, &slot) in updated.iter().enumerate() {
                let prediction = ((offset * 104_729) % 20_021) as f64 / 20_021.0;
                partial.predictions[slot] = prediction;
                partial.eligibilities[slot] = partial.calculate_eligibility(slot);
                full.predictions[slot] = prediction;
                full.eligibilities[slot] = full.calculate_eligibility(slot);
            }
            let partial_start = Instant::now();
            partial.merge_updated_order(&updated);
            let partial_ns = partial_start.elapsed().as_nanos();
            let full_start = Instant::now();
            full.rebuild_order();
            let full_ns = full_start.elapsed().as_nanos();
            assert_eq!(partial.ordered_slots, full.ordered_slots);
            eprintln!("{updated_count},{partial_ns},{full_ns}");
        }
    }

    #[test]
    #[ignore = "manual 20k-slot slice, slot-mark, and hash-set exclusion benchmark"]
    fn benchmark_live_selection_exclusion_crossover() {
        let seeds = (0..20_000)
            .map(|card_id| seed(card_id, 2.0, 0.9, 0.9, (card_id % 31) as u64))
            .collect::<Vec<_>>();
        let mut state = state(&seeds, LiveOrder::RetrievabilityAscending, 8_192);
        let predictions = (0..20_000)
            .map(|index| ((index * 7_919) % 20_011) as f64 / 20_011.0)
            .collect::<Vec<_>>();
        activate(&mut state, &predictions);

        eprintln!("excluded,slice_ns_per_call,mark_ns_per_call,hash_ns_per_call");
        for excluded_count in [
            0usize, 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 256, 512, 1_024, 2_048, 4_096, 8_192,
            12_000, 16_000, 20_000,
        ] {
            let excluded = state
                .candidates
                .iter()
                .take(excluded_count)
                .map(|candidate| candidate.card_id)
                .collect::<Vec<_>>();
            let excluded_set = excluded.iter().copied().collect::<HashSet<_>>();
            let slice_result = state.final_selection_small_exclusion(2, &excluded);
            let mark_result = state.final_selection_marked_exclusion(2, &excluded);
            let hash_result = state.final_selection(2, &excluded_set);
            assert_eq!(slice_result.0, hash_result.0);
            assert_eq!(slice_result.1, hash_result.1);
            assert_eq!(slice_result.3, hash_result.3);
            assert_eq!(mark_result.0, hash_result.0);
            assert_eq!(mark_result.1, hash_result.1);
            assert_eq!(mark_result.3, hash_result.3);
            assert_eq!(
                slice_result
                    .2
                    .iter()
                    .map(|selection| selection.card_id)
                    .collect::<Vec<_>>(),
                hash_result
                    .2
                    .iter()
                    .map(|selection| selection.card_id)
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                mark_result
                    .2
                    .iter()
                    .map(|selection| selection.card_id)
                    .collect::<Vec<_>>(),
                hash_result
                    .2
                    .iter()
                    .map(|selection| selection.card_id)
                    .collect::<Vec<_>>()
            );

            const ITERATIONS: u128 = 200;
            let slice_start = Instant::now();
            for _ in 0..ITERATIONS {
                std::hint::black_box(
                    state.final_selection_small_exclusion(2, std::hint::black_box(&excluded)),
                );
            }
            let slice_ns = slice_start.elapsed().as_nanos() / ITERATIONS;
            let mark_start = Instant::now();
            for _ in 0..ITERATIONS {
                std::hint::black_box(
                    state.final_selection_marked_exclusion(2, std::hint::black_box(&excluded)),
                );
            }
            let mark_ns = mark_start.elapsed().as_nanos() / ITERATIONS;
            let hash_start = Instant::now();
            for _ in 0..ITERATIONS {
                std::hint::black_box(state.final_selection(2, std::hint::black_box(&excluded_set)));
            }
            let hash_ns = hash_start.elapsed().as_nanos() / ITERATIONS;
            eprintln!("{excluded_count},{slice_ns},{mark_ns},{hash_ns}");
        }
    }
}
