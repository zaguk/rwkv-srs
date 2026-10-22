//! Exact raw millisecond/day/endpoint features (stored columns 0..55).
//! Only committed answers advance clocks, counts, activity or endpoint rings.

use std::collections::{BTreeMap, VecDeque};

use anyhow::{bail, Result};
use half::bf16;
use serde::{Deserialize, Serialize};

use super::journal::MapJournal;
use super::normalization::{ANSWER, CARD_GAP, CARD_SPAN, DAY_SPAN, PRESTUDY, QUERY};
use super::query_context_time;
use super::retained::CardMetadata;

const DAY_MS: i64 = 86_400_000;
const TAUS: [f64; 3] = [300.0, 1800.0, 7200.0];

#[derive(Clone, Copy, Debug)]
pub(crate) struct TimingContext {
    pub metadata: CardMetadata,
    pub start_ms: i64,
    pub is_original_first_review: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AnswerObservation {
    pub rating: u8,
    pub duration_ms: i64,
    /// Retained for exact stored-fixture reconstruction; omitted by the model.
    pub scheduler_state: Option<i64>,
}

#[derive(Clone, Debug)]
pub(crate) struct PreparedTiming {
    pub stored: [f32; 55],
    pub day_offset: i64,
    pub first_day_offset: i64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CardAnchors {
    metadata: CardMetadata,
    first_start: i64,
    first_finish: i64,
    last_finish: i64,
    first_days: [i64; 2], // query, answer, from the first retained presentation
    prefix_unknown: bool,
    last_position: u64,
    new_cards_at_last: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Preset {
    last_finish: i64,
    endpoint_durations: VecDeque<i64>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Globals {
    n: u64,
    new_cards: u64,
    previous_finish: Option<i64>,
    previous_ordinal: Option<i64>,
    missing_deck_finish: Option<i64>,
    missing_preset_finish: Option<i64>,
    activity_after: [f64; 3],
    first_days: Option<[i64; 2]>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TimingState {
    rollover_phase_ms: i64,
    cards: BTreeMap<i64, CardAnchors>,
    notes: BTreeMap<i64, i64>,
    decks: BTreeMap<i64, i64>,
    presets: BTreeMap<i64, Preset>,
    days: BTreeMap<i64, [u64; 2]>, // reviews, original new cards
    globals: Globals,
}

mod checkpoint;

pub(crate) struct TimingUndo {
    card: (i64, Option<CardAnchors>),
    note: Option<(i64, Option<i64>)>,
    deck: Option<(i64, Option<i64>)>,
    preset: Option<(i64, Option<Preset>)>,
    day: (i64, Option<[u64; 2]>),
    globals: Globals,
}

pub(crate) struct TimingStage {
    card: (i64, CardAnchors),
    note: Option<(i64, i64)>,
    deck: Option<(i64, i64)>,
    preset: Option<(i64, Preset)>,
    day: (i64, [u64; 2]),
    globals: Globals,
}

#[derive(Default)]
pub(super) struct TimingBatchUndo {
    cards: MapJournal<i64, CardAnchors>,
    notes: MapJournal<i64, i64>,
    decks: MapJournal<i64, i64>,
    presets: MapJournal<i64, Preset>,
    days: MapJournal<i64, [u64; 2]>,
    globals: Option<Globals>,
}

impl TimingBatchUndo {
    pub fn record(&mut self, undo: TimingUndo) {
        self.cards.record(undo.card);
        if let Some(entry) = undo.note {
            self.notes.record(entry);
        }
        if let Some(entry) = undo.deck {
            self.decks.record(entry);
        }
        if let Some(entry) = undo.preset {
            self.presets.record(entry);
        }
        self.days.record(undo.day);
        self.globals.get_or_insert(undo.globals);
    }

    pub fn restore(self, state: &mut TimingState) {
        self.cards.restore(&mut state.cards);
        self.notes.restore(&mut state.notes);
        self.decks.restore(&mut state.decks);
        self.presets.restore(&mut state.presets);
        self.days.restore(&mut state.days);
        if let Some(globals) = self.globals {
            state.globals = globals;
        }
    }
}

fn milliseconds_between(later: i64, earlier: i64) -> i128 {
    i128::from(later) - i128::from(earlier)
}

fn gap(clock: i64, previous: Option<i64>, query: bool) -> (f64, bool) {
    match previous {
        Some(previous) => {
            let delta = milliseconds_between(clock, previous);
            (delta.max(0) as f64 / 1000.0, query || delta >= 0)
        }
        None => (0.0, false),
    }
}

fn temporal(value: f64) -> f32 {
    // Timestamp overlays explicitly pass through FP32 before storage BF16.
    bf16::from_f32(value as f32).to_f32()
}

fn base(value: f64) -> f32 {
    // The reference converts its float64 NumPy base columns through float32
    // when constructing a Torch BF16 tensor. Do not use half::from_f64 here:
    // its conversion can also discard low mantissa bits before tie-breaking.
    temporal(value)
}

fn phase(seconds: f64) -> (f64, f64) {
    let angle = seconds.rem_euclid(86_400.0) * (2.0 * std::f64::consts::PI / 86_400.0);
    (angle.sin(), angle.cos())
}

impl TimingState {
    pub(super) fn rollover_phase_ms(&self) -> i64 {
        self.rollover_phase_ms
    }

    pub(crate) fn new(rollover_phase_ms: i64) -> Result<Self> {
        if !(0..DAY_MS).contains(&rollover_phase_ms) {
            bail!("invalid V5o rollover phase");
        }
        Ok(Self {
            rollover_phase_ms,
            cards: BTreeMap::new(),
            notes: BTreeMap::new(),
            decks: BTreeMap::new(),
            presets: BTreeMap::new(),
            days: BTreeMap::new(),
            globals: Globals::default(),
        })
    }

    fn day(&self, timestamp: i64) -> i64 {
        milliseconds_between(timestamp, self.rollover_phase_ms).div_euclid(i128::from(DAY_MS))
            as i64
    }

    pub(crate) fn live_card_anchor(&self, card_id: i64) -> Result<(CardMetadata, i64)> {
        self.cards
            .get(&card_id)
            .map(|card| (card.metadata, card.last_finish))
            .ok_or_else(|| anyhow::anyhow!("V5o Live candidate requires retained answer state"))
    }

    pub(crate) fn query(&self, context: TimingContext) -> Result<PreparedTiming> {
        self.prepare(context, None)
    }

    pub(crate) fn answer(
        &self,
        context: TimingContext,
        answer: AnswerObservation,
    ) -> Result<PreparedTiming> {
        self.prepare(context, Some(answer))
    }

    fn prepare(
        &self,
        context: TimingContext,
        observation: Option<AnswerObservation>,
    ) -> Result<PreparedTiming> {
        let metadata = context.metadata;
        let card = self.cards.get(&metadata.card_id);
        if metadata.card_id < 0
            || card.is_some_and(|c| c.metadata != metadata)
            || (context.is_original_first_review && card.is_some())
        {
            bail!("V5o timing metadata or first-review boundary disagrees with committed state");
        }
        let query = observation.is_none();
        let clock = if query {
            query_context_time(context.start_ms, self.globals.previous_finish)
        } else {
            context.start_ms
        };
        let family = usize::from(!query);
        let day = self.day(clock);
        let origin = self.globals.first_days.map_or(day, |days| days[family]);
        let day_offset = day - origin;
        let first_day_offset = card.map_or(day, |card| card.first_days[family]) - origin;
        if i32::try_from(day_offset).is_err() || i32::try_from(first_day_offset).is_err() {
            bail!("V5o calendar context exceeds signed-32-bit reference range");
        }
        let prefix_unknown = card.map_or(!context.is_original_first_review, |card| {
            card.prefix_unknown
        });
        let partial_first = card.is_none() && !context.is_original_first_review;
        let card_previous = card.map(|card| card.last_finish);
        let (card_gap, card_valid) = gap(clock, card_previous, query);
        let (card_span, span_valid) = gap(clock, card.map(|card| card.first_finish), query);
        let note_previous = metadata
            .note_id
            .map_or(card_previous, |id| self.notes.get(&id).copied());
        let deck_previous = metadata
            .deck_id
            .map_or(self.globals.missing_deck_finish, |id| {
                self.decks.get(&id).copied()
            });
        let preset_previous = metadata
            .preset_id
            .map_or(self.globals.missing_preset_finish, |id| {
                self.presets.get(&id).map(|p| p.last_finish)
            });
        let gaps = [
            note_previous,
            deck_previous,
            preset_previous,
            self.globals.previous_finish,
        ]
        .map(|previous| gap(clock, previous, query));
        let mut out = [0.0_f32; 55];
        let elapsed_days = card.map_or(
            if context.is_original_first_review {
                -1
            } else {
                0
            },
            |card| (day - self.day(card.last_finish)).max(0),
        );
        out[0] = if partial_first {
            0.0
        } else {
            base(
                ((if elapsed_days == -1 {
                    0.0
                } else {
                    (1.0 + 1e-5 + elapsed_days as f64).ln()
                }) - 1.51)
                    / 1.62,
            )
        };
        out[1] =
            if prefix_unknown {
                0.0
            } else {
                base(DAY_SPAN.scale(
                    card.map_or(0, |card| (day - self.day(card.first_finish)).max(0)) as f64,
                ))
            };
        let (sin, cos) = phase(card_gap);
        out[2..5].copy_from_slice(&[
            temporal(CARD_GAP.scale(card_gap)),
            temporal(sin),
            temporal(cos),
        ]);
        let (sin, cos) = phase(card_span);
        out[5..8].copy_from_slice(&[
            temporal(CARD_SPAN.scale(card_span)),
            temporal(sin),
            temporal(cos),
        ]);
        if let Some(answer) = observation {
            if !(1..=4).contains(&answer.rating) || answer.duration_ms < 0 {
                bail!("invalid V5o answer observation");
            }
            out[8] = base(((10.0 + answer.duration_ms as f64).ln() - 8.9) / 1.07);
            out[8 + answer.rating as usize] = 1.0;
            out[22] = base(answer.scheduler_state.map_or(0.0, |s| s as f64 - 2.0));
        }
        out[13] = f32::from(metadata.note_id.is_none());
        out[14] = f32::from(metadata.deck_id.is_none());
        out[15] = f32::from(metadata.preset_id.is_none());
        let user_day_gap = self
            .globals
            .previous_finish
            .map_or(0, |previous| (day - self.day(previous)).max(0));
        out[16] = base((std::f64::consts::E + user_day_gap as f64).ln().ln());
        out[17] = base((day_offset.rem_euclid(7) as f64 - 3.0) / 3.0);
        let diff_new = card.map_or(0, |card| self.globals.new_cards - card.new_cards_at_last);
        let diff_reviews = card.map_or(0, |card| self.globals.n - card.last_position - 1);
        out[18] = base(((3.0 + diff_new as f64).ln() - 2.945) / 2.011);
        out[19] = base(((3.0 + diff_reviews as f64).ln() - 4.64) / 2.59);
        let counts = self.days.get(&day).copied().unwrap_or_default();
        out[20] = base(
            ((3.0 + (counts[1] + u64::from(context.is_original_first_review)) as f64).ln() - 2.55)
                / 1.41,
        );
        out[21] = base(((3.0 + counts[0] as f64).ln() - 4.59) / 1.30);
        out[23] = f32::from(query);
        out[24] = f32::from(card_valid);
        out[25] = f32::from(span_valid);
        let offset = if query { 26 } else { 35 };
        let normalization = if query { QUERY } else { ANSWER };
        for i in 0..4 {
            out[offset + i] = temporal(normalization[i].scale(gaps[i].0));
            out[44 + i] = f32::from(gaps[i].1);
        }
        for i in 0..3 {
            let activity = self.globals.activity_after[i] * (-gaps[3].0 / TAUS[i]).exp();
            out[offset + 4 + i] = temporal(normalization[4 + i].scale(activity));
        }
        let within_day = milliseconds_between(clock, self.rollover_phase_ms)
            .rem_euclid(i128::from(DAY_MS)) as f64;
        let angle = within_day * (2.0 * std::f64::consts::PI / DAY_MS as f64);
        out[offset + 7] = temporal(angle.sin());
        out[offset + 8] = temporal(angle.cos());
        let first_start = card.map_or(context.start_ms, |c| c.first_start);
        let prestudy = metadata.card_creation_ms.filter(|creation| {
            *creation >= 946_684_800_000
                && *creation <= first_start
                && first_start < 4_102_444_800_000
        });
        out[48] = temporal(PRESTUDY.scale(prestudy.map_or(0.0, |creation| {
            milliseconds_between(first_start, creation) as f64 / 1000.0
        })));
        out[49] = f32::from(prestudy.is_some());
        if prefix_unknown {
            for index in [5, 6, 7, 25, 48, 49] {
                out[index] = 0.0;
            }
        }
        if partial_first {
            for index in [2, 3, 4, 24] {
                out[index] = 0.0;
            }
        }
        if let Some(answer) = observation {
            let duration = answer.duration_ms;
            if duration > 0 && duration % 1000 == 0 {
                out[50] = 1.0;
                if let Some(preset) = metadata.preset_id.and_then(|id| self.presets.get(&id)) {
                    let ring = &preset.endpoint_durations;
                    let seconds = duration / 1000;
                    out[51] = temporal(
                        ring.iter().rev().take(5).filter(|d| **d == seconds).count() as f64 / 5.0,
                    );
                    out[52] = temporal(ring.len().min(5) as f64 / 5.0);
                    out[53] =
                        temporal(ring.iter().filter(|d| **d == seconds).count() as f64 / 25.0);
                    out[54] = temporal(ring.len() as f64 / 25.0);
                }
            }
        }
        if out.iter().any(|value| !value.is_finite()) {
            bail!("non-finite V5o timing feature");
        }
        Ok(PreparedTiming {
            stored: out,
            day_offset,
            first_day_offset,
        })
    }

    pub(crate) fn stage_answer(
        &self,
        context: TimingContext,
        observation: AnswerObservation,
        finish_ms: i64,
        source_ordinal: i64,
    ) -> Result<TimingStage> {
        self.answer(context, observation)?;
        if milliseconds_between(finish_ms, context.start_ms) != i128::from(observation.duration_ms)
            || self.globals.previous_finish.is_some_and(|p| finish_ms < p)
            || (self.globals.previous_finish == Some(finish_ms)
                && self
                    .globals
                    .previous_ordinal
                    .is_some_and(|p| source_ordinal <= p))
            || self.globals.n >= i64::MAX as u64
        {
            bail!("invalid V5o completion ordering, duration or count");
        }
        let metadata = context.metadata;
        let current_days = [
            self.day(query_context_time(
                context.start_ms,
                self.globals.previous_finish,
            )),
            self.day(context.start_ms),
        ];
        let mut globals = self.globals.clone();
        globals.new_cards += u64::from(context.is_original_first_review);
        let mut card = self
            .cards
            .get(&metadata.card_id)
            .cloned()
            .unwrap_or(CardAnchors {
                metadata,
                first_start: context.start_ms,
                first_finish: finish_ms,
                last_finish: finish_ms,
                first_days: current_days,
                prefix_unknown: !context.is_original_first_review,
                last_position: globals.n,
                new_cards_at_last: globals.new_cards,
            });
        card.last_finish = finish_ms;
        card.last_position = globals.n;
        card.new_cards_at_last = globals.new_cards;
        let mut preset = metadata
            .preset_id
            .map(|id| (id, self.presets.get(&id).cloned().unwrap_or_default()));
        let (gap, _) = gap(context.start_ms, globals.previous_finish, false);
        let duration_seconds = observation.duration_ms as f64 / 1000.0;
        for (i, tau) in TAUS.iter().enumerate() {
            let before = globals.activity_after[i] * (-gap / tau).exp();
            globals.activity_after[i] = before * (-duration_seconds / tau).exp() + 1.0;
        }
        if let Some((_, preset)) = &mut preset {
            let duration = observation.duration_ms;
            if duration > 0
                && duration % 1000 == 0
                && globals.previous_finish.is_some_and(|previous| {
                    milliseconds_between(context.start_ms, previous) >= 1000
                })
            {
                if preset.endpoint_durations.len() == 25 {
                    preset.endpoint_durations.pop_front();
                }
                preset.endpoint_durations.push_back(duration / 1000);
            }
            preset.last_finish = finish_ms;
        }
        if metadata.deck_id.is_none() {
            globals.missing_deck_finish = Some(finish_ms);
        }
        if metadata.preset_id.is_none() {
            globals.missing_preset_finish = Some(finish_ms);
        }
        globals.first_days.get_or_insert(current_days);
        globals.previous_finish = Some(finish_ms);
        globals.previous_ordinal = Some(source_ordinal);
        globals.n += 1;
        let day = self.day(finish_ms);
        let mut counts = self.days.get(&day).copied().unwrap_or_default();
        counts[0] += 1;
        counts[1] += u64::from(context.is_original_first_review);
        Ok(TimingStage {
            card: (metadata.card_id, card),
            note: metadata.note_id.map(|id| (id, finish_ms)),
            deck: metadata.deck_id.map(|id| (id, finish_ms)),
            preset,
            day: (day, counts),
            globals,
        })
    }

    pub(crate) fn publish(&mut self, stage: TimingStage) -> TimingUndo {
        TimingUndo {
            card: (stage.card.0, self.cards.insert(stage.card.0, stage.card.1)),
            note: stage
                .note
                .map(|(id, value)| (id, self.notes.insert(id, value))),
            deck: stage
                .deck
                .map(|(id, value)| (id, self.decks.insert(id, value))),
            preset: stage
                .preset
                .map(|(id, value)| (id, self.presets.insert(id, value))),
            day: (stage.day.0, self.days.insert(stage.day.0, stage.day.1)),
            globals: std::mem::replace(&mut self.globals, stage.globals),
        }
    }

    pub(crate) fn commit(
        &mut self,
        context: TimingContext,
        observation: AnswerObservation,
        finish_ms: i64,
        source_ordinal: i64,
    ) -> Result<TimingUndo> {
        let stage = self.stage_answer(context, observation, finish_ms, source_ordinal)?;
        Ok(self.publish(stage))
    }

    pub(crate) fn undo(&mut self, undo: TimingUndo) {
        fn restore<K: Ord, V>(map: &mut BTreeMap<K, V>, key: K, value: Option<V>) {
            match value {
                Some(value) => {
                    map.insert(key, value);
                }
                None => {
                    map.remove(&key);
                }
            }
        }
        restore(&mut self.cards, undo.card.0, undo.card.1);
        if let Some((id, value)) = undo.note {
            restore(&mut self.notes, id, value);
        }
        if let Some((id, value)) = undo.deck {
            restore(&mut self.decks, id, value);
        }
        if let Some((id, value)) = undo.preset {
            restore(&mut self.presets, id, value);
        }
        restore(&mut self.days, undo.day.0, undo.day.1);
        self.globals = undo.globals;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_features_use_reference_float32_then_bfloat16_rounding() {
        // Fabricated BF16 midpoints, verified against the reference's
        // float64 -> torch.bfloat16 conversion. The tiny offsets exercise
        // double rounding; larger offsets must preserve the sticky bits.
        let even_midpoint = 1.00390625_f64;
        let odd_midpoint = 1.01171875_f64;
        let ulp = 2.0_f64.powi(-23);
        let tiny = 2.0_f64.powi(-30);
        for sign in [-1.0, 1.0] {
            for (value, expected) in [
                (even_midpoint, 1.0_f32),
                (even_midpoint + ulp, 1.0078125),
                (even_midpoint + tiny, 1.0),
                (even_midpoint - ulp, 1.0),
                (odd_midpoint, 1.015625),
                (odd_midpoint - tiny, 1.015625),
                (odd_midpoint - ulp, 1.0078125),
            ] {
                assert_eq!(base(sign * value), sign as f32 * expected);
            }
        }
        for value in [0.0_f64, -0.0] {
            assert_eq!(base(value).to_bits(), (value as f32).to_bits());
        }
    }

    fn context(card: i64, start: i64, first: bool) -> TimingContext {
        TimingContext {
            metadata: CardMetadata {
                card_id: card,
                note_id: Some(100),
                deck_id: Some(200),
                preset_id: Some(300),
                card_creation_ms: Some(1_699_999_000_000),
            },
            start_ms: start,
            is_original_first_review: first,
        }
    }

    fn observation(duration: i64) -> AnswerObservation {
        AnswerObservation {
            rating: 3,
            duration_ms: duration,
            scheduler_state: Some(2),
        }
    }

    #[test]
    fn query_uses_protected_clock_and_cannot_read_answer_observations() {
        let mut state = TimingState::new(0).unwrap();
        let t = 1_700_000_000_000;
        state
            .commit(context(1, t, true), observation(1000), t + 1000, 0)
            .unwrap();
        let before = state.clone();
        let short = state.query(context(1, t + 2000, false)).unwrap();
        let later_short = state.query(context(1, t + 300_999, false)).unwrap();
        assert_eq!(short.stored, later_short.stored);
        let exact = state.query(context(1, t + 301_000, false)).unwrap();
        assert_ne!(short.stored[2], exact.stored[2]);
        assert_eq!(&short.stored[8..13], &[0.0; 5]);
        assert_eq!(&short.stored[50..55], &[0.0; 5]);
        let altered = AnswerObservation {
            rating: 1,
            duration_ms: 90_000,
            scheduler_state: Some(999),
        };
        state.answer(context(1, t + 2000, false), altered).unwrap();
        assert_eq!(
            short.stored,
            state.query(context(1, t + 2000, false)).unwrap().stored
        );
        assert_eq!(state, before);
    }

    #[test]
    fn overlap_validity_differs_but_the_query_keeps_exact_committed_anchor() {
        let mut state = TimingState::new(0).unwrap();
        let t = 1_700_000_000_000;
        state
            .commit(context(1, t, true), observation(1000), t + 1000, 0)
            .unwrap();
        let query = state.query(context(1, t + 500, false)).unwrap();
        let answer = state
            .answer(context(1, t + 500, false), observation(1000))
            .unwrap();
        assert_eq!(query.stored[24], 1.0);
        assert_eq!(answer.stored[24], 0.0);
        assert_eq!(query.stored[47], 1.0);
        assert_eq!(answer.stored[47], 0.0);
        assert_eq!(&query.stored[35..44], &[0.0; 9]);
        assert_eq!(&answer.stored[26..35], &[0.0; 9]);
    }

    #[test]
    fn prefix_anchors_neutralize_lifetime_context_but_keep_later_intervals() {
        let mut state = TimingState::new(0).unwrap();
        let t = 1_700_000_000_000;
        let anchor = state
            .answer(context(1, t, false), observation(1000))
            .unwrap();
        for index in [0, 1, 2, 3, 4, 5, 6, 7, 24, 25, 48, 49] {
            assert_eq!(anchor.stored[index], 0.0);
        }
        state
            .commit(context(1, t, false), observation(1000), t + 1000, 0)
            .unwrap();
        let mature = state.query(context(1, t + DAY_MS, false)).unwrap();
        for index in [1, 5, 6, 7, 25, 48, 49] {
            assert_eq!(mature.stored[index], 0.0);
        }
        assert_eq!(mature.stored[24], 1.0);
        assert_ne!(mature.stored[2], 0.0);
        assert_eq!(state.globals.new_cards, 0);
    }

    #[test]
    fn endpoint_is_preset_local_bounded_and_undoable() {
        let mut state = TimingState::new(0).unwrap();
        let t = 1_700_000_000_000;
        state
            .commit(context(1, t, true), observation(1000), t + 1000, 0)
            .unwrap();
        for i in 1..=30 {
            let start = t + i * 3000;
            let before = state.clone();
            let undo = state
                .commit(context(1, start, false), observation(1000), start + 1000, i)
                .unwrap();
            let after = state.clone();
            state.undo(undo);
            assert_eq!(state, before);
            state
                .commit(context(1, start, false), observation(1000), start + 1000, i)
                .unwrap();
            assert_eq!(state, after);
        }
        let prepared = state
            .answer(context(1, t + 100_000, false), observation(1000))
            .unwrap();
        assert_eq!(&prepared.stored[50..55], &[1.0; 5]);
        assert_eq!(state.presets[&300].endpoint_durations.len(), 25);
        let mut unknown = context(2, t + 101_000, true);
        unknown.metadata.preset_id = None;
        assert_eq!(
            &state.answer(unknown, observation(1000)).unwrap().stored[50..55],
            &[1.0, 0.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn later_overlaps_do_not_move_calendar_origin_and_bad_commits_are_atomic() {
        let mut state = TimingState::new(0).unwrap();
        let t = DAY_MS * 20_000;
        state
            .commit(context(1, t, true), observation(1000), t + 1000, 0)
            .unwrap();
        let earlier = context(2, t - 1000, true);
        let prepared = state.answer(earlier, observation(3000)).unwrap();
        assert_eq!(prepared.day_offset, -1);
        state
            .commit(earlier, observation(3000), t + 2000, 1)
            .unwrap();
        assert_eq!(
            state
                .query(context(1, t + DAY_MS, false))
                .unwrap()
                .day_offset,
            1
        );
        let before = state.clone();
        for (ctx, end, ordinal) in [
            (context(1, t + 3000, true), t + 4000, 2),
            (context(3, t + 1000, true), t + 2000, 1),
            (context(3, t + 3000, true), t + 9000, 2),
        ] {
            assert!(state.commit(ctx, observation(1000), end, ordinal).is_err());
            assert_eq!(state, before);
        }
    }
}
