//! Causal retained-history summaries (stored columns 55..149).
//!
//! Queries are observational. Answers prepare only the touched card, note,
//! deck and global records before publication; undo does not clone the history.
//! Catalog membership is independent of optional hierarchy/creation metadata.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use super::journal::MapJournal;
use super::query_context_time;

pub(crate) const HISTORY_WIDTH: usize = 94;
const DAY_MS: i64 = 86_400_000;
const TAUS: [f64; 6] = [300.0, 1800.0, 7200.0, 300.0, 1800.0, 7200.0];

fn count_feature(n: u64) -> f64 {
    (n as f64).ln_1p() / 100.0_f64.ln_1p()
}

fn gap_feature(later: i64, earlier: i64) -> f64 {
    ((i128::from(later) - i128::from(earlier)).max(0) as f64 / 1000.0).ln_1p()
        / 86_400.0_f64.ln_1p()
}

fn support(n: u64) -> f64 {
    n.min(32) as f64 / 32.0
}

fn alpha(half_life: f64) -> f64 {
    1.0 - 2.0_f64.powf(-1.0 / half_life)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CardMetadata {
    pub card_id: i64,
    pub note_id: Option<i64>,
    pub deck_id: Option<i64>,
    #[serde(default)]
    pub preset_id: Option<i64>,
    pub card_creation_ms: Option<i64>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RetainedAnswer {
    pub card_id: i64,
    pub start_ms: i64,
    pub finish_ms: i64,
    pub source_ordinal: i64,
    pub rating: u8,
    /// Recording observation, distinct from the exact start/finish duration.
    /// Missing/non-finite observations contribute no duration moments.
    pub duration_ms: Option<f64>,
    pub is_original_first_review: bool,
    pub interval_known: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Moments {
    n: u64,
    slow: f64,
    fast: f64,
    variance: f64,
}

impl Moments {
    fn update(&mut self, x: f64) {
        if self.n == 0 {
            self.slow = x;
            self.fast = x;
        } else {
            let slow = alpha(10.0);
            let delta = x - self.slow;
            // Match v5o_summary_features._moment_update, which produced the
            // original evaluation inputs. A weighted-sum rewrite can create
            // nonzero trends/variance for constant observations even in BF16.
            self.variance = (1.0 - slow) * (self.variance + slow * delta * delta);
            self.slow += slow * delta;
            self.fast += alpha(3.0) * (x - self.fast);
        }
        self.n += 1;
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Scope {
    again_n: u64,
    again: f64,
    pass_n: u64,
    pass: f64,
    record_n: u64,
    record: [f64; 3],
    rating_n: u64,
    ratings: [f64; 4],
    pass_rating_n: u64,
}

impl Scope {
    fn update(&mut self, rating: u8, duration: Option<f64>, alpha: f64) {
        if let Some(duration) = duration.filter(|d| d.is_finite() && *d >= 0.0) {
            let flags = [
                duration == 0.0,
                duration == 60_000.0,
                duration > 0.0 && duration % 1000.0 == 0.0,
            ];
            for (mean, flag) in self.record.iter_mut().zip(flags) {
                let x = f64::from(flag);
                *mean = if self.record_n == 0 {
                    x
                } else {
                    *mean + alpha * (x - *mean)
                };
            }
            self.record_n += 1;
            if duration > 0.0 && duration <= 600_000.0 {
                let x = (duration / 1000.0).ln_1p() / 60.0_f64.ln_1p();
                let (n, mean) = if rating == 1 {
                    (&mut self.again_n, &mut self.again)
                } else {
                    (&mut self.pass_n, &mut self.pass)
                };
                *mean = if *n == 0 {
                    x
                } else {
                    *mean + alpha * (x - *mean)
                };
                *n += 1;
            }
        }
        for (index, mean) in self.ratings.iter_mut().enumerate() {
            let x = f64::from(rating as usize == index + 1);
            *mean = if self.rating_n == 0 {
                x
            } else {
                *mean + alpha * (x - *mean)
            };
        }
        self.rating_n += 1;
        self.pass_rating_n += u64::from(rating != 1);
    }

    fn features(&self, card_pass: &Moments) -> [f64; 17] {
        let contrast = if self.again_n > 0 && self.pass_n > 0 {
            self.again - self.pass
        } else {
            0.0
        };
        let relative = if card_pass.n > 0 && self.pass_n > 0 {
            card_pass.slow - self.pass
        } else {
            0.0
        };
        let pass_mass = self.ratings[1..].iter().sum::<f64>();
        let hard_pass = if self.pass_rating_n > 0 && pass_mass > 0.0 {
            self.ratings[1] / pass_mass
        } else {
            0.0
        };
        [
            self.again,
            self.pass,
            contrast,
            relative,
            self.record[0],
            self.record[1],
            self.record[2],
            support(self.again_n),
            support(self.pass_n),
            support(self.record_n),
            self.ratings[0],
            self.ratings[1],
            self.ratings[2],
            self.ratings[3],
            hard_pass,
            support(self.rating_n),
            support(self.pass_rating_n),
        ]
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Card {
    n: u64,
    failures: u64,
    previous_rating: u8,
    streak: i64,
    recent: [f64; 2],
    successful_interval: Option<f64>,
    all_duration: Moments,
    pass_duration: Moments,
    days: BTreeMap<i64, [u64; 3]>,
    last_finish: Option<i64>,
    last_again: Option<i64>,
    position: Option<u64>,
    note_snapshot: [u64; 3],
}

impl Card {
    /// The day map remains owned by the committed card until publication.
    /// Spell out every field so adding a summary requires updating staging.
    fn clone_summaries(&self) -> Self {
        Self {
            n: self.n,
            failures: self.failures,
            previous_rating: self.previous_rating,
            streak: self.streak,
            recent: self.recent,
            successful_interval: self.successful_interval,
            all_duration: self.all_duration.clone(),
            pass_duration: self.pass_duration.clone(),
            days: BTreeMap::new(),
            last_finish: self.last_finish,
            last_again: self.last_again,
            position: self.position,
            note_snapshot: self.note_snapshot,
        }
    }
}

fn restore_day(
    cards: &mut BTreeMap<i64, Card>,
    card_id: i64,
    day: i64,
    previous: Option<[u64; 3]>,
) {
    let card = cards
        .get_mut(&card_id)
        .expect("a journaled retained card exists until its summaries are restored");
    match previous {
        Some(counts) => {
            card.days.insert(day, counts);
        }
        None => {
            card.days.remove(&day);
        }
    }
}

fn restore_card(cards: &mut BTreeMap<i64, Card>, card_id: i64, previous: Option<Card>) {
    match previous {
        Some(mut previous) => {
            debug_assert!(previous.days.is_empty());
            let current = cards
                .get_mut(&card_id)
                .expect("a journaled retained card exists until rollback");
            previous.days = std::mem::take(&mut current.days);
            cards.insert(card_id, previous);
        }
        None => {
            cards.remove(&card_id);
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Note {
    counts: [u64; 3],
    last: BTreeMap<i64, u64>,
    latest: Option<i64>,
    latest_rating: u8,
    /// Sorted by the explicit creation identity, not by opaque card_id.
    active_creation: BTreeSet<(i64, i64)>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Globals {
    n: u64,
    failures: u64,
    previous_finish: Option<i64>,
    previous_ordinal: Option<i64>,
    activity: [f64; 6],
    scope: Scope,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RetainedHistoryState {
    catalog: BTreeMap<i64, CardMetadata>,
    catalog_creation: BTreeSet<(i64, i64)>,
    rollover_phase_ms: i64,
    cards: BTreeMap<i64, Card>,
    notes: BTreeMap<i64, Note>,
    decks: BTreeMap<i64, Scope>,
    globals: Globals,
}

mod checkpoint;

/// Internal touched-entry journal. The owning runtime must preserve LIFO order.
pub(crate) struct RetainedUndo {
    added_metadata: Option<CardMetadata>,
    // Fixed summaries only; historical day keys stay in the committed card.
    card: (i64, Option<Card>),
    day: (i64, Option<[u64; 3]>),
    note: Option<(i64, Option<Note>)>,
    deck: Option<(i64, Option<Scope>)>,
    globals: Globals,
}

/// A detached successor for the touched records. The owning runtime validates
/// its publication token before installing this together with neural state.
pub(crate) struct RetainedStage {
    added_metadata: Option<CardMetadata>,
    card: (i64, Card),
    day: (i64, Option<[u64; 3]>, [u64; 3]),
    note: Option<(i64, Note)>,
    deck: Option<(i64, Scope)>,
    globals: Globals,
}

#[derive(Default)]
pub(super) struct RetainedBatchUndo {
    added_metadata: Vec<CardMetadata>,
    cards: MapJournal<i64, Card>,
    days: MapJournal<(i64, i64), [u64; 3]>,
    notes: MapJournal<i64, Note>,
    decks: MapJournal<i64, Scope>,
    globals: Option<Globals>,
}

impl RetainedBatchUndo {
    pub fn record(&mut self, undo: RetainedUndo) {
        if let Some(metadata) = undo.added_metadata {
            self.added_metadata.push(metadata);
        }
        // A card absent before the batch is removed wholesale on rollback.
        // Only cards present before the batch need nested first-before keys.
        let restore_days = self
            .cards
            .first_before(&undo.card.0)
            .unwrap_or(&undo.card.1)
            .is_some();
        if restore_days {
            self.days.record(((undo.card.0, undo.day.0), undo.day.1));
        }
        self.cards.record(undo.card);
        if let Some(entry) = undo.note {
            self.notes.record(entry);
        }
        if let Some(entry) = undo.deck {
            self.decks.record(entry);
        }
        self.globals.get_or_insert(undo.globals);
    }

    pub fn restore(self, state: &mut RetainedHistoryState) {
        for metadata in self.added_metadata {
            state.remove_added_metadata(metadata);
        }
        // Restore nested keys before replacing/removing the enclosing card.
        // Repeated touches keep only each day's first-before count, even when
        // the batch revisits a day or introduces a previously absent card.
        for ((card, day), previous) in self.days.into_entries() {
            restore_day(&mut state.cards, card, day, previous);
        }
        for (card, previous) in self.cards.into_entries() {
            restore_card(&mut state.cards, card, previous);
        }
        self.notes.restore(&mut state.notes);
        self.decks.restore(&mut state.decks);
        if let Some(globals) = self.globals {
            state.globals = globals;
        }
    }
}

impl RetainedHistoryState {
    pub(crate) fn new(
        catalog: impl IntoIterator<Item = CardMetadata>,
        rollover_phase_ms: i64,
    ) -> Result<Self> {
        if !(0..DAY_MS).contains(&rollover_phase_ms) {
            bail!("V5o rollover_phase_ms must be in [0, 86400000)");
        }
        let mut entries = BTreeMap::new();
        let mut known_creation = BTreeSet::new();
        for metadata in catalog {
            if metadata.card_id < 0 || entries.insert(metadata.card_id, metadata).is_some() {
                bail!("V5o retained catalog contains an invalid or duplicate card_id");
            }
            if let (Some(note), Some(creation)) = (metadata.note_id, metadata.card_creation_ms) {
                if !known_creation.insert((note, creation)) {
                    bail!("V5o sibling catalog has ambiguous creation identities");
                }
            }
        }
        Ok(Self {
            catalog: entries,
            catalog_creation: known_creation,
            rollover_phase_ms,
            cards: BTreeMap::new(),
            notes: BTreeMap::new(),
            decks: BTreeMap::new(),
            globals: Globals::default(),
        })
    }

    pub(crate) fn contains_card(&self, card: i64) -> bool {
        self.catalog.contains_key(&card)
    }

    pub(crate) fn metadata(&self, card: i64) -> Result<CardMetadata> {
        self.catalog
            .get(&card)
            .copied()
            .context("V5o absent/deleted card is outside the retained catalog")
    }

    pub(crate) fn has_answer(&self, card: i64) -> bool {
        self.cards.contains_key(&card)
    }

    fn validate_metadata(&self, metadata: CardMetadata) -> Result<()> {
        if metadata.card_id < 0 {
            bail!("V5o card_id must be nonnegative");
        }
        if let Some(existing) = self.catalog.get(&metadata.card_id) {
            if *existing != metadata {
                bail!("V5o metadata change requires explicit catalog reconciliation");
            }
        } else if let (Some(note), Some(creation)) = (metadata.note_id, metadata.card_creation_ms) {
            if self.catalog_creation.contains(&(note, creation)) {
                bail!("V5o sibling catalog has ambiguous creation identities");
            }
        }
        Ok(())
    }

    fn remove_added_metadata(&mut self, metadata: CardMetadata) {
        self.catalog.remove(&metadata.card_id);
        if let (Some(note), Some(creation)) = (metadata.note_id, metadata.card_creation_ms) {
            self.catalog_creation.remove(&(note, creation));
        }
    }

    fn day(&self, timestamp: i64) -> i64 {
        // Widen before subtracting; the quotient always fits i64.
        ((i128::from(timestamp) - i128::from(self.rollover_phase_ms))
            .div_euclid(i128::from(DAY_MS))) as i64
    }

    fn metadata_features(
        &self,
        metadata: CardMetadata,
        note: Option<&Note>,
        latest: Option<i64>,
    ) -> [f64; 6] {
        let mut out = [9.0, 0.0, 0.0, 0.0, 9.0, 0.0];
        let (Some(_), Some(creation)) = (metadata.note_id, metadata.card_creation_ms) else {
            return out;
        };
        let mut available = note.map(|n| n.active_creation.clone()).unwrap_or_default();
        available.insert((creation, metadata.card_id));
        let available: Vec<_> = available.into_iter().collect();
        let mut length = 1usize;
        while length < available.len()
            && i128::from(available[length].0) == i128::from(available[0].0) + length as i128
        {
            length += 1;
        }
        let rank = available
            .iter()
            .position(|(_, id)| *id == metadata.card_id)
            .expect("current card present");
        out[..4].copy_from_slice(&[
            rank.min(8) as f64,
            f64::from(length >= 2 && rank < length),
            count_feature((available.len() - 1) as u64),
            count_feature(if length >= 2 { length as u64 } else { 0 }),
        ]);
        if let Some(rank) = latest
            .filter(|id| *id != metadata.card_id)
            .and_then(|id| available.iter().position(|(_, card)| *card == id))
        {
            out[4] = rank.min(8) as f64;
            out[5] = f64::from(length >= 2 && rank < length);
        }
        out
    }

    pub(crate) fn features(
        &self,
        card_id: i64,
        start_ms: i64,
        query: bool,
    ) -> Result<[f32; HISTORY_WIDTH]> {
        let metadata = *self
            .catalog
            .get(&card_id)
            .context("V5o absent/deleted card cannot produce features")?;
        self.features_for(metadata, start_ms, query)
    }

    pub(crate) fn features_for(
        &self,
        metadata: CardMetadata,
        start_ms: i64,
        query: bool,
    ) -> Result<[f32; HISTORY_WIDTH]> {
        self.validate_metadata(metadata)?;
        let card_id = metadata.card_id;
        let empty = Card::default();
        let card = self.cards.get(&card_id).unwrap_or(&empty);
        let note = metadata.note_id.and_then(|id| self.notes.get(&id));
        let mut out = [0.0_f64; HISTORY_WIDTH];
        out[0] = count_feature(card.n);
        if card.n > 0 {
            out[1] = 1.0;
            out[1 + card.previous_rating as usize] = 1.0;
        }
        out[6] = count_feature(card.failures);
        out[7] =
            if card.streak >= 0 { 1.0 } else { -1.0 } * count_feature(card.streak.unsigned_abs());
        out[8] = (self.globals.n as f64).ln_1p() / 10_000.0_f64.ln_1p();
        out[9] = (self.globals.failures as f64 + 1.0) / (self.globals.n as f64 + 10.0);
        let mut latest = None;
        let mut distinct = 0;
        let mut again = 0;
        let mut hard = 0;
        if card.n > 0 {
            if let Some(note) = note {
                let siblings = note.counts[0] - card.note_snapshot[0];
                out[10] = count_feature(siblings);
                out[11] = 1.0;
                if siblings > 0 {
                    out[11 + note.latest_rating as usize] = 1.0;
                    out[16] = 1.0;
                    distinct = note
                        .last
                        .iter()
                        .filter(|(other, position)| {
                            **other != card_id && Some(**position) > card.position
                        })
                        .count() as u64;
                    again = note.counts[1] - card.note_snapshot[1];
                    hard = note.counts[2] - card.note_snapshot[2];
                    latest = note.latest;
                }
            }
        }
        let (activity, day) = self.temporal_features(card, start_ms, query);
        let activity_start = if query { 17 } else { 23 };
        out[activity_start..activity_start + 6].copy_from_slice(&activity);
        out[29..35].copy_from_slice(&self.metadata_features(metadata, note, latest));
        let all = &card.all_duration;
        let pass = &card.pass_duration;
        out[35..50].copy_from_slice(&[
            count_feature(distinct),
            count_feature(again),
            count_feature(hard),
            card.recent[0],
            card.recent[1],
            card.successful_interval.unwrap_or(0.0),
            f64::from(card.successful_interval.is_some()),
            count_feature(card.days.len() as u64),
            all.slow,
            all.fast - all.slow,
            pass.slow,
            pass.fast - pass.slow,
            pass.variance.max(0.0).sqrt(),
            support(all.n),
            support(pass.n),
        ]);
        out[50..67].copy_from_slice(&self.globals.scope.features(pass));
        let empty_scope = Scope::default();
        out[67..84].copy_from_slice(
            &metadata
                .deck_id
                .and_then(|id| self.decks.get(&id))
                .unwrap_or(&empty_scope)
                .features(pass),
        );
        let offset = if query { 84 } else { 89 };
        out[offset..offset + 5].copy_from_slice(&day);
        let out = out.map(|x| x as f32);
        if out.iter().any(|x| !x.is_finite()) {
            bail!("V5o retained summary overflow");
        }
        Ok(out)
    }

    fn temporal_features(&self, card: &Card, start_ms: i64, query: bool) -> ([f64; 6], [f64; 5]) {
        let clock = if query {
            query_context_time(start_ms, self.globals.previous_finish)
        } else {
            start_ms
        };
        let gap = self.globals.previous_finish.map_or(0.0, |previous| {
            (i128::from(clock) - i128::from(previous)).max(0) as f64 / 1000.0
        });
        let activity = std::array::from_fn(|i| {
            (self.globals.activity[i] * (-gap / TAUS[i]).exp()).ln_1p() / 100.0_f64.ln_1p()
        });
        let mut day = [0.0; 5];
        let counts = card.days.get(&self.day(clock)).copied().unwrap_or_default();
        for (i, count) in counts.into_iter().enumerate() {
            day[i] = count_feature(count);
        }
        if let Some(again) = card.last_again {
            day[3] = gap_feature(clock, again);
            day[4] = 1.0;
        }
        (activity, day)
    }

    /// Both roles observe this same immutable retained prefix. Only the common
    /// coordinates may be reused: the query clock can precede the answer clock,
    /// even across an Anki-day boundary, and each role has separate masks.
    pub(crate) fn query_answer_features_for(
        &self,
        metadata: CardMetadata,
        start_ms: i64,
    ) -> Result<([f32; HISTORY_WIDTH], [f32; HISTORY_WIDTH])> {
        let query = self.features_for(metadata, start_ms, true)?;
        let empty = Card::default();
        let card = self.cards.get(&metadata.card_id).unwrap_or(&empty);
        let (activity, day) = self.temporal_features(card, start_ms, false);
        let mut answer = query;
        answer[17..23].fill(0.0);
        answer[23..29].copy_from_slice(&activity.map(|x| x as f32));
        answer[84..89].fill(0.0);
        answer[89..94].copy_from_slice(&day.map(|x| x as f32));
        if answer.iter().any(|x| !x.is_finite()) {
            bail!("V5o retained summary overflow");
        }
        Ok((query, answer))
    }

    pub(crate) fn stage_answer(&self, answer: RetainedAnswer) -> Result<RetainedStage> {
        let metadata = *self
            .catalog
            .get(&answer.card_id)
            .context("V5o absent/deleted card cannot be committed")?;
        self.stage_answer_for(metadata, answer)
    }

    pub(crate) fn stage_answer_for(
        &self,
        metadata: CardMetadata,
        answer: RetainedAnswer,
    ) -> Result<RetainedStage> {
        self.validate_metadata(metadata)?;
        if metadata.card_id != answer.card_id {
            bail!("V5o answer and metadata refer to different cards");
        }
        let unseen = !self.cards.contains_key(&answer.card_id);
        if !(1..=4).contains(&answer.rating)
            || answer.finish_ms < answer.start_ms
            || self
                .globals
                .previous_finish
                .is_some_and(|finish| answer.finish_ms < finish)
            || (self.globals.previous_finish == Some(answer.finish_ms)
                && self
                    .globals
                    .previous_ordinal
                    .is_some_and(|ordinal| answer.source_ordinal <= ordinal))
            || (answer.is_original_first_review && !unseen)
            || (answer.interval_known && unseen)
        {
            bail!("Invalid V5o retained answer or boundary/ordering provenance");
        }
        // A signed bound covers both integer counters and signed outcome streaks.
        if self.globals.n >= i64::MAX as u64 {
            bail!("V5o review count overflow");
        }
        let previous_card = self.cards.get(&answer.card_id);
        let mut card = previous_card.map(Card::clone_summaries).unwrap_or_default();
        let mut note = metadata
            .note_id
            .map(|id| (id, self.notes.get(&id).cloned().unwrap_or_default()));
        let mut deck = metadata
            .deck_id
            .map(|id| (id, self.decks.get(&id).cloned().unwrap_or_default()));
        let mut globals = self.globals.clone();
        let fail = answer.rating == 1;
        if !fail && answer.interval_known {
            if let Some(previous) = card.last_finish {
                card.successful_interval = Some(gap_feature(answer.start_ms, previous));
            }
        }
        for (i, recent) in card.recent.iter_mut().enumerate() {
            let x = f64::from(answer.rating as usize == i + 1);
            *recent = if card.n == 0 {
                x
            } else {
                *recent + alpha(10.0) * (x - *recent)
            };
        }
        if let Some(duration) = answer
            .duration_ms
            .filter(|d| d.is_finite() && *d > 0.0 && *d <= 600_000.0)
        {
            let x = (duration / 1000.0).ln_1p() / 60.0_f64.ln_1p();
            card.all_duration.update(x);
            if !fail {
                card.pass_duration.update(x);
            }
        }
        globals
            .scope
            .update(answer.rating, answer.duration_ms, alpha(128.0));
        if let Some((_, scope)) = &mut deck {
            scope.update(answer.rating, answer.duration_ms, alpha(64.0));
        }
        let day = self.day(answer.finish_ms);
        let previous_day = previous_card.and_then(|card| card.days.get(&day).copied());
        let mut counts = previous_day.unwrap_or_default();
        counts[0] += 1;
        counts[1] += u64::from(fail);
        counts[2] += u64::from(answer.rating == 2);
        card.last_finish = Some(answer.finish_ms);
        if fail {
            card.last_again = Some(answer.finish_ms);
        }
        card.n += 1;
        card.failures += u64::from(fail);
        card.previous_rating = answer.rating;
        card.streak = if fail {
            (card.streak - 1).min(-1)
        } else {
            (card.streak + 1).max(1)
        };
        card.position = Some(globals.n);
        if let Some((_, note)) = &mut note {
            note.counts[0] += 1;
            note.counts[1] += u64::from(fail);
            note.counts[2] += u64::from(answer.rating == 2);
            note.last.insert(answer.card_id, globals.n);
            note.latest = Some(answer.card_id);
            note.latest_rating = answer.rating;
            card.note_snapshot = note.counts;
            if let Some(creation) = metadata.card_creation_ms {
                note.active_creation.insert((creation, answer.card_id));
            }
        }
        let gap = globals.previous_finish.map_or(0.0, |previous| {
            (i128::from(answer.start_ms) - i128::from(previous)).max(0) as f64 / 1000.0
        });
        let duration = (i128::from(answer.finish_ms) - i128::from(answer.start_ms)) as f64 / 1000.0;
        for (i, tau) in TAUS.iter().enumerate() {
            let before = globals.activity[i] * (-gap / tau).exp();
            let first = unseen;
            globals.activity[i] =
                before * (-duration / tau).exp() + f64::from(if i < 3 { fail } else { first });
            // Match the retained reference's arithmetic, including cancellation
            // for a mature prefix anchor (which is not a new-card observation).
            if i >= 3 && first && !answer.is_original_first_review {
                globals.activity[i] -= 1.0;
            }
        }
        globals.n += 1;
        globals.failures += u64::from(fail);
        globals.previous_finish = Some(answer.finish_ms);
        globals.previous_ordinal = Some(answer.source_ordinal);
        Ok(RetainedStage {
            added_metadata: (!self.catalog.contains_key(&metadata.card_id)).then_some(metadata),
            card: (answer.card_id, card),
            day: (day, previous_day, counts),
            note,
            deck,
            globals,
        })
    }

    pub(crate) fn publish(&mut self, mut stage: RetainedStage) -> RetainedUndo {
        use std::collections::btree_map::Entry;

        if let Some(metadata) = stage.added_metadata {
            self.catalog.insert(metadata.card_id, metadata);
            if let (Some(note), Some(creation)) = (metadata.note_id, metadata.card_creation_ms) {
                self.catalog_creation.insert((note, creation));
            }
        }
        let card_id = stage.card.0;
        // Move the existing map rather than copying its historical keys.
        // The owning runtime has already checked this stage's publication
        // token; only the prepared day's counts change.
        debug_assert!(stage.card.1.days.is_empty());
        let previous_card = match self.cards.entry(card_id) {
            Entry::Occupied(mut entry) => {
                stage.card.1.days = std::mem::take(&mut entry.get_mut().days);
                stage.card.1.days.insert(stage.day.0, stage.day.2);
                Some(entry.insert(stage.card.1))
            }
            Entry::Vacant(entry) => {
                stage.card.1.days.insert(stage.day.0, stage.day.2);
                entry.insert(stage.card.1);
                None
            }
        };
        RetainedUndo {
            added_metadata: stage.added_metadata,
            card: (card_id, previous_card),
            day: (stage.day.0, stage.day.1),
            note: stage
                .note
                .map(|(id, value)| (id, self.notes.insert(id, value))),
            deck: stage
                .deck
                .map(|(id, value)| (id, self.decks.insert(id, value))),
            globals: std::mem::replace(&mut self.globals, stage.globals),
        }
    }

    pub(crate) fn commit_answer(&mut self, answer: RetainedAnswer) -> Result<RetainedUndo> {
        let stage = self.stage_answer(answer)?;
        Ok(self.publish(stage))
    }

    pub(crate) fn undo(&mut self, undo: RetainedUndo) {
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
        if let Some(metadata) = undo.added_metadata {
            self.remove_added_metadata(metadata);
        }
        if undo.card.1.is_some() {
            restore_day(&mut self.cards, undo.card.0, undo.day.0, undo.day.1);
        }
        restore_card(&mut self.cards, undo.card.0, undo.card.1);
        if let Some((id, value)) = undo.note {
            restore(&mut self.notes, id, value);
        }
        if let Some((id, value)) = undo.deck {
            restore(&mut self.decks, id, value);
        }
        self.globals = undo.globals;
    }

    /// Diagnostic projection into the reference's state layout. This is not a
    /// public checkpoint encoding. Day keys are translated to its dated origin.
    pub(crate) fn qualification_snapshot(&self, reference_day_anchor: i64) -> serde_json::Value {
        use serde_json::{json, Value};
        let day_origin = reference_day_anchor.div_euclid(DAY_MS);
        let history_cards: Vec<_> = self
            .cards
            .iter()
            .map(|(id, card)| {
                json!([
                    id,
                    card.n,
                    card.failures,
                    card.previous_rating,
                    card.streak,
                    self.catalog[id].note_id.unwrap_or(-1),
                    card.note_snapshot[0]
                ])
            })
            .collect();
        let history_notes: Vec<_> = self
            .notes
            .iter()
            .map(|(id, note)| json!([id, note.counts[0], note.latest_rating, note.latest]))
            .collect();
        let cards: Vec<_> = self
            .cards
            .iter()
            .map(|(id, card)| {
                let days: BTreeMap<_, _> = card
                    .days
                    .iter()
                    .map(|(day, counts)| ((day - day_origin).to_string(), counts))
                    .collect();
                json!([id, {"n": card.n, "recent": card.recent,
                "successful_interval": card.successful_interval,
                "all_duration": card.all_duration, "pass_duration": card.pass_duration,
                "days": days, "last_finish": card.last_finish, "last_again": card.last_again,
                "position": card.position, "note_snapshot": card.note_snapshot}])
            })
            .collect();
        let notes: Vec<_> = self
            .notes
            .iter()
            .map(|(id, note)| {
                let last: Vec<_> = note
                    .last
                    .iter()
                    .map(|(card, position)| json!([card, position]))
                    .collect();
                json!([id, {"counts": note.counts, "last": last, "latest": note.latest}])
            })
            .collect();
        let decks: Vec<Value> = self
            .decks
            .iter()
            .map(|(id, scope)| json!([id, scope]))
            .collect();
        json!({
            "history": {"user_reviews": self.globals.n, "user_failures": self.globals.failures,
                "previous_finish_ms": self.globals.previous_finish,
                "activity_after": self.globals.activity, "cards": history_cards, "notes": history_notes},
            "summary": {"cards": cards, "notes": notes, "deck_scopes": decks,
                "user_scope": self.globals.scope, "previous_finish": self.globals.previous_finish,
                "n": self.globals.n, "metadata": {"active": self.cards.keys().collect::<Vec<_>>()}}
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> RetainedHistoryState {
        RetainedHistoryState::new(
            [10, 20, 30].into_iter().map(|id| CardMetadata {
                card_id: id,
                note_id: Some(1),
                deck_id: Some(2),
                preset_id: Some(3),
                card_creation_ms: Some(1000 + id / 10),
            }),
            0,
        )
        .unwrap()
    }

    fn answer(card_id: i64, time: i64, first: bool) -> RetainedAnswer {
        RetainedAnswer {
            card_id,
            start_ms: time,
            finish_ms: time + 1000,
            source_ordinal: time,
            rating: 3,
            duration_ms: Some(1000.0),
            is_original_first_review: first,
            interval_known: !first,
        }
    }

    fn aged_state(days: i64) -> RetainedHistoryState {
        let mut s = state();
        for day in 0..days {
            let mut row = answer(10, day * DAY_MS + 5000, day == 0);
            row.rating = 1 + (day % 4) as u8;
            let stage = s.stage_answer_for(s.metadata(10).unwrap(), row).unwrap();
            s.publish(stage);
        }
        s.validate_checkpoint().unwrap();
        s
    }

    #[test]
    fn paired_retained_features_preserve_bits_clocks_masks_and_observation() {
        let mut s = state();
        let mut differing_clocks = 0;
        for index in 0..96_i64 {
            let card_id = [10, 20, 30][index as usize % 3];
            let finish = (index / 6 + 1) * DAY_MS + (index % 6) * 1000;
            let mut row = answer(card_id, finish - 1000, index < 3);
            row.rating = 1 + (index % 4) as u8;
            row.source_ordinal = index;
            row.duration_ms = match index % 4 {
                0 => None,
                1 => Some(f64::NAN),
                _ => Some(503.0 + index as f64),
            };
            let before = serde_json::to_vec(&s).unwrap();
            for card_id in [10, 20, 30] {
                let metadata = s.metadata(card_id).unwrap();
                // A query within five minutes is pinned to previous finish;
                // this covers both sides of that boundary and of an Anki day.
                for start in [
                    -DAY_MS,
                    finish - 1,
                    finish,
                    finish + 299_999,
                    finish + 300_000,
                    finish + DAY_MS,
                    i64::MAX,
                ] {
                    let expected_query = s.features_for(metadata, start, true).unwrap();
                    let expected_answer = s.features_for(metadata, start, false).unwrap();
                    let (query, answer) = s.query_answer_features_for(metadata, start).unwrap();
                    assert_eq!(query.map(f32::to_bits), expected_query.map(f32::to_bits));
                    assert_eq!(answer.map(f32::to_bits), expected_answer.map(f32::to_bits));
                    assert!(query[23..29]
                        .iter()
                        .chain(&query[89..94])
                        .all(|x| *x == 0.0));
                    assert!(answer[17..23]
                        .iter()
                        .chain(&answer[84..89])
                        .all(|x| *x == 0.0));
                    differing_clocks += usize::from(query[17..23] != answer[23..29]);
                }
            }
            assert_eq!(serde_json::to_vec(&s).unwrap(), before);
            s.publish(s.stage_answer(row).unwrap());
        }
        assert!(
            differing_clocks > 0,
            "fixture must expose the different role clocks"
        );
        for card_id in [None, Some(99)] {
            let mut metadata = s.metadata(10).unwrap();
            if let Some(id) = card_id {
                metadata.card_id = id;
                metadata.note_id = None;
                metadata.deck_id = None;
                metadata.preset_id = None;
                metadata.card_creation_ms = None;
                let (query, answer) = s.query_answer_features_for(metadata, 5000).unwrap();
                assert_eq!(query, s.features_for(metadata, 5000, true).unwrap());
                assert_eq!(answer, s.features_for(metadata, 5000, false).unwrap());
            } else {
                metadata.card_creation_ms = Some(42);
                let original = s.features_for(metadata, 5000, true).unwrap_err();
                let paired = s.query_answer_features_for(metadata, 5000).unwrap_err();
                assert_eq!(paired.to_string(), original.to_string());
            }
        }
        s.globals.activity[0] = f64::INFINITY;
        let metadata = s.metadata(10).unwrap();
        assert!(s.features_for(metadata, 5000, true).is_err());
        assert!(s.query_answer_features_for(metadata, 5000).is_err());
    }

    #[test]
    fn constant_duration_preserves_exact_zero_summary_trends() {
        // Fabricated constant observations expose the difference between the
        // sealed batch preprocessor's delta EMA and a weighted-sum rewrite.
        // BF16 rounding preserves tiny nonzero trends, so approximate equality
        // here would miss a stored/encoded feature contract violation.
        for duration in [4.0_f64, 47.0, 1000.0, 60_000.0] {
            let mut s = state();
            let expected = (duration / 1000.0).ln_1p() / 60.0_f64.ln_1p();
            for index in 0..128 {
                let mut row = answer(10, index * 120_000 + 5000, index == 0);
                row.duration_ms = Some(duration);
                row.finish_ms = row.start_ms + duration as i64;
                row.rating = 1 + (index % 4) as u8;
                let stage = s.stage_answer(row).unwrap();
                s.publish(stage);
                let card = &s.cards[&10];
                for moments in [&card.all_duration, &card.pass_duration] {
                    if moments.n > 0 {
                        assert_eq!(moments.slow, expected);
                        assert_eq!(moments.fast, expected);
                        assert_eq!(moments.variance, 0.0);
                    }
                }
                for scope in [&s.globals.scope, &s.decks[&2]] {
                    if scope.again_n > 0 {
                        assert_eq!(scope.again, expected);
                    }
                    if scope.pass_n > 0 {
                        assert_eq!(scope.pass, expected);
                    }
                }
                for query in [false, true] {
                    let features = s.features(10, row.finish_ms + 1000, query).unwrap();
                    for column in [44, 46, 47, 52, 53, 69, 70] {
                        assert_eq!(features[column], 0.0, "history column {column}");
                    }
                }
            }
        }
    }

    #[test]
    fn sparse_day_staging_and_undo_do_not_clone_aged_maps() {
        let before = aged_state(2048);
        let checkpoint = serde_json::to_vec(&before).unwrap();
        let last = before.globals.previous_finish.unwrap();
        for time in [last + 1000, last + DAY_MS] {
            let mut s = before.clone();
            let row = answer(10, time, false);
            let stage = s.stage_answer_for(s.metadata(10).unwrap(), row).unwrap();
            assert!(stage.card.1.days.is_empty());
            assert_eq!(
                stage.day.1,
                before.cards[&10].days.get(&stage.day.0).copied()
            );
            assert_eq!(s, before); // A detached or dropped stage is observational.
            let undo = s.publish(stage);
            assert!(undo.card.1.as_ref().unwrap().days.is_empty());
            assert_eq!(s.cards[&10].n, before.cards[&10].n + 1);
            s.validate_checkpoint().unwrap();
            s.undo(undo);
            assert_eq!(s, before);
            assert_eq!(serde_json::to_vec(&s).unwrap(), checkpoint);
        }
    }

    #[test]
    fn staged_features_and_lifo_undo_restore_each_committed_prefix() {
        let original = state();
        let mut s = original.clone();
        let mut undos = Vec::new();
        let mut expected_days: BTreeMap<(i64, i64), [u64; 3]> = BTreeMap::new();
        for index in 0..192_i64 {
            let card = [10, 20, 30][index as usize % 3];
            let finish = (index / 6) * DAY_MS + 10_000 + (index % 6) * 1000;
            let mut row = answer(card, finish - 1000, index < 3 && card != 20);
            row.interval_known = index >= 3;
            row.source_ordinal = index;
            row.rating = 1 + (index % 4) as u8;
            row.duration_ms = match index % 5 {
                0 => None,
                1 => Some(f64::NAN),
                _ => Some(500.0 + index as f64),
            };
            if index > 24 && index % 11 == 0 {
                // Finish order is causal even when a question started on an
                // older day: its historical count bucket must remain available.
                row.start_ms -= 2 * DAY_MS;
            }
            let before = s.clone();
            let mut probes = Vec::new();
            for target in [row.start_ms, row.finish_ms, row.finish_ms + DAY_MS] {
                for query in [false, true] {
                    probes.push((
                        card,
                        target,
                        query,
                        s.features(card, target, query).unwrap(),
                    ));
                }
            }
            let stage = s.stage_answer_for(s.metadata(card).unwrap(), row).unwrap();
            assert_eq!(s, before);
            let day = s.day(row.finish_ms);
            let counts = expected_days.entry((card, day)).or_default();
            counts[0] += 1;
            counts[1] += u64::from(row.rating == 1);
            counts[2] += u64::from(row.rating == 2);
            undos.push((s.publish(stage), before, probes));
            assert_eq!(s.cards[&card].days[&day], *counts);
        }
        s.validate_checkpoint().unwrap();
        for (undo, before, probes) in undos.into_iter().rev() {
            s.undo(undo);
            assert_eq!(s, before);
            assert_eq!(
                serde_json::to_vec(&s).unwrap(),
                serde_json::to_vec(&before).unwrap()
            );
            for (card, target, query, expected) in probes {
                assert_eq!(s.features(card, target, query).unwrap(), expected);
            }
        }
        assert_eq!(s, original);
    }

    #[test]
    fn batch_day_journal_keeps_first_counts_and_removes_new_cards_on_rollback() {
        let before = aged_state(128);
        let checkpoint = serde_json::to_vec(&before).unwrap();
        let mut rows = vec![
            answer(10, 127 * DAY_MS + 8000, false),
            answer(10, 128 * DAY_MS + 5000, false),
            answer(20, 128 * DAY_MS + 7000, true),
            answer(99, 128 * DAY_MS + 9000, false),
            answer(99, 128 * DAY_MS + 11000, false),
            answer(10, 129 * DAY_MS + 5000, false),
            answer(10, 129 * DAY_MS + 7000, false),
        ];
        rows[3].interval_known = false; // A newly cataloged retained anchor.
        let mut s = before.clone();
        let mut journal = RetainedBatchUndo::default();
        for row in &rows {
            let metadata = CardMetadata {
                card_id: row.card_id,
                note_id: Some(1),
                deck_id: Some(2),
                preset_id: Some(3),
                card_creation_ms: Some(1000 + row.card_id / 10),
            };
            let stage = s.stage_answer_for(metadata, *row).unwrap();
            journal.record(s.publish(stage));
        }
        assert_eq!(journal.cards.keys().len(), 3);
        assert_eq!(journal.days.keys().len(), 3);
        assert_eq!(journal.added_metadata.len(), 1);
        assert!(journal
            .cards
            .first_before(&10)
            .unwrap()
            .as_ref()
            .unwrap()
            .days
            .is_empty());
        s.validate_checkpoint().unwrap();
        let staged_prefix = s.clone();
        let invalid = answer(10, 130 * DAY_MS, true);
        assert!(s
            .stage_answer_for(s.metadata(10).unwrap(), invalid)
            .is_err());
        assert_eq!(s, staged_prefix);
        journal.restore(&mut s);
        assert_eq!(s, before);
        assert_eq!(serde_json::to_vec(&s).unwrap(), checkpoint);
    }

    #[test]
    fn dropping_sparse_stages_and_rejecting_answers_preserve_aged_state() {
        let s = aged_state(128);
        let before = s.clone();
        let time = 128 * DAY_MS + 5000;
        let metadata = CardMetadata {
            card_id: 99,
            ..s.metadata(10).unwrap()
        };
        // Distinct explicit creation identity for this new sibling.
        let metadata = CardMetadata {
            card_creation_ms: Some(9999),
            ..metadata
        };
        drop(
            s.stage_answer_for(metadata, answer(99, time, true))
                .unwrap(),
        );
        assert_eq!(s, before);
        let mut bad_rating = answer(10, time, false);
        bad_rating.rating = 0;
        for row in [
            bad_rating,
            answer(10, time, true),
            answer(20, time, false),
            answer(10, 5000, false),
        ] {
            assert!(s
                .stage_answer_for(s.metadata(row.card_id).unwrap(), row)
                .is_err());
            assert_eq!(s, before);
        }
    }

    #[test]
    fn metadata_is_causal_and_queries_do_not_activate_siblings() {
        let mut s = state();
        let before = s.clone();
        let query = s.features(20, 5000, true).unwrap();
        assert_eq!(query[29], 0.0);
        assert_eq!(query[31], 0.0);
        assert_eq!(s, before);
        s.commit_answer(answer(10, 5000, true)).unwrap();
        let query = s.features(20, 7000, true).unwrap();
        assert_eq!(query[29], 1.0);
        assert_eq!(query[30], 1.0);
        assert_eq!(query[31], count_feature(1) as f32);
        // Unobserved catalog card 30 does not participate.
        assert_eq!(query[32], count_feature(2) as f32);
    }

    #[test]
    fn touched_undo_restores_every_clock_and_summary() {
        let mut s = state();
        s.commit_answer(answer(10, 5000, true)).unwrap();
        let before = s.clone();
        let undo = s.commit_answer(answer(20, 7000, true)).unwrap();
        let after = s.clone();
        s.undo(undo);
        assert_eq!(s, before);
        s.commit_answer(answer(20, 7000, true)).unwrap();
        assert_eq!(s, after);
    }

    #[test]
    fn anchors_do_not_create_new_card_activity_and_errors_are_atomic() {
        let mut s = state();
        let mut anchor = answer(10, 5000, false);
        anchor.interval_known = false;
        s.commit_answer(anchor).unwrap();
        assert_eq!(s.globals.activity, [0.0; 6]);
        let before = s.clone();
        for bad in [
            answer(10, 7000, true),
            answer(20, 7000, false),
            answer(99, 7000, true),
            answer(20, 4000, true),
        ] {
            assert!(s.commit_answer(bad).is_err());
            assert_eq!(s, before);
        }
        assert!(s.features(99, 7000, true).is_err());
        assert!(!s.contains_card(99));
    }

    #[test]
    fn query_and_answer_clocks_are_distinct_and_inactive_features_zero() {
        let mut s = state();
        let mut first = answer(10, DAY_MS - 2000, true);
        first.rating = 1;
        s.commit_answer(first).unwrap();
        let query = s.features(10, DAY_MS + 1000, true).unwrap();
        let answer = s.features(10, DAY_MS + 1000, false).unwrap();
        assert!(query[84] > 0.0); // Protected query remains in yesterday's bucket.
        assert_eq!(answer[89], 0.0);
        assert_eq!(query[87], 0.0);
        assert!(answer[92] > 0.0);
        assert_eq!(&query[89..94], &[0.0; 5]);
        assert_eq!(&answer[84..89], &[0.0; 5]);
    }
}
