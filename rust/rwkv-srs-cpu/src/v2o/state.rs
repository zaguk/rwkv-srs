//! Online V2o input state.
//!
//! A runtime is populated by replaying a complete snapshot (reference
//! semantics, `V2oState::from_snapshot`) and then advanced one raw revlog row
//! at a time (`append`). Appends follow the plan's V1-style rules (D7, D32):
//! a new learn start of a card with retained history is an ordinary row of
//! that card; deletions, moves and preset changes apply to later rows only;
//! nothing committed is rewritten. Only a replay applies the snapshot rules.
//!
//! Every mutation can be journaled (`V2oUndo`) so failed or undone public
//! operations restore the exact previous state.

use super::{HashMap, HashSet};

use super::catalog::{
    synthetic_key, CardContext, CardMeta, CardRow, CardStatic, Catalog, DeckMeta, DeckRow,
    Placement, StaticIndex,
};
use super::encoding::{encode_row, round_stored, IdentityTable};
use super::features::{CardHistory, DayCount, HistoryState, ReviewFacts};
use super::raw::{analyze_snapshot, CommittedRows, RawRevlogRow};
use super::reconstruction::{
    reconstruct, ReconstructedDeck, ReconstructionConfig, ReconstructionInputs,
};
use super::{DAY_MS, ENCODED_WIDTH, SYNTHETIC_BASE};
use crate::id_encoding::TorchMt19937;
use crate::v3o::blocks::{creation_time, BlockIndex, BlockPopulation, BlockState};

/// Per-card raw facts, from every export row of the card seen so far.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardTracker {
    /// t(X): the card's earliest export row.
    pub(crate) first_export: i64,
    /// Kind of the card's latest rated row (learn-start detection).
    pub(crate) last_rated_kind: Option<i64>,
    pub(crate) rated_rows: bool,
    /// The card has a learn start: its rated rows are retained.
    pub(crate) active: bool,
    /// Rated rows preceded the card's current learning run (column 47).
    pub(crate) was_reset: bool,
    /// The card's latest export row is cram (column 48 of its next review).
    pub(crate) cram_pending: bool,
}

impl CardTracker {
    fn new(first_export: i64) -> Self {
        Self {
            first_export,
            last_rated_kind: None,
            rated_rows: false,
            active: false,
            was_reset: false,
            cram_pending: false,
        }
    }
}

/// One retained review's model work.
#[derive(Clone, Debug)]
pub(crate) struct Step {
    /// Position of the raw row in the caller's input.
    pub(crate) ordinal: usize,
    /// Card, note, deck and preset entity keys.
    pub(crate) ids: (i64, i64, i64, i64),
    /// The key of the card's creation block (V3o; `None` for V2o).
    pub(crate) block: Option<i64>,
    /// The encoded query row (absent for a genuine first review).
    pub(crate) query: Option<Vec<f32>>,
    pub(crate) answer: Vec<f32>,
}

/// What one raw row did.
#[derive(Clone, Debug)]
pub(crate) enum RowOutcome {
    /// Ease 0 (resets, rescheduling, manual changes): no input.
    Ignored,
    /// Cram: bookkeeping only (first review, column 48).
    Untracked,
    /// A rated row of a card without a learn start: not retained.
    Dropped,
    /// Committed: the row's model work, and the card's placement in the
    /// catalog when the row was encoded, for the history fingerprint (`None`
    /// for a card without a cards row).
    Retained(Step, Option<Placement>),
}

impl RowOutcome {
    /// The catalog placement a committed row was encoded under.
    pub(crate) fn placement(&self) -> Option<Placement> {
        match self {
            Self::Retained(_, placement) => *placement,
            _ => None,
        }
    }

    /// The creation-block key a committed row was routed by (V3o).
    pub(crate) fn block(&self) -> Option<i64> {
        match self {
            Self::Retained(step, _) => step.block,
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Scalars {
    origin_day: Option<i64>,
    last_finish: Option<i64>,
    index: u64,
    firsts: u64,
    user_first_ms: Option<i64>,
    next_note_label: usize,
    next_deck_label: usize,
    baselines: Option<[i64; 7]>,
}

/// First-before images of everything a sequence of appends touched.
#[derive(Debug, Default)]
pub(crate) struct V2oUndo {
    scalars: Option<Scalars>,
    rng: Option<TorchMt19937>,
    trackers: Vec<(i64, Option<CardTracker>)>,
    cards: Vec<(i64, Option<CardHistory>)>,
    day_counts: Vec<(i64, Option<DayCount>)>,
    note_last: Vec<(i64, Option<i64>)>,
    deck_last: Vec<(i64, Option<i64>)>,
    preset_last: Vec<(i64, Option<i64>)>,
    identity: [Vec<(i64, Option<Vec<f32>>)>; 4],
    catalog_cards: Vec<(i64, Option<CardMeta>)>,
    catalog_decks: Vec<(i64, Option<DeckMeta>)>,
    blocks: Vec<(i64, Option<i64>)>,
    seen: [HashSet<i64>; SEEN_SETS],
    derived_changed: bool,
}

// Where each journaled map keeps its "already captured" keys in
// `V2oUndo::seen`. Every map has a set of its own: two maps can hold the same
// key value (a reconstructed deck and its preset do), and each needs its own
// first-before image.
const SEEN_TRACKERS: usize = 0;
const SEEN_CARDS: usize = 1;
const SEEN_DAY_COUNTS: usize = 2;
const SEEN_NOTE_LAST: usize = 3;
const SEEN_DECK_LAST: usize = 4;
const SEEN_PRESET_LAST: usize = 5;
const SEEN_CATALOG_CARDS: usize = 6;
const SEEN_CATALOG_DECKS: usize = 7;
const SEEN_BLOCKS: usize = 8;
/// The first of the four identity streams' sets.
const SEEN_IDENTITY: usize = 9;
const SEEN_SETS: usize = SEEN_IDENTITY + 4;

macro_rules! capture {
    ($undo:expr, $slot:expr, $field:ident, $map:expr, $key:expr) => {
        if let Some(undo) = $undo.as_deref_mut() {
            if undo.seen[$slot].insert($key) {
                undo.$field.push(($key, $map.get(&$key).cloned()));
            }
        }
    };
}

#[derive(Clone, Debug)]
pub(crate) struct V2oState {
    pub(crate) catalog: Catalog,
    pub(crate) trackers: HashMap<i64, CardTracker>,
    pub(crate) user_first_ms: Option<i64>,
    pub(crate) history: HistoryState,
    pub(crate) identity: IdentityTable,
    pub(crate) next_note_label: usize,
    pub(crate) next_deck_label: usize,
    /// The cards' creation blocks (V3o; `None` for V2o).
    pub(crate) blocks: Option<BlockState>,
    /// Derived caches (never persisted; cleared whenever their inputs change).
    statics: HashMap<i64, CardStatic>,
    index: Option<StaticIndex>,
    /// Every catalog card has a cached static entry, except `statics_pending`.
    statics_complete: bool,
    /// Catalog cards whose cached static was dropped because their first
    /// export time changed; refilled by `ensure_statics`.
    statics_pending: Vec<i64>,
}

impl V2oState {
    pub(crate) fn empty(anchor: i64, seed: u64) -> Self {
        Self {
            catalog: Catalog::default(),
            trackers: HashMap::default(),
            user_first_ms: None,
            history: HistoryState::new(anchor),
            identity: IdentityTable::seeded(seed),
            next_note_label: 0,
            next_deck_label: 0,
            blocks: None,
            statics: HashMap::default(),
            index: None,
            statics_complete: false,
            statics_pending: Vec::new(),
        }
    }

    /// Replay a complete snapshot with reference semantics. Returns the state
    /// after the last retained review and every retained review's model work.
    #[cfg(test)]
    pub(crate) fn from_snapshot(
        revlog: &[RawRevlogRow],
        cards: &[CardRow],
        decks: &[DeckRow],
        anchor: i64,
        identity: IdentityTable,
    ) -> Result<(Self, Vec<Step>), String> {
        Self::from_snapshot_with_blocks(revlog, cards, decks, anchor, identity, None)
    }

    /// `from_snapshot`, and with `blocks` (V3o) every retained review's
    /// creation block under that population.
    pub(crate) fn from_snapshot_with_blocks(
        revlog: &[RawRevlogRow],
        cards: &[CardRow],
        decks: &[DeckRow],
        anchor: i64,
        identity: IdentityTable,
        blocks: Option<BlockPopulation>,
    ) -> Result<(Self, Vec<Step>), String> {
        validate_rows(revlog)?;
        let analysis = analyze_snapshot(revlog);
        let catalog =
            Catalog::from_snapshot(cards, decks, &analysis, &ReconstructionConfig::default())?;
        let statics = catalog.static_table(&analysis.first_export);
        // The rule groups the whole snapshot's cards before the first row,
        // and every block is named as online processing would name it.
        let blocks = match blocks {
            Some(population) => Some(snapshot_blocks(revlog, cards, population)?),
            None => None,
        };
        let mut state = Self {
            next_note_label: catalog.reconstruction.notes,
            next_deck_label: catalog.reconstruction.decks.len(),
            catalog,
            trackers: HashMap::default(),
            user_first_ms: analysis.user_first_ms,
            history: HistoryState::new(anchor),
            identity,
            blocks,
            statics,
            index: None,
            statics_complete: true,
            statics_pending: Vec::new(),
        };
        let mut steps = Vec::with_capacity(analysis.reviews.len());
        for review in &analysis.reviews {
            let ctx = state.catalog.context(review.cid);
            let card_static = state
                .statics
                .get(&review.cid)
                .copied()
                .unwrap_or(CardStatic::UNKNOWN);
            let facts = ReviewFacts {
                cid: review.cid,
                finish: review.finish,
                duration: review.duration,
                ease: review.ease,
                kind: review.kind,
                first: review.first,
                was_reset: review.was_reset,
                untracked: review.untracked,
            };
            let keys = [review.cid, ctx.note_key, ctx.deck_key, ctx.preset_key];
            let block = match state.blocks.as_mut() {
                Some(blocks) => Some(blocks.commit(review.cid)?),
                None => None,
            };
            let step = state.encode_review(
                review.ordinal,
                &facts,
                &ctx,
                &card_static,
                keys,
                block,
                &mut None,
            )?;
            state.history.commit(&facts, &ctx);
            steps.push(step);
        }
        // Raw facts at the end of the snapshot, as appends will need them.
        let mut order: Vec<usize> = (0..revlog.len())
            .filter(|&i| revlog[i].is_export())
            .collect();
        order.sort_by_key(|&i| (revlog[i].cid, revlog[i].id, i));
        let retained: HashSet<i64> = analysis.reviews.iter().map(|r| r.cid).collect();
        let reset: HashSet<i64> = analysis
            .reviews
            .iter()
            .filter(|r| r.was_reset)
            .map(|r| r.cid)
            .collect();
        for &i in &order {
            let row = revlog[i];
            let tracker = state
                .trackers
                .entry(row.cid)
                .or_insert_with(|| CardTracker::new(analysis.first_export[&row.cid]));
            if row.is_cram() {
                tracker.cram_pending = true;
            } else {
                tracker.cram_pending = false;
                tracker.rated_rows = true;
                tracker.last_rated_kind = Some(row.kind);
            }
        }
        for (cid, tracker) in state.trackers.iter_mut() {
            tracker.active = retained.contains(cid);
            tracker.was_reset = reset.contains(cid);
        }
        Ok((state, steps))
    }

    fn encode_review(
        &mut self,
        ordinal: usize,
        facts: &ReviewFacts,
        ctx: &CardContext,
        card_static: &CardStatic,
        keys: [i64; 4],
        block: Option<i64>,
        undo: &mut Option<&mut V2oUndo>,
    ) -> Result<Step, String> {
        let rows = self.history.review_rows(facts, ctx, card_static)?;
        self.capture_identity(undo, keys);
        let baselines = self.identity.baselines()?;
        self.identity.ensure(keys)?;
        let encode = |stored, is_query, days| -> Result<Vec<f32>, String> {
            let mut out = vec![0.0f32; ENCODED_WIDTH];
            encode_row(
                &round_stored(stored),
                is_query,
                keys,
                days,
                &self.identity,
                &baselines,
                &mut out,
            )?;
            Ok(out)
        };
        let query = match rows.query.as_ref() {
            Some(query) => Some(encode(query, true, rows.query_days)?),
            None => None,
        };
        let answer = encode(&rows.answer, false, rows.answer_days)?;
        Ok(Step {
            ordinal,
            ids: (keys[0], keys[1], keys[2], keys[3]),
            block,
            query,
            answer,
        })
    }

    fn capture_identity(&self, undo: &mut Option<&mut V2oUndo>, keys: [i64; 4]) {
        if let Some(undo) = undo.as_deref_mut() {
            if undo.rng.is_none() {
                undo.rng = Some(self.identity.rng.clone());
            }
            for (stream, key) in keys.into_iter().enumerate() {
                if undo.seen[SEEN_IDENTITY + stream].insert(key) {
                    undo.identity[stream]
                        .push((key, self.identity.vectors[stream].get(&key).cloned()));
                }
            }
        }
    }

    fn scalars(&self) -> Scalars {
        Scalars {
            origin_day: self.history.origin_day,
            last_finish: self.history.last_finish,
            index: self.history.index,
            firsts: self.history.firsts,
            user_first_ms: self.user_first_ms,
            next_note_label: self.next_note_label,
            next_deck_label: self.next_deck_label,
            baselines: self.identity.baselines,
        }
    }

    fn capture_history(
        &self,
        undo: &mut Option<&mut V2oUndo>,
        cid: i64,
        ctx: &CardContext,
        finish: i64,
    ) {
        let day = super::features::dayof(finish, self.history.anchor);
        capture!(undo, SEEN_CARDS, cards, self.history.cards, cid);
        capture!(
            undo,
            SEEN_DAY_COUNTS,
            day_counts,
            self.history.day_counts,
            day
        );
        capture!(
            undo,
            SEEN_NOTE_LAST,
            note_last,
            self.history.note_last,
            ctx.note_key
        );
        capture!(
            undo,
            SEEN_DECK_LAST,
            deck_last,
            self.history.deck_last,
            ctx.deck_key
        );
        capture!(
            undo,
            SEEN_PRESET_LAST,
            preset_last,
            self.history.preset_last,
            ctx.preset_key
        );
    }

    /// A catalog card's first export time changed (its first export row, or
    /// an earlier one). Its own static is recomputed; the creation timeline
    /// is rebuilt only if the card's membership in it changed.
    fn first_export_changed(
        &mut self,
        cid: i64,
        previous: Option<i64>,
        current: i64,
        undo: &mut Option<&mut V2oUndo>,
    ) {
        self.statics.remove(&cid);
        self.statics_pending.push(cid);
        let note_ms = self.catalog.cards[&cid].note_ms;
        let before = super::catalog::member_conditions(cid, note_ms, previous.unwrap_or(i64::MAX));
        if before != super::catalog::member_conditions(cid, note_ms, current) {
            self.invalidate_derived(undo);
        }
    }

    fn invalidate_derived(&mut self, undo: &mut Option<&mut V2oUndo>) {
        self.invalidate_statics(undo);
        if let Some(blocks) = self.blocks.as_mut() {
            blocks.invalidate();
        }
    }

    /// The card statics and their index, which follow the catalog and the
    /// export cids outside it. The creation blocks (V3o) follow the catalog
    /// only.
    fn invalidate_statics(&mut self, undo: &mut Option<&mut V2oUndo>) {
        self.statics.clear();
        self.index = None;
        self.statics_complete = false;
        if let Some(undo) = undo.as_deref_mut() {
            undo.derived_changed = true;
        }
    }

    /// The grouping of the current cards (V3o): the block rule's over the
    /// catalog, or the injected one.
    fn block_index(&self, population: &BlockPopulation) -> BlockIndex {
        let time = |cid: i64| {
            let first = self.trackers.get(&cid).map(|t| t.first_export);
            (cid, block_time(cid, self.catalog.cards.get(&cid), first))
        };
        match population {
            BlockPopulation::Injected(table) => BlockIndex::from_labels(table),
            BlockPopulation::AllCards => {
                BlockIndex::from_times(self.catalog.cards.keys().map(|&cid| time(cid)))
            }
        }
    }

    /// The block key a row of `cid` would be routed by as the cards stand
    /// (V3o): its committed key, or the key its first committed row would
    /// get. Commits nothing. `None` for V2o and for a card the rule does not
    /// cover.
    pub(crate) fn block_route(&mut self, cid: i64) -> Option<i64> {
        let blocks = self.blocks.as_ref()?;
        if let Some(key) = blocks.key(cid) {
            return Some(key);
        }
        if !blocks.has_index() {
            let index = self.block_index(&blocks.population);
            self.blocks.as_mut()?.set_index(index);
        }
        self.blocks.as_ref()?.peek(cid)
    }

    /// The cards with a committed row.
    pub(crate) fn committed_cards(&self) -> impl Iterator<Item = i64> + '_ {
        self.trackers
            .iter()
            .filter(|(_, tracker)| tracker.active)
            .map(|(&cid, _)| cid)
    }

    /// The block key of a row of `cid` that is about to be committed (V3o;
    /// `None` for V2o). A card's first committed row fixes its key.
    fn commit_block(
        &mut self,
        cid: i64,
        undo: &mut Option<&mut V2oUndo>,
    ) -> Result<Option<i64>, String> {
        let Some(blocks) = self.blocks.as_ref() else {
            return Ok(None);
        };
        if let Some(key) = blocks.key(cid) {
            return Ok(Some(key));
        }
        if !blocks.has_index() {
            let index = self.block_index(&blocks.population);
            self.blocks
                .as_mut()
                .expect("checked above")
                .set_index(index);
        }
        let blocks = self.blocks.as_mut().expect("checked above");
        capture!(undo, SEEN_BLOCKS, blocks, blocks.assigned, cid);
        blocks.commit(cid).map(Some)
    }

    /// Columns 43-46 of a catalog card from the current catalog and raw facts.
    pub(crate) fn card_static(&mut self, cid: i64) -> CardStatic {
        if let Some(value) = self.statics.get(&cid) {
            return *value;
        }
        if self.index.is_none() {
            let trackers = &self.trackers;
            self.index = Some(StaticIndex::build(
                &self.catalog,
                |c| trackers.get(&c).map(|t| t.first_export),
                trackers.keys().copied(),
            ));
        }
        // A card's own cut-off is its first export time as known now, so the
        // value never depends on when the cache was filled.
        let t = self.trackers.get(&cid).map_or(i64::MAX, |t| t.first_export);
        let value = self
            .index
            .as_ref()
            .expect("built above")
            .card_static(&self.catalog, cid, t);
        self.statics.insert(cid, value);
        value
    }

    /// Fill the static cache for every catalog card, so prediction-time
    /// queries can read it through a shared reference.
    pub(crate) fn ensure_statics(&mut self) {
        if self.statics_complete {
            for cid in std::mem::take(&mut self.statics_pending) {
                if self.catalog.cards.contains_key(&cid) {
                    self.card_static(cid);
                }
            }
            return;
        }
        self.statics_pending.clear();
        let cids: Vec<i64> = self.catalog.cards.keys().copied().collect();
        for cid in cids {
            self.card_static(cid);
        }
        self.statics_complete = true;
    }

    /// Reconstruct a card first seen as deleted (no catalog row) from the
    /// current snapshot, keeping every earlier assignment (D7 rule 7).
    fn reconstruct_new_deleted(
        &mut self,
        cid: i64,
        undo: &mut Option<&mut V2oUndo>,
    ) -> Result<(), String> {
        let first = self.trackers.get(&cid).map_or(i64::MAX, |t| t.first_export);
        let others: Vec<i64> = {
            let mut ids: Vec<i64> = self.catalog.cards.keys().copied().collect();
            ids.extend(self.trackers.keys().copied().filter(|&c| c != cid));
            ids.sort_unstable();
            ids.dedup();
            ids
        };
        let present_cards: Vec<(i64, i64)> = self
            .catalog
            .cards
            .iter()
            .filter(|(_, card)| !card.reconstructed)
            .map(|(&id, card)| (id, card.deck))
            .collect();
        let deck_presets: std::collections::BTreeMap<i64, i64> = self
            .catalog
            .decks
            .iter()
            .filter(|(_, deck)| !deck.reconstructed)
            .map(|(&id, deck)| (id, deck.preset))
            .collect();
        let rec = reconstruct(
            &ReconstructionInputs {
                deleted: &[cid],
                deleted_first_ms: &[first],
                other_raw_ids: &others,
                present_cards: &present_cards,
                deck_presets: &deck_presets,
                user_first_ms: self.user_first_ms.unwrap_or(0),
            },
            &ReconstructionConfig::default(),
        );
        let card = rec.cards[0];
        let note = synthetic_key(self.next_note_label + card.note_label);
        let deck = match card.deck {
            ReconstructedDeck::Borrowed(deck) => deck,
            ReconstructedDeck::Synthetic(label) => {
                let key = synthetic_key(self.next_deck_label + label);
                let synthetic = rec.decks[label];
                capture!(
                    undo,
                    SEEN_CATALOG_DECKS,
                    catalog_decks,
                    self.catalog.decks,
                    key
                );
                self.catalog.decks.insert(
                    key,
                    DeckMeta {
                        preset: synthetic.preset.unwrap_or(SYNTHETIC_BASE),
                        deck_ms: synthetic.deck_ms,
                        preset_ms: synthetic.preset_ms,
                        reconstructed: true,
                    },
                );
                key
            }
        };
        capture!(
            undo,
            SEEN_CATALOG_CARDS,
            catalog_cards,
            self.catalog.cards,
            cid
        );
        self.catalog.cards.insert(
            cid,
            CardMeta {
                note,
                deck,
                note_ms: card.note_ms,
                reconstructed: true,
            },
        );
        self.next_note_label += rec.notes;
        self.next_deck_label += rec.decks.len();
        self.invalidate_statics(undo);
        // The card joins the cards the block rule covers (V3o).
        if let Some(blocks) = self.blocks.as_mut() {
            let first = self.trackers.get(&cid).map(|t| t.first_export);
            blocks.join(cid, block_time(cid, self.catalog.cards.get(&cid), first));
        }
        Ok(())
    }

    /// Advance past one raw revlog row (V1-style online rules).
    pub(crate) fn append(
        &mut self,
        row: &RawRevlogRow,
        ordinal: usize,
        mut undo: Option<&mut V2oUndo>,
    ) -> Result<RowOutcome, String> {
        if !row.is_export() {
            return Ok(RowOutcome::Ignored);
        }
        row.check_duration()?;
        if let Some(undo) = undo.as_deref_mut() {
            if undo.scalars.is_none() {
                undo.scalars = Some(self.scalars());
            }
        }
        capture!(undo, SEEN_TRACKERS, trackers, self.trackers, row.cid);
        let in_catalog = self.catalog.cards.contains_key(&row.cid);
        let previous_first = self.trackers.get(&row.cid).map(|t| t.first_export);
        let tracker = match self.trackers.get_mut(&row.cid) {
            Some(tracker) => {
                if row.id < tracker.first_export {
                    tracker.first_export = row.id;
                }
                *tracker
            }
            None => {
                let tracker = CardTracker::new(row.id);
                self.trackers.insert(row.cid, tracker);
                if !in_catalog {
                    // A new export cid outside the catalog joins the batch
                    // timeline as a deleted member. The block rule (V3o)
                    // covers catalog cards: the card joins them when it is
                    // reconstructed.
                    self.invalidate_statics(&mut undo);
                }
                tracker
            }
        };
        if in_catalog && previous_first != Some(tracker.first_export) {
            self.first_export_changed(row.cid, previous_first, tracker.first_export, &mut undo);
        }
        self.user_first_ms = Some(self.user_first_ms.map_or(row.id, |t| t.min(row.id)));
        let mut tracker = tracker;
        if row.is_cram() {
            tracker.cram_pending = true;
            self.trackers.insert(row.cid, tracker);
            return Ok(RowOutcome::Untracked);
        }
        let untracked = tracker.cram_pending;
        tracker.cram_pending = false;
        let learn_start = row.kind == 0 && tracker.last_rated_kind != Some(0);
        tracker.last_rated_kind = Some(row.kind);
        let had_rated = tracker.rated_rows;
        tracker.rated_rows = true;
        let first = if tracker.active {
            // A later learn start is an ordinary row of the card, as in V1
            // (D32). Only a replay applies the last-learn-start rule.
            false
        } else if learn_start {
            tracker.was_reset = had_rated;
            tracker.active = true;
            true
        } else {
            self.trackers.insert(row.cid, tracker);
            return Ok(RowOutcome::Dropped);
        };
        self.trackers.insert(row.cid, tracker);

        if !in_catalog {
            self.reconstruct_new_deleted(row.cid, &mut undo)?;
        }
        let ctx = self.catalog.context(row.cid);
        let card_static = self.card_static(row.cid);
        let facts = ReviewFacts {
            cid: row.cid,
            finish: row.id,
            duration: row.time,
            ease: row.ease,
            kind: row.kind,
            first,
            was_reset: tracker.was_reset,
            untracked,
        };
        let keys = [row.cid, ctx.note_key, ctx.deck_key, ctx.preset_key];
        self.capture_history(&mut undo, row.cid, &ctx, row.id);
        let block = self.commit_block(row.cid, &mut undo)?;
        let step =
            self.encode_review(ordinal, &facts, &ctx, &card_static, keys, block, &mut undo)?;
        self.history.commit(&facts, &ctx);
        let placement = self.catalog.placement(row.cid, &card_static);
        Ok(RowOutcome::Retained(step, placement))
    }

    /// Write the encoded query row for predicting `cid` at `target_ms` into
    /// `out` (ENCODED_WIDTH values). Returns its entity keys and whether
    /// every one of them has recurrent state (`has_states`).
    /// Observational: identity vectors for entities without one are drawn
    /// from a copy of the generator and not kept. Requires `ensure_statics`
    /// after the last catalog change.
    pub(crate) fn query_into(
        &self,
        cid: i64,
        target_ms: i64,
        out: &mut [f32],
    ) -> Result<((i64, i64, i64, i64), bool), String> {
        let tracker = *self
            .trackers
            .get(&cid)
            .filter(|t| t.active)
            .ok_or_else(|| {
                format!("card {cid} has no retained answer yet; there is nothing to predict")
            })?;
        let ctx = self.catalog.context(cid);
        let card_static = match self.statics.get(&cid) {
            Some(value) => *value,
            None if !self.catalog.cards.contains_key(&cid) => CardStatic::UNKNOWN,
            None => return Err("V2o card statics are not prepared (ensure_statics)".to_string()),
        };
        let (stored, days) = self.history.query_row(
            cid,
            target_ms,
            &ctx,
            &card_static,
            tracker.was_reset,
            tracker.cram_pending,
        )?;
        let keys = [cid, ctx.note_key, ctx.deck_key, ctx.preset_key];
        let baselines = self
            .identity
            .baselines
            .ok_or_else(|| "no calendar baselines before the first review".to_string())?;
        let stored = round_stored(&stored);
        let has_states = self.has_states(&keys);
        if has_states {
            encode_row(&stored, true, keys, days, &self.identity, &baselines, out)?;
        } else {
            let mut scratch = IdentityTable::seeded(0);
            scratch.rng = self.identity.rng.clone();
            for (stream, key) in keys.into_iter().enumerate() {
                if let Some(vector) = self.identity.vectors[stream].get(&key) {
                    scratch.vectors[stream].insert(key, vector.clone());
                }
            }
            scratch.ensure(keys)?;
            encode_row(&stored, true, keys, days, &scratch, &baselines, out)?;
        }
        Ok(((keys[0], keys[1], keys[2], keys[3]), has_states))
    }

    /// Whether the card, note, deck and preset behind `keys` all have
    /// recurrent state. An entity's first retained row draws its identity
    /// vector and creates its state, so the vector's presence answers it. A
    /// card that a catalog update moved to a deck, preset or note without
    /// retained rows fails this until its next row.
    pub(crate) fn has_states(&self, keys: &[i64; 4]) -> bool {
        keys.iter()
            .enumerate()
            .all(|(stream, key)| self.identity.vectors[stream].contains_key(key))
    }

    /// The entity keys a later row of `cid` routes to under the current
    /// catalog (card, note, deck, preset).
    pub(crate) fn routing_keys(&self, cid: i64) -> [i64; 4] {
        let ctx = self.catalog.context(cid);
        [cid, ctx.note_key, ctx.deck_key, ctx.preset_key]
    }

    /// The card's last committed finish and entity keys, for Live candidates.
    pub(crate) fn live_anchor(&self, cid: i64) -> Result<(i64, [i64; 4]), String> {
        let label = if self.blocks.is_some() { "V3o" } else { "V2o" };
        if !self.trackers.get(&cid).is_some_and(|t| t.active) {
            return Err(format!(
                "{label} Live candidate {cid} has no retained answer"
            ));
        }
        let card = self
            .history
            .cards
            .get(&cid)
            .ok_or_else(|| format!("{label} Live candidate {cid} has no retained answer"))?;
        let ctx = self.catalog.context(cid);
        Ok((
            card.last_finish,
            [cid, ctx.note_key, ctx.deck_key, ctx.preset_key],
        ))
    }

    /// Restore the state captured by `undo` (first-before images).
    pub(crate) fn restore(&mut self, undo: V2oUndo) {
        let derived_changed = undo.derived_changed;
        if let Some(s) = undo.scalars {
            self.history.origin_day = s.origin_day;
            self.history.last_finish = s.last_finish;
            self.history.index = s.index;
            self.history.firsts = s.firsts;
            self.user_first_ms = s.user_first_ms;
            self.next_note_label = s.next_note_label;
            self.next_deck_label = s.next_deck_label;
            self.identity.baselines = s.baselines;
        }
        if let Some(rng) = undo.rng {
            self.identity.rng = rng;
        }
        fn put<V>(map: &mut HashMap<i64, V>, entries: Vec<(i64, Option<V>)>) {
            for (key, value) in entries {
                match value {
                    Some(value) => {
                        map.insert(key, value);
                    }
                    None => {
                        map.remove(&key);
                    }
                }
            }
        }
        // Restored trackers carry their earlier first export times: drop their
        // cached statics (refilled by `ensure_statics`).
        for (cid, _) in &undo.trackers {
            if self.statics.remove(cid).is_some() || self.catalog.cards.contains_key(cid) {
                self.statics_pending.push(*cid);
            }
        }
        put(&mut self.trackers, undo.trackers);
        put(&mut self.history.cards, undo.cards);
        put(&mut self.history.day_counts, undo.day_counts);
        put(&mut self.history.note_last, undo.note_last);
        put(&mut self.history.deck_last, undo.deck_last);
        put(&mut self.history.preset_last, undo.preset_last);
        for (stream, entries) in undo.identity.into_iter().enumerate() {
            put(&mut self.identity.vectors[stream], entries);
        }
        put(&mut self.catalog.cards, undo.catalog_cards);
        put(&mut self.catalog.decks, undo.catalog_decks);
        if let Some(blocks) = self.blocks.as_mut() {
            for (cid, previous) in undo.blocks {
                blocks.restore(cid, previous);
            }
        }
        // The static cache only depends on the catalog and the deleted-member
        // timeline; rebuild it lazily only if the undone rows changed those.
        if derived_changed {
            self.statics.clear();
            self.index = None;
            self.statics_complete = false;
            if let Some(blocks) = self.blocks.as_mut() {
                blocks.invalidate();
            }
        }
    }

    /// Apply catalog changes for later rows: upsert cards and decks, remove
    /// deleted cards that have no revlog rows. Committed state is never
    /// rewritten (D7).
    pub(crate) fn update_catalog(
        &mut self,
        cards: &[CardRow],
        decks: &[DeckRow],
        deleted: &[i64],
    ) -> Result<(), String> {
        super::catalog::validate_tables(cards, decks)?;
        for deck in decks {
            self.catalog.decks.insert(
                deck.id,
                DeckMeta {
                    preset: deck.preset,
                    deck_ms: deck.id,
                    preset_ms: deck.preset,
                    reconstructed: false,
                },
            );
        }
        for card in cards {
            self.catalog.cards.insert(
                card.id,
                CardMeta {
                    note: card.note,
                    deck: card.deck,
                    note_ms: card.note,
                    reconstructed: false,
                },
            );
        }
        let mut removed = false;
        for cid in deleted {
            // A deleted card with revlog rows keeps its catalog row until a
            // rebuild, as in V1 (D33): its routes, its inputs and its place
            // among siblings and batch members stay as they are. A card
            // without rows has no state: it leaves now, so later rows use the
            // catalog a rebuild would see.
            if !self.trackers.contains_key(cid) {
                removed |= self.catalog.cards.remove(cid).is_some();
            }
        }
        if cards.is_empty() && decks.is_empty() && !removed {
            return Ok(());
        }
        self.statics.clear();
        self.index = None;
        self.statics_complete = false;
        if let Some(blocks) = self.blocks.as_mut() {
            blocks.invalidate();
        }
        Ok(())
    }

    /// Phase of the day anchor within a day.
    pub(crate) fn rollover_phase_ms(&self) -> i64 {
        self.history.anchor.rem_euclid(DAY_MS)
    }
}

/// The block state a rebuild of a snapshot starts from, from the raw tables
/// alone (`BlockState::for_snapshot`). The history check of a snapshot uses
/// the same function, so it compares a state with exactly what a rebuild
/// would assign.
pub(crate) fn snapshot_blocks(
    revlog: &[RawRevlogRow],
    cards: &[CardRow],
    population: BlockPopulation,
) -> Result<BlockState, String> {
    let mut order: Vec<usize> = (0..revlog.len()).collect();
    order.sort_by_key(|&i| (revlog[i].id, i));
    snapshot_blocks_in_order(order.iter().map(|&i| &revlog[i]), cards, population)
}

/// `snapshot_blocks` for rows already in processing order (revlog ID, then
/// input position).
pub(crate) fn snapshot_blocks_in_order<'a>(
    rows: impl Iterator<Item = &'a RawRevlogRow> + Clone,
    cards: &[CardRow],
    population: BlockPopulation,
) -> Result<BlockState, String> {
    let first_export = super::raw::first_exports(rows.clone());
    let committed = CommittedRows::cards(rows);
    let present: Vec<(i64, i64)> = cards.iter().map(|card| (card.id, card.note)).collect();
    BlockState::for_snapshot(population, &present, &first_export, &committed)
}

/// A card's creation time under the block rule. A card without a cards row
/// (deleted, so reconstructed) has no note time: a reconstructed note is not
/// a time.
fn block_time(cid: i64, card: Option<&CardMeta>, first_export: Option<i64>) -> Option<i64> {
    let note_ms = card
        .filter(|card| !card.reconstructed)
        .map(|card| card.note_ms);
    creation_time(cid, note_ms, first_export)
}

fn validate_rows(rows: &[RawRevlogRow]) -> Result<(), String> {
    for row in rows {
        row.check_duration()?;
    }
    Ok(())
}
