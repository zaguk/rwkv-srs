//! The collection catalog: present cards and decks (raw IDs), augmented with
//! the reconstruction, entity keys, and the card-static stored columns 43-46.

use std::collections::BTreeMap;

use super::{HashMap, HashSet};

use super::raw::SnapshotAnalysis;
use super::reconstruction::{
    reconstruct, ReconstructedDeck, Reconstruction, ReconstructionConfig, ReconstructionInputs,
};
use super::{SYNTHETIC_BASE, UNKNOWN_KEY};

pub(crate) const BATCH_TOLERANCE_MS: i64 = 1_000;
pub(crate) const BATCH_MIN_CARDS_WITH_DELETED: usize = 10;
pub(crate) const PREMADE_MARGIN_MS: i64 = 86_400_000;

/// A present card: raw card ID, raw note ID and raw home deck ID
/// (`odid` when the card sits in a filtered deck, else `did`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardRow {
    pub(crate) id: i64,
    pub(crate) note: i64,
    pub(crate) deck: i64,
}

/// A deck: raw deck ID, raw options-group (preset) ID and raw parent ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeckRow {
    pub(crate) id: i64,
    pub(crate) preset: i64,
    pub(crate) parent: i64,
}

/// One card of the augmented catalog. `note` and `deck` are entity keys: raw
/// IDs for present cards, reserved keys for reconstructed notes and decks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardMeta {
    pub(crate) note: i64,
    pub(crate) deck: i64,
    /// The note's creation time: its raw ID, or the reconstructed note's
    /// earliest card ID.
    pub(crate) note_ms: i64,
    pub(crate) reconstructed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeckMeta {
    pub(crate) preset: i64,
    /// Creation time used by the premade rule: the raw ID of a present deck,
    /// the estimate of a reconstructed one.
    pub(crate) deck_ms: i64,
    pub(crate) preset_ms: i64,
    pub(crate) reconstructed: bool,
}

/// Card-static stored columns 43-46 before rounding (column 42 depends on the
/// card's first retained review and column 47 on its raw history).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CardStatic {
    /// Rank within the note by card ID (0 when unknown).
    pub(crate) rank: u32,
    /// ln(1 + rank within the note), or -1 when unknown.
    pub(crate) order_placeholder: f64,
    /// 1 inside the note's first creation batch, else 0.
    pub(crate) order_trust: f64,
    pub(crate) likely_batch: f64,
    pub(crate) likely_premade: f64,
}

impl CardStatic {
    pub(crate) const UNKNOWN: Self = Self {
        rank: 0,
        order_placeholder: -1.0,
        order_trust: 0.0,
        likely_batch: 0.0,
        likely_premade: 0.0,
    };
}

/// Entity routing of one card (contract part 3 section 3.2 on the
/// reconstructed tables).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardContext {
    pub(crate) present: bool,
    pub(crate) deck_known: bool,
    pub(crate) note_key: i64,
    pub(crate) deck_key: i64,
    pub(crate) preset_key: i64,
}

/// What the history fingerprint records of the catalog for a committed row
/// of a card that has a cards row: the raw IDs of the card's note, of its
/// home deck and of that deck's preset (0 when the deck has no decks row),
/// then the card's rank among its note's cards and whether it lies in the
/// note's first creation batch (1 or 0). This is the catalog's part in the
/// row's routing and inputs that the cards and decks tables settle on their
/// own, so a caller's snapshot can be compared with it.
///
/// The batch and premade flags are not in it. The premade flag follows from
/// these values and the rows. The batch flag also depends on the cards
/// reconstructed for deleted ones and on which rows had arrived when the row
/// was committed.
pub(crate) type Placement = [i64; 5];

/// A card's place among its note's cards, sorted by ID: its rank, and whether
/// it lies in the note's first creation batch (no gap above the tolerance
/// between consecutive cards up to it).
pub(crate) fn place_in_note(siblings: &[i64], cid: i64) -> (usize, bool) {
    let position = siblings
        .binary_search(&cid)
        .expect("catalog card is its note's sibling");
    let in_first_batch = siblings[..=position]
        .windows(2)
        .all(|pair| pair[1] - pair[0] <= BATCH_TOLERANCE_MS);
    (position, in_first_batch)
}

/// Every card's placement under a snapshot's cards and decks tables.
pub(crate) fn placements(
    cards: &[CardRow],
    decks: &[DeckRow],
) -> Result<HashMap<i64, Placement>, String> {
    validate_tables(cards, decks)?;
    let presets: HashMap<i64, i64> = decks.iter().map(|deck| (deck.id, deck.preset)).collect();
    let mut siblings: HashMap<i64, Vec<i64>> = HashMap::default();
    for card in cards {
        siblings.entry(card.note).or_default().push(card.id);
    }
    for list in siblings.values_mut() {
        list.sort_unstable();
    }
    Ok(cards
        .iter()
        .map(|card| {
            let (rank, first_batch) = place_in_note(&siblings[&card.note], card.id);
            let preset = presets.get(&card.deck).copied().unwrap_or(0);
            let placement = [
                card.note,
                card.deck,
                preset,
                rank as i64,
                i64::from(first_batch),
            ];
            (card.id, placement)
        })
        .collect())
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Catalog {
    pub(crate) cards: HashMap<i64, CardMeta>,
    pub(crate) decks: HashMap<i64, DeckMeta>,
    pub(crate) reconstruction: Reconstruction,
}

pub(crate) fn validate_tables(cards: &[CardRow], decks: &[DeckRow]) -> Result<(), String> {
    let mut seen = HashSet::with_capacity_and_hasher(cards.len(), Default::default());
    for card in cards {
        if card.id <= 0 || card.note <= 0 || card.deck <= 0 {
            return Err(format!(
                "card {} has a non-positive card, note or deck ID; Anki IDs are positive",
                card.id
            ));
        }
        if !seen.insert(card.id) {
            return Err(format!("card {} appears twice in the cards table", card.id));
        }
    }
    let mut seen = HashSet::with_capacity_and_hasher(decks.len(), Default::default());
    for deck in decks {
        if deck.id <= 0 || deck.preset <= 0 {
            return Err(format!(
                "deck {} has a non-positive deck or preset ID; Anki IDs are positive",
                deck.id
            ));
        }
        if !seen.insert(deck.id) {
            return Err(format!("deck {} appears twice in the decks table", deck.id));
        }
    }
    Ok(())
}

impl Catalog {
    /// The catalog of one complete snapshot, deleted cards reconstructed.
    pub(crate) fn from_snapshot(
        cards: &[CardRow],
        decks: &[DeckRow],
        analysis: &SnapshotAnalysis,
        config: &ReconstructionConfig,
    ) -> Result<Self, String> {
        validate_tables(cards, decks)?;
        let present: HashSet<i64> = cards.iter().map(|c| c.id).collect();
        let mut retained: Vec<i64> = analysis.reviews.iter().map(|r| r.cid).collect();
        retained.sort_unstable();
        retained.dedup();
        let deleted: Vec<i64> = retained
            .into_iter()
            .filter(|cid| !present.contains(cid))
            .collect();
        let deleted_set: HashSet<i64> = deleted.iter().copied().collect();
        let deleted_first: Vec<i64> = deleted
            .iter()
            .map(|cid| analysis.first_export.get(cid).copied().unwrap_or(i64::MAX))
            .collect();
        let mut others: Vec<i64> = cards.iter().map(|c| c.id).collect();
        others.extend(
            analysis
                .first_export
                .keys()
                .copied()
                .filter(|cid| !deleted_set.contains(cid)),
        );
        others.sort_unstable();
        others.dedup();
        let present_cards: Vec<(i64, i64)> = cards.iter().map(|c| (c.id, c.deck)).collect();
        let deck_presets: BTreeMap<i64, i64> = decks.iter().map(|d| (d.id, d.preset)).collect();
        let reconstruction = reconstruct(
            &ReconstructionInputs {
                deleted: &deleted,
                deleted_first_ms: &deleted_first,
                other_raw_ids: &others,
                present_cards: &present_cards,
                deck_presets: &deck_presets,
                user_first_ms: analysis.user_first_ms.unwrap_or(0),
            },
            config,
        );

        let mut catalog = Catalog {
            cards: HashMap::with_capacity_and_hasher(
                cards.len() + deleted.len(),
                Default::default(),
            ),
            decks: HashMap::with_capacity_and_hasher(
                decks.len() + reconstruction.decks.len(),
                Default::default(),
            ),
            reconstruction: Reconstruction::default(),
        };
        for card in cards {
            catalog.cards.insert(
                card.id,
                CardMeta {
                    note: card.note,
                    deck: card.deck,
                    note_ms: card.note,
                    reconstructed: false,
                },
            );
        }
        for deck in decks {
            catalog.decks.insert(
                deck.id,
                DeckMeta {
                    preset: deck.preset,
                    deck_ms: deck.id,
                    preset_ms: deck.preset,
                    reconstructed: false,
                },
            );
        }
        for (label, deck) in reconstruction.decks.iter().enumerate() {
            catalog.decks.insert(
                synthetic_key(label),
                DeckMeta {
                    preset: deck.preset.unwrap_or(SYNTHETIC_BASE),
                    deck_ms: deck.deck_ms,
                    preset_ms: deck.preset_ms,
                    reconstructed: true,
                },
            );
        }
        for card in &reconstruction.cards {
            let deck = match card.deck {
                ReconstructedDeck::Borrowed(deck) => deck,
                ReconstructedDeck::Synthetic(label) => synthetic_key(label),
            };
            catalog.cards.insert(
                card.cid,
                CardMeta {
                    note: synthetic_key(card.note_label),
                    deck,
                    note_ms: card.note_ms,
                    reconstructed: true,
                },
            );
        }
        catalog.reconstruction = reconstruction;
        Ok(catalog)
    }

    /// The placement of a card that has a cards row, given its statics. A
    /// card without one (deleted before the snapshot, so reconstructed, or
    /// unknown) has none: no snapshot names its reconstructed note and deck.
    pub(crate) fn placement(&self, cid: i64, card_static: &CardStatic) -> Option<Placement> {
        let card = self.cards.get(&cid).filter(|card| !card.reconstructed)?;
        let preset = self.decks.get(&card.deck).map_or(0, |deck| deck.preset);
        Some([
            card.note,
            card.deck,
            preset,
            i64::from(card_static.rank),
            i64::from(card_static.order_trust == 1.0),
        ])
    }

    pub(crate) fn context(&self, cid: i64) -> CardContext {
        match self.cards.get(&cid) {
            Some(card) => {
                let preset = self.decks.get(&card.deck).map(|deck| deck.preset);
                CardContext {
                    present: true,
                    deck_known: preset.is_some(),
                    note_key: card.note,
                    deck_key: card.deck,
                    preset_key: preset.unwrap_or(UNKNOWN_KEY),
                }
            }
            // Unreachable after reconstruction for retained cards; kept for
            // the contract's legacy rules.
            None => CardContext {
                present: false,
                deck_known: false,
                note_key: -1 - cid,
                deck_key: UNKNOWN_KEY,
                preset_key: UNKNOWN_KEY,
            },
        }
    }

    /// Columns 43-46 for every catalog card (contract part 2), given t(X).
    pub(crate) fn static_table(
        &self,
        first_export: &HashMap<i64, i64>,
    ) -> HashMap<i64, CardStatic> {
        let index = StaticIndex::build(
            self,
            |cid| first_export.get(&cid).copied(),
            first_export.keys().copied(),
        );
        self.cards
            .keys()
            .map(|&cid| {
                let t = first_export.get(&cid).copied().unwrap_or(i64::MAX);
                (cid, index.card_static(self, cid, t))
            })
            .collect()
    }
}

/// One member of the creation timeline used by `likely_batch`.
#[derive(Clone, Copy, Debug)]
struct Member {
    creation: i64,
    /// Note code of a present card; 0 for a deleted member.
    note: u64,
}

/// Whether a present card joins the creation timeline by its own creation
/// time or by its note's, given its first export time `t`.
pub(crate) fn member_conditions(id: i64, note_ms: i64, t: i64) -> (bool, bool) {
    (id >= 0 && id <= t, note_ms >= 0 && note_ms <= t)
}

/// Derived lookup structures for the card-static columns 43-46: notes'
/// siblings and the creation timeline. Rebuilt whenever the catalog or the
/// set of export cids outside it changes; never persisted.
#[derive(Clone, Debug, Default)]
pub(crate) struct StaticIndex {
    siblings: HashMap<i64, Vec<i64>>,
    members: Vec<Member>,
    creation: HashMap<i64, i64>,
    /// Per member: its run's (start, end) member indices (gaps <= 1,000 ms).
    run_of: Vec<(usize, usize)>,
    /// Deleted members before each index (len members + 1).
    deleted_before: Vec<usize>,
    /// Per member: the first index of its run at which two distinct present
    /// notes have been seen (`usize::MAX` if never).
    second_note_at: Vec<usize>,
}

impl StaticIndex {
    /// `first_export(cid)` is t(cid); `export_cids` lists every cid with an
    /// export row (deleted members are those outside the catalog).
    pub(crate) fn build(
        catalog: &Catalog,
        first_export: impl Fn(i64) -> Option<i64>,
        export_cids: impl Iterator<Item = i64>,
    ) -> Self {
        let mut siblings: HashMap<i64, Vec<i64>> = HashMap::default();
        for (&cid, card) in &catalog.cards {
            siblings.entry(card.note).or_default().push(cid);
        }
        for list in siblings.values_mut() {
            list.sort_unstable();
        }
        let mut present_ids: Vec<i64> = catalog.cards.keys().copied().collect();
        present_ids.sort_unstable();
        let mut note_codes: HashMap<i64, u64> = HashMap::default();
        for &id in &present_ids {
            let next = note_codes.len() as u64 + 1;
            note_codes.entry(catalog.cards[&id].note).or_insert(next);
        }
        let mut members = Vec::new();
        let mut creation_of = HashMap::default();
        for &id in &present_ids {
            let card = &catalog.cards[&id];
            let t = first_export(id).unwrap_or(i64::MAX);
            let (card_ok, note_ok) = member_conditions(id, card.note_ms, t);
            if card_ok || note_ok {
                let creation = if card_ok { id } else { card.note_ms };
                creation_of.insert(id, creation);
                members.push(Member {
                    creation,
                    note: note_codes[&card.note],
                });
            }
        }
        let mut deleted: Vec<(i64, i64)> = export_cids
            .filter(|cid| !catalog.cards.contains_key(cid))
            .filter_map(|cid| first_export(cid).map(|t| (cid, t)))
            .collect();
        deleted.sort_unstable();
        deleted.dedup();
        for (cid, t) in deleted {
            if cid >= 0 && cid <= t {
                members.push(Member {
                    creation: cid,
                    note: 0,
                });
            }
        }
        members.sort_by_key(|m| m.creation);
        // Run boundaries, deleted prefix counts and the two-notes point of
        // each run, so a card's batch flag is a lookup instead of a run scan
        // (large imports form runs of tens of thousands of cards).
        let n = members.len();
        let mut run_of = vec![(0usize, 0usize); n];
        let mut second_note_at = vec![usize::MAX; n];
        let mut start = 0;
        while start < n {
            let mut end = start + 1;
            while end < n && members[end].creation - members[end - 1].creation <= BATCH_TOLERANCE_MS
            {
                end += 1;
            }
            let mut first_note = 0u64;
            let mut second = usize::MAX;
            for (index, member) in members.iter().enumerate().take(end).skip(start) {
                if member.note == 0 {
                    continue;
                }
                if first_note == 0 {
                    first_note = member.note;
                } else if member.note != first_note {
                    second = index;
                    break;
                }
            }
            for index in start..end {
                run_of[index] = (start, end);
                second_note_at[index] = second;
            }
            start = end;
        }
        let mut deleted_before = Vec::with_capacity(n + 1);
        deleted_before.push(0);
        for member in &members {
            deleted_before
                .push(deleted_before.last().copied().unwrap_or(0) + usize::from(member.note == 0));
        }
        Self {
            siblings,
            members,
            creation: creation_of,
            run_of,
            deleted_before,
            second_note_at,
        }
    }

    /// Columns 43-46 of one catalog card (UNKNOWN for a card outside it), with
    /// `t` its first export time (`i64::MAX` before its first export row).
    pub(crate) fn card_static(&self, catalog: &Catalog, cid: i64, t: i64) -> CardStatic {
        let Some(card) = catalog.cards.get(&cid) else {
            return CardStatic::UNKNOWN;
        };
        let (position, in_first_batch) = place_in_note(&self.siblings[&card.note], cid);
        let mut result = CardStatic {
            rank: position as u32,
            order_placeholder: (position as f64).ln_1p(),
            order_trust: if in_first_batch { 1.0 } else { 0.0 },
            likely_batch: 0.0,
            likely_premade: 0.0,
        };
        let Some(&creation) = self.creation.get(&cid) else {
            return result;
        };
        // X's run: the maximal chain of members with gaps <= 1,000 ms around
        // X, counted up to the last member created no later than t.
        let at = self.members.partition_point(|m| m.creation < creation);
        debug_assert!(at < self.members.len() && self.members[at].creation == creation);
        let (run_start, run_end) = self.run_of[at];
        let end = self
            .members
            .partition_point(|m| m.creation <= t)
            .clamp(run_start, run_end);
        let size = end - run_start;
        let deleted = self.deleted_before[end] - self.deleted_before[run_start];
        let two_notes = self.second_note_at[at] < end;
        if size > 0 && (two_notes || (size >= BATCH_MIN_CARDS_WITH_DELETED && deleted >= 1)) {
            result.likely_batch = 1.0;
        }
        let deck_ms = catalog.decks.get(&card.deck).map_or(0, |deck| deck.deck_ms);
        if deck_ms > 1 && deck_ms - creation >= PREMADE_MARGIN_MS && t >= deck_ms {
            result.likely_premade = 1.0;
        }
        result
    }
}

pub(crate) fn synthetic_key(label: usize) -> i64 {
    SYNTHETIC_BASE + label as i64
}
