//! Creation blocks: the entity of V3o's sixth recurrent stream.
//!
//! A block is a run of at most 25 cards made in one sitting. The rule is the
//! reference bundle's (`rwkv/v3_acd_blocks.py`, rule
//! `pace_k5_guards_1min_60min_first10min_then_pieces_of_25_v1`), as
//! `tests/v3o/reference.py` implements it:
//!
//! 1. a card's creation time is its own ID when that is not later than its
//!    first export row, else its note's ID when that is not later, else
//!    unknown (a deleted card has no note);
//! 2. the timed cards are ordered by that time, ties by card ID;
//! 3. a sitting ends before a card when the gap to it exceeds a threshold:
//!    10 minutes for a sitting's first gap, afterwards 5 times the sitting's
//!    average gap so far, held between 1 and 60 minutes;
//! 4. every sitting is cut into consecutive pieces of 25 cards;
//! 5. a card without a known time is alone in its block.
//!
//! The rule covers every card of the catalog, reviewed or not, so a card's
//! block depends on creation times only and does not move as cards are
//! reviewed. The model was trained with blocks cut the same way. A test can
//! give each card's block instead ([`BlockPopulation::Injected`]).
//!
//! **Keys.** Executors, recurrent state and checkpoints never see the rule.
//! They see one `i64` key per committed row, and two rows share block memory
//! exactly when their keys are equal. A block's key is the ID of the first
//! card that committed a row in it. A card's key is fixed at its first
//! committed row and kept until a rebuild, whatever happens to the set of
//! cards afterwards.

use crate::v2o::HashMap;

pub(crate) const RULE: &str = "pace_k5_guards_1min_60min_first10min_then_pieces_of_25_v1";
pub(crate) const PACE_MULTIPLE: f64 = 5.0;
pub(crate) const LOWEST_BREAK_MS: f64 = 60_000.0;
pub(crate) const HIGHEST_BREAK_MS: f64 = 3_600_000.0;
pub(crate) const FIRST_GAP_BREAK_MS: f64 = 600_000.0;
pub(crate) const PIECE: usize = 25;
const CODEC_MAGIC: &[u8; 8] = b"RWV3OBL1";

/// Where a state's blocks come from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum BlockPopulation {
    /// The rule over every card of the catalog, reviewed or not (the
    /// product).
    AllCards,
    /// Blocks given per card (card ID to label), for qualification runs that
    /// replay part of a history with the blocks of the whole. Sorted by card.
    Injected(Vec<(i64, i64)>),
}

impl BlockPopulation {
    /// The setting's tag in a checkpoint. Tag 1 named the rule over the
    /// reviewed cards only, a qualification setting for the weights of
    /// `v3-acd-w1`; it is no longer written or read.
    pub(crate) fn tag(&self) -> u8 {
        match self {
            Self::AllCards => 0,
            Self::Injected(_) => 2,
        }
    }
}

/// Step 1 of the rule. `note_ms` is `None` for a card without a note (a
/// deleted card: a reconstructed note is not a time); `first_export` is
/// `None` for a card without an export row, which is timed by its own ID.
pub(crate) fn creation_time(
    id: i64,
    note_ms: Option<i64>,
    first_export: Option<i64>,
) -> Option<i64> {
    let first = first_export.unwrap_or(i64::MAX);
    if id >= 0 && id <= first {
        Some(id)
    } else {
        note_ms.filter(|&note| note >= 0 && note <= first)
    }
}

/// Step 3: the sitting of each card, for ascending creation times.
pub(crate) fn sittings(times: &[i64]) -> Vec<usize> {
    let mut out = Vec::with_capacity(times.len());
    let (mut sitting, mut count, mut total) = (0usize, 0u64, 0.0f64);
    for (position, &time) in times.iter().enumerate() {
        if position > 0 {
            let gap = time - times[position - 1];
            debug_assert!(gap >= 0, "creation times must be ascending");
            let threshold = if count == 0 {
                FIRST_GAP_BREAK_MS
            } else {
                (PACE_MULTIPLE * total / count as f64)
                    .max(LOWEST_BREAK_MS)
                    .min(HIGHEST_BREAK_MS)
            };
            if gap as f64 > threshold {
                sitting += 1;
                count = 0;
                total = 0.0;
            } else {
                count += 1;
                total += gap as f64;
            }
        }
        out.push(sitting);
    }
    out
}

/// The rule's grouping of one set of cards. Blocks are numbered from 0 in
/// creation order, cards without a known time last (by card ID), which is
/// the bundle's numbering.
///
/// The grouped cards are kept in order, so a card that joins the set is
/// inserted and the blocks are cut again in one pass (`insert`).
#[derive(Clone, Debug, Default)]
pub(crate) struct BlockIndex {
    /// The cards in block order: the grouped cards by value and card ID,
    /// then the cards that are alone in their block, by card ID.
    order: Vec<i64>,
    /// The value each grouped card is ordered by: its creation time, or its
    /// label when the blocks are injected.
    values: Vec<i64>,
    /// Where each block starts in `order`, and the end.
    starts: Vec<usize>,
    /// Each card's value (`None`: alone in its block).
    value_of: HashMap<i64, Option<i64>>,
    /// The values are injected labels, not creation times.
    labelled: bool,
}

impl BlockIndex {
    /// Steps 2 to 5 over `(card ID, creation time)` pairs.
    pub(crate) fn from_times(cards: impl Iterator<Item = (i64, Option<i64>)>) -> Self {
        let mut timed: Vec<(i64, i64)> = Vec::new();
        let mut untimed: Vec<i64> = Vec::new();
        for (id, time) in cards {
            match time {
                Some(time) => timed.push((time, id)),
                None => untimed.push(id),
            }
        }
        timed.sort_unstable();
        untimed.sort_unstable();
        let mut value_of: HashMap<i64, Option<i64>> =
            HashMap::with_capacity_and_hasher(timed.len() + untimed.len(), Default::default());
        value_of.extend(timed.iter().map(|&(time, id)| (id, Some(time))));
        value_of.extend(untimed.iter().map(|&id| (id, None)));
        let mut index = Self {
            order: timed.iter().map(|&(_, id)| id).chain(untimed).collect(),
            values: timed.iter().map(|&(time, _)| time).collect(),
            starts: Vec::new(),
            value_of,
            labelled: false,
        };
        index.cut();
        index
    }

    /// Blocks given per card: cards with one label form one block.
    pub(crate) fn from_labels(table: &[(i64, i64)]) -> Self {
        let mut by_label: Vec<(i64, i64)> =
            table.iter().map(|&(card, label)| (label, card)).collect();
        by_label.sort_unstable();
        let mut index = Self {
            order: by_label.iter().map(|&(_, card)| card).collect(),
            values: by_label.iter().map(|&(label, _)| label).collect(),
            starts: Vec::new(),
            value_of: table
                .iter()
                .map(|&(card, label)| (card, Some(label)))
                .collect(),
            labelled: true,
        };
        index.cut();
        index
    }

    /// Steps 3 to 5 over the ordered cards: where each block starts.
    fn cut(&mut self) {
        self.starts.clear();
        if self.labelled {
            for position in 0..self.values.len() {
                if position == 0 || self.values[position - 1] != self.values[position] {
                    self.starts.push(position);
                }
            }
        } else {
            let sitting = sittings(&self.values);
            let mut in_piece = 0usize;
            for position in 0..self.values.len() {
                if position == 0 || sitting[position] != sitting[position - 1] || in_piece == PIECE
                {
                    self.starts.push(position);
                    in_piece = 0;
                }
                in_piece += 1;
            }
        }
        self.starts.extend(self.values.len()..=self.order.len());
    }

    /// A card joins the set the rule covers: the grouping `from_times` gives
    /// for the set with the card. `false`, and nothing changes, when this
    /// index cannot take it: the card is already a member, or the blocks are
    /// injected.
    pub(crate) fn insert(&mut self, card: i64, time: Option<i64>) -> bool {
        if self.labelled || self.value_of.contains_key(&card) {
            return false;
        }
        let position = match time {
            Some(time) => {
                let position = self.grouped_position(time, card);
                self.values.insert(position, time);
                position
            }
            None => {
                let alone = &self.order[self.values.len()..];
                self.values.len() + alone.partition_point(|&other| other < card)
            }
        };
        self.order.insert(position, card);
        self.value_of.insert(card, time);
        self.cut();
        true
    }

    /// Where `(value, card)` stands among the grouped cards.
    fn grouped_position(&self, value: i64, card: i64) -> usize {
        let (mut low, mut high) = (0usize, self.values.len());
        while low < high {
            let middle = low + (high - low) / 2;
            if (self.values[middle], self.order[middle]) < (value, card) {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        low
    }

    pub(crate) fn blocks(&self) -> usize {
        self.starts.len().saturating_sub(1)
    }

    /// The block number of a card of the population.
    pub(crate) fn block_of(&self, card: i64) -> Option<usize> {
        let position = match *self.value_of.get(&card)? {
            Some(value) => self.grouped_position(value, card),
            None => {
                let alone = &self.order[self.values.len()..];
                self.values.len() + alone.binary_search(&card).ok()?
            }
        };
        Some(self.starts.partition_point(|&start| start <= position) - 1)
    }

    pub(crate) fn members(&self, block: usize) -> &[i64] {
        &self.order[self.starts[block]..self.starts[block + 1]]
    }

    /// `(card ID, creation time, block number)` of every card, in block order.
    pub(crate) fn table(&self) -> impl Iterator<Item = (i64, Option<i64>, usize)> + '_ {
        (0..self.blocks()).flat_map(move |block| {
            (self.starts[block]..self.starts[block + 1]).map(move |position| {
                let time = self.values.get(position).filter(|_| !self.labelled);
                (self.order[position], time.copied(), block)
            })
        })
    }

    /// The key of a block: that of its first member (in order) that has one.
    fn key(&self, block: usize, assigned: &HashMap<i64, i64>) -> Option<i64> {
        self.members(block)
            .iter()
            .find_map(|card| assigned.get(card).copied())
    }
}

/// Block state of one runtime: the committed card-to-key table, the
/// population setting, and a derived index of the rule's current grouping.
#[derive(Clone, Debug)]
pub(crate) struct BlockState {
    pub(crate) population: BlockPopulation,
    /// Committed state: the key of every card that has a committed row.
    pub(crate) assigned: HashMap<i64, i64>,
    /// Derived, never persisted. Dropped whenever the population or a
    /// creation time changes, except that a card joining the catalog is
    /// taken in place (`join`).
    index: Option<BlockIndex>,
}

impl BlockState {
    pub(crate) fn new(population: BlockPopulation) -> Self {
        Self {
            population,
            assigned: HashMap::default(),
            index: None,
        }
    }

    /// The block state a rebuild of a snapshot gives: the rule's grouping of
    /// the snapshot's cards, and a key for every card with a committed row.
    ///
    /// `present` lists the snapshot's cards rows as (card ID, note ID).
    /// `first_export` holds every export card's first export row.
    /// `committed` lists the cards with a committed row in the order of
    /// their first committed row by the online rule (`CommittedRows`), so a
    /// block gets the same key here as it would get online. A committed card
    /// without a cards row is a deleted card: it has no note time.
    pub(crate) fn for_snapshot(
        population: BlockPopulation,
        present: &[(i64, i64)],
        first_export: &HashMap<i64, i64>,
        committed: &[i64],
    ) -> Result<Self, String> {
        let notes: HashMap<i64, i64> = present.iter().copied().collect();
        let time = |card: i64| {
            creation_time(
                card,
                notes.get(&card).copied(),
                first_export.get(&card).copied(),
            )
        };
        let index = match &population {
            BlockPopulation::Injected(table) => BlockIndex::from_labels(table),
            BlockPopulation::AllCards => BlockIndex::from_times(
                present
                    .iter()
                    .map(|&(card, _)| card)
                    .chain(
                        committed
                            .iter()
                            .copied()
                            .filter(|card| !notes.contains_key(card)),
                    )
                    .map(|card| (card, time(card))),
            ),
        };
        let mut state = Self::new(population);
        state.set_index(index);
        for &card in committed {
            state.commit(card)?;
        }
        Ok(state)
    }

    /// Deterministic bytes of the committed block state for checkpoints: the
    /// population (with its table when blocks are injected) and the
    /// card-to-key table sorted by card. The index is derived, not stored.
    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(32 + 16 * self.assigned.len());
        bytes.extend_from_slice(CODEC_MAGIC);
        bytes.push(self.population.tag());
        let mut pairs = |pairs: &[(i64, i64)]| {
            bytes.extend_from_slice(&(pairs.len() as u64).to_le_bytes());
            for &(card, value) in pairs {
                bytes.extend_from_slice(&card.to_le_bytes());
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        };
        if let BlockPopulation::Injected(table) = &self.population {
            pairs(table);
        }
        let mut assigned: Vec<(i64, i64)> = self.assigned.iter().map(|(&c, &k)| (c, k)).collect();
        assigned.sort_unstable();
        pairs(&assigned);
        bytes
    }

    /// The state `encode` wrote. Refuses anything `encode` cannot have
    /// written: unsorted or repeated cards, and a key that does not name a
    /// card holding that key (a key is its block's first committed card).
    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, String> {
        let truncated = || "V3o block state is truncated".to_string();
        let mut at = 0usize;
        let mut take = |n: usize| -> Result<&[u8], String> {
            let end = at.checked_add(n).filter(|&end| end <= bytes.len());
            let end = end.ok_or_else(truncated)?;
            let slice = &bytes[at..end];
            at = end;
            Ok(slice)
        };
        if take(CODEC_MAGIC.len())? != CODEC_MAGIC {
            return Err("not a V3o block state payload".to_string());
        }
        let tag = take(1)?[0];
        let mut pairs = |name: &str| -> Result<Vec<(i64, i64)>, String> {
            let count = u64::from_le_bytes(take(8)?.try_into().expect("8 bytes"));
            let count = usize::try_from(count).map_err(|_| truncated())?;
            let raw = take(count.checked_mul(16).ok_or_else(truncated)?)?;
            let pairs: Vec<(i64, i64)> = raw
                .chunks_exact(16)
                .map(|pair| {
                    (
                        i64::from_le_bytes(pair[..8].try_into().expect("8 bytes")),
                        i64::from_le_bytes(pair[8..].try_into().expect("8 bytes")),
                    )
                })
                .collect();
            if pairs.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
                return Err(format!("V3o block state lists {name} out of order"));
            }
            Ok(pairs)
        };
        let population = match tag {
            0 => BlockPopulation::AllCards,
            2 => BlockPopulation::Injected(pairs("injected cards")?),
            other => return Err(format!("unknown V3o block population {other}")),
        };
        let assigned: HashMap<i64, i64> = pairs("committed cards")?.into_iter().collect();
        if at != bytes.len() {
            return Err("V3o block state has trailing bytes".to_string());
        }
        if assigned.values().any(|key| assigned.get(key) != Some(key)) {
            return Err("V3o block state has a key that is not its block's first card".to_string());
        }
        Ok(Self {
            population,
            assigned,
            index: None,
        })
    }

    /// The key a row of `card` would be routed by as the cards stand: its
    /// committed key, or the key its first committed row would get. Needs
    /// the index for a card without a key. Commits nothing.
    pub(crate) fn peek(&self, card: i64) -> Option<i64> {
        if let Some(&key) = self.assigned.get(&card) {
            return Some(key);
        }
        let index = self.index.as_ref()?;
        let block = index.block_of(card)?;
        Some(index.key(block, &self.assigned).unwrap_or(card))
    }

    pub(crate) fn has_index(&self) -> bool {
        self.index.is_some()
    }

    /// The set of cards or a creation time changed: regroup at the next use.
    /// Injected blocks do not depend on either.
    pub(crate) fn invalidate(&mut self) {
        if !matches!(self.population, BlockPopulation::Injected(_)) {
            self.index = None;
        }
    }

    /// A card joined the catalog with creation time `time`. Under the rule a
    /// prepared index takes the card in place, which gives the grouping a
    /// regroup would give. Otherwise as `invalidate`.
    pub(crate) fn join(&mut self, card: i64, time: Option<i64>) {
        let taken = matches!(self.population, BlockPopulation::AllCards)
            && self
                .index
                .as_mut()
                .is_some_and(|index| index.insert(card, time));
        if !taken {
            self.invalidate();
        }
    }

    /// Install the grouping of the current cards.
    pub(crate) fn set_index(&mut self, index: BlockIndex) {
        self.index = Some(index);
    }

    pub(crate) fn index(&self) -> Option<&BlockIndex> {
        self.index.as_ref()
    }

    /// The key a committed row of `card` uses. Fixed at the card's first
    /// committed row: the key of the block the rule puts the card in now if
    /// a card of that block already has one, and otherwise the card's own
    /// ID. Requires the index (`has_index`) for a card without a key.
    pub(crate) fn commit(&mut self, card: i64) -> Result<i64, String> {
        if let Some(&key) = self.assigned.get(&card) {
            return Ok(key);
        }
        let index = self
            .index
            .as_ref()
            .ok_or_else(|| "V3o block index is not prepared".to_string())?;
        let block = index
            .block_of(card)
            .ok_or_else(|| format!("card {card} has no creation block"))?;
        let key = index.key(block, &self.assigned).unwrap_or(card);
        self.assigned.insert(card, key);
        Ok(key)
    }

    /// The key of a card that has a committed row. Only such a card can be
    /// queried, so prediction never needs the rule.
    pub(crate) fn key(&self, card: i64) -> Option<i64> {
        self.assigned.get(&card).copied()
    }

    /// How many blocks have a committed row, and so a recurrent memory. A
    /// key is a card of its own block, so each block has one self-keyed card.
    pub(crate) fn committed_blocks(&self) -> usize {
        self.assigned
            .iter()
            .filter(|(card, key)| card == key)
            .count()
    }

    /// Put a card's committed key back to an earlier value (undo).
    pub(crate) fn restore(&mut self, card: i64, previous: Option<i64>) {
        match previous {
            Some(key) => {
                self.assigned.insert(card, key);
            }
            None => {
                self.assigned.remove(&card);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blocks_of(cards: &[(i64, Option<i64>)]) -> Vec<usize> {
        let index = BlockIndex::from_times(cards.iter().copied());
        cards
            .iter()
            .map(|&(id, _)| index.block_of(id).expect("card is in the index"))
            .collect()
    }

    #[test]
    fn creation_time_prefers_the_card_then_the_note() {
        assert_eq!(creation_time(100, Some(50), Some(100)), Some(100));
        assert_eq!(creation_time(100, Some(50), None), Some(100));
        assert_eq!(creation_time(101, Some(50), Some(100)), Some(50));
        assert_eq!(creation_time(101, Some(100), Some(100)), Some(100));
        assert_eq!(creation_time(101, Some(101), Some(100)), None);
        assert_eq!(creation_time(101, None, Some(100)), None);
    }

    #[test]
    fn the_first_gap_is_judged_against_ten_minutes() {
        assert_eq!(sittings(&[0, 600_000]), vec![0, 0]);
        assert_eq!(sittings(&[0, 600_001]), vec![0, 1]);
    }

    #[test]
    fn later_gaps_are_judged_against_five_times_the_pace_within_the_guards() {
        // pace 100 s: the threshold is 500 s
        assert_eq!(sittings(&[0, 100_000, 600_000]), vec![0, 0, 0]);
        assert_eq!(sittings(&[0, 100_000, 600_001]), vec![0, 0, 1]);
        // pace 1 s: the threshold is the 1-minute floor, not 5 s
        assert_eq!(sittings(&[0, 1_000, 61_000]), vec![0, 0, 0]);
        assert_eq!(sittings(&[0, 1_000, 61_001]), vec![0, 0, 1]);
        // pace 30 min (gaps of 10 and 50): the threshold is the 60-minute
        // ceiling, not 150 min
        assert_eq!(
            sittings(&[0, 600_000, 3_600_000, 7_200_000]),
            vec![0, 0, 0, 0]
        );
        assert_eq!(
            sittings(&[0, 600_000, 3_600_000, 7_200_001]),
            vec![0, 0, 0, 1]
        );
        // a gap that ends a sitting starts a fresh pace
        assert_eq!(sittings(&[0, 1_000, 61_001, 661_001]), vec![0, 0, 1, 1]);
    }

    #[test]
    fn sittings_are_cut_into_pieces_of_25() {
        let cards: Vec<(i64, Option<i64>)> =
            (0..26).map(|i| (1_000 + i, Some(1_000 + i))).collect();
        let blocks = blocks_of(&cards);
        assert!(blocks[..25].iter().all(|&b| b == 0));
        assert_eq!(blocks[25], 1);
        assert!(blocks_of(&cards[..25]).iter().all(|&b| b == 0));
    }

    #[test]
    fn ties_follow_the_card_id_and_untimed_cards_are_alone_and_last() {
        let blocks = blocks_of(&[
            (30, Some(10)),
            (20, Some(10)),
            (5, None),
            (4, None),
            (40, Some(10_000_000)),
        ]);
        assert_eq!(blocks, vec![0, 0, 3, 2, 1]);
        let index = BlockIndex::from_times([(30, Some(10)), (20, Some(10))].into_iter());
        assert_eq!(index.members(0), &[20, 30]);
    }

    /// Deterministic creation times in bursts, with ties, breaks of every
    /// kind and cards without a time.
    fn scrambled_cards(count: i64) -> (Vec<(i64, Option<i64>)>, impl FnMut(u64) -> u64) {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move |bound: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % bound
        };
        let mut cards = Vec::new();
        let mut time = 0i64;
        for id in 1..=count {
            time += match next(60) {
                0 => 4_000_000,
                1 => 700_000,
                2 => 200_000,
                3..=6 => 0,
                _ => next(90_000) as i64,
            };
            cards.push((id * 7, (next(12) != 0).then_some(time)));
        }
        for position in (1..cards.len()).rev() {
            cards.swap(position, next(position as u64 + 1) as usize);
        }
        (cards, next)
    }

    #[test]
    fn a_joining_card_gives_the_grouping_of_the_whole_set() {
        let (cards, _) = scrambled_cards(500);
        let mut index = BlockIndex::from_times(std::iter::empty());
        assert_eq!(index.blocks(), 0);
        for (joined, &(card, time)) in cards.iter().enumerate() {
            assert!(index.insert(card, time));
            let whole = BlockIndex::from_times(cards[..=joined].iter().copied());
            let table: Vec<_> = index.table().collect();
            assert_eq!(table, whole.table().collect::<Vec<_>>());
            assert_eq!(index.blocks(), whole.blocks());
            for &(member, _, block) in &table {
                assert_eq!(index.block_of(member), Some(block));
                assert_eq!(whole.block_of(member), Some(block));
            }
        }
        // a member cannot join again, and nothing changes
        let before: Vec<_> = index.table().collect();
        assert!(!index.insert(cards[0].0, Some(1)));
        assert_eq!(index.table().collect::<Vec<_>>(), before);
        assert_eq!(index.block_of(-1), None);
        // more than one piece, more than one sitting and cards alone
        assert!(index.blocks() > 50);
        assert!((0..index.blocks()).any(|block| index.members(block).len() == PIECE));
    }

    #[test]
    fn a_joined_state_routes_as_a_regrouped_state() {
        let (cards, mut next) = scrambled_cards(300);
        let (first, later) = cards.split_at(120);
        let mut joined = BlockState::new(BlockPopulation::AllCards);
        joined.set_index(BlockIndex::from_times(first.iter().copied()));
        let mut regrouped = joined.clone();
        let mut members: Vec<(i64, Option<i64>)> = first.to_vec();
        for &(card, time) in later {
            // some earlier cards commit rows between the joins
            for _ in 0..2 {
                let (committed, _) = members[next(members.len() as u64) as usize];
                assert_eq!(joined.commit(committed), regrouped.commit(committed));
            }
            members.push((card, time));
            joined.join(card, time);
            assert!(joined.has_index());
            regrouped.invalidate();
            regrouped.set_index(BlockIndex::from_times(members.iter().copied()));
            for &(member, _) in &members {
                assert_eq!(joined.peek(member), regrouped.peek(member));
            }
            assert_eq!(joined.commit(card), regrouped.commit(card));
        }
        assert_eq!(joined.assigned, regrouped.assigned);
        // undoing a commit gives the earlier routes back in both
        let (last, _) = *members.last().unwrap();
        joined.restore(last, None);
        regrouped.restore(last, None);
        for &(member, _) in &members {
            assert_eq!(joined.peek(member), regrouped.peek(member));
        }
    }

    #[test]
    fn only_the_rule_over_all_cards_takes_a_joining_card_in_place() {
        let mut all = BlockState::new(BlockPopulation::AllCards);
        all.set_index(BlockIndex::from_times((1..=3).map(|id| (id, Some(id)))));
        all.join(4, Some(4));
        assert!(all.has_index());
        assert!(all.peek(4).is_some());
        let mut injected = BlockState::new(BlockPopulation::Injected(vec![(7, 1), (8, 0)]));
        injected.set_index(BlockIndex::from_labels(&[(7, 1), (8, 0)]));
        injected.join(9, Some(9));
        assert!(injected.has_index());
        assert_eq!(injected.peek(9), None);
        // without a prepared index there is nothing to take the card
        let mut all = BlockState::new(BlockPopulation::AllCards);
        all.join(4, Some(4));
        assert!(!all.has_index());
    }

    #[test]
    fn a_block_key_is_its_first_committed_card_and_survives_regrouping() {
        let mut state = BlockState::new(BlockPopulation::AllCards);
        state.set_index(BlockIndex::from_times((1..=3).map(|id| (id, Some(id)))));
        assert_eq!(state.key(2), None);
        assert_eq!(state.commit(2), Ok(2));
        assert_eq!(state.commit(1), Ok(2));
        assert_eq!(state.key(1), Some(2));
        // card 1 leaves and the rest is regrouped: committed cards keep their key
        state.invalidate();
        state.set_index(BlockIndex::from_times(
            [(2, Some(2)), (3, Some(9_000_000))].into_iter(),
        ));
        assert_eq!(state.commit(2), Ok(2));
        assert_eq!(state.commit(3), Ok(3));
        // undoing the first commit of a block frees its key
        state.restore(3, None);
        assert_eq!(state.key(3), None);
        state.restore(2, None);
        state.restore(1, None);
        state.set_index(BlockIndex::from_times((1..=3).map(|id| (id, Some(id)))));
        assert_eq!(state.commit(3), Ok(3));
        assert_eq!(state.commit(1), Ok(3));
    }

    #[test]
    fn injected_labels_group_cards_and_are_not_invalidated() {
        let mut state = BlockState::new(BlockPopulation::Injected(vec![(7, 1), (8, 0), (9, 1)]));
        state.set_index(BlockIndex::from_labels(&[(7, 1), (8, 0), (9, 1)]));
        state.invalidate();
        assert_eq!(state.commit(9), Ok(9));
        assert_eq!(state.commit(7), Ok(9));
        assert_eq!(state.commit(8), Ok(8));
        assert!(state.commit(10).is_err());
    }

    #[test]
    fn the_checkpoint_codec_round_trips_and_refuses_what_it_did_not_write() {
        for population in [
            BlockPopulation::AllCards,
            BlockPopulation::Injected(vec![(10, 7), (11, 7), (12, -3)]),
        ] {
            let mut state = BlockState::new(population.clone());
            state.set_index(BlockIndex::from_labels(&[(10, 7), (11, 7), (12, -3)]));
            for card in [11, 12, 10] {
                state.commit(card).unwrap();
            }
            let bytes = state.encode();
            let back = BlockState::decode(&bytes).unwrap();
            assert_eq!(back.population, population);
            assert_eq!(back.assigned, state.assigned);
            assert_eq!(back.key(10), Some(11));
            // The rule's grouping is derived state: it is not saved.
            assert!(!back.has_index());
            assert_eq!(back.encode(), bytes);
            // Every shorter payload and every longer one is refused.
            for cut in 0..bytes.len() {
                assert!(BlockState::decode(&bytes[..cut]).is_err(), "cut at {cut}");
            }
            let mut longer = bytes.clone();
            longer.push(0);
            assert!(BlockState::decode(&longer).is_err());
        }
        let empty = BlockState::new(BlockPopulation::AllCards).encode();
        assert!(BlockState::decode(&empty).unwrap().assigned.is_empty());
        let table = |tag: u8, pairs: &[(i64, i64)]| {
            let mut bytes = CODEC_MAGIC.to_vec();
            bytes.push(tag);
            bytes.extend_from_slice(&(pairs.len() as u64).to_le_bytes());
            for (card, key) in pairs {
                bytes.extend_from_slice(&card.to_le_bytes());
                bytes.extend_from_slice(&key.to_le_bytes());
            }
            bytes
        };
        assert!(BlockState::decode(&table(0, &[(1, 1), (2, 1)])).is_ok());
        let refused = |bytes: Vec<u8>| BlockState::decode(&bytes).unwrap_err();
        assert!(refused(table(3, &[])).contains("unknown V3o block population"));
        // Tag 1 was the rule over the reviewed cards only (the weights of
        // `v3-acd-w1`): no longer a setting.
        assert!(refused(table(1, &[])).contains("unknown V3o block population"));
        assert!(refused(table(0, &[(2, 2), (1, 2)])).contains("out of order"));
        assert!(refused(table(0, &[(1, 1), (1, 1)])).contains("out of order"));
        // A key names the first committed card of its block, which holds it too.
        assert!(refused(table(0, &[(1, 2), (2, 1)])).contains("not its block's first card"));
        assert!(refused(table(0, &[(1, 5)])).contains("not its block's first card"));
        let mut other_magic = table(0, &[]);
        other_magic[7] = b'2';
        assert!(refused(other_magic).contains("not a V3o block state payload"));
    }
}
