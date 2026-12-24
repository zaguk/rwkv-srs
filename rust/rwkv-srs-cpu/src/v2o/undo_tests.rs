//! What undo puts back when two journaled maps hold one key value: every map
//! keeps first-before images of its own. V2o's state, and V3o's (the same
//! state with creation blocks).

use super::catalog::{CardRow, DeckRow};
use super::encoding::IdentityTable;
use super::raw::RawRevlogRow;
use super::state::{RowOutcome, Step, V2oState, V2oUndo};
use crate::v3o::blocks::BlockPopulation;

const T0: i64 = 1_700_000_000_000;
const DAY: i64 = 86_400_000;
const DECK: i64 = T0 - 500 * DAY;
const PRESET: i64 = T0 - 600 * DAY;
/// Identity streams, in the order of `Step::ids`.
const DECKS: usize = 2;
const PRESETS: usize = 3;

/// The `n`-th review of the test: a learn row of `cid`.
fn learn(n: i64, cid: i64) -> RawRevlogRow {
    RawRevlogRow {
        id: T0 + 30 * DAY + n * 60_000,
        cid,
        ease: 3,
        time: 5_000,
        kind: 0,
        factor: 2500,
    }
}

fn snapshot(revlog: &[RawRevlogRow], cards: &[CardRow], decks: &[DeckRow], v3o: bool) -> V2oState {
    let blocks = v3o.then_some(BlockPopulation::AllCards);
    V2oState::from_snapshot_with_blocks(revlog, cards, decks, T0, IdentityTable::seeded(7), blocks)
        .expect("snapshot")
        .0
}

fn commit(state: &mut V2oState, row: RawRevlogRow, undo: Option<&mut V2oUndo>) -> Step {
    match state.append(&row, 0, undo).expect("append") {
        RowOutcome::Retained(step, _) => step,
        _ => panic!("the row is retained"),
    }
}

/// Everything an append changes that a later row reads.
fn assert_same(state: &V2oState, expected: &V2oState) {
    assert_eq!(state.catalog.cards, expected.catalog.cards);
    assert_eq!(state.catalog.decks, expected.catalog.decks);
    assert_eq!(state.trackers, expected.trackers);
    assert_eq!(state.history, expected.history);
    assert_eq!(state.identity.vectors, expected.identity.vectors);
    assert_eq!(state.identity.baselines, expected.identity.baselines);
    let draws = |state: &V2oState| {
        let mut rng = state.identity.rng.clone();
        [rng.random_u32(), rng.random_u32(), rng.random_u32()]
    };
    assert_eq!(draws(state), draws(expected));
    assert_eq!(
        (
            state.user_first_ms,
            state.next_note_label,
            state.next_deck_label
        ),
        (
            expected.user_first_ms,
            expected.next_note_label,
            expected.next_deck_label
        )
    );
    let blocks = |state: &V2oState| state.blocks.as_ref().map(|blocks| blocks.assigned.clone());
    assert_eq!(blocks(state), blocks(expected));
}

fn assert_same_steps(steps: &[Step], expected: &[Step]) {
    assert_eq!(steps.len(), expected.len());
    for (step, expected) in steps.iter().zip(expected) {
        assert_eq!(step.ids, expected.ids);
        assert_eq!(step.block, expected.block);
        assert_eq!(step.query, expected.query);
        assert_eq!(step.answer, expected.answer);
    }
}

/// Undo `row` on `state`, then check that nothing of it is left: the state is
/// `state` as it was, and later rows get what they get without the undo.
fn undo_leaves_no_trace(state: &mut V2oState, row: RawRevlogRow, later: &[RawRevlogRow]) -> Step {
    let before = state.clone();
    let mut undo = V2oUndo::default();
    let step = commit(state, row, Some(&mut undo));
    state.restore(undo);
    assert_same(state, &before);
    let mut twin = before;
    let after: Vec<Step> = later.iter().map(|&row| commit(state, row, None)).collect();
    let expected: Vec<Step> = later
        .iter()
        .map(|&row| commit(&mut twin, row, None))
        .collect();
    assert_same_steps(&after, &expected);
    assert_same(state, &twin);
    step
}

/// Without a decks table, the first deck made for a card without a cards row
/// has the key of its own preset: one value in the catalog's decks and in the
/// preset identity vectors.
#[test]
fn undo_takes_back_the_preset_of_the_first_reconstructed_deck() {
    for v3o in [false, true] {
        let (a, x, y) = (T0, T0 - 400 * DAY, T0 - 300 * DAY);
        let cards = [CardRow {
            id: a,
            note: a,
            deck: DECK,
        }];
        for revlog in [vec![], vec![learn(0, a)]] {
            let mut state = snapshot(&revlog, &cards, &[], v3o);
            let later = [learn(11, y), learn(12, x), learn(13, y)];
            let step = undo_leaves_no_trace(&mut state, learn(10, x), &later);
            assert_eq!(step.ids.2, step.ids.3, "the case this test is about");
            assert!(state.catalog.decks.contains_key(&step.ids.2));
            assert!(state.identity.vectors[PRESETS].contains_key(&step.ids.3));
        }
    }
}

/// A card without a cards row whose ID is the ID of the deck it is put in:
/// one value in the catalog's cards and in the deck identity vectors.
#[test]
fn undo_takes_back_a_deck_with_the_id_of_the_card_put_in_it() {
    for v3o in [false, true] {
        let (a, x, y) = (DECK + 60_000, DECK, DECK + 120_000);
        let cards = [CardRow {
            id: a,
            note: a,
            deck: DECK,
        }];
        let decks = [DeckRow {
            id: DECK,
            preset: PRESET,
            parent: 0,
        }];
        let mut state = snapshot(&[], &cards, &decks, v3o);
        assert!(!state.identity.vectors[DECKS].contains_key(&DECK));
        let later = [learn(11, y), learn(12, x), learn(13, a)];
        let step = undo_leaves_no_trace(&mut state, learn(10, x), &later);
        assert_eq!(
            (step.ids.0, step.ids.2),
            (x, x),
            "the case this test is about"
        );
    }
}
