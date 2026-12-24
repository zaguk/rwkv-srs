//! Online block assignment on V2o's input state (plan §6, B1 to B4): what a
//! card's first committed row gets when cards enter in and out of creation
//! order, and what undo puts back.

use super::blocks::BlockPopulation;
use crate::v2o::catalog::{CardRow, DeckRow};
use crate::v2o::encoding::IdentityTable;
use crate::v2o::raw::RawRevlogRow;
use crate::v2o::state::{RowOutcome, Step, V2oState, V2oUndo};

const T0: i64 = 1_700_000_000_000;
const MINUTE: i64 = 60_000;
const DECK: i64 = 1_600_000_000_000;
const PRESET: i64 = 1_500_000_000_000;
/// Reviews happen long after the cards were made.
const REVIEWS: i64 = T0 + 30 * 86_400_000;

fn card(id: i64) -> CardRow {
    CardRow {
        id,
        note: id,
        deck: DECK,
    }
}

fn decks() -> Vec<DeckRow> {
    vec![DeckRow {
        id: DECK,
        preset: PRESET,
        parent: 0,
    }]
}

/// The `n`-th review of the test: a learn row of `cid`.
fn learn(n: i64, cid: i64) -> RawRevlogRow {
    RawRevlogRow {
        id: REVIEWS + n * MINUTE,
        cid,
        ease: 3,
        time: 5_000,
        kind: 0,
        factor: 2500,
    }
}

fn snapshot(
    cards: &[CardRow],
    revlog: &[RawRevlogRow],
    population: BlockPopulation,
) -> (V2oState, Vec<Step>) {
    V2oState::from_snapshot_with_blocks(
        revlog,
        cards,
        &decks(),
        T0,
        IdentityTable::seeded(7),
        Some(population),
    )
    .expect("snapshot")
}

fn all_cards(cards: &[i64], reviewed: &[i64]) -> V2oState {
    let cards: Vec<CardRow> = cards.iter().map(|&id| card(id)).collect();
    let revlog: Vec<RawRevlogRow> = reviewed
        .iter()
        .enumerate()
        .map(|(n, &cid)| learn(n as i64, cid))
        .collect();
    snapshot(&cards, &revlog, BlockPopulation::AllCards).0
}

/// Commit one row and return its block key.
fn commit(state: &mut V2oState, row: RawRevlogRow) -> i64 {
    match state.append(&row, 0, None).expect("append") {
        RowOutcome::Retained(step, _) => step.block.expect("V3o steps carry a block"),
        other => panic!("row was not retained: {other:?}"),
    }
}

/// The block keys one whole replay gives each card.
fn rebuilt(cards: &[i64], reviewed: &[i64]) -> Vec<(i64, i64)> {
    let cards: Vec<CardRow> = cards.iter().map(|&id| card(id)).collect();
    let revlog: Vec<RawRevlogRow> = reviewed
        .iter()
        .enumerate()
        .map(|(n, &cid)| learn(n as i64, cid))
        .collect();
    let (_, steps) = snapshot(&cards, &revlog, BlockPopulation::AllCards);
    steps
        .iter()
        .map(|step| (step.ids.0, step.block.expect("block")))
        .collect()
}

#[test]
fn a_new_card_joins_the_latest_block_or_starts_one() {
    let (a, b) = (T0, T0 + MINUTE);
    let mut state = all_cards(&[a, b], &[a, b]);
    // made two minutes after the latest card: the sitting goes on
    let c = T0 + 3 * MINUTE;
    state.update_catalog(&[card(c)], &[], &[]).unwrap();
    assert_eq!(commit(&mut state, learn(10, c)), a);
    // made two hours later: a new sitting
    let d = c + 120 * MINUTE;
    state.update_catalog(&[card(d)], &[], &[]).unwrap();
    assert_eq!(commit(&mut state, learn(11, d)), d);
    // later rows keep the keys
    assert_eq!(commit(&mut state, learn(12, b)), a);
    assert_eq!(commit(&mut state, learn(13, d)), d);
    // and a rebuild of the grown collection groups the cards the same way
    assert_eq!(
        rebuilt(&[a, b, c, d], &[a, b, c, d]),
        vec![(a, a), (b, a), (c, a), (d, d)]
    );
}

#[test]
fn a_new_card_starts_a_block_when_the_latest_one_is_full() {
    let cards: Vec<i64> = (0..25).map(|i| T0 + i * 1_000).collect();
    let mut state = all_cards(&cards, &cards);
    let next = T0 + 25 * 1_000;
    state.update_catalog(&[card(next)], &[], &[]).unwrap();
    assert_eq!(commit(&mut state, learn(100, next)), next);
}

#[test]
fn an_unreviewed_card_has_a_block_before_its_first_review() {
    // B is unreviewed in the snapshot and sits between A and C: all three
    // are one sitting, so C belongs with A although they are 16 minutes apart.
    let (a, b, c) = (T0, T0 + 8 * MINUTE, T0 + 16 * MINUTE);
    let mut state = all_cards(&[a, b, c], &[a, c]);
    assert_eq!(state.blocks.as_ref().unwrap().key(c), Some(a));
    assert_eq!(commit(&mut state, learn(10, b)), a);
}

#[test]
fn an_older_card_regroups_only_cards_without_committed_rows() {
    // A and C are 16 minutes apart: two sittings. D follows C.
    let (a, c, d) = (T0, T0 + 16 * MINUTE, T0 + 17 * MINUTE);
    let mut state = all_cards(&[a, c, d], &[a, c]);
    assert_eq!(state.blocks.as_ref().unwrap().key(c), Some(c));
    // An import adds B between them: now A, B, C, D are one sitting.
    let b = T0 + 8 * MINUTE;
    state.update_catalog(&[card(b)], &[], &[]).unwrap();
    // C has committed rows: it keeps its block until a rebuild.
    assert_eq!(commit(&mut state, learn(10, c)), c);
    // B and D had none: they take the rule's block, whose first keyed card is A.
    assert_eq!(commit(&mut state, learn(11, b)), a);
    assert_eq!(commit(&mut state, learn(12, d)), a);
    // A rebuild puts all four together.
    assert_eq!(
        rebuilt(&[a, b, c, d], &[a, c, b, d]),
        vec![(a, a), (c, a), (b, a), (d, a)]
    );
}

#[test]
fn deleting_an_unreviewed_card_moves_the_cuts_for_uncommitted_cards_only() {
    let (a, b, c, e) = (T0, T0 + 8 * MINUTE, T0 + 16 * MINUTE, T0 + 24 * MINUTE);
    // A and C are committed in one block, held together by B.
    let mut state = all_cards(&[a, b, c, e], &[a, c]);
    assert_eq!(state.blocks.as_ref().unwrap().key(c), Some(a));
    state.update_catalog(&[], &[], &[b]).unwrap();
    assert!(!state.catalog.cards.contains_key(&b));
    // Without B the rule cuts between A and C. C keeps its committed block,
    // and E, which the rule now groups with C, follows C's key.
    assert_eq!(commit(&mut state, learn(10, c)), a);
    assert_eq!(commit(&mut state, learn(11, e)), a);
    // A rebuild separates A from C and E: the history check must report it (B6).
    assert_eq!(
        rebuilt(&[a, c, e], &[a, c, e]),
        vec![(a, a), (c, c), (e, c)]
    );

    // With only A committed, the deletion regroups nothing that has memory:
    // C starts its own block, as a rebuild gives it.
    let mut state = all_cards(&[a, b, c, e], &[a]);
    state.update_catalog(&[], &[], &[b]).unwrap();
    assert_eq!(commit(&mut state, learn(10, c)), c);
    assert_eq!(commit(&mut state, learn(11, e)), c);
}

#[test]
fn a_deleted_card_with_rows_keeps_its_place_until_a_rebuild() {
    let (a, b, c) = (T0, T0 + 8 * MINUTE, T0 + 16 * MINUTE);
    let mut state = all_cards(&[a, b, c], &[a, b]);
    // B has rows: the deletion leaves it in the catalog (V2o's D33), so C
    // still belongs to the sitting B holds together.
    state.update_catalog(&[], &[], &[b]).unwrap();
    assert!(state.catalog.cards.contains_key(&b));
    assert_eq!(commit(&mut state, learn(10, c)), a);
}

#[test]
fn a_card_reviewed_before_its_id_is_retimed_when_that_review_arrives() {
    // B's ID is later than every review; its note was made a minute after A.
    let (a, b) = (T0, REVIEWS + 86_400_000);
    let cards = [
        card(a),
        CardRow {
            id: b,
            note: T0 + MINUTE,
            deck: DECK,
        },
    ];
    let (mut state, _) = snapshot(&cards, &[learn(0, a)], BlockPopulation::AllCards);
    // Unreviewed, B is timed by its own ID: far from A.
    let index = state.blocks.as_ref().unwrap().index().unwrap();
    assert_ne!(index.block_of(a), index.block_of(b));
    // Its first review is earlier than its ID, so its note times it: A's sitting.
    assert_eq!(commit(&mut state, learn(10, b)), a);
    let (_, steps) = snapshot(
        &cards,
        &[learn(0, a), learn(10, b)],
        BlockPopulation::AllCards,
    );
    assert_eq!(steps[1].block, Some(a));
}

#[test]
fn a_card_first_seen_as_deleted_is_timed_by_its_own_id_or_not_at_all() {
    let a = T0;
    let mut state = all_cards(&[a], &[a]);
    // No cards row, made a minute after A and reviewed later: A's sitting.
    let x = T0 + MINUTE;
    assert_eq!(commit(&mut state, learn(10, x)), a);
    assert!(state.catalog.cards[&x].reconstructed);
    // No cards row and an ID later than its first review: no time, alone.
    let y = REVIEWS + 86_400_000;
    assert_eq!(commit(&mut state, learn(11, y)), y);
    // A rebuild agrees.
    let revlog = [learn(0, a), learn(10, x), learn(11, y)];
    let (_, steps) = snapshot(&[card(a)], &revlog, BlockPopulation::AllCards);
    let blocks: Vec<Option<i64>> = steps.iter().map(|step| step.block).collect();
    assert_eq!(blocks, vec![Some(a), Some(a), Some(y)]);
}

#[test]
fn undo_puts_block_keys_back() {
    let (a, b, c) = (T0, T0 + MINUTE, T0 + 300 * MINUTE);
    let mut state = all_cards(&[a, b, c], &[a]);
    let before = state.blocks.as_ref().unwrap().assigned.clone();

    // a card joining a keyed block, and a card starting one
    for (n, cid, key) in [(10, b, a), (11, c, c)] {
        let mut undo = V2oUndo::default();
        let outcome = state.append(&learn(n, cid), 0, Some(&mut undo)).unwrap();
        let RowOutcome::Retained(step, _) = outcome else {
            panic!("retained")
        };
        assert_eq!(step.block, Some(key));
        assert_eq!(state.blocks.as_ref().unwrap().key(cid), Some(key));
        state.restore(undo);
        assert_eq!(state.blocks.as_ref().unwrap().assigned, before);
        assert_eq!(state.blocks.as_ref().unwrap().key(cid), None);
    }

    // a block whose first key was undone is free again: the next card to
    // commit in it gives the key
    let d = c + MINUTE;
    state.update_catalog(&[card(d)], &[], &[]).unwrap();
    assert_eq!(commit(&mut state, learn(12, d)), d);
    assert_eq!(commit(&mut state, learn(13, c)), d);

    // undoing a deleted card's first row also takes the card out of the rule
    let x = T0 + 2 * MINUTE;
    let before = state.blocks.as_ref().unwrap().assigned.clone();
    let mut undo = V2oUndo::default();
    state.append(&learn(14, x), 0, Some(&mut undo)).unwrap();
    assert_eq!(state.blocks.as_ref().unwrap().key(x), Some(a));
    state.restore(undo);
    assert_eq!(state.blocks.as_ref().unwrap().assigned, before);
    assert!(!state.catalog.cards.contains_key(&x));
    assert_eq!(commit(&mut state, learn(15, b)), a);
    assert_eq!(
        state.blocks.as_ref().unwrap().index().unwrap().block_of(x),
        None
    );
}

#[test]
fn injected_blocks_survive_catalog_changes() {
    let (a, b, c) = (T0, T0 + MINUTE, T0 + 2 * MINUTE);
    let cards = [card(a), card(b), card(c)];
    let table = vec![(a, 5), (b, 9), (c, 5)];
    let (mut state, steps) = snapshot(&cards, &[learn(0, a)], BlockPopulation::Injected(table));
    assert_eq!(steps[0].block, Some(a));
    state
        .update_catalog(&[card(T0 + 30_000)], &[], &[])
        .unwrap();
    assert_eq!(commit(&mut state, learn(10, c)), a);
    assert_eq!(commit(&mut state, learn(11, b)), b);
    // a card outside the injected table cannot be committed
    assert!(state.append(&learn(12, T0 + 30_000), 0, None).is_err());
}

#[test]
fn v2o_state_has_no_blocks() {
    let (mut state, steps) = V2oState::from_snapshot(
        &[learn(0, T0)],
        &[card(T0), card(T0 + MINUTE)],
        &decks(),
        T0,
        IdentityTable::seeded(7),
    )
    .unwrap();
    assert!(state.blocks.is_none());
    assert_eq!(steps[0].block, None);
    match state.append(&learn(1, T0 + MINUTE), 0, None).unwrap() {
        RowOutcome::Retained(step, _) => assert_eq!(step.block, None),
        other => panic!("row was not retained: {other:?}"),
    }
}
