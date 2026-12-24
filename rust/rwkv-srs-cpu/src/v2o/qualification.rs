//! Snapshot replay of the V2o input front end, and a private Python hook that
//! exposes every stage for qualification against the reference bundle and
//! `tests/v2o/reference.py`. The hook is not public API.

use std::collections::HashMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use super::catalog::{CardRow, Catalog, DeckRow};
use super::encoding::{encode_row, round_stored, IdentityTable, StoredBf16};
use super::features::{HistoryState, ReviewFacts};
use super::raw::{analyze_snapshot, RawRevlogRow};
use super::reconstruction::ReconstructionConfig;
use super::{ENCODED_WIDTH, PROJECTED_WIDTH, STORED_WIDTH};

/// One model row of a snapshot replay.
#[derive(Clone, Debug)]
pub(crate) struct SnapshotRow {
    pub(crate) ordinal: usize,
    pub(crate) is_query: bool,
    pub(crate) stored: StoredBf16,
    pub(crate) days: (i64, i64),
    /// card, note, deck, preset keys (the user stream has one entity).
    pub(crate) keys: [i64; 4],
}

pub(crate) struct SnapshotReplay {
    pub(crate) catalog: Catalog,
    pub(crate) rows: Vec<SnapshotRow>,
}

/// Replay a complete raw snapshot (reference semantics) into model rows.
pub(crate) fn replay_snapshot(
    revlog: &[RawRevlogRow],
    cards: &[CardRow],
    decks: &[DeckRow],
    anchor: i64,
) -> Result<SnapshotReplay, String> {
    for row in revlog {
        row.check_duration()?;
    }
    let analysis = analyze_snapshot(revlog);
    let catalog =
        Catalog::from_snapshot(cards, decks, &analysis, &ReconstructionConfig::default())?;
    let statics = catalog.static_table(&analysis.first_export);
    let mut history = HistoryState::new(anchor);
    let mut rows = Vec::with_capacity(analysis.reviews.len() * 2);
    for review in &analysis.reviews {
        let ctx = catalog.context(review.cid);
        let card_static = statics
            .get(&review.cid)
            .copied()
            .unwrap_or(super::catalog::CardStatic::UNKNOWN);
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
        let review_rows = history.review_rows(&facts, &ctx, &card_static)?;
        let keys = [review.cid, ctx.note_key, ctx.deck_key, ctx.preset_key];
        if let Some(query) = review_rows.query {
            rows.push(SnapshotRow {
                ordinal: review.ordinal,
                is_query: true,
                stored: round_stored(&query),
                days: review_rows.query_days,
                keys,
            });
        }
        rows.push(SnapshotRow {
            ordinal: review.ordinal,
            is_query: false,
            stored: round_stored(&review_rows.answer),
            days: review_rows.answer_days,
            keys,
        });
        history.commit(&facts, &ctx);
    }
    Ok(SnapshotReplay { catalog, rows })
}

fn chunks<const N: usize>(values: &[i64], name: &str) -> PyResult<Vec<[i64; N]>> {
    if values.len() % N != 0 {
        return Err(PyValueError::new_err(format!(
            "{name} must hold {N} values per row"
        )));
    }
    Ok(values
        .chunks_exact(N)
        .map(|c| <[i64; N]>::try_from(c).expect("exact chunk"))
        .collect())
}

fn f32_bytes<'py>(py: Python<'py>, values: &[f32]) -> Bound<'py, PyBytes> {
    PyBytes::new_bound(py, bytemuck::cast_slice(values))
}

pub(crate) fn i64_bytes<'py>(py: Python<'py>, values: &[i64]) -> Bound<'py, PyBytes> {
    PyBytes::new_bound(py, bytemuck::cast_slice(values))
}

/// Qualification hook: every stage of a snapshot replay as little-endian
/// buffers. `revlog` holds 8 values per row (id, cid, ease, time, type, ivl,
/// lastIvl, factor), `cards` 3 (id, note, home deck), `decks` 3 (id, preset,
/// parent). `identity` maps stream index (0 card, 1 note, 2 deck, 3 preset) to
/// {entity key: vector}; with `baselines` it freezes the encoding draws.
/// Otherwise the runtime draws from `seed`.
#[pyfunction]
#[pyo3(signature = (revlog, cards, decks, anchor_ms, identity=None, baselines=None, seed=5489))]
pub(crate) fn v2o_qualification_snapshot<'py>(
    py: Python<'py>,
    revlog: Vec<i64>,
    cards: Vec<i64>,
    decks: Vec<i64>,
    anchor_ms: i64,
    identity: Option<HashMap<usize, HashMap<i64, Vec<f32>>>>,
    baselines: Option<Vec<i64>>,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let revlog: Vec<RawRevlogRow> = chunks::<8>(&revlog, "revlog")?
        .into_iter()
        .map(|r| RawRevlogRow {
            id: r[0],
            cid: r[1],
            ease: r[2],
            time: r[3],
            kind: r[4],
            factor: r[7],
        })
        .collect();
    let cards: Vec<CardRow> = chunks::<3>(&cards, "cards")?
        .into_iter()
        .map(|c| CardRow {
            id: c[0],
            note: c[1],
            deck: c[2],
        })
        .collect();
    let decks: Vec<DeckRow> = chunks::<3>(&decks, "decks")?
        .into_iter()
        .map(|d| DeckRow {
            id: d[0],
            preset: d[1],
            parent: d[2],
        })
        .collect();
    let replay =
        replay_snapshot(&revlog, &cards, &decks, anchor_ms).map_err(PyValueError::new_err)?;

    let mut table = identity_table(identity, baselines, seed)?;
    let n = replay.rows.len();
    let mut stored = Vec::with_capacity(n * STORED_WIDTH);
    let mut projected = vec![0.0f32; n * PROJECTED_WIDTH];
    let mut encoded = vec![0.0f32; n * ENCODED_WIDTH];
    let mut ordinal = Vec::with_capacity(n);
    let mut is_query = Vec::with_capacity(n);
    let mut day = Vec::with_capacity(n);
    let mut first_day = Vec::with_capacity(n);
    let mut keys = Vec::with_capacity(n * 4);
    for (i, row) in replay.rows.iter().enumerate() {
        stored.extend_from_slice(&row.stored);
        super::encoding::project(
            &row.stored,
            &mut projected[i * PROJECTED_WIDTH..(i + 1) * PROJECTED_WIDTH],
        )
        .map_err(PyValueError::new_err)?;
        let baselines = table.baselines().map_err(PyValueError::new_err)?;
        table.ensure(row.keys).map_err(PyValueError::new_err)?;
        encode_row(
            &row.stored,
            row.is_query,
            row.keys,
            row.days,
            &table,
            &baselines,
            &mut encoded[i * ENCODED_WIDTH..(i + 1) * ENCODED_WIDTH],
        )
        .map_err(PyValueError::new_err)?;
        ordinal.push(row.ordinal as i64);
        is_query.push(i64::from(row.is_query));
        day.push(row.days.0);
        first_day.push(row.days.1);
        keys.extend_from_slice(&row.keys);
    }
    let rec = &replay.catalog.reconstruction;
    let mut rec_cards = Vec::with_capacity(rec.cards.len() * 4);
    for card in &replay.catalog.reconstruction.cards {
        let meta = &replay.catalog.cards[&card.cid];
        rec_cards.extend_from_slice(&[card.cid, meta.note, meta.deck, meta.note_ms]);
    }
    let mut rec_decks: Vec<i64> = Vec::new();
    let mut deck_keys: Vec<(&i64, &super::catalog::DeckMeta)> =
        replay.catalog.decks.iter().collect();
    deck_keys.sort_by_key(|(k, _)| **k);
    for (key, deck) in deck_keys {
        rec_decks.extend_from_slice(&[
            *key,
            deck.preset,
            deck.deck_ms,
            deck.preset_ms,
            i64::from(deck.reconstructed),
        ]);
    }

    let out = PyDict::new_bound(py);
    out.set_item("rows", n)?;
    out.set_item("ordinal", i64_bytes(py, &ordinal))?;
    out.set_item("is_query", i64_bytes(py, &is_query))?;
    out.set_item("stored", f32_bytes(py, &stored))?;
    out.set_item("projected", f32_bytes(py, &projected))?;
    out.set_item("encoded", f32_bytes(py, &encoded))?;
    out.set_item("day_offsets", i64_bytes(py, &day))?;
    out.set_item("day_offsets_first", i64_bytes(py, &first_day))?;
    out.set_item("keys", i64_bytes(py, &keys))?;
    out.set_item("reconstructed_cards", i64_bytes(py, &rec_cards))?;
    out.set_item("decks", i64_bytes(py, &rec_decks))?;
    out.set_item("baselines", table.baselines.map(|b| b.to_vec()))?;
    out.set_item("deleted_cards", rec.cards.len())?;
    out.set_item("synthetic_decks", rec.decks.len())?;
    out.set_item("notes", rec.notes)?;
    out.set_item("borrowed", rec.borrowed)?;
    Ok(out)
}

/// Identity draws for a replay: the fixture's frozen vectors and baselines
/// when both are given, else the runtime's seeded generator.
pub(crate) fn identity_table(
    identity: Option<HashMap<usize, HashMap<i64, Vec<f32>>>>,
    baselines: Option<Vec<i64>>,
    seed: u64,
) -> PyResult<IdentityTable> {
    Ok(match (identity, baselines) {
        (Some(identity), Some(baselines)) => {
            let mut vectors: [super::HashMap<i64, Vec<f32>>; 4] = Default::default();
            for (stream, map) in identity {
                if stream >= 4 {
                    return Err(PyValueError::new_err("identity stream index must be 0-3"));
                }
                vectors[stream] = map.into_iter().collect();
            }
            let baselines: [i64; 7] = baselines
                .try_into()
                .map_err(|_| PyValueError::new_err("baselines must hold 7 values"))?;
            IdentityTable::frozen(vectors, baselines)
        }
        (None, None) => IdentityTable::seeded(seed),
        _ => {
            return Err(PyValueError::new_err(
                "pass identity and baselines together",
            ))
        }
    })
}

pub(crate) fn parse_tables(
    revlog: &[i64],
    cards: &[i64],
    decks: &[i64],
) -> PyResult<(Vec<RawRevlogRow>, Vec<CardRow>, Vec<DeckRow>)> {
    let revlog = chunks::<8>(revlog, "revlog")?
        .into_iter()
        .map(|r| RawRevlogRow {
            id: r[0],
            cid: r[1],
            ease: r[2],
            time: r[3],
            kind: r[4],
            factor: r[7],
        })
        .collect();
    let cards = chunks::<3>(cards, "cards")?
        .into_iter()
        .map(|c| CardRow {
            id: c[0],
            note: c[1],
            deck: c[2],
        })
        .collect();
    let decks = chunks::<3>(decks, "decks")?
        .into_iter()
        .map(|d| DeckRow {
            id: d[0],
            preset: d[1],
            parent: d[2],
        })
        .collect();
    Ok((revlog, cards, decks))
}

/// Steps as little-endian buffers. `block` (one key per step) is present
/// when the steps carry creation blocks (V3o).
pub(crate) fn steps_dict<'py>(
    py: Python<'py>,
    steps: &[super::state::Step],
) -> PyResult<Bound<'py, PyDict>> {
    let mut ordinal = Vec::with_capacity(steps.len());
    let mut ids = Vec::with_capacity(steps.len() * 4);
    let block: Option<Vec<i64>> = steps.iter().map(|step| step.block).collect();
    let mut has_query = Vec::with_capacity(steps.len());
    let mut query = Vec::new();
    let mut answer = Vec::with_capacity(steps.len() * ENCODED_WIDTH);
    for step in steps {
        ordinal.push(step.ordinal as i64);
        ids.extend_from_slice(&[step.ids.0, step.ids.1, step.ids.2, step.ids.3]);
        has_query.push(i64::from(step.query.is_some()));
        if let Some(q) = &step.query {
            query.extend_from_slice(q);
        }
        answer.extend_from_slice(&step.answer);
    }
    let out = PyDict::new_bound(py);
    out.set_item("steps", steps.len())?;
    out.set_item("ordinal", i64_bytes(py, &ordinal))?;
    out.set_item("ids", i64_bytes(py, &ids))?;
    if let Some(block) = block.filter(|_| !steps.is_empty()) {
        out.set_item("block", i64_bytes(py, &block))?;
    }
    out.set_item("has_query", i64_bytes(py, &has_query))?;
    out.set_item("query", f32_bytes(py, &query))?;
    out.set_item("answer", f32_bytes(py, &answer))?;
    Ok(out)
}

/// Qualification hook: replay the rows finishing before `split_ms` as a
/// snapshot, then append the rest one raw row at a time (in revlog-id order).
/// With `undo_check`, every appended row is first applied under an undo
/// journal, restored, and applied again; both applications must agree.
/// Returns the full replay's steps and the split run's steps. With
/// `block_population` (V3o: `"all"`, or `"injected"` with
/// `injected_blocks`), both runs also assign creation blocks.
#[pyfunction]
#[pyo3(signature = (revlog, cards, decks, anchor_ms, split_ms, seed=5489, undo_check=true, block_population=None, injected_blocks=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn v2o_qualification_incremental<'py>(
    py: Python<'py>,
    revlog: Vec<i64>,
    cards: Vec<i64>,
    decks: Vec<i64>,
    anchor_ms: i64,
    split_ms: i64,
    seed: u64,
    undo_check: bool,
    block_population: Option<&str>,
    injected_blocks: Option<Vec<i64>>,
) -> PyResult<Bound<'py, PyDict>> {
    use super::state::{RowOutcome, V2oState, V2oUndo};
    let (revlog, cards, decks) = parse_tables(&revlog, &cards, &decks)?;
    let err = |e: String| PyValueError::new_err(e);
    let blocks = match block_population {
        Some(population) => Some(crate::v3o::qualification::parse_population(
            population,
            injected_blocks,
        )?),
        None if injected_blocks.is_some() => {
            return Err(PyValueError::new_err(
                "injected blocks need block_population=\"injected\"",
            ))
        }
        None => None,
    };
    let (_, full) = V2oState::from_snapshot_with_blocks(
        &revlog,
        &cards,
        &decks,
        anchor_ms,
        IdentityTable::seeded(seed),
        blocks.clone(),
    )
    .map_err(err)?;
    let prefix: Vec<usize> = (0..revlog.len())
        .filter(|&i| revlog[i].id < split_ms)
        .collect();
    let prefix_rows: Vec<RawRevlogRow> = prefix.iter().map(|&i| revlog[i]).collect();
    let (mut state, mut steps) = V2oState::from_snapshot_with_blocks(
        &prefix_rows,
        &cards,
        &decks,
        anchor_ms,
        IdentityTable::seeded(seed),
        blocks,
    )
    .map_err(err)?;
    for step in &mut steps {
        step.ordinal = prefix[step.ordinal];
    }
    let mut rest: Vec<usize> = (0..revlog.len())
        .filter(|&i| revlog[i].id >= split_ms)
        .collect();
    rest.sort_by_key(|&i| (revlog[i].id, i));
    let mut undo_mismatches = 0usize;
    for i in rest {
        if undo_check {
            let mut undo = V2oUndo::default();
            let first = state.append(&revlog[i], i, Some(&mut undo)).map_err(err)?;
            state.restore(undo);
            let second = state.append(&revlog[i], i, None).map_err(err)?;
            let same = match (&first, &second) {
                (RowOutcome::Retained(a, placed), RowOutcome::Retained(b, again)) => {
                    a.ids == b.ids
                        && a.block == b.block
                        && a.query == b.query
                        && a.answer == b.answer
                        && placed == again
                }
                (RowOutcome::Ignored, RowOutcome::Ignored)
                | (RowOutcome::Untracked, RowOutcome::Untracked)
                | (RowOutcome::Dropped, RowOutcome::Dropped) => true,
                _ => false,
            };
            if !same {
                undo_mismatches += 1;
            }
            if let RowOutcome::Retained(step, _) = second {
                steps.push(step);
            }
        } else if let RowOutcome::Retained(step, _) =
            state.append(&revlog[i], i, None).map_err(err)?
        {
            steps.push(step);
        }
    }
    let out = PyDict::new_bound(py);
    out.set_item("full", steps_dict(py, &full)?)?;
    out.set_item("split", steps_dict(py, &steps)?)?;
    out.set_item("undo_mismatches", undo_mismatches)?;
    Ok(out)
}
