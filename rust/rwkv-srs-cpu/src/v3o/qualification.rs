//! Private Python hooks that expose V3o's creation blocks for qualification
//! against the reference bundle and `tests/v3o/reference.py`. Not public API.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::blocks::BlockPopulation;
use crate::v2o::encoding::IdentityTable;
use crate::v2o::qualification::{i64_bytes, parse_tables, steps_dict};
use crate::v2o::state::V2oState;

/// The creation time the hooks report for a card that has none.
const UNKNOWN_TIME: i64 = -1;

/// The blocks a hook runs under: `"all"` (the rule over every card, as in the
/// product), or `"injected"` with `injected` holding `(card ID, label)`
/// pairs.
pub(crate) fn parse_population(
    population: &str,
    injected: Option<Vec<i64>>,
) -> PyResult<BlockPopulation> {
    match (population, injected) {
        ("all", None) => Ok(BlockPopulation::AllCards),
        ("injected", Some(values)) => {
            if values.len() % 2 != 0 {
                return Err(PyValueError::new_err(
                    "injected blocks must hold a card ID and a label per card",
                ));
            }
            let mut table: Vec<(i64, i64)> = values
                .chunks_exact(2)
                .map(|pair| (pair[0], pair[1]))
                .collect();
            table.sort_unstable();
            if table.windows(2).any(|pair| pair[0].0 == pair[1].0) {
                return Err(PyValueError::new_err("injected blocks name a card twice"));
            }
            Ok(BlockPopulation::Injected(table))
        }
        ("all", Some(_)) => Err(PyValueError::new_err(
            "injected blocks need population=\"injected\"",
        )),
        ("injected", None) => Err(PyValueError::new_err(
            "population=\"injected\" needs the injected blocks",
        )),
        (other, _) => Err(PyValueError::new_err(format!(
            "unknown block population {other:?}"
        ))),
    }
}

/// Qualification hook: replay a complete raw snapshot and return the block
/// rule's table (`card_id`, `card_time_ms` with -1 for unknown, `card_block`
/// in the bundle's numbering, in block order) and every retained review's
/// routes (`ids`: card, note, deck, preset; `block`: the block's key). Table
/// layouts are `v2o_qualification_snapshot`'s.
#[pyfunction]
#[pyo3(signature = (revlog, cards, decks, anchor_ms, population="all", injected=None, seed=5489))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn v3o_qualification_blocks<'py>(
    py: Python<'py>,
    revlog: Vec<i64>,
    cards: Vec<i64>,
    decks: Vec<i64>,
    anchor_ms: i64,
    population: &str,
    injected: Option<Vec<i64>>,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let population = parse_population(population, injected)?;
    let (revlog, cards, decks) = parse_tables(&revlog, &cards, &decks)?;
    let (state, steps) = V2oState::from_snapshot_with_blocks(
        &revlog,
        &cards,
        &decks,
        anchor_ms,
        IdentityTable::seeded(seed),
        Some(population),
    )
    .map_err(PyValueError::new_err)?;
    let index = state
        .blocks
        .as_ref()
        .and_then(|blocks| blocks.index())
        .expect("a snapshot replay leaves the block index in place");
    let mut card_id = Vec::new();
    let mut card_time = Vec::new();
    let mut card_block = Vec::new();
    for (card, time, block) in index.table() {
        card_id.push(card);
        card_time.push(time.unwrap_or(UNKNOWN_TIME));
        card_block.push(block as i64);
    }
    let out = steps_dict(py, &steps)?;
    out.set_item("cards", card_id.len())?;
    out.set_item("blocks", index.blocks())?;
    out.set_item("card_id", i64_bytes(py, &card_id))?;
    out.set_item("card_time_ms", i64_bytes(py, &card_time))?;
    out.set_item("card_block", i64_bytes(py, &card_block))?;
    Ok(out)
}
