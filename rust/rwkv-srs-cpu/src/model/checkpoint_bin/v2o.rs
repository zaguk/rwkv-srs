//! V2o container (versions 7 and 8): the V2o input state, then the shared
//! four-rating recurrent maps in V1's encoding.
//!
//! V3o's container (versions 9 and 10) is the same with two additions: the
//! committed block state (`BlockState::encode`) after the input state, and
//! the creation-block memories after the preset memories. Block memories
//! follow `state_precision` as card and note memories do.

use super::*;
use crate::model::v2o_runtime::{V2oHistory, V2oRuntimeState};
use crate::v2o::{codec, HashMap};
use crate::v3o::blocks::BlockState;

pub(super) const MAX_METADATA_BYTES: usize = 1024 * 1024;
/// Version 2 adds the catalog chain to version 1's rows chain.
const HISTORY_VERSION: u32 = 2;
const FIELDS: [&str; 6] = ["id", "cid", "ease", "time", "type", "factor"];
const CATALOG_FIELDS: [&str; 7] = [
    "id",
    "cid",
    "note_id",
    "deck_id",
    "preset_id",
    "note_rank",
    "note_first_batch",
];
/// V3o's fingerprint: its own chains, version 1. The catalog chain covers
/// each committed row's creation block and says whether the row had a
/// placement (a deleted card's row has a block and no placement).
const V3O_HISTORY_VERSION: u32 = 1;
const V3O_CATALOG_FIELDS: [&str; 9] = [
    "id",
    "cid",
    "block_id",
    "placed",
    "note_id",
    "deck_id",
    "preset_id",
    "note_rank",
    "note_first_batch",
];

/// The model's name in messages, from its history kind.
fn label(history: &V2oHistory) -> &'static str {
    if history.blocks {
        "V3o"
    } else {
        "V2o"
    }
}

fn validate_history(metadata: &[u8], history: V2oHistory) -> Result<()> {
    let label = label(&history);
    if metadata.len() > MAX_METADATA_BYTES {
        bail!("{label} checkpoint metadata exceeds its size bound");
    }
    let value: serde_json::Value =
        serde_json::from_slice(metadata).map_err(candle_core::Error::msg)?;
    let container = match (history.blocks, value["storage_format"].as_str()) {
        (false, Some("rwkv-p-rust-checkpoint-bin-v7" | "rwkv-p-rust-checkpoint-bin-v8")) => true,
        (true, Some("rwkv-p-rust-checkpoint-bin-v9" | "rwkv-p-rust-checkpoint-bin-v10")) => true,
        _ => false,
    };
    if value["version"] != serde_json::json!(5)
        || value["format"] != "rwkv-p-rust-checkpoint-v1"
        || !container
    {
        bail!("unsupported {label} checkpoint metadata/container");
    }
    let (version, catalog_fields): (u32, &[&str]) = if history.blocks {
        (V3O_HISTORY_VERSION, &V3O_CATALOG_FIELDS)
    } else {
        (HISTORY_VERSION, &CATALOG_FIELDS)
    };
    let expected = serde_json::json!({
        "version": version, "algorithm": "sha256-chain",
        "canonicalization": history.canonicalization(),
        "fields": FIELDS, "last_review_id": history.last_review_id,
        "processed_review_count": history.count, "digest": history.hex_digest(),
        "catalog_canonicalization": history.catalog_canonicalization(),
        "catalog_fields": catalog_fields,
        "catalog_digest": history.hex_catalog_digest(),
    });
    if value.get("history_fingerprint") != Some(&expected)
        || value.get("processed_review_count") != expected.get("processed_review_count")
        || value.get("last_review_id") != expected.get("last_review_id")
    {
        bail!("{label} checkpoint history metadata differs from authoritative native history");
    }
    if !value
        .get("state_scope")
        .is_some_and(serde_json::Value::is_null)
    {
        bail!("{label} checkpoints are complete (state_scope must be null)");
    }
    Ok(())
}

/// The creation-block memories have no flat (Fast working) form.
fn no_flat_blocks() -> BTreeMap<i64, FlatNativeRnnModuleState> {
    BTreeMap::new()
}

pub(in crate::model) fn write_v2o_checkpoint_bin_path(
    path: &Path,
    metadata: &[u8],
    runtime: &NativeRuntime,
) -> Result<()> {
    let model = runtime.rnn.model_version();
    let label = model.label();
    if !model.reads_raw_collection() {
        bail!("V2o checkpoint requires a committed V2o runtime");
    }
    if runtime.pending_mutation.is_some() {
        bail!("{label} checkpoint requires a committed {label} runtime");
    }
    if runtime.loaded_scope.is_some() {
        bail!("{label} checkpoints are complete; this runtime holds a selective scope");
    }
    let state = runtime.v2o_state.as_ref().ok_or_else(|| {
        candle_core::Error::msg(format!(
            "the {label} runtime has no collection to checkpoint"
        ))
    })?;
    validate_checkpoint_metadata(metadata, &runtime.rnn.model_info.identity, false)?;
    let version = checkpoint_version_for_model(model, runtime.rnn.state_precision);
    validate_storage_metadata(metadata, version)?;
    validate_history(metadata, state.history)?;
    let blocks = state.features.blocks.as_ref().map(BlockState::encode);
    let payload = codec::encode(
        &state.features,
        &state.history.digest,
        &state.history.catalog_digest,
        state.history.count,
        state.history.last_review_id,
    );
    let rnn = &runtime.rnn;
    atomic_output::write_atomic(path, |destination| {
        let mut writer = BufWriter::with_capacity(1024 * 1024, destination);
        bin_write_all(&mut writer, CHECKPOINT_BIN_MAGIC)?;
        bin_write_u32(&mut writer, version)?;
        bin_write_u64(&mut writer, metadata.len(), "metadata_json")?;
        bin_write_all(&mut writer, metadata)?;
        bin_write_bytes(&mut writer, &payload, "v2o_state")?;
        if let Some(blocks) = blocks.as_ref() {
            bin_write_bytes(&mut writer, blocks, "v3o_blocks")?;
        }
        bin_write_indexed_state_map_combined(
            &mut writer,
            &rnn.card_states,
            &rnn.flat_cpu_state.card_states,
        )?;
        bin_write_indexed_state_map_combined(
            &mut writer,
            &rnn.note_states,
            &rnn.flat_cpu_state.note_states,
        )?;
        bin_write_indexed_state_map_combined(
            &mut writer,
            &rnn.deck_states,
            &rnn.flat_cpu_state.deck_states,
        )?;
        bin_write_indexed_state_map_combined(
            &mut writer,
            &rnn.preset_states,
            &rnn.flat_cpu_state.preset_states,
        )?;
        if blocks.is_some() {
            bin_write_indexed_state_map_combined(
                &mut writer,
                &rnn.block_states,
                &no_flat_blocks(),
            )?;
        }
        bin_write_optional_state_combined(
            &mut writer,
            rnn.global_state.as_ref(),
            rnn.flat_cpu_state.global_state.as_ref(),
        )?;
        writer.flush().map_err(candle_core::Error::msg)
    })
}

/// Resolve a selective load's requested card IDs to the entity keys their
/// later rows route to (reconstructed notes and decks included). The global
/// stream is always loaded.
fn resolve_scope(
    features: &crate::v2o::state::V2oState,
    requested: &CheckpointScope,
) -> CheckpointScope {
    let mut scope = CheckpointScope {
        card_ids: BTreeSet::new(),
        note_ids: BTreeSet::new(),
        deck_ids: BTreeSet::new(),
        preset_ids: BTreeSet::new(),
    };
    for &cid in &requested.card_ids {
        let [card, note, deck, preset] = features.routing_keys(cid);
        scope.card_ids.insert(card);
        scope.note_ids.insert(note);
        scope.deck_ids.insert(deck);
        scope.preset_ids.insert(preset);
    }
    scope
}

/// The creation-block keys of a selective load's cards (V3o): each card's
/// committed key, or the key its first row would get as the cards stand.
fn resolve_block_scope(
    features: &mut crate::v2o::state::V2oState,
    requested: &CheckpointScope,
) -> BTreeSet<i64> {
    requested
        .card_ids
        .iter()
        .filter_map(|&cid| features.block_route(cid))
        .collect()
}

/// Refuse stored memories that are not those of the entities in `rows`, the
/// ones with a committed row. The executors take a missing memory for that
/// of a new entity, so without this check a file that lost one would load
/// and give wrong predictions.
fn require_state_memories<V>(
    label: &str,
    field: &str,
    index: &[(i64, usize)],
    rows: &HashMap<i64, V>,
) -> Result<()> {
    let known = index
        .iter()
        .filter(|(key, _)| rows.contains_key(key))
        .count();
    let ascending = index.windows(2).all(|pair| pair[0].0 < pair[1].0);
    if !ascending || known != rows.len() || known != index.len() {
        bail!(
            "{label} checkpoint is damaged: its {field} do not match its reviews ({} missing, {} without reviews). Build the state again with rebuild_collection.",
            rows.len().saturating_sub(known),
            index.len() - known
        );
    }
    Ok(())
}

pub(super) fn restore_v2o<R: Read + Seek>(
    reader: &mut R,
    runtime: &mut NativeRuntime,
    scope: Option<&CheckpointScope>,
    metadata: &[u8],
    precision: StatePrecision,
    tensor_read_mode: TensorReadMode,
    with_blocks: bool,
) -> Result<()> {
    if runtime.pending_mutation.is_some() {
        bail!("cannot restore a checkpoint during a pending mutation");
    }
    // The caller chose this codec by the container version: 7 and 8 hold
    // V2o state, 9 and 10 V3o state.
    let model = runtime.rnn.model_version();
    if model
        != if with_blocks {
            ModelVersion::V3o
        } else {
            ModelVersion::V2o
        }
    {
        if with_blocks {
            bail!("a V3o checkpoint requires a V3o model");
        }
        bail!("a V2o checkpoint requires a V2o model");
    }
    let payload = bin_read_bytes(reader, "v2o_state")?;
    let (mut features, digest, catalog_digest, count, last_review_id) =
        codec::decode(&payload, runtime.id_encoding_seed).map_err(candle_core::Error::msg)?;
    if with_blocks {
        let payload = bin_read_bytes(reader, "v3o_blocks")?;
        let blocks = BlockState::decode(&payload).map_err(candle_core::Error::msg)?;
        // The two payloads must describe one state: a card has a block key
        // exactly when it has a committed row.
        let committed: BTreeSet<i64> = features.committed_cards().collect();
        if committed.len() != blocks.assigned.len()
            || !committed
                .iter()
                .all(|cid| blocks.assigned.contains_key(cid))
        {
            bail!("V3o checkpoint block table does not match its committed cards");
        }
        features.blocks = Some(blocks);
    }
    features.ensure_statics();
    let history = V2oHistory {
        digest,
        catalog_digest,
        count,
        last_review_id,
        blocks: with_blocks,
    };
    validate_history(metadata, history)?;
    // A selective load keeps the complete input state (it is collection-wide)
    // and reads only the selected cards' recurrent entities.
    let resolved = scope.map(|requested| resolve_scope(&features, requested));
    let block_scope = match scope {
        Some(requested) if with_blocks => Some(resolve_block_scope(&mut features, requested)),
        _ => None,
    };
    let card_note_mode =
        card_note_read_mode(precision, runtime.rnn.state_precision, tensor_read_mode);
    let label = label(&history);
    let rows = &features.history;
    let card_states = bin_read_checked_indexed_state_map(
        reader,
        "card_states",
        resolved.as_ref().map(|s| &s.card_ids),
        card_note_mode,
        |index| require_state_memories(label, "card_states", index, &rows.cards),
    )?;
    let note_states = bin_read_checked_indexed_state_map(
        reader,
        "note_states",
        resolved.as_ref().map(|s| &s.note_ids),
        card_note_mode,
        |index| require_state_memories(label, "note_states", index, &rows.note_last),
    )?;
    let deck_states = bin_read_checked_indexed_state_map(
        reader,
        "deck_states",
        resolved.as_ref().map(|s| &s.deck_ids),
        tensor_read_mode,
        |index| require_state_memories(label, "deck_states", index, &rows.deck_last),
    )?;
    let preset_states = bin_read_checked_indexed_state_map(
        reader,
        "preset_states",
        resolved.as_ref().map(|s| &s.preset_ids),
        tensor_read_mode,
        |index| require_state_memories(label, "preset_states", index, &rows.preset_last),
    )?;
    let block_states = match features.blocks.as_ref() {
        Some(blocks) => {
            let keys: HashMap<i64, ()> = blocks.assigned.values().map(|&key| (key, ())).collect();
            bin_read_checked_indexed_state_map(
                reader,
                "block_states",
                block_scope.as_ref(),
                card_note_mode,
                |index| require_state_memories(label, "block_states", index, &keys),
            )?
        }
        None => BTreeMap::new(),
    };
    let global_state = bin_read_optional_state(reader, "global_state", tensor_read_mode)?;
    if global_state.is_some() == rows.cards.is_empty() {
        bail!("{label} checkpoint is damaged: its global_state does not match its reviews. Build the state again with rebuild_collection.");
    }
    let mut trailing = [0u8; 1];
    if reader
        .read(&mut trailing)
        .map_err(candle_core::Error::msg)?
        != 0
    {
        bail!("{label} checkpoint has trailing bytes");
    }
    let card_states =
        super::super::state::stored_state_map(card_states, runtime.rnn.state_precision)?;
    let note_states =
        super::super::state::stored_state_map(note_states, runtime.rnn.state_precision)?;
    let block_states =
        super::super::state::stored_state_map(block_states, runtime.rnn.state_precision)?;
    // Publish only after every section has been read and validated.
    runtime.rnn.invalidate_gpu();
    runtime.rnn.gpu_process_scan = None;
    runtime.rnn.card_states = card_states;
    runtime.rnn.note_states = note_states;
    runtime.rnn.deck_states = deck_states;
    runtime.rnn.preset_states = preset_states;
    runtime.rnn.block_states = block_states;
    runtime.rnn.global_state = global_state;
    runtime.rnn.flat_cpu_state.clear();
    runtime.loaded_scope = resolved.clone();
    runtime.v2o_state = Some(V2oRuntimeState {
        features,
        history,
        scope: resolved,
        block_scope,
    });
    Ok(())
}

/// Save a selectively loaded runtime as a complete checkpoint: the current
/// input state, the loaded entities' current states, and every other entity
/// copied from the backing checkpoint it was loaded from. `backing_history`
/// is that file's history metadata from the load or the last save.
pub(in crate::model) fn write_merged_v2o_checkpoint_bin_path(
    backing_path: &Path,
    backing_history: &[u8],
    path: &Path,
    metadata: &[u8],
    runtime: &NativeRuntime,
) -> Result<()> {
    let model = runtime.rnn.model_version();
    let label = model.label();
    if runtime.pending_mutation.is_some() {
        bail!("{label} checkpoint requires a committed {label} runtime");
    }
    let state = runtime.v2o_state.as_ref().ok_or_else(|| {
        candle_core::Error::msg(format!(
            "the {label} runtime has no collection to checkpoint"
        ))
    })?;
    let scope = state.scope.as_ref().ok_or_else(|| {
        candle_core::Error::msg(format!(
            "{label} merge-save requires a selectively loaded runtime"
        ))
    })?;
    validate_checkpoint_metadata(metadata, &runtime.rnn.model_info.identity, false)?;
    let version = checkpoint_version_for_model(model, runtime.rnn.state_precision);
    validate_storage_metadata(metadata, version)?;
    validate_history(metadata, state.history)?;
    // V3o: the current block table, and the loaded block memories merged
    // over the backing file's.
    let blocks = match state.features.blocks.as_ref() {
        Some(blocks) => {
            let scope = state.block_scope.as_ref().ok_or_else(|| {
                candle_core::Error::msg("V3o merge-save requires the loaded block scope")
            })?;
            Some((blocks.encode(), scope))
        }
        None => None,
    };
    let source = File::open(backing_path).map_err(|err| {
        candle_core::Error::msg(format!(
            "failed to open Rust binary checkpoint {}: {err}",
            backing_path.display()
        ))
    })?;
    let mut reader = BufReader::with_capacity(1024 * 1024, source);
    let backing_precision =
        validate_merge_backing_checkpoint(&mut reader, backing_history, runtime)?;
    let _ = bin_read_bytes(&mut reader, "v2o_state")?;
    if blocks.is_some() {
        let _ = bin_read_bytes(&mut reader, "v3o_blocks")?;
    }
    let data_start = reader.stream_position().map_err(candle_core::Error::msg)?;
    let payload = codec::encode(
        &state.features,
        &state.history.digest,
        &state.history.catalog_digest,
        state.history.count,
        state.history.last_review_id,
    );
    let rnn = &runtime.rnn;
    let write = |writer: &mut dyn Write, reader: &mut BufReader<File>| -> Result<()> {
        // `&mut dyn Write` is itself a sized writer for the generic helpers.
        let mut writer = writer;
        write_merged_body(
            &mut writer,
            reader,
            version,
            metadata,
            &payload,
            blocks
                .as_ref()
                .map(|(payload, scope)| (payload.as_slice(), *scope)),
            rnn,
            scope,
            backing_precision,
        )
    };
    // Preflight into a discarding sink so a conversion or format failure
    // never truncates the destination.
    let mut sink = CheckpointSink::default();
    write(&mut sink, &mut reader)?;
    reader
        .seek(SeekFrom::Start(data_start))
        .map_err(candle_core::Error::msg)?;
    atomic_output::write_atomic(path, |destination| {
        let mut writer = BufWriter::with_capacity(1024 * 1024, destination);
        write(&mut writer, &mut reader)?;
        writer.flush().map_err(candle_core::Error::msg)
    })
}

#[allow(clippy::too_many_arguments)]
fn write_merged_body<W: Write>(
    writer: &mut W,
    reader: &mut BufReader<File>,
    version: u32,
    metadata: &[u8],
    payload: &[u8],
    blocks: Option<(&[u8], &BTreeSet<i64>)>,
    rnn: &NativeRnn,
    scope: &CheckpointScope,
    backing_precision: StatePrecision,
) -> Result<()> {
    let output_precision = rnn.state_precision;
    bin_write_all(writer, CHECKPOINT_BIN_MAGIC)?;
    bin_write_u32(writer, version)?;
    bin_write_u64(writer, metadata.len(), "metadata_json")?;
    bin_write_all(writer, metadata)?;
    bin_write_bytes(writer, payload, "v2o_state")?;
    if let Some((payload, _)) = blocks {
        bin_write_bytes(writer, payload, "v3o_blocks")?;
    }
    for (field, current, flat, selected, from, to) in [
        (
            "card_states",
            &rnn.card_states,
            &rnn.flat_cpu_state.card_states,
            &scope.card_ids,
            backing_precision,
            output_precision,
        ),
        (
            "note_states",
            &rnn.note_states,
            &rnn.flat_cpu_state.note_states,
            &scope.note_ids,
            backing_precision,
            output_precision,
        ),
        (
            "deck_states",
            &rnn.deck_states,
            &rnn.flat_cpu_state.deck_states,
            &scope.deck_ids,
            StatePrecision::Fp32,
            StatePrecision::Fp32,
        ),
        (
            "preset_states",
            &rnn.preset_states,
            &rnn.flat_cpu_state.preset_states,
            &scope.preset_ids,
            StatePrecision::Fp32,
            StatePrecision::Fp32,
        ),
    ] {
        bin_copy_merged_indexed_state_map(
            reader, writer, field, current, flat, selected, from, to,
        )?;
    }
    if let Some((_, selected)) = blocks {
        bin_copy_merged_indexed_state_map(
            reader,
            writer,
            "block_states",
            &rnn.block_states,
            &no_flat_blocks(),
            selected,
            backing_precision,
            output_precision,
        )?;
    }
    bin_write_optional_state_combined(
        writer,
        rnn.global_state.as_ref(),
        rnn.flat_cpu_state.global_state.as_ref(),
    )
}
