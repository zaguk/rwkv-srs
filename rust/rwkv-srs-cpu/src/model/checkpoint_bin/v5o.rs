//! V5o container integration; the core owns and validates its complete payload.

use super::*;
use crate::v5o::{
    history::{HistoryState, CANONICALIZATION, HISTORY_VERSION},
    runtime::{checkpoint, RuntimeState},
};

pub(super) const MAX_METADATA_BYTES: usize = 1024 * 1024;
const FIELDS: [&str; 13] = [
    "review_id",
    "card_id",
    "note_id",
    "deck_id",
    "preset_id",
    "card_creation_ms",
    "review_start_ms",
    "review_finish_ms",
    "duration_ms",
    "source_ordinal",
    "rollover_phase_ms",
    "rating",
    "is_original_first_review",
];

fn validate_history(metadata: &[u8], history: HistoryState) -> Result<()> {
    if metadata.len() > MAX_METADATA_BYTES {
        bail!("V5o checkpoint metadata exceeds its size bound");
    }
    let value: serde_json::Value =
        serde_json::from_slice(metadata).map_err(candle_core::Error::msg)?;
    if value["version"] != serde_json::json!(5)
        || value["format"] != "rwkv-p-rust-checkpoint-v1"
        || !matches!(
            value["storage_format"].as_str(),
            Some("rwkv-p-rust-checkpoint-bin-v4" | "rwkv-p-rust-checkpoint-bin-v6")
        )
    {
        bail!("unsupported V5o checkpoint metadata/container");
    }
    let expected = serde_json::json!({
        "version": HISTORY_VERSION, "algorithm": "sha256-chain", "canonicalization": CANONICALIZATION,
        "fields": FIELDS, "last_review_id": history.last_review_id,
        "processed_review_count": history.count, "digest": history.hex_digest(),
    });
    if value.get("history_fingerprint") != Some(&expected)
        || value.get("processed_review_count") != expected.get("processed_review_count")
        || value.get("last_review_id") != expected.get("last_review_id")
    {
        bail!("V5o checkpoint history metadata differs from authoritative native history");
    }
    Ok(())
}

pub(in crate::model) fn v5o_scope(scope: &CheckpointScope) -> checkpoint::Scope {
    checkpoint::Scope {
        card_ids: scope.card_ids.clone(),
        note_ids: scope.note_ids.clone(),
        deck_ids: scope.deck_ids.clone(),
        preset_ids: scope.preset_ids.clone(),
    }
}

fn native_scope(scope: checkpoint::Scope) -> CheckpointScope {
    CheckpointScope {
        card_ids: scope.card_ids,
        note_ids: scope.note_ids,
        deck_ids: scope.deck_ids,
        preset_ids: scope.preset_ids,
    }
}

fn saved_scope(metadata: &[u8]) -> Result<Option<checkpoint::Scope>> {
    let value: serde_json::Value =
        serde_json::from_slice(metadata).map_err(candle_core::Error::msg)?;
    let value = value
        .get("state_scope")
        .ok_or_else(|| candle_core::Error::msg("V5o checkpoint is missing state_scope"))?;
    if value.is_null() {
        return Ok(None);
    }
    let scope: checkpoint::Scope =
        serde_json::from_value(value.clone()).map_err(candle_core::Error::msg)?;
    scope.validate().map_err(candle_core::Error::msg)?;
    if serde_json::to_value(&scope).map_err(candle_core::Error::msg)? != *value {
        bail!("V5o checkpoint state_scope is not canonical");
    }
    Ok(Some(scope))
}

pub(in crate::model) fn write_v5o_checkpoint_bin_path(
    path: &Path,
    metadata: &[u8],
    runtime: &NativeRuntime,
) -> Result<()> {
    if runtime.rnn.model_version() != ModelVersion::V5o || runtime.pending_mutation.is_some() {
        bail!("V5o checkpoint requires a committed V5o runtime");
    }
    validate_checkpoint_metadata(metadata, &runtime.rnn.model_info.identity, false)?;
    let version = checkpoint_version_for_model(ModelVersion::V5o, runtime.rnn.state_precision);
    validate_storage_metadata(metadata, version)?;
    let history = runtime
        .v5o_state
        .as_ref()
        .map_or(HistoryState::default(), RuntimeState::history);
    validate_history(metadata, history)?;
    let scope = runtime.loaded_scope.as_ref().map(v5o_scope);
    if saved_scope(metadata)? != scope
        || runtime
            .v5o_state
            .as_ref()
            .is_some_and(|s| s.checkpoint_scope() != scope.as_ref())
    {
        bail!("V5o checkpoint metadata scope differs from the loaded state");
    }
    let features = checkpoint::prepare(runtime.v5o_seed, runtime.v5o_state.as_ref())
        .map_err(candle_core::Error::msg)?;
    let file = File::create(path).map_err(candle_core::Error::msg)?;
    let mut writer = BufWriter::with_capacity(1024 * 1024, file);
    bin_write_all(&mut writer, CHECKPOINT_BIN_MAGIC)?;
    bin_write_u32(&mut writer, version)?;
    bin_write_u64(&mut writer, metadata.len(), "metadata_json")?;
    bin_write_all(&mut writer, metadata)?;
    checkpoint::write_with_precision(
        &mut writer,
        &features,
        runtime.v5o_state.as_ref(),
        runtime.rnn.state_precision,
    )
    .map_err(candle_core::Error::msg)?;
    writer.flush().map_err(candle_core::Error::msg)
}

pub(super) fn write_merged_v5o_checkpoint_bin_path(
    backing_path: &Path,
    path: &Path,
    metadata: &[u8],
    runtime: &NativeRuntime,
    scope: &CheckpointScope,
) -> Result<()> {
    if runtime.pending_mutation.is_some() {
        bail!("cannot checkpoint a pending V5o mutation");
    }
    let super::super::NativeLearnedModel::V5o(model) = &runtime.rnn.weights else {
        bail!("V5o checkpoint merge requires a V5o model");
    };
    validate_checkpoint_metadata(metadata, &runtime.rnn.model_info.identity, false)?;
    let version = checkpoint_version_for_model(ModelVersion::V5o, runtime.rnn.state_precision);
    validate_storage_metadata(metadata, version)?;
    validate_history(
        metadata,
        runtime
            .v5o_state
            .as_ref()
            .map_or(HistoryState::default(), RuntimeState::history),
    )?;
    let scope = v5o_scope(scope);
    if saved_scope(metadata)?.is_some()
        || runtime.loaded_scope.as_ref().map(v5o_scope).as_ref() != Some(&scope)
    {
        bail!("V5o merge requires complete output metadata and the exact loaded scope");
    }
    let features = checkpoint::prepare(runtime.v5o_seed, runtime.v5o_state.as_ref())
        .map_err(candle_core::Error::msg)?;
    let source = File::open(backing_path).map_err(candle_core::Error::msg)?;
    let mut reader = BufReader::with_capacity(1024 * 1024, source);
    let mut magic = [0; CHECKPOINT_BIN_MAGIC.len()];
    bin_read_exact(&mut reader, &mut magic, "V5o backing magic")?;
    let backing_version = bin_read_u32(&mut reader, "V5o backing version")?;
    if magic != CHECKPOINT_BIN_MAGIC
        || !matches!(
            backing_version,
            V5O_CHECKPOINT_BIN_VERSION | V5O_FP16_CHECKPOINT_BIN_VERSION
        )
    {
        bail!("V5o merge requires a version-4 or version-6 backing checkpoint");
    }
    let backing_precision = checkpoint_precision(backing_version);
    backing_precision.require_loadable_into(runtime.rnn.state_precision)?;
    let length = bin_read_usize(&mut reader, "V5o backing metadata")?;
    if length > MAX_METADATA_BYTES {
        bail!("V5o backing metadata exceeds its size bound");
    }
    let backing_metadata = bin_read_exact_vec(&mut reader, length, "V5o backing metadata")?;
    validate_checkpoint_metadata(&backing_metadata, &runtime.rnn.model_info.identity, true)?;
    validate_storage_metadata(&backing_metadata, backing_version)?;
    if saved_scope(&backing_metadata)?.is_some() {
        bail!("V5o merge requires a complete backing checkpoint");
    }
    // Validate the backing stream while constructing an unpublished sibling.
    // No destination is replaced until checksum, omitted-state and history
    // checks all pass. This preserves native failure atomicity in one pass.
    atomic_output::write_atomic(path, |destination| {
        let mut writer = BufWriter::with_capacity(1024 * 1024, destination);
        bin_write_all(&mut writer, CHECKPOINT_BIN_MAGIC)?;
        bin_write_u32(&mut writer, version)?;
        bin_write_u64(&mut writer, metadata.len(), "metadata_json")?;
        bin_write_all(&mut writer, metadata)?;
        let history = checkpoint::merge_with_precision(
            &mut reader,
            &mut writer,
            model,
            runtime.v5o_seed,
            runtime.v5o_state.as_ref(),
            &scope,
            &features,
            backing_precision,
            runtime.rnn.state_precision,
        )
        .map_err(candle_core::Error::msg)?;
        validate_history(&backing_metadata, history)?;
        // In-place saves are safe. Close the fully validated source before
        // publishing its replacement, including on Windows.
        drop(reader);
        writer.flush().map_err(candle_core::Error::msg)
    })
}

pub(super) fn restore_v5o<R: Read>(
    reader: &mut R,
    runtime: &mut NativeRuntime,
    scope: Option<&CheckpointScope>,
    metadata: &[u8],
    source_precision: StatePrecision,
) -> Result<()> {
    if runtime.pending_mutation.is_some() {
        bail!("cannot restore a checkpoint during a pending mutation");
    }
    let super::super::NativeLearnedModel::V5o(model) = &runtime.rnn.weights else {
        bail!("V5o binary checkpoint requires a V5o model");
    };
    let stored = saved_scope(metadata)?;
    let requested = scope.map(v5o_scope);
    let (seed, state) = checkpoint::read_scoped_with_precision(
        reader,
        model,
        stored.as_ref(),
        requested.as_ref(),
        source_precision,
        runtime.rnn.state_precision,
    )
    .map_err(candle_core::Error::msg)?;
    validate_history(
        metadata,
        state
            .as_ref()
            .map_or(HistoryState::default(), RuntimeState::history),
    )?;
    // No live runtime state is touched until every tensor, checksum and history
    // invariant has passed. Undo/cache publication follows the existing caller.
    runtime.v5o_state = state;
    runtime.v5o_seed = seed;
    runtime.loaded_scope = requested.or(stored).map(native_scope);
    Ok(())
}
