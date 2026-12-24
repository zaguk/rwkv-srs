use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Display,
    fs::File,
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    mem,
    path::Path,
};

use candle_core::{bail, Device, Result, Shape, Tensor};

use crate::id_encoding::{
    empty_id_encodings, TorchMt19937, ID_SUBMODULES, TORCH_RNG_STATE_BYTE_LEN,
};
use crate::model_weights::Rwkv7RnnWeights;
use crate::state::FeatureState;
use crate::state_precision::StatePrecision;
use crate::weights::{ModelVersion, StreamKind, V5O_REMOVED_MESSAGE};

use super::state::{
    native_module_state_from_parts, FlatNativeRnnModuleState, NativeRnnModuleState,
    FLAT_STATE_CHANNELS, FLAT_STATE_HEADS, FLAT_STATE_HEAD_SIZE, FLAT_STATE_LAYER_ELEMENTS,
    FLAT_STATE_MATRIX_ELEMENTS,
};
use super::{NativeRnn, NativeRuntime};

mod atomic_output;
mod v2o;
pub(super) use v2o::write_v2o_checkpoint_bin_path;

#[cfg(test)]
thread_local! {
    static ENTITY_STATE_READ_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

const CHECKPOINT_BIN_MAGIC: &[u8] = b"RWKVPCPUBINCHK1";
const CHECKPOINT_BIN_VERSION: u32 = 2;
const LEGACY_CHECKPOINT_BIN_VERSION: u32 = 1;
const FP16_CHECKPOINT_BIN_VERSION: u32 = 5;
const V2O_CHECKPOINT_BIN_VERSION: u32 = 7;
const V2O_FP16_CHECKPOINT_BIN_VERSION: u32 = 8;
const V3O_CHECKPOINT_BIN_VERSION: u32 = 9;
const V3O_FP16_CHECKPOINT_BIN_VERSION: u32 = 10;
/// Containers of the removed V5o model (FP32, FP16). Never reuse the numbers.
const REMOVED_V5O_CHECKPOINT_BIN_VERSIONS: [u32; 2] = [4, 6];
const CHECKPOINT_MODEL_IDENTITY_FIELDS: [&str; 8] = [
    "model_version",
    "model_format",
    "model_input_schema",
    "feature_state_schema",
    "output_schema",
    "artifact_sha256",
    "source_checkpoint_sha256",
    "source_weights_sha256",
];

/// The metadata fields that say which reviews a checkpoint's state comes from.
const CHECKPOINT_HISTORY_FIELDS: [&str; 3] = [
    "history_fingerprint",
    "processed_review_count",
    "last_review_id",
];

#[derive(Debug, Clone)]
pub(super) struct CheckpointScope {
    pub(super) card_ids: BTreeSet<i64>,
    pub(super) note_ids: BTreeSet<i64>,
    pub(super) deck_ids: BTreeSet<i64>,
    pub(super) preset_ids: BTreeSet<i64>,
}

impl CheckpointScope {
    fn ids_for_submodule(&self, submodule: &str) -> Result<&BTreeSet<i64>> {
        match submodule {
            "card_id" => Ok(&self.card_ids),
            "note_id" => Ok(&self.note_ids),
            "deck_id" => Ok(&self.deck_ids),
            "preset_id" => Ok(&self.preset_ids),
            _ => bail!("unsupported checkpoint identity submodule {submodule:?}"),
        }
    }
}

#[derive(Clone, Copy)]
enum TensorReadMode {
    Bulk,
    BulkToHalf,
    Half,
    #[cfg(test)]
    Scalar,
}

fn card_note_read_mode(
    source: StatePrecision,
    target: StatePrecision,
    full_mode: TensorReadMode,
) -> TensorReadMode {
    if source == StatePrecision::Fp16 {
        TensorReadMode::Half
    } else if target == StatePrecision::Fp16 {
        // Convert while each tensor is unpublished, rather than retaining an
        // entire collection of FP32 card/note tensors until map conversion.
        TensorReadMode::BulkToHalf
    } else {
        full_mode
    }
}

pub(super) fn write_checkpoint_bin_path(
    path: &Path,
    metadata_json: Vec<u8>,
    deterministic: &FeatureState,
    rnn: &NativeRnn,
) -> Result<()> {
    // Validate before File::create so invalid metadata cannot truncate a
    // previous good checkpoint even when this lower-level API is called
    // without the Python facade's atomic temporary-file wrapper.
    validate_checkpoint_metadata(&metadata_json, &rnn.model_info.identity, false)?;
    validate_checkpoint_runtime_state(deterministic, rnn)?;
    validate_storage_metadata(
        &metadata_json,
        checkpoint_version_for_model(rnn.model_version(), rnn.state_precision),
    )?;
    let file = File::create(path).map_err(|err| {
        candle_core::Error::msg(format!(
            "failed to create Rust binary checkpoint {}: {err}",
            path.display()
        ))
    })?;
    let mut writer = BufWriter::with_capacity(1024 * 1024, file);
    write_runtime_checkpoint_bin_prevalidated(&mut writer, &metadata_json, deterministic, rnn)?;
    writer.flush().map_err(|err| {
        candle_core::Error::msg(format!("failed to flush Rust binary checkpoint: {err}"))
    })?;
    Ok(())
}

/// Return the exact model-specific binary-checkpoint byte count for canonical
/// processed state with these identity cardinalities and this runtime's
/// metadata representation.
///
/// Every processed card contributes all deterministic per-card records, and
/// every normalized identity contributes one encoding and one recurrent state.
/// The caller supplies metadata separately because its JSON length belongs to
/// the Python checkpoint contract rather than the native tensor layout.
///
/// For V2o this is V1's layout and therefore an estimate (D34): 0.2% under on
/// a small file and within about 0.5% on a 1 GB one, when the counts are the
/// numbers of entities that hold recurrent state. To make it exact:
/// - Replace the V1 deterministic per-card records and the ID encodings
///   below by the V2o input state as `v2o::write_v2o_checkpoint_bin_path`
///   writes it: a u64 length plus `codec::encode`'s payload. That payload
///   grows with the catalog (cards and decks, reviewed or not), the trackers,
///   the days with reviews, each card's history with its study days, and one
///   identity vector per entity and stream. The four counts do not give it.
/// - Take the counts from the runtime's own state maps, or let the caller
///   omit them. Under V2o they are internal: only cards with a retained
///   learn start hold card state, and deleted cards add reconstructed notes
///   and decks, so a caller counting its collection gets them wrong by 35 to
///   70 KB per entity.
/// - The four state maps and the collection state are already sized exactly;
///   V2o stores them in V1's encoding.
///
/// V3o is an estimate for the same reasons. `block_count` is its number of
/// creation blocks with recurrent state, which the caller takes from the
/// runtime's block table; it is zero for the other models. The table itself
/// (16 bytes per card) is left out like the rest of the input state.
pub(super) fn expected_checkpoint_bin_size(
    rnn: &NativeRnn,
    metadata_len: usize,
    card_count: usize,
    note_count: usize,
    deck_count: usize,
    preset_count: usize,
    block_count: usize,
) -> Result<usize> {
    if metadata_len == 0 {
        bail!("binary checkpoint metadata must not be empty");
    }
    let populated = card_count != 0;
    if !populated && (note_count != 0 || deck_count != 0 || preset_count != 0) {
        bail!("note_count, deck_count, and preset_count must be zero when card_count is zero");
    }
    if populated && (note_count == 0 || deck_count == 0 || preset_count == 0) {
        bail!(
            "note_count, deck_count, and preset_count must be nonzero when card_count is nonzero; missing identities are stored as normalized placeholders"
        );
    }

    let weights = rnn.v1_weights();
    let stream_state_size =
        |kind: StreamKind, precision: StatePrecision| match weights.layout.stream(kind) {
            Some(stream) => expected_module_state_size(&weights.rwkv_modules[stream], precision),
            None => Ok(0),
        };
    let card_state_size = stream_state_size(StreamKind::Card, rnn.state_precision)?;
    let deck_state_size = stream_state_size(StreamKind::Deck, StatePrecision::Fp32)?;
    let note_state_size = stream_state_size(StreamKind::Note, rnn.state_precision)?;
    let preset_state_size = stream_state_size(StreamKind::Preset, StatePrecision::Fp32)?;
    let block_state_size = stream_state_size(StreamKind::Block, rnn.state_precision)?;
    let global_state_size = stream_state_size(StreamKind::User, StatePrecision::Fp32)?;

    let mut size = 0usize;
    checked_size_add(&mut size, CHECKPOINT_BIN_MAGIC.len(), "checkpoint magic")?;
    checked_size_add(&mut size, mem::size_of::<u32>(), "checkpoint version")?;
    checked_size_add(&mut size, mem::size_of::<u64>(), "metadata length")?;
    checked_size_add(&mut size, metadata_len, "metadata")?;

    let option_f64_size = mem::size_of::<u8>() + if populated { mem::size_of::<f64>() } else { 0 };
    checked_size_add(&mut size, option_f64_size, "first_day_offset")?;
    checked_size_add(&mut size, option_f64_size, "prev_day_offset")?;
    checked_size_add(&mut size, mem::size_of::<u64>(), "card_count")?;
    checked_counted_size_add(&mut size, card_count, mem::size_of::<i64>(), "card_set")?;
    checked_counted_size_add(
        &mut size,
        card_count,
        mem::size_of::<i64>() + mem::size_of::<u64>(),
        "last_new_cards",
    )?;
    checked_size_add(&mut size, mem::size_of::<i64>(), "review index")?;
    checked_counted_size_add(&mut size, card_count, mem::size_of::<i64>() * 2, "last_i")?;
    checked_size_add(
        &mut size,
        mem::size_of::<f64>() + mem::size_of::<i64>() * 2,
        "today counters",
    )?;
    for field in [
        "card2first_day_offset",
        "card2elapsed_days_cumulative",
        "card2elapsed_seconds_cumulative",
    ] {
        checked_counted_size_add(
            &mut size,
            card_count,
            mem::size_of::<i64>() + mem::size_of::<f64>(),
            field,
        )?;
    }

    checked_size_add(&mut size, mem::size_of::<u64>(), "id_encodings")?;
    for (submodule, dim) in ID_SUBMODULES {
        checked_size_add(
            &mut size,
            mem::size_of::<u64>() + submodule.len(),
            "id encoding submodule name",
        )?;
        let count = match submodule {
            "card_id" => card_count,
            "note_id" => note_count,
            "deck_id" => deck_count,
            "preset_id" => preset_count,
            _ => bail!("unsupported checkpoint identity submodule {submodule:?}"),
        };
        let encoding_bytes = dim
            .checked_mul(mem::size_of::<f32>())
            .ok_or_else(|| candle_core::Error::msg("ID encoding byte size overflow"))?;
        checked_counted_size_add(
            &mut size,
            count,
            mem::size_of::<i64>() + mem::size_of::<u64>() + encoding_bytes,
            submodule,
        )?;
    }

    checked_size_add(
        &mut size,
        mem::size_of::<u64>() + TORCH_RNG_STATE_BYTE_LEN,
        "torch_rng_state",
    )?;
    for (field, count, state_size) in [
        ("card_states", card_count, card_state_size),
        ("note_states", note_count, note_state_size),
        ("deck_states", deck_count, deck_state_size),
        ("preset_states", preset_count, preset_state_size),
    ] {
        checked_counted_size_add(
            &mut size,
            count,
            mem::size_of::<i64>() + mem::size_of::<u64>() + state_size,
            field,
        )?;
    }
    if weights.layout.stream(StreamKind::Block).is_some() {
        checked_counted_size_add(
            &mut size,
            block_count,
            mem::size_of::<i64>() + mem::size_of::<u64>() + block_state_size,
            "block_states",
        )?;
    }
    checked_size_add(&mut size, mem::size_of::<u8>(), "global_state tag")?;
    if populated {
        checked_size_add(&mut size, global_state_size, "global_state")?;
    }
    Ok(size)
}

fn expected_module_state_size(
    module: &Rwkv7RnnWeights,
    precision: StatePrecision,
) -> Result<usize> {
    let mut size = 3usize
        .checked_mul(mem::size_of::<u64>())
        .ok_or_else(|| candle_core::Error::msg("module state vector size overflow"))?;
    for layer in &module.blocks {
        let heads = layer.time_mixer.n_heads;
        let head_size = layer.time_mixer.head_size;
        let channels = heads
            .checked_mul(head_size)
            .ok_or_else(|| candle_core::Error::msg("module state channel count overflow"))?;
        let recurrent_values = channels
            .checked_mul(head_size)
            .ok_or_else(|| candle_core::Error::msg("module recurrent state size overflow"))?;
        checked_size_add(
            &mut size,
            expected_tensor_size(3, channels, precision)?,
            "time_x_shift state",
        )?;
        checked_size_add(
            &mut size,
            expected_tensor_size(5, recurrent_values, precision)?,
            "time recurrent state",
        )?;
        checked_size_add(
            &mut size,
            expected_tensor_size(3, channels, precision)?,
            "channel state",
        )?;
    }
    Ok(size)
}

fn expected_tensor_size(
    rank: usize,
    value_count: usize,
    precision: StatePrecision,
) -> Result<usize> {
    let shape_bytes = rank
        .checked_mul(mem::size_of::<u64>())
        .ok_or_else(|| candle_core::Error::msg("tensor shape byte size overflow"))?;
    let value_bytes = value_count
        .checked_mul(if precision == StatePrecision::Fp16 {
            2
        } else {
            4
        })
        .ok_or_else(|| candle_core::Error::msg("tensor value byte size overflow"))?;
    mem::size_of::<u8>()
        .checked_add(shape_bytes)
        .and_then(|size| size.checked_add(mem::size_of::<u64>()))
        .and_then(|size| size.checked_add(value_bytes))
        .ok_or_else(|| candle_core::Error::msg("tensor byte size overflow"))
}

fn checked_counted_size_add(
    size: &mut usize,
    count: usize,
    entry_size: usize,
    field: &str,
) -> Result<()> {
    checked_size_add(size, mem::size_of::<u64>(), field)?;
    let entries_size = count.checked_mul(entry_size).ok_or_else(|| {
        candle_core::Error::msg(format!("checkpoint field {field} byte size overflow"))
    })?;
    checked_size_add(size, entries_size, field)
}

fn checked_size_add(size: &mut usize, value: usize, field: &str) -> Result<()> {
    *size = size.checked_add(value).ok_or_else(|| {
        candle_core::Error::msg(format!("checkpoint field {field} byte size overflow"))
    })?;
    Ok(())
}

/// Save a selectively loaded runtime as a complete checkpoint over the file
/// at `backing_path`. `backing_history` is that file's history metadata (a
/// JSON object with `CHECKPOINT_HISTORY_FIELDS`) from when this runtime loaded
/// or last saved it.
pub(super) fn write_merged_checkpoint_bin_path(
    backing_path: &Path,
    backing_history: &[u8],
    path: &Path,
    metadata_json: Vec<u8>,
    runtime: &NativeRuntime,
    scope: &CheckpointScope,
) -> Result<()> {
    if runtime.rnn.model_version().reads_raw_collection() {
        let _ = scope; // V2o and V3o merge over their own resolved entity keys.
        return v2o::write_merged_v2o_checkpoint_bin_path(
            backing_path,
            backing_history,
            path,
            &metadata_json,
            runtime,
        );
    }
    validate_checkpoint_metadata(&metadata_json, &runtime.rnn.model_info.identity, false)?;
    let _ = validate_checkpoint_runtime_state(&runtime.deterministic, &runtime.rnn)?;
    validate_storage_metadata(
        &metadata_json,
        checkpoint_version_for_model(runtime.rnn.model_version(), runtime.rnn.state_precision),
    )?;
    let source = File::open(backing_path).map_err(|err| {
        candle_core::Error::msg(format!(
            "failed to open Rust binary checkpoint {}: {err}",
            backing_path.display()
        ))
    })?;
    let mut reader = BufReader::with_capacity(1024 * 1024, source);
    let backing_precision =
        validate_merge_backing_checkpoint(&mut reader, backing_history, runtime)?;

    if backing_precision != runtime.rnn.state_precision {
        let position = reader.stream_position().map_err(candle_core::Error::msg)?;
        // Conversion can reject overflow even in omitted entities. Preflight
        // with bounded scratch before truncating a native caller's destination.
        write_merged_runtime_state_bin_v2(
            &mut reader,
            &mut CheckpointSink::default(),
            runtime,
            scope,
            backing_precision,
        )?;
        reader
            .seek(SeekFrom::Start(position))
            .map_err(candle_core::Error::msg)?;
    }

    // Both the replacement metadata and backing identity are known to match
    // before the destination is created. This keeps failed low-memory merges
    // from truncating their output path.
    let destination = File::create(path).map_err(|err| {
        candle_core::Error::msg(format!(
            "failed to create Rust binary checkpoint {}: {err}",
            path.display()
        ))
    })?;
    let mut writer = BufWriter::with_capacity(1024 * 1024, destination);
    write_merged_runtime_checkpoint_after_validated_preamble(
        &mut reader,
        &mut writer,
        &metadata_json,
        runtime,
        scope,
        backing_precision,
    )?;
    writer.flush().map_err(|err| {
        candle_core::Error::msg(format!("failed to flush Rust binary checkpoint: {err}"))
    })
}

const SELECTIVE_READ_BUFFER_BYTES: usize = 64 * 1024;

pub(super) fn restore_checkpoint_bin_path(
    path: &Path,
    runtime: &mut NativeRuntime,
    scope: Option<&CheckpointScope>,
) -> Result<()> {
    let file = File::open(path).map_err(|err| {
        candle_core::Error::msg(format!(
            "failed to open Rust binary checkpoint {}: {err}",
            path.display()
        ))
    })?;
    // A selective restore seeks to each selected entity, and a seek empties
    // the read buffer: the next read fills all of it again. A buffer about
    // the size of one entity keeps that refill small.
    let capacity = match scope {
        Some(_) => SELECTIVE_READ_BUFFER_BYTES,
        None => 1024 * 1024,
    };
    let mut reader = BufReader::with_capacity(capacity, file);
    restore_runtime_checkpoint_bin(&mut reader, runtime, scope)
}

#[cfg(test)]
fn write_runtime_checkpoint_bin<W: Write>(
    writer: &mut W,
    metadata_json: &[u8],
    deterministic: &FeatureState,
    rnn: &NativeRnn,
) -> Result<()> {
    validate_checkpoint_metadata(metadata_json, &rnn.model_info.identity, false)?;
    validate_checkpoint_runtime_state(deterministic, rnn)?;
    write_runtime_checkpoint_bin_prevalidated(writer, metadata_json, deterministic, rnn)
}

fn write_runtime_checkpoint_bin_prevalidated<W: Write>(
    writer: &mut W,
    metadata_json: &[u8],
    deterministic: &FeatureState,
    rnn: &NativeRnn,
) -> Result<()> {
    let version = checkpoint_version_for_model(rnn.model_version(), rnn.state_precision);
    validate_storage_metadata(metadata_json, version)?;
    bin_write_all(writer, CHECKPOINT_BIN_MAGIC)?;
    bin_write_u32(writer, version)?;
    bin_write_u64(writer, metadata_json.len(), "metadata_json")?;
    bin_write_all(writer, metadata_json)?;
    match rnn.model_version() {
        ModelVersion::V1 => write_runtime_state_bin_v2(writer, deterministic, rnn),

        ModelVersion::V2o => bail!("V2o requires its complete-state checkpoint codec"),

        ModelVersion::V3o => bail!("V3o requires its complete-state checkpoint codec"),
    }
}

fn validate_checkpoint_runtime_state(_deterministic: &FeatureState, rnn: &NativeRnn) -> Result<()> {
    match rnn.model_version() {
        ModelVersion::V1 => {
            for (stream, canonical, flat) in [
                (0, &rnn.card_states, &rnn.flat_cpu_state.card_states),
                (1, &rnn.deck_states, &rnn.flat_cpu_state.deck_states),
                (2, &rnn.note_states, &rnn.flat_cpu_state.note_states),
                (3, &rnn.preset_states, &rnn.flat_cpu_state.preset_states),
            ] {
                let half = rnn.state_precision.half_stream(stream);
                for state in canonical.values() {
                    for tensor in state
                        .time_x_shift_b1c_by_layer
                        .iter()
                        .chain(&state.time_state_b1hkk_by_layer)
                        .chain(&state.channel_state_b1c_by_layer)
                    {
                        if tensor.dtype()
                            != if half {
                                candle_core::DType::F16
                            } else {
                                candle_core::DType::F32
                            }
                        {
                            bail!("checkpoint recurrent tensor precision differs from its runtime");
                        }
                        if half
                            && crate::state_precision::with_fp16_tensor_values(tensor, |values| {
                                Ok(values.iter().any(|v| !v.is_finite()))
                            })?
                        {
                            bail!("checkpoint contains a non-finite FP16 value");
                        }
                    }
                }
                for state in flat.values() {
                    if state.is_f16() != half {
                        bail!("checkpoint flat tensor precision differs from its runtime");
                    }
                    if state
                        .fp16_values()
                        .is_some_and(|values| values.iter().any(|v| !v.is_finite()))
                    {
                        bail!("checkpoint contains a non-finite FP16 value");
                    }
                }
            }
            Ok(())
        }
        ModelVersion::V2o => bail!("V2o requires its complete-state checkpoint codec"),
        ModelVersion::V3o => bail!("V3o requires its complete-state checkpoint codec"),
    }
}

/// Seekable discard target for validating merge/conversion without retaining
/// the resulting checkpoint in RAM.
#[derive(Default)]
struct CheckpointSink {
    position: u64,
}
impl Write for CheckpointSink {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.position = self
            .position
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| std::io::Error::other("checkpoint size overflow"))?;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
impl Seek for CheckpointSink {
    fn seek(&mut self, from: SeekFrom) -> std::io::Result<u64> {
        self.position = match from {
            SeekFrom::Start(p) => p,
            SeekFrom::Current(delta) => self
                .position
                .checked_add_signed(delta)
                .ok_or_else(|| std::io::Error::other("checkpoint seek overflow"))?,
            SeekFrom::End(_) => {
                return Err(std::io::Error::other(
                    "checkpoint sink cannot seek from end",
                ))
            }
        };
        Ok(self.position)
    }
}

#[cfg(test)]
fn write_merged_runtime_checkpoint_bin<R: Read + Seek, W: Write + Seek>(
    reader: &mut R,
    backing_history: &[u8],
    writer: &mut W,
    metadata_json: &[u8],
    runtime: &NativeRuntime,
    scope: &CheckpointScope,
) -> Result<()> {
    validate_checkpoint_metadata(metadata_json, &runtime.rnn.model_info.identity, false)?;
    let _ = validate_checkpoint_runtime_state(&runtime.deterministic, &runtime.rnn)?;
    let backing_precision = validate_merge_backing_checkpoint(reader, backing_history, runtime)?;

    write_merged_runtime_checkpoint_after_validated_preamble(
        reader,
        writer,
        metadata_json,
        runtime,
        scope,
        backing_precision,
    )
}

fn write_merged_runtime_checkpoint_after_validated_preamble<R: Read + Seek, W: Write + Seek>(
    reader: &mut R,
    writer: &mut W,
    metadata_json: &[u8],
    runtime: &NativeRuntime,
    scope: &CheckpointScope,
    backing_precision: StatePrecision,
) -> Result<()> {
    let version =
        checkpoint_version_for_model(runtime.rnn.model_version(), runtime.rnn.state_precision);
    validate_storage_metadata(metadata_json, version)?;
    bin_write_all(writer, CHECKPOINT_BIN_MAGIC)?;
    bin_write_u32(writer, version)?;
    bin_write_u64(writer, metadata_json.len(), "metadata_json")?;
    bin_write_all(writer, metadata_json)?;
    match runtime.rnn.model_version() {
        ModelVersion::V1 => {
            write_merged_runtime_state_bin_v2(reader, writer, runtime, scope, backing_precision)
        }

        ModelVersion::V2o => bail!("V2o requires its complete-state checkpoint codec"),

        ModelVersion::V3o => bail!("V3o requires its complete-state checkpoint codec"),
    }
}

fn validate_merge_backing_checkpoint<R: Read + Seek>(
    reader: &mut R,
    backing_history: &[u8],
    runtime: &NativeRuntime,
) -> Result<StatePrecision> {
    let mut magic = vec![0u8; CHECKPOINT_BIN_MAGIC.len()];
    bin_read_exact(reader, &mut magic, "binary checkpoint magic")?;
    if magic != CHECKPOINT_BIN_MAGIC {
        bail!("unsupported Rust binary checkpoint magic");
    }
    let version = bin_read_u32(reader, "binary checkpoint version")?;
    let expected_version =
        checkpoint_version_for_model(runtime.rnn.model_version(), StatePrecision::Fp32);
    let half_version =
        checkpoint_version_for_model(runtime.rnn.model_version(), StatePrecision::Fp16);
    if version != expected_version && version != half_version {
        bail!(
            "low-memory merge-save for {} requires Rust binary checkpoint version {expected_version}, got {version}",
            runtime.rnn.model_version().as_str()
        );
    }
    let metadata_len = bin_read_usize(reader, "metadata_json")?;
    let metadata = bin_read_exact_vec(reader, metadata_len, "binary checkpoint metadata")?;
    validate_checkpoint_metadata(&metadata, &runtime.rnn.model_info.identity, true)?;
    validate_storage_metadata(&metadata, version)?;
    let precision = checkpoint_precision(version);
    precision.require_loadable_into(runtime.rnn.state_precision)?;
    validate_merge_backing_history(&metadata, backing_history)?;
    Ok(precision)
}

/// A merge-save copies every entity the runtime did not load. They belong to
/// the runtime's state only while the backing file holds the state it was
/// loaded from: after another save to that path they come from other reviews.
fn validate_merge_backing_history(metadata: &[u8], expected: &[u8]) -> Result<()> {
    let parse = |json: &[u8]| -> Result<serde_json::Value> {
        serde_json::from_slice(json).map_err(candle_core::Error::msg)
    };
    let (found, expected) = (parse(metadata)?, parse(expected)?);
    // `Value` indexing gives null for an absent field: a V1 checkpoint from
    // before the fingerprint is compared by its count and last review.
    if CHECKPOINT_HISTORY_FIELDS
        .iter()
        .any(|&field| found[field] != expected[field])
    {
        bail!(
            "the checkpoint this runtime was selectively loaded from now holds another state (it held {} reviews up to {}, now {} up to {}). Saving would combine the two. Load the checkpoint again and process the later reviews again.",
            expected["processed_review_count"],
            expected["last_review_id"],
            found["processed_review_count"],
            found["last_review_id"]
        );
    }
    Ok(())
}

fn checkpoint_version_for_model(model_version: ModelVersion, precision: StatePrecision) -> u32 {
    match (model_version, precision) {
        (ModelVersion::V1, StatePrecision::Fp32) => CHECKPOINT_BIN_VERSION,
        (ModelVersion::V1, StatePrecision::Fp16) => FP16_CHECKPOINT_BIN_VERSION,
        (ModelVersion::V2o, StatePrecision::Fp32) => V2O_CHECKPOINT_BIN_VERSION,
        (ModelVersion::V2o, StatePrecision::Fp16) => V2O_FP16_CHECKPOINT_BIN_VERSION,
        (ModelVersion::V3o, StatePrecision::Fp32) => V3O_CHECKPOINT_BIN_VERSION,
        (ModelVersion::V3o, StatePrecision::Fp16) => V3O_FP16_CHECKPOINT_BIN_VERSION,
    }
}

fn checkpoint_precision(version: u32) -> StatePrecision {
    if matches!(
        version,
        FP16_CHECKPOINT_BIN_VERSION
            | V2O_FP16_CHECKPOINT_BIN_VERSION
            | V3O_FP16_CHECKPOINT_BIN_VERSION
    ) {
        StatePrecision::Fp16
    } else {
        StatePrecision::Fp32
    }
}

fn validate_storage_metadata(metadata: &[u8], version: u32) -> Result<()> {
    let value: serde_json::Value =
        serde_json::from_slice(metadata).map_err(candle_core::Error::msg)?;
    let precision = checkpoint_precision(version);
    if value
        .get("state_precision")
        .is_some_and(|v| v.as_str() != Some(precision.name()))
        || (precision == StatePrecision::Fp16 && value.get("state_precision").is_none())
    {
        bail!("checkpoint state_precision metadata differs from its binary container");
    }
    let expected = format!("rwkv-p-rust-checkpoint-bin-v{version}");
    if value
        .get("storage_format")
        .is_some_and(|v| v.as_str() != Some(expected.as_str()))
        || (precision == StatePrecision::Fp16 && value.get("storage_format").is_none())
    {
        bail!("checkpoint storage_format differs from its binary container");
    }
    Ok(())
}

fn validate_checkpoint_metadata(
    metadata_json: &[u8],
    expected: &crate::weights::ModelArtifactIdentity,
    allow_legacy_v1: bool,
) -> Result<()> {
    if metadata_json.is_empty() {
        bail!("binary checkpoint metadata must not be empty");
    }
    let metadata: serde_json::Value = serde_json::from_slice(metadata_json).map_err(|err| {
        candle_core::Error::msg(format!(
            "Rust binary checkpoint metadata is not valid JSON: {err}"
        ))
    })?;
    let metadata = metadata.as_object().ok_or_else(|| {
        candle_core::Error::msg("Rust binary checkpoint metadata must be a JSON object")
    })?;
    let Some(identity) = metadata.get("model_identity") else {
        if allow_legacy_v1 && expected.model_version.as_str() == "v1" {
            // Checkpoints written before model identities were introduced are
            // unambiguously V1. Never infer another model's identity from legacy state.
            return Ok(());
        }
        if !allow_legacy_v1 {
            bail!(
                "Rust binary checkpoint metadata is missing model_identity; new checkpoints must record the loaded model artifact"
            );
        }
        bail!(
            "Rust binary checkpoint metadata is missing model_identity; legacy checkpoints are supported only by a V1 runtime"
        );
    };
    let identity = identity.as_object().ok_or_else(|| {
        candle_core::Error::msg("Rust binary checkpoint model_identity must be a JSON object")
    })?;

    for field in CHECKPOINT_MODEL_IDENTITY_FIELDS {
        if !identity.contains_key(field) {
            bail!("Rust binary checkpoint model_identity is missing required field {field:?}");
        }
    }
    for field in identity.keys() {
        if !CHECKPOINT_MODEL_IDENTITY_FIELDS.contains(&field.as_str()) {
            bail!("Rust binary checkpoint model_identity has unsupported field {field:?}");
        }
    }

    validate_identity_string(identity, "model_version", expected.model_version.as_str())?;
    validate_identity_string(identity, "model_format", &expected.model_format)?;
    validate_identity_string(identity, "model_input_schema", &expected.model_input_schema)?;
    validate_identity_string(
        identity,
        "feature_state_schema",
        &expected.feature_state_schema,
    )?;
    validate_identity_string(identity, "output_schema", &expected.output_schema)?;
    validate_identity_string(identity, "artifact_sha256", &expected.artifact_sha256)?;

    validate_identity_optional_string(
        identity,
        "source_checkpoint_sha256",
        expected.source_checkpoint_sha256.as_deref(),
    )?;
    validate_identity_optional_string(
        identity,
        "source_weights_sha256",
        expected.source_weights_sha256.as_deref(),
    )?;
    Ok(())
}

fn validate_identity_optional_string(
    identity: &serde_json::Map<String, serde_json::Value>,
    field: &str,
    expected: Option<&str>,
) -> Result<()> {
    let actual = identity.get(field).expect("presence checked by caller");
    match (expected, actual) {
        (None, serde_json::Value::Null) => {}
        (Some(expected), serde_json::Value::String(actual)) if actual == expected => {}
        (None, serde_json::Value::String(_)) | (Some(_), serde_json::Value::Null) => {
            bail!(
                "Rust binary checkpoint model_identity field {field:?} does not match the loaded model artifact"
            );
        }
        (Some(expected), serde_json::Value::String(actual)) => {
            bail!(
                "Rust binary checkpoint model_identity field {field:?} mismatch: expected {expected:?}, got {actual:?}"
            );
        }
        (_, actual) => {
            bail!(
                "Rust binary checkpoint model_identity field {field:?} must be a string or null, got {}",
                json_type_name(actual)
            );
        }
    }
    Ok(())
}

fn validate_identity_string(
    identity: &serde_json::Map<String, serde_json::Value>,
    field: &str,
    expected: &str,
) -> Result<()> {
    let actual = identity.get(field).expect("presence checked by caller");
    let actual = actual.as_str().ok_or_else(|| {
        candle_core::Error::msg(format!(
            "Rust binary checkpoint model_identity field {field:?} must be a string, got {}",
            json_type_name(actual)
        ))
    })?;
    if actual != expected {
        bail!(
            "Rust binary checkpoint model_identity field {field:?} mismatch: expected {expected:?}, got {actual:?}"
        );
    }
    Ok(())
}

fn json_type_name(value: &serde_json::Value) -> &'static str {
    match value {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "boolean",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Object(_) => "object",
    }
}

fn write_merged_runtime_state_bin_v2<R: Read + Seek, W: Write + Seek>(
    reader: &mut R,
    writer: &mut W,
    runtime: &NativeRuntime,
    scope: &CheckpointScope,
    backing_precision: StatePrecision,
) -> Result<()> {
    let current = &runtime.deterministic;

    let _ = bin_read_option_f64(reader, "first_day_offset")?;
    bin_write_option_f64(writer, current.first_day_offset)?;
    let _ = bin_read_option_f64(reader, "prev_day_offset")?;
    bin_write_option_f64(writer, current.prev_day_offset)?;
    let _ = bin_read_usize(reader, "card_count")?;
    bin_write_u64(writer, current.card_count, "card_count")?;

    bin_copy_merged_i64_set(
        reader,
        writer,
        "card_set",
        &current.card_set,
        &scope.card_ids,
    )?;
    bin_copy_merged_i64_map(
        reader,
        writer,
        "last_new_cards",
        &current.last_new_cards,
        &scope.card_ids,
        |reader| bin_read_usize(reader, "last_new_cards"),
        |writer, value| bin_write_u64(writer, *value, "last_new_cards"),
    )?;

    let _ = bin_read_i64(reader, "i")?;
    bin_write_i64(writer, current.i)?;
    bin_copy_merged_i64_map(
        reader,
        writer,
        "last_i",
        &current.last_i,
        &scope.card_ids,
        |reader| bin_read_i64(reader, "last_i"),
        |writer, value| bin_write_i64(writer, *value),
    )?;

    let _ = bin_read_f64(reader, "today")?;
    bin_write_f64(writer, current.today)?;
    let _ = bin_read_i64(reader, "today_reviews")?;
    bin_write_i64(writer, current.today_reviews)?;
    let _ = bin_read_i64(reader, "today_new_cards")?;
    bin_write_i64(writer, current.today_new_cards)?;

    bin_copy_merged_i64_map(
        reader,
        writer,
        "card2first_day_offset",
        &current.card2first_day_offset,
        &scope.card_ids,
        |reader| bin_read_f64(reader, "card2first_day_offset"),
        |writer, value| bin_write_f64(writer, *value),
    )?;
    bin_copy_merged_i64_map(
        reader,
        writer,
        "card2elapsed_days_cumulative",
        &current.card2elapsed_days_cumulative,
        &scope.card_ids,
        |reader| bin_read_f64(reader, "card2elapsed_days_cumulative"),
        |writer, value| bin_write_f64(writer, *value),
    )?;
    bin_copy_merged_i64_map(
        reader,
        writer,
        "card2elapsed_seconds_cumulative",
        &current.card2elapsed_seconds_cumulative,
        &scope.card_ids,
        |reader| bin_read_f64(reader, "card2elapsed_seconds_cumulative"),
        |writer, value| bin_write_f64(writer, *value),
    )?;

    bin_copy_merged_id_encodings(reader, writer, current, scope)?;

    let _ = bin_read_bytes(reader, "torch_rng_state")?;
    bin_write_bytes(
        writer,
        &current.id_rng.to_torch_rng_state_bytes(),
        "torch_rng_state",
    )?;

    bin_copy_merged_indexed_state_map(
        reader,
        writer,
        "card_states",
        &runtime.rnn.card_states,
        &runtime.rnn.flat_cpu_state.card_states,
        &scope.card_ids,
        backing_precision,
        runtime.rnn.state_precision,
    )?;
    bin_copy_merged_indexed_state_map(
        reader,
        writer,
        "note_states",
        &runtime.rnn.note_states,
        &runtime.rnn.flat_cpu_state.note_states,
        &scope.note_ids,
        backing_precision,
        runtime.rnn.state_precision,
    )?;
    bin_copy_merged_indexed_state_map(
        reader,
        writer,
        "deck_states",
        &runtime.rnn.deck_states,
        &runtime.rnn.flat_cpu_state.deck_states,
        &scope.deck_ids,
        StatePrecision::Fp32,
        StatePrecision::Fp32,
    )?;
    bin_copy_merged_indexed_state_map(
        reader,
        writer,
        "preset_states",
        &runtime.rnn.preset_states,
        &runtime.rnn.flat_cpu_state.preset_states,
        &scope.preset_ids,
        StatePrecision::Fp32,
        StatePrecision::Fp32,
    )?;
    bin_write_optional_state_combined(
        writer,
        runtime.rnn.global_state.as_ref(),
        runtime.rnn.flat_cpu_state.global_state.as_ref(),
    )
}

fn bin_copy_merged_i64_set<R: Read, W: Write + Seek>(
    reader: &mut R,
    writer: &mut W,
    field: &str,
    current: &BTreeSet<i64>,
    selected: &BTreeSet<i64>,
) -> Result<()> {
    let backing_len = bin_read_usize(reader, field)?;
    let count_position = write_count_placeholder(writer, field)?;
    let mut output_count = 0usize;
    let mut current_values = current.iter().copied().peekable();
    for _ in 0..backing_len {
        let backing_value = bin_read_i64(reader, field)?;
        while current_values
            .peek()
            .is_some_and(|value| *value < backing_value)
        {
            bin_write_i64(writer, current_values.next().expect("peeked current value"))?;
            output_count += 1;
        }
        if current_values.peek().copied() == Some(backing_value) {
            bin_write_i64(
                writer,
                current_values.next().expect("matched current value"),
            )?;
            output_count += 1;
        } else if !selected.contains(&backing_value) {
            bin_write_i64(writer, backing_value)?;
            output_count += 1;
        }
    }
    for value in current_values {
        bin_write_i64(writer, value)?;
        output_count += 1;
    }
    patch_count(writer, count_position, output_count, field)
}

fn bin_copy_merged_i64_map<R, W, V, ReadValue, WriteValue>(
    reader: &mut R,
    writer: &mut W,
    field: &str,
    current: &BTreeMap<i64, V>,
    selected: &BTreeSet<i64>,
    mut read_value: ReadValue,
    mut write_value: WriteValue,
) -> Result<()>
where
    R: Read,
    W: Write + Seek,
    ReadValue: FnMut(&mut R) -> Result<V>,
    WriteValue: FnMut(&mut W, &V) -> Result<()>,
{
    let backing_len = bin_read_usize(reader, field)?;
    let count_position = write_count_placeholder(writer, field)?;
    let mut output_count = 0usize;
    let mut current_values = current.iter().peekable();
    for _ in 0..backing_len {
        let backing_key = bin_read_i64(reader, field)?;
        let backing_value = read_value(reader)?;
        while let Some((current_key, current_value)) = current_values.peek().copied() {
            if *current_key >= backing_key {
                break;
            }
            bin_write_i64(writer, *current_key)?;
            write_value(writer, current_value)?;
            current_values.next();
            output_count += 1;
        }
        if let Some((current_key, current_value)) = current_values.peek().copied() {
            if *current_key == backing_key {
                bin_write_i64(writer, *current_key)?;
                write_value(writer, current_value)?;
                current_values.next();
                output_count += 1;
                continue;
            }
        }
        if !selected.contains(&backing_key) {
            bin_write_i64(writer, backing_key)?;
            write_value(writer, &backing_value)?;
            output_count += 1;
        }
    }
    for (key, value) in current_values {
        bin_write_i64(writer, *key)?;
        write_value(writer, value)?;
        output_count += 1;
    }
    patch_count(writer, count_position, output_count, field)
}

fn bin_copy_merged_id_encodings<R: Read, W: Write + Seek>(
    reader: &mut R,
    writer: &mut W,
    current: &FeatureState,
    scope: &CheckpointScope,
) -> Result<()> {
    let module_count = bin_read_usize(reader, "id_encodings")?;
    bin_write_u64(writer, module_count, "id_encodings")?;
    let mut seen_modules = BTreeSet::new();
    for _ in 0..module_count {
        let submodule = bin_read_string(reader, "id_encodings.submodule")?;
        if !seen_modules.insert(submodule.clone()) {
            bail!("id_encodings contains duplicate submodule {submodule:?}");
        }
        let Some((_, dim)) = ID_SUBMODULES
            .iter()
            .copied()
            .find(|(name, _)| *name == submodule)
        else {
            bail!("unsupported id_encodings submodule {submodule:?}");
        };
        bin_write_string(writer, &submodule)?;
        let selected = scope.ids_for_submodule(&submodule)?;
        let current_values = current
            .id_encodings
            .get(submodule.as_str())
            .expect("known identity encoding submodule");
        bin_copy_merged_i64_map(
            reader,
            writer,
            &format!("id_encodings[{submodule}]"),
            current_values,
            selected,
            |reader| {
                let value_count = bin_read_usize(reader, &submodule)?;
                if value_count != dim {
                    bail!("id_encodings[{submodule}] expected length {dim}, got {value_count}");
                }
                (0..value_count)
                    .map(|_| bin_read_f32(reader, &submodule))
                    .collect()
            },
            |writer, values| {
                if values.len() != dim {
                    bail!(
                        "id_encodings[{submodule}] expected length {dim}, got {}",
                        values.len()
                    );
                }
                bin_write_u64(writer, values.len(), &submodule)?;
                for value in values {
                    bin_write_f32(writer, *value)?;
                }
                Ok(())
            },
        )?;
    }
    Ok(())
}

fn write_count_placeholder<W: Write + Seek>(writer: &mut W, field: &str) -> Result<u64> {
    let position = writer.stream_position().map_err(|err| {
        candle_core::Error::msg(format!("failed to locate checkpoint count {field}: {err}"))
    })?;
    bin_write_u64(writer, 0, field)?;
    Ok(position)
}

fn patch_count<W: Write + Seek>(
    writer: &mut W,
    position: u64,
    count: usize,
    field: &str,
) -> Result<()> {
    let end = writer.stream_position().map_err(|err| {
        candle_core::Error::msg(format!("failed to finish checkpoint field {field}: {err}"))
    })?;
    writer.seek(SeekFrom::Start(position)).map_err(|err| {
        candle_core::Error::msg(format!("failed to patch checkpoint count {field}: {err}"))
    })?;
    bin_write_u64(writer, count, field)?;
    writer.seek(SeekFrom::Start(end)).map_err(|err| {
        candle_core::Error::msg(format!("failed to resume checkpoint field {field}: {err}"))
    })?;
    Ok(())
}

enum MergedStateEntry<'a> {
    Backing {
        offset: u64,
        byte_len: usize,
        output_byte_len: usize,
    },
    Current(&'a NativeRnnModuleState),
    Flat(&'a FlatNativeRnnModuleState),
}

fn bin_copy_merged_indexed_state_map<'a, R: Read + Seek, W: Write>(
    reader: &mut R,
    writer: &mut W,
    field: &str,
    current: &'a BTreeMap<i64, NativeRnnModuleState>,
    flat: &'a BTreeMap<i64, FlatNativeRnnModuleState>,
    selected: &BTreeSet<i64>,
    backing_precision: StatePrecision,
    output_precision: StatePrecision,
) -> Result<()> {
    let len = bin_read_usize(reader, field)?;
    let mut backing_index = bin_vec_with_capacity(len, field)?;
    for item_index in 0..len {
        let identity = bin_read_i64(reader, &format!("{field}[{item_index}].id"))?;
        let byte_len = bin_read_usize(reader, &format!("{field}[{identity}].byte_len"))?;
        backing_index.push((identity, byte_len));
    }
    let data_start = reader.stream_position().map_err(|err| {
        candle_core::Error::msg(format!(
            "failed to locate Rust checkpoint field {field}: {err}"
        ))
    })?;
    let mut offset = data_start;
    let mut entries = BTreeMap::new();
    for (identity, byte_len) in backing_index {
        if !selected.contains(&identity) {
            let output_byte_len = if backing_precision == output_precision {
                byte_len
            } else {
                // One detached entity at a time, never materialize omitted
                // recurrent maps just to convert a selective checkpoint.
                reader
                    .seek(SeekFrom::Start(offset))
                    .map_err(candle_core::Error::msg)?;
                let state = read_converted_backing_entity(
                    reader,
                    byte_len,
                    field,
                    backing_precision,
                    output_precision,
                )?;
                bin_entity_state_size(&state)?
            };
            if entries
                .insert(
                    identity,
                    MergedStateEntry::Backing {
                        offset,
                        byte_len,
                        output_byte_len,
                    },
                )
                .is_some()
            {
                bail!("{field} contains duplicate identity {identity}");
            }
        }
        offset = offset
            .checked_add(u64::try_from(byte_len).map_err(|_| {
                candle_core::Error::msg(format!("{field}[{identity}] length exceeds u64"))
            })?)
            .ok_or_else(|| candle_core::Error::msg(format!("{field} offset overflow")))?;
    }
    let backing_data_end = offset;
    for (identity, state) in current {
        entries.insert(*identity, MergedStateEntry::Current(state));
    }
    for (identity, state) in flat {
        let previous = entries.insert(*identity, MergedStateEntry::Flat(state));
        if matches!(
            previous,
            Some(MergedStateEntry::Current(_) | MergedStateEntry::Flat(_))
        ) {
            bail!("{field}[{identity}] exists in multiple CPU state representations");
        }
    }

    bin_write_u64(writer, entries.len(), field)?;
    for (identity, entry) in &entries {
        bin_write_i64(writer, *identity)?;
        let byte_len = match entry {
            MergedStateEntry::Backing {
                output_byte_len, ..
            } => *output_byte_len,
            MergedStateEntry::Current(state) => bin_entity_state_size(state)?,
            MergedStateEntry::Flat(state) => bin_flat_entity_state_size(state)?,
        };
        bin_write_u64(writer, byte_len, field)?;
    }
    reader
        .seek(SeekFrom::Start(data_start))
        .map_err(candle_core::Error::msg)?;
    let mut reader_position = data_start;
    // Reuse userspace buffering across small entity records. io::copy may
    // specialize through BufReader/BufWriter to a kernel file copy, paying
    // descriptor queries and synchronous copies for every omitted entity.
    let mut copy_scratch = [0u8; 64 * 1024];
    for (identity, entry) in entries {
        match entry {
            MergedStateEntry::Backing {
                offset, byte_len, ..
            } => {
                if reader_position != offset {
                    reader.seek(SeekFrom::Start(offset)).map_err(|err| {
                        candle_core::Error::msg(format!(
                            "failed to seek Rust checkpoint field {field}[{identity}]: {err}"
                        ))
                    })?;
                }
                if backing_precision != output_precision {
                    let state = read_converted_backing_entity(
                        reader,
                        byte_len,
                        field,
                        backing_precision,
                        output_precision,
                    )?;
                    bin_write_entity_state(writer, &state)?;
                } else {
                    let mut limited = (&mut *reader).take(byte_len as u64);
                    let copied = copy_checkpoint_bytes(&mut limited, writer, &mut copy_scratch)
                        .map_err(|err| {
                            candle_core::Error::msg(format!(
                                "failed to copy Rust checkpoint field {field}[{identity}]: {err}"
                            ))
                        })?;
                    if copied != byte_len as u64 {
                        bail!("{field}[{identity}] expected {byte_len} backing bytes, copied {copied}");
                    }
                }
                reader_position = offset + byte_len as u64;
            }
            MergedStateEntry::Current(state) => bin_write_entity_state(writer, state)?,
            MergedStateEntry::Flat(state) => bin_write_flat_entity_state(writer, state)?,
        }
    }
    if reader_position != backing_data_end {
        reader
            .seek(SeekFrom::Start(backing_data_end))
            .map_err(|err| {
                candle_core::Error::msg(format!(
                    "failed to finish Rust checkpoint field {field}: {err}"
                ))
            })?;
    }
    Ok(())
}

fn copy_checkpoint_bytes(
    reader: &mut impl Read,
    writer: &mut impl Write,
    scratch: &mut [u8],
) -> std::io::Result<u64> {
    let mut copied = 0;
    loop {
        match reader.read(scratch) {
            Ok(0) => return Ok(copied),
            Ok(count) => {
                writer.write_all(&scratch[..count])?;
                copied += count as u64;
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
}

fn read_converted_backing_entity<R: Read>(
    reader: &mut R,
    byte_len: usize,
    field: &str,
    source: StatePrecision,
    target: StatePrecision,
) -> Result<NativeRnnModuleState> {
    source.require_loadable_into(target)?;
    let mut limited = reader.take(byte_len as u64);
    let mode = if source == StatePrecision::Fp16 {
        TensorReadMode::Half
    } else {
        TensorReadMode::Bulk
    };
    let state = bin_read_entity_state(&mut limited, field, mode)?;
    if limited.limit() != 0 {
        bail!("{field} has an invalid entity byte length");
    }
    state.stored(target)
}

fn restore_runtime_checkpoint_bin<R: Read + Seek>(
    reader: &mut R,
    runtime: &mut NativeRuntime,
    scope: Option<&CheckpointScope>,
) -> Result<()> {
    restore_runtime_checkpoint_bin_with_mode(reader, runtime, scope, TensorReadMode::Bulk)
}

fn restore_runtime_checkpoint_bin_with_mode<R: Read + Seek>(
    reader: &mut R,
    runtime: &mut NativeRuntime,
    scope: Option<&CheckpointScope>,
    tensor_read_mode: TensorReadMode,
) -> Result<()> {
    let mut magic = vec![0u8; CHECKPOINT_BIN_MAGIC.len()];
    bin_read_exact(reader, &mut magic, "binary checkpoint magic")?;
    if magic != CHECKPOINT_BIN_MAGIC {
        bail!("unsupported Rust binary checkpoint magic");
    }
    let version = bin_read_u32(reader, "binary checkpoint version")?;
    if REMOVED_V5O_CHECKPOINT_BIN_VERSIONS.contains(&version) {
        bail!("this is a V5o checkpoint (version {version}): {V5O_REMOVED_MESSAGE}");
    }
    if !matches!(
        version,
        LEGACY_CHECKPOINT_BIN_VERSION
            | CHECKPOINT_BIN_VERSION
            | FP16_CHECKPOINT_BIN_VERSION
            | V2O_CHECKPOINT_BIN_VERSION
            | V2O_FP16_CHECKPOINT_BIN_VERSION
            | V3O_CHECKPOINT_BIN_VERSION
            | V3O_FP16_CHECKPOINT_BIN_VERSION
    ) {
        bail!(
            "unsupported Rust binary checkpoint version {version}, expected 1, 2, 5, 7, 8, 9, or 10"
        );
    }
    let metadata_len = bin_read_usize(reader, "metadata_json")?;
    if matches!(
        version,
        V2O_CHECKPOINT_BIN_VERSION | V2O_FP16_CHECKPOINT_BIN_VERSION
    ) && metadata_len > v2o::MAX_METADATA_BYTES
    {
        bail!("V2o checkpoint metadata exceeds its size bound");
    }
    let v3o = matches!(
        version,
        V3O_CHECKPOINT_BIN_VERSION | V3O_FP16_CHECKPOINT_BIN_VERSION
    );
    if v3o && metadata_len > v2o::MAX_METADATA_BYTES {
        bail!("V3o checkpoint metadata exceeds its size bound");
    }
    let metadata = bin_read_exact_vec(reader, metadata_len, "binary checkpoint metadata")?;
    validate_checkpoint_metadata(&metadata, &runtime.rnn.model_info.identity, true)?;
    validate_storage_metadata(&metadata, version)?;
    let precision = checkpoint_precision(version);
    precision.require_loadable_into(runtime.rnn.state_precision)?;
    if matches!(
        version,
        V2O_CHECKPOINT_BIN_VERSION | V2O_FP16_CHECKPOINT_BIN_VERSION
    ) {
        return v2o::restore_v2o(
            reader,
            runtime,
            scope,
            &metadata,
            precision,
            tensor_read_mode,
            false,
        );
    }
    if v3o {
        return v2o::restore_v2o(
            reader,
            runtime,
            scope,
            &metadata,
            precision,
            tensor_read_mode,
            true,
        );
    }
    if runtime.rnn.model_version() == ModelVersion::V2o {
        bail!("V2o requires a version-7 or version-8 checkpoint");
    }
    if runtime.rnn.model_version() == ModelVersion::V3o {
        bail!("V3o requires a version-9 or version-10 checkpoint");
    }
    if version == LEGACY_CHECKPOINT_BIN_VERSION {
        read_runtime_state_bin_v1(reader, runtime, tensor_read_mode)?;
        if let Some(scope) = scope {
            filter_runtime_state(runtime, scope);
        }
        return Ok(());
    }
    read_runtime_state_bin_v2(reader, runtime, scope, tensor_read_mode, precision)
}

fn write_runtime_state_bin_v2<W: Write>(
    writer: &mut W,
    state: &FeatureState,
    rnn: &NativeRnn,
) -> Result<()> {
    bin_write_option_f64(writer, state.first_day_offset)?;
    bin_write_option_f64(writer, state.prev_day_offset)?;
    bin_write_u64(writer, state.card_count, "card_count")?;
    bin_write_i64_set(writer, &state.card_set)?;
    bin_write_i64_usize_map(writer, &state.last_new_cards, "last_new_cards")?;
    bin_write_i64(writer, state.i)?;
    bin_write_i64_i64_map(writer, &state.last_i)?;
    bin_write_f64(writer, state.today)?;
    bin_write_i64(writer, state.today_reviews)?;
    bin_write_i64(writer, state.today_new_cards)?;
    bin_write_i64_f64_map(writer, &state.card2first_day_offset)?;
    bin_write_i64_f64_map(writer, &state.card2elapsed_days_cumulative)?;
    bin_write_i64_f64_map(writer, &state.card2elapsed_seconds_cumulative)?;
    bin_write_id_encodings(writer, &state.id_encodings)?;
    let rng_state = state.id_rng.to_torch_rng_state_bytes();
    bin_write_bytes(writer, &rng_state, "torch_rng_state")?;
    bin_write_indexed_state_map_combined(
        writer,
        &rnn.card_states,
        &rnn.flat_cpu_state.card_states,
    )?;
    bin_write_indexed_state_map_combined(
        writer,
        &rnn.note_states,
        &rnn.flat_cpu_state.note_states,
    )?;
    bin_write_indexed_state_map_combined(
        writer,
        &rnn.deck_states,
        &rnn.flat_cpu_state.deck_states,
    )?;
    bin_write_indexed_state_map_combined(
        writer,
        &rnn.preset_states,
        &rnn.flat_cpu_state.preset_states,
    )?;
    bin_write_optional_state_combined(
        writer,
        rnn.global_state.as_ref(),
        rnn.flat_cpu_state.global_state.as_ref(),
    )?;
    Ok(())
}

fn read_runtime_state_bin_v1<R: Read>(
    reader: &mut R,
    runtime: &mut NativeRuntime,
    tensor_read_mode: TensorReadMode,
) -> Result<()> {
    let first_day_offset = bin_read_option_f64(reader, "first_day_offset")?;
    let prev_day_offset = bin_read_option_f64(reader, "prev_day_offset")?;
    let card_set = bin_read_i64_set(reader, "card_set")?;
    let last_new_cards = bin_read_i64_usize_map(reader, "last_new_cards")?;
    let i = bin_read_i64(reader, "i")?;
    let last_i = bin_read_i64_i64_map(reader, "last_i")?;
    let today = bin_read_f64(reader, "today")?;
    let today_reviews = bin_read_i64(reader, "today_reviews")?;
    let today_new_cards = bin_read_i64(reader, "today_new_cards")?;
    let card2first_day_offset = bin_read_i64_f64_map(reader, "card2first_day_offset")?;
    let card2elapsed_days_cumulative =
        bin_read_i64_f64_map(reader, "card2elapsed_days_cumulative")?;
    let card2elapsed_seconds_cumulative =
        bin_read_i64_f64_map(reader, "card2elapsed_seconds_cumulative")?;
    let id_encodings = bin_read_id_encodings(reader)?;
    let rng_state = bin_read_bytes(reader, "torch_rng_state")?;
    let card_note_mode = card_note_read_mode(
        StatePrecision::Fp32,
        runtime.rnn.state_precision,
        tensor_read_mode,
    );
    let card_states = bin_read_state_map(reader, "card_states", card_note_mode)?;
    let note_states = bin_read_state_map(reader, "note_states", card_note_mode)?;
    let deck_states = bin_read_state_map(reader, "deck_states", tensor_read_mode)?;
    let preset_states = bin_read_state_map(reader, "preset_states", tensor_read_mode)?;
    let global_state = bin_read_optional_state(reader, "global_state", tensor_read_mode)?;

    let mut deterministic = FeatureState::with_torch_seed(5489);
    deterministic.first_day_offset = first_day_offset;
    deterministic.prev_day_offset = prev_day_offset;
    deterministic.card_set = card_set;
    deterministic.card_count = deterministic.card_set.len();
    deterministic.last_new_cards = last_new_cards;
    deterministic.i = i;
    deterministic.last_i = last_i;
    deterministic.today = today;
    deterministic.today_reviews = today_reviews;
    deterministic.today_new_cards = today_new_cards;
    deterministic.card2first_day_offset = card2first_day_offset;
    deterministic.card2elapsed_days_cumulative = card2elapsed_days_cumulative;
    deterministic.card2elapsed_seconds_cumulative = card2elapsed_seconds_cumulative;
    deterministic.id_encodings = id_encodings;
    deterministic.id_rng =
        TorchMt19937::from_torch_rng_state(&rng_state).map_err(candle_core::Error::msg)?;

    let card_states = super::state::stored_state_map(card_states, runtime.rnn.state_precision)?;
    let note_states = super::state::stored_state_map(note_states, runtime.rnn.state_precision)?;
    runtime.rnn.card_states = card_states;
    runtime.rnn.note_states = note_states;
    runtime.rnn.deck_states = deck_states;
    runtime.rnn.preset_states = preset_states;
    runtime.rnn.global_state = global_state;
    runtime.rnn.flat_cpu_state.clear();
    deterministic.recurrent_state_keys.card_states =
        runtime.rnn.card_states.keys().copied().collect();
    deterministic.recurrent_state_keys.note_states =
        runtime.rnn.note_states.keys().copied().collect();
    deterministic.recurrent_state_keys.deck_states =
        runtime.rnn.deck_states.keys().copied().collect();
    deterministic.recurrent_state_keys.preset_states =
        runtime.rnn.preset_states.keys().copied().collect();
    deterministic.recurrent_state_keys.global_state = runtime.rnn.global_state.is_some();
    runtime.deterministic = deterministic;
    Ok(())
}

fn read_runtime_state_bin_v2<R: Read + Seek>(
    reader: &mut R,
    runtime: &mut NativeRuntime,
    scope: Option<&CheckpointScope>,
    tensor_read_mode: TensorReadMode,
    precision: StatePrecision,
) -> Result<()> {
    let first_day_offset = bin_read_option_f64(reader, "first_day_offset")?;
    let prev_day_offset = bin_read_option_f64(reader, "prev_day_offset")?;
    let card_count = bin_read_usize(reader, "card_count")?;
    let card_set =
        bin_read_i64_set_selected(reader, "card_set", scope.map(|value| &value.card_ids))?;
    let last_new_cards = bin_read_i64_usize_map_selected(
        reader,
        "last_new_cards",
        scope.map(|value| &value.card_ids),
    )?;
    let i = bin_read_i64(reader, "i")?;
    let last_i =
        bin_read_i64_i64_map_selected(reader, "last_i", scope.map(|value| &value.card_ids))?;
    let today = bin_read_f64(reader, "today")?;
    let today_reviews = bin_read_i64(reader, "today_reviews")?;
    let today_new_cards = bin_read_i64(reader, "today_new_cards")?;
    let card2first_day_offset = bin_read_i64_f64_map_selected(
        reader,
        "card2first_day_offset",
        scope.map(|value| &value.card_ids),
    )?;
    let card2elapsed_days_cumulative = bin_read_i64_f64_map_selected(
        reader,
        "card2elapsed_days_cumulative",
        scope.map(|value| &value.card_ids),
    )?;
    let card2elapsed_seconds_cumulative = bin_read_i64_f64_map_selected(
        reader,
        "card2elapsed_seconds_cumulative",
        scope.map(|value| &value.card_ids),
    )?;
    let id_encodings = bin_read_id_encodings_selected(reader, scope)?;
    let rng_state = bin_read_bytes(reader, "torch_rng_state")?;
    let card_note_mode =
        card_note_read_mode(precision, runtime.rnn.state_precision, tensor_read_mode);
    let card_states = bin_read_indexed_state_map(
        reader,
        "card_states",
        scope.map(|value| &value.card_ids),
        card_note_mode,
    )?;
    let note_states = bin_read_indexed_state_map(
        reader,
        "note_states",
        scope.map(|value| &value.note_ids),
        card_note_mode,
    )?;
    let deck_states = bin_read_indexed_state_map(
        reader,
        "deck_states",
        scope.map(|value| &value.deck_ids),
        tensor_read_mode,
    )?;
    let preset_states = bin_read_indexed_state_map(
        reader,
        "preset_states",
        scope.map(|value| &value.preset_ids),
        tensor_read_mode,
    )?;
    let global_state = bin_read_optional_state(reader, "global_state", tensor_read_mode)?;

    let mut deterministic = FeatureState::with_torch_seed(5489);
    deterministic.first_day_offset = first_day_offset;
    deterministic.prev_day_offset = prev_day_offset;
    deterministic.card_set = card_set;
    deterministic.card_count = card_count;
    deterministic.last_new_cards = last_new_cards;
    deterministic.i = i;
    deterministic.last_i = last_i;
    deterministic.today = today;
    deterministic.today_reviews = today_reviews;
    deterministic.today_new_cards = today_new_cards;
    deterministic.card2first_day_offset = card2first_day_offset;
    deterministic.card2elapsed_days_cumulative = card2elapsed_days_cumulative;
    deterministic.card2elapsed_seconds_cumulative = card2elapsed_seconds_cumulative;
    deterministic.id_encodings = id_encodings;
    deterministic.id_rng =
        TorchMt19937::from_torch_rng_state(&rng_state).map_err(candle_core::Error::msg)?;
    let card_states = super::state::stored_state_map(card_states, runtime.rnn.state_precision)?;
    let note_states = super::state::stored_state_map(note_states, runtime.rnn.state_precision)?;
    runtime.rnn.card_states = card_states;
    runtime.rnn.note_states = note_states;
    runtime.rnn.deck_states = deck_states;
    runtime.rnn.preset_states = preset_states;
    runtime.rnn.global_state = global_state;
    runtime.rnn.flat_cpu_state.clear();
    set_recurrent_state_keys(&mut deterministic, &runtime.rnn);
    runtime.deterministic = deterministic;
    Ok(())
}

fn filter_runtime_state(runtime: &mut NativeRuntime, scope: &CheckpointScope) {
    filter_feature_state(&mut runtime.deterministic, scope);
    runtime
        .rnn
        .card_states
        .retain(|identity, _| scope.card_ids.contains(identity));
    runtime
        .rnn
        .note_states
        .retain(|identity, _| scope.note_ids.contains(identity));
    runtime
        .rnn
        .deck_states
        .retain(|identity, _| scope.deck_ids.contains(identity));
    runtime
        .rnn
        .preset_states
        .retain(|identity, _| scope.preset_ids.contains(identity));
    set_recurrent_state_keys(&mut runtime.deterministic, &runtime.rnn);
}

fn filter_feature_state(state: &mut FeatureState, scope: &CheckpointScope) {
    state
        .card_set
        .retain(|identity| scope.card_ids.contains(identity));
    state
        .last_new_cards
        .retain(|identity, _| scope.card_ids.contains(identity));
    state
        .last_i
        .retain(|identity, _| scope.card_ids.contains(identity));
    state
        .card2first_day_offset
        .retain(|identity, _| scope.card_ids.contains(identity));
    state
        .card2elapsed_days_cumulative
        .retain(|identity, _| scope.card_ids.contains(identity));
    state
        .card2elapsed_seconds_cumulative
        .retain(|identity, _| scope.card_ids.contains(identity));
    for (submodule, _) in ID_SUBMODULES {
        let selected = scope
            .ids_for_submodule(submodule)
            .expect("ID_SUBMODULES only contains supported identity modules");
        state
            .id_encodings
            .get_mut(submodule)
            .expect("id encoding map initialized for every submodule")
            .retain(|identity, _| selected.contains(identity));
    }
}

fn set_recurrent_state_keys(state: &mut FeatureState, rnn: &NativeRnn) {
    state.recurrent_state_keys.card_states = rnn
        .card_states
        .keys()
        .chain(rnn.flat_cpu_state.card_states.keys())
        .copied()
        .collect();
    state.recurrent_state_keys.note_states = rnn
        .note_states
        .keys()
        .chain(rnn.flat_cpu_state.note_states.keys())
        .copied()
        .collect();
    state.recurrent_state_keys.deck_states = rnn
        .deck_states
        .keys()
        .chain(rnn.flat_cpu_state.deck_states.keys())
        .copied()
        .collect();
    state.recurrent_state_keys.preset_states = rnn
        .preset_states
        .keys()
        .chain(rnn.flat_cpu_state.preset_states.keys())
        .copied()
        .collect();
    state.recurrent_state_keys.global_state =
        rnn.global_state.is_some() || rnn.flat_cpu_state.global_state.is_some();
}

#[derive(Clone, Copy)]
enum CpuStateEntry<'a> {
    Canonical(&'a NativeRnnModuleState),
    Flat(&'a FlatNativeRnnModuleState),
}

fn for_each_cpu_state<'a, F>(
    canonical: &'a BTreeMap<i64, NativeRnnModuleState>,
    flat: &'a BTreeMap<i64, FlatNativeRnnModuleState>,
    mut visit: F,
) -> Result<()>
where
    F: FnMut(i64, CpuStateEntry<'a>) -> Result<()>,
{
    let mut canonical = canonical.iter().peekable();
    let mut flat = flat.iter().peekable();
    loop {
        match (canonical.peek(), flat.peek()) {
            (Some((canonical_id, _)), Some((flat_id, _))) => match canonical_id.cmp(flat_id) {
                std::cmp::Ordering::Less => {
                    let (identity, state) = canonical.next().expect("peeked canonical state");
                    visit(*identity, CpuStateEntry::Canonical(state))?;
                }
                std::cmp::Ordering::Greater => {
                    let (identity, state) = flat.next().expect("peeked flat state");
                    visit(*identity, CpuStateEntry::Flat(state))?;
                }
                std::cmp::Ordering::Equal => {
                    bail!(
                            "recurrent-state identity {canonical_id} exists in flat and canonical CPU state"
                        );
                }
            },
            (Some(_), None) => {
                let (identity, state) = canonical.next().expect("peeked canonical state");
                visit(*identity, CpuStateEntry::Canonical(state))?;
            }
            (None, Some(_)) => {
                let (identity, state) = flat.next().expect("peeked flat state");
                visit(*identity, CpuStateEntry::Flat(state))?;
            }
            (None, None) => return Ok(()),
        }
    }
}

fn bin_write_indexed_state_map_combined<W: Write>(
    writer: &mut W,
    canonical: &BTreeMap<i64, NativeRnnModuleState>,
    flat: &BTreeMap<i64, FlatNativeRnnModuleState>,
) -> Result<()> {
    let len = canonical
        .len()
        .checked_add(flat.len())
        .ok_or_else(|| candle_core::Error::msg("indexed state map length overflow"))?;
    bin_write_u64(writer, len, "indexed state map")?;
    for_each_cpu_state(canonical, flat, |identity, state| {
        bin_write_i64(writer, identity)?;
        let byte_len = match state {
            CpuStateEntry::Canonical(state) => bin_entity_state_size(state)?,
            CpuStateEntry::Flat(state) => bin_flat_entity_state_size(state)?,
        };
        bin_write_u64(writer, byte_len, "entity state")
    })?;
    for_each_cpu_state(canonical, flat, |_identity, state| match state {
        CpuStateEntry::Canonical(state) => bin_write_entity_state(writer, state),
        CpuStateEntry::Flat(state) => bin_write_flat_entity_state(writer, state),
    })
}

fn bin_read_indexed_state_map<R: Read + Seek>(
    reader: &mut R,
    field: &str,
    selected_ids: Option<&BTreeSet<i64>>,
    tensor_read_mode: TensorReadMode,
) -> Result<BTreeMap<i64, NativeRnnModuleState>> {
    bin_read_checked_indexed_state_map(reader, field, selected_ids, tensor_read_mode, |_| Ok(()))
}

/// `bin_read_indexed_state_map` with a check of the whole index, selected or
/// not, before any state is read. The index lists (identity, byte length).
fn bin_read_checked_indexed_state_map<R: Read + Seek>(
    reader: &mut R,
    field: &str,
    selected_ids: Option<&BTreeSet<i64>>,
    tensor_read_mode: TensorReadMode,
    check_index: impl FnOnce(&[(i64, usize)]) -> Result<()>,
) -> Result<BTreeMap<i64, NativeRnnModuleState>> {
    let len = bin_read_usize(reader, field)?;
    let mut index = bin_vec_with_capacity(len, field)?;
    for item_index in 0..len {
        let identity = bin_read_i64(reader, &format!("{field}[{item_index}].id"))?;
        let byte_len = bin_read_usize(reader, &format!("{field}[{identity}].byte_len"))?;
        index.push((identity, byte_len));
    }
    check_index(&index)?;

    let data_start = reader.stream_position().map_err(|err| {
        candle_core::Error::msg(format!(
            "failed to locate Rust checkpoint field {field}: {err}"
        ))
    })?;
    let mut offset = data_start;
    let mut reader_position = data_start;
    let mut states = BTreeMap::new();
    for (identity, byte_len) in index {
        let next_offset = offset
            .checked_add(u64::try_from(byte_len).map_err(|_| {
                candle_core::Error::msg(format!("{field}[{identity}] length exceeds u64"))
            })?)
            .ok_or_else(|| candle_core::Error::msg(format!("{field} offset overflow")))?;
        if selected_ids
            .map(|selected| selected.contains(&identity))
            .unwrap_or(true)
        {
            if reader_position != offset {
                reader.seek(SeekFrom::Start(offset)).map_err(|err| {
                    candle_core::Error::msg(format!(
                        "failed to seek Rust checkpoint field {field}[{identity}]: {err}"
                    ))
                })?;
            }
            let mut entry_reader = (&mut *reader).take(byte_len as u64);
            let state = bin_read_entity_state(
                &mut entry_reader,
                &format!("{field}[{identity}]"),
                tensor_read_mode,
            )?;
            let remaining = entry_reader.limit();
            if remaining != 0 {
                bail!(
                    "{field}[{identity}] expected {byte_len} bytes, consumed {}",
                    byte_len as u64 - remaining
                );
            }
            if states.insert(identity, state).is_some() {
                bail!("{field} contains duplicate identity {identity}");
            }
            reader_position = next_offset;
        }
        offset = next_offset;
    }
    if reader_position != offset {
        reader.seek(SeekFrom::Start(offset)).map_err(|err| {
            candle_core::Error::msg(format!(
                "failed to seek past Rust checkpoint field {field}: {err}"
            ))
        })?;
    }
    Ok(states)
}

fn bin_entity_state_size(state: &NativeRnnModuleState) -> Result<usize> {
    let time_x = bin_tensor_vec_size(&state.time_x_shift_b1c_by_layer, 3)?;
    let time_state = bin_tensor_vec_size(&state.time_state_b1hkk_by_layer, 5)?;
    let channel = bin_tensor_vec_size(&state.channel_state_b1c_by_layer, 3)?;
    time_x
        .checked_add(time_state)
        .and_then(|size| size.checked_add(channel))
        .ok_or_else(|| candle_core::Error::msg("entity state byte size overflow"))
}

fn bin_flat_entity_state_size(state: &FlatNativeRnnModuleState) -> Result<usize> {
    fn tensor_vec_size(layers: usize, rank: usize, values: usize, width: usize) -> Result<usize> {
        let tensor_size = mem::size_of::<u8>()
            .checked_add(
                rank.checked_mul(mem::size_of::<u64>())
                    .ok_or_else(|| candle_core::Error::msg("flat tensor shape size overflow"))?,
            )
            .and_then(|size| size.checked_add(mem::size_of::<u64>()))
            .and_then(|size| size.checked_add(values.checked_mul(width)?))
            .ok_or_else(|| candle_core::Error::msg("flat tensor byte size overflow"))?;
        mem::size_of::<u64>()
            .checked_add(
                layers
                    .checked_mul(tensor_size)
                    .ok_or_else(|| candle_core::Error::msg("flat tensor vector size overflow"))?,
            )
            .ok_or_else(|| candle_core::Error::msg("flat tensor vector size overflow"))
    }

    let layers = state.layers();
    let width = if state.is_f16() { 2 } else { 4 };
    let time_x = tensor_vec_size(layers, 3, FLAT_STATE_CHANNELS, width)?;
    let recurrent = tensor_vec_size(layers, 5, FLAT_STATE_MATRIX_ELEMENTS, width)?;
    let channel = tensor_vec_size(layers, 3, FLAT_STATE_CHANNELS, width)?;
    time_x
        .checked_add(recurrent)
        .and_then(|size| size.checked_add(channel))
        .ok_or_else(|| candle_core::Error::msg("flat entity state byte size overflow"))
}

fn bin_tensor_vec_size(tensors: &[Tensor], expected_rank: usize) -> Result<usize> {
    let mut size = mem::size_of::<u64>();
    for tensor in tensors {
        if tensor.rank() != expected_rank {
            bail!(
                "binary checkpoint tensor expected rank {expected_rank}, got shape {:?}",
                tensor.dims()
            );
        }
        let tensor_size = mem::size_of::<u8>()
            .checked_add(
                expected_rank
                    .checked_mul(mem::size_of::<u64>())
                    .ok_or_else(|| candle_core::Error::msg("tensor shape byte size overflow"))?,
            )
            .and_then(|value| value.checked_add(mem::size_of::<u64>()))
            .and_then(|value| {
                value.checked_add(
                    tensor
                        .elem_count()
                        .checked_mul(tensor.dtype().size_in_bytes())?,
                )
            })
            .ok_or_else(|| candle_core::Error::msg("tensor byte size overflow"))?;
        size = size
            .checked_add(tensor_size)
            .ok_or_else(|| candle_core::Error::msg("tensor vector byte size overflow"))?;
    }
    Ok(size)
}

fn bin_read_state_map<R: Read>(
    reader: &mut R,
    field: &str,
    tensor_read_mode: TensorReadMode,
) -> Result<BTreeMap<i64, NativeRnnModuleState>> {
    let len = bin_read_usize(reader, field)?;
    let mut states = BTreeMap::new();
    for index in 0..len {
        let id = bin_read_i64(reader, &format!("{field}[{index}].id"))?;
        let state = bin_read_entity_state(reader, &format!("{field}[{id}]"), tensor_read_mode)?;
        if states.insert(id, state).is_some() {
            bail!("{field} contains duplicate identity {id}");
        }
    }
    Ok(states)
}

#[cfg(test)]
fn bin_write_optional_state<W: Write>(
    writer: &mut W,
    state: Option<&NativeRnnModuleState>,
) -> Result<()> {
    match state {
        Some(state) => {
            bin_write_u8(writer, 1)?;
            bin_write_entity_state(writer, state)
        }
        None => bin_write_u8(writer, 0),
    }
}

fn bin_write_optional_state_combined<W: Write>(
    writer: &mut W,
    canonical: Option<&NativeRnnModuleState>,
    flat: Option<&FlatNativeRnnModuleState>,
) -> Result<()> {
    match (canonical, flat) {
        (Some(_), Some(_)) => bail!("global state exists in flat and canonical CPU state"),
        (Some(state), None) => {
            bin_write_u8(writer, 1)?;
            bin_write_entity_state(writer, state)
        }
        (None, Some(state)) => {
            bin_write_u8(writer, 1)?;
            bin_write_flat_entity_state(writer, state)
        }
        (None, None) => bin_write_u8(writer, 0),
    }
}

fn bin_read_optional_state<R: Read>(
    reader: &mut R,
    field: &str,
    tensor_read_mode: TensorReadMode,
) -> Result<Option<NativeRnnModuleState>> {
    match bin_read_u8(reader, field)? {
        0 => Ok(None),
        1 => bin_read_entity_state(reader, field, tensor_read_mode).map(Some),
        tag => {
            bail!("{field} optional state tag must be 0 or 1, got {tag}");
        }
    }
}

fn bin_write_entity_state<W: Write>(writer: &mut W, state: &NativeRnnModuleState) -> Result<()> {
    bin_write_tensor_vec(writer, &state.time_x_shift_b1c_by_layer, 3)?;
    bin_write_tensor_vec(writer, &state.time_state_b1hkk_by_layer, 5)?;
    bin_write_tensor_vec(writer, &state.channel_state_b1c_by_layer, 3)?;
    Ok(())
}

fn bin_write_flat_entity_state<W: Write>(
    writer: &mut W,
    state: &FlatNativeRnnModuleState,
) -> Result<()> {
    if let Some(values) = state.fp16_values() {
        return bin_write_flat_entity_values(
            writer,
            state.layers(),
            values,
            |writer, dims, values| {
                bin_write_tensor_header(writer, dims, values.len())?;
                bin_write_fp16_values(writer, values)
            },
        );
    }
    let values = state.values();
    bin_write_flat_entity_values(
        writer,
        state.layers(),
        values.as_ref(),
        |writer, dims, values| bin_write_flat_tensor(writer, dims, values, false),
    )
}

fn bin_write_flat_entity_values<W: Write, T>(
    writer: &mut W,
    layers: usize,
    values: &[T],
    mut write_tensor: impl FnMut(&mut W, &[usize], &[T]) -> Result<()>,
) -> Result<()> {
    if values.len() != layers * FLAT_STATE_LAYER_ELEMENTS {
        bail!("flat recurrent-state layout has the wrong size");
    }

    bin_write_u64(writer, layers, "flat time-shift tensor vector")?;
    for layer in 0..layers {
        let base = layer * FLAT_STATE_LAYER_ELEMENTS;
        write_tensor(
            writer,
            &[1, 1, FLAT_STATE_CHANNELS],
            &values[base..base + FLAT_STATE_CHANNELS],
        )?;
    }
    bin_write_u64(writer, layers, "flat recurrent tensor vector")?;
    for layer in 0..layers {
        let base = layer * FLAT_STATE_LAYER_ELEMENTS + FLAT_STATE_CHANNELS;
        write_tensor(
            writer,
            &[
                1,
                1,
                FLAT_STATE_HEADS,
                FLAT_STATE_HEAD_SIZE,
                FLAT_STATE_HEAD_SIZE,
            ],
            &values[base..base + FLAT_STATE_MATRIX_ELEMENTS],
        )?;
    }
    bin_write_u64(writer, layers, "flat channel-state tensor vector")?;
    for layer in 0..layers {
        let base =
            layer * FLAT_STATE_LAYER_ELEMENTS + FLAT_STATE_CHANNELS + FLAT_STATE_MATRIX_ELEMENTS;
        write_tensor(
            writer,
            &[1, 1, FLAT_STATE_CHANNELS],
            &values[base..base + FLAT_STATE_CHANNELS],
        )?;
    }
    Ok(())
}

fn bin_write_flat_tensor<W: Write>(
    writer: &mut W,
    dims: &[usize],
    values: &[f32],
    half: bool,
) -> Result<()> {
    bin_write_tensor_header(writer, dims, values.len())?;
    if half {
        let encoded = crate::state_precision::finite_fp16_values(values)?;
        bin_write_fp16_values(writer, &encoded)
    } else {
        bin_write_f32_values(writer, values)
    }
}

fn bin_write_tensor_header<W: Write>(
    writer: &mut W,
    dims: &[usize],
    value_count: usize,
) -> Result<()> {
    let expected_values = dims
        .iter()
        .try_fold(1usize, |count, dim| count.checked_mul(*dim))
        .ok_or_else(|| candle_core::Error::msg("flat tensor element count overflow"))?;
    if expected_values != value_count {
        bail!(
            "flat tensor shape {:?} expects {expected_values} values, got {}",
            dims,
            value_count
        );
    }
    bin_write_u8(
        writer,
        u8::try_from(dims.len()).map_err(|_| candle_core::Error::msg("tensor rank exceeds u8"))?,
    )?;
    for dim in dims {
        bin_write_u64(writer, *dim, "flat tensor dimension")?;
    }
    bin_write_u64(writer, value_count, "flat tensor values")
}

fn bin_write_fp16_values<W: Write>(writer: &mut W, values: &[half::f16]) -> Result<()> {
    if values.iter().any(|value| !value.is_finite()) {
        bail!("card/note state cannot be represented as finite FP16 values");
    }
    if cfg!(target_endian = "little") {
        bin_write_all(writer, bytemuck::cast_slice(values))
    } else {
        for value in values {
            bin_write_all(writer, &value.to_bits().to_le_bytes())?;
        }
        Ok(())
    }
}

fn bin_read_entity_state<R: Read>(
    reader: &mut R,
    field: &str,
    tensor_read_mode: TensorReadMode,
) -> Result<NativeRnnModuleState> {
    #[cfg(test)]
    ENTITY_STATE_READ_COUNT.with(|count| count.set(count.get() + 1));
    let time_x = bin_read_tensor_vec(
        reader,
        &format!("{field}.time_x_shift_b1c_by_layer"),
        3,
        tensor_read_mode,
    )?;
    let time_recurrent = bin_read_tensor_vec(
        reader,
        &format!("{field}.time_state_b1hkk_by_layer"),
        5,
        tensor_read_mode,
    )?;
    let channel = bin_read_tensor_vec(
        reader,
        &format!("{field}.channel_state_b1c_by_layer"),
        3,
        tensor_read_mode,
    )?;
    native_module_state_from_parts(time_x, time_recurrent, channel, field)
}

fn bin_write_tensor_vec<W: Write>(
    writer: &mut W,
    tensors: &[Tensor],
    expected_rank: usize,
) -> Result<()> {
    bin_write_u64(writer, tensors.len(), "tensor vector")?;
    for tensor in tensors {
        bin_write_tensor(writer, tensor, expected_rank)?;
    }
    Ok(())
}

fn bin_read_tensor_vec<R: Read>(
    reader: &mut R,
    field: &str,
    expected_rank: usize,
    tensor_read_mode: TensorReadMode,
) -> Result<Vec<Tensor>> {
    let len = bin_read_usize(reader, field)?;
    let mut tensors = bin_vec_with_capacity(len, field)?;
    for index in 0..len {
        tensors.push(bin_read_tensor(
            reader,
            &format!("{field}[{index}]"),
            expected_rank,
            tensor_read_mode,
        )?);
    }
    Ok(tensors)
}

fn bin_write_tensor<W: Write>(writer: &mut W, tensor: &Tensor, expected_rank: usize) -> Result<()> {
    let dims = tensor.dims();
    if dims.len() != expected_rank {
        bail!(
            "binary checkpoint tensor expected rank {expected_rank}, got shape {:?}",
            dims
        );
    }
    bin_write_u8(
        writer,
        u8::try_from(dims.len()).map_err(|_| candle_core::Error::msg("tensor rank exceeds u8"))?,
    )?;
    for dim in dims {
        bin_write_u64(writer, *dim, "tensor dimension")?;
    }
    if tensor.dtype() == candle_core::DType::F16 {
        crate::state_precision::with_fp16_tensor_values(tensor, |values| {
            bin_write_u64(writer, values.len(), "tensor values")?;
            bin_write_fp16_values(writer, values)
        })?;
    } else {
        let values = crate::ops::f32_tensor_data(tensor)?;
        let values = values.as_slice()?;
        bin_write_u64(writer, values.len(), "tensor values")?;
        bin_write_f32_values(writer, values)?;
    }
    Ok(())
}

fn bin_read_tensor<R: Read>(
    reader: &mut R,
    field: &str,
    expected_rank: usize,
    tensor_read_mode: TensorReadMode,
) -> Result<Tensor> {
    let rank = usize::from(bin_read_u8(reader, field)?);
    if rank != expected_rank {
        bail!("{field} expected rank {expected_rank}, got {rank}");
    }
    let mut dims = Vec::with_capacity(rank);
    for index in 0..rank {
        dims.push(bin_read_usize(
            reader,
            format_args!("{field}.shape[{index}]"),
        )?);
    }
    let expected_values = dims
        .iter()
        .try_fold(1usize, |acc, dim| acc.checked_mul(*dim))
        .ok_or_else(|| candle_core::Error::msg(format!("{field} element count overflow")))?;
    let value_count = bin_read_usize(reader, format_args!("{field}.values"))?;
    if value_count != expected_values {
        bail!("{field} expected {expected_values} values from shape, got {value_count}");
    }
    if matches!(tensor_read_mode, TensorReadMode::Half) {
        let values = crate::state_precision::read_finite_fp16_values(reader, value_count, field)?;
        return Tensor::from_vec(values, Shape::from_dims(&dims), &Device::Cpu);
    }
    let values = match tensor_read_mode {
        TensorReadMode::Bulk | TensorReadMode::BulkToHalf => {
            bin_read_f32_vec_bulk(reader, value_count, field)?
        }
        TensorReadMode::Half => unreachable!(),
        #[cfg(test)]
        TensorReadMode::Scalar => bin_read_f32_vec_scalar(reader, value_count, field)?,
    };
    // Validate at the tensor boundary, not in the bit-preserving float decoder.
    // Restore stages all loaded tensors before publishing any runtime state.
    if !all_finite_f32(&values) {
        bail!("{field} contains a non-finite FP32 value");
    }
    if matches!(tensor_read_mode, TensorReadMode::BulkToHalf) {
        let values = crate::state_precision::finite_fp16_values(&values)?;
        return Tensor::from_vec(values, Shape::from_dims(&dims), &Device::Cpu);
    }
    Tensor::from_vec(values, Shape::from_dims(&dims), &Device::Cpu)
}

/// Whether every value is finite: no exponent field is all ones. A restore
/// tests every stored float, so whole blocks are folded without an early
/// exit, which the compiler turns into vector code.
fn all_finite_f32(values: &[f32]) -> bool {
    const EXPONENT: u32 = 0x7f80_0000;
    values.chunks(256).all(|block| {
        block.iter().fold(0u32, |bad, value| {
            bad | u32::from(value.to_bits() & EXPONENT == EXPONENT)
        }) == 0
    })
}

fn bin_read_f32_vec_bulk<R: Read>(
    reader: &mut R,
    value_count: usize,
    field: &str,
) -> Result<Vec<f32>> {
    let byte_count = value_count
        .checked_mul(mem::size_of::<f32>())
        .ok_or_else(|| candle_core::Error::msg(format!("{field} byte count overflow")))?;
    if byte_count == 0 {
        return Ok(Vec::new());
    }

    if cfg!(target_endian = "little") {
        let mut values: Vec<f32> = bin_vec_with_capacity(value_count, field)?;
        // Read is a safe trait: an implementation may inspect the destination
        // before writing to it. Initialize the storage before exposing it as
        // bytes, even though read_exact replaces every byte on success.
        // Bound initialization before each read so a hostile declared length
        // cannot touch its entire allocation before a truncated input fails.
        const READ_CHUNK_VALUES: usize = 64 * 1024 / mem::size_of::<f32>();
        while values.len() < value_count {
            let start = values.len();
            let end = start + (value_count - start).min(READ_CHUNK_VALUES);
            values.resize(end, 0.0);
            bin_read_exact(
                reader,
                bytemuck::cast_slice_mut(&mut values[start..]),
                field,
            )?;
        }
        Ok(values)
    } else {
        let bytes = bin_read_exact_vec(reader, byte_count, field)?;
        Ok(bytes
            .chunks_exact(mem::size_of::<f32>())
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect())
    }
}

#[cfg(test)]
fn bin_read_f32_vec_scalar<R: Read>(
    reader: &mut R,
    value_count: usize,
    field: &str,
) -> Result<Vec<f32>> {
    let mut values = bin_vec_with_capacity(value_count, field)?;
    for _ in 0..value_count {
        values.push(bin_read_f32(reader, field)?);
    }
    Ok(values)
}

fn bin_write_id_encodings<W: Write>(
    writer: &mut W,
    values: &crate::id_encoding::IdEncodings,
) -> Result<()> {
    bin_write_u64(writer, ID_SUBMODULES.len(), "id_encodings")?;
    for (submodule, dim) in ID_SUBMODULES {
        bin_write_string(writer, submodule)?;
        let encodings = values
            .get(submodule)
            .ok_or_else(|| candle_core::Error::msg(format!("missing id_encodings[{submodule}]")))?;
        bin_write_u64(writer, encodings.len(), submodule)?;
        for (id, encoding) in encodings {
            if encoding.len() != dim {
                bail!(
                    "id_encodings[{submodule}][{id}] expected length {dim}, got {}",
                    encoding.len()
                );
            }
            bin_write_i64(writer, *id)?;
            bin_write_u64(writer, encoding.len(), submodule)?;
            for value in encoding {
                bin_write_f32(writer, *value)?;
            }
        }
    }
    Ok(())
}

fn bin_read_id_encodings<R: Read>(reader: &mut R) -> Result<crate::id_encoding::IdEncodings> {
    bin_read_id_encodings_selected(reader, None)
}

fn bin_read_id_encodings_selected<R: Read>(
    reader: &mut R,
    scope: Option<&CheckpointScope>,
) -> Result<crate::id_encoding::IdEncodings> {
    let module_count = bin_read_usize(reader, "id_encodings")?;
    let mut out = empty_id_encodings();
    let mut seen_modules = BTreeSet::new();
    for _ in 0..module_count {
        let submodule = bin_read_string(reader, "id_encodings.submodule")?;
        if !seen_modules.insert(submodule.clone()) {
            bail!("id_encodings contains duplicate submodule {submodule:?}");
        }
        let Some((_, dim)) = ID_SUBMODULES
            .iter()
            .copied()
            .find(|(name, _)| *name == submodule)
        else {
            bail!("unsupported id_encodings submodule {submodule:?}");
        };
        let encoding_count = bin_read_usize(reader, &format!("id_encodings[{submodule}]"))?;
        let target = out
            .get_mut(submodule.as_str())
            .expect("id encoding map initialized for every submodule");
        let selected_ids = scope
            .map(|scope| scope.ids_for_submodule(&submodule))
            .transpose()?;
        for index in 0..encoding_count {
            let id = bin_read_i64(reader, &format!("id_encodings[{submodule}][{index}].id"))?;
            let value_count = bin_read_usize(reader, &format!("id_encodings[{submodule}][{id}]"))?;
            if value_count != dim {
                bail!("id_encodings[{submodule}][{id}] expected length {dim}, got {value_count}");
            }
            let selected = selected_ids
                .map(|selected_ids| selected_ids.contains(&id))
                .unwrap_or(true);
            let mut encoding = bin_vec_with_capacity(
                if selected { value_count } else { 0 },
                &format!("id_encodings[{submodule}][{id}]"),
            )?;
            for _ in 0..value_count {
                let value = bin_read_f32(reader, &format!("id_encodings[{submodule}][{id}]"))?;
                if selected {
                    if !value.is_finite() {
                        bail!("id_encodings[{submodule}][{id}] contains a non-finite FP32 value");
                    }
                    encoding.push(value);
                }
            }
            if selected {
                if target.insert(id, encoding).is_some() {
                    bail!("id_encodings[{submodule}] contains duplicate identity {id}");
                }
            }
        }
    }
    Ok(out)
}

fn bin_write_i64_set<W: Write>(writer: &mut W, values: &BTreeSet<i64>) -> Result<()> {
    bin_write_u64(writer, values.len(), "i64 set")?;
    for value in values {
        bin_write_i64(writer, *value)?;
    }
    Ok(())
}

fn bin_read_i64_set<R: Read>(reader: &mut R, field: &str) -> Result<BTreeSet<i64>> {
    bin_read_i64_set_selected(reader, field, None)
}

fn bin_read_i64_set_selected<R: Read>(
    reader: &mut R,
    field: &str,
    selected_ids: Option<&BTreeSet<i64>>,
) -> Result<BTreeSet<i64>> {
    let len = bin_read_usize(reader, field)?;
    let mut values = BTreeSet::new();
    for _ in 0..len {
        let value = bin_read_i64(reader, field)?;
        if selected_ids
            .map(|selected_ids| selected_ids.contains(&value))
            .unwrap_or(true)
        {
            if !values.insert(value) {
                bail!("{field} contains duplicate identity {value}");
            }
        }
    }
    Ok(values)
}

fn bin_write_i64_usize_map<W: Write>(
    writer: &mut W,
    values: &BTreeMap<i64, usize>,
    field: &str,
) -> Result<()> {
    bin_write_u64(writer, values.len(), field)?;
    for (key, value) in values {
        bin_write_i64(writer, *key)?;
        bin_write_u64(writer, *value, field)?;
    }
    Ok(())
}

fn bin_read_i64_usize_map<R: Read>(reader: &mut R, field: &str) -> Result<BTreeMap<i64, usize>> {
    bin_read_i64_usize_map_selected(reader, field, None)
}

fn bin_read_i64_usize_map_selected<R: Read>(
    reader: &mut R,
    field: &str,
    selected_ids: Option<&BTreeSet<i64>>,
) -> Result<BTreeMap<i64, usize>> {
    let len = bin_read_usize(reader, field)?;
    let mut values = BTreeMap::new();
    for _ in 0..len {
        let key = bin_read_i64(reader, field)?;
        let value = bin_read_usize(reader, field)?;
        if selected_ids
            .map(|selected_ids| selected_ids.contains(&key))
            .unwrap_or(true)
        {
            if values.insert(key, value).is_some() {
                bail!("{field} contains duplicate identity {key}");
            }
        }
    }
    Ok(values)
}

fn bin_write_i64_i64_map<W: Write>(writer: &mut W, values: &BTreeMap<i64, i64>) -> Result<()> {
    bin_write_u64(writer, values.len(), "i64 map")?;
    for (key, value) in values {
        bin_write_i64(writer, *key)?;
        bin_write_i64(writer, *value)?;
    }
    Ok(())
}

fn bin_read_i64_i64_map<R: Read>(reader: &mut R, field: &str) -> Result<BTreeMap<i64, i64>> {
    bin_read_i64_i64_map_selected(reader, field, None)
}

fn bin_read_i64_i64_map_selected<R: Read>(
    reader: &mut R,
    field: &str,
    selected_ids: Option<&BTreeSet<i64>>,
) -> Result<BTreeMap<i64, i64>> {
    let len = bin_read_usize(reader, field)?;
    let mut values = BTreeMap::new();
    for _ in 0..len {
        let key = bin_read_i64(reader, field)?;
        let value = bin_read_i64(reader, field)?;
        if selected_ids
            .map(|selected_ids| selected_ids.contains(&key))
            .unwrap_or(true)
        {
            if values.insert(key, value).is_some() {
                bail!("{field} contains duplicate identity {key}");
            }
        }
    }
    Ok(values)
}

fn bin_write_i64_f64_map<W: Write>(writer: &mut W, values: &BTreeMap<i64, f64>) -> Result<()> {
    bin_write_u64(writer, values.len(), "f64 map")?;
    for (key, value) in values {
        bin_write_i64(writer, *key)?;
        bin_write_f64(writer, *value)?;
    }
    Ok(())
}

fn bin_read_i64_f64_map<R: Read>(reader: &mut R, field: &str) -> Result<BTreeMap<i64, f64>> {
    bin_read_i64_f64_map_selected(reader, field, None)
}

fn bin_read_i64_f64_map_selected<R: Read>(
    reader: &mut R,
    field: &str,
    selected_ids: Option<&BTreeSet<i64>>,
) -> Result<BTreeMap<i64, f64>> {
    let len = bin_read_usize(reader, field)?;
    let mut values = BTreeMap::new();
    for _ in 0..len {
        let key = bin_read_i64(reader, field)?;
        let value = bin_read_f64(reader, field)?;
        if selected_ids
            .map(|selected_ids| selected_ids.contains(&key))
            .unwrap_or(true)
        {
            if values.insert(key, value).is_some() {
                bail!("{field} contains duplicate identity {key}");
            }
        }
    }
    Ok(values)
}

fn bin_write_option_f64<W: Write>(writer: &mut W, value: Option<f64>) -> Result<()> {
    match value {
        Some(value) => {
            bin_write_u8(writer, 1)?;
            bin_write_f64(writer, value)
        }
        None => bin_write_u8(writer, 0),
    }
}

fn bin_read_option_f64<R: Read>(reader: &mut R, field: &str) -> Result<Option<f64>> {
    match bin_read_u8(reader, field)? {
        0 => Ok(None),
        1 => bin_read_f64(reader, field).map(Some),
        tag => {
            bail!("{field} option tag must be 0 or 1, got {tag}");
        }
    }
}

fn bin_write_string<W: Write>(writer: &mut W, value: &str) -> Result<()> {
    bin_write_bytes(writer, value.as_bytes(), "string")
}

fn bin_read_string<R: Read>(reader: &mut R, field: &str) -> Result<String> {
    let bytes = bin_read_bytes(reader, field)?;
    String::from_utf8(bytes)
        .map_err(|err| candle_core::Error::msg(format!("{field} is not UTF-8: {err}")))
}

fn bin_write_bytes<W: Write>(writer: &mut W, bytes: &[u8], field: &str) -> Result<()> {
    bin_write_u64(writer, bytes.len(), field)?;
    bin_write_all(writer, bytes)
}

fn bin_read_bytes<R: Read>(reader: &mut R, field: &str) -> Result<Vec<u8>> {
    let len = bin_read_usize(reader, field)?;
    bin_read_exact_vec(reader, len, field)
}

fn bin_vec_with_capacity<T>(len: usize, field: &str) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(|err| {
        candle_core::Error::msg(format!(
            "Rust checkpoint field {field} declares an unsupported length {len}: {err}"
        ))
    })?;
    Ok(values)
}

fn bin_read_exact_vec<R: Read>(reader: &mut R, len: usize, field: &str) -> Result<Vec<u8>> {
    const READ_CHUNK_BYTES: usize = 64 * 1024;

    let mut bytes = Vec::new();
    let mut remaining = len;
    let mut chunk = [0u8; READ_CHUNK_BYTES];
    while remaining != 0 {
        let chunk_len = remaining.min(chunk.len());
        bin_read_exact(reader, &mut chunk[..chunk_len], field)?;
        bytes.try_reserve_exact(chunk_len).map_err(|err| {
            candle_core::Error::msg(format!(
                "Rust checkpoint field {field} declares an unsupported length {len}: {err}"
            ))
        })?;
        bytes.extend_from_slice(&chunk[..chunk_len]);
        remaining -= chunk_len;
    }
    Ok(bytes)
}

fn bin_write_u8<W: Write>(writer: &mut W, value: u8) -> Result<()> {
    bin_write_all(writer, &[value])
}

fn bin_read_u8<R: Read>(reader: &mut R, field: &str) -> Result<u8> {
    let mut bytes = [0u8; 1];
    bin_read_exact(reader, &mut bytes, field)?;
    Ok(bytes[0])
}

fn bin_write_u32<W: Write>(writer: &mut W, value: u32) -> Result<()> {
    bin_write_all(writer, &value.to_le_bytes())
}

fn bin_read_u32<R: Read>(reader: &mut R, field: &str) -> Result<u32> {
    let mut bytes = [0u8; 4];
    bin_read_exact(reader, &mut bytes, field)?;
    Ok(u32::from_le_bytes(bytes))
}

fn bin_write_u64<W: Write>(writer: &mut W, value: usize, field: &str) -> Result<()> {
    let value = u64::try_from(value)
        .map_err(|_| candle_core::Error::msg(format!("{field} length exceeds u64")))?;
    bin_write_all(writer, &value.to_le_bytes())
}

fn bin_read_usize<R: Read>(reader: &mut R, field: impl Display + Copy) -> Result<usize> {
    let mut bytes = [0u8; 8];
    bin_read_exact(reader, &mut bytes, field)?;
    let value = u64::from_le_bytes(bytes);
    usize::try_from(value)
        .map_err(|_| candle_core::Error::msg(format!("{field} length exceeds usize")))
}

fn bin_write_i64<W: Write>(writer: &mut W, value: i64) -> Result<()> {
    bin_write_all(writer, &value.to_le_bytes())
}

fn bin_read_i64<R: Read>(reader: &mut R, field: &str) -> Result<i64> {
    let mut bytes = [0u8; 8];
    bin_read_exact(reader, &mut bytes, field)?;
    Ok(i64::from_le_bytes(bytes))
}

fn bin_write_f64<W: Write>(writer: &mut W, value: f64) -> Result<()> {
    let bytes = if value.is_nan() {
        0x7ff8_0000_0000_0000u64.to_le_bytes()
    } else {
        value.to_le_bytes()
    };
    bin_write_all(writer, &bytes)
}

fn bin_read_f64<R: Read>(reader: &mut R, field: &str) -> Result<f64> {
    let mut bytes = [0u8; 8];
    bin_read_exact(reader, &mut bytes, field)?;
    Ok(f64::from_le_bytes(bytes))
}

fn bin_write_f32<W: Write>(writer: &mut W, value: f32) -> Result<()> {
    let bytes = if value.is_nan() {
        0x7fc0_0000u32.to_le_bytes()
    } else {
        value.to_le_bytes()
    };
    bin_write_all(writer, &bytes)
}

/// Values the NaN check reads per step (D26).
const NAN_SCAN_CHUNK: usize = 32;

/// Whether any value is NaN. Each chunk's checks are combined without a
/// per-value exit, so the compiler emits a few vector comparisons per chunk.
/// A one-value-at-a-time loop ran at half speed in builds where it happened
/// to straddle a 64-byte code boundary (D26).
fn contains_nan(values: &[f32]) -> bool {
    let mut chunks = values.chunks_exact(NAN_SCAN_CHUNK);
    for chunk in &mut chunks {
        if chunk
            .iter()
            .fold(false, |found, value| found | value.is_nan())
        {
            return true;
        }
    }
    chunks.remainder().iter().any(|value| value.is_nan())
}

/// Preserve the format's NaN canonicalization while writing ordinary tensor
/// payloads in one slice, including when their authoritative state is Candle.
fn bin_write_f32_values<W: Write>(writer: &mut W, values: &[f32]) -> Result<()> {
    if cfg!(target_endian = "little") && !contains_nan(values) {
        bin_write_all(writer, bytemuck::cast_slice(values))
    } else {
        for value in values {
            bin_write_f32(writer, *value)?;
        }
        Ok(())
    }
}

fn bin_read_f32<R: Read>(reader: &mut R, field: &str) -> Result<f32> {
    let mut bytes = [0u8; 4];
    bin_read_exact(reader, &mut bytes, field)?;
    Ok(f32::from_le_bytes(bytes))
}

fn bin_write_all<W: Write>(writer: &mut W, bytes: &[u8]) -> Result<()> {
    writer.write_all(bytes).map_err(|err| {
        candle_core::Error::msg(format!("failed to write Rust binary checkpoint: {err}"))
    })
}

fn bin_read_exact<R: Read>(
    reader: &mut R,
    bytes: &mut [u8],
    field: impl Display + Copy,
) -> Result<()> {
    reader.read_exact(bytes).map_err(|err| {
        candle_core::Error::msg(format!(
            "failed to read Rust binary checkpoint field {field}: {err}"
        ))
    })
}

#[cfg(test)]
mod tests {
    use std::{io::Cursor, path::Path};

    use super::*;
    use crate::model::srs_review_forward;
    use crate::state::{MaybeId, ReviewInput};

    const TEST_MODEL_ID: &str = "RWKV_trained_on_101_4999";
    const TEST_CARD_ID: i64 = 101;
    const TEST_NOTE_ID: i64 = 1001;
    const TEST_DECK_ID: i64 = 201;
    const TEST_PRESET_ID: i64 = 301;
    const LEGACY_TEST_METADATA_JSON: &[u8] = br#"{"format":"checkpoint-bin-test"}"#;

    #[test]
    fn checkpoint_storage_metadata_cannot_relabel_precision_or_container() {
        for (version, precision) in [
            (2, "fp32"),
            (5, "fp16"),
            (7, "fp32"),
            (8, "fp16"),
            (9, "fp32"),
            (10, "fp16"),
        ] {
            let metadata = serde_json::json!({"state_precision": precision, "storage_format": format!("rwkv-p-rust-checkpoint-bin-v{version}")});
            validate_storage_metadata(&serde_json::to_vec(&metadata).unwrap(), version).unwrap();
            let mut changed = metadata.clone();
            changed["storage_format"] = serde_json::json!("rwkv-p-rust-checkpoint-bin-v999");
            assert!(
                validate_storage_metadata(&serde_json::to_vec(&changed).unwrap(), version).is_err()
            );
            let mut changed = metadata;
            changed["state_precision"] =
                serde_json::json!(if precision == "fp16" { "fp32" } else { "fp16" });
            assert!(
                validate_storage_metadata(&serde_json::to_vec(&changed).unwrap(), version).is_err()
            );
        }
    }

    #[test]
    fn removed_v5o_containers_are_refused_by_name() {
        for version in [4u32, 6] {
            let mut bytes = CHECKPOINT_BIN_MAGIC.to_vec();
            bytes.extend_from_slice(&version.to_le_bytes());
            let error =
                restore_runtime_checkpoint_bin(&mut Cursor::new(bytes), &mut empty_runtime(), None)
                    .unwrap_err()
                    .to_string();
            assert!(
                error.contains(&format!("V5o checkpoint (version {version})")),
                "{error}"
            );
            assert!(error.contains(V5O_REMOVED_MESSAGE), "{error}");
        }
    }

    #[test]
    fn buffered_checkpoint_copy_handles_boundaries_short_io_and_interrupts() {
        struct ShortReader<'a> {
            bytes: &'a [u8],
            interrupted: bool,
        }
        impl Read for ShortReader<'_> {
            fn read(&mut self, destination: &mut [u8]) -> std::io::Result<usize> {
                if !self.interrupted {
                    self.interrupted = true;
                    return Err(std::io::ErrorKind::Interrupted.into());
                }
                let len = destination.len().min(3);
                self.bytes.read(&mut destination[..len])
            }
        }
        #[derive(Default)]
        struct ShortWriter(Vec<u8>);
        impl Write for ShortWriter {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                let len = bytes.len().min(2);
                self.0.extend_from_slice(&bytes[..len]);
                Ok(len)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        for length in [
            0,
            1,
            63,
            64,
            65,
            64 * 1024 - 1,
            64 * 1024,
            64 * 1024 + 1,
            128 * 1024 + 3,
        ] {
            let bytes = (0..length + 1).map(|i| i as u8).collect::<Vec<_>>();
            let mut reader = ShortReader {
                bytes: &bytes,
                interrupted: false,
            };
            let mut writer = ShortWriter::default();
            let mut scratch = [0u8; 64];
            let copied = copy_checkpoint_bytes(
                &mut (&mut reader).take(length as u64),
                &mut writer,
                &mut scratch,
            )
            .unwrap();
            assert_eq!(copied, length as u64);
            assert_eq!(writer.0, bytes[..length]);
            assert_eq!(reader.bytes, &bytes[length..]);
        }
        let error =
            copy_checkpoint_bytes(&mut &b"abcd"[..], &mut &mut [0u8; 3][..], &mut [0u8; 64])
                .unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::WriteZero);
        struct FailingReader;
        impl Read for FailingReader {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::ErrorKind::PermissionDenied.into())
            }
        }
        assert_eq!(
            copy_checkpoint_bytes(&mut FailingReader, &mut Vec::new(), &mut [0u8; 64])
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::PermissionDenied
        );
    }

    #[test]
    fn half_conversion_overflow_does_not_publish_full_or_scoped_restore() {
        let valid = runtime_with_recurrent_state();
        let mut target = empty_runtime();
        target.rnn.state_precision = StatePrecision::Fp16;
        restore_runtime_checkpoint_bin(
            &mut Cursor::new(checkpoint_bytes(&valid)),
            &mut target,
            None,
        )
        .unwrap();
        let before = checkpoint_bytes(&target);
        let scope = CheckpointScope {
            card_ids: BTreeSet::from([TEST_CARD_ID]),
            note_ids: BTreeSet::from([TEST_NOTE_ID]),
            deck_ids: BTreeSet::from([TEST_DECK_ID]),
            preset_ids: BTreeSet::from([TEST_PRESET_ID]),
        };
        for card in [true, false] {
            let mut source = runtime_with_recurrent_state();
            if card {
                source
                    .rnn
                    .card_states
                    .insert(TEST_CARD_ID, module_state(3, 65520.0));
            } else {
                source
                    .rnn
                    .note_states
                    .insert(TEST_NOTE_ID, module_state(2, -65520.0));
            }
            for bytes in [checkpoint_bytes(&source), legacy_checkpoint_bytes(&source)] {
                for scope in [None, Some(&scope)] {
                    let error = restore_runtime_checkpoint_bin(
                        &mut Cursor::new(&bytes),
                        &mut target,
                        scope,
                    )
                    .unwrap_err();
                    assert!(error.to_string().contains("finite FP16"), "{error}");
                    assert_eq!(checkpoint_bytes(&target), before);
                }
            }
        }
    }

    #[test]
    fn early_half_tensor_decoding_matches_central_rounding_and_rejects_bad_input() {
        let values = [0.0, -0.0, 1.001, -3.25, 65519.0, f32::from_bits(1)];
        let original =
            Tensor::from_vec(values.to_vec(), (1, 1, values.len()), &Device::Cpu).unwrap();
        let expected = StatePrecision::Fp16.store(&original).unwrap();
        let mut bytes = Vec::new();
        bin_write_tensor(&mut bytes, &original, 3).unwrap();
        for length in 0..bytes.len() {
            assert!(
                bin_read_tensor(&mut &bytes[..length], "card", 3, TensorReadMode::BulkToHalf,)
                    .is_err()
            );
        }
        let actual =
            bin_read_tensor(&mut bytes.as_slice(), "card", 3, TensorReadMode::BulkToHalf).unwrap();
        assert_eq!(actual.dtype(), candle_core::DType::F16);
        assert_eq!(actual.dims(), expected.dims());
        assert_eq!(
            actual
                .flatten_all()
                .unwrap()
                .to_vec1::<half::f16>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .flatten_all()
                .unwrap()
                .to_vec1::<half::f16>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
        );
        for invalid in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            65520.0,
            -65520.0,
        ] {
            let original = Tensor::from_vec(vec![0.0, invalid], (1, 1, 2), &Device::Cpu).unwrap();
            let mut bytes = Vec::new();
            bin_write_tensor(&mut bytes, &original, 3).unwrap();
            assert!(
                bin_read_tensor(&mut bytes.as_slice(), "card", 3, TensorReadMode::BulkToHalf,)
                    .is_err()
            );
        }
    }

    #[test]
    fn lazy_tensor_labels_preserve_exact_errors_and_values() {
        for precision in [StatePrecision::Fp32, StatePrecision::Fp16] {
            let tensor = precision
                .store(
                    &Tensor::from_vec(vec![0.0f32, -0.0, 1.001, -3.25], (1, 1, 4), &Device::Cpu)
                        .unwrap(),
                )
                .unwrap();
            let mut bytes = Vec::new();
            bin_write_tensor(&mut bytes, &tensor, 3).unwrap();
            let mode = if precision == StatePrecision::Fp16 {
                TensorReadMode::Half
            } else {
                TensorReadMode::Bulk
            };
            for length in 0..=bytes.len() {
                let new = bin_read_tensor(&mut &bytes[..length], "cards[7].state[2]", 3, mode);
                match new {
                    Err(error) if length < 33 => {
                        let field = match length {
                            0 => "cards[7].state[2]".to_owned(),
                            1..=24 => format!("cards[7].state[2].shape[{}]", (length - 1) / 8),
                            _ => "cards[7].state[2].values".to_owned(),
                        };
                        let expected = bin_read_exact(&mut &[][..], &mut [0], &field)
                            .unwrap_err()
                            .to_string();
                        assert_eq!(error.to_string(), expected);
                    }
                    Err(_) => assert!(length < bytes.len()),
                    Ok(new) => {
                        assert_eq!(length, bytes.len());
                        assert_eq!(tensor.dtype(), new.dtype());
                        assert_eq!(tensor.dims(), new.dims());
                        assert_eq!(
                            tensor
                                .to_dtype(candle_core::DType::F32)
                                .unwrap()
                                .flatten_all()
                                .unwrap()
                                .to_vec1::<f32>()
                                .unwrap()
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>(),
                            new.to_dtype(candle_core::DType::F32)
                                .unwrap()
                                .flatten_all()
                                .unwrap()
                                .to_vec1::<f32>()
                                .unwrap()
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn omitted_half_conversion_overflow_preserves_existing_destination() {
        let mut source = runtime_with_recurrent_state();
        source
            .rnn
            .card_states
            .insert(TEST_CARD_ID + 1, module_state(3, 70000.0));
        let original = checkpoint_bytes(&source);
        let scope = CheckpointScope {
            card_ids: BTreeSet::from([TEST_CARD_ID]),
            note_ids: BTreeSet::from([TEST_NOTE_ID]),
            deck_ids: BTreeSet::from([TEST_DECK_ID]),
            preset_ids: BTreeSet::from([TEST_PRESET_ID]),
        };
        let mut partial = empty_runtime();
        partial.rnn.state_precision = StatePrecision::Fp16;
        restore_runtime_checkpoint_bin(&mut Cursor::new(&original), &mut partial, Some(&scope))
            .unwrap();
        let before = checkpoint_bytes(&partial);
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let backing = std::env::temp_dir().join(format!(
            "rwkv-half-overflow-{}-{unique}.bin",
            std::process::id()
        ));
        let destination = backing.with_extension("destination.bin");
        std::fs::write(&backing, original).unwrap();
        std::fs::write(&destination, b"previous-good-checkpoint").unwrap();
        let error = write_merged_checkpoint_bin_path(
            &backing,
            &test_metadata_json(&partial),
            &destination,
            test_metadata_json(&partial),
            &partial,
            &scope,
        )
        .unwrap_err();
        assert!(error.to_string().contains("finite FP16"));
        assert_eq!(
            std::fs::read(&destination).unwrap(),
            b"previous-good-checkpoint"
        );
        assert_eq!(checkpoint_bytes(&partial), before);
        std::fs::remove_file(backing).unwrap();
        std::fs::remove_file(destination).unwrap();
    }

    #[test]
    fn half_checkpoint_is_smaller_exact_and_one_way() {
        let source = runtime_with_recurrent_state();
        let full = checkpoint_bytes(&source);
        let mut half = empty_runtime();
        half.rnn.state_precision = StatePrecision::Fp16;
        restore_runtime_checkpoint_bin(&mut Cursor::new(&full), &mut half, None).unwrap();
        let bytes = checkpoint_bytes(&half);
        assert!(bytes.len() < full.len());
        assert_eq!(
            u32::from_le_bytes(
                bytes[CHECKPOINT_BIN_MAGIC.len()..CHECKPOINT_BIN_MAGIC.len() + 4]
                    .try_into()
                    .unwrap()
            ),
            FP16_CHECKPOINT_BIN_VERSION
        );
        let mut restored = empty_runtime();
        restored.rnn.state_precision = StatePrecision::Fp16;
        restore_runtime_checkpoint_bin(&mut Cursor::new(&bytes), &mut restored, None).unwrap();
        assert_eq!(checkpoint_bytes(&restored), bytes);
        assert_eq!(prediction_logits(&restored), prediction_logits(&half));

        let mut fp32 = runtime_with_recurrent_state();
        let before = checkpoint_bytes(&fp32);
        let error =
            restore_runtime_checkpoint_bin(&mut Cursor::new(&bytes), &mut fp32, None).unwrap_err();
        assert!(error.to_string().contains("cannot be converted to FP32"));
        assert_eq!(checkpoint_bytes(&fp32), before);
        for length in [bytes.len() - 1, bytes.len() / 2] {
            assert!(restore_runtime_checkpoint_bin(
                &mut Cursor::new(&bytes[..length]),
                &mut restored,
                None
            )
            .is_err());
            assert_eq!(checkpoint_bytes(&restored), bytes);
        }
    }

    #[test]
    fn half_checkpoint_flat_and_canonical_encodings_match() {
        use super::super::state::FlatStateValues;
        use std::sync::Arc;
        // Cover every finite half payload in a nonzero-offset flat entity,
        // including signed zero and subnormal values.
        let layers = 15;
        let mut values = vec![half::f16::ZERO; layers * FLAT_STATE_LAYER_ELEMENTS];
        values.extend(
            (0..=u16::MAX)
                .map(half::f16::from_bits)
                .filter(|value| value.is_finite()),
        );
        values.resize(2 * layers * FLAT_STATE_LAYER_ELEMENTS, half::f16::ZERO);
        let flat = FlatNativeRnnModuleState::from_storage(
            FlatStateValues::F16(Arc::new(values)),
            1,
            layers,
        )
        .unwrap();
        let canonical = flat.materialize().unwrap();
        let mut a = Vec::new();
        let mut b = Vec::new();
        bin_write_flat_entity_state(&mut a, &flat).unwrap();
        bin_write_entity_state(&mut b, &canonical).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.len(), bin_entity_state_size(&canonical).unwrap());
        assert_eq!(a.len(), bin_flat_entity_state_size(&flat).unwrap());
    }

    #[test]
    fn half_checkpoint_writer_preserves_all_finite_bits_and_views() {
        let values: Vec<_> = (0..=u16::MAX)
            .map(half::f16::from_bits)
            .filter(|value| value.is_finite())
            .collect();
        let tensor = Tensor::new(values.as_slice(), &Device::Cpu)
            .unwrap()
            .reshape((1, 248, 256))
            .unwrap();
        for tensor in [
            tensor.clone(),
            tensor.narrow(1, 17, 30).unwrap(),
            tensor.transpose(1, 2).unwrap(),
        ] {
            // The previous save route widened then re-encoded through the
            // central rounding policy. Direct stored bits must match it.
            let widened = crate::ops::f32_tensor_data(&tensor).unwrap();
            let mut reference = Vec::new();
            bin_write_flat_tensor(
                &mut reference,
                tensor.dims(),
                widened.as_slice().unwrap(),
                true,
            )
            .unwrap();
            let mut direct = Vec::new();
            bin_write_tensor(&mut direct, &tensor, 3).unwrap();
            assert_eq!(direct, reference);
            let decoded = bin_read_tensor(
                &mut Cursor::new(&direct),
                "finite half tensor",
                3,
                TensorReadMode::Half,
            )
            .unwrap();
            let mut roundtrip = Vec::new();
            bin_write_tensor(&mut roundtrip, &decoded, 3).unwrap();
            assert_eq!(roundtrip, direct);
        }
        for invalid in [half::f16::NAN, half::f16::INFINITY, half::f16::NEG_INFINITY] {
            let tensor = Tensor::new(&[invalid], &Device::Cpu)
                .unwrap()
                .reshape((1, 1, 1))
                .unwrap();
            let error = bin_write_tensor(&mut Vec::new(), &tensor, 3).unwrap_err();
            assert!(error.to_string().contains("finite FP16"));
        }
    }

    #[test]
    #[ignore = "manual same-build checkpoint decode benchmark; run with release-development profile"]
    fn benchmark_half_tensor_decode() {
        use std::{hint::black_box, time::Instant};
        const TENSORS: usize = 20_000;
        let bytes: Vec<_> = (0..4096)
            .flat_map(|index| {
                half::f16::from_f32(index as f32 * 0.125 - 256.0)
                    .to_bits()
                    .to_le_bytes()
            })
            .collect();
        for round in 0..7 {
            for direct in if round % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            } {
                let start = Instant::now();
                for _ in 0..TENSORS {
                    let values = if direct {
                        crate::state_precision::read_finite_fp16_values(
                            &mut black_box(bytes.as_slice()),
                            4096,
                            "bench",
                        )
                        .unwrap()
                    } else {
                        // Reproduce the old bytes -> half-vector path in the
                        // same build; headers and tensor construction match.
                        let bytes =
                            bin_read_exact_vec(&mut black_box(bytes.as_slice()), 4096 * 2, "bench")
                                .unwrap();
                        let values: Vec<_> = bytes
                            .chunks_exact(2)
                            .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                            .collect();
                        assert!(!values.iter().any(|v| !v.is_finite()));
                        values
                    };
                    black_box(Tensor::from_vec(values, (1, 1, 4, 32, 32), &Device::Cpu).unwrap());
                }
                eprintln!("checkpoint_decode model=v1 source=fp16 direct={direct} round={round} tensors={TENSORS} ms={:.3}", start.elapsed().as_secs_f64() * 1000.0);
            }
        }
    }

    #[test]
    fn half_checkpoint_invalid_stored_values_preserve_existing_destination() {
        use super::super::state::FlatStateValues;
        use std::sync::Arc;
        let source = checkpoint_bytes(&runtime_with_recurrent_state());
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let destination = std::env::temp_dir().join(format!(
            "rwkv-half-nonfinite-save-{}-{unique}.bin",
            std::process::id()
        ));
        let sentinel = b"previous-good-checkpoint";
        std::fs::write(&destination, sentinel).unwrap();
        for invalid in [half::f16::NAN, half::f16::INFINITY, half::f16::NEG_INFINITY] {
            for flat in [false, true] {
                let mut runtime = empty_runtime();
                runtime.rnn.state_precision = StatePrecision::Fp16;
                restore_runtime_checkpoint_bin(&mut Cursor::new(&source), &mut runtime, None)
                    .unwrap();
                if flat {
                    let mut values = vec![half::f16::ZERO; 6 * FLAT_STATE_LAYER_ELEMENTS];
                    // Exercise a nonzero entity offset, leaving its neighbor finite.
                    values[6 * FLAT_STATE_LAYER_ELEMENTS - 1] = invalid;
                    runtime.rnn.card_states.remove(&TEST_CARD_ID);
                    runtime.rnn.flat_cpu_state.card_states.insert(
                        TEST_CARD_ID,
                        FlatNativeRnnModuleState::from_storage(
                            FlatStateValues::F16(Arc::new(values)),
                            1,
                            3,
                        )
                        .unwrap(),
                    );
                } else {
                    runtime
                        .rnn
                        .card_states
                        .get_mut(&TEST_CARD_ID)
                        .unwrap()
                        .time_x_shift_b1c_by_layer[0] =
                        Tensor::full(invalid, (1, 1, FLAT_STATE_CHANNELS), &Device::Cpu).unwrap();
                }
                let error = write_checkpoint_bin_path(
                    &destination,
                    test_metadata_json(&runtime),
                    &runtime.deterministic,
                    &runtime.rnn,
                )
                .unwrap_err();
                assert!(error.to_string().contains("non-finite FP16"));
                assert_eq!(std::fs::read(&destination).unwrap(), sentinel);
            }
        }
        std::fs::remove_file(destination).unwrap();
    }

    #[test]
    fn fp16_overflow_on_restore_does_not_publish_partial_state() {
        let mut source = runtime_with_recurrent_state();
        source
            .rnn
            .card_states
            .get_mut(&TEST_CARD_ID)
            .unwrap()
            .time_x_shift_b1c_by_layer[0] =
            Tensor::full(70000.0f32, (1, 1, FLAT_STATE_CHANNELS), &Device::Cpu).unwrap();
        let bytes = checkpoint_bytes(&source);
        let mut target = empty_runtime();
        target.rnn.state_precision = crate::state_precision::StatePrecision::Fp16;
        let before = checkpoint_bytes(&target);
        let error =
            restore_runtime_checkpoint_bin(&mut Cursor::new(bytes), &mut target, None).unwrap_err();
        assert!(error.to_string().contains("finite FP16"));
        assert_eq!(checkpoint_bytes(&target), before);
    }

    #[test]
    fn checkpoint_declared_lengths_fail_without_panicking_or_allocating() {
        assert!(bin_vec_with_capacity::<u8>(usize::MAX, "hostile").is_err());

        let mut empty = Cursor::new(Vec::<u8>::new());
        assert!(bin_read_exact_vec(&mut empty, usize::MAX, "hostile").is_err());

        let mut indexed = Vec::new();
        bin_write_u64(&mut indexed, usize::MAX, "hostile index").unwrap();
        let error = bin_read_indexed_state_map(
            &mut Cursor::new(indexed),
            "hostile index",
            None,
            TensorReadMode::Bulk,
        )
        .unwrap_err();
        assert!(error.to_string().contains("unsupported length"));
    }

    #[test]
    fn checkpoint_feature_maps_reject_duplicate_selected_keys() {
        let selected = BTreeSet::from([TEST_CARD_ID]);
        for scope in [None, Some(&selected)] {
            let mut set = Vec::new();
            bin_write_u64(&mut set, 2, "set").unwrap();
            for _ in 0..2 {
                bin_write_i64(&mut set, TEST_CARD_ID).unwrap();
            }
            assert!(
                bin_read_i64_set_selected(&mut Cursor::new(set), "set", scope)
                    .unwrap_err()
                    .to_string()
                    .contains("duplicate identity")
            );

            // All three map value types occupy eight bytes in the container.
            let mut map = Vec::new();
            bin_write_u64(&mut map, 2, "map").unwrap();
            for _ in 0..2 {
                bin_write_i64(&mut map, TEST_CARD_ID).unwrap();
                bin_write_u64(&mut map, 1, "value").unwrap();
            }
            assert!(bin_read_i64_usize_map_selected(&mut Cursor::new(&map), "map", scope).is_err());
            assert!(bin_read_i64_i64_map_selected(&mut Cursor::new(&map), "map", scope).is_err());
            assert!(bin_read_i64_f64_map_selected(&mut Cursor::new(&map), "map", scope).is_err());

            // The reader has historically accepted unique keys out of order.
            // Duplicate validation must preserve that behavior.
            map[8..16].copy_from_slice(&(TEST_CARD_ID + 1).to_le_bytes());
            assert!(bin_read_i64_usize_map_selected(&mut Cursor::new(&map), "map", scope).is_ok());
            assert!(bin_read_i64_i64_map_selected(&mut Cursor::new(&map), "map", scope).is_ok());
            assert!(bin_read_i64_f64_map_selected(&mut Cursor::new(&map), "map", scope).is_ok());
        }
    }

    #[test]
    fn checkpoint_encodings_reject_duplicate_sections_and_identities() {
        let (submodule, dim) = ID_SUBMODULES[0];
        let mut sections = Vec::new();
        bin_write_u64(&mut sections, 2, "modules").unwrap();
        for _ in 0..2 {
            bin_write_string(&mut sections, submodule).unwrap();
            bin_write_u64(&mut sections, 0, "encodings").unwrap();
        }
        assert!(bin_read_id_encodings(&mut Cursor::new(sections))
            .unwrap_err()
            .to_string()
            .contains("duplicate submodule"));

        let mut identities = Vec::new();
        bin_write_u64(&mut identities, 1, "modules").unwrap();
        bin_write_string(&mut identities, submodule).unwrap();
        bin_write_u64(&mut identities, 2, "encodings").unwrap();
        for _ in 0..2 {
            bin_write_i64(&mut identities, TEST_CARD_ID).unwrap();
            bin_write_u64(&mut identities, dim, "dimension").unwrap();
            for _ in 0..dim {
                bin_write_f32(&mut identities, 0.0).unwrap();
            }
        }
        assert!(bin_read_id_encodings(&mut Cursor::new(identities))
            .unwrap_err()
            .to_string()
            .contains("duplicate identity"));
    }

    #[test]
    fn duplicate_checkpoint_recurrent_identity_does_not_replace_runtime() {
        let mut source = runtime_with_recurrent_state();
        source
            .rnn
            .card_states
            .insert(TEST_CARD_ID + 1, module_state(3, 0.5));
        let mut index = Vec::new();
        bin_write_indexed_state_map_combined(&mut index, &source.rnn.card_states, &BTreeMap::new())
            .unwrap();
        let mut checkpoint = checkpoint_bytes(&source);
        let positions = checkpoint
            .windows(index.len())
            .enumerate()
            .filter_map(|(i, bytes)| (bytes == index).then_some(i))
            .collect::<Vec<_>>();
        assert_eq!(positions.len(), 1);
        // Count, first ID, first byte length, then second ID.
        let offset = positions[0] + 3 * mem::size_of::<u64>();
        checkpoint[offset..offset + 8].copy_from_slice(&TEST_CARD_ID.to_le_bytes());
        let mut target = runtime_with_recurrent_state();
        let before = checkpoint_bytes(&target);
        let error = restore_runtime_checkpoint_bin(&mut Cursor::new(checkpoint), &mut target, None)
            .unwrap_err();
        assert!(error.to_string().contains("duplicate identity"));
        assert_eq!(checkpoint_bytes(&target), before);

        // The legacy unindexed map must also reject repeated identities.
        let mut legacy = Vec::new();
        bin_write_u64(&mut legacy, 2, "states").unwrap();
        for state in source.rnn.card_states.values() {
            bin_write_i64(&mut legacy, TEST_CARD_ID).unwrap();
            bin_write_entity_state(&mut legacy, state).unwrap();
        }
        assert!(bin_read_state_map(
            &mut Cursor::new(legacy),
            "card_states",
            TensorReadMode::Bulk
        )
        .unwrap_err()
        .to_string()
        .contains("duplicate identity"));
    }

    #[test]
    fn checkpoint_write_rejects_malformed_or_partial_identity_before_output() {
        let runtime = empty_runtime();
        let mut partial = test_metadata_value(&runtime);
        partial["model_identity"]
            .as_object_mut()
            .unwrap()
            .remove("output_schema");
        let mut extra = test_metadata_value(&runtime);
        extra["model_identity"]["future_field"] = serde_json::json!(true);
        let mut wrong_type = test_metadata_value(&runtime);
        wrong_type["model_identity"]["artifact_sha256"] = serde_json::json!(123);
        let cases = [
            LEGACY_TEST_METADATA_JSON.to_vec(),
            b"not JSON".to_vec(),
            serde_json::to_vec(&serde_json::json!([])).unwrap(),
            serde_json::to_vec(&serde_json::json!({"model_identity": null})).unwrap(),
            serde_json::to_vec(&partial).unwrap(),
            serde_json::to_vec(&extra).unwrap(),
            serde_json::to_vec(&wrong_type).unwrap(),
        ];

        for metadata in cases {
            let mut output = Vec::new();
            let error = write_runtime_checkpoint_bin(
                &mut output,
                &metadata,
                &runtime.deterministic,
                &runtime.rnn,
            )
            .unwrap_err();
            assert!(output.is_empty(), "invalid metadata wrote checkpoint bytes");
            assert!(
                error.to_string().contains("metadata")
                    || error.to_string().contains("model_identity")
            );
        }
    }

    #[test]
    fn checkpoint_restore_rejects_every_identity_mismatch_before_state_mutation() {
        let source = runtime_with_recurrent_state();
        let mismatch_cases = [
            ("model_version", serde_json::json!("v2o")),
            (
                "model_format",
                serde_json::json!("definitely-mismatched-model-format"),
            ),
            (
                "model_input_schema",
                serde_json::json!("definitely-mismatched-input-schema"),
            ),
            (
                "feature_state_schema",
                serde_json::json!("definitely-mismatched-feature-state-schema"),
            ),
            (
                "output_schema",
                serde_json::json!("definitely-mismatched-output-schema"),
            ),
            (
                "artifact_sha256",
                serde_json::json!("definitely-mismatched-artifact-hash"),
            ),
            (
                "source_checkpoint_sha256",
                serde_json::json!("definitely-mismatched-source-checkpoint-hash"),
            ),
            (
                "source_weights_sha256",
                serde_json::json!("definitely-mismatched-source-weights-hash"),
            ),
        ];

        for (field, replacement) in mismatch_cases {
            let metadata = test_metadata_with_identity_field(&source, field, replacement);
            let checkpoint = raw_checkpoint_bytes(&source, &metadata);
            let mut target = empty_runtime();
            target.deterministic.i = 987_654;
            target
                .rnn
                .card_states
                .insert(TEST_CARD_ID + 99, module_state(3, 9.9));
            let before = checkpoint_bytes(&target);

            ENTITY_STATE_READ_COUNT.with(|count| count.set(0));
            let mut reader = CountingCursor::new(&checkpoint);
            let error = restore_runtime_checkpoint_bin(&mut reader, &mut target, None).unwrap_err();

            assert!(error.to_string().contains(field), "{error}");
            assert_eq!(checkpoint_bytes(&target), before);
            ENTITY_STATE_READ_COUNT.with(|count| assert_eq!(count.get(), 0));
            assert!(reader.bytes_read < checkpoint.len());
        }
    }

    #[test]
    fn checkpoint_restore_rejects_malformed_identity_before_state_mutation() {
        let source = runtime_with_recurrent_state();
        let mut partial = test_metadata_value(&source);
        partial["model_identity"]
            .as_object_mut()
            .unwrap()
            .remove("model_input_schema");
        let malformed_cases = [
            b"{not valid JSON".to_vec(),
            serde_json::to_vec(&serde_json::json!({"model_identity": []})).unwrap(),
            serde_json::to_vec(&partial).unwrap(),
        ];

        for metadata in malformed_cases {
            let checkpoint = raw_checkpoint_bytes(&source, &metadata);
            let mut target = empty_runtime();
            target.deterministic.i = 123_456;
            let before = checkpoint_bytes(&target);
            ENTITY_STATE_READ_COUNT.with(|count| count.set(0));

            restore_runtime_checkpoint_bin(
                &mut Cursor::new(checkpoint.as_slice()),
                &mut target,
                None,
            )
            .unwrap_err();

            assert_eq!(checkpoint_bytes(&target), before);
            ENTITY_STATE_READ_COUNT.with(|count| assert_eq!(count.get(), 0));
        }
    }

    #[test]
    fn low_memory_merge_validates_new_and_backing_identity_before_output() {
        let runtime = runtime_with_recurrent_state();
        let valid_metadata = test_metadata_json(&runtime);
        let valid_backing = checkpoint_bytes(&runtime);
        let scope = CheckpointScope {
            card_ids: [TEST_CARD_ID].into_iter().collect(),
            note_ids: [TEST_NOTE_ID].into_iter().collect(),
            deck_ids: [TEST_DECK_ID].into_iter().collect(),
            preset_ids: [TEST_PRESET_ID].into_iter().collect(),
        };

        let mut output = Cursor::new(Vec::new());
        let error = write_merged_runtime_checkpoint_bin(
            &mut Cursor::new(valid_backing.as_slice()),
            &valid_metadata,
            &mut output,
            LEGACY_TEST_METADATA_JSON,
            &runtime,
            &scope,
        )
        .unwrap_err();
        assert!(error.to_string().contains("new checkpoints must record"));
        assert!(output.into_inner().is_empty());

        let mismatched_metadata = test_metadata_with_identity_field(
            &runtime,
            "artifact_sha256",
            serde_json::json!("definitely-mismatched-artifact-hash"),
        );
        let mismatched_backing = raw_checkpoint_bytes(&runtime, &mismatched_metadata);
        let mut output = Cursor::new(Vec::new());
        ENTITY_STATE_READ_COUNT.with(|count| count.set(0));
        let error = write_merged_runtime_checkpoint_bin(
            &mut Cursor::new(mismatched_backing),
            &valid_metadata,
            &mut output,
            &valid_metadata,
            &runtime,
            &scope,
        )
        .unwrap_err();
        assert!(error.to_string().contains("artifact_sha256"));
        assert!(output.into_inner().is_empty());
        ENTITY_STATE_READ_COUNT.with(|count| assert_eq!(count.get(), 0));
    }

    #[test]
    fn a_merge_over_another_history_is_refused_before_output() {
        let runtime = runtime_with_recurrent_state();
        let metadata = test_metadata_json(&runtime);
        let scope = CheckpointScope {
            card_ids: BTreeSet::from([TEST_CARD_ID]),
            note_ids: BTreeSet::from([TEST_NOTE_ID]),
            deck_ids: BTreeSet::from([TEST_DECK_ID]),
            preset_ids: BTreeSet::from([TEST_PRESET_ID]),
        };
        let merge = |backing_metadata: &serde_json::Value, expected: &serde_json::Value| {
            let backing =
                raw_checkpoint_bytes(&runtime, &serde_json::to_vec(backing_metadata).unwrap());
            let mut output = Cursor::new(Vec::new());
            let result = write_merged_runtime_checkpoint_bin(
                &mut Cursor::new(backing),
                &serde_json::to_vec(expected).unwrap(),
                &mut output,
                &metadata,
                &runtime,
                &scope,
            );
            (result, output.into_inner())
        };
        let loaded = test_metadata_value(&runtime);
        assert!(merge(&loaded, &loaded).0.is_ok());
        for (field, value) in [
            ("processed_review_count", serde_json::json!(1)),
            ("last_review_id", serde_json::json!(7)),
            ("history_fingerprint", serde_json::json!({"digest": "x"})),
            // A field the file no longer records.
            ("history_fingerprint", serde_json::Value::Null),
        ] {
            let mut changed = loaded.clone();
            changed[field] = value;
            for (found, expected) in [(&changed, &loaded), (&loaded, &changed)] {
                let (result, output) = merge(found, expected);
                let error = result.unwrap_err().to_string();
                assert!(error.contains("now holds another state"), "{error}");
                assert!(output.is_empty());
            }
        }
        // Metadata that says nothing about the history (a model path, the
        // time of a save) does not matter; an absent field equals null.
        let mut moved = loaded.clone();
        moved["model_path"] = serde_json::json!("/elsewhere/model.safetensors");
        moved["last_review_id"] = serde_json::Value::Null;
        assert!(merge(&moved, &loaded).0.is_ok());
    }

    #[test]
    fn path_writers_do_not_truncate_destination_on_identity_rejection() {
        let runtime = runtime_with_recurrent_state();
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir();
        let destination = directory.join(format!(
            "rwkv-srs-checkpoint-identity-destination-{}-{unique}.bin",
            std::process::id()
        ));
        let backing = directory.join(format!(
            "rwkv-srs-checkpoint-identity-backing-{}-{unique}.bin",
            std::process::id()
        ));
        let sentinel = b"previous-good-checkpoint";
        std::fs::write(&destination, sentinel).unwrap();

        write_checkpoint_bin_path(
            &destination,
            LEGACY_TEST_METADATA_JSON.to_vec(),
            &runtime.deterministic,
            &runtime.rnn,
        )
        .unwrap_err();
        assert_eq!(std::fs::read(&destination).unwrap(), sentinel);

        let mismatched_metadata =
            test_metadata_with_identity_field(&runtime, "model_version", serde_json::json!("v2o"));
        std::fs::write(
            &backing,
            raw_checkpoint_bytes(&runtime, &mismatched_metadata),
        )
        .unwrap();
        let scope = CheckpointScope {
            card_ids: [TEST_CARD_ID].into_iter().collect(),
            note_ids: [TEST_NOTE_ID].into_iter().collect(),
            deck_ids: [TEST_DECK_ID].into_iter().collect(),
            preset_ids: [TEST_PRESET_ID].into_iter().collect(),
        };
        write_merged_checkpoint_bin_path(
            &backing,
            &test_metadata_json(&runtime),
            &destination,
            test_metadata_json(&runtime),
            &runtime,
            &scope,
        )
        .unwrap_err();
        assert_eq!(std::fs::read(&destination).unwrap(), sentinel);

        std::fs::remove_file(destination).unwrap();
        std::fs::remove_file(backing).unwrap();
    }

    #[test]
    fn checkpoint_writer_canonicalizes_nan_payloads_and_signs() {
        let mut bytes = Vec::new();
        bin_write_f32(&mut bytes, f32::from_bits(0xffc0_1234)).unwrap();
        bin_write_f64(&mut bytes, f64::from_bits(0xfff8_0000_0000_1234)).unwrap();
        assert_eq!(&bytes[..4], &0x7fc0_0000u32.to_le_bytes());
        assert_eq!(&bytes[4..], &0x7ff8_0000_0000_0000u64.to_le_bytes());
    }

    #[test]
    fn checkpoint_bulk_float_writer_preserves_scalar_bytes_and_errors() {
        let values = [
            0.0,
            -0.0,
            1.001,
            f32::MIN,
            f32::MAX,
            f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0xffc0_1234),
            f32::from_bits(0x7fa0_5678),
        ];
        for values in [&values[..0], &values[..8], &values[..]] {
            let mut scalar = Vec::new();
            for value in values {
                bin_write_f32(&mut scalar, *value).unwrap();
            }
            let mut bulk = Vec::new();
            bin_write_f32_values(&mut bulk, values).unwrap();
            assert_eq!(bulk, scalar);
        }
        struct CountingWriter {
            calls: usize,
        }
        impl Write for CountingWriter {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.calls += 1;
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut writer = CountingWriter { calls: 0 };
        bin_write_f32_values(&mut writer, &values[..8]).unwrap();
        assert_eq!(
            writer.calls,
            if cfg!(target_endian = "little") { 1 } else { 8 }
        );
        let error = bin_write_f32_values(&mut &mut [0u8; 3][..], &[1.0]).unwrap_err();
        assert!(error
            .to_string()
            .contains("failed to write Rust binary checkpoint"));
    }

    #[test]
    fn chunked_nan_scan_finds_a_nan_anywhere() {
        for len in [0, 1, 31, 32, 33, 64, 95, 100] {
            let clean: Vec<f32> = (0..len).map(|i| i as f32 - 40.5).collect();
            assert!(!contains_nan(&clean), "len {len}");
            for at in 0..len {
                for nan in [
                    f32::NAN,
                    f32::from_bits(0xffc0_1234),
                    f32::from_bits(0x7f80_0001),
                ] {
                    let mut values = clean.clone();
                    values[at] = nan;
                    assert!(contains_nan(&values), "len {len} at {at}");
                    let mut scalar = Vec::new();
                    for value in &values {
                        bin_write_f32(&mut scalar, *value).unwrap();
                    }
                    let mut bulk = Vec::new();
                    bin_write_f32_values(&mut bulk, &values).unwrap();
                    assert_eq!(bulk, scalar, "len {len} at {at}");
                }
            }
        }
        let specials = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
        ];
        assert!(!contains_nan(&specials.repeat(13)));
    }

    #[test]
    fn expected_checkpoint_size_matches_empty_and_populated_writes() {
        let empty = empty_runtime();
        let empty_metadata = test_metadata_json(&empty);
        assert_eq!(
            expected_checkpoint_bin_size(&empty.rnn, empty_metadata.len(), 0, 0, 0, 0, 0).unwrap(),
            checkpoint_bytes(&empty).len()
        );

        let populated = canonical_runtime_with_reused_and_changed_identities();
        let populated_metadata = test_metadata_json(&populated);
        assert_eq!(populated.deterministic.card_set.len(), 2);
        assert_eq!(populated.rnn.card_states.len(), 2);
        assert_eq!(populated.rnn.note_states.len(), 2);
        assert_eq!(populated.rnn.deck_states.len(), 2);
        assert_eq!(populated.rnn.preset_states.len(), 2);
        assert_eq!(
            expected_checkpoint_bin_size(&populated.rnn, populated_metadata.len(), 2, 2, 2, 2, 0,)
                .unwrap(),
            checkpoint_bytes(&populated).len()
        );
    }

    #[test]
    fn flat_cpu_state_streams_byte_identical_checkpoint_and_restores() {
        let canonical = canonical_runtime_with_reused_and_changed_identities();
        let expected_prediction = prediction_logits(&canonical);
        let expected = checkpoint_bytes(&canonical);

        let mut flat = canonical_runtime_with_reused_and_changed_identities();
        move_runtime_state_to_flat(&mut flat.rnn);
        assert!(flat.rnn.card_states.is_empty());
        assert_eq!(flat.rnn.flat_cpu_state.card_states.len(), 2);
        assert_eq!(checkpoint_bytes(&flat), expected);

        let mut restored = empty_runtime();
        restore_runtime_checkpoint_bin(&mut Cursor::new(expected.as_slice()), &mut restored, None)
            .unwrap();
        assert_eq!(checkpoint_bytes(&restored), expected);
        assert_eq!(prediction_logits(&restored), expected_prediction);
    }

    #[test]
    fn expected_checkpoint_size_rejects_impossible_counts_and_overflow() {
        let runtime = empty_runtime();
        let metadata = test_metadata_json(&runtime);
        let error =
            expected_checkpoint_bin_size(&runtime.rnn, metadata.len(), 0, 1, 0, 0, 0).unwrap_err();
        assert!(error.to_string().contains("when card_count is zero"));

        let error =
            expected_checkpoint_bin_size(&runtime.rnn, metadata.len(), 1, 0, 1, 1, 0).unwrap_err();
        assert!(error.to_string().contains("normalized placeholders"));

        assert!(
            expected_checkpoint_bin_size(&runtime.rnn, metadata.len(), usize::MAX, 1, 1, 1, 0,)
                .is_err()
        );
    }

    #[test]
    fn bulk_f32_reader_matches_scalar_reader_bit_for_bit() {
        let expected = [
            0.0f32,
            -0.0,
            1.25,
            -123.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_0001),
        ];
        let mut bytes = Vec::new();
        for value in expected {
            bytes.extend_from_slice(&value.to_le_bytes());
        }

        let scalar = bin_read_f32_vec_scalar(
            &mut Cursor::new(bytes.as_slice()),
            expected.len(),
            "test_scalar_values",
        )
        .unwrap();
        let bulk = bin_read_f32_vec_bulk(
            &mut Cursor::new(bytes.as_slice()),
            expected.len(),
            "test_bulk_values",
        )
        .unwrap();

        assert_eq!(
            scalar
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            bulk.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn the_block_wise_finiteness_test_agrees_with_the_scalar_one() {
        let finite = [
            0.0,
            -0.0,
            1.5,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::from_bits(0x7f7f_ffff),
            f32::from_bits(0xff7f_ffff),
        ];
        let invalid = [
            f32::NAN,
            -f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7f80_0001),
            f32::from_bits(0xffc0_0000),
        ];
        // Lengths on both sides of the block size, and the invalid value at
        // every place of the first and the last block.
        for len in [0usize, 1, 2, 255, 256, 257, 511, 512, 513, 1000] {
            let values: Vec<f32> = (0..len).map(|i| finite[i % finite.len()]).collect();
            assert!(all_finite_f32(&values), "{len}");
            assert_eq!(
                all_finite_f32(&values),
                values.iter().all(|value| value.is_finite())
            );
            for &bad in &invalid {
                for at in (0..len.min(256)).chain(len.saturating_sub(256)..len) {
                    let mut values = values.clone();
                    values[at] = bad;
                    assert!(!all_finite_f32(&values), "{len} {at} {:#x}", bad.to_bits());
                }
            }
        }
        // Every exponent: only the all-ones exponent is not finite.
        for exponent in 0..=255u32 {
            for rest in [0u32, 1, 0x40_0000, 0x7f_ffff, 0x8000_0000, 0x807f_ffff] {
                let value = f32::from_bits((exponent << 23) | rest);
                assert_eq!(
                    all_finite_f32(&[value]),
                    value.is_finite(),
                    "{:#x}",
                    value.to_bits()
                );
            }
        }
    }

    #[test]
    fn checkpoint_tensor_reader_rejects_nonfinite_but_preserves_finite_bits() {
        for mode in [TensorReadMode::Bulk, TensorReadMode::Scalar] {
            for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut bytes = Vec::new();
                bin_write_flat_tensor(&mut bytes, &[1, 1, 3], &[0.0, 1.0, invalid], false).unwrap();
                let error =
                    bin_read_tensor(&mut Cursor::new(bytes), "test_tensor", 3, mode).unwrap_err();
                assert!(error
                    .to_string()
                    .contains("test_tensor contains a non-finite FP32"));
            }
            let expected = [0.0, -0.0, f32::MAX, f32::MIN, f32::from_bits(1)];
            let mut bytes = Vec::new();
            bin_write_flat_tensor(&mut bytes, &[1, 1, expected.len()], &expected, false).unwrap();
            let actual = bin_read_tensor(&mut Cursor::new(bytes), "test_tensor", 3, mode)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            assert_eq!(
                actual
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn nonfinite_checkpoint_tensors_do_not_publish_partial_state() {
        let mut source = runtime_with_recurrent_state();
        let mut target = runtime_with_recurrent_state();
        let before = checkpoint_bytes(&target);
        let mut half_target = empty_runtime();
        half_target.rnn.state_precision = StatePrecision::Fp16;
        restore_runtime_checkpoint_bin(&mut Cursor::new(&before), &mut half_target, None).unwrap();
        let half_before = checkpoint_bytes(&half_target);
        let scope = CheckpointScope {
            card_ids: BTreeSet::from([TEST_CARD_ID]),
            note_ids: BTreeSet::from([TEST_NOTE_ID]),
            deck_ids: BTreeSet::from([TEST_DECK_ID]),
            preset_ids: BTreeSet::from([TEST_PRESET_ID]),
        };
        for stream in 0..5 {
            for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let state = match stream {
                    0 => source.rnn.card_states.get_mut(&TEST_CARD_ID).unwrap(),
                    1 => source.rnn.deck_states.get_mut(&TEST_DECK_ID).unwrap(),
                    2 => source.rnn.note_states.get_mut(&TEST_NOTE_ID).unwrap(),
                    3 => source.rnn.preset_states.get_mut(&TEST_PRESET_ID).unwrap(),
                    _ => source.rnn.global_state.as_mut().unwrap(),
                };
                // Rotate through all three tensor families, and corrupt the final
                // value to exercise rejection after the valid prefix was read.
                let tensor = match stream % 3 {
                    0 => &mut state.time_x_shift_b1c_by_layer[0],
                    1 => &mut state.time_state_b1hkk_by_layer[0],
                    _ => &mut state.channel_state_b1c_by_layer[0],
                };
                let original = tensor.clone();
                let mut values = vec![0.0; tensor.elem_count()];
                *values.last_mut().unwrap() = invalid;
                *tensor = Tensor::from_vec(values, tensor.shape(), &Device::Cpu).unwrap();
                let indexed = checkpoint_bytes(&source);
                let legacy = legacy_checkpoint_bytes(&source);
                // Restore the source so later cases contain only one bad tensor.
                let state = match stream {
                    0 => source.rnn.card_states.get_mut(&TEST_CARD_ID).unwrap(),
                    1 => source.rnn.deck_states.get_mut(&TEST_DECK_ID).unwrap(),
                    2 => source.rnn.note_states.get_mut(&TEST_NOTE_ID).unwrap(),
                    3 => source.rnn.preset_states.get_mut(&TEST_PRESET_ID).unwrap(),
                    _ => source.rnn.global_state.as_mut().unwrap(),
                };
                match stream % 3 {
                    0 => state.time_x_shift_b1c_by_layer[0] = original,
                    1 => state.time_state_b1hkk_by_layer[0] = original,
                    _ => state.channel_state_b1c_by_layer[0] = original,
                }
                for bytes in [&indexed, &legacy] {
                    for selected in [None, Some(&scope)] {
                        for runtime in [&mut target, &mut half_target] {
                            let error = restore_runtime_checkpoint_bin(
                                &mut Cursor::new(bytes),
                                runtime,
                                selected,
                            )
                            .unwrap_err();
                            assert!(error.to_string().contains("non-finite FP32"), "{error}");
                        }
                        assert_eq!(checkpoint_bytes(&target), before);
                        assert_eq!(checkpoint_bytes(&half_target), half_before);
                    }
                }
            }
        }
    }

    #[test]
    fn checkpoint_rejects_nonfinite_selected_id_encodings() {
        let mut source = canonical_runtime_with_reused_and_changed_identities();
        let mut target = runtime_with_recurrent_state();
        let before = checkpoint_bytes(&target);
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            source
                .deterministic
                .id_encodings
                .get_mut("card_id")
                .unwrap()
                .get_mut(&TEST_CARD_ID)
                .unwrap()[0] = invalid;
            let error = restore_runtime_checkpoint_bin(
                &mut Cursor::new(checkpoint_bytes(&source)),
                &mut target,
                None,
            )
            .unwrap_err();
            assert!(
                error.to_string().contains("id_encodings[card_id]"),
                "{error}"
            );
            assert!(error.to_string().contains("non-finite FP32"), "{error}");
            assert_eq!(checkpoint_bytes(&target), before);
        }
    }

    #[test]
    fn indexed_selective_load_still_skips_unrequested_tensors() {
        let mut source = runtime_with_recurrent_state();
        source
            .rnn
            .card_states
            .insert(TEST_CARD_ID + 1, module_state(3, f32::NAN));
        let bytes = checkpoint_bytes(&source);
        let scope = CheckpointScope {
            card_ids: BTreeSet::from([TEST_CARD_ID]),
            note_ids: BTreeSet::from([TEST_NOTE_ID]),
            deck_ids: BTreeSet::from([TEST_DECK_ID]),
            preset_ids: BTreeSet::from([TEST_PRESET_ID]),
        };
        let mut target = empty_runtime();
        restore_runtime_checkpoint_bin(&mut Cursor::new(&bytes), &mut target, Some(&scope))
            .unwrap();
        assert_eq!(target.rnn.card_states.len(), 1);
        let before = checkpoint_bytes(&target);
        assert!(
            restore_runtime_checkpoint_bin(&mut Cursor::new(&bytes), &mut target, None).is_err()
        );
        assert_eq!(checkpoint_bytes(&target), before);
    }

    #[test]
    fn bulk_f32_reader_supports_readers_that_inspect_the_destination() {
        struct InspectingReader {
            source: Cursor<Vec<u8>>,
            interrupted: bool,
        }

        impl Read for InspectingReader {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                // A Read implementation is allowed to inspect these bytes;
                // passing uninitialized allocation capacity here is unsound.
                assert!(buffer.iter().all(|byte| *byte == 0));
                if !self.interrupted {
                    self.interrupted = true;
                    return Err(std::io::ErrorKind::Interrupted.into());
                }
                // Exercise repeated partial reads, including partial floats.
                let length = buffer.len().min(3);
                self.source.read(&mut buffer[..length])
            }
        }

        let expected = [0.0f32, -0.0, 1.25, -123.5, f32::from_bits(0x7fc0_0001)];
        let mut reader = InspectingReader {
            source: Cursor::new(
                expected
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
            ),
            interrupted: false,
        };
        let actual =
            bin_read_f32_vec_bulk(&mut reader, expected.len(), "inspecting reader").unwrap();
        assert_eq!(
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    #[cfg(target_endian = "little")]
    fn bulk_f32_reader_bounds_work_before_detecting_truncation() {
        struct TruncatedReader;
        impl Read for TruncatedReader {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                assert!(buffer.len() <= 64 * 1024);
                assert!(buffer.iter().all(|byte| *byte == 0));
                Ok(0)
            }
        }
        assert!(bin_read_f32_vec_bulk(&mut TruncatedReader, 100_000, "truncated").is_err());
    }

    #[test]
    fn bulk_checkpoint_restore_matches_scalar_restore_state_and_prediction() {
        let source_runtime = runtime_with_recurrent_state();
        let checkpoint = checkpoint_bytes(&source_runtime);

        let mut scalar_runtime = empty_runtime();
        restore_runtime_checkpoint_bin_with_mode(
            &mut Cursor::new(checkpoint.as_slice()),
            &mut scalar_runtime,
            None,
            TensorReadMode::Scalar,
        )
        .unwrap();

        let mut bulk_runtime = empty_runtime();
        restore_runtime_checkpoint_bin_with_mode(
            &mut Cursor::new(checkpoint.as_slice()),
            &mut bulk_runtime,
            None,
            TensorReadMode::Bulk,
        )
        .unwrap();

        assert_eq!(
            checkpoint_bytes(&bulk_runtime),
            checkpoint_bytes(&scalar_runtime)
        );
        assert_eq!(
            prediction_logits(&bulk_runtime),
            prediction_logits(&scalar_runtime)
        );
    }

    #[test]
    fn selective_checkpoint_restore_keeps_only_requested_entities() {
        let mut source_runtime = runtime_with_recurrent_state();
        source_runtime
            .rnn
            .card_states
            .insert(TEST_CARD_ID + 1, module_state(3, 0.501));
        source_runtime
            .rnn
            .note_states
            .insert(TEST_NOTE_ID + 1, module_state(2, 0.601));
        source_runtime
            .rnn
            .deck_states
            .insert(TEST_DECK_ID + 1, module_state(4, 0.701));
        source_runtime
            .rnn
            .preset_states
            .insert(TEST_PRESET_ID + 1, module_state(3, 0.801));
        source_runtime.deterministic.card_set =
            [TEST_CARD_ID, TEST_CARD_ID + 1].into_iter().collect();
        source_runtime.deterministic.card_count = 2;
        source_runtime.deterministic.last_i.insert(TEST_CARD_ID, 7);
        source_runtime
            .deterministic
            .last_i
            .insert(TEST_CARD_ID + 1, 8);
        let checkpoint = checkpoint_bytes(&source_runtime);

        let scope = CheckpointScope {
            card_ids: [TEST_CARD_ID].into_iter().collect(),
            note_ids: [TEST_NOTE_ID].into_iter().collect(),
            deck_ids: [TEST_DECK_ID].into_iter().collect(),
            preset_ids: [TEST_PRESET_ID].into_iter().collect(),
        };
        let mut selective_runtime = empty_runtime();
        let mut selective_reader = CountingCursor::new(&checkpoint);
        restore_runtime_checkpoint_bin_with_mode(
            &mut selective_reader,
            &mut selective_runtime,
            Some(&scope),
            TensorReadMode::Bulk,
        )
        .unwrap();
        let mut full_runtime = empty_runtime();
        let mut full_reader = CountingCursor::new(&checkpoint);
        restore_runtime_checkpoint_bin_with_mode(
            &mut full_reader,
            &mut full_runtime,
            None,
            TensorReadMode::Bulk,
        )
        .unwrap();

        assert_eq!(
            selective_runtime
                .rnn
                .card_states
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            vec![TEST_CARD_ID]
        );
        assert_eq!(selective_runtime.rnn.note_states.len(), 1);
        assert_eq!(selective_runtime.rnn.deck_states.len(), 1);
        assert_eq!(selective_runtime.rnn.preset_states.len(), 1);
        assert_eq!(selective_runtime.deterministic.card_count, 2);
        assert_eq!(
            selective_runtime.deterministic.card_set,
            [TEST_CARD_ID].into_iter().collect()
        );
        assert_eq!(
            selective_runtime
                .deterministic
                .last_i
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            vec![TEST_CARD_ID]
        );
        assert_eq!(
            prediction_logits(&selective_runtime),
            prediction_logits(&source_runtime)
        );
        assert!(selective_reader.bytes_read < full_reader.bytes_read);
    }

    #[test]
    fn selective_restore_supports_legacy_v1_checkpoint() {
        let mut source_runtime = runtime_with_recurrent_state();
        source_runtime
            .rnn
            .card_states
            .insert(TEST_CARD_ID + 1, module_state(3, 0.501));
        source_runtime.deterministic.card_set =
            [TEST_CARD_ID, TEST_CARD_ID + 1].into_iter().collect();
        source_runtime.deterministic.card_count = 2;
        let checkpoint = legacy_checkpoint_bytes(&source_runtime);
        let scope = CheckpointScope {
            card_ids: [TEST_CARD_ID].into_iter().collect(),
            note_ids: [TEST_NOTE_ID].into_iter().collect(),
            deck_ids: [TEST_DECK_ID].into_iter().collect(),
            preset_ids: [TEST_PRESET_ID].into_iter().collect(),
        };

        let mut restored = empty_runtime();
        restore_runtime_checkpoint_bin_with_mode(
            &mut Cursor::new(checkpoint.as_slice()),
            &mut restored,
            Some(&scope),
            TensorReadMode::Bulk,
        )
        .unwrap();

        assert_eq!(restored.deterministic.card_count, 2);
        assert_eq!(restored.rnn.card_states.len(), 1);
        assert!(restored.rnn.card_states.contains_key(&TEST_CARD_ID));
        assert_eq!(
            prediction_logits(&restored),
            prediction_logits(&source_runtime)
        );

        let mut output = Cursor::new(Vec::new());
        let metadata = test_metadata_json(&restored);
        let error = write_merged_runtime_checkpoint_bin(
            &mut Cursor::new(checkpoint),
            &metadata,
            &mut output,
            &metadata,
            &restored,
            &scope,
        )
        .unwrap_err();
        assert!(error
            .to_string()
            .contains("requires Rust binary checkpoint version"));
    }

    #[test]
    fn scoped_merge_streams_untouched_states_into_full_checkpoint() {
        let mut source_runtime = runtime_with_recurrent_state();
        source_runtime
            .rnn
            .card_states
            .insert(TEST_CARD_ID + 1, module_state(3, 0.901));
        source_runtime.deterministic.card_set =
            [TEST_CARD_ID, TEST_CARD_ID + 1].into_iter().collect();
        source_runtime.deterministic.card_count = 2;
        source_runtime.deterministic.last_i.insert(TEST_CARD_ID, 7);
        source_runtime
            .deterministic
            .last_i
            .insert(TEST_CARD_ID + 1, 8);
        let backing = checkpoint_bytes(&source_runtime);
        let scope = CheckpointScope {
            card_ids: [TEST_CARD_ID].into_iter().collect(),
            note_ids: [TEST_NOTE_ID].into_iter().collect(),
            deck_ids: [TEST_DECK_ID].into_iter().collect(),
            preset_ids: [TEST_PRESET_ID].into_iter().collect(),
        };

        let mut partial = empty_runtime();
        restore_runtime_checkpoint_bin(
            &mut Cursor::new(backing.as_slice()),
            &mut partial,
            Some(&scope),
        )
        .unwrap();
        let updated_card_state = module_state(3, 1.234);
        partial
            .rnn
            .card_states
            .insert(TEST_CARD_ID, updated_card_state.clone());
        partial.deterministic.last_i.insert(TEST_CARD_ID, 99);

        source_runtime
            .rnn
            .card_states
            .insert(TEST_CARD_ID, updated_card_state);
        source_runtime.deterministic.last_i.insert(TEST_CARD_ID, 99);
        let expected = checkpoint_bytes(&source_runtime);

        ENTITY_STATE_READ_COUNT.with(|count| count.set(0));
        let mut merged = Cursor::new(Vec::new());
        let metadata = test_metadata_json(&partial);
        write_merged_runtime_checkpoint_bin(
            &mut Cursor::new(backing.as_slice()),
            &metadata,
            &mut merged,
            &metadata,
            &partial,
            &scope,
        )
        .unwrap();

        assert_eq!(merged.into_inner(), expected);
        ENTITY_STATE_READ_COUNT.with(|count| assert_eq!(count.get(), 0));
        assert_eq!(partial.rnn.card_states.len(), 1);
        assert!(partial.rnn.card_states.contains_key(&TEST_CARD_ID));

        move_runtime_state_to_flat(&mut partial.rnn);
        let mut flat_merged = Cursor::new(Vec::new());
        write_merged_runtime_checkpoint_bin(
            &mut Cursor::new(backing),
            &metadata,
            &mut flat_merged,
            &metadata,
            &partial,
            &scope,
        )
        .unwrap();
        assert_eq!(flat_merged.into_inner(), expected);
        assert!(partial.rnn.card_states.is_empty());
        assert_eq!(partial.rnn.flat_cpu_state.card_states.len(), 1);
    }

    fn runtime_with_recurrent_state() -> NativeRuntime {
        let mut runtime = empty_runtime();
        runtime
            .rnn
            .card_states
            .insert(TEST_CARD_ID, module_state(3, 0.001));
        runtime
            .rnn
            .note_states
            .insert(TEST_NOTE_ID, module_state(2, 0.101));
        runtime
            .rnn
            .deck_states
            .insert(TEST_DECK_ID, module_state(4, 0.201));
        runtime
            .rnn
            .preset_states
            .insert(TEST_PRESET_ID, module_state(3, 0.301));
        runtime.rnn.global_state = Some(module_state(4, 0.401));
        runtime
    }

    fn canonical_runtime_with_reused_and_changed_identities() -> NativeRuntime {
        let mut runtime = empty_runtime();
        let identities = [
            (TEST_CARD_ID, TEST_NOTE_ID, TEST_DECK_ID, TEST_PRESET_ID),
            (
                TEST_CARD_ID + 1,
                TEST_NOTE_ID,
                TEST_DECK_ID + 1,
                TEST_PRESET_ID,
            ),
            (
                TEST_CARD_ID,
                TEST_NOTE_ID + 1,
                TEST_DECK_ID + 1,
                TEST_PRESET_ID + 1,
            ),
        ];
        for (index, (card_id, note_id, deck_id, preset_id)) in identities.into_iter().enumerate() {
            let input = ReviewInput {
                review_id: index as i64 + 1,
                card_id,
                note_id: MaybeId::Present(note_id),
                deck_id: MaybeId::Present(deck_id),
                preset_id: MaybeId::Present(preset_id),
                day_offset: index as f64,
                elapsed_days: 1.0,
                elapsed_seconds: 60.0,
                rating: Some(3),
                duration: Some(5.0),
                state: Some(2.0),
                exact: None,
            };
            let mut features = Vec::new();
            runtime
                .deterministic
                .append_process_feature_pair(&input, &mut features)
                .unwrap();
            runtime
                .rnn
                .card_states
                .insert(card_id, module_state(3, 0.001 + index as f32));
            runtime
                .rnn
                .note_states
                .insert(note_id, module_state(2, 0.101 + index as f32));
            runtime
                .rnn
                .deck_states
                .insert(deck_id, module_state(4, 0.201 + index as f32));
            runtime
                .rnn
                .preset_states
                .insert(preset_id, module_state(3, 0.301 + index as f32));
        }
        runtime.rnn.global_state = Some(module_state(4, 0.401));
        runtime
    }

    fn empty_runtime() -> NativeRuntime {
        NativeRuntime {
            deterministic: FeatureState::with_torch_seed(5489),
            v2o_state: None,
            id_encoding_seed: 5489,
            rnn: NativeRnn::from_checkpoint(model_path()).unwrap(),
            undo_stack: Default::default(),
            undo_limit: 30,
            loaded_scope: None,
            gpu_process_committed_rows: 0,
            gpu_process_output: (Vec::new(), None, None),
            live_session: None,
            pending_live_session: None,
            next_live_session_token: 1,
            pending_mutation: None,
            next_mutation_token: 1,
            last_mutation_finalization: None,
        }
    }

    fn checkpoint_bytes(runtime: &NativeRuntime) -> Vec<u8> {
        let mut bytes = Vec::new();
        let metadata = test_metadata_json(runtime);
        write_runtime_checkpoint_bin(&mut bytes, &metadata, &runtime.deterministic, &runtime.rnn)
            .unwrap();
        bytes
    }

    fn test_metadata_json(runtime: &NativeRuntime) -> Vec<u8> {
        serde_json::to_vec(&test_metadata_value(runtime)).unwrap()
    }

    fn test_metadata_value(runtime: &NativeRuntime) -> serde_json::Value {
        let processed_review_count = 0;
        serde_json::json!({
            "format": "checkpoint-bin-test",
            "state_precision": runtime.rnn.state_precision.name(),
            "storage_format": format!("rwkv-p-rust-checkpoint-bin-v{}", checkpoint_version_for_model(runtime.rnn.model_version(), runtime.rnn.state_precision)),
            "processed_review_count": processed_review_count,
            "history_fingerprint": {
                "processed_review_count": processed_review_count,
            },
            "model_identity": {
                "model_version": runtime.rnn.model_info.identity.model_version.as_str(),
                "model_format": runtime.rnn.model_info.identity.model_format,
                "model_input_schema": runtime.rnn.model_info.identity.model_input_schema,
                "feature_state_schema": runtime.rnn.model_info.identity.feature_state_schema,
                "output_schema": runtime.rnn.model_info.identity.output_schema,
                "artifact_sha256": runtime.rnn.model_info.identity.artifact_sha256,
                "source_checkpoint_sha256": runtime.rnn.model_info.identity.source_checkpoint_sha256,
                "source_weights_sha256": runtime.rnn.model_info.identity.source_weights_sha256,
            },
        })
    }

    fn test_metadata_with_identity_field(
        runtime: &NativeRuntime,
        field: &str,
        value: serde_json::Value,
    ) -> Vec<u8> {
        let mut metadata = test_metadata_value(runtime);
        metadata["model_identity"][field] = value;
        serde_json::to_vec(&metadata).unwrap()
    }

    fn raw_checkpoint_bytes(runtime: &NativeRuntime, metadata: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        bin_write_all(&mut bytes, CHECKPOINT_BIN_MAGIC).unwrap();
        bin_write_u32(&mut bytes, CHECKPOINT_BIN_VERSION).unwrap();
        bin_write_u64(&mut bytes, metadata.len(), "metadata_json").unwrap();
        bin_write_all(&mut bytes, metadata).unwrap();
        write_runtime_state_bin_v2(&mut bytes, &runtime.deterministic, &runtime.rnn).unwrap();
        bytes
    }

    fn move_runtime_state_to_flat(rnn: &mut NativeRnn) {
        fn move_map(
            canonical: &mut BTreeMap<i64, NativeRnnModuleState>,
            flat: &mut BTreeMap<i64, FlatNativeRnnModuleState>,
        ) {
            for (identity, state) in std::mem::take(canonical) {
                flat.insert(identity, flat_state(&state));
            }
        }

        move_map(&mut rnn.card_states, &mut rnn.flat_cpu_state.card_states);
        move_map(&mut rnn.note_states, &mut rnn.flat_cpu_state.note_states);
        move_map(&mut rnn.deck_states, &mut rnn.flat_cpu_state.deck_states);
        move_map(
            &mut rnn.preset_states,
            &mut rnn.flat_cpu_state.preset_states,
        );
        rnn.flat_cpu_state.global_state = rnn.global_state.take().map(|state| flat_state(&state));
    }

    fn flat_state(state: &NativeRnnModuleState) -> FlatNativeRnnModuleState {
        let layers = state.time_x_shift_b1c_by_layer.len();
        let mut values = Vec::with_capacity(layers * FLAT_STATE_LAYER_ELEMENTS);
        for layer in 0..layers {
            values.extend(
                state.time_x_shift_b1c_by_layer[layer]
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap(),
            );
            values.extend(
                state.time_state_b1hkk_by_layer[layer]
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap(),
            );
            values.extend(
                state.channel_state_b1c_by_layer[layer]
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap(),
            );
        }
        FlatNativeRnnModuleState::from_shared_values(values.into(), 0, layers).unwrap()
    }

    fn legacy_checkpoint_bytes(runtime: &NativeRuntime) -> Vec<u8> {
        let mut bytes = Vec::new();
        bin_write_all(&mut bytes, CHECKPOINT_BIN_MAGIC).unwrap();
        bin_write_u32(&mut bytes, LEGACY_CHECKPOINT_BIN_VERSION).unwrap();
        bin_write_u64(&mut bytes, LEGACY_TEST_METADATA_JSON.len(), "metadata_json").unwrap();
        bin_write_all(&mut bytes, LEGACY_TEST_METADATA_JSON).unwrap();
        let state = &runtime.deterministic;
        bin_write_option_f64(&mut bytes, state.first_day_offset).unwrap();
        bin_write_option_f64(&mut bytes, state.prev_day_offset).unwrap();
        bin_write_i64_set(&mut bytes, &state.card_set).unwrap();
        bin_write_i64_usize_map(&mut bytes, &state.last_new_cards, "last_new_cards").unwrap();
        bin_write_i64(&mut bytes, state.i).unwrap();
        bin_write_i64_i64_map(&mut bytes, &state.last_i).unwrap();
        bin_write_f64(&mut bytes, state.today).unwrap();
        bin_write_i64(&mut bytes, state.today_reviews).unwrap();
        bin_write_i64(&mut bytes, state.today_new_cards).unwrap();
        bin_write_i64_f64_map(&mut bytes, &state.card2first_day_offset).unwrap();
        bin_write_i64_f64_map(&mut bytes, &state.card2elapsed_days_cumulative).unwrap();
        bin_write_i64_f64_map(&mut bytes, &state.card2elapsed_seconds_cumulative).unwrap();
        bin_write_id_encodings(&mut bytes, &state.id_encodings).unwrap();
        bin_write_bytes(
            &mut bytes,
            &state.id_rng.to_torch_rng_state_bytes(),
            "torch_rng_state",
        )
        .unwrap();
        legacy_write_state_map(&mut bytes, &runtime.rnn.card_states);
        legacy_write_state_map(&mut bytes, &runtime.rnn.note_states);
        legacy_write_state_map(&mut bytes, &runtime.rnn.deck_states);
        legacy_write_state_map(&mut bytes, &runtime.rnn.preset_states);
        bin_write_optional_state(&mut bytes, runtime.rnn.global_state.as_ref()).unwrap();
        bytes
    }

    fn legacy_write_state_map(writer: &mut Vec<u8>, states: &BTreeMap<i64, NativeRnnModuleState>) {
        bin_write_u64(writer, states.len(), "state map").unwrap();
        for (identity, state) in states {
            bin_write_i64(writer, *identity).unwrap();
            bin_write_entity_state(writer, state).unwrap();
        }
    }

    struct CountingCursor {
        inner: Cursor<Vec<u8>>,
        bytes_read: usize,
    }

    impl CountingCursor {
        fn new(bytes: &[u8]) -> Self {
            Self {
                inner: Cursor::new(bytes.to_vec()),
                bytes_read: 0,
            }
        }
    }

    impl Read for CountingCursor {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            let count = self.inner.read(buffer)?;
            self.bytes_read += count;
            Ok(count)
        }
    }

    impl Seek for CountingCursor {
        fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(position)
        }
    }

    fn prediction_logits(runtime: &NativeRuntime) -> Vec<Vec<f32>> {
        let weights = runtime.rnn.v1_weights();
        let (_, feature_dim) = weights.features2card.input_linear.weight.dims2().unwrap();
        let features = Tensor::from_vec(
            (0..feature_dim)
                .map(|index| ((index % 17) as f32 - 8.0) / 100.0)
                .collect::<Vec<_>>(),
            (1usize, feature_dim),
            &Device::Cpu,
        )
        .unwrap();
        let (time_x_shift, time_state, channel_state) =
            runtime
                .rnn
                .state_inputs(TEST_CARD_ID, TEST_NOTE_ID, TEST_DECK_ID, TEST_PRESET_ID);
        let (_, _, logits, _, _, _) = srs_review_forward(
            weights,
            &features,
            Some(&time_x_shift),
            Some(&time_state),
            Some(&channel_state),
            false,
        )
        .unwrap();
        logits.to_vec2::<f32>().unwrap()
    }

    fn module_state(layer_count: usize, seed: f32) -> NativeRnnModuleState {
        let time_x = (0..layer_count)
            .map(|layer_index| tensor_with_values(&[1, 1, 128], seed, layer_index))
            .collect();
        let time_recurrent = (0..layer_count)
            .map(|layer_index| tensor_with_values(&[1, 1, 4, 32, 32], seed + 0.01, layer_index))
            .collect();
        let channel = (0..layer_count)
            .map(|layer_index| tensor_with_values(&[1, 1, 128], seed + 0.02, layer_index))
            .collect();
        native_module_state_from_parts(time_x, time_recurrent, channel, "test_state").unwrap()
    }

    fn tensor_with_values(shape: &[usize], seed: f32, layer_index: usize) -> Tensor {
        let value_count = shape.iter().product::<usize>();
        Tensor::from_vec(
            (0..value_count)
                .map(|index| seed + layer_index as f32 * 0.001 + index as f32 * 0.000_001)
                .collect::<Vec<_>>(),
            Shape::from_dims(shape),
            &Device::Cpu,
        )
        .unwrap()
    }

    fn model_path() -> std::path::PathBuf {
        repo_root().join(format!("tests/fixtures/models/{TEST_MODEL_ID}.safetensors"))
    }

    fn repo_root() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("crate lives under rust/rwkv-srs-cpu")
            .to_path_buf()
    }
}
