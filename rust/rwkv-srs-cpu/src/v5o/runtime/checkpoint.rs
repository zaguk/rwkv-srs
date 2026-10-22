//! Complete V5o payload inside the shared version-4/6 native container.
//! Deterministic metadata is canonical bounded JSON; large recurrent tensors
//! stream as architecture-fixed little-endian FP32 (or FP16 card/note state),
//! never a full JSON clone. The enclosing version supplies storage precision.

use super::super::{encoding, oracle::DEPTHS};
use super::*;
use crate::state_precision::StatePrecision;
use anyhow::{bail, Context, Result};
use candle_core::{Device, Tensor};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    io::{Read, Write},
};

mod canonical;
mod merge;
mod scope;
#[cfg(test)]
pub(crate) use merge::merge;
pub(crate) use merge::merge_with_precision;
pub(super) use scope::PartialState;

#[cfg(test)]
mod selective_tests;
pub(crate) use scope::Scope;

pub(crate) const MAX_FEATURE_BYTES: usize = 512 * 1024 * 1024;
const FORMAT: &str = "rwkv_srs_v5o_complete_state_v1";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Features<R, T, C> {
    model_sha256: String,
    input_schema: String,
    encoding: encoding::Snapshot,
    retained: R,
    timing: T,
    compact: C,
    history: HistoryState,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope<S> {
    format: String,
    seed: u64,
    state: Option<S>,
}
type OwnedFeatures = Features<RetainedHistoryState, TimingState, CompactState>;

struct BoundedFeatures {
    bytes: Vec<u8>,
    limit: usize,
}
impl Write for BoundedFeatures {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > self.limit.saturating_sub(self.bytes.len()) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "V5o checkpoint feature metadata exceeds its size bound",
            ));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl RuntimeState {
    fn all_checkpoint_slots(&self) -> Result<[BTreeSet<i64>; STREAMS]> {
        self.require_host_neural()?;
        self.retained.validate_checkpoint()?;
        self.timing.validate_checkpoint(&self.retained)?;
        let (count, _, _, _) = self.retained.checkpoint_summary();
        if self.history.count != count {
            bail!("V5o checkpoint history count differs from feature state");
        }
        HistoryState::from_hex(
            count,
            self.history.last_review_id,
            &self.history.hex_digest(),
        )?;
        let slots = self
            .encoding
            .checkpoint_slots(self.retained.checkpoint_cards().map(|row| row.0))?;
        self.learned.compact.validate()?;
        let expected_compact: BTreeSet<_> = self
            .retained
            .checkpoint_cards()
            .filter(|row| row.1 > 1)
            .map(|row| {
                self.encoding
                    .prepare(keys(row.0))
                    .map(|encoded| encoded.row.state_ids[0])
            })
            .collect::<Result<_>>()?;
        if self
            .learned
            .compact
            .cards
            .keys()
            .copied()
            .collect::<BTreeSet<_>>()
            != expected_compact
            || self
                .learned
                .compact
                .users
                .keys()
                .copied()
                .collect::<BTreeSet<_>>()
                != if expected_compact.is_empty() {
                    BTreeSet::new()
                } else {
                    BTreeSet::from([0])
                }
        {
            bail!("V5o checkpoint compact membership differs from eligible answer state");
        }
        if self
            .learned
            .compact
            .pending
            .as_ref()
            .is_some_and(|p| p.user_id != 0 || !slots[0].contains(&p.card_id))
        {
            bail!("V5o checkpoint pending query refers to absent state");
        }
        Ok(slots)
    }

    fn checkpoint_slots(&self) -> Result<[BTreeSet<i64>; STREAMS]> {
        let all = self.all_checkpoint_slots()?;
        self.checkpoint_scope()
            .map_or(Ok(all), |scope| scope.slots(self))
    }

    pub(crate) fn validate_checkpoint(&self) -> Result<()> {
        let slots = self.checkpoint_slots()?;
        for stream in 0..STREAMS {
            if self.learned.neural[stream]
                .keys()
                .copied()
                .collect::<BTreeSet<_>>()
                != slots[stream]
            {
                bail!("V5o checkpoint neural/feature identity membership differs");
            }
            for state in self.learned.neural[stream].values() {
                state.validate(DEPTHS[stream])?;
                for tensor in state
                    .time_shift_by_layer
                    .iter()
                    .chain(&state.wkv_by_layer)
                    .chain(&state.channel_shift_by_layer)
                {
                    let nonfinite = if tensor.dtype() == candle_core::DType::F16 {
                        crate::state_precision::with_fp16_tensor_values(tensor, |values| {
                            Ok(values.iter().any(|value| !value.is_finite()))
                        })?
                    } else {
                        crate::ops::f32_tensor_data(tensor)?
                            .as_slice()?
                            .iter()
                            .any(|value| !value.is_finite())
                    };
                    if nonfinite {
                        bail!("V5o checkpoint recurrent tensor contains a non-finite value");
                    }
                }
            }
        }
        Ok(())
    }
}

/// Validate before the container opens/truncates its destination.
pub(crate) fn prepare(seed: u64, state: Option<&RuntimeState>) -> Result<Vec<u8>> {
    if let Some(state) = state {
        state.validate_checkpoint()?;
    }
    let envelope = Envelope {
        format: FORMAT.into(),
        seed,
        state: state.map(|s| Features {
            model_sha256: s.model_sha256.clone(),
            input_schema: INPUT_SCHEMA.into(),
            encoding: s.encoding.checkpoint_snapshot(),
            retained: &s.retained,
            timing: &s.timing,
            compact: &s.learned.compact,
            history: s.history,
        }),
    };
    let mut output = BoundedFeatures {
        bytes: Vec::new(),
        limit: MAX_FEATURE_BYTES,
    };
    serde_json::to_writer(&mut output, &envelope)?;
    Ok(output.bytes)
}

fn decode_features(model: &V5oOracle, bytes: &[u8]) -> Result<(u64, Option<RuntimeState>)> {
    if bytes.len() > MAX_FEATURE_BYTES {
        bail!("V5o checkpoint feature metadata exceeds its size bound");
    }
    let envelope: Envelope<OwnedFeatures> = serde_json::from_slice(bytes)?;
    // Requiring the encoder's exact representation also rejects duplicate map
    // keys/set entries, unknown ignored data and alternate ambiguous encodings.
    if envelope.format != FORMAT || !canonical::matches(&envelope, bytes)? {
        bail!("V5o checkpoint feature metadata is not canonical or has an unknown format");
    }
    let state = envelope
        .state
        .map(|saved| -> Result<RuntimeState> {
            if saved.model_sha256 != model.weights.artifact_sha256
                || saved.input_schema != INPUT_SCHEMA
            {
                bail!("V5o checkpoint model/schema identity differs");
            }
            let state = RuntimeState {
                model_sha256: saved.model_sha256,
                encoding: EncodingState::from_checkpoint_snapshot(saved.encoding)?,
                retained: saved.retained,
                timing: saved.timing,
                learned: LearnedState {
                    compact: saved.compact,
                    ..LearnedState::default()
                },
                state_precision: Default::default(),
                history: saved.history,
                owner: NEXT_OWNER.fetch_add(1, Ordering::Relaxed),
                epoch: 0,
                head: 0,
                neural_deferred: false,
                partial_checkpoint: None,
            };
            state.checkpoint_slots()?;
            Ok(state)
        })
        .transpose()?;
    Ok((envelope.seed, state))
}

struct HashWriter<'a, W> {
    inner: &'a mut W,
    hash: Sha256,
}
impl<W: Write> Write for HashWriter<'_, W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(bytes)?;
        self.hash.update(&bytes[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}
struct HashReader<'a, R> {
    inner: &'a mut R,
    hash: Sha256,
}
impl<R: Read> Read for HashReader<'_, R> {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(bytes)?;
        self.hash.update(&bytes[..n]);
        Ok(n)
    }
}

fn u64_from(reader: &mut impl Read) -> Result<u64> {
    let mut bytes = [0; 8];
    reader.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}
fn i64_from(reader: &mut impl Read) -> Result<i64> {
    let mut bytes = [0; 8];
    reader.read_exact(&mut bytes)?;
    Ok(i64::from_le_bytes(bytes))
}
fn write_tensor(writer: &mut impl Write, tensor: &Tensor, precision: StatePrecision) -> Result<()> {
    if precision == StatePrecision::Fp16 && tensor.dtype() == candle_core::DType::F16 {
        return crate::state_precision::with_fp16_tensor_values(tensor, |values| {
            write_half_values(writer, values).map_err(candle_core::Error::msg)
        })
        .map_err(Into::into);
    }
    let values = crate::ops::f32_tensor_data(tensor)?;
    let values = values.as_slice()?;
    if precision == StatePrecision::Fp16 {
        let encoded = crate::state_precision::finite_fp16_values(values)?;
        write_half_values(writer, &encoded)?;
    } else if cfg!(target_endian = "little") {
        writer.write_all(bytemuck::cast_slice(values))?;
    } else {
        for value in values {
            writer.write_all(&value.to_le_bytes())?;
        }
    }
    Ok(())
}

fn write_half_values(writer: &mut impl Write, values: &[half::f16]) -> Result<()> {
    if values.iter().any(|value| !value.is_finite()) {
        bail!("card/note state cannot be represented as finite FP16 values");
    }
    if cfg!(target_endian = "little") {
        writer.write_all(bytemuck::cast_slice(values))?;
    } else {
        for value in values {
            writer.write_all(&value.to_bits().to_le_bytes())?;
        }
    }
    Ok(())
}
fn read_values(
    reader: &mut impl Read,
    count: usize,
    precision: StatePrecision,
) -> Result<Vec<f32>> {
    if precision == StatePrecision::Fp32 {
        return read_fp32_values_direct(reader, count);
    }
    read_values_buffered(reader, count, precision)
}

fn read_fp32_values_direct(reader: &mut impl Read, count: usize) -> Result<Vec<f32>> {
    // Only architecture-fixed 128/4096-value tensors reach this decoder.
    if count > 4096 {
        bail!("V5o checkpoint recurrent tensor exceeds its fixed width");
    }
    let mut values = Vec::new();
    values.try_reserve_exact(count)?;
    // Read is a safe trait and can inspect its destination. This bounded final
    // allocation must be initialized before it is exposed as mutable bytes.
    values.resize(count, 0.0f32);
    reader.read_exact(bytemuck::cast_slice_mut(&mut values))?;
    if cfg!(target_endian = "big") {
        for value in &mut values {
            *value = f32::from_bits(u32::from_le(value.to_bits()));
        }
    }
    if values.iter().any(|value| !value.is_finite()) {
        bail!("V5o checkpoint recurrent tensor contains a non-finite value");
    }
    Ok(values)
}

fn read_values_buffered(
    reader: &mut impl Read,
    count: usize,
    precision: StatePrecision,
) -> Result<Vec<f32>> {
    // Architecture-fixed width, never a shape or allocation supplied by input.
    let mut bytes = [0u8; 4096 * 4];
    let width = if precision == StatePrecision::Fp16 {
        2
    } else {
        4
    };
    reader.read_exact(&mut bytes[..count * width])?;
    let values: Vec<_> = bytes[..count * width]
        .chunks_exact(width)
        .map(|b| {
            if width == 2 {
                half::f16::from_bits(u16::from_le_bytes(b.try_into().unwrap())).to_f32()
            } else {
                f32::from_le_bytes(b.try_into().unwrap())
            }
        })
        .collect();
    if values.iter().any(|v| !v.is_finite()) {
        bail!("V5o checkpoint recurrent tensor contains a non-finite value");
    }
    Ok(values)
}

fn read_module(
    reader: &mut impl Read,
    stream: usize,
    source: StatePrecision,
    target: StatePrecision,
) -> Result<ModuleState> {
    let mut time = Vec::with_capacity(DEPTHS[stream]);
    let mut wkv = Vec::with_capacity(DEPTHS[stream]);
    let mut channel = Vec::with_capacity(DEPTHS[stream]);
    for _ in 0..DEPTHS[stream] {
        time.push(read_tensor(reader, 128, &[1, 1, 128], source, target)?);
        wkv.push(read_tensor(
            reader,
            4096,
            &[1, 1, 4, 32, 32],
            source,
            target,
        )?);
        channel.push(read_tensor(reader, 128, &[1, 1, 128], source, target)?);
    }
    Ok(ModuleState::from_parts(time, wkv, channel)?)
}

fn read_tensor(
    reader: &mut impl Read,
    count: usize,
    dims: &[usize],
    source: StatePrecision,
    target: StatePrecision,
) -> Result<Tensor> {
    let shape = candle_core::Shape::from_dims(dims);
    if source == StatePrecision::Fp16 {
        source.require_loadable_into(target)?;
        let values = crate::state_precision::read_finite_fp16_values(
            reader,
            count,
            "V5o checkpoint recurrent tensor",
        )?;
        return Ok(Tensor::from_vec(values, shape, &Device::Cpu)?);
    }
    let values = read_values(reader, count, source)?;
    if target == StatePrecision::Fp16 {
        // Convert one tensor at a time through the shared rounding policy,
        // rather than retaining an entire FP32 module alongside the FP16 one.
        let values = crate::state_precision::finite_fp16_values(&values)?;
        Ok(Tensor::from_vec(values, shape, &Device::Cpu)?)
    } else {
        Ok(Tensor::from_vec(values, shape, &Device::Cpu)?)
    }
}

/// Validate/copy an omitted module using fixed scratch, never Candle tensors.
fn stream_module(
    reader: &mut impl Read,
    stream: usize,
    source: StatePrecision,
    target: StatePrecision,
    mut consume: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    // Preserve the allocation-free copy path for unchanged formats. Conversion
    // needs only one architecture-bounded tensor, never an entity map.
    let mut bytes = [0u8; 4096 * 4];
    let width = if source == StatePrecision::Fp16 { 2 } else { 4 };
    for _ in 0..DEPTHS[stream] {
        for count in [128, 4096, 128] {
            if source == target {
                let bytes = &mut bytes[..count * width];
                reader.read_exact(bytes)?;
                if bytes.chunks_exact(width).any(|b| {
                    if width == 2 {
                        !half::f16::from_bits(u16::from_le_bytes(b.try_into().unwrap())).is_finite()
                    } else {
                        !f32::from_le_bytes(b.try_into().unwrap()).is_finite()
                    }
                }) {
                    bail!("V5o checkpoint recurrent tensor contains a non-finite value");
                }
                consume(bytes)?;
                continue;
            }
            let values = read_values(reader, count, source)?;
            if target == StatePrecision::Fp16 {
                let half = crate::state_precision::finite_fp16_values(&values)?;
                if cfg!(target_endian = "little") {
                    consume(bytemuck::cast_slice(&half))?;
                } else {
                    let bytes: Vec<_> = half
                        .iter()
                        .flat_map(|v| v.to_bits().to_le_bytes())
                        .collect();
                    consume(&bytes)?;
                }
            } else if cfg!(target_endian = "little") {
                consume(bytemuck::cast_slice(&values))?;
            } else {
                let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                consume(&bytes)?;
            }
        }
    }
    Ok(())
}

fn read_features(reader: &mut impl Read, model: &V5oOracle) -> Result<(u64, Option<RuntimeState>)> {
    let length = usize::try_from(u64_from(reader)?)?;
    if length > MAX_FEATURE_BYTES {
        bail!("V5o checkpoint feature metadata exceeds its size bound");
    }
    let mut bytes = Vec::new();
    reader.take(length as u64).read_to_end(&mut bytes)?;
    if bytes.len() != length {
        bail!("truncated V5o checkpoint feature metadata");
    }
    decode_features(model, &bytes)
}

fn finish_read(reader: &mut impl Read, actual: [u8; 32]) -> Result<()> {
    let mut expected = [0; 32];
    reader.read_exact(&mut expected)?;
    if actual != expected {
        bail!("V5o checkpoint payload checksum differs");
    }
    let mut trailing = [0];
    if reader.read(&mut trailing)? != 0 {
        bail!("V5o checkpoint contains trailing bytes");
    }
    Ok(())
}

#[cfg(any(test, feature = "v5o-qualification"))]
pub(crate) fn write<W: Write>(
    writer: &mut W,
    features: &[u8],
    state: Option<&RuntimeState>,
) -> Result<()> {
    let precision = state.map_or(StatePrecision::Fp32, |s| s.state_precision);
    write_with_precision(writer, features, state, precision)
}

pub(crate) fn write_with_precision<W: Write>(
    writer: &mut W,
    features: &[u8],
    state: Option<&RuntimeState>,
    precision: StatePrecision,
) -> Result<()> {
    if let Some(state) = state {
        state.require_host_neural()?;
        if state.state_precision != precision {
            bail!("V5o checkpoint precision differs from its runtime");
        }
    }
    let mut hashed = HashWriter {
        inner: writer,
        hash: Sha256::new(),
    };
    hashed.write_all(&(features.len() as u64).to_le_bytes())?;
    hashed.write_all(features)?;
    for stream in 0..STREAMS {
        let storage = if precision.half_stream(stream) {
            StatePrecision::Fp16
        } else {
            StatePrecision::Fp32
        };
        let map = state.map(|s| &s.learned.neural[stream]);
        hashed.write_all(&(map.map_or(0, |m| m.len()) as u64).to_le_bytes())?;
        if let Some(map) = map {
            for (id, state) in map {
                hashed.write_all(&id.to_le_bytes())?;
                for layer in 0..DEPTHS[stream] {
                    write_tensor(&mut hashed, &state.time_shift_by_layer[layer], storage)?;
                    write_tensor(&mut hashed, &state.wkv_by_layer[layer], storage)?;
                    write_tensor(&mut hashed, &state.channel_shift_by_layer[layer], storage)?;
                }
            }
        }
    }
    let digest = hashed.hash.finalize();
    writer.write_all(&digest)?;
    Ok(())
}

#[cfg(any(test, feature = "v5o-qualification"))]
pub(crate) fn read<R: Read>(
    reader: &mut R,
    model: &V5oOracle,
) -> Result<(u64, Option<RuntimeState>)> {
    read_scoped(reader, model, None, None)
}

#[cfg(any(test, feature = "v5o-qualification"))]
pub(crate) fn read_scoped<R: Read>(
    reader: &mut R,
    model: &V5oOracle,
    stored_scope: Option<&Scope>,
    requested_scope: Option<&Scope>,
) -> Result<(u64, Option<RuntimeState>)> {
    read_scoped_with_precision(
        reader,
        model,
        stored_scope,
        requested_scope,
        StatePrecision::Fp32,
        StatePrecision::Fp32,
    )
}

pub(crate) fn read_scoped_with_precision<R: Read>(
    reader: &mut R,
    model: &V5oOracle,
    stored_scope: Option<&Scope>,
    requested_scope: Option<&Scope>,
    source_precision: StatePrecision,
    target_precision: StatePrecision,
) -> Result<(u64, Option<RuntimeState>)> {
    source_precision.require_loadable_into(target_precision)?;
    if let Some(stored) = stored_scope {
        stored.validate()?;
        if requested_scope.is_some_and(|scope| !scope.is_subset_of(stored)) {
            bail!("V5o requested checkpoint scope exceeds the saved scope");
        }
    }
    let selected_scope = requested_scope.or(stored_scope);
    if let Some(scope) = selected_scope {
        scope.validate()?;
    }
    let mut hashed = HashReader {
        inner: reader,
        hash: Sha256::new(),
    };
    let (seed, mut state) = read_features(&mut hashed, model)?;
    let slots = state
        .as_ref()
        .map(|s| stored_scope.map_or_else(|| s.all_checkpoint_slots(), |scope| scope.slots(s)))
        .transpose()?
        .unwrap_or_else(|| std::array::from_fn(|_| BTreeSet::new()));
    let selected = state
        .as_ref()
        .and_then(|s| selected_scope.map(|scope| scope.slots(s)))
        .transpose()?;
    let mut omitted = scope::omitted_hasher();
    for stream in 0..STREAMS {
        let source = if source_precision.half_stream(stream) {
            StatePrecision::Fp16
        } else {
            StatePrecision::Fp32
        };
        let target = if target_precision.half_stream(stream) {
            StatePrecision::Fp16
        } else {
            StatePrecision::Fp32
        };
        let count = u64_from(&mut hashed)?;
        if count != slots[stream].len() as u64 {
            bail!("V5o checkpoint recurrent count differs from feature identities");
        }
        for expected_id in &slots[stream] {
            if i64_from(&mut hashed)? != *expected_id {
                bail!("V5o checkpoint recurrent keys are duplicate, reordered or absent");
            }
            if selected
                .as_ref()
                .is_some_and(|s| !s[stream].contains(expected_id))
            {
                omitted.update([stream as u8]);
                omitted.update(expected_id.to_le_bytes());
                stream_module(&mut hashed, stream, source, target, |bytes| {
                    omitted.update(bytes);
                    Ok(())
                })?;
                continue;
            }
            let module = read_module(&mut hashed, stream, source, target)?;
            state
                .as_mut()
                .context("V5o recurrent state without features")?
                .learned
                .neural[stream]
                .insert(*expected_id, module);
        }
    }
    let digest: [u8; 32] = hashed.hash.finalize().into();
    finish_read(reader, digest)?;
    if let Some(state) = state.as_mut() {
        state.state_precision = target_precision;
    }
    if let (Some(state), Some(scope)) = (state.as_mut(), selected_scope) {
        state.partial_checkpoint = Some(PartialState {
            scope: scope.clone(),
            omitted_digest: stored_scope.is_none().then(|| omitted.finalize().into()),
        });
    }
    Ok((seed, state))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    // Keep the old decode-then-convert path only as a differential-test and
    // same-build benchmark control, never as a runtime option.
    fn legacy_read_module(
        reader: &mut impl Read,
        stream: usize,
        source: StatePrecision,
        target: StatePrecision,
    ) -> Result<ModuleState> {
        let mut time = Vec::with_capacity(DEPTHS[stream]);
        let mut wkv = Vec::with_capacity(DEPTHS[stream]);
        let mut channel = Vec::with_capacity(DEPTHS[stream]);
        for _ in 0..DEPTHS[stream] {
            time.push(Tensor::from_vec(
                read_values_buffered(reader, 128, source)?,
                (1, 1, 128),
                &Device::Cpu,
            )?);
            wkv.push(Tensor::from_vec(
                read_values_buffered(reader, 4096, source)?,
                (1, 1, 4, 32, 32),
                &Device::Cpu,
            )?);
            channel.push(Tensor::from_vec(
                read_values_buffered(reader, 128, source)?,
                (1, 1, 128),
                &Device::Cpu,
            )?);
        }
        Ok(ModuleState::from_parts(time, wkv, channel)?.stored(target)?)
    }

    fn fabricated_module_bytes(stream: usize, precision: StatePrecision) -> Vec<u8> {
        (0..DEPTHS[stream] * 4352)
            .flat_map(|i| {
                let value = (i as f32 * 0.0125).sin() * 123.456;
                if precision == StatePrecision::Fp16 {
                    crate::state_precision::to_fp16(value)
                        .to_bits()
                        .to_le_bytes()
                        .to_vec()
                } else {
                    value.to_le_bytes().to_vec()
                }
            })
            .collect()
    }

    fn module_bytes(module: &ModuleState, precision: StatePrecision) -> Vec<u8> {
        let mut bytes = Vec::new();
        for layer in 0..module.time_shift_by_layer.len() {
            for tensor in [
                &module.time_shift_by_layer[layer],
                &module.wkv_by_layer[layer],
                &module.channel_shift_by_layer[layer],
            ] {
                write_tensor(&mut bytes, tensor, precision).unwrap();
            }
        }
        bytes
    }

    #[test]
    fn direct_checkpoint_modules_match_legacy_precision_routes() {
        for stream in 0..STREAMS {
            for (source, target) in [
                (StatePrecision::Fp16, StatePrecision::Fp16),
                (StatePrecision::Fp32, StatePrecision::Fp16),
                (StatePrecision::Fp32, StatePrecision::Fp32),
            ] {
                let bytes = fabricated_module_bytes(stream, source);
                let direct = read_module(&mut bytes.as_slice(), stream, source, target).unwrap();
                let legacy =
                    legacy_read_module(&mut bytes.as_slice(), stream, source, target).unwrap();
                assert_eq!(module_bytes(&direct, target), module_bytes(&legacy, target));
                for tensor in direct
                    .time_shift_by_layer
                    .iter()
                    .chain(&direct.wkv_by_layer)
                    .chain(&direct.channel_shift_by_layer)
                {
                    assert_eq!(
                        tensor.dtype(),
                        if target == StatePrecision::Fp16 {
                            candle_core::DType::F16
                        } else {
                            candle_core::DType::F32
                        }
                    );
                }
                for length in [1, bytes.len() / 2, bytes.len() - 1] {
                    assert!(read_module(&mut &bytes[..length], stream, source, target).is_err());
                }
            }
        }
        let mut overflow = fabricated_module_bytes(0, StatePrecision::Fp32);
        overflow[..4].copy_from_slice(&70_000.0f32.to_le_bytes());
        assert!(read_module(
            &mut overflow.as_slice(),
            0,
            StatePrecision::Fp32,
            StatePrecision::Fp16
        )
        .is_err());
        assert!(read_module(&mut &[][..], 0, StatePrecision::Fp16, StatePrecision::Fp32).is_err());
    }

    #[test]
    fn direct_fp32_decode_preserves_finite_bits_and_rejects_nonfinite_values() {
        let mut bits = vec![
            0,
            0x8000_0000,
            1,
            0x8000_0001,
            0x007f_ffff,
            0x0080_0000,
            0x7f7f_ffff,
            0xff7f_ffff,
        ];
        let mut random = 0x1234_5678u32;
        for _ in 0..8192 {
            random = random.wrapping_mul(1664525).wrapping_add(1013904223);
            if f32::from_bits(random).is_finite() {
                bits.push(random);
            }
        }
        for chunk in bits.chunks(4096) {
            let bytes: Vec<_> = chunk.iter().flat_map(|value| value.to_le_bytes()).collect();
            let direct = read_fp32_values_direct(&mut bytes.as_slice(), chunk.len()).unwrap();
            let buffered =
                read_values_buffered(&mut bytes.as_slice(), chunk.len(), StatePrecision::Fp32)
                    .unwrap();
            assert_eq!(
                direct
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                chunk
            );
            assert_eq!(
                direct
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                buffered
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        }
        for value in [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0xff80_0001),
        ] {
            assert!(read_fp32_values_direct(&mut value.to_le_bytes().as_slice(), 1).is_err());
        }
        assert!(read_fp32_values_direct(&mut &[][..], 0).unwrap().is_empty());
        assert!(read_fp32_values_direct(&mut &[][..], 4097).is_err());
        assert!(read_fp32_values_direct(&mut &[0, 0, 0][..], 1).is_err());
    }

    #[test]
    fn direct_fp32_decode_handles_inspecting_short_and_interrupted_reads() {
        struct Partial<'a> {
            bytes: &'a [u8],
            interrupt: bool,
        }
        impl Read for Partial<'_> {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                assert!(buffer.iter().all(|byte| *byte == 0));
                if self.interrupt {
                    self.interrupt = false;
                    return Err(std::io::ErrorKind::Interrupted.into());
                }
                let count = buffer.len().min(self.bytes.len()).min(3);
                buffer[..count].copy_from_slice(&self.bytes[..count]);
                self.bytes = &self.bytes[count..];
                Ok(count)
            }
        }
        let values = [1.001f32, -0.0, f32::MIN_POSITIVE, f32::MAX];
        let bytes: Vec<_> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let actual = read_fp32_values_direct(
            &mut Partial {
                bytes: &bytes,
                interrupt: true,
            },
            4,
        )
        .unwrap();
        assert_eq!(
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    #[ignore = "manual same-build direct FP32 decoder benchmark"]
    fn benchmark_fp32_tensor_decode() {
        use std::{hint::black_box, time::Instant};
        for count in [128, 4096] {
            let bytes: Vec<_> = (0..count)
                .flat_map(|index| (index as f32 * 0.0125).sin().to_le_bytes())
                .collect();
            for hashed in [false, true] {
                for round in 0..9 {
                    for direct in if round % 2 == 0 {
                        [false, true]
                    } else {
                        [true, false]
                    } {
                        let start = Instant::now();
                        for _ in 0..20_000 {
                            let mut source = black_box(bytes.as_slice());
                            let result = if hashed {
                                let mut source = HashReader {
                                    inner: &mut source,
                                    hash: Sha256::new(),
                                };
                                let result = if direct {
                                    read_fp32_values_direct(&mut source, count)
                                } else {
                                    read_values_buffered(&mut source, count, StatePrecision::Fp32)
                                };
                                black_box(source.hash.finalize());
                                result
                            } else if direct {
                                read_fp32_values_direct(&mut source, count)
                            } else {
                                read_values_buffered(&mut source, count, StatePrecision::Fp32)
                            };
                            black_box(result.unwrap());
                        }
                        eprintln!("fp32_decode count={count} hashed={hashed} direct={direct} round={round} ms={:.3}", start.elapsed().as_secs_f64() * 1000.0);
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "manual same-build checkpoint decode benchmark; run with release-development profile"]
    fn benchmark_checkpoint_module_decode() {
        use std::{hint::black_box, time::Instant};
        const MODULES: usize = 5000;
        for source in [StatePrecision::Fp16, StatePrecision::Fp32] {
            let bytes = fabricated_module_bytes(0, source);
            for round in 0..7 {
                for direct in if round % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                } {
                    let start = Instant::now();
                    for _ in 0..MODULES {
                        let module = if direct {
                            read_module(
                                &mut black_box(bytes.as_slice()),
                                0,
                                source,
                                StatePrecision::Fp16,
                            )
                        } else {
                            legacy_read_module(
                                &mut black_box(bytes.as_slice()),
                                0,
                                source,
                                StatePrecision::Fp16,
                            )
                        }
                        .unwrap();
                        black_box(module);
                    }
                    eprintln!("checkpoint_decode source={} target=fp16 direct={direct} round={round} modules={MODULES} ms={:.3}", source.name(), start.elapsed().as_secs_f64() * 1000.0);
                }
            }
        }
    }

    #[test]
    fn half_payload_roundtrip_checksum_and_precision_are_preserved() {
        let (model, full) = fixture();
        let original = payload(12345, Some(&full));
        let (_, half) = read_scoped_with_precision(
            &mut Cursor::new(&original),
            &model,
            None,
            None,
            StatePrecision::Fp32,
            StatePrecision::Fp16,
        )
        .unwrap();
        let bytes = payload(12345, half.as_ref());
        assert_eq!(original.len() - bytes.len(), (3 * 3 + 2 * 2) * 4352 * 2);
        let (_, restored) = read_scoped_with_precision(
            &mut Cursor::new(&bytes),
            &model,
            None,
            None,
            StatePrecision::Fp16,
            StatePrecision::Fp16,
        )
        .unwrap();
        assert_eq!(payload(12345, restored.as_ref()), bytes);
        assert!(read_scoped_with_precision(
            &mut Cursor::new(&bytes),
            &model,
            None,
            None,
            StatePrecision::Fp16,
            StatePrecision::Fp32
        )
        .is_err());

        let features_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        for bits in [0x7c00u16, 0xfc00, 0x7e00] {
            let mut corrupted = bytes.clone();
            let first_tensor = 8 + features_len + 8 + 8;
            corrupted[first_tensor..first_tensor + 2].copy_from_slice(&bits.to_le_bytes());
            let end = corrupted.len() - 32;
            let digest = Sha256::digest(&corrupted[..end]);
            corrupted[end..].copy_from_slice(&digest);
            assert!(read_scoped_with_precision(
                &mut Cursor::new(corrupted),
                &model,
                None,
                None,
                StatePrecision::Fp16,
                StatePrecision::Fp16
            )
            .err()
            .unwrap()
            .to_string()
            .contains("non-finite"));
        }
        let mut bad_checksum = bytes;
        *bad_checksum.last_mut().unwrap() ^= 1;
        assert!(read_scoped_with_precision(
            &mut Cursor::new(bad_checksum),
            &model,
            None,
            None,
            StatePrecision::Fp16,
            StatePrecision::Fp16
        )
        .err()
        .unwrap()
        .to_string()
        .contains("checksum"));
    }

    #[test]
    fn feature_serialization_stops_at_its_allocation_bound() {
        let mut output = BoundedFeatures {
            bytes: Vec::new(),
            limit: 8,
        };
        output.write_all(b"12345678").unwrap();
        assert!(output.write_all(b"9").is_err());
        assert_eq!(output.bytes, b"12345678");
    }

    #[test]
    #[ignore = "manual canonical feature comparison benchmark with local metadata"]
    fn benchmark_canonical_feature_comparison() {
        use std::{hint::black_box, time::Instant};
        let path = std::env::var("RWKV_SRS_CHECKPOINT_FEATURE_BENCH").unwrap();
        let bytes = std::fs::read(path).unwrap();
        let features: Envelope<OwnedFeatures> = serde_json::from_slice(&bytes).unwrap();
        let original = serde_json::to_vec(&features).unwrap();
        assert_eq!(original, bytes);
        eprintln!(
            "canonical_scratch input_bytes={} vector_capacity={} bounded_capacity={}",
            bytes.len(),
            original.capacity(),
            bytes.len().min(64 * 1024)
        );
        drop(original);
        for round in 0..9 {
            for streaming in if round % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            } {
                let start = Instant::now();
                for _ in 0..20 {
                    let same = if streaming {
                        canonical::matches(black_box(&features), black_box(&bytes)).unwrap()
                    } else {
                        let serialized = serde_json::to_vec(black_box(&features)).unwrap();
                        black_box(serialized.as_slice()) == black_box(bytes.as_slice())
                    };
                    assert!(black_box(same));
                }
                eprintln!(
                    "canonical_compare streaming={streaming} round={round} iterations=20 ms={:.3}",
                    start.elapsed().as_secs_f64() * 1000.0
                );
            }
        }
    }

    pub(super) fn fixture() -> (V5oOracle, RuntimeState) {
        let model = V5oOracle {
            weights: crate::v5o::weights::fabricated_weights(),
        };
        let mut state = RuntimeState::causal(&model, 12345, 0).unwrap();
        for (card_id, start, first, rating) in [
            (1, 5000, true, 3),
            (2, 7000, false, 1),
            (1, 20000, false, 2),
            (3, 22000, true, 4),
        ] {
            let metadata = CardMetadata {
                card_id,
                note_id: (card_id != 3).then_some(10),
                deck_id: Some(20),
                preset_id: Some(30),
                card_creation_ms: Some(1000 + card_id),
            };
            let answer = Answer {
                review_id: start + 1000,
                card_id,
                start_ms: start,
                finish_ms: start + 1000,
                duration_ms: 1000,
                source_ordinal: start,
                rating,
                is_original_first_review: first,
                scheduler_state: None,
            };
            let stage = state.prepare_answer_for(&model, metadata, answer).unwrap();
            state.publish(stage).unwrap();
        }
        (model, state)
    }

    pub(super) fn payload(seed: u64, state: Option<&RuntimeState>) -> Vec<u8> {
        let features = prepare(seed, state).unwrap();
        let mut result = Vec::new();
        write(&mut result, &features, state).unwrap();
        result
    }

    #[test]
    fn complete_binary_roundtrip_and_pending_compact_state_are_exact() {
        let (model, mut state) = fixture();
        for pending in [false, true] {
            if pending {
                state
                    .learned
                    .compact
                    .begin_query(super::super::super::compact::PendingPrediction {
                        card_id: 0,
                        user_id: 0,
                        event_id: 77,
                        probability: 0.71,
                        label: Some(true),
                    })
                    .unwrap();
            }
            let bytes = payload(12345, Some(&state));
            let (seed, restored) = read(&mut Cursor::new(&bytes), &model).unwrap();
            let restored = restored.unwrap();
            assert_eq!(seed, 12345);
            assert_eq!(
                restored.diagnostic_snapshot().unwrap(),
                state.diagnostic_snapshot().unwrap()
            );
            assert_eq!(payload(seed, Some(&restored)), bytes);
        }
        let bytes = payload(u64::MAX, None);
        let (seed, restored) = read(&mut Cursor::new(&bytes), &model).unwrap();
        assert!(restored.is_none());
        assert_eq!(seed, u64::MAX);
    }

    #[test]
    fn malformed_lengths_tensors_checksum_and_trailing_bytes_are_rejected() {
        let (model, state) = fixture();
        let bytes = payload(1, Some(&state));
        let features_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        for length in [0, 7, 8, features_len, bytes.len() - 33, bytes.len() - 1] {
            assert!(read(&mut Cursor::new(&bytes[..length]), &model).is_err());
        }
        let mut long = (MAX_FEATURE_BYTES as u64 + 1).to_le_bytes().to_vec();
        long.extend_from_slice(&bytes[8..]);
        assert!(read(&mut Cursor::new(long), &model)
            .err()
            .unwrap()
            .to_string()
            .contains("size bound"));
        let mut count = bytes.clone();
        count[8 + features_len..16 + features_len].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(read(&mut Cursor::new(count), &model).is_err());
        let mut nan = bytes.clone();
        nan[24 + features_len..28 + features_len].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(read(&mut Cursor::new(nan), &model)
            .err()
            .unwrap()
            .to_string()
            .contains("non-finite"));
        let mut checksum = bytes.clone();
        *checksum.last_mut().unwrap() ^= 1;
        assert!(read(&mut Cursor::new(checksum), &model)
            .err()
            .unwrap()
            .to_string()
            .contains("checksum"));
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(read(&mut Cursor::new(trailing), &model)
            .err()
            .unwrap()
            .to_string()
            .contains("trailing"));
    }

    #[test]
    fn semantic_feature_corruption_fails_before_tensor_loading() {
        let (model, state) = fixture();
        let bytes = prepare(1, Some(&state)).unwrap();
        let original: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        for (pointer, value) in [
            ("/state/retained/globals/n", serde_json::json!(99)),
            (
                "/state/retained/cards/1/note_snapshot/0",
                serde_json::json!(99),
            ),
            (
                "/state/retained/cards/1/previous_rating",
                serde_json::json!(9),
            ),
            (
                "/state/timing/cards/1/new_cards_at_last",
                serde_json::json!(99),
            ),
            ("/state/timing/cards/1/last_finish", serde_json::json!(999)),
            ("/state/timing/globals/new_cards", serde_json::json!(99)),
            (
                "/state/encoding/tables/0/0/entry/slot",
                serde_json::json!(99),
            ),
            ("/state/compact/cards", serde_json::json!({})),
            ("/state/history/count", serde_json::json!(99)),
        ] {
            let mut changed = original.clone();
            *changed.pointer_mut(pointer).unwrap() = value;
            let typed: Envelope<OwnedFeatures> = serde_json::from_value(changed).unwrap();
            assert!(
                decode_features(&model, &serde_json::to_vec(&typed).unwrap()).is_err(),
                "{pointer}"
            );
        }
        let text = String::from_utf8(bytes)
            .unwrap()
            .replace("\"seed\":1,", "\"seed\":1,\"seed\":1,");
        assert!(decode_features(&model, text.as_bytes()).is_err());
    }

    #[test]
    fn half_writer_preserves_finite_payload_bits_and_nonfinite_preflight() {
        let values: Vec<_> = (0..=u16::MAX)
            .map(half::f16::from_bits)
            .filter(|value| value.is_finite())
            .collect();
        let tensor = Tensor::new(values.as_slice(), &Device::Cpu)
            .unwrap()
            .reshape((248, 256))
            .unwrap();
        for tensor in [tensor.clone(), tensor.transpose(0, 1).unwrap()] {
            let widened = crate::ops::f32_tensor_data(&tensor).unwrap();
            let expected = crate::state_precision::finite_fp16_values(widened.as_slice().unwrap())
                .unwrap()
                .iter()
                .flat_map(|value| value.to_bits().to_le_bytes())
                .collect::<Vec<_>>();
            let mut actual = Vec::new();
            write_tensor(&mut actual, &tensor, StatePrecision::Fp16).unwrap();
            assert_eq!(actual, expected);
        }
        let (model, full) = fixture();
        let original = payload(12345, Some(&full));
        let (_, state) = read_scoped_with_precision(
            &mut Cursor::new(&original),
            &model,
            None,
            None,
            StatePrecision::Fp32,
            StatePrecision::Fp16,
        )
        .unwrap();
        let mut state = state.unwrap();
        for invalid in [half::f16::NAN, half::f16::INFINITY, half::f16::NEG_INFINITY] {
            let tensor = Tensor::full(invalid, (1, 1, 128), &Device::Cpu).unwrap();
            let mut actual = Vec::new();
            assert!(write_tensor(&mut actual, &tensor, StatePrecision::Fp16).is_err());
            assert!(actual.is_empty());
            state.learned.neural[0]
                .values_mut()
                .next()
                .unwrap()
                .time_shift_by_layer[0] = tensor;
            // prepare() validates before the outer container opens its
            // destination; retain rejection without FP32 widening.
            let error = prepare(12345, Some(&state)).unwrap_err().to_string();
            assert!(error.contains("non-finite"), "{error}");
        }
    }
}
