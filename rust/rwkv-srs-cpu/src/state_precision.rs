//! Canonical card/note precision for CPU, GPU and durable checkpoints.
//! Arithmetic remains FP32. All lossy storage conversions use the policy here.

use candle_core::{bail, DType, Result, Tensor};

/// Single production rounding policy: IEEE binary16 nearest, ties-to-even.
/// The portable shader implements this policy explicitly (WGSL's built-in
/// pack operation has adapter-dependent rounding). Its exhaustive boundary
/// regression compares against `to_fp16`, not an independent policy choice.
pub(crate) const GPU_STORAGE_SHADER: &str = include_str!("state_precision.wgsl");

#[inline]
pub(crate) fn to_fp16(value: f32) -> half::f16 {
    half::f16::from_f32(value)
}

pub(crate) fn finite_fp16(value: f32) -> Result<half::f16> {
    let rounded = to_fp16(value);
    if !rounded.is_finite() {
        bail!("card/note state cannot be represented as finite FP16 values");
    }
    Ok(rounded)
}

/// Vectorized form of the same nearest/even policy, shared by GPU uploads,
/// canonical CPU storage and checkpoint conversion. The half crate selects
/// hardware SIMD where available; no caller selects its own rounding mode.
pub(crate) fn fp16_values(values: &[f32]) -> Vec<half::f16> {
    use half::slice::HalfFloatSliceExt;
    let mut encoded = vec![half::f16::ZERO; values.len()];
    encoded.convert_from_f32_slice(values);
    encoded
}

/// Append with the same vectorized nearest/even policy, without allocating an
/// intermediate per-entity half vector before copying it into a staging buffer.
pub(crate) fn append_fp16_values(output: &mut Vec<half::f16>, values: &[f32]) {
    use half::slice::HalfFloatSliceExt;
    let start = output.len();
    output.reserve(values.len());
    output.resize(start + values.len(), half::f16::ZERO);
    output[start..].convert_from_f32_slice(values);
}

pub(crate) fn finite_fp16_values(values: &[f32]) -> Result<Vec<half::f16>> {
    let encoded = fp16_values(values);
    if encoded.iter().any(|v| !v.is_finite()) {
        bail!("card/note state cannot be represented as finite FP16 values");
    }
    Ok(encoded)
}

/// Decode stored little-endian halves directly into their final allocation.
/// Every bit pattern is valid storage for `f16`, but non-finite values are not
/// valid checkpoint state. No widening or rounding is needed for this path.
pub(crate) fn read_finite_fp16_values(
    reader: &mut impl std::io::Read,
    count: usize,
    field: &str,
) -> Result<Vec<half::f16>> {
    count
        .checked_mul(std::mem::size_of::<half::f16>())
        .ok_or_else(|| candle_core::Error::msg(format!("{field} FP16 byte count overflow")))?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|error| candle_core::Error::msg(format!("cannot allocate {field}: {error}")))?;
    // Read is a safe trait and may inspect its destination. Initialize only
    // bounded chunks, so a hostile length does not touch the whole allocation
    // before a truncated input fails.
    const CHUNK_VALUES: usize = 64 * 1024 / std::mem::size_of::<half::f16>();
    while values.len() < count {
        let start = values.len();
        values.resize(start + (count - start).min(CHUNK_VALUES), half::f16::ZERO);
        let chunk = &mut values[start..];
        reader
            .read_exact(bytemuck::cast_slice_mut(chunk))
            .map_err(|error| candle_core::Error::msg(format!("cannot read {field}: {error}")))?;
        if cfg!(target_endian = "big") {
            for value in chunk.iter_mut() {
                *value = half::f16::from_bits(u16::from_le(value.to_bits()));
            }
        }
        if chunk.iter().any(|value| !value.is_finite()) {
            bail!("{field} contains a non-finite FP16 value");
        }
    }
    Ok(values)
}

/// Visit already-rounded storage without a lossy conversion or FP32 scratch.
/// CPU contiguous tensors (including narrowed views) borrow their allocation;
/// strided/device tensors retain the same logical order through a typed copy.
pub(crate) fn with_fp16_tensor_values<T>(
    tensor: &Tensor,
    visit: impl FnOnce(&[half::f16]) -> Result<T>,
) -> Result<T> {
    if tensor.dtype() != DType::F16 {
        bail!("expected FP16 tensor storage");
    }
    if let Some((start, end)) = tensor.layout().contiguous_offsets() {
        let (storage, _) = tensor.storage_and_layout();
        if let candle_core::Storage::Cpu(storage) = &*storage {
            return visit(&storage.as_slice::<half::f16>()?[start..end]);
        }
    }
    visit(&tensor.flatten_all()?.to_vec1::<half::f16>()?)
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum StatePrecision {
    #[default]
    Fp32,
    Fp16,
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn half_checkpoint_reader_preserves_every_finite_bit_pattern() -> Result<()> {
        let bits: Vec<_> = (0..=u16::MAX)
            .filter(|bits| half::f16::from_bits(*bits).is_finite())
            .collect();
        let bytes: Vec<_> = bits.iter().flat_map(|bits| bits.to_le_bytes()).collect();
        let actual = read_finite_fp16_values(&mut bytes.as_slice(), bits.len(), "state")?;
        assert_eq!(actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), bits);
        assert!(read_finite_fp16_values(&mut &[][..], 0, "empty")?.is_empty());
        for length in [1, bytes.len() / 2, bytes.len() - 1] {
            assert!(read_finite_fp16_values(&mut &bytes[..length], bits.len(), "state").is_err());
        }
        for bits in (0..=u16::MAX).filter(|bits| !half::f16::from_bits(*bits).is_finite()) {
            assert!(
                read_finite_fp16_values(&mut bits.to_le_bytes().as_slice(), 1, "state")
                    .unwrap_err()
                    .to_string()
                    .contains("non-finite FP16")
            );
        }
        assert!(read_finite_fp16_values(&mut &[][..], usize::MAX, "overflow").is_err());
        Ok(())
    }

    #[test]
    fn half_checkpoint_reader_initializes_bounded_chunks_before_reading() -> Result<()> {
        use std::io::{Cursor, Read};
        struct InspectingReader {
            source: Cursor<Vec<u8>>,
            interrupted: bool,
        }
        impl Read for InspectingReader {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                assert!(buffer.len() <= 64 * 1024);
                assert!(buffer.iter().all(|byte| *byte == 0));
                if !self.interrupted {
                    self.interrupted = true;
                    return Err(std::io::ErrorKind::Interrupted.into());
                }
                // Include reads ending in the middle of a half value.
                let count = buffer.len().min(3);
                self.source.read(&mut buffer[..count])
            }
        }
        let bytes = [0x3c00u16, 0x8000, 1, 0xfbff]
            .iter()
            .flat_map(|bits| bits.to_le_bytes())
            .collect();
        let mut reader = InspectingReader {
            source: Cursor::new(bytes),
            interrupted: false,
        };
        let actual = read_finite_fp16_values(&mut reader, 4, "inspecting reader")?;
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            [0x3c00, 0x8000, 1, 0xfbff]
        );
        // A hostile declared length must fail before touching more than one
        // initialized chunk, even though reserving its virtual capacity succeeds.
        let mut truncated = InspectingReader {
            source: Cursor::new(Vec::new()),
            interrupted: true,
        };
        assert!(read_finite_fp16_values(&mut truncated, 100_000, "truncated").is_err());
        Ok(())
    }

    #[test]
    fn half_storage_halves_payload_and_widens_exactly() -> Result<()> {
        let values = [0.0, -0.0, 1.001, -3.14159, 65504.0, 65519.0];
        let full = Tensor::new(&values, &Device::Cpu)?;
        let half = StatePrecision::Fp16.store(&full)?;
        assert_eq!(half.dtype(), DType::F16);
        assert_eq!(
            half.elem_count() * half.dtype().size_in_bytes(),
            values.len() * 2
        );
        let restored = StatePrecision::Fp32.store(&half)?.to_vec1::<f32>()?;
        for (input, output) in values.iter().zip(restored) {
            assert_eq!(
                half::f16::from_f32(*input).to_f32().to_bits(),
                output.to_bits()
            );
        }
        assert_eq!(StatePrecision::default(), StatePrecision::Fp32);
        assert_eq!(StatePrecision::Fp32.store(&full)?.to_vec1::<f32>()?, values);
        Ok(())
    }

    #[test]
    fn half_storage_visit_preserves_bits_and_logical_view_order() -> Result<()> {
        let values: Vec<_> = (0..=u16::MAX).map(half::f16::from_bits).collect();
        let tensor = Tensor::new(values.as_slice(), &Device::Cpu)?;
        let view = tensor.narrow(0, 17, 4096)?;
        let (storage, _) = tensor.storage_and_layout();
        let candle_core::Storage::Cpu(storage) = &*storage else {
            unreachable!();
        };
        let expected_pointer = storage.as_slice::<half::f16>()?[17..].as_ptr();
        with_fp16_tensor_values(&view, |borrowed| {
            assert_eq!(borrowed.as_ptr(), expected_pointer);
            assert_eq!(borrowed.len(), 4096);
            for (index, value) in borrowed.iter().enumerate() {
                assert_eq!(value.to_bits(), (index + 17) as u16);
            }
            Ok(())
        })?;
        let transposed = tensor.reshape((256, 256))?.transpose(0, 1)?;
        with_fp16_tensor_values(&transposed, |borrowed| {
            for row in 0..256 {
                for column in 0..256 {
                    assert_eq!(
                        borrowed[row * 256 + column].to_bits(),
                        (column * 256 + row) as u16
                    );
                }
            }
            Ok(())
        })?;
        let full = tensor.to_dtype(DType::F32)?;
        assert!(with_fp16_tensor_values(&full, |_| Ok(())).is_err());
        Ok(())
    }

    #[test]
    fn only_card_and_note_are_half_streams() {
        for stream in 0..5 {
            assert_eq!(
                StatePrecision::Fp16.half_stream(stream),
                matches!(stream, 0 | 2)
            );
            assert!(!StatePrecision::Fp32.half_stream(stream));
        }
        assert!(StatePrecision::parse("bf16").is_err());
    }

    #[test]
    fn unrepresentable_half_values_are_rejected() -> Result<()> {
        for value in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            65520.0,
            -65520.0,
        ] {
            assert!(StatePrecision::Fp16
                .store(&Tensor::new(&[value], &Device::Cpu)?)
                .is_err());
            assert!(StatePrecision::Fp16.round(&mut [value]).is_err());
        }
        let mut values = [1.001, -0.125];
        StatePrecision::Fp16.round(&mut values)?;
        assert_eq!(values, [half::f16::from_f32(1.001).to_f32(), -0.125]);
        Ok(())
    }

    #[test]
    fn scalar_bulk_and_checkpoint_rounding_share_nearest_even_policy() {
        let mut values = vec![0.0, -0.0, 65519.0, -65519.0, 65520.0];
        for bits in 0u16..0x7bff {
            let a = half::f16::from_bits(bits).to_f32();
            let b = half::f16::from_bits(bits + 1).to_f32();
            let tie = (a + b) * 0.5;
            for value in [a, tie, -a, -tie] {
                values.push(value);
            }
        }
        for (input, encoded) in values.iter().zip(fp16_values(&values)) {
            assert_eq!(encoded.to_bits(), to_fp16(*input).to_bits());
        }
        // Appending into a staging buffer uses the same policy at arbitrary
        // offsets, including non-vector-aligned starts and short tails.
        for prefix_len in [0, 1, 3, 7, 16] {
            let mut appended = vec![half::f16::NEG_ZERO; prefix_len];
            for chunk in values.chunks(193) {
                append_fp16_values(&mut appended, chunk);
            }
            append_fp16_values(&mut appended, &[]);
            assert!(appended[..prefix_len]
                .iter()
                .all(|value| value.to_bits() == half::f16::NEG_ZERO.to_bits()));
            for (input, encoded) in values.iter().zip(&appended[prefix_len..]) {
                assert_eq!(encoded.to_bits(), to_fp16(*input).to_bits());
            }
        }
        // These exact halfway values have even/odd retained significands.
        assert_eq!(to_fp16(1.00048828125).to_f32(), 1.0);
        assert_eq!(to_fp16(1.00146484375).to_f32(), 1.001953125);
        assert!(StatePrecision::Fp16
            .require_loadable_into(StatePrecision::Fp32)
            .is_err());
        assert!(StatePrecision::Fp32
            .require_loadable_into(StatePrecision::Fp16)
            .is_ok());
    }
}

impl StatePrecision {
    pub(crate) fn parse(value: &str) -> Result<Self> {
        match value {
            "fp32" => Ok(Self::Fp32),
            "fp16" => Ok(Self::Fp16),
            _ => bail!("state_precision must be 'fp32' or 'fp16'"),
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Fp16 => "fp16",
        }
    }

    pub(crate) fn half_stream(self, stream: usize) -> bool {
        self == Self::Fp16 && matches!(stream, 0 | 2)
    }

    pub(crate) fn require_loadable_into(self, target: Self) -> Result<()> {
        if self == Self::Fp16 && target != Self::Fp16 {
            bail!("FP16 checkpoint cannot be converted to FP32; load with state_precision='fp16'");
        }
        Ok(())
    }

    pub(crate) fn store(self, tensor: &Tensor) -> Result<Tensor> {
        if self == Self::Fp32 {
            return tensor.to_dtype(DType::F32);
        }
        if tensor.dtype() == DType::F16 {
            return Ok(tensor.clone());
        }
        let data = crate::ops::f32_tensor_data(tensor)?;
        let values = finite_fp16_values(data.as_slice()?)?;
        Tensor::from_vec(values, tensor.shape(), tensor.device())
    }

    pub(crate) fn store_layers(self, tensors: &[Tensor]) -> Result<Vec<Tensor>> {
        tensors.iter().map(|t| self.store(t)).collect()
    }

    /// Transaction-local FP32 working state still rounds after *every* answer,
    /// never just at the end of a batch. Current-row activations are untouched.
    pub(crate) fn round(self, values: &mut [f32]) -> Result<()> {
        if self == Self::Fp16 {
            for value in values {
                *value = finite_fp16(*value)?.to_f32();
            }
        }
        Ok(())
    }
}
