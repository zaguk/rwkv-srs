//! Borrow canonical half WKV storage for FP32 prediction calculation. The exact
//! loader and optional algebraic readout never produce answer-feedback state.

use super::{dot, BinaryCpuStateData, CpuSimdKernel, BINARY_HEAD_SIZE};
use crate::ops::{f32_tensor_data, F32TensorData, HalfTensorData};
use candle_core::{Result, Tensor};
use half::slice::HalfFloatSliceExt;

/// Small shifts need every value in FP32. Decode into their final vector,
/// avoiding Candle's temporary FP32 tensor followed by a second vector copy.
pub(super) fn shift_tensor_data(tensor: &Tensor, direct: bool) -> Result<F32TensorData<'_>> {
    if direct {
        if let Some(source) = HalfTensorData::try_new(tensor)? {
            let source = source.as_slice()?;
            let mut values = vec![0.0; source.len()];
            source.convert_to_f32_slice(&mut values);
            return Ok(F32TensorData::Owned(values));
        }
    }
    f32_tensor_data(tensor)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HalfReadout {
    Off,
    Exact,
    Algebraic,
    AlgebraicDirect,
}

impl HalfReadout {
    pub(super) fn algebraic(self) -> bool {
        matches!(self, Self::Algebraic | Self::AlgebraicDirect)
    }
}

pub(super) fn direct_dot_available(kernel: CpuSimdKernel) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        kernel == CpuSimdKernel::Avx2Fma && std::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = kernel;
        false
    }
}

/// Observational contraction of `(S * w - (S . kd) * k + v * k) . r`.
/// Here `k = a * kd`, as constructed by the shared recurrence. Work stays FP32,
/// but reassociation changes rounding. Never use this for compact feedback.
#[allow(clippy::too_many_arguments)]
pub(super) fn algebraic_head(
    state: &[half::f16],
    r: &[f32],
    w: &[f32],
    k: &[f32],
    k_deformed: &[f32],
    v: &[f32],
    output: &mut [f32],
    kernel: CpuSimdKernel,
    direct_dot: bool,
) {
    debug_assert_eq!(state.len(), BINARY_HEAD_SIZE * BINARY_HEAD_SIZE);
    debug_assert!([r, w, k, k_deformed, v]
        .iter()
        .all(|values| values.len() == BINARY_HEAD_SIZE));
    debug_assert_eq!(output.len(), BINARY_HEAD_SIZE);
    let key_readout = dot(kernel, k, r);
    let mut query = [0.0; BINARY_HEAD_SIZE];
    for column in 0..BINARY_HEAD_SIZE {
        query[column] = w[column] * r[column] - k_deformed[column] * key_readout;
    }
    if direct_dot && direct_dot_available(kernel) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        // SAFETY: the selected AVX2/FMA kernel and runtime F16C check above
        // establish the ISA. State/query/value dimensions are fixed at 32.
        unsafe {
            crate::ops::half_matrix_readout_avx2_fma::<false>(
                state,
                output,
                &query,
                v,
                key_readout,
                false,
            );
            return;
        }
    }
    let mut widened = [0.0; BINARY_HEAD_SIZE];
    for row in 0..BINARY_HEAD_SIZE {
        state[row * BINARY_HEAD_SIZE..(row + 1) * BINARY_HEAD_SIZE]
            .convert_to_f32_slice(&mut widened);
        output[row] = dot(kernel, &widened, &query) + v[row] * key_readout;
    }
}

pub(super) enum WkvData<'a> {
    Full(BinaryCpuStateData<'a>),
    Half(HalfTensorData<'a>),
}

impl<'a> WkvData<'a> {
    pub(super) fn from_tensor(tensor: &'a Tensor, direct_half: bool) -> Result<Self> {
        if direct_half {
            if let Some(values) = HalfTensorData::try_new(tensor)? {
                return Ok(Self::Half(values));
            }
        }
        Ok(Self::Full(BinaryCpuStateData::Native(f32_tensor_data(
            tensor,
        )?)))
    }

    pub(super) fn as_slice(&self) -> Result<WkvSlice<'_>> {
        match self {
            Self::Full(values) => Ok(WkvSlice::Full(values.as_slice()?)),
            Self::Half(values) => Ok(WkvSlice::Half(values.as_slice()?)),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum WkvSlice<'a> {
    Full(&'a [f32]),
    Half(&'a [half::f16]),
}

impl<'a> WkvSlice<'a> {
    pub(super) fn len(self) -> usize {
        match self {
            Self::Full(values) => values.len(),
            Self::Half(values) => values.len(),
        }
    }

    pub(super) fn row<'b>(self, start: usize, scratch: &'b mut [f32; BINARY_HEAD_SIZE]) -> &'b [f32]
    where
        'a: 'b,
    {
        match self {
            Self::Full(values) => &values[start..start + BINARY_HEAD_SIZE],
            Self::Half(values) => {
                // The half crate chooses a checked SIMD implementation where
                // available, otherwise portable widening. Every finite stored
                // half is exactly representable in FP32 on either route.
                values[start..start + BINARY_HEAD_SIZE].convert_to_f32_slice(scratch);
                scratch
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_model::{BINARY_CHANNELS, BINARY_HEADS};
    use crate::model::binary_cpu::{recurrence_batch, selected_binary_cpu_kernel};
    use crate::portable_simd::CpuSimdKernel;
    use candle_core::{DType, Device};

    #[test]
    fn direct_half_dot_matches_widened_dot_for_all_finite_half_values() {
        let finite: Vec<_> = (0..=u16::MAX)
            .map(half::f16::from_bits)
            .filter(|value| value.is_finite())
            .collect();
        let vectors: Vec<Vec<_>> = (0..5)
            .map(|phase| {
                (0..BINARY_HEAD_SIZE)
                    .map(|i| ((i * 7 + phase * 13) as f32 - 31.0) / 251.0)
                    .collect()
            })
            .collect();
        for kernel in [
            CpuSimdKernel::Scalar,
            CpuSimdKernel::Pulp,
            selected_binary_cpu_kernel(),
        ] {
            for chunk in finite.chunks(BINARY_HEAD_SIZE * BINARY_HEAD_SIZE) {
                // An odd half offset also exercises unaligned SIMD loads.
                let mut backing = vec![half::f16::ZERO; BINARY_HEAD_SIZE * BINARY_HEAD_SIZE + 1];
                backing[1..1 + chunk.len()].copy_from_slice(chunk);
                let state = &backing[1..];
                let mut expected = [0.0; BINARY_HEAD_SIZE];
                let mut actual = [0.0; BINARY_HEAD_SIZE];
                for (output, direct) in [(&mut expected, false), (&mut actual, true)] {
                    algebraic_head(
                        state,
                        &vectors[0],
                        &vectors[1],
                        &vectors[2],
                        &vectors[3],
                        &vectors[4],
                        output,
                        kernel,
                        direct,
                    );
                }
                assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
            }
        }
        assert!(!direct_dot_available(CpuSimdKernel::Scalar));
        assert!(!direct_dot_available(CpuSimdKernel::Pulp));
        assert!(!HalfReadout::Off.algebraic());
        assert!(!HalfReadout::Exact.algebraic());
        assert!(HalfReadout::Algebraic.algebraic());
        assert!(HalfReadout::AlgebraicDirect.algebraic());
    }

    #[test]
    fn borrowed_half_wkv_matches_full_recurrence_exactly() -> Result<()> {
        let half: Vec<_> = (0..BINARY_CHANNELS * BINARY_HEAD_SIZE)
            .map(|index| half::f16::from_f32((index as f32 * 0.37).sin() * 0.25))
            .collect();
        let full: Vec<_> = half.iter().map(|value| value.to_f32()).collect();
        let vector = |phase: f32| {
            (0..2 * BINARY_CHANNELS)
                .map(|index| (index as f32 * 0.13 + phase).sin())
                .collect::<Vec<_>>()
        };
        let (r, k, v, w, a) = (
            vector(0.1),
            vector(1.0),
            vector(2.0),
            vector(3.0),
            vector(4.0),
        );
        let scale = vec![0.5; 2 * BINARY_HEADS];
        for kernel in [CpuSimdKernel::Scalar, selected_binary_cpu_kernel()] {
            for commit in [[false, false], [false, true]] {
                for cold in [false, true] {
                    let evaluate = |state| {
                        recurrence_batch(
                            &r,
                            &k,
                            &v,
                            &w,
                            &a,
                            &scale,
                            &scale,
                            &[Some(state), (!cold).then_some(state)],
                            &commit,
                            2,
                            kernel,
                            HalfReadout::Exact,
                        )
                    };
                    let expected = evaluate(WkvSlice::Full(&full))?;
                    let actual = evaluate(WkvSlice::Half(&half))?;
                    assert_eq!(actual, expected);
                    if commit.iter().any(|value| *value) {
                        assert!(recurrence_batch(
                            &r,
                            &k,
                            &v,
                            &w,
                            &a,
                            &scale,
                            &scale,
                            &[Some(WkvSlice::Half(&half)); 2],
                            &commit,
                            2,
                            kernel,
                            HalfReadout::Algebraic,
                        )
                        .is_err());
                    } else {
                        let (algebraic, next) = recurrence_batch(
                            &r,
                            &k,
                            &v,
                            &w,
                            &a,
                            &scale,
                            &scale,
                            &[
                                Some(WkvSlice::Half(&half)),
                                (!cold).then_some(WkvSlice::Half(&half)),
                            ],
                            &commit,
                            2,
                            kernel,
                            HalfReadout::Algebraic,
                        )?;
                        assert!(next.is_empty());
                        for (value, reference) in algebraic.iter().zip(&expected.0) {
                            assert!((value - reference).abs() < 2e-6, "{value} vs {reference}");
                        }
                        let full_algebraic = recurrence_batch(
                            &r,
                            &k,
                            &v,
                            &w,
                            &a,
                            &scale,
                            &scale,
                            &[
                                Some(WkvSlice::Full(&full)),
                                (!cold).then_some(WkvSlice::Full(&full)),
                            ],
                            &commit,
                            2,
                            kernel,
                            HalfReadout::Algebraic,
                        )?;
                        assert_eq!(full_algebraic, expected);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn typed_half_wkv_borrows_offsets_and_preserves_strided_fallback() -> Result<()> {
        let full = Tensor::arange(0f32, 256f32, &Device::Cpu)?.reshape((2, 128))?;
        let half = full.to_dtype(DType::F16)?;
        let offset = half.narrow(0, 1, 1)?;
        let strided = half.transpose(0, 1)?;
        for (tensor, borrowed) in [
            (&half, true),
            (&offset, true),
            (&strided, false),
            (&full, false),
        ] {
            let direct_shift = shift_tensor_data(tensor, true)?;
            let legacy_shift = shift_tensor_data(tensor, false)?;
            assert_eq!(direct_shift.as_slice()?, legacy_shift.as_slice()?);
            let direct = WkvData::from_tensor(tensor, true)?;
            assert_eq!(matches!(direct, WkvData::Half(_)), borrowed);
            let legacy = WkvData::from_tensor(tensor, false)?;
            assert!(matches!(legacy, WkvData::Full(_)));
            let direct = direct.as_slice()?;
            let legacy = legacy.as_slice()?;
            assert_eq!(direct.len(), legacy.len());
            for start in (0..direct.len()).step_by(BINARY_HEAD_SIZE) {
                let mut a = [0.0; BINARY_HEAD_SIZE];
                let mut b = [0.0; BINARY_HEAD_SIZE];
                assert_eq!(direct.row(start, &mut a), legacy.row(start, &mut b));
            }
        }
        Ok(())
    }

    #[test]
    fn half_shift_widening_preserves_all_finite_value_bits() -> Result<()> {
        let values: Vec<_> = (0..=u16::MAX)
            .map(half::f16::from_bits)
            .filter(|value| value.is_finite())
            .collect();
        let tensor = Tensor::from_vec(values.clone(), values.len(), &Device::Cpu)?;
        let actual = shift_tensor_data(&tensor, true)?;
        let expected = shift_tensor_data(&tensor, false)?;
        assert_eq!(
            actual
                .as_slice()?
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected
                .as_slice()?
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        Ok(())
    }
}
