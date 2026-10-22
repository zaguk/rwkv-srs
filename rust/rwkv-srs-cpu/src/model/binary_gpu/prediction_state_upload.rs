//! Typed, bounded staging for observational state mirrors. Processing arenas
//! keep their existing FP32 transfer path. The legacy route is a same-build
//! diagnostic control; direct half packing shares V1's tensor/rounding helper.

use super::*;

pub(super) enum PredictionStateUpload {
    F32(Vec<f32>),
    F16(Vec<f16>),
    Legacy {
        values: Vec<f32>,
        precision: PredictionStatePrecision,
    },
}

impl PredictionStateUpload {
    pub(super) fn new(precision: PredictionStatePrecision, direct: bool) -> Self {
        if !direct {
            return Self::Legacy {
                values: Vec::new(),
                precision,
            };
        }
        match precision {
            PredictionStatePrecision::F32 => Self::F32(Vec::new()),
            PredictionStatePrecision::F16 => Self::F16(Vec::new()),
        }
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::F32(values) | Self::Legacy { values, .. } => values.len(),
            Self::F16(values) => values.len(),
        }
    }

    pub(super) fn clear(&mut self) {
        match self {
            Self::F32(values) | Self::Legacy { values, .. } => values.clear(),
            Self::F16(values) => values.clear(),
        }
    }

    pub(super) fn append_zeroes(&mut self, count: usize) {
        match self {
            Self::F32(values) | Self::Legacy { values, .. } => {
                values.resize(values.len() + count, 0.0);
            }
            Self::F16(values) => values.resize(values.len() + count, f16::ZERO),
        }
    }

    pub(super) fn append(&mut self, state: GpuModuleStateRef<'_>, layers: usize) -> Result<()> {
        match self {
            Self::F32(values) | Self::Legacy { values, .. } => {
                let start = values.len();
                values.resize(start + PredictionStateArena::entity_values(layers)?, 0.0);
                flatten_state_into(state, layers, &mut values[start..])?;
            }
            Self::F16(values) => {
                let (time, wkv, channel) = state.layers();
                ensure!(
                    time.len() == layers && wkv.len() == layers && channel.len() == layers,
                    "binary-model GPU recurrent state has the wrong layer count"
                );
                for layer in 0..layers {
                    for (tensor, expected) in [
                        (&time[layer], CHANNELS),
                        (&wkv[layer], HEADS * HEAD_SIZE * HEAD_SIZE),
                        (&channel[layer], CHANNELS),
                    ] {
                        super::super::gpu::append_tensor_f16(
                            values,
                            tensor,
                            expected,
                            "binary-model prediction",
                            true,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn bytes(&self) -> Cow<'_, [u8]> {
        match self {
            Self::F32(values) => Cow::Borrowed(bytemuck::cast_slice(values)),
            Self::F16(values) => Cow::Borrowed(bytemuck::cast_slice(values)),
            Self::Legacy { values, precision } => {
                Cow::Owned(encode_prediction_state_values(values, *precision))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_model::BinaryModuleState;
    use candle_core::{DType, Device, Tensor};

    fn tensor(count: usize, dtype: DType, view: usize) -> Result<Tensor> {
        let values: Vec<_> = (0..count + 17)
            .map(|i| {
                let bits = (i * 37) as u16;
                let value = f16::from_bits(bits);
                if value.is_finite() {
                    value
                } else {
                    f16::NEG_ZERO
                }
            })
            .collect();
        let tensor = Tensor::new(values.as_slice(), &Device::Cpu)?.to_dtype(dtype)?;
        Ok(match view {
            0 => tensor.narrow(0, 0, count)?.contiguous()?,
            1 => tensor.narrow(0, 17, count)?,
            _ => tensor.narrow(0, 0, count)?.reshape((count / 32, 32))?.t()?,
        })
    }

    #[test]
    fn direct_upload_matches_legacy_bytes_for_typed_views_and_reused_chunks() -> Result<()> {
        for dtype in [DType::F32, DType::F16] {
            for view in 0..3 {
                let state = BinaryModuleState {
                    time_shift_by_layer: vec![tensor(CHANNELS, dtype, view)?; 4],
                    wkv_by_layer: vec![tensor(HEADS * HEAD_SIZE * HEAD_SIZE, dtype, view)?; 4],
                    channel_shift_by_layer: vec![tensor(CHANNELS, dtype, view)?; 4],
                };
                for precision in [PredictionStatePrecision::F32, PredictionStatePrecision::F16] {
                    let mut direct = PredictionStateUpload::new(precision, true);
                    let mut legacy = PredictionStateUpload::new(precision, false);
                    for round in 0..3 {
                        for buffer in [&mut direct, &mut legacy] {
                            buffer.clear();
                            buffer.append_zeroes(4 * FLAT_STATE_LAYER_ELEMENTS);
                            for _ in 0..round + 1 {
                                buffer.append((&state).into(), 4)?;
                            }
                        }
                        assert_eq!(direct.len(), legacy.len());
                        assert_eq!(direct.bytes().as_ref(), legacy.bytes().as_ref());
                        assert!(matches!(direct.bytes(), Cow::Borrowed(_)));
                        assert!(matches!(legacy.bytes(), Cow::Owned(_)));
                    }
                    assert!(direct.append((&state).into(), 3).is_err());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn direct_upload_retains_shape_validation() -> Result<()> {
        for dtype in [DType::F32, DType::F16] {
            let state = BinaryModuleState {
                time_shift_by_layer: vec![Tensor::zeros(127, dtype, &Device::Cpu)?],
                wkv_by_layer: vec![Tensor::zeros(4096, dtype, &Device::Cpu)?],
                channel_shift_by_layer: vec![Tensor::zeros(128, dtype, &Device::Cpu)?],
            };
            for precision in [PredictionStatePrecision::F32, PredictionStatePrecision::F16] {
                assert!(PredictionStateUpload::new(precision, true)
                    .append((&state).into(), 1)
                    .is_err());
            }
        }
        Ok(())
    }
}
