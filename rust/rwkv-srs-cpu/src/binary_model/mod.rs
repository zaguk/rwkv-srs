//! Shared typed RWKV7 recurrent state for binary models.

pub(crate) mod calendar;
pub(crate) mod recurrent;

use candle_core::{bail, Result, Tensor};

pub(crate) const BINARY_CHANNELS: usize = 128;
pub(crate) const BINARY_HEADS: usize = 4;
pub(crate) const BINARY_HEAD_SIZE: usize = BINARY_CHANNELS / BINARY_HEADS;
pub(crate) const BINARY_STREAMS: usize = 5;

#[derive(Clone, Debug)]
pub(crate) struct BinaryModuleState {
    pub(crate) time_shift_by_layer: Vec<Tensor>,
    pub(crate) wkv_by_layer: Vec<Tensor>,
    pub(crate) channel_shift_by_layer: Vec<Tensor>,
}

impl BinaryModuleState {
    pub(crate) fn stored(&self, precision: crate::state_precision::StatePrecision) -> Result<Self> {
        Ok(Self {
            time_shift_by_layer: precision.store_layers(&self.time_shift_by_layer)?,
            wkv_by_layer: precision.store_layers(&self.wkv_by_layer)?,
            channel_shift_by_layer: precision.store_layers(&self.channel_shift_by_layer)?,
        })
    }

    pub(crate) fn from_parts(
        time_shift_by_layer: Vec<Tensor>,
        wkv_by_layer: Vec<Tensor>,
        channel_shift_by_layer: Vec<Tensor>,
    ) -> Result<Self> {
        let state =
            Self::from_validated_parts(time_shift_by_layer, wkv_by_layer, channel_shift_by_layer);
        state.validate(state.time_shift_by_layer.len())?;
        Ok(state)
    }

    fn from_validated_parts(
        time_shift_by_layer: Vec<Tensor>,
        wkv_by_layer: Vec<Tensor>,
        channel_shift_by_layer: Vec<Tensor>,
    ) -> Self {
        Self {
            time_shift_by_layer,
            wkv_by_layer,
            channel_shift_by_layer,
        }
    }

    pub(crate) fn validate(&self, expected_layers: usize) -> Result<()> {
        if self.time_shift_by_layer.len() != expected_layers
            || self.wkv_by_layer.len() != expected_layers
            || self.channel_shift_by_layer.len() != expected_layers
        {
            bail!(
                "binary-model state expected {expected_layers} layers, got time={}, wkv={}, channel={}",
                self.time_shift_by_layer.len(),
                self.wkv_by_layer.len(),
                self.channel_shift_by_layer.len()
            );
        }
        for layer in 0..expected_layers {
            let time_shift = &self.time_shift_by_layer[layer];
            let wkv = &self.wkv_by_layer[layer];
            let channel_shift = &self.channel_shift_by_layer[layer];
            if time_shift.dims() != [1, 1, BINARY_CHANNELS]
                || self.channel_shift_by_layer[layer].dims() != [1, 1, BINARY_CHANNELS]
                || wkv.dims() != [1, 1, BINARY_HEADS, BINARY_HEAD_SIZE, BINARY_HEAD_SIZE]
            {
                bail!("binary-model state layer {layer} has invalid tensor shapes");
            }
            if !matches!(
                time_shift.dtype(),
                candle_core::DType::F32 | candle_core::DType::F16
            ) || wkv.dtype() != time_shift.dtype()
                || channel_shift.dtype() != time_shift.dtype()
            {
                bail!("binary-model state layer {layer} must contain uniform FP32 or FP16 tensors");
            }
        }
        Ok(())
    }
}
