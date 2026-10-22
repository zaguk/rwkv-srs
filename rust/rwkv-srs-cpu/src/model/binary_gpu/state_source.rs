//! Borrowed canonical state access shared by the binary GPU arena planners.
//! The adapter owns neither tensors nor maps and cannot publish a mutation.

use std::collections::BTreeMap;

use crate::binary_model::BinaryModuleState;

use super::*;

type Layers<'a> = (
    &'a [candle_core::Tensor],
    &'a [candle_core::Tensor],
    &'a [candle_core::Tensor],
);

#[derive(Clone, Copy)]
pub(super) struct GpuModuleStateRef<'a>(Layers<'a>);

impl<'a> GpuModuleStateRef<'a> {
    pub(super) fn layers(self) -> Layers<'a> {
        self.0
    }
}

impl<'a> From<&'a NativeRnnModuleState> for GpuModuleStateRef<'a> {
    fn from(state: &'a NativeRnnModuleState) -> Self {
        Self((
            &state.time_x_shift_b1c_by_layer,
            &state.time_state_b1hkk_by_layer,
            &state.channel_state_b1c_by_layer,
        ))
    }
}

impl<'a> From<&'a BinaryModuleState> for GpuModuleStateRef<'a> {
    fn from(state: &'a BinaryModuleState) -> Self {
        Self((
            &state.time_shift_by_layer,
            &state.wkv_by_layer,
            &state.channel_shift_by_layer,
        ))
    }
}

pub(super) trait BinaryGpuStateSource: Sync {
    fn generation(&self) -> u64;
    fn state_for_key(&self, key: &EntityKey) -> Option<GpuModuleStateRef<'_>>;
}

pub(super) struct V5oGpuStateSource<'a> {
    pub(super) neural: &'a [BTreeMap<i64, BinaryModuleState>; 5],
    pub(super) generation: u64,
}

impl BinaryGpuStateSource for V5oGpuStateSource<'_> {
    fn generation(&self) -> u64 {
        self.generation
    }

    fn state_for_key(&self, key: &EntityKey) -> Option<GpuModuleStateRef<'_>> {
        let (stream, id) = match *key {
            EntityKey::Card(id) => (0, id),
            EntityKey::Deck(id) => (1, id),
            EntityKey::Note(id) => (2, id),
            EntityKey::Preset(id) => (3, id),
            EntityKey::User => (4, 0),
        };
        self.neural[stream].get(&id).map(Into::into)
    }
}
