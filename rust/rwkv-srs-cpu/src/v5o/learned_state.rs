//! Shared learned-state ownership for encoded qualification and raw execution.
//! Candle tensors are immutable; publishing a successor swaps only five touched
//! entries, and an undo retains those entries rather than copying every card.

use std::collections::BTreeMap;

use anyhow::{bail, Result};
use candle_core::{Device, Tensor};
use serde::{Deserialize, Serialize};

use super::compact::{CompactBatchUndo, CompactState, CompactUndo, CompactUpdate};
use super::journal::MapJournal;
use super::oracle::{ModuleState, DEPTHS, STREAMS};

#[derive(Clone, Default)]
pub(super) struct LearnedState {
    pub neural: [BTreeMap<i64, ModuleState>; STREAMS],
    pub compact: CompactState,
}

pub(super) struct LearnedUndo {
    neural: [(i64, Option<ModuleState>); STREAMS],
    compact: CompactUndo,
}

#[derive(Default)]
pub(super) struct LearnedBatchUndo {
    neural: [MapJournal<i64, ModuleState>; STREAMS],
    compact: CompactBatchUndo,
}

impl LearnedBatchUndo {
    /// A small publication can patch resident prediction state. A bulk replay
    /// invalidates the derived mirror without allocating a full key list.
    pub fn gpu_touched(&self) -> Option<[Vec<i64>; STREAMS]> {
        if self
            .neural
            .iter()
            .map(|journal| journal.keys().len())
            .sum::<usize>()
            > 64
        {
            return None;
        }
        Some(std::array::from_fn(|stream| {
            self.neural[stream].keys().copied().collect()
        }))
    }

    pub fn publish_neural(
        &mut self,
        state: &mut LearnedState,
        next: [BTreeMap<i64, ModuleState>; STREAMS],
    ) {
        for (stream, values) in next.into_iter().enumerate() {
            for (id, value) in values {
                self.neural[stream].record((id, state.neural[stream].insert(id, value)));
            }
        }
    }

    pub fn publish_compact(&mut self, state: &mut LearnedState, next: Option<CompactUpdate>) {
        self.compact.record(state.compact.publish(next));
    }

    pub fn record(&mut self, undo: LearnedUndo) {
        for (journal, entry) in self.neural.iter_mut().zip(undo.neural) {
            journal.record(entry);
        }
        self.compact.record(undo.compact);
    }

    pub fn restore(self, state: &mut LearnedState) {
        for (journal, map) in self.neural.into_iter().zip(&mut state.neural) {
            journal.restore(map);
        }
        self.compact.restore(&mut state.compact);
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SavedModule {
    time: Vec<Vec<f32>>,
    wkv: Vec<Vec<f32>>,
    channel: Vec<Vec<f32>>,
}

pub(super) type SavedNeural = [BTreeMap<i64, SavedModule>; STREAMS];

impl LearnedState {
    pub fn state_refs(&self, ids: [i64; STREAMS]) -> [Option<&ModuleState>; STREAMS] {
        std::array::from_fn(|stream| self.neural[stream].get(&ids[stream]))
    }

    pub fn publish(
        &mut self,
        ids: [i64; STREAMS],
        next: [ModuleState; STREAMS],
        compact: Option<CompactUpdate>,
    ) -> LearnedUndo {
        let mut next = next.into_iter();
        let neural = std::array::from_fn(|stream| {
            let id = ids[stream];
            (
                id,
                self.neural[stream].insert(id, next.next().expect("five successors")),
            )
        });
        LearnedUndo {
            neural,
            compact: self.compact.publish(compact),
        }
    }

    pub fn undo(&mut self, undo: LearnedUndo) {
        for (map, (id, previous)) in self.neural.iter_mut().zip(undo.neural) {
            match previous {
                Some(previous) => {
                    map.insert(id, previous);
                }
                None => {
                    map.remove(&id);
                }
            }
        }
        self.compact.undo(undo.compact);
    }

    /// Portable diagnostic values, not the public native checkpoint format.
    pub fn save_neural(&self) -> Result<SavedNeural> {
        let mut neural: SavedNeural = std::array::from_fn(|_| BTreeMap::new());
        fn flatten(tensors: &[Tensor]) -> Result<Vec<Vec<f32>>> {
            tensors
                .iter()
                .map(|t| Ok(crate::ops::f32_tensor_data(t)?.as_slice()?.to_vec()))
                .collect()
        }
        for (stream, states) in self.neural.iter().enumerate() {
            for (id, state) in states {
                neural[stream].insert(
                    *id,
                    SavedModule {
                        time: flatten(&state.time_shift_by_layer)?,
                        wkv: flatten(&state.wkv_by_layer)?,
                        channel: flatten(&state.channel_shift_by_layer)?,
                    },
                );
            }
        }
        Ok(neural)
    }

    pub fn from_saved(neural: SavedNeural, compact: CompactState) -> Result<Self> {
        compact.validate()?;
        let mut state = Self {
            compact,
            ..Self::default()
        };
        for (stream, entries) in neural.into_iter().enumerate() {
            for (id, values) in entries {
                if id < 0
                    || values.time.len() != DEPTHS[stream]
                    || values.wkv.len() != DEPTHS[stream]
                    || values.channel.len() != DEPTHS[stream]
                {
                    bail!("V5o state identity or layer count differs");
                }
                let mut time = Vec::with_capacity(DEPTHS[stream]);
                let mut wkv = Vec::with_capacity(DEPTHS[stream]);
                let mut channel = Vec::with_capacity(DEPTHS[stream]);
                for layer in 0..DEPTHS[stream] {
                    if values.time[layer].len() != 128
                        || values.wkv[layer].len() != 4096
                        || values.channel[layer].len() != 128
                        || values.time[layer]
                            .iter()
                            .chain(&values.wkv[layer])
                            .chain(&values.channel[layer])
                            .any(|v| !v.is_finite())
                    {
                        bail!("V5o state tensor shape/value differs");
                    }
                    time.push(Tensor::from_slice(
                        &values.time[layer],
                        (1, 1, 128),
                        &Device::Cpu,
                    )?);
                    wkv.push(Tensor::from_slice(
                        &values.wkv[layer],
                        (1, 1, 4, 32, 32),
                        &Device::Cpu,
                    )?);
                    channel.push(Tensor::from_slice(
                        &values.channel[layer],
                        (1, 1, 128),
                        &Device::Cpu,
                    )?);
                }
                state.neural[stream].insert(id, ModuleState::from_parts(time, wkv, channel)?);
            }
        }
        if state
            .compact
            .cards
            .keys()
            .any(|id| !state.neural[0].contains_key(id))
            || state
                .compact
                .users
                .keys()
                .any(|id| !state.neural[4].contains_key(id))
        {
            bail!("V5o compact state has no corresponding recurrent state");
        }
        if let Some(pending) = &state.compact.pending {
            if !state.neural[0].contains_key(&pending.card_id)
                || !state.neural[4].contains_key(&pending.user_id)
            {
                bail!("V5o pending state has no initialized hierarchy");
            }
        }
        Ok(state)
    }
}
