//! Persisted, namespaced identities. Online allocation happens only at answer
//! publication; read-only predictions may preview an allocation without consuming
//! RNG. Frozen bulk qualification has a separate, explicit protocol identity.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::id_encoding::TorchMt19937;

use super::retained::CardMetadata;

const WIDTHS: [usize; 4] = [12, 12, 8, 8];
const PERIODS: [i64; 7] = [3, 7, 30, 100, 365, 3650, 36500];
static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct EntityKey {
    missing: bool,
    payload: i64,
}

impl EntityKey {
    pub(crate) fn known(payload: i64) -> Self {
        Self {
            missing: false,
            payload,
        }
    }
    pub(crate) fn missing(payload: i64) -> Self {
        Self {
            missing: true,
            payload,
        }
    }
}

pub(crate) fn keys(metadata: CardMetadata) -> [EntityKey; 4] {
    [
        EntityKey::known(metadata.card_id),
        metadata
            .note_id
            .map_or(EntityKey::missing(metadata.card_id), EntityKey::known),
        metadata
            .deck_id
            .map_or(EntityKey::missing(0), EntityKey::known),
        metadata
            .preset_id
            .map_or(EntityKey::missing(0), EntityKey::known),
    ]
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    slot: i64,
    code: [f32; 12],
}

#[derive(Clone, Debug, Default)]
struct Table {
    known: BTreeMap<i64, Entry>,
    missing: BTreeMap<i64, Entry>,
}

impl Table {
    fn get(&self, key: EntityKey) -> Option<&Entry> {
        if key.missing {
            self.missing.get(&key.payload)
        } else {
            self.known.get(&key.payload)
        }
    }
    fn insert(&mut self, key: EntityKey, entry: Entry) -> Option<Entry> {
        if key.missing {
            self.missing.insert(key.payload, entry)
        } else {
            self.known.insert(key.payload, entry)
        }
    }
    fn remove(&mut self, key: EntityKey) {
        if key.missing {
            self.missing.remove(&key.payload);
        } else {
            self.known.remove(&key.payload);
        }
    }
    fn len(&self) -> usize {
        self.known.len() + self.missing.len()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Protocol {
    #[serde(rename = "v5o_causal_mt19937_zero_calendar_v1")]
    Causal,
    #[serde(rename = "v5o_frozen_bulk_mt19937_v1")]
    Frozen,
}

#[derive(Debug)]
pub(crate) struct EncodingState {
    tables: [Table; 4],
    rng: TorchMt19937,
    baselines: [i64; 7],
    protocol: Protocol,
    // Transient publication epoch, deliberately excluded from checkpoint bytes.
    revision: u64,
    owner: u64,
}

impl Clone for EncodingState {
    fn clone(&self) -> Self {
        Self {
            tables: self.tables.clone(),
            rng: self.rng.clone(),
            baselines: self.baselines,
            protocol: self.protocol,
            revision: self.revision,
            owner: NEXT_OWNER.fetch_add(1, Ordering::Relaxed),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct EncodedIdentity {
    pub state_ids: [i64; 5], // card/deck/note/preset/user
    pub codes: [f32; 40],    // card/note/deck/preset
    pub baselines: [i64; 7],
}

pub(crate) struct PreparedEncoding {
    pub row: EncodedIdentity,
    expected_revision: u64,
    expected_owner: u64,
    added: [Option<(EntityKey, Entry)>; 4],
    next_rng: Option<TorchMt19937>,
}

pub(crate) struct EncodingUndo {
    added: [Option<EntityKey>; 4],
    previous_rng: Option<TorchMt19937>,
}

#[derive(Default)]
pub(super) struct EncodingBatchUndo {
    added: [Vec<EntityKey>; 4],
    previous_rng: Option<TorchMt19937>,
}

impl EncodingBatchUndo {
    pub fn record(&mut self, undo: EncodingUndo) {
        for (added, key) in self.added.iter_mut().zip(undo.added) {
            if let Some(key) = key {
                added.push(key);
            }
        }
        if self.previous_rng.is_none() {
            self.previous_rng = undo.previous_rng;
        }
    }

    pub fn restore(self, state: &mut EncodingState) {
        for (table, keys) in state.tables.iter_mut().zip(self.added) {
            for key in keys {
                table.remove(key);
            }
        }
        if let Some(rng) = self.previous_rng {
            state.rng = rng;
        }
        state.revision = state.revision.wrapping_add(1);
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedEntry {
    key: EntityKey,
    entry: Entry,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Snapshot {
    format: String,
    protocol: Protocol,
    tables: [Vec<SavedEntry>; 4],
    rng: Vec<u8>,
    baselines: [i64; 7],
}

fn draw(rng: &mut TorchMt19937, width: usize, slot: i64) -> Entry {
    let mut code = [0.0; 12];
    // Same low-two-bit integer draws as the shared V1/binary model native encoder.
    for value in &mut code[..width] {
        *value = (rng.random_u32() % 4) as f32 - 1.5;
    }
    Entry { slot, code }
}

fn validate_key(stream: usize, key: EntityKey) -> Result<()> {
    if (stream == 0 && (key.missing || key.payload < 0))
        || (stream == 1 && key.missing && key.payload < 0)
        || (stream >= 2 && key.missing && key.payload != 0)
    {
        bail!("invalid V5o identity namespace");
    }
    Ok(())
}

impl EncodingState {
    pub(crate) fn causal(seed: u64) -> Self {
        Self {
            tables: std::array::from_fn(|_| Table::default()),
            rng: TorchMt19937::seed_from_u64(seed),
            baselines: [0; 7],
            protocol: Protocol::Causal,
            revision: 0,
            owner: NEXT_OWNER.fetch_add(1, Ordering::Relaxed),
        }
    }

    /// Complete explicit universe, in the reference's actual per-stream draw
    /// order. The returned slot is the entry's position, not its raw identity.
    pub(crate) fn frozen(seed: u64, ordered_keys: [Vec<EntityKey>; 4]) -> Result<Self> {
        let mut result = Self::causal(seed);
        result.protocol = Protocol::Frozen;
        for (stream, keys) in ordered_keys.into_iter().enumerate() {
            for (slot, key) in keys.into_iter().enumerate() {
                validate_key(stream, key)?;
                let slot = i64::try_from(slot)?;
                let entry = draw(&mut result.rng, WIDTHS[stream], slot);
                if result.tables[stream].insert(key, entry).is_some() {
                    bail!("duplicate frozen V5o identity");
                }
            }
        }
        for (baseline, period) in result.baselines.iter_mut().zip(PERIODS) {
            *baseline = i64::from(result.rng.random_u32() % period as u32);
        }
        Ok(result)
    }

    pub(crate) fn prepare(&self, keys: [EntityKey; 4]) -> Result<PreparedEncoding> {
        let mut next_rng = None;
        let mut added = [None; 4];
        let mut codes = [0.0; 40];
        let mut slots = [0; 4];
        let mut offset = 0;
        for stream in 0..4 {
            validate_key(stream, keys[stream])?;
            let entry = match self.tables[stream].get(keys[stream]) {
                Some(entry) => *entry,
                None if self.protocol == Protocol::Frozen => {
                    bail!("identity outside frozen V5o encoding universe")
                }
                None => {
                    let rng = next_rng.get_or_insert_with(|| self.rng.clone());
                    let slot = i64::try_from(self.tables[stream].len())?;
                    let entry = draw(rng, WIDTHS[stream], slot);
                    added[stream] = Some((keys[stream], entry));
                    entry
                }
            };
            codes[offset..offset + WIDTHS[stream]].copy_from_slice(&entry.code[..WIDTHS[stream]]);
            offset += WIDTHS[stream];
            slots[stream] = entry.slot;
        }
        Ok(PreparedEncoding {
            row: EncodedIdentity {
                state_ids: [slots[0], slots[2], slots[1], slots[3], 0],
                codes,
                baselines: self.baselines,
            },
            expected_revision: self.revision,
            expected_owner: self.owner,
            added,
            next_rng,
        })
    }

    pub(crate) fn publish(&mut self, prepared: PreparedEncoding) -> Result<EncodingUndo> {
        if prepared.expected_owner != self.owner || prepared.expected_revision != self.revision {
            bail!("stale V5o identity publication");
        }
        for stream in 0..4 {
            if let Some((key, entry)) = prepared.added[stream] {
                self.tables[stream].insert(key, entry);
            }
        }
        let previous_rng = prepared
            .next_rng
            .map(|rng| std::mem::replace(&mut self.rng, rng));
        self.revision = self.revision.wrapping_add(1);
        Ok(EncodingUndo {
            added: prepared.added.map(|item| item.map(|(key, _)| key)),
            previous_rng,
        })
    }

    pub(crate) fn undo(&mut self, undo: EncodingUndo) {
        for (table, key) in self.tables.iter_mut().zip(undo.added) {
            if let Some(key) = key {
                table.remove(key);
            }
        }
        if let Some(rng) = undo.previous_rng {
            self.rng = rng;
        }
        self.revision = self.revision.wrapping_add(1);
    }

    pub(crate) fn snapshot(&self) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec(&self.checkpoint_snapshot())?)
    }

    pub(super) fn checkpoint_snapshot(&self) -> Snapshot {
        let tables = std::array::from_fn(|stream| {
            let table = &self.tables[stream];
            table
                .known
                .iter()
                .map(|(key, entry)| SavedEntry {
                    key: EntityKey::known(*key),
                    entry: *entry,
                })
                .chain(table.missing.iter().map(|(key, entry)| SavedEntry {
                    key: EntityKey::missing(*key),
                    entry: *entry,
                }))
                .collect()
        });
        Snapshot {
            format: "rwkv_srs_v5o_identities_v1".into(),
            protocol: self.protocol,
            tables,
            rng: self.rng.to_torch_rng_state_bytes(),
            baselines: self.baselines,
        }
    }

    pub(crate) fn from_snapshot(bytes: &[u8]) -> Result<Self> {
        let saved: Snapshot = serde_json::from_slice(bytes)?;
        Self::from_checkpoint_snapshot(saved)
    }

    pub(super) fn from_checkpoint_snapshot(saved: Snapshot) -> Result<Self> {
        if saved.format != "rwkv_srs_v5o_identities_v1"
            || saved
                .baselines
                .iter()
                .zip(PERIODS)
                .any(|(b, p)| !(0..p).contains(b))
            || (saved.protocol == Protocol::Causal && saved.baselines != [0; 7])
        {
            bail!("invalid V5o identity protocol/calendar snapshot");
        }
        let rng = TorchMt19937::from_torch_rng_state(&saved.rng).map_err(anyhow::Error::msg)?;
        let mut result = Self {
            tables: std::array::from_fn(|_| Table::default()),
            rng,
            baselines: saved.baselines,
            protocol: saved.protocol,
            revision: 0,
            owner: NEXT_OWNER.fetch_add(1, Ordering::Relaxed),
        };
        for (stream, entries) in saved.tables.into_iter().enumerate() {
            let count = i64::try_from(entries.len())?;
            let mut slots = BTreeSet::new();
            for item in entries {
                validate_key(stream, item.key)?;
                if !(0..count).contains(&item.entry.slot)
                    || !slots.insert(item.entry.slot)
                    || item.entry.code[..WIDTHS[stream]]
                        .iter()
                        .any(|v| ![-1.5, -0.5, 0.5, 1.5].contains(v))
                    || item.entry.code[WIDTHS[stream]..].iter().any(|v| *v != 0.0)
                    || result.tables[stream].insert(item.key, item.entry).is_some()
                {
                    bail!("invalid/duplicate V5o identity snapshot entry");
                }
            }
        }
        Ok(result)
    }

    /// Return the exact neural slots belonging to committed cards. Frozen
    /// reference allocation may retain additional unobserved inventory codes;
    /// the public causal protocol must have neither missing nor extra codes.
    pub(super) fn checkpoint_slots(
        &self,
        metadata: impl IntoIterator<Item = CardMetadata>,
    ) -> Result<[BTreeSet<i64>; 5]> {
        let mut expected: [BTreeSet<EntityKey>; 4] = std::array::from_fn(|_| BTreeSet::new());
        let mut slots: [BTreeSet<i64>; 5] = std::array::from_fn(|_| BTreeSet::new());
        for metadata in metadata {
            for (stream, key) in keys(metadata).into_iter().enumerate() {
                let entry = self.tables[stream]
                    .get(key)
                    .ok_or_else(|| anyhow::anyhow!("V5o committed identity lacks its encoding"))?;
                expected[stream].insert(key);
                slots[[0, 2, 1, 3][stream]].insert(entry.slot);
            }
            slots[4].insert(0);
        }
        for (stream, table) in self.tables.iter().enumerate() {
            let mut observed = BTreeSet::new();
            let mut dense = BTreeSet::new();
            for (key, entry) in table
                .known
                .iter()
                .map(|(key, entry)| (EntityKey::known(*key), entry))
                .chain(
                    table
                        .missing
                        .iter()
                        .map(|(key, entry)| (EntityKey::missing(*key), entry)),
                )
            {
                validate_key(stream, key)?;
                if !(0..i64::try_from(table.len())?).contains(&entry.slot)
                    || !dense.insert(entry.slot)
                    || entry.code[..WIDTHS[stream]]
                        .iter()
                        .any(|x| ![-1.5, -0.5, 0.5, 1.5].contains(x))
                    || entry.code[WIDTHS[stream]..].iter().any(|x| *x != 0.0)
                {
                    bail!("invalid V5o checkpoint identity slot/code");
                }
                observed.insert(key);
            }
            if self.protocol == Protocol::Causal && observed != expected[stream] {
                bail!("V5o causal checkpoint has extra or missing identity encodings");
            }
        }
        if self
            .baselines
            .iter()
            .zip(PERIODS)
            .any(|(value, period)| !(0..period).contains(value))
            || (self.protocol == Protocol::Causal && self.baselines != [0; 7])
        {
            bail!("invalid V5o checkpoint encoding calendar");
        }
        Ok(slots)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metadata(card: i64) -> CardMetadata {
        CardMetadata {
            card_id: card,
            note_id: None,
            deck_id: None,
            preset_id: None,
            card_creation_ms: None,
        }
    }

    #[test]
    fn predictions_do_not_consume_draws_and_undo_replays_exactly() {
        let mut state = EncodingState::causal(12345);
        let before = state.snapshot().unwrap();
        let staged = state.prepare(keys(metadata(10))).unwrap();
        let row = staged.row;
        assert_eq!(state.prepare(keys(metadata(10))).unwrap().row, row);
        assert_eq!(state.snapshot().unwrap(), before);
        let undo = state.publish(staged).unwrap();
        let after = state.snapshot().unwrap();
        assert_eq!(state.prepare(keys(metadata(10))).unwrap().row, row);
        state.undo(undo);
        assert_eq!(state.snapshot().unwrap(), before);
        let staged = state.prepare(keys(metadata(10))).unwrap();
        state.publish(staged).unwrap();
        assert_eq!(state.snapshot().unwrap(), after);
    }

    #[test]
    fn missing_namespaces_do_not_alias_exact_ids_and_reload_preserves_next_draw() {
        let mut state = EncodingState::causal(9);
        for card in [10, 20, 2_i64.pow(53) + 1] {
            let stage = state.prepare(keys(metadata(card))).unwrap();
            state.publish(stage).unwrap();
        }
        let known = CardMetadata {
            note_id: Some(10),
            deck_id: Some(0),
            preset_id: Some(0),
            ..metadata(30)
        };
        let mut restored = EncodingState::from_snapshot(&state.snapshot().unwrap()).unwrap();
        let left = state.prepare(keys(known)).unwrap();
        let right = restored.prepare(keys(known)).unwrap();
        assert_eq!(left.row, right.row);
        assert_eq!(left.row.state_ids, [3, 1, 3, 1, 0]);
        state.publish(left).unwrap();
        restored.publish(right).unwrap();
        assert_eq!(state.snapshot().unwrap(), restored.snapshot().unwrap());
    }

    #[test]
    fn stale_plans_and_malformed_snapshots_fail_before_publication() {
        let mut state = EncodingState::causal(9);
        let first = state.prepare(keys(metadata(1))).unwrap();
        let stale = state.prepare(keys(metadata(2))).unwrap();
        state.publish(first).unwrap();
        let before = state.snapshot().unwrap();
        let foreign = state.clone().prepare(keys(metadata(9))).unwrap();
        assert!(state.publish(foreign).is_err());
        assert!(state.publish(stale).is_err());
        assert_eq!(state.snapshot().unwrap(), before);
        let original: serde_json::Value = serde_json::from_slice(&before).unwrap();
        for kind in 0..4 {
            let mut bad = original.clone();
            match kind {
                0 => bad["baselines"][0] = serde_json::json!(3),
                1 => bad["tables"][0][0]["entry"]["code"][0] = serde_json::json!(0.25),
                2 => bad["tables"][0][0]["entry"]["slot"] = serde_json::json!(10),
                _ => {
                    let duplicate = bad["tables"][0][0].clone();
                    bad["tables"][0].as_array_mut().unwrap().push(duplicate);
                }
            }
            assert!(EncodingState::from_snapshot(&serde_json::to_vec(&bad).unwrap()).is_err());
        }
    }
}
