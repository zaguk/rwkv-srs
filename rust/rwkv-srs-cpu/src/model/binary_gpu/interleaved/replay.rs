//! V5o's resident neural replay boundary. Preparation only writes detached
//! successor buffers; explicit commit publishes their validated scatter. The
//! host snapshot is deliberately not refreshed between successful batches.
//!
//! The public V5o mutation journal owns the matching deterministic/compact
//! transaction and keeps this staged successor unpublished until commit.

use super::super::state_source::V5oGpuStateSource;
use super::*;

fn require_replay_scan(selected: bool, available: bool, reason: Option<&str>) -> Result<()> {
    ensure!(
        !selected || available,
        "V5o GPU processing requires the optional-query associative-scan shaders; \
         the conservative large-history fallback is not reproducible. Use CPU Fast. \
         Scan unavailable: {}",
        reason.unwrap_or("no compiled scan pipeline")
    );
    Ok(())
}

impl InterleavedGpuBackbone {
    pub(super) fn require_process_capability(&self) -> Result<()> {
        require_replay_scan(
            self.executor.variable_row_scan,
            self.executor.associative_scan.is_some(),
            self.executor.associative_scan_unavailable_reason.as_deref(),
        )
    }

    pub(super) fn resident_contains(&self, stream: usize, id: i64) -> bool {
        let key = match stream {
            0 => EntityKey::Card(id),
            1 => EntityKey::Deck(id),
            2 => EntityKey::Note(id),
            3 => EntityKey::Preset(id),
            _ => EntityKey::User,
        };
        self.executor.process_state_arenas[stream]
            .as_ref()
            .is_some_and(|arena| arena.location_by_key.contains_key(&key))
    }

    fn require_replay_idle(&self) -> Result<()> {
        ensure!(
            self.pending_replay.is_none(),
            "V5o GPU replay has a pending mutation; commit or abort it first"
        );
        self.executor.ensure_process_state_valid()
    }

    pub(super) fn require_host_replay_state(&self) -> Result<()> {
        self.require_replay_idle()?;
        ensure!(
            !self.executor.has_resident_process_state(),
            "V5o GPU replay must synchronize before observing host recurrent state"
        );
        Ok(())
    }

    /// The returned logits include both query and answer rows. In particular,
    /// state-only V5o replay must not elide queries: their corrected prediction
    /// advances compact innovation memory in chronological answer order.
    pub(crate) fn stage_resident_replay(
        &mut self,
        features: &[f32],
        ids: &[[i64; 5]],
        commits: &[bool],
        state: &[BTreeMap<i64, BinaryModuleState>; 5],
    ) -> Result<Vec<f32>> {
        self.stage_resident_replay_prepared(features, ids, commits, state, ids.len(), 0)
    }

    pub(super) fn stage_resident_replay_prepared(
        &mut self,
        features: &[f32],
        ids: &[[i64; 5]],
        commits: &[bool],
        state: &[BTreeMap<i64, BinaryModuleState>; 5],
        public_rows: usize,
        preparation_ns: u128,
    ) -> Result<Vec<f32>> {
        self.require_replay_idle()?;
        let start = Instant::now();
        let count = ids.len();
        ensure!(
            public_rows > 0 && public_rows <= count,
            "V5o GPU public row count differs from model rows"
        );
        ensure!(
            count > 0 && count <= BINARY_GPU_PORTABLE_BATCH_ROWS * 2,
            "V5o resident replay requires 1..={} model rows",
            BINARY_GPU_PORTABLE_BATCH_ROWS * 2
        );
        ensure!(commits.len() == count, "V5o GPU replay row counts differ");
        ensure!(
            features.len() == count * crate::v5o::weights::INPUT_WIDTH
                && features.iter().all(|value| value.is_finite()),
            "V5o GPU replay requires finite 275-coordinate feature rows"
        );
        ensure!(
            ids.iter().all(|row| row[4] == 0),
            "V5o GPU replay must use its singleton user stream"
        );
        self.require_process_capability()?;
        let rows: Vec<_> = ids
            .iter()
            .zip(commits)
            .enumerate()
            .map(|(index, (ids, commit))| ModelRow {
                ids: BinaryResolvedIds {
                    card_id: ids[0],
                    deck_id: ids[1],
                    note_id: ids[2],
                    preset_id: ids[3],
                },
                commit: *commit,
                output_slot: index as u32,
            })
            .collect();
        let source = V5oGpuStateSource {
            neural: state,
            generation: 0,
        };
        // A missing query state is an invalid causal input, not a zero-state
        // prediction. Prior committed GPU keys and earlier answers in this
        // batch are valid even when absent from the deferred CPU snapshot.
        let mut introduced: [std::collections::HashSet<EntityKey>; 5] =
            std::array::from_fn(|_| std::collections::HashSet::new());
        for row in &rows {
            for (stream, introduced) in introduced.iter_mut().enumerate() {
                let key = entity_key(row, stream)?;
                if row.commit {
                    introduced.insert(key);
                } else {
                    ensure!(
                        introduced.contains(&key)
                            || source.state_for_key(&key).is_some()
                            || self.executor.process_state_arenas[stream]
                                .as_ref()
                                .is_some_and(|arena| arena.location_by_key.contains_key(&key)),
                        "V5o GPU query requires initialized hierarchy state"
                    );
                }
            }
        }
        let batch = PreparedGpuBatch {
            rows,
            feature_values: features.into(),
            public_rows,
            output_count: count,
            feature_preparation_ns: preparation_ns + start.elapsed().as_nanos(),
        };
        let output =
            self.executor
                .execute(&source, &batch, BinaryGpuBatchMode::Process, true, None)?;
        ensure!(
            output.states.iter().all(Vec::is_empty),
            "resident V5o GPU replay unexpectedly returned host state"
        );
        self.pending_replay = Some(
            output
                .resident_commit
                .context("V5o GPU replay did not stage a resident successor")?,
        );
        Ok(output.probabilities.into_iter().map(|v| v as f32).collect())
    }

    /// No authoritative state changes before this point. A submission failure
    /// retains the shared executor's poison marker and must fail closed.
    pub(crate) fn commit_resident_replay(&mut self) -> Result<()> {
        self.executor.ensure_process_state_valid()?;
        let pending = self
            .pending_replay
            .as_ref()
            .context("V5o GPU replay has no pending mutation")?;
        self.executor.commit_resident_process(pending)?;
        self.pending_replay = None;
        Ok(())
    }

    /// Cancelling an uncommitted batch drops only its detached successors.
    /// Never clear a poison marker from a partially submitted scatter.
    pub(crate) fn abort_resident_replay(&mut self) -> Result<()> {
        self.pending_replay = None;
        self.executor.ensure_process_state_valid()
    }

    pub(crate) fn synchronize_resident_replay(
        &mut self,
        state: &mut [BTreeMap<i64, BinaryModuleState>; 5],
    ) -> Result<()> {
        self.require_replay_idle()?;
        if !self.executor.has_resident_process_state() {
            return Ok(());
        }
        let start = Instant::now();
        let readback = self.executor.read_resident_process_state()?;
        let mut pending: [BTreeMap<i64, BinaryModuleState>; 5] =
            std::array::from_fn(|_| BTreeMap::new());
        for (key, flat) in readback.states {
            let stream = match key {
                EntityKey::Card(_) => 0,
                EntityKey::Deck(_) => 1,
                EntityKey::Note(_) => 2,
                EntityKey::Preset(_) => 3,
                EntityKey::User => 4,
            };
            let id = dense_id(&key, 0)?;
            let value = flat.materialize()?;
            pending[stream].insert(
                id,
                BinaryModuleState::from_parts(
                    value.time_x_shift_b1c_by_layer,
                    value.time_state_b1hkk_by_layer,
                    value.channel_state_b1c_by_layer,
                )?,
            );
        }
        // Readback, finite checks and tensor construction all completed. An
        // error above neither changes host maps nor discards device state.
        for (host, successors) in state.iter_mut().zip(pending) {
            host.extend(successors);
        }
        self.executor
            .finish_resident_process_sync(readback.bytes, start);
        Ok(())
    }

    #[cfg(any(test, feature = "v5o-qualification"))]
    pub(crate) fn synchronize_resident_replay_checked(
        &mut self,
        state: &mut [BTreeMap<i64, BinaryModuleState>; 5],
    ) -> Result<()> {
        self.require_replay_idle()?;
        let expected = self.executor.read_resident_process_state()?;
        self.synchronize_resident_replay(state)?;
        let source = V5oGpuStateSource {
            neural: state,
            generation: 0,
        };
        for (key, flat) in expected.states {
            let actual = source
                .state_for_key(&key)
                .context("synchronized GPU state is missing an identity")?;
            let (time, wkv, channel) = actual.layers();
            let mut values: Vec<f32> = Vec::with_capacity(flat.values().len());
            for ((time, wkv), channel) in time.iter().zip(wkv).zip(channel) {
                for tensor in [time, wkv, channel] {
                    values.extend(crate::ops::f32_tensor_data(tensor)?.as_slice()?);
                }
            }
            ensure!(
                values.len() == flat.values().len()
                    && values
                        .iter()
                        .zip(flat.values().iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                "GPU-to-CPU synchronization changed recurrent bytes for {key:?}"
            );
        }
        Ok(())
    }

    pub(crate) fn resident_replay_transfer_bytes(&self) -> (u64, u64, u64) {
        let profile = &self.executor.profile;
        (
            profile.last_state_upload_bytes,
            profile.last_state_readback_bytes,
            profile.resident_process_sync_bytes,
        )
    }
}

#[cfg(test)]
mod tests;
