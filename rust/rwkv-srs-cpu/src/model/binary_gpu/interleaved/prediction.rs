//! Fully resident, buffer-sharded V5o observational prediction. Each partition
//! reuses binary model's exact-membership arena and slot-plan implementation, while all
//! partitions share one device, shader set and immutable weight allocation.

use std::ops::Range;

use super::super::state_source::V5oGpuStateSource;
use super::*;
use crate::v5o::{
    runtime::{GpuQueryRows, RuntimeState},
    V5oOracle,
};

#[derive(Default)]
struct Partition {
    arenas: [Option<PredictionStateArena>; 5],
    slots: Option<PredictionSlotCache>,
}

impl Partition {
    fn bytes(&self) -> u64 {
        self.arenas
            .iter()
            .flatten()
            .map(PredictionStateArena::resident_bytes)
            .sum()
    }
}

/// Restore the executor's empty active slot even after an ordinary error or
/// unwind. Prepared executions retain their own shared GPU-buffer handles.
struct ActivePartition<'a> {
    executor: &'a mut BinaryGpuExecutor,
    partition: &'a mut Partition,
}

impl<'a> ActivePartition<'a> {
    fn new(executor: &'a mut BinaryGpuExecutor, partition: &'a mut Partition) -> Self {
        std::mem::swap(&mut executor.prediction_state_arenas, &mut partition.arenas);
        std::mem::swap(&mut executor.prediction_slot_cache, &mut partition.slots);
        Self {
            executor,
            partition,
        }
    }
}

impl Drop for ActivePartition<'_> {
    fn drop(&mut self) {
        std::mem::swap(
            &mut self.executor.prediction_state_arenas,
            &mut self.partition.arenas,
        );
        std::mem::swap(
            &mut self.executor.prediction_slot_cache,
            &mut self.partition.slots,
        );
    }
}

pub(crate) struct V5oGpuPredictor {
    backbone: InterleavedGpuBackbone,
    partitions: Vec<Partition>,
    generation: Option<(u64, u64)>,
    process_owner: Option<u64>,
    limit: Option<u64>,
    allow_streaming: bool,
    partition_rows: usize,
    public_calls: u64,
    last_rows: usize,
    last_resident_bytes: u64,
    high_water_bytes: u64,
    last_reservation_ns: u128,
    last_reservation_upload_bytes: u64,
    last_streaming: bool,
    streaming_calls: u64,
    compact_correction_ns: u128,
    last_compact_correction_ns: u128,
    compact_update_ns: u128,
    last_compact_update_ns: u128,
    last_process_returns_predictions: bool,
    #[cfg(test)]
    fail_at_partition: Option<usize>,
}

fn model_rows(ids: &[[i64; 5]]) -> Result<Vec<ModelRow>> {
    ids.iter()
        .enumerate()
        .map(|(index, ids)| {
            ensure!(
                ids[4] == 0,
                "V5o prediction must use its singleton user stream"
            );
            Ok(ModelRow {
                ids: BinaryResolvedIds {
                    card_id: ids[0],
                    deck_id: ids[1],
                    note_id: ids[2],
                    preset_id: ids[3],
                },
                commit: false,
                output_slot: u32::try_from(index)
                    .context("V5o prediction row count exceeds u32")?,
            })
        })
        .collect()
}

fn partition_capacity(
    binding_bytes: u64,
    depths: [usize; 5],
    precision: PredictionStatePrecision,
) -> Result<usize> {
    let entry_bytes = depths
        .into_iter()
        .max()
        .unwrap_or(0)
        .checked_mul(FLAT_STATE_LAYER_ELEMENTS * precision.element_bytes())
        .context("V5o prediction state stride overflow")?;
    ensure!(entry_bytes > 0, "V5o GPU has no recurrent layers");
    let slots = usize::try_from(binding_bytes / entry_bytes as u64).unwrap_or(usize::MAX);
    ensure!(
        slots >= 2,
        "V5o prediction shard cannot hold one recurrent identity and its zero slot"
    );
    Ok(slots.saturating_sub(1 + (slots / 8).min(256)).max(1))
}

impl V5oGpuPredictor {
    #[cfg(any(test, feature = "v5o-qualification"))]
    pub(crate) fn adapter_name(&self) -> &str {
        self.backbone.adapter_name()
    }

    pub(crate) fn require_process_capability(&self) -> Result<()> {
        self.backbone.require_process_capability()
    }

    #[cfg(test)]
    pub(crate) fn fail_replay_scan_for_test(&mut self) {
        self.backbone.executor.variable_row_scan = true;
        self.backbone.executor.associative_scan = None;
        self.backbone.executor.associative_scan_unavailable_reason =
            Some("injected scan compilation failure".into());
    }

    pub(crate) fn validate_replay_owner(&self, state: &RuntimeState) -> Result<()> {
        self.backbone.executor.ensure_process_state_valid()?;
        ensure!(
            !self.backbone.executor.has_resident_process_state()
                || self.process_owner == Some(state.gpu_generation().0),
            "V5o resident GPU state belongs to another runtime"
        );
        ensure!(
            !state.neural_is_deferred()
                || self.backbone.executor.has_resident_process_state()
                || self.backbone.pending_replay.is_some(),
            "V5o deferred recurrent state has lost its GPU arena"
        );
        Ok(())
    }

    pub(crate) fn replay_contains(&self, stream: usize, id: i64) -> bool {
        self.backbone.resident_contains(stream, id)
    }

    pub(crate) fn stage_replay(
        &mut self,
        state: &RuntimeState,
        rows: &[crate::model::InterleavedReplayInput<275>],
        preparation_ns: u128,
    ) -> Result<Vec<(Option<f32>, f32)>> {
        self.validate_replay_owner(state)?;
        if !self.partitions.is_empty() {
            self.discard()?;
        }
        let pack_start = Instant::now();
        let count = rows
            .iter()
            .map(|row| 1 + usize::from(row.query.is_some()))
            .sum::<usize>();
        let mut features = Vec::with_capacity(count * 275);
        let mut ids = Vec::with_capacity(count);
        let mut commits = Vec::with_capacity(count);
        for row in rows {
            if let Some(query) = &row.query {
                features.extend_from_slice(query);
                ids.push(row.ids);
                commits.push(false);
            }
            features.extend_from_slice(&row.answer);
            ids.push(row.ids);
            commits.push(true);
        }
        let logits = self.backbone.stage_resident_replay_prepared(
            &features,
            &ids,
            &commits,
            state.gpu_neural(),
            rows.len(),
            preparation_ns + pack_start.elapsed().as_nanos(),
        )?;
        self.process_owner = Some(state.gpu_generation().0);
        let mut logits = logits.into_iter();
        Ok(rows
            .iter()
            .map(|row| {
                let query = row
                    .query
                    .as_ref()
                    .map(|_| logits.next().expect("validated GPU output length"));
                (query, logits.next().expect("validated GPU output length"))
            })
            .collect())
    }

    pub(crate) fn commit_replay(&mut self) -> Result<()> {
        self.backbone.commit_resident_replay()
    }

    pub(crate) fn record_compact_update(&mut self, elapsed: u128, output: bool) {
        self.last_compact_update_ns = elapsed;
        self.compact_update_ns += elapsed;
        self.last_process_returns_predictions = output;
    }

    pub(crate) fn abort_replay(&mut self) -> Result<()> {
        self.backbone.abort_resident_replay()
    }

    pub(crate) fn replay_poisoned(&self) -> bool {
        self.backbone.executor.process_state_poisoned
    }

    pub(crate) fn synchronize_replay(&mut self, state: &mut RuntimeState) -> Result<()> {
        self.validate_replay_owner(state)?;
        state.synchronize_neural(|neural| self.backbone.synchronize_resident_replay(neural))?;
        self.process_owner = None;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn new(
        model: &V5oOracle,
        limit: Option<u64>,
        allow_streaming: bool,
    ) -> Result<Self> {
        Self::with_state_precision(model, limit, allow_streaming, Default::default(), None)
    }

    pub(crate) fn with_state_precision(
        model: &V5oOracle,
        limit: Option<u64>,
        allow_streaming: bool,
        state_precision: crate::state_precision::StatePrecision,
        requested_math: Option<crate::model::gpu::PredictionMath>,
    ) -> Result<Self> {
        let backbone = InterleavedGpuBackbone::new_for_prediction(
            &model.weights.backbone,
            state_precision,
            requested_math,
        )?;
        let context = &backbone.executor.context;
        let mut binding_bytes = context
            .limits
            .max_storage_buffer_binding_size
            .min(context.limits.max_buffer_size);
        // Diagnostic override exercises shard boundaries without multi-GiB
        // fixtures. It cannot increase the adapter's actual binding ceiling.
        if let Some(value) = std::env::var_os("RWKV_SRS_V5O_GPU_PREDICTION_SHARD_LIMIT_BYTES") {
            let value: u64 = value
                .to_str()
                .context("V5o shard limit must be UTF-8")?
                .parse()
                .context("V5o shard limit must be a positive integer")?;
            ensure!(value > 0, "V5o shard limit must be positive");
            binding_bytes = binding_bytes.min(value);
        }
        let partition_rows = partition_capacity(
            binding_bytes,
            backbone.executor.layer_counts,
            backbone.executor.prediction_state_precision,
        )?;
        Ok(Self {
            backbone,
            partitions: Vec::new(),
            generation: None,
            process_owner: None,
            limit,
            allow_streaming,
            partition_rows,
            public_calls: 0,
            last_rows: 0,
            last_resident_bytes: 0,
            high_water_bytes: 0,
            last_reservation_ns: 0,
            last_reservation_upload_bytes: 0,
            last_streaming: false,
            streaming_calls: 0,
            compact_correction_ns: 0,
            last_compact_correction_ns: 0,
            compact_update_ns: 0,
            last_compact_update_ns: 0,
            last_process_returns_predictions: false,
            #[cfg(test)]
            fail_at_partition: None,
        })
    }

    fn allocated_bytes(&self) -> u64 {
        self.partitions.iter().map(Partition::bytes).sum()
    }

    fn discard(&mut self) -> Result<()> {
        self.partitions.clear();
        self.last_resident_bytes = 0;
        self.backbone.executor.invalidate_prediction_state();
        self.backbone
            .executor
            .context
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("V5o prediction cache destruction failed")?;
        Ok(())
    }

    fn planned_bytes(&self, source: &V5oGpuStateSource<'_>, rows: &[ModelRow]) -> Result<u64> {
        let topologies = (0..5)
            .map(|stream| {
                ModuleTopology::build(
                    source,
                    rows,
                    stream,
                    self.backbone.executor.layer_counts[stream],
                    BinaryGpuBatchMode::Predict,
                    false,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        self.backbone
            .executor
            .planned_prediction_state_bytes(source, &topologies)
    }

    fn reserve(
        &mut self,
        source: &V5oGpuStateSource<'_>,
        rows: &[ModelRow],
        ranges: &[Range<usize>],
    ) -> Result<Vec<ReservedPredictionExecution>> {
        self.partitions.truncate(ranges.len());
        self.partitions
            .resize_with(ranges.len(), Partition::default);
        let mut executions = Vec::with_capacity(ranges.len());
        for (index, range) in ranges.iter().enumerate() {
            let other_bytes = self
                .allocated_bytes()
                .saturating_sub(self.partitions[index].bytes());
            let executor = &mut self.backbone.executor;
            executor.prediction_state_limit_bytes =
                self.limit.map(|limit| limit.saturating_sub(other_bytes));
            executor.allow_prediction_state_streaming = false;
            {
                let active = ActivePartition::new(executor, &mut self.partitions[index]);
                let reservation = active
                    .executor
                    .reserve_prediction_membership(source, &rows[range.clone()])?;
                ensure!(
                    reservation.complete,
                    "V5o resident partition unexpectedly selected streaming"
                );
                executions.push(
                    reservation
                        .execution
                        .context("V5o resident partition has no execution plan")?,
                );
            }
            self.last_reservation_upload_bytes += executor
                .profile
                .last_prediction_state_reservation_upload_bytes;
        }
        ensure!(
            self.limit
                .is_none_or(|limit| self.allocated_bytes() <= limit),
            "V5o prediction partitions exceed the configured total state budget"
        );
        self.high_water_bytes = self.high_water_bytes.max(self.allocated_bytes());
        Ok(executions)
    }

    fn dispatch(
        &mut self,
        rows: &[ModelRow],
        features: &[f32],
        execution: ReservedPredictionExecution,
        feature_preparation_ns: u128,
        requested_rows: usize,
    ) -> Result<Vec<f32>> {
        let slots = execution
            .state_slots
            .context("V5o fused prediction requires a prepared slot plan")?;
        let width = crate::v5o::weights::INPUT_WIDTH;
        let borrow_features = gpu_env_flag("RWKV_SRS_V5O_GPU_BORROW_PREPARED_FEATURES", true)?;
        let dispatch_rows =
            self.backbone
                .executor
                .prediction_dispatch_rows(requested_rows, rows.len(), true);
        let mut logits = Vec::with_capacity(rows.len());
        for start in (0..rows.len()).step_by(dispatch_rows) {
            let end = (start + dispatch_rows).min(rows.len());
            let mut dispatched = rows[start..end].to_vec();
            for (index, row) in dispatched.iter_mut().enumerate() {
                row.output_slot = index as u32;
            }
            let batch = PreparedGpuBatch {
                rows: dispatched,
                // Buffer initialization consumes the slice synchronously; the
                // immutable prepared query outlives this entire dispatch.
                feature_values: if borrow_features {
                    Cow::Borrowed(&features[start * width..end * width])
                } else {
                    Cow::Owned(features[start * width..end * width].to_vec())
                },
                public_rows: end - start,
                output_count: end - start,
                feature_preparation_ns: if start == 0 {
                    feature_preparation_ns
                } else {
                    0
                },
            };
            let state_slots = if start == 0 && end == rows.len() {
                Arc::clone(&slots)
            } else {
                Arc::from(slots[start * 5..end * 5].to_vec())
            };
            let cache = PredictionStateCacheCall {
                buffers: execution.cache.buffers.clone(),
                resident_bytes: execution.cache.resident_bytes,
                ..Default::default()
            };
            let output = self.backbone.executor.execute_backbone(
                &batch,
                BinaryGpuBatchMode::Predict,
                Vec::new(),
                None,
                cache,
                Some(state_slots),
                0,
                0,
                Instant::now(),
            )?;
            logits.extend(output.probabilities.into_iter().map(|value| value as f32));
        }
        Ok(logits)
    }

    fn stream(
        &mut self,
        source: &V5oGpuStateSource<'_>,
        rows: &[ModelRow],
        features: &[f32],
        batch_size: usize,
        preparation_ns: u128,
    ) -> Result<Vec<f32>> {
        self.discard()?;
        self.last_streaming = true;
        self.streaming_calls += 1;
        let mut result = Vec::with_capacity(rows.len());
        let mut start = 0;
        while start < rows.len() {
            let mut count = batch_size
                .min(BINARY_GPU_PORTABLE_BATCH_ROWS)
                .min(self.partition_rows)
                .min(rows.len() - start);
            if let Some(limit) = self.limit {
                while self.planned_bytes(source, &rows[start..start + count])? > limit {
                    ensure!(
                        count > 1,
                        "V5o prediction state budget cannot hold even one streaming row"
                    );
                    count = (count / 2).max(1);
                }
            }
            let start_reservation = Instant::now();
            let execution = self
                .reserve(source, &rows[start..start + count], &[0..count])?
                .pop()
                .expect("one streaming partition");
            self.last_reservation_ns += start_reservation.elapsed().as_nanos();
            let width = crate::v5o::weights::INPUT_WIDTH;
            result.extend(self.dispatch(
                &rows[start..start + count],
                &features[start * width..(start + count) * width],
                execution,
                if start == 0 { preparation_ns } else { 0 },
                batch_size,
            )?);
            start += count;
            self.discard()?;
        }
        Ok(result)
    }

    pub(crate) fn predict(
        &mut self,
        model: &V5oOracle,
        state: &RuntimeState,
        prepared: GpuQueryRows,
        batch_size: usize,
        preparation_ns: u128,
    ) -> Result<Vec<f32>> {
        self.backbone.require_host_replay_state()?;
        state.require_host_neural()?;
        ensure!(batch_size > 0, "V5o prediction batch_size must be positive");
        if prepared.ids.is_empty() {
            return Ok(Vec::new());
        }
        if self.generation != Some(state.gpu_generation()) {
            self.discard()?;
        }
        self.generation = Some(state.gpu_generation());
        let source = V5oGpuStateSource {
            neural: state.gpu_neural(),
            generation: state.gpu_generation().1,
        };
        let rows = model_rows(&prepared.ids)?;
        self.last_streaming = false;
        self.last_reservation_upload_bytes = 0;
        self.last_reservation_ns = 0;
        let ranges: Vec<_> = (0..rows.len())
            .step_by(self.partition_rows)
            .map(|start| start..(start + self.partition_rows).min(rows.len()))
            .collect();
        let reservation_start = Instant::now();
        // Default complete residency needs no additional full topology walk:
        // the per-binding partition sizing and arena planner already check it.
        let planned = if self.limit.is_some() {
            ranges
                .iter()
                .map(|range| self.planned_bytes(&source, &rows[range.clone()]))
                .try_fold(0u64, |total, value| {
                    total
                        .checked_add(value?)
                        .context("V5o prediction budget overflow")
                })?
        } else {
            0
        };
        let over_budget = self.limit.is_some_and(|limit| planned > limit);
        ensure!(!over_budget || self.allow_streaming,
            "V5o prediction's complete membership requires {planned} resident state bytes, exceeding the configured prediction-state limit; increase gpu_prediction_state_limit_bytes, request a CPU fallback, or explicitly enable allow_gpu_prediction_state_streaming");
        let logits = if over_budget {
            self.stream(
                &source,
                &rows,
                &prepared.features,
                batch_size,
                preparation_ns,
            )?
        } else {
            let executions = match self.reserve(&source, &rows, &ranges) {
                Ok(executions) => Ok(executions),
                Err(error) => {
                    // No canonical state was mutated. Drop all obsolete
                    // partitions before one exact replacement attempt.
                    self.discard()?;
                    self.reserve(&source, &rows, &ranges).map_err(|retry| {
                        retry.context(format!("V5o prediction reservation retry after {error}"))
                    })
                }
            };
            match executions {
                Ok(executions) => {
                    self.last_reservation_ns = reservation_start.elapsed().as_nanos();
                    let mut logits = Vec::with_capacity(rows.len());
                    for (index, (range, execution)) in ranges.iter().zip(executions).enumerate() {
                        #[cfg(test)]
                        if self.fail_at_partition == Some(index) {
                            self.fail_at_partition = None;
                            inject_failure_after_next_binary_gpu_execute();
                        }
                        let width = crate::v5o::weights::INPUT_WIDTH;
                        logits.extend(self.dispatch(
                            &rows[range.clone()],
                            &prepared.features[range.start * width..range.end * width],
                            execution,
                            if index == 0 { preparation_ns } else { 0 },
                            batch_size,
                        )?);
                    }
                    logits
                }
                Err(error) if self.allow_streaming && is_gpu_out_of_memory(&error) => self.stream(
                    &source,
                    &rows,
                    &prepared.features,
                    batch_size,
                    preparation_ns,
                )?,
                Err(error) => return Err(error),
            }
        };
        self.last_rows = prepared.ids.len();
        self.public_calls += 1;
        self.last_resident_bytes = self.allocated_bytes();
        self.high_water_bytes = self.high_water_bytes.max(self.last_resident_bytes);
        let correction_start = Instant::now();
        let corrected = state.correct_gpu_logits(model, &prepared.ids, logits)?;
        self.last_compact_correction_ns = correction_start.elapsed().as_nanos();
        self.compact_correction_ns += self.last_compact_correction_ns;
        Ok(corrected)
    }

    pub(crate) fn patch(
        &mut self,
        state: &RuntimeState,
        touched: Option<[Vec<i64>; 5]>,
    ) -> Result<()> {
        self.backbone.require_host_replay_state()?;
        state.require_host_neural()?;
        let generation = state.gpu_generation();
        if self
            .generation
            .is_none_or(|previous| previous.0 != generation.0)
            || touched.is_none()
        {
            self.discard()?;
            self.generation = Some(generation);
            return Ok(());
        }
        let source = V5oGpuStateSource {
            neural: state.gpu_neural(),
            generation: generation.1,
        };
        let start = Instant::now();
        let mut upload_bytes = 0u64;
        for partition in &mut self.partitions {
            for (stream, ids) in touched.as_ref().unwrap().iter().enumerate() {
                if let Some(arena) = partition.arenas[stream].as_mut() {
                    for id in ids {
                        let key = match stream {
                            0 => EntityKey::Card(*id),
                            1 => EntityKey::Deck(*id),
                            2 => EntityKey::Note(*id),
                            3 => EntityKey::Preset(*id),
                            _ => EntityKey::User,
                        };
                        if source.state_for_key(&key).is_none() {
                            partition.slots = None;
                        }
                        upload_bytes += arena.restore_after_undo(
                            &self.backbone.executor.context,
                            &source,
                            &key,
                        )?;
                    }
                    arena.generation = generation.1;
                }
            }
        }
        let profile = &mut self.backbone.executor.profile;
        profile.prediction_state_patch_upload_bytes += upload_bytes;
        profile.last_prediction_state_patch_upload_bytes = upload_bytes;
        profile.last_prediction_state_patch_ns = start.elapsed().as_nanos();
        profile.prediction_state_patch_ns += profile.last_prediction_state_patch_ns;
        self.generation = Some(generation);
        Ok(())
    }

    pub(crate) fn profile(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let dict = self.backbone.executor.profile_pydict(py)?;
        let value = dict.bind(py);
        value.set_item("resident_process_state_enabled", true)?;
        value.set_item("compact_update_ns", self.compact_update_ns)?;
        value.set_item("last_compact_update_ns", self.last_compact_update_ns)?;
        value.set_item(
            "last_process_returns_predictions",
            self.last_process_returns_predictions,
        )?;
        value.set_item("public_prediction_calls", self.public_calls)?;
        value.set_item("compact_correction_ns", self.compact_correction_ns)?;
        value.set_item(
            "last_compact_correction_ns",
            self.last_compact_correction_ns,
        )?;
        value.set_item(
            "fused_prediction_workgroup_storage_bytes",
            crate::gpu::v5o_workgroup_storage_bytes(
                self.backbone.executor.private_prediction_carry,
                self.backbone.executor.reuse_feature_scratch,
            ),
        )?;
        value.set_item(
            "private_prediction_carry",
            self.backbone.executor.private_prediction_carry,
        )?;
        value.set_item(
            "reuse_feature_scratch",
            self.backbone.executor.reuse_feature_scratch,
        )?;
        if self.backbone.executor.profile.last_mode == BinaryGpuBatchMode::Predict.name() {
            value.set_item("last_rows", self.last_rows)?;
        }
        value.set_item("prediction_partition_count", self.partitions.len())?;
        value.set_item("maximum_prediction_partition_rows", self.partition_rows)?;
        value.set_item(
            "last_prediction_state_resident_bytes",
            self.last_resident_bytes,
        )?;
        value.set_item(
            "prediction_state_resident_high_water_bytes",
            self.high_water_bytes,
        )?;
        // Replacement arenas drop obsolete buffers before allocation. Include
        // every shard, not just the last active partition's shared profile.
        value.set_item(
            "prediction_state_allocation_high_water_bytes",
            self.high_water_bytes,
        )?;
        value.set_item(
            "last_prediction_state_reservation_ns",
            self.last_reservation_ns,
        )?;
        value.set_item(
            "last_prediction_state_reservation_upload_bytes",
            self.last_reservation_upload_bytes,
        )?;
        value.set_item("last_prediction_state_streaming", self.last_streaming)?;
        value.set_item("prediction_state_streaming_calls", self.streaming_calls)?;
        value.set_item(
            "last_prediction_state_streaming_reason",
            self.last_streaming
                .then_some("complete V5o membership exceeded the configured budget or allocation"),
        )?;
        value.set_item("prediction_state_limit_bytes", self.limit)?;
        value.set_item("allow_prediction_state_streaming", self.allow_streaming)?;
        value.set_item(
            "prediction_state_overflow_policy",
            if self.allow_streaming {
                "stream"
            } else {
                "error"
            },
        )?;
        Ok(dict)
    }

    pub(crate) fn synchronize(&self) -> Result<u128> {
        let start = Instant::now();
        self.backbone
            .executor
            .context
            .device
            .poll(wgpu::PollType::wait_indefinitely())?;
        Ok(start.elapsed().as_nanos())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shard_capacity_respects_the_largest_possible_typed_entity() {
        for precision in [PredictionStatePrecision::F32, PredictionStatePrecision::F16] {
            let entry = (4 * FLAT_STATE_LAYER_ELEMENTS * precision.element_bytes()) as u64;
            assert!(partition_capacity(entry, [3, 4, 2, 3, 4], precision).is_err());
            assert_eq!(
                partition_capacity(entry * 2, [3, 4, 2, 3, 4], precision).unwrap(),
                1
            );
            for limit in [128 << 20, 2 << 30] {
                let rows = partition_capacity(limit, [3, 4, 2, 3, 4], precision).unwrap();
                assert!((rows as u64 + 1) * entry <= limit);
                assert!(rows > 1_024);
            }
        }
    }

    #[test]
    fn failed_later_partition_never_publishes_a_prediction_or_mutates_state() {
        use crate::v5o::{
            runtime::{Answer, Query},
            CardMetadata,
        };
        let _guard = crate::gpu::gpu_test_guard();
        let model = V5oOracle {
            weights: crate::v5o::weights::fabricated_weights(),
        };
        let mut predictor = match V5oGpuPredictor::new(&model, None, false) {
            Ok(value) => value,
            Err(error) if error.to_string().contains("no hardware GPU adapter") => return,
            Err(error) => panic!("available V5o GPU failed initialization: {error:#}"),
        };
        predictor.partition_rows = 2;
        let mut state = RuntimeState::causal(&model, 17, 0).unwrap();
        let queries: Vec<_> = (1..=4)
            .map(|card_id| Query {
                card_id,
                target_timestamp_ms: 20000,
            })
            .collect();
        for query in &queries {
            let card_id = query.card_id;
            let metadata = CardMetadata {
                card_id,
                note_id: Some(card_id),
                deck_id: Some(20),
                preset_id: Some(30),
                card_creation_ms: Some(1000 + card_id),
            };
            let answer = Answer {
                card_id,
                review_id: 5000 + card_id * 1000,
                start_ms: 4000 + card_id * 1000,
                finish_ms: 5000 + card_id * 1000,
                source_ordinal: card_id,
                rating: 3,
                duration_ms: 1000,
                is_original_first_review: true,
                scheduler_state: None,
            };
            let prepared = state.prepare_answer_for(&model, metadata, answer).unwrap();
            state.publish(prepared).unwrap();
        }
        let before = state.diagnostic_snapshot().unwrap();
        predictor.fail_at_partition = Some(1);
        let error = predictor
            .predict(
                &model,
                &state,
                state.prepare_gpu_queries(&model, &queries).unwrap(),
                1024,
                0,
            )
            .unwrap_err();
        assert!(error.to_string().contains("injected"));
        assert_eq!(predictor.public_calls, 0);
        assert_eq!(state.diagnostic_snapshot().unwrap(), before);
        let actual = predictor
            .predict(
                &model,
                &state,
                state.prepare_gpu_queries(&model, &queries).unwrap(),
                1024,
                0,
            )
            .unwrap();
        assert_eq!(actual.len(), queries.len());
        let oracle = state.predict_many(&model, &queries, 4).unwrap();
        for (actual, expected) in actual.iter().zip(oracle) {
            assert!((actual - expected.probability).abs() <= 2e-6);
        }
        assert_eq!(state.diagnostic_snapshot().unwrap(), before);
        let restored = RuntimeState::from_diagnostic_snapshot(&model, &before).unwrap();
        assert_ne!(state.gpu_generation().0, restored.gpu_generation().0);
        assert_eq!(
            actual,
            predictor
                .predict(
                    &model,
                    &restored,
                    restored.prepare_gpu_queries(&model, &queries).unwrap(),
                    1024,
                    0
                )
                .unwrap()
        );
        assert!(predictor.last_reservation_upload_bytes > 0);
    }
}
