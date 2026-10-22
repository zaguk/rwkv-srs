//! V5o's shared interleaved GPU backbone and resident public predictor.
//! The bounded snapshot evaluator remains qualification-only.

use std::collections::BTreeMap;

use crate::binary_model::BinaryModuleState;

use super::*;

mod prediction;
pub(crate) use prediction::V5oGpuPredictor;
mod replay;

pub(crate) struct InterleavedGpuBackbone {
    executor: BinaryGpuExecutor,
    pending_replay: Option<ResidentProcessCommit>,
}

#[cfg(any(test, feature = "v5o-qualification"))]
pub(crate) struct InterleavedGpuOutput {
    pub(crate) base_logits: Vec<f32>,
    pub(crate) next_states: [BTreeMap<i64, BinaryModuleState>; 5],
}

fn dense_id(key: &EntityKey, user: i64) -> Result<i64> {
    match *key {
        EntityKey::Card(id) | EntityKey::Deck(id) | EntityKey::Note(id) | EntityKey::Preset(id) => {
            Ok(id)
        }
        EntityKey::User => Ok(user),
    }
}

impl InterleavedGpuBackbone {
    // The encoded reference qualifier keeps its original FP32 contract.
    #[cfg(any(test, feature = "v5o-qualification"))]
    pub(crate) fn new(weights: &BinaryBackboneWeights) -> Result<Self> {
        Self::with_prediction_precision(weights, "f32")
    }

    fn new_for_prediction(
        weights: &BinaryBackboneWeights,
        state_precision: crate::state_precision::StatePrecision,
        requested_math: Option<super::super::gpu::PredictionMath>,
    ) -> Result<Self> {
        // Capture once; only observational mirrors/matrices may use FP16.
        // Processing scratch/math remain FP32; canonical card/note storage
        // independently follows the runtime's state_precision option.
        let precision = requested_math
            .is_none()
            .then(|| std::env::var_os("RWKV_SRS_V5O_GPU_PREDICTION_PRECISION"))
            .flatten();
        Self::with_runtime_precision(
            weights,
            precision
                .as_deref()
                .unwrap_or_else(|| std::ffi::OsStr::new("auto"))
                .to_str()
                .context("V5o prediction precision must be UTF-8")?,
            state_precision,
            requested_math,
        )
    }

    #[cfg(any(test, feature = "v5o-qualification"))]
    fn with_prediction_precision(weights: &BinaryBackboneWeights, precision: &str) -> Result<Self> {
        Self::with_runtime_precision(
            weights,
            precision,
            Default::default(),
            Some(super::super::gpu::PredictionMath::Fp32),
        )
    }

    fn with_runtime_precision(
        weights: &BinaryBackboneWeights,
        precision: &str,
        state_precision: crate::state_precision::StatePrecision,
        requested_math: Option<super::super::gpu::PredictionMath>,
    ) -> Result<Self> {
        let packed = PackedBinaryModel::from_backbone(weights, BinaryGpuArchitecture::V5o)?;
        let (state_policy, mut weight_policy) = prediction_precision(precision)?;
        // This independent policy only compresses prediction mirrors/matrices;
        // observational arithmetic is selected separately from canonical state.
        if weight_policy.allows_f16() && !packed.half_values.iter().all(|value| value.is_finite()) {
            ensure!(
                weight_policy != PredictionWeightPrecisionPolicy::F16,
                "V5o forced compact prediction requires finite FP16-packed weights"
            );
            weight_policy = PredictionWeightPrecisionPolicy::F32;
        }
        let executor = BinaryGpuExecutor::from_packed(
            packed,
            state_policy,
            weight_policy,
            None,
            false,
            state_precision,
            requested_math,
        )?;
        ensure!(
            executor.fused_prediction_pipeline.is_some(),
            "V5o fused predictor unavailable: {:?}",
            executor.fused_prediction_unavailable_reason
        );
        Ok(Self {
            executor,
            pending_replay: None,
        })
    }

    #[cfg(any(test, feature = "v5o-qualification"))]
    pub(crate) fn adapter_name(&self) -> &str {
        &self.executor.context.info.name
    }

    #[cfg(any(test, feature = "v5o-qualification"))]
    pub(crate) fn resident_scan_profile(&self) -> Result<(bool, u64, usize)> {
        Ok((
            self.executor.variable_row_scan,
            self.executor.profile.associative_scan_calls,
            configured_scan_chunk_reviews()?,
        ))
    }

    #[cfg(any(test, feature = "v5o-qualification"))]
    pub(crate) fn evaluate(
        &mut self,
        features: &[Vec<f32>],
        ids: &[[i64; 5]],
        commits: &[bool],
        state: &[BTreeMap<i64, BinaryModuleState>; 5],
        fused_prediction: bool,
    ) -> Result<InterleavedGpuOutput> {
        self.require_host_replay_state()?;
        let start = Instant::now();
        let count = features.len();
        ensure!(
            ids.len() == count && commits.len() == count,
            "V5o encoded GPU row counts differ"
        );
        if count == 0 {
            return Ok(InterleavedGpuOutput {
                base_logits: Vec::new(),
                next_states: std::array::from_fn(|_| BTreeMap::new()),
            });
        }
        ensure!(
            count <= BINARY_GPU_PORTABLE_BATCH_ROWS,
            "encoded qualification exceeds the bounded GPU transaction size"
        );
        let user = ids[0][4];
        ensure!(
            ids.iter().all(|row| row[4] == user),
            "V5o encoded GPU rows must route to one singleton user stream"
        );
        ensure!(
            !fused_prediction || commits.iter().all(|commit| !commit),
            "observational GPU execution cannot commit answer state"
        );
        ensure!(
            features
                .iter()
                .all(|row| row.len() == crate::v5o::weights::INPUT_WIDTH
                    && row.iter().all(|value| value.is_finite())),
            "V5o GPU requires finite 275-coordinate feature rows"
        );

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
        let batch = PreparedGpuBatch {
            rows,
            feature_values: features
                .iter()
                .flatten()
                .copied()
                .collect::<Vec<_>>()
                .into(),
            public_rows: count,
            output_count: count,
            feature_preparation_ns: 0,
        };
        let mut topologies = Vec::with_capacity(5);
        for stream in 0..5 {
            for row in ids {
                if let Some(state) = state[stream].get(&row[stream]) {
                    state.validate(self.executor.layer_counts[stream])?;
                }
            }
            // The bounded qualification route uploads a canonical snapshot.
            // Production will supply generation-checked resident arenas at
            // this same neural boundary rather than repeatedly using this.
            let topology = ModuleTopology::build_with_state(
                &batch.rows,
                stream,
                self.executor.layer_counts[stream],
                BinaryGpuBatchMode::Process,
                false,
                |key| {
                    let id = dense_id(key, user).ok()?;
                    state[stream].get(&id).map(|state| {
                        (
                            state.time_shift_by_layer.as_slice(),
                            state.wkv_by_layer.as_slice(),
                            state.channel_shift_by_layer.as_slice(),
                        )
                    })
                },
            )?;
            ensure!(
                topology.state_values.iter().all(|value| value.is_finite()),
                "V5o GPU input recurrent state is non-finite"
            );
            topologies.push(topology);
        }
        let topology_ns = start.elapsed().as_nanos();
        let mut prediction_cache = PredictionStateCacheCall::default();
        let cache_start = Instant::now();
        if fused_prediction {
            for topology in &topologies {
                let bytes = bytemuck::cast_slice(&topology.state_values);
                checked_storage_binding_size(
                    &self.executor.context,
                    bytes.len() as u64,
                    "V5o encoded prediction state",
                )?;
                prediction_cache
                    .buffers
                    .push(self.executor.context.create_buffer_init(
                        &wgpu::util::BufferInitDescriptor {
                            label: Some("rwkv-srs V5o encoded prediction state"),
                            contents: bytes,
                            usage: wgpu::BufferUsages::STORAGE,
                        },
                    )?);
                prediction_cache.upload_bytes += bytes.len() as u64;
            }
        }
        let mode = if fused_prediction {
            BinaryGpuBatchMode::Predict
        } else {
            BinaryGpuBatchMode::Process
        };
        let output = self.executor.execute_backbone(
            &batch,
            mode,
            topologies,
            None,
            prediction_cache,
            None,
            topology_ns,
            cache_start.elapsed().as_nanos(),
            start,
        )?;
        let mut next_states = std::array::from_fn(|_| BTreeMap::new());
        for (stream, successors) in output.states.into_iter().enumerate() {
            for (key, state) in successors {
                let id = dense_id(&key, user)?;
                // Only committed answers can introduce canonical successors.
                if ids
                    .iter()
                    .zip(commits)
                    .any(|(row, commit)| *commit && row[stream] == id)
                {
                    next_states[stream].insert(
                        id,
                        BinaryModuleState::from_parts(
                            state.time_x_shift_b1c_by_layer,
                            state.time_state_b1hkk_by_layer,
                            state.channel_state_b1c_by_layer,
                        )?,
                    );
                }
            }
        }
        Ok(InterleavedGpuOutput {
            base_logits: output
                .probabilities
                .into_iter()
                .map(|value| value as f32)
                .collect(),
            next_states,
        })
    }
}

fn prediction_precision(
    value: &str,
) -> Result<(
    PredictionStatePrecisionPolicy,
    PredictionWeightPrecisionPolicy,
)> {
    use PredictionStatePrecisionPolicy as State;
    use PredictionWeightPrecisionPolicy as Weight;
    match value {
        "auto" => Ok((State::Auto, Weight::Auto)),
        "f32" => Ok((State::F32, Weight::F32)),
        "f16-state" => Ok((State::F16, Weight::F32)),
        "f16-storage" => Ok((State::F16, Weight::F16)),
        _ => bail!(
            "RWKV_SRS_V5O_GPU_PREDICTION_PRECISION must be auto, f32, f16-state, or f16-storage"
        ),
    }
}

#[cfg(test)]
mod precision_tests {
    use super::*;

    #[test]
    fn v5o_prediction_policies_preserve_capability_fallback_and_strict_overrides() {
        use PredictionStatePrecisionPolicy as State;
        use PredictionWeightPrecisionPolicy as Weight;
        assert_eq!(
            prediction_precision("auto").unwrap(),
            (State::Auto, Weight::Auto)
        );
        assert_eq!(
            prediction_precision("auto")
                .unwrap()
                .0
                .attempts(false)
                .unwrap(),
            [PredictionStatePrecision::F32]
        );
        assert_eq!(
            prediction_precision("auto")
                .unwrap()
                .0
                .attempts(true)
                .unwrap(),
            [PredictionStatePrecision::F16, PredictionStatePrecision::F32]
        );
        assert_eq!(
            prediction_precision("f32").unwrap(),
            (State::F32, Weight::F32)
        );
        assert_eq!(
            prediction_precision("f16-state").unwrap(),
            (State::F16, Weight::F32)
        );
        assert_eq!(
            prediction_precision("f16-storage").unwrap(),
            (State::F16, Weight::F16)
        );
        assert!(prediction_precision("f16-math").is_err());
        assert!(prediction_precision("typo").is_err());
    }
}
