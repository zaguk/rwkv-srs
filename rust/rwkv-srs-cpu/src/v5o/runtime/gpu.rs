//! Observational preparation/correction for the resident GPU predictor.

use super::*;
use rayon::prelude::*;

#[derive(Debug)]
pub(crate) struct GpuQueryRows {
    pub(crate) features: Vec<f32>,
    pub(crate) ids: Vec<[i64; STREAMS]>,
}

impl RuntimeState {
    pub(crate) fn neural_is_deferred(&self) -> bool {
        self.neural_deferred
    }

    pub(crate) fn finish_gpu_publication(&mut self) {
        // The batch journal is for unpublished rollback only. A successful
        // device scatter makes it stale, just as a subsequent answer would.
        self.epoch = self.epoch.wrapping_add(1);
        self.head = self.epoch;
    }

    pub(crate) fn synchronize_neural(
        &mut self,
        synchronize: impl FnOnce(
            &mut [std::collections::BTreeMap<i64, ModuleState>; STREAMS],
        ) -> Result<()>,
    ) -> Result<()> {
        synchronize(&mut self.learned.neural)?;
        self.neural_deferred = false;
        Ok(())
    }

    pub(crate) fn gpu_generation(&self) -> (u64, u64) {
        (self.owner, self.epoch)
    }

    pub(crate) fn gpu_neural(&self) -> &[std::collections::BTreeMap<i64, ModuleState>; STREAMS] {
        &self.learned.neural
    }

    pub(crate) fn prepare_gpu_queries(
        &self,
        model: &V5oOracle,
        queries: &[Query],
    ) -> Result<GpuQueryRows> {
        self.check_model(model)?;
        let direct = match std::env::var("RWKV_SRS_V5O_GPU_FLAT_PREPARATION") {
            Err(std::env::VarError::NotPresent) => true,
            Ok(value)
                if matches!(
                    value.trim().to_ascii_lowercase().as_str(),
                    "" | "1" | "true" | "yes" | "on"
                ) =>
            {
                true
            }
            Ok(value)
                if matches!(
                    value.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off"
                ) =>
            {
                false
            }
            _ => bail!("RWKV_SRS_V5O_GPU_FLAT_PREPARATION must be a boolean flag"),
        };
        if direct {
            self.prepare_gpu_queries_flat(queries)
        } else {
            self.prepare_gpu_queries_collected(queries)
        }
    }

    fn prepare_gpu_queries_flat(&self, queries: &[Query]) -> Result<GpuQueryRows> {
        let count = queries
            .len()
            .checked_mul(INPUT_WIDTH)
            .ok_or_else(|| anyhow::anyhow!("V5o GPU feature count overflow"))?;
        let mut rows = GpuQueryRows {
            features: vec![0.0; count],
            ids: vec![[0; STREAMS]; queries.len()],
        };
        let prepare =
            |((features, ids), query): ((&mut [f32], &mut [i64; STREAMS]), &Query)| -> Result<()> {
                let (values, identity) = self.query_features(*query)?;
                features.copy_from_slice(&values);
                *ids = identity.state_ids;
                Ok(())
            };
        // Retain only compact status values in input order, not another full
        // 275-coordinate feature/identity array. Ordered error publication is
        // identical to the collected control even with parallel preparation.
        if queries.len() >= 256 {
            let results: Vec<_> = rows
                .features
                .par_chunks_mut(INPUT_WIDTH)
                .zip(rows.ids.par_iter_mut())
                .zip(queries.par_iter())
                .map(prepare)
                .collect();
            for result in results {
                result?;
            }
        } else {
            for row in rows
                .features
                .chunks_mut(INPUT_WIDTH)
                .zip(&mut rows.ids)
                .zip(queries)
            {
                prepare(row)?;
            }
        }
        Ok(rows)
    }

    fn prepare_gpu_queries_collected(&self, queries: &[Query]) -> Result<GpuQueryRows> {
        let prepare = |query: &Query| self.query_features(*query);
        let prepared: Vec<_> = if queries.len() >= 256 {
            queries.par_iter().map(prepare).collect()
        } else {
            queries.iter().map(prepare).collect()
        };
        let mut rows = GpuQueryRows {
            features: Vec::with_capacity(
                queries
                    .len()
                    .checked_mul(INPUT_WIDTH)
                    .ok_or_else(|| anyhow::anyhow!("V5o GPU feature count overflow"))?,
            ),
            ids: Vec::with_capacity(queries.len()),
        };
        for row in prepared {
            let (features, identity) = row?;
            rows.features.extend_from_slice(&features);
            rows.ids.push(identity.state_ids);
        }
        Ok(rows)
    }

    pub(crate) fn correct_gpu_logits(
        &self,
        model: &V5oOracle,
        ids: &[[i64; STREAMS]],
        logits: Vec<f32>,
    ) -> Result<Vec<f32>> {
        if ids.len() != logits.len() {
            bail!("V5o GPU returned the wrong logit count");
        }
        ids.iter()
            .zip(logits)
            .map(|(ids, logit)| Ok(self.correct(model, *ids, logit)?.probability))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Offline numerical research only: every review is fabricated here. The
    /// ordinary extension contains neither this exporter nor an export hook.
    #[test]
    #[ignore = "requires trained V5o weights and a new local numerical-output directory"]
    fn export_large_prediction_numerical_case() -> Result<()> {
        use candle_core::{Device, Tensor};
        use std::collections::HashMap;
        use std::path::PathBuf;

        let model_path = PathBuf::from(std::env::var("RWKV_SRS_V5O_MODEL")?);
        let output = PathBuf::from(std::env::var("RWKV_SRS_V5O_NUMERICAL_EXPORT")?);
        let model = V5oOracle::load(&model_path)?;
        anyhow::ensure!(
            model.weights.artifact_sha256
                == "f5adf2e09b39d8065951e13f517a23846a68cf9d3be698647e7787b4bc48cb29",
            "this diagnostic is pinned to the supplied V5o v3 model"
        );
        // Never overwrite a prior diagnostic or write into the sealed bundle.
        // This test's large generated tensors belong in the ignored local tree.
        anyhow::ensure!(!output.exists(), "numerical output must be new");
        let output_parent = output
            .parent()
            .ok_or_else(|| anyhow::anyhow!("numerical output must have a parent directory"))?
            .canonicalize()?;
        let artifacts = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../artifacts")
            .canonicalize()?;
        anyhow::ensure!(
            output_parent.starts_with(artifacts),
            "numerical output must be inside the ignored project artifacts directory"
        );
        let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build()?;
        let (state, rows, oracle_scalar, oracle_batch, fast) = pool.install(|| -> Result<_> {
            const CARDS: i64 = 8192;
            const BASE_FINISH_MS: i64 = 1_704_067_210_000;
            let answers: Vec<_> = (0..2 * CARDS)
                .map(|index| {
                    let card_id = 1 + index % CARDS;
                    let finish_ms = BASE_FINISH_MS + index * 1000;
                    let duration_ms = 200 + index % 1000;
                    (
                        CardMetadata {
                            card_id,
                            note_id: Some(100_000 + card_id - 1),
                            deck_id: Some(200_000 + card_id / 32),
                            preset_id: Some(300_000 + card_id / 64),
                            card_creation_ms: Some(BASE_FINISH_MS - 86_400_000 - card_id),
                        },
                        Answer {
                            card_id,
                            review_id: index + 1,
                            start_ms: finish_ms - duration_ms,
                            finish_ms,
                            source_ordinal: index + 1,
                            rating: (1 + index % 4) as u8,
                            duration_ms,
                            is_original_first_review: index < CARDS,
                            scheduler_state: None,
                        },
                    )
                })
                .collect();
            let mut state = RuntimeState::causal(&model, 5489, 0)?;
            let execution = CpuExecution::parse("fast")?;
            for chunk in answers.chunks(4096) {
                let (results, _undo) =
                    state.process_many_for_deferred_execution(&model, chunk, false, execution)?;
                anyhow::ensure!(results.is_empty(), "state-only replay emitted results");
            }
            anyhow::ensure!(
                state.history().hex_digest()
                    == "bda7d9832223a381debdf1c7f489a237eb65134a550b8bd5d4c5ef300e52fea3",
                "fabricated fixture differs from the public numerical regression"
            );
            let queries: Vec<_> = (1..=CARDS)
                .map(|card_id| Query {
                    card_id,
                    target_timestamp_ms: BASE_FINISH_MS + (2 * CARDS - 1) * 1000 + 60_000,
                })
                .collect();
            let rows = state.prepare_gpu_queries(&model, &queries)?;
            let oracle_scalar = state.predict_many(&model, &queries, 1)?;
            let oracle_batch = state.predict_many(&model, &queries, 1024)?;
            let fast = state.predict_many_with_execution(&model, &queries, 1024, execution)?;
            Ok((state, rows, oracle_scalar, oracle_batch, fast))
        })?;
        let count = rows.ids.len();
        let mut tensors = HashMap::new();
        tensors.insert(
            "features".to_owned(),
            Tensor::from_vec(rows.features, (count, INPUT_WIDTH), &Device::Cpu)?,
        );
        tensors.insert(
            "state_ids".to_owned(),
            Tensor::from_vec(
                rows.ids.iter().flatten().copied().collect::<Vec<_>>(),
                (count, STREAMS),
                &Device::Cpu,
            )?,
        );
        let corrections = rows
            .ids
            .iter()
            .map(|ids| {
                state
                    .learned
                    .compact
                    .corrected_logit(&model.weights.compact, ids[0], ids[4], 0.0)
            })
            .collect::<Result<Vec<_>>>()?;
        tensors.insert(
            "compact_correction".to_owned(),
            Tensor::from_vec(corrections, count, &Device::Cpu)?,
        );
        for (name, values) in [
            ("oracle_scalar", oracle_scalar),
            ("oracle_batch", oracle_batch),
            ("fast", fast),
        ] {
            tensors.insert(
                format!("{name}/probabilities"),
                Tensor::from_vec(
                    values.iter().map(|p| p.probability).collect::<Vec<_>>(),
                    count,
                    &Device::Cpu,
                )?,
            );
            tensors.insert(
                format!("{name}/logits"),
                Tensor::from_vec(
                    values.iter().map(|p| p.logit).collect::<Vec<_>>(),
                    count,
                    &Device::Cpu,
                )?,
            );
        }
        for (stream, states) in state.learned.neural.iter().enumerate() {
            for (id, value) in states {
                for (kind, layers) in [
                    ("time", &value.time_shift_by_layer),
                    ("wkv", &value.wkv_by_layer),
                    ("channel", &value.channel_shift_by_layer),
                ] {
                    for (layer, tensor) in layers.iter().enumerate() {
                        tensors.insert(
                            format!("state/{stream}/{id}/{kind}/{layer}"),
                            tensor.clone(),
                        );
                    }
                }
            }
        }
        std::fs::create_dir(&output)?;
        candle_core::safetensors::save(&tensors, output.join("inputs.safetensors"))?;
        std::fs::write(
            output.join("manifest.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "format": "rwkv_srs_v5o_fabricated_prediction_snapshot_v1",
                "model_sha256": model.weights.artifact_sha256,
                "history_sha256": state.history().hex_digest(),
                "reviews": 16384, "queries": count, "seed": 5489, "rollover_phase_ms": 0,
                "feature_width": INPUT_WIDTH, "depths": [3, 4, 2, 3, 4],
                "state_kernel": format!("{:?}", CpuExecution::parse("fast")?),
                "scope": "same-state numerical diagnostic, not independent history replay",
            }))?,
        )?;
        println!(
            "exported fabricated V5o prediction snapshot to {}",
            output.display()
        );
        Ok(())
    }

    fn fixture() -> (V5oOracle, RuntimeState) {
        let model = V5oOracle {
            weights: crate::v5o::weights::fabricated_weights(),
        };
        let mut state = RuntimeState::causal(&model, 17, 0).unwrap();
        for card_id in 1..=4 {
            let metadata = CardMetadata {
                card_id,
                note_id: Some(10 + card_id),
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
        (model, state)
    }

    fn queries(count: usize) -> Vec<Query> {
        (0..count)
            .map(|index| Query {
                card_id: index as i64 % 4 + 1,
                target_timestamp_ms: 20000 + index as i64 * 1001,
            })
            .collect()
    }

    #[test]
    fn flat_gpu_preparation_preserves_every_feature_bit_identity_and_state() {
        let (_, state) = fixture();
        let before = state.diagnostic_snapshot().unwrap();
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                for count in [0, 1, 31, 255, 256, 257, 1003] {
                    let queries = queries(count);
                    let expected = state.prepare_gpu_queries_collected(&queries).unwrap();
                    let actual = state.prepare_gpu_queries_flat(&queries).unwrap();
                    assert_eq!(actual.ids, expected.ids);
                    assert_eq!(actual.features.len(), count * INPUT_WIDTH);
                    assert!(actual
                        .features
                        .iter()
                        .map(|value| value.to_bits())
                        .eq(expected.features.iter().map(|value| value.to_bits())));
                }
            });
        }
        assert_eq!(state.diagnostic_snapshot().unwrap(), before);
    }

    #[test]
    fn parallel_flat_gpu_preparation_reports_first_invalid_input_without_mutation() {
        let (_, state) = fixture();
        let before = state.diagnostic_snapshot().unwrap();
        for count in [31, 513] {
            let mut queries = queries(count);
            queries[10].card_id = 999;
            queries[count - 1].target_timestamp_ms = i64::MAX;
            let expected = state
                .prepare_gpu_queries_collected(&queries)
                .unwrap_err()
                .to_string();
            let first = state
                .prepare_gpu_queries_collected(&queries[..=10])
                .unwrap_err()
                .to_string();
            assert_eq!(expected, first);
            let later = state
                .prepare_gpu_queries_collected(&queries[count - 1..])
                .unwrap_err()
                .to_string();
            assert_ne!(
                first, later,
                "the two failure kinds must actually distinguish ordering"
            );
            for threads in [1, 4] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let actual = pool
                    .install(|| state.prepare_gpu_queries_flat(&queries))
                    .unwrap_err()
                    .to_string();
                assert_eq!(actual, expected);
            }
        }
        assert_eq!(state.diagnostic_snapshot().unwrap(), before);
    }
}
