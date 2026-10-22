//! Typed V5o weights for the retained-card 275-input checkpoint. The public
//! model registry is integrated separately from this encoded-row Oracle.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use safetensors::{Dtype, SafeTensors};
use sha2::{Digest, Sha256};

use crate::model_weights::BinaryBackboneWeights;
use crate::weights::{expected_binary_backbone_specs, TensorSpec};

use super::compact::CompactWeights;

pub const INPUT_WIDTH: usize = 275;
pub const PARAMETER_COUNT: usize = 2_574_881;
pub const MODEL_FORMAT: &str = "srs_rwkv_binary_immediate_direct_v5o_v3";
pub const INPUT_SCHEMA: &str = "v5o_retained_shared_clock_summaries_275_v3";
pub const FEATURE_STATE_SCHEMA: &str = "v5o_retained_shared_feature_state_v1";
pub const OUTPUT_SCHEMA: &str = "v5o_optional_immediate_pass_with_compact_innovation_v1";
pub const CHECKPOINT_SHA256: &str =
    "259612c15a8193995b1ac58a0d2256ade813c091f70a3818fd1d7ae6764e1af7";
pub const V5OA_CHECKPOINT_SHA256: &str =
    "aabb4fe938043216034dfd4093ef789d5c70ce1c9215c91f5cfe5e27381e4be9";

/// Keep training identity validation shared by public and encoded-row loaders.
/// Each supported artifact retains its own identity in runtime checkpoints.
pub(crate) fn validate_training_checkpoint(
    checkpoint_sha256: Option<&str>,
    selected_decay_update: Option<&str>,
) -> Result<()> {
    let expected_update = match checkpoint_sha256 {
        Some(CHECKPOINT_SHA256) => "8000",
        Some(V5OA_CHECKPOINT_SHA256) => "18000",
        _ => bail!("V5o metadata checkpoint_sha256 must name a supported training checkpoint"),
    };
    if selected_decay_update != Some(expected_update) {
        bail!("V5o metadata selected_decay_update must be {expected_update:?} for this checkpoint");
    }
    Ok(())
}

pub const MARKERS: [&str; 6] = [
    "_committed_history_summaries_v4",
    "_compact_prediction_innovation_architecture_v1",
    "_interleaved_architecture_v1",
    "_presentation_day_context_v1",
    "_v5o_retained_card_sibling_scope_inputs_v3",
    "_v5o_shared_query_clock_split_inputs_v2",
];
const COMPACT_NAMES: [&str; 4] = [
    "compact_prediction_innovation_card_decay_logit",
    "compact_prediction_innovation_user_decay_logit",
    "compact_prediction_innovation_card_read",
    "compact_prediction_innovation_user_read",
];

#[derive(Debug)]
pub(crate) struct V5oWeights {
    pub(crate) backbone: BinaryBackboneWeights,
    pub(crate) compact: CompactWeights,
    pub(crate) artifact_sha256: String,
    // Keep the exact compatibility tensors in the model owner, even though
    // their zero-width payloads do not participate in arithmetic.
    pub(crate) markers: [Tensor; 6],
}

pub fn expected_specs() -> BTreeMap<String, TensorSpec> {
    let mut specs = expected_binary_backbone_specs(INPUT_WIDTH);
    for name in COMPACT_NAMES {
        specs.insert(
            name.into(),
            TensorSpec {
                name: name.into(),
                shape: vec![8],
                dtype: DType::F32,
            },
        );
    }
    for name in MARKERS {
        specs.insert(
            name.into(),
            TensorSpec {
                name: name.into(),
                shape: vec![0],
                dtype: DType::U8,
            },
        );
    }
    specs
}

impl V5oWeights {
    pub(crate) fn from_loaded_weights(
        loaded: crate::weights::ValidatedLoadedWeights,
    ) -> Result<Self> {
        // The sealed handoff certifies the immutable source bytes, including
        // every parameter's finiteness. Do not flatten/copy/scan all parameters
        // again here. The independent from_bytes entrypoint still validates its
        // own untrusted input before constructing tensors.
        let loaded = loaded.into_loaded_weights();
        if loaded.artifact.identity.model_version != crate::weights::ModelVersion::V5o {
            bail!("V5o typed weights require a V5o model artifact");
        }
        if !loaded.validation.ok() {
            bail!("V5o typed weights require a validated tensor set");
        }
        Self::from_tensors(loaded.tensors, loaded.artifact.identity.artifact_sha256)
    }

    pub(crate) fn load(path: &Path) -> Result<Self> {
        // Bound a malformed artifact before allocating. The exact model has
        // 10.3 MB of FP32 parameters plus a small safetensors header.
        const MAX_BYTES: u64 = 16 * 1024 * 1024;
        let mut data = Vec::new();
        File::open(path)?
            .take(MAX_BYTES + 1)
            .read_to_end(&mut data)?;
        if data.len() as u64 > MAX_BYTES {
            bail!("V5o model exceeds the validated architecture's size bound");
        }
        Self::from_bytes(&data).with_context(|| format!("loading V5o {}", path.display()))
    }

    pub(crate) fn from_bytes(data: &[u8]) -> Result<Self> {
        let safe = SafeTensors::deserialize(data)?;
        let (_, metadata) = SafeTensors::read_metadata(data)?;
        let metadata = metadata
            .metadata()
            .as_ref()
            .context("V5o model metadata is missing")?;
        for (key, expected) in [
            ("canonical_version", "v5o"),
            ("model_format", MODEL_FORMAT),
            ("model_input_schema", INPUT_SCHEMA),
        ] {
            if metadata.get(key).map(String::as_str) != Some(expected) {
                bail!("V5o metadata {key} must be {expected:?}");
            }
        }
        validate_training_checkpoint(
            metadata.get("checkpoint_sha256").map(String::as_str),
            metadata.get("selected_decay_update").map(String::as_str),
        )?;
        let specs = expected_specs();
        if safe.len() != specs.len() {
            bail!(
                "V5o requires exactly {} tensors, got {}",
                specs.len(),
                safe.len()
            );
        }
        for (name, spec) in &specs {
            let view = safe.tensor(name)?;
            let dtype = if spec.dtype == DType::U8 {
                Dtype::U8
            } else {
                Dtype::F32
            };
            if view.dtype() != dtype || view.shape() != spec.shape {
                bail!(
                    "V5o tensor {name} must be {dtype:?} {:?}, got {:?} {:?}",
                    spec.shape,
                    view.dtype(),
                    view.shape()
                );
            }
            if dtype == Dtype::F32
                && view
                    .data()
                    .chunks_exact(4)
                    .any(|bytes| !f32::from_le_bytes(bytes.try_into().unwrap()).is_finite())
            {
                bail!("V5o tensor {name} contains a non-finite parameter");
            }
        }
        let tensors: BTreeMap<String, Tensor> =
            candle_core::safetensors::load_buffer(data, &Device::Cpu)?
                .into_iter()
                .collect();
        Self::from_tensors(tensors, format!("{:x}", Sha256::digest(data)))
    }

    fn from_tensors(
        mut tensors: BTreeMap<String, Tensor>,
        artifact_sha256: String,
    ) -> Result<Self> {
        let markers = MARKERS.map(|name| tensors.remove(name).expect("validated marker"));
        let mut compact = Vec::with_capacity(4);
        for name in COMPACT_NAMES {
            let values: [f32; 8] = tensors
                .remove(name)
                .unwrap()
                .to_vec1::<f32>()?
                .try_into()
                .map_err(|_| anyhow::anyhow!("invalid compact weight width"))?;
            compact.push(values);
        }
        let compact = CompactWeights::new(compact[0], compact[1], compact[2], compact[3])?;
        Ok(Self {
            backbone: BinaryBackboneWeights::from_tensor_map(tensors)?,
            compact,
            artifact_sha256,
            markers,
        })
    }
}

#[cfg(test)]
pub(crate) fn fabricated_weights() -> V5oWeights {
    V5oWeights::from_bytes(&tests::fabricated_bytes(|_, _| {})).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    struct TempModel(std::path::PathBuf);

    impl TempModel {
        fn new(bytes: &[u8]) -> Self {
            use std::io::Write;
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "rwkv-v5o-identity-{}-{nonce}.safetensors",
                std::process::id()
            ));
            let mut file = std::fs::File::create_new(&path).unwrap();
            file.write_all(bytes).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempModel {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    pub(super) fn fabricated_bytes(
        change: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>, &mut Vec<u8>),
    ) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        header.insert(
            "__metadata__".into(),
            json!({
                "canonical_version": "v5o", "model_format": MODEL_FORMAT,
                "model_input_schema": INPUT_SCHEMA, "checkpoint_sha256": CHECKPOINT_SHA256,
                "selected_decay_update": "8000",
            }),
        );
        let mut data = Vec::new();
        for (name, spec) in expected_specs() {
            let size =
                spec.shape.iter().product::<usize>() * if spec.dtype == DType::U8 { 1 } else { 4 };
            let begin = data.len();
            data.resize(begin + size, 0);
            header.insert(
                name,
                json!({
                    "dtype": if spec.dtype == DType::U8 { "U8" } else { "F32" },
                    "shape": spec.shape, "data_offsets": [begin, begin + size],
                }),
            );
        }
        change(&mut header, &mut data);
        let mut header = serde_json::to_vec(&header).unwrap();
        header.resize((header.len() + 7) / 8 * 8, b' ');
        let mut result = (header.len() as u64).to_le_bytes().to_vec();
        result.extend(header);
        result.extend(data);
        result
    }

    #[test]
    fn exact_architecture_includes_typed_zero_width_markers() {
        let specs = expected_specs();
        assert_eq!(specs.len(), 502);
        assert_eq!(
            crate::weights::parameter_count_from_specs(&specs),
            PARAMETER_COUNT
        );
        let weights = V5oWeights::from_bytes(&fabricated_bytes(|_, _| {})).unwrap();
        assert_eq!(
            weights.backbone.features2card.input_linear.weight.dims(),
            &[512, 275]
        );
        for marker in weights.markers {
            assert_eq!(marker.dims(), &[0]);
            assert_eq!(marker.dtype(), DType::U8);
        }
    }

    #[test]
    fn supported_training_checkpoints_load_with_distinct_identities() {
        for (checkpoint, update) in [
            (CHECKPOINT_SHA256, "8000"),
            (V5OA_CHECKPOINT_SHA256, "18000"),
        ] {
            let bytes = fabricated_bytes(|header, _| {
                header.get_mut("__metadata__").unwrap()["checkpoint_sha256"] = json!(checkpoint);
                header.get_mut("__metadata__").unwrap()["selected_decay_update"] = json!(update);
            });
            V5oWeights::from_bytes(&bytes).unwrap();
            let file = TempModel::new(&bytes);
            let info = crate::weights::inspect_model_artifact(file.path()).unwrap();
            assert_eq!(
                info.identity.source_checkpoint_sha256.as_deref(),
                Some(checkpoint)
            );
            let loaded = crate::weights::load_any_rwkv_srs_weights(file.path()).unwrap();
            assert_eq!(loaded.artifact().identity, info.identity);
            V5oWeights::from_loaded_weights(loaded).unwrap();
        }
    }

    #[test]
    fn unknown_or_mismatched_training_identities_fail_in_both_loaders() {
        for (checkpoint, update) in [
            (json!(CHECKPOINT_SHA256), json!("18000")),
            (json!(V5OA_CHECKPOINT_SHA256), json!("8000")),
            (json!("0".repeat(64)), json!("18000")),
            (json!(null), json!("18000")),
            (json!(V5OA_CHECKPOINT_SHA256), json!(null)),
        ] {
            let bytes = fabricated_bytes(|header, _| {
                let metadata = header
                    .get_mut("__metadata__")
                    .unwrap()
                    .as_object_mut()
                    .unwrap();
                if checkpoint.is_null() {
                    metadata.remove("checkpoint_sha256");
                } else {
                    metadata.insert("checkpoint_sha256".into(), checkpoint);
                }
                if update.is_null() {
                    metadata.remove("selected_decay_update");
                } else {
                    metadata.insert("selected_decay_update".into(), update);
                }
            });
            assert!(V5oWeights::from_bytes(&bytes).is_err());
            let file = TempModel::new(&bytes);
            assert!(crate::weights::inspect_model_artifact(file.path()).is_err());
            assert!(crate::weights::load_any_rwkv_srs_weights(file.path()).is_err());
        }
    }

    #[test]
    fn conflicting_metadata_missing_markers_and_nonfinite_weights_fail() {
        let wrong = fabricated_bytes(|header, _| {
            header.get_mut("__metadata__").unwrap()["model_input_schema"] = json!("wrong");
        });
        assert!(V5oWeights::from_bytes(&wrong)
            .err()
            .unwrap()
            .to_string()
            .contains("model_input_schema"));
        let missing = fabricated_bytes(|header, _| {
            header.remove(MARKERS[0]);
        });
        assert!(V5oWeights::from_bytes(&missing).is_err());
        let dtype = fabricated_bytes(|header, _| {
            header.get_mut(MARKERS[0]).unwrap()["dtype"] = json!("F32");
        });
        assert!(V5oWeights::from_bytes(&dtype).is_err());
        // The sealed typed handoff no longer repeats a finite scan. Exercise
        // both compact correction and backbone parameters at every raw-input
        // boundary, including a value at the end of a large tensor.
        for name in [COMPACT_NAMES[0], "features2card.0.weight"] {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let nonfinite = fabricated_bytes(|header, data| {
                    let end = header[name]["data_offsets"][1].as_u64().unwrap() as usize;
                    data[end - 4..end].copy_from_slice(&value.to_le_bytes());
                });
                assert!(V5oWeights::from_bytes(&nonfinite)
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("non-finite"));
                let file = TempModel::new(&nonfinite);
                assert!(crate::weights::inspect_model_artifact(file.path())
                    .unwrap_err()
                    .to_string()
                    .contains("non-finite"));
                assert!(crate::weights::load_any_rwkv_srs_weights(file.path())
                    .unwrap_err()
                    .to_string()
                    .contains("non-finite"));
            }
        }
    }

    #[test]
    fn both_loading_boundaries_reject_malformed_backbone_schema() {
        // Preserve valid safetensors byte ranges while changing dtype/shape so
        // rejection comes from the model schema, not an invalid file envelope.
        for (dtype, width) in [("F16", 2), ("BF16", 2), ("F64", 8), ("U32", 4)] {
            let bytes = fabricated_bytes(|header, _| {
                let weight = header.get_mut("features2card.0.weight").unwrap();
                weight["dtype"] = json!(dtype);
                weight["shape"] = json!([512 * 275 * 4 / width]);
            });
            assert!(V5oWeights::from_bytes(&bytes).is_err(), "{dtype}");
            let file = TempModel::new(&bytes);
            assert!(crate::weights::inspect_model_artifact(file.path()).is_err());
            assert!(crate::weights::load_any_rwkv_srs_weights(file.path()).is_err());
        }
        let bytes = fabricated_bytes(|header, _| {
            header.get_mut("features2card.0.weight").unwrap()["shape"] = json!([275, 512]);
        });
        assert!(V5oWeights::from_bytes(&bytes).is_err());
        let file = TempModel::new(&bytes);
        assert!(crate::weights::load_any_rwkv_srs_weights(file.path()).is_err());
    }

    #[test]
    fn validated_handoff_preserves_exact_finite_backbone_bits() {
        let expected = [
            0.0_f32,
            -0.0,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::MAX,
            f32::MIN,
        ];
        let bytes = fabricated_bytes(|header, data| {
            let begin = header["features2card.0.weight"]["data_offsets"][0]
                .as_u64()
                .unwrap() as usize;
            for (i, value) in expected.iter().enumerate() {
                data[begin + i * 4..begin + (i + 1) * 4].copy_from_slice(&value.to_le_bytes());
            }
        });
        let direct = V5oWeights::from_bytes(&bytes).unwrap();
        let file = TempModel::new(&bytes);
        let loaded = crate::weights::load_any_rwkv_srs_weights(file.path()).unwrap();
        let shared = V5oWeights::from_loaded_weights(loaded).unwrap();
        assert_eq!(direct.artifact_sha256, shared.artifact_sha256);
        for weights in [direct, shared] {
            let actual = weights
                .backbone
                .features2card
                .input_linear
                .weight
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for (actual, expected) in actual.iter().zip(expected) {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }
}
