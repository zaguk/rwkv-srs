//! Bounded, read-only comparison with the sealed CPU reference's state format.
//! Diagnostic reports never qualify a run or change the strict state's bounds.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{ensure, Context, Result};
use safetensors::{Dtype, SafeTensors};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::{
    EncodedState, Path, DEPTHS, MODEL_FORMAT, PROBABILITY_TOLERANCE, STATE_ATOL, STATE_RTOL,
    STREAM_NAMES,
};

#[derive(Default)]
struct Difference {
    count: usize,
    maximum: f64,
    sum: f64,
    squared_error: f64,
    reference_squared: f64,
    above_bound: usize,
}

impl Difference {
    fn compare(&mut self, actual: &[f32], reference: &[u8]) -> Result<()> {
        ensure!(
            reference.len() == actual.len().saturating_mul(4),
            "reference state width differs"
        );
        for (&actual, bytes) in actual.iter().zip(reference.chunks_exact(4)) {
            let expected = f32::from_le_bytes(bytes.try_into().unwrap());
            ensure!(
                actual.is_finite() && expected.is_finite(),
                "non-finite state value"
            );
            let expected = f64::from(expected);
            let error = (f64::from(actual) - expected).abs();
            self.count += 1;
            self.maximum = self.maximum.max(error);
            self.sum += error;
            self.squared_error += error * error;
            self.reference_squared += expected * expected;
            self.above_bound += usize::from(error > STATE_ATOL + STATE_RTOL * expected.abs());
        }
        Ok(())
    }

    fn report(&self) -> Value {
        let n = self.count.max(1) as f64;
        let relative_l2 = if self.reference_squared > 0.0 {
            Some((self.squared_error / self.reference_squared).sqrt())
        } else if self.squared_error == 0.0 {
            Some(0.0)
        } else {
            None
        };
        json!({
            "count": self.count, "maximum": self.maximum, "mean": self.sum / n,
            "rms": (self.squared_error / n).sqrt(), "relative_l2": relative_l2,
            "above_existing_bound": self.above_bound,
        })
    }
}

#[derive(Default)]
struct Comparison {
    neural: BTreeMap<String, Difference>,
    compact: BTreeMap<String, Difference>,
    pending_probability_error: Option<f64>,
}

impl Comparison {
    fn within_bounds(&self) -> bool {
        self.neural
            .values()
            .chain(self.compact.values())
            .all(|v| v.above_bound == 0)
            && self
                .pending_probability_error
                .is_none_or(|v| v <= PROBABILITY_TOLERANCE)
    }

    fn maximum(&self) -> f64 {
        self.neural
            .values()
            .chain(self.compact.values())
            .map(|v| v.maximum)
            .fold(self.pending_probability_error.unwrap_or(0.0), f64::max)
    }

    fn report(&self) -> Value {
        let groups = |map: &BTreeMap<String, Difference>| {
            map.iter()
                .map(|(name, stats)| (name.clone(), stats.report()))
                .collect::<BTreeMap<_, _>>()
        };
        json!({
            "format": "rwkv_srs_v5o_reference_state_diagnostic_v1",
            "diagnostic_only": true, "qualified": false,
            "state_atol": STATE_ATOL, "state_rtol": STATE_RTOL,
            "pending_probability_atol": PROBABILITY_TOLERANCE,
            "identities_exact": true, "shapes_exact": true,
            "pending_metadata_exact": true,
            "within_existing_bounds": self.within_bounds(),
            "maximum": self.maximum(),
            "neural": groups(&self.neural), "compact": groups(&self.compact),
            "pending_probability_error": self.pending_probability_error,
        })
    }
}

fn identities(entry: &Value) -> Result<Vec<i64>> {
    let mut seen = BTreeSet::new();
    entry["entity_ids"]
        .as_array()
        .context("missing reference state identities")?
        .iter()
        .map(|v| {
            let id = v.as_i64().context("noninteger reference state identity")?;
            ensure!(
                id >= 0 && seen.insert(id),
                "duplicate/negative state identity"
            );
            Ok(id)
        })
        .collect()
}

fn tensor_bytes<'a>(
    tensors: &SafeTensors<'a>,
    value: &Value,
    dtype: Dtype,
    shape: &[usize],
    used: &mut BTreeSet<String>,
) -> Result<&'a [u8]> {
    ensure!(
        value.as_object().is_some_and(|v| v.len() == 1),
        "invalid reference tensor descriptor"
    );
    let name = value["__tensor__"]
        .as_str()
        .context("missing reference tensor name")?;
    ensure!(
        used.insert(name.to_owned()),
        "aliased reference state tensor"
    );
    let tensor = tensors.tensor(name)?;
    ensure!(
        tensor.dtype() == dtype && tensor.shape() == shape,
        "reference state tensor shape/dtype differs: {name}"
    );
    let bytes = tensor.data();
    if dtype == Dtype::F32 {
        // Includes unused inventory slots: NaN/Inf must never disappear behind
        // an uninitialized flag or a maximum-error reduction.
        ensure!(
            bytes
                .chunks_exact(4)
                .all(|v| f32::from_le_bytes(v.try_into().unwrap()).is_finite()),
            "non-finite reference state tensor: {name}"
        );
    } else {
        ensure!(
            dtype == Dtype::BOOL && bytes.iter().all(|&v| v <= 1),
            "invalid reference initialized flags"
        );
    }
    Ok(bytes)
}

fn inspect(
    state: &EncodedState,
    metadata: &Value,
    tensors: &SafeTensors<'_>,
    live: bool,
) -> Result<Comparison> {
    ensure!(
        metadata["model_format"] == MODEL_FORMAT
            && metadata["compact"]["format"] == "v3o_compact_prediction_innovation_state_v1"
            && metadata["compact"]["dimension"] == 8,
        "reference state model/compact format differs"
    );
    ensure!(
        metadata["hierarchy"]
            .as_object()
            .is_some_and(|v| v.len() == STREAM_NAMES.len())
            && metadata["compact"]["stores"]
                .as_object()
                .is_some_and(|v| v.len() == 2),
        "reference state stream inventory differs"
    );
    let mut used = BTreeSet::new();
    let mut comparison = Comparison::default();
    for (stream, name) in STREAM_NAMES.iter().enumerate() {
        let entry = &metadata["hierarchy"][*name];
        ensure!(
            entry["stream_name"] == *name && entry["activation_dtype"] == "torch.float32",
            "reference neural stream metadata differs"
        );
        let ids = identities(entry)?;
        let initialized = tensor_bytes(
            tensors,
            &entry["initialized"],
            Dtype::BOOL,
            &[ids.len()],
            &mut used,
        )?;
        ensure!(
            state.neural[stream].len() == initialized.iter().filter(|&&v| v == 1).count(),
            "native initialized state inventory differs"
        );
        for (slot, id) in ids.iter().enumerate() {
            ensure!(
                state.neural[stream].contains_key(id) == (initialized[slot] == 1),
                "native initialized state identity differs"
            );
        }
        // Borrow each complete reference tensor once, then materialize only
        // one native layer at a time. Never copy the whole user per entity.
        for (kind, width) in [("time_shift", 128), ("wkv", 4096), ("channel_shift", 128)] {
            let mut shape = vec![ids.len(), DEPTHS[stream]];
            shape.extend(if kind == "wkv" {
                vec![4, 32, 32]
            } else {
                vec![128]
            });
            let reference = tensor_bytes(tensors, &entry[kind], Dtype::F32, &shape, &mut used)?;
            let stats = comparison
                .neural
                .entry(format!("{name}/{kind}"))
                .or_default();
            for (slot, id) in ids.iter().enumerate() {
                let Some(actual) = state.neural[stream].get(id) else {
                    continue;
                };
                let layers = match kind {
                    "time_shift" => &actual.time_shift_by_layer,
                    "wkv" => &actual.wkv_by_layer,
                    _ => &actual.channel_shift_by_layer,
                };
                ensure!(
                    layers.len() == DEPTHS[stream],
                    "native state layer count differs"
                );
                for (layer, tensor) in layers.iter().enumerate() {
                    let begin = (slot * DEPTHS[stream] + layer) * width * 4;
                    stats.compare(
                        &tensor.flatten_all()?.to_vec1::<f32>()?,
                        &reference[begin..begin + width * 4],
                    )?;
                }
            }
        }
    }
    for (name, actual) in [
        ("card_id", &state.compact.cards),
        ("user_id", &state.compact.users),
    ] {
        let entry = &metadata["compact"]["stores"][name];
        ensure!(
            entry["stream_name"] == name,
            "reference compact stream differs"
        );
        let ids = identities(entry)?;
        let inventory: BTreeSet<_> = ids.iter().copied().collect();
        ensure!(
            actual.keys().all(|id| inventory.contains(id)),
            "unexpected native compact identity"
        );
        let reference = tensor_bytes(
            tensors,
            &entry["values"],
            Dtype::F32,
            &[ids.len(), 8],
            &mut used,
        )?;
        let stats = comparison.compact.entry(name.into()).or_default();
        for (slot, id) in ids.iter().enumerate() {
            stats.compare(
                actual.get(id).unwrap_or(&[0.0; 8]),
                &reference[slot * 32..(slot + 1) * 32],
            )?;
        }
    }
    ensure!(
        used.len() == tensors.names().len(),
        "unreferenced state tensor"
    );
    let pending = metadata["compact"]
        .get("pending")
        .context("missing pending state field")?;
    match (&state.compact.pending, pending.is_null()) {
        (None, true) => {}
        (Some(actual), false) => {
            let label = pending.get("label").context("missing pending label")?;
            let label = if label.is_null() {
                None
            } else {
                let value = label.as_f64().context("invalid pending label")?;
                ensure!(value == 0.0 || value == 1.0, "nonbinary pending label");
                Some(value != 0.0)
            };
            ensure!(
                pending["card_id"].as_i64() == Some(actual.card_id)
                    && pending["user_id"].as_i64() == Some(actual.user_id)
                    && (!live || pending["event_id"].as_i64() == Some(actual.event_id))
                    && label == actual.label,
                "pending query metadata differs"
            );
            let expected = pending["probability"]
                .as_f64()
                .context("missing pending probability")?;
            ensure!(
                expected.is_finite()
                    && (0.0..=1.0).contains(&expected)
                    && actual.probability.is_finite()
                    && (0.0..=1.0).contains(&actual.probability),
                "invalid pending probability"
            );
            comparison.pending_probability_error =
                Some((f64::from(actual.probability) - expected).abs());
        }
        _ => anyhow::bail!("pending query presence differs"),
    }
    Ok(comparison)
}

fn read_comparison(
    state: &EncodedState,
    prefix: &Path,
    live: bool,
) -> Result<(Comparison, String, String)> {
    let metadata_bytes = std::fs::read(prefix.with_extension("json"))?;
    let metadata: Value = serde_json::from_slice(&metadata_bytes)?;
    let bytes = std::fs::read(prefix.with_extension("safetensors"))?;
    let comparison = inspect(state, &metadata, &SafeTensors::deserialize(&bytes)?, live)?;
    Ok((
        comparison,
        format!("{:x}", Sha256::digest(&metadata_bytes)),
        format!("{:x}", Sha256::digest(&bytes)),
    ))
}

pub(in crate::v5o) fn compare_snapshot(
    state: &EncodedState,
    prefix: &Path,
    live: bool,
) -> Result<f64> {
    let (comparison, _, _) = read_comparison(state, prefix, live)?;
    ensure!(
        comparison.within_bounds(),
        "reference state comparison exceeds unchanged bounds: {}",
        comparison.report()
    );
    Ok(comparison.maximum())
}

pub(in crate::v5o) fn diagnose_snapshot(
    state: &EncodedState,
    prefix: &Path,
    live: bool,
) -> Result<Value> {
    let (comparison, metadata_sha256, tensors_sha256) = read_comparison(state, prefix, live)?;
    let mut report = comparison.report();
    report["reference_metadata_sha256"] = json!(metadata_sha256);
    report["reference_tensors_sha256"] = json!(tensors_sha256);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v5o::oracle::ModuleState;
    use candle_core::{DType, Device, Tensor};
    use safetensors::tensor::{serialize, TensorView};

    type Tensors = BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

    fn fixture() -> (EncodedState, Value, Tensors) {
        let mut state = EncodedState::default();
        let zero = |width| Tensor::zeros(width, DType::F32, &Device::Cpu).unwrap();
        state.neural[0].insert(
            0,
            ModuleState {
                time_shift_by_layer: (0..DEPTHS[0]).map(|_| zero(128)).collect(),
                wkv_by_layer: (0..DEPTHS[0]).map(|_| zero(4096)).collect(),
                channel_shift_by_layer: (0..DEPTHS[0]).map(|_| zero(128)).collect(),
            },
        );
        let mut metadata = json!({
            "model_format": MODEL_FORMAT, "hierarchy": {},
            "compact": {"format": "v3o_compact_prediction_innovation_state_v1",
                        "dimension": 8, "stores": {}, "pending": null},
        });
        let mut tensors = Tensors::new();
        for (stream, name) in STREAM_NAMES.iter().enumerate() {
            let entry = &mut metadata["hierarchy"][*name];
            *entry = json!({"entity_ids": [0], "stream_name": name, "activation_dtype": "torch.float32"});
            for kind in ["initialized", "time_shift", "wkv", "channel_shift"] {
                let key = format!("{name}/{kind}");
                let (dtype, shape, bytes) = if kind == "initialized" {
                    (Dtype::BOOL, vec![1], vec![u8::from(stream == 0)])
                } else {
                    let mut shape = vec![1, DEPTHS[stream]];
                    shape.extend(if kind == "wkv" {
                        vec![4, 32, 32]
                    } else {
                        vec![128]
                    });
                    let bytes = vec![0; shape.iter().product::<usize>() * 4];
                    (Dtype::F32, shape, bytes)
                };
                entry[kind] = json!({"__tensor__": key});
                tensors.insert(key, (dtype, shape, bytes));
            }
        }
        for name in ["card_id", "user_id"] {
            let key = format!("compact/{name}");
            metadata["compact"]["stores"][name] = json!({
                "stream_name": name, "entity_ids": [0], "values": {"__tensor__": key},
            });
            tensors.insert(key, (Dtype::F32, vec![1, 8], vec![0; 32]));
        }
        (state, metadata, tensors)
    }

    fn check(
        state: &EncodedState,
        metadata: &Value,
        data: &Tensors,
        live: bool,
    ) -> Result<Comparison> {
        let bytes = serialize(
            data.iter().map(|(name, (dtype, shape, bytes))| {
                (
                    name.as_str(),
                    TensorView::new(*dtype, shape.clone(), bytes).unwrap(),
                )
            }),
            None,
        )?;
        inspect(state, metadata, &SafeTensors::deserialize(&bytes)?, live)
    }

    #[test]
    fn exact_state_diagnostic_never_qualifies_and_counts_all_initialized_values() {
        let (state, meta, data) = fixture();
        let result = check(&state, &meta, &data, false).unwrap();
        assert!(result.within_bounds());
        assert_eq!(result.maximum(), 0.0);
        assert_eq!(
            result.neural.values().map(|v| v.count).sum::<usize>(),
            3 * (128 + 4096 + 128)
        );
        assert_eq!(result.compact.values().map(|v| v.count).sum::<usize>(), 16);
        assert_eq!(result.report()["qualified"], false);
        assert_eq!(result.report()["diagnostic_only"], true);
    }

    #[test]
    fn state_errors_are_measured_without_relaxing_the_existing_bound() {
        let (mut state, meta, data) = fixture();
        state.compact.cards.insert(0, [2e-5; 8]);
        let result = check(&state, &meta, &data, false).unwrap();
        assert!(!result.within_bounds());
        assert_eq!(result.compact["card_id"].above_bound, 8);
        assert_eq!(
            result.compact["card_id"].report()["relative_l2"],
            Value::Null
        );
        assert_eq!(result.report()["qualified"], false);
    }

    #[test]
    fn strict_and_diagnostic_file_wrappers_keep_separate_outcomes() {
        struct Temporary(std::path::PathBuf);
        impl Drop for Temporary {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let path = std::env::temp_dir().join(format!(
            "rwkv-v5o-state-comparison-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&path).unwrap();
        let temporary = Temporary(path);
        let prefix = temporary.0.join("fabricated");
        let (mut state, meta, data) = fixture();
        let bytes = serialize(
            data.iter().map(|(name, (dtype, shape, bytes))| {
                (
                    name.as_str(),
                    TensorView::new(*dtype, shape.clone(), bytes).unwrap(),
                )
            }),
            None,
        )
        .unwrap();
        let metadata_bytes = serde_json::to_vec(&meta).unwrap();
        std::fs::write(prefix.with_extension("json"), &metadata_bytes).unwrap();
        std::fs::write(prefix.with_extension("safetensors"), &bytes).unwrap();
        assert_eq!(compare_snapshot(&state, &prefix, false).unwrap(), 0.0);
        let report = diagnose_snapshot(&state, &prefix, false).unwrap();
        assert_eq!(report["within_existing_bounds"], true);
        assert_eq!(report["qualified"], false);
        assert_eq!(
            report["reference_metadata_sha256"],
            format!("{:x}", Sha256::digest(&metadata_bytes))
        );
        assert_eq!(
            report["reference_tensors_sha256"],
            format!("{:x}", Sha256::digest(&bytes))
        );
        state.compact.cards.insert(0, [2e-5; 8]);
        assert!(compare_snapshot(&state, &prefix, false).is_err());
        let report = diagnose_snapshot(&state, &prefix, false).unwrap();
        assert_eq!(report["within_existing_bounds"], false);
        assert_eq!(report["qualified"], false);
        assert_eq!(report["compact"]["card_id"]["above_existing_bound"], 8);
    }

    #[test]
    fn malformed_inventory_shape_dtype_and_unused_nonfinite_values_fail() {
        let (state, meta, data) = fixture();
        for pointer in [
            "/model_format",
            "/compact/format",
            "/hierarchy/card_id/stream_name",
        ] {
            let mut bad = meta.clone();
            *bad.pointer_mut(pointer).unwrap() = json!("wrong");
            assert!(check(&state, &bad, &data, false).is_err());
        }
        let mut bad = meta.clone();
        bad["hierarchy"]["card_id"]["entity_ids"] = json!([0, 0]);
        assert!(check(&state, &bad, &data, false).is_err());
        let mut bad = data.clone();
        bad.get_mut("card_id/time_shift").unwrap().1 = vec![3, 128];
        assert!(check(&state, &meta, &bad, false).is_err());
        let mut bad = data.clone();
        bad.get_mut("card_id/time_shift").unwrap().0 = Dtype::I32;
        assert!(check(&state, &meta, &bad, false).is_err());
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad = data.clone();
            bad.get_mut("note_id/wkv").unwrap().2[..4].copy_from_slice(&value.to_le_bytes());
            assert!(check(&state, &meta, &bad, false).is_err());
        }
        let mut bad = data.clone();
        bad.get_mut("card_id/initialized").unwrap().2[0] = 2;
        assert!(check(&state, &meta, &bad, false).is_err());
        let mut bad = data.clone();
        bad.insert("unused".into(), (Dtype::F32, vec![1], vec![0; 4]));
        assert!(check(&state, &meta, &bad, false).is_err());
        let mut bad = meta.clone();
        bad["hierarchy"]["card_id"]["channel_shift"] =
            bad["hierarchy"]["card_id"]["time_shift"].clone();
        assert!(check(&state, &bad, &data, false).is_err());
        let mut actual = EncodedState::default();
        actual.neural[0] = state.neural[0].clone();
        actual.neural[0].insert(1, state.neural[0][&0].clone());
        assert!(check(&actual, &meta, &data, false).is_err());
        actual.neural[0].remove(&1);
        actual.neural[0].get_mut(&0).unwrap().time_shift_by_layer[0] =
            Tensor::full(f32::NAN, 128, &Device::Cpu).unwrap();
        assert!(check(&actual, &meta, &data, false).is_err());
    }

    #[test]
    fn pending_presence_metadata_probability_and_live_event_remain_checked() {
        let (mut state, mut meta, data) = fixture();
        state.compact.pending = Some(crate::v5o::compact::PendingPrediction {
            card_id: 0,
            user_id: 0,
            event_id: 17,
            probability: 0.25,
            label: Some(true),
        });
        assert!(check(&state, &meta, &data, true).is_err());
        meta["compact"]["pending"] = json!({
            "card_id": 0, "user_id": 0, "event_id": 17, "probability": 0.25, "label": 1.0,
        });
        assert!(check(&state, &meta, &data, true).unwrap().within_bounds());
        meta["compact"]["pending"]["probability"] = json!(0.251);
        assert!(!check(&state, &meta, &data, true).unwrap().within_bounds());
        meta["compact"]["pending"]["probability"] = json!(0.25);
        meta["compact"]["pending"]["event_id"] = json!(18);
        assert!(check(&state, &meta, &data, true).is_err());
        assert!(check(&state, &meta, &data, false).unwrap().within_bounds());
        meta["compact"]["pending"]["label"] = json!(2.0);
        assert!(check(&state, &meta, &data, false).is_err());
        meta["compact"]["pending"]["label"] = Value::Null;
        assert!(check(&state, &meta, &data, false).is_err());
    }
}
