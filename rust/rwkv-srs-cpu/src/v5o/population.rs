//! Local raw-input population replay and explicitly separate public-causal
//! diagnostics. Ordinary wheels omit this bridge.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::encoding::{EncodingState, EntityKey};
use super::oracle::V5oOracle;
use super::retained::CardMetadata;
use super::runtime::{Answer, CpuExecution, RuntimeState};
use crate::model::V5oGpuPredictor;
use crate::portable_simd::{cpu_simd_kernel, cpu_simd_kernel_name, CpuSimdKernel};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawAnswer {
    card_id: i64,
    start_ms: i64,
    finish_ms: i64,
    source_ordinal: i64,
    rating: u8,
    duration_ms: i64,
    is_original_first_review: bool,
    scheduler_state: Option<i64>,
}

impl RawAnswer {
    fn answer(&self) -> Answer {
        Answer {
            review_id: self.finish_ms,
            card_id: self.card_id,
            start_ms: self.start_ms,
            finish_ms: self.finish_ms,
            source_ordinal: self.source_ordinal,
            rating: self.rating,
            duration_ms: self.duration_ms,
            is_original_first_review: self.is_original_first_review,
            scheduler_state: self.scheduler_state,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    format: InputProtocol,
    user_id: i64,
    model_sha256: String,
    population_sha256: String,
    seed: u64,
    rollover_phase_ms: i64,
    cards: Vec<CardMetadata>,
    universe: [Vec<EntityKey>; 4],
    answers: Vec<RawAnswer>,
    reference_tensors: String,
    reference_tensors_sha256: String,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
enum InputProtocol {
    #[serde(rename = "rwkv_srs_v5o_population_input_v1")]
    FrozenPopulation,
    #[serde(rename = "rwkv_srs_v5o_causal_diagnostic_input_v1")]
    CausalDiagnostic,
}

impl InputProtocol {
    fn encoding(self, seed: u64, universe: &[Vec<EntityKey>; 4]) -> Result<EncodingState> {
        match self {
            Self::FrozenPopulation => EncodingState::frozen(seed, universe.clone()),
            Self::CausalDiagnostic => {
                ensure!(
                    universe.iter().all(Vec::is_empty),
                    "causal diagnostic must not supply a frozen identity universe"
                );
                Ok(EncodingState::causal(seed))
            }
        }
    }

    fn report_format(self) -> &'static str {
        match self {
            Self::FrozenPopulation => "rwkv_srs_v5o_population_native_v1",
            Self::CausalDiagnostic => "rwkv_srs_v5o_causal_replay_diagnostic_v1",
        }
    }

    fn mark_diagnostic(self, report: &mut Value, has_reference_state: bool) {
        if self == Self::CausalDiagnostic || has_reference_state {
            report["diagnostic_only"] = json!(true);
            report["qualified"] = json!(false);
        }
    }
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn tensor_bytes<'a>(
    tensors: &'a SafeTensors<'a>,
    name: &str,
    dtype: Dtype,
    shape: &[usize],
) -> Result<&'a [u8]> {
    let tensor = tensors.tensor(name)?;
    ensure!(
        tensor.dtype() == dtype && tensor.shape() == shape,
        "population tensor {name} dtype/shape differs"
    );
    Ok(tensor.data())
}

fn integer(bytes: &[u8], index: usize) -> i64 {
    i64::from_le_bytes(bytes[index * 8..(index + 1) * 8].try_into().unwrap())
}

fn check_float_row(name: &str, expected: &[u8], actual: &[f32], row: usize) -> Result<()> {
    ensure!(
        expected.len() == actual.len() * 4,
        "population feature row width differs"
    );
    for (column, (bytes, value)) in expected.chunks_exact(4).zip(actual).enumerate() {
        let reference = f32::from_le_bytes(bytes.try_into().unwrap());
        if !reference.is_finite() || *value != reference {
            bail!("population {name} feature differs at model row {row}, column {column}: native {value} != reference {reference}");
        }
    }
    Ok(())
}

fn check_features(
    model: &V5oOracle,
    request: &Request,
    tensors: &SafeTensors<'_>,
) -> Result<Vec<bool>> {
    let shape = tensors.tensor("encoded")?.shape().to_vec();
    ensure!(
        shape.len() == 2 && shape[1] == 275,
        "population encoded width differs"
    );
    let count = shape[0];
    ensure!(
        count >= request.answers.len() && count <= request.answers.len().saturating_mul(2),
        "population model-row count differs"
    );
    // Borrow the container rather than duplicating whole-user feature matrices.
    let encoded = tensor_bytes(tensors, "encoded", Dtype::F32, &[count, 275])?;
    let stored = tensor_bytes(tensors, "stored", Dtype::F32, &[count, 149])?;
    let ids = tensor_bytes(tensors, "ids", Dtype::I64, &[count, 5])?;
    let review_ths = tensor_bytes(tensors, "review_ths", Dtype::I64, &[count])?;
    let days = tensor_bytes(tensors, "day_offsets", Dtype::I64, &[count])?;
    let first_days = tensor_bytes(tensors, "day_offsets_first", Dtype::I64, &[count])?;
    let queries = tensor_bytes(tensors, "is_query", Dtype::U8, &[count])?;
    ensure!(
        queries.iter().all(|&v| v <= 1),
        "population query flags are not boolean"
    );
    let mut state = RuntimeState::new(
        model,
        request.cards.iter().copied(),
        request.rollover_phase_ms,
        request.format.encoding(request.seed, &request.universe)?,
    )?;
    let mut row = 0;
    let mut eligibility = Vec::with_capacity(request.answers.len());
    for (index, raw) in request.answers.iter().enumerate() {
        let evidence = state.qualify_feature_answer(model, raw.answer())?;
        eligibility.push(evidence.iter().any(|e| e.query));
        for actual in evidence {
            ensure!(
                row < count,
                "native produced extra model rows at review {index}"
            );
            ensure!(
                integer(review_ths, row) == (index + 1) as i64
                    && (queries[row] != 0) == actual.query,
                "population query/order differs at model row {row}"
            );
            ensure!(
                (0..5).all(|stream| integer(ids, row * 5 + stream) == actual.ids[stream]),
                "population identity routing differs at model row {row}"
            );
            ensure!(
                integer(days, row) == actual.day && integer(first_days, row) == actual.first_day,
                "population calendar offsets differ at model row {row}"
            );
            for (name, expected, values) in [
                (
                    "stored",
                    &stored[row * 149 * 4..(row + 1) * 149 * 4],
                    actual.stored.as_slice(),
                ),
                (
                    "encoded",
                    &encoded[row * 275 * 4..(row + 1) * 275 * 4],
                    actual.encoded.as_slice(),
                ),
            ] {
                check_float_row(name, expected, values, row)?;
            }
            row += 1;
        }
    }
    ensure!(row == count, "native omitted population model rows");
    Ok(eligibility)
}

/// All runtime work uses the same raw scalar/batch executors as the Python API.
/// The caller independently checks probabilities and exact scoring populations.
pub fn replay_population_user(
    model_path: &Path,
    request_path: &Path,
    mode: &str,
    threads: usize,
) -> Result<Value> {
    replay_population_user_with_reference_state(model_path, request_path, mode, threads, None)
}

/// Optional full-state diagnostics are development-only and never constitute
/// qualification. The ordinary raw replay and its probability outputs are
/// identical; comparison happens after replay/synchronization timing ends.
pub fn replay_population_user_with_reference_state(
    model_path: &Path,
    request_path: &Path,
    mode: &str,
    threads: usize,
    reference_state: Option<&Path>,
) -> Result<Value> {
    ensure!(threads > 0, "population thread count must be positive");
    ensure!(
        ["oracle", "fast", "scalar", "gpu"].contains(&mode),
        "unknown population execution mode"
    );
    let request_bytes = fs::read(request_path)?;
    let request: Request = serde_json::from_slice(&request_bytes)?;
    let request_sha256 = digest(&request_bytes);
    drop(request_bytes);
    ensure!(
        request.user_id > 0 && request.population_sha256.len() == 64,
        "invalid population identity"
    );
    let reference_name = Path::new(&request.reference_tensors);
    ensure!(
        reference_name.components().count() == 1 && reference_name.file_name().is_some(),
        "reference tensor path must be a sibling filename"
    );
    let reference_bytes = fs::read(
        request_path
            .parent()
            .context("population request parent missing")?
            .join(reference_name),
    )?;
    ensure!(
        digest(&reference_bytes) == request.reference_tensors_sha256,
        "population reference tensor hash differs"
    );
    let tensors = SafeTensors::deserialize(&reference_bytes)?;
    let model = V5oOracle::load(model_path)?;
    ensure!(
        model.weights.artifact_sha256 == request.model_sha256,
        "population model hash differs"
    );
    let metadata: BTreeMap<_, _> = request.cards.iter().map(|m| (m.card_id, *m)).collect();
    ensure!(
        metadata.len() == request.cards.len(),
        "population catalog has duplicate cards"
    );
    let input: Vec<_> = request
        .answers
        .iter()
        .map(|a| {
            Ok((
                *metadata
                    .get(&a.card_id)
                    .context("population review outside retained catalog")?,
                a.answer(),
            ))
        })
        .collect::<Result<_>>()?;
    let start = Instant::now();
    let eligibility = check_features(&model, &request, &tensors)?;
    let model_rows = eligibility.len() + eligibility.iter().filter(|&&v| v).count();
    drop(tensors);
    drop(reference_bytes);
    let feature_seconds = start.elapsed().as_secs_f64();
    let mut state = RuntimeState::new(
        &model,
        request.cards.iter().copied(),
        request.rollover_phase_ms,
        request.format.encoding(request.seed, &request.universe)?,
    )?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let kernel = if mode == "scalar" {
        CpuSimdKernel::Scalar
    } else {
        cpu_simd_kernel(true)
    };
    let execution = if mode == "oracle" {
        CpuExecution::Oracle
    } else {
        CpuExecution::Fast(kernel)
    };
    let mut gpu: Option<V5oGpuPredictor> = None;
    let start = Instant::now();
    let mut probabilities = Vec::with_capacity(input.len());
    for chunk in input.chunks(1024) {
        let (output, undo) = if mode == "gpu" {
            state.process_many_gpu_deferred(
                &model,
                chunk,
                true,
                &mut gpu,
                None,
                false,
                Some(crate::model::PredictionMath::Fp32),
            )?
        } else {
            pool.install(|| {
                state.process_many_for_deferred_execution(&model, chunk, true, execution)
            })?
        };
        if let Some(gpu) = &mut gpu {
            if let Err(error) = gpu.commit_replay() {
                undo.restore(&mut state)?;
                return Err(error);
            }
            state.finish_gpu_publication();
        }
        probabilities.extend(
            output
                .into_iter()
                .map(|v| v.prediction.map(|p| f64::from(p.probability))),
        );
    }
    if let Some(gpu) = &mut gpu {
        gpu.synchronize_replay(&mut state)?;
    }
    ensure!(
        probabilities
            .iter()
            .flatten()
            .all(|p| p.is_finite() && (0.0..=1.0).contains(p)),
        "population replay produced invalid probability"
    );
    ensure!(
        probabilities.len() == request.answers.len(),
        "population replay output count differs"
    );
    ensure!(
        probabilities
            .iter()
            .zip(&eligibility)
            .all(|(p, expected)| p.is_some() == *expected),
        "population replay query eligibility differs"
    );
    let replay_seconds = start.elapsed().as_secs_f64();
    let mut report = json!({
        "format": request.format.report_format(), "native_replay_complete": true,
        "user_id": request.user_id, "model_sha256": request.model_sha256,
        "population_sha256": request.population_sha256, "request_sha256": request_sha256,
        "reference_tensors_sha256": request.reference_tensors_sha256,
        "mode": mode, "num_threads": threads, "retained_rows": input.len(), "model_rows": model_rows,
        "gpu_adapter": gpu.as_ref().map(V5oGpuPredictor::adapter_name),
        "cpu_simd_kernel": if mode == "oracle" || mode == "gpu" { None } else { Some(cpu_simd_kernel_name(kernel)) },
        "stored_features_exact": true, "encoded_features_exact": true, "routing_exact": true,
        "calendar_offsets_exact": true, "query_eligibility_exact": true,
        "feature_validation_seconds": feature_seconds, "replay_and_sync_seconds": replay_seconds,
        "probabilities": probabilities,
    });
    request
        .format
        .mark_diagnostic(&mut report, reference_state.is_some());
    if let Some(prefix) = reference_state {
        let started = Instant::now();
        let diagnostic = super::qualification::diagnose_snapshot(&state.learned, prefix, false)?;
        report["reference_state_diagnostic"] = diagnostic;
        report["state_comparison_seconds"] = json!(started.elapsed().as_secs_f64());
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_protocol_is_explicit_and_rejects_unknown_versions() {
        for (name, expected) in [
            (
                "rwkv_srs_v5o_population_input_v1",
                InputProtocol::FrozenPopulation,
            ),
            (
                "rwkv_srs_v5o_causal_diagnostic_input_v1",
                InputProtocol::CausalDiagnostic,
            ),
        ] {
            assert_eq!(
                serde_json::from_value::<InputProtocol>(json!(name)).unwrap(),
                expected
            );
        }
        for name in ["", "rwkv_srs_v5o_population_input_v2", "causal"] {
            assert!(serde_json::from_value::<InputProtocol>(json!(name)).is_err());
        }
    }

    #[test]
    fn causal_diagnostic_uses_public_encoding_and_forbids_frozen_universe() {
        let universe = std::array::from_fn(|_| Vec::new());
        let causal = InputProtocol::CausalDiagnostic
            .encoding(5489, &universe)
            .unwrap();
        assert_eq!(
            causal.snapshot().unwrap(),
            EncodingState::causal(5489).snapshot().unwrap()
        );
        let saved: Value = serde_json::from_slice(&causal.snapshot().unwrap()).unwrap();
        assert_eq!(saved["baselines"], json!([0, 0, 0, 0, 0, 0, 0]));
        assert_eq!(saved["protocol"], "v5o_causal_mt19937_zero_calendar_v1");
        for stream in 0..4 {
            let mut nonempty = universe.clone();
            nonempty[stream].push(EntityKey::known(1));
            assert!(InputProtocol::CausalDiagnostic
                .encoding(5489, &nonempty)
                .is_err());
            assert_eq!(
                InputProtocol::FrozenPopulation
                    .encoding(5489, &nonempty)
                    .unwrap()
                    .snapshot()
                    .unwrap(),
                EncodingState::frozen(5489, nonempty)
                    .unwrap()
                    .snapshot()
                    .unwrap(),
            );
        }
    }

    #[test]
    fn causal_reports_cannot_be_mistaken_for_population_qualification() {
        assert_ne!(
            InputProtocol::CausalDiagnostic.report_format(),
            InputProtocol::FrozenPopulation.report_format()
        );
        for has_reference_state in [false, true] {
            let mut causal = json!({"format": InputProtocol::CausalDiagnostic.report_format()});
            InputProtocol::CausalDiagnostic.mark_diagnostic(&mut causal, has_reference_state);
            assert_eq!(causal["diagnostic_only"], true);
            assert_eq!(causal["qualified"], false);
        }
        let mut frozen = json!({});
        InputProtocol::FrozenPopulation.mark_diagnostic(&mut frozen, false);
        assert_eq!(frozen, json!({}));
        InputProtocol::FrozenPopulation.mark_diagnostic(&mut frozen, true);
        assert_eq!(frozen, json!({"diagnostic_only": true, "qualified": false}));
    }

    #[test]
    fn feature_comparison_is_exact_and_rejects_nonfinite_values() {
        let expected: Vec<_> = [0.0_f32, 1.25, -4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        check_float_row("stored", &expected, &[0.0, 1.25, -4.0], 0).unwrap();
        assert!(check_float_row("stored", &expected, &[0.0, 1.250001, -4.0], 0).is_err());
        assert!(check_float_row("stored", &expected, &[0.0, 1.25], 0).is_err());
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(check_float_row("stored", &value.to_le_bytes(), &[value], 0).is_err());
        }
    }

    #[test]
    fn routing_keeps_exact_large_and_signed_integer_payloads() {
        let values = [i64::MIN, (1_i64 << 53) + 17, i64::MAX];
        let bytes: Vec<_> = values.into_iter().flat_map(i64::to_le_bytes).collect();
        for (index, value) in values.into_iter().enumerate() {
            assert_eq!(integer(&bytes, index), value);
        }
    }

    #[test]
    fn tensor_transport_rejects_shape_and_dtype_mismatches() {
        use safetensors::tensor::{serialize, TensorView};
        let bytes = 1.0_f32.to_le_bytes();
        let data = serialize(
            [(
                "encoded",
                TensorView::new(Dtype::F32, vec![1, 1], &bytes).unwrap(),
            )],
            None,
        )
        .unwrap();
        let tensors = SafeTensors::deserialize(&data).unwrap();
        assert_eq!(
            tensor_bytes(&tensors, "encoded", Dtype::F32, &[1, 1]).unwrap(),
            bytes
        );
        assert!(tensor_bytes(&tensors, "encoded", Dtype::I32, &[1, 1]).is_err());
        assert!(tensor_bytes(&tensors, "encoded", Dtype::F32, &[1]).is_err());
        assert!(tensor_bytes(&tensors, "missing", Dtype::F32, &[1, 1]).is_err());
    }
}
