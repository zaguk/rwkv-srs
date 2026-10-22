//! Local, opt-in GPU neural qualification. Raw feature correctness remains in
//! the separate CPU/raw qualification gate; this cannot substitute for public
//! GPU lifecycle and performance qualification.

use super::*;
use crate::model::InterleavedGpuBackbone;
use sha2::{Digest, Sha256};

fn apply_output(
    state: &mut EncodedState,
    model: &V5oOracle,
    golden: &Golden,
    row: usize,
    base_logit: f32,
) -> Result<(f32, f32)> {
    let ids = golden.row_ids(row)?;
    let event_id = golden.review_ths[row];
    if golden.is_query[row] {
        let logit =
            state
                .compact
                .corrected_logit(&model.weights.compact, ids[0], ids[4], base_logit)?;
        let probability = sigmoid(logit);
        state.compact.begin_query(PendingPrediction {
            card_id: ids[0],
            user_id: ids[4],
            event_id,
            probability,
            label: Some(golden.global_labels[row][2] != 0.0),
        })?;
        Ok((logit, probability))
    } else {
        let update =
            state
                .compact
                .prepare_answer(&model.weights.compact, ids[0], ids[4], event_id, None)?;
        state.compact.commit_answer(update);
        Ok((base_logit, sigmoid(base_logit)))
    }
}

#[derive(Default)]
struct ResidentReplayReport {
    sync_bytes: u64,
    probability_error: f64,
    logit_error: f64,
    state_error: f64,
    matches_snapshot_exact: bool,
}

fn qualify_resident_replay(
    model: &V5oOracle,
    gpu: &mut InterleavedGpuBackbone,
    golden: &Golden,
    outputs: &[(f32, f32)],
    expected_state: &[u8],
    root: &Path,
) -> Result<ResidentReplayReport> {
    let mut report = ResidentReplayReport {
        matches_snapshot_exact: true,
        ..Default::default()
    };
    let sync_before = gpu.resident_replay_transfer_bytes().2;
    for chunk_size in [1, 7, golden.is_query.len()] {
        let mut state = EncodedState::default();
        for start in (0..golden.is_query.len()).step_by(chunk_size) {
            let end = (start + chunk_size).min(golden.is_query.len());
            let ids = (start..end)
                .map(|row| golden.row_ids(row))
                .collect::<Result<Vec<_>>>()?;
            let commits: Vec<_> = golden.is_query[start..end]
                .iter()
                .map(|query| !query)
                .collect();
            let features: Vec<_> = golden.encoded_features_bf16_as_fp32[start..end]
                .iter()
                .flatten()
                .copied()
                .collect();
            let cancelled = gpu.stage_resident_replay(&features, &ids, &commits, &state.neural)?;
            gpu.abort_resident_replay()?;
            let actual = gpu.stage_resident_replay(&features, &ids, &commits, &state.neural)?;
            if actual != cancelled {
                bail!("resident GPU chunk={chunk_size} cancelled replay differs at {start}");
            }
            for (offset, base_logit) in actual.into_iter().enumerate() {
                let row = start + offset;
                let output = apply_output(&mut state, model, golden, row, base_logit)?;
                report.matches_snapshot_exact &= output == outputs[row];
                let p_error = f64::from((output.1 - golden.probabilities[row]).abs());
                let l_error = f64::from((output.0 - golden.corrected_logits[row]).abs());
                report.probability_error = report.probability_error.max(p_error);
                report.logit_error = report.logit_error.max(l_error);
                if !p_error.is_finite()
                    || p_error > PROBABILITY_TOLERANCE
                    || !l_error.is_finite()
                    || l_error > LOGIT_TOLERANCE
                {
                    gpu.abort_resident_replay()?;
                    bail!("resident GPU chunk={chunk_size} golden output differs at {row}: probability error {p_error}, logit error {l_error}");
                }
            }
            gpu.commit_resident_replay()?;
            let transfers = gpu.resident_replay_transfer_bytes();
            if transfers.0 != 0 || transfers.1 != 0 || state.neural.iter().any(|s| !s.is_empty()) {
                bail!("resident GPU replay uploaded/read back state between successful batches");
            }
        }
        gpu.synchronize_resident_replay_checked(&mut state.neural)?;
        report.matches_snapshot_exact &= state.snapshot_bytes(model)? == expected_state;
        report.state_error =
            report
                .state_error
                .max(compare_snapshot(&state, &root.join("state_final"), false)?);
    }
    let synchronized = gpu.resident_replay_transfer_bytes().2 - sync_before;
    if synchronized == 0 {
        bail!("resident GPU qualification did not exercise deferred synchronization");
    }
    report.sync_bytes = synchronized;
    Ok(report)
}

fn qualify_case(model: &V5oOracle, gpu: &mut InterleavedGpuBackbone, root: &Path) -> Result<Value> {
    let golden: Golden = serde_json::from_slice(&fs::read(root.join("golden_reference.json"))?)?;
    golden.validate()?;
    let mut state = EncodedState::default();
    let mut probability_error = 0.0f64;
    let mut logit_error = 0.0f64;
    let mut state_error = 0.0f64;
    let mut fused_error = 0.0f64;
    let mut fused_probability_error = 0.0f64;
    let mut fused_golden_logit_error = 0.0f64;
    let mut outputs = Vec::new();
    for row in 0..golden.is_query.len() {
        let ids = golden.row_ids(row)?;
        let features = std::slice::from_ref(&golden.encoded_features_bf16_as_fp32[row]);
        if golden.is_query[row] {
            let before = state.snapshot_bytes(model)?;
            let queries = vec![features[0].clone(); 4];
            let fused = gpu.evaluate(&queries, &[ids; 4], &[false; 4], &state.neural, true)?;
            let expected = model.predict_batch(&queries, &[state.state_refs(ids); 4])?;
            for (actual, expected) in fused.base_logits.iter().zip(expected) {
                let error = f64::from((actual - expected).abs());
                fused_error = fused_error.max(error);
                if !error.is_finite() || error > LOGIT_TOLERANCE {
                    bail!(
                        "fused query logit differs at row {row}: {actual} vs {expected} ({error})"
                    );
                }
                let corrected = state.compact.corrected_logit(
                    &model.weights.compact,
                    ids[0],
                    ids[4],
                    *actual,
                )?;
                let p_error = f64::from((sigmoid(corrected) - golden.probabilities[row]).abs());
                let l_error = f64::from((corrected - golden.corrected_logits[row]).abs());
                fused_probability_error = fused_probability_error.max(p_error);
                fused_golden_logit_error = fused_golden_logit_error.max(l_error);
                if !p_error.is_finite()
                    || p_error > PROBABILITY_TOLERANCE
                    || !l_error.is_finite()
                    || l_error > LOGIT_TOLERANCE
                {
                    bail!("fused GPU golden query differs at row {row}: probability error {p_error}, logit error {l_error}");
                }
            }
            if fused.next_states.iter().any(|stream| !stream.is_empty())
                || state.snapshot_bytes(model)? != before
            {
                bail!("GPU observational prediction changed canonical state");
            }
        }
        let evaluated = gpu.evaluate(
            features,
            &[ids],
            &[!golden.is_query[row]],
            &state.neural,
            false,
        )?;
        let output = apply_output(&mut state, model, &golden, row, evaluated.base_logits[0])?;
        for (stream, next) in evaluated.next_states.into_iter().enumerate() {
            state.neural[stream].extend(next);
        }
        let p_error = f64::from((output.1 - golden.probabilities[row]).abs());
        let l_error = f64::from((output.0 - golden.corrected_logits[row]).abs());
        probability_error = probability_error.max(p_error);
        logit_error = logit_error.max(l_error);
        if !p_error.is_finite()
            || p_error > PROBABILITY_TOLERANCE
            || !l_error.is_finite()
            || l_error > LOGIT_TOLERANCE
        {
            bail!("GPU golden output differs at row {row}: probability error {p_error}, logit error {l_error}");
        }
        outputs.push(output);
        for (stop, name) in [
            (
                golden.pending_snapshot_model_rows_consumed,
                "state_pending_query",
            ),
            (
                golden.answer_snapshot_model_rows_consumed,
                "state_after_answer",
            ),
            (golden.is_query.len(), "state_final"),
        ] {
            if row + 1 == stop {
                state_error = state_error.max(compare_snapshot(&state, &root.join(name), false)?);
            }
        }
    }

    // A whole-history launch and awkward boundaries exercise interleaved
    // per-identity dependencies, answer-only cold rows, and query/answer pairs
    // split across calls. Compact innovation is still strictly chronological.
    for chunk_size in [7, golden.is_query.len()] {
        let mut chunked = EncodedState::default();
        for start in (0..golden.is_query.len()).step_by(chunk_size) {
            let end = (start + chunk_size).min(golden.is_query.len());
            let ids = (start..end)
                .map(|row| golden.row_ids(row))
                .collect::<Result<Vec<_>>>()?;
            let commits: Vec<_> = golden.is_query[start..end]
                .iter()
                .map(|query| !query)
                .collect();
            let evaluated = gpu.evaluate(
                &golden.encoded_features_bf16_as_fp32[start..end],
                &ids,
                &commits,
                &chunked.neural,
                false,
            )?;
            for (offset, base_logit) in evaluated.base_logits.into_iter().enumerate() {
                let row = start + offset;
                let output = apply_output(&mut chunked, model, &golden, row, base_logit)?;
                if output != outputs[row] {
                    bail!("GPU chunk={chunk_size} output is not bit-exact at row {row}: {output:?} vs {:?}", outputs[row]);
                }
            }
            for (stream, next) in evaluated.next_states.into_iter().enumerate() {
                chunked.neural[stream].extend(next);
            }
        }
        if chunked.snapshot_bytes(model)? != state.snapshot_bytes(model)? {
            bail!("GPU chunk={chunk_size} final neural/compact state is not bit-exact");
        }
    }
    // Invalid input must not mutate the caller-owned canonical snapshot.
    let before = state.snapshot_bytes(model)?;
    let mut invalid = golden.encoded_features_bf16_as_fp32[0].clone();
    invalid[274] = f32::NAN;
    if gpu
        .evaluate(
            &[invalid],
            &[golden.row_ids(0)?],
            &[true],
            &state.neural,
            false,
        )
        .is_ok()
        || before != state.snapshot_bytes(model)?
    {
        bail!("invalid GPU features were accepted or changed state");
    }
    let resident = qualify_resident_replay(
        model,
        gpu,
        &golden,
        &outputs,
        &state.snapshot_bytes(model)?,
        root,
    )?;
    Ok(json!({
        "user": golden.user_id,
        "model_rows": golden.is_query.len(),
        "max_probability_error": probability_error,
        "max_logit_error": logit_error,
        "max_state_error": state_error,
        "max_fused_query_logit_error": fused_error,
        "max_fused_golden_logit_error": fused_golden_logit_error,
        "max_fused_probability_error": fused_probability_error,
        "output_sha256": format!("{:x}", Sha256::digest(serde_json::to_vec(&outputs)?)),
        "state_sha256": format!("{:x}", Sha256::digest(state.snapshot_bytes(model)?)),
        "golden_outputs_and_state_match": true,
        "fused_prediction_is_observational": true,
        "chunked_and_full_replay_bit_exact": true,
        "invalid_features_reject_atomically": true,
        "resident_replay_matches_golden": true,
        "resident_replay_matches_snapshot_exact": resident.matches_snapshot_exact,
        "max_resident_probability_error": resident.probability_error,
        "max_resident_logit_error": resident.logit_error,
        "max_resident_state_error": resident.state_error,
        "resident_replay_abort_and_retry_exact": true,
        "resident_replay_has_no_warm_state_transfers": true,
        "resident_replay_synchronization_exact": true,
        "resident_replay_sync_bytes": resident.sync_bytes,
    }))
}

pub fn qualify_gpu_bundle(bundle: &Path) -> Result<Value> {
    let model = V5oOracle::load(&bundle.join("model/rwkv-v5o-runtime-fp32.safetensors"))?;
    let mut gpu = InterleavedGpuBackbone::new(&model.weights.backbone)?;
    let mut cases = Vec::new();
    for name in ["synthetic", "user_9803", "user_9155"] {
        cases.push(
            qualify_case(&model, &mut gpu, &bundle.join("golden/cases").join(name))
                .with_context(|| format!("GPU qualification {name}"))?,
        );
    }
    let (scan_enabled, scan_calls, scan_chunk_reviews) = gpu.resident_scan_profile()?;
    Ok(json!({
        "format": "rwkv_srs_v5o_gpu_backbone_qualification_v3",
        "passed": true, "model_sha256": model.weights.artifact_sha256,
        "feature_width": INPUT_WIDTH, "precision": "fp32",
        "adapter": gpu.adapter_name(),
        "resident_scan_enabled": scan_enabled,
        "resident_scan_calls": scan_calls,
        "scan_chunk_reviews": scan_chunk_reviews,
        "probability_tolerance": PROBABILITY_TOLERANCE,
        "logit_tolerance": LOGIT_TOLERANCE,
        "state_atol": STATE_ATOL, "state_rtol": STATE_RTOL,
        "scope": "encoded GPU backbone, transactional resident replay, and compact correction; public API and performance have separate tests",
        "cases": cases,
    }))
}
