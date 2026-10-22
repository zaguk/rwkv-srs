//! Explicit-kernel qualification; environment overrides cannot hide coverage.

use super::*;
use crate::portable_simd::{
    cpu_simd_kernel_name, custom_avx2_fma_available, pulp_simd_available, CpuSimdKernel,
};
use crate::v5o::runtime::{AnswerOutput, CpuExecution};

fn deterministic(snapshot: &[u8]) -> Result<Value> {
    let mut value: Value = serde_json::from_slice(snapshot)?;
    let fields = value.as_object_mut().context("runtime snapshot object")?;
    fields.remove("neural");
    fields.remove("compact");
    Ok(value)
}

pub(super) fn qualify(
    model: &V5oOracle,
    root: &Path,
    metadata: &BTreeMap<i64, CardMetadata>,
    answers: &[Answer],
    oracle: &[AnswerOutput],
    golden: &RawGolden,
    new_runtime: impl Fn() -> Result<RuntimeState>,
) -> Result<Value> {
    let mut kernels = vec![CpuSimdKernel::Scalar];
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if custom_avx2_fma_available() {
        kernels.push(CpuSimdKernel::Avx2Fma);
    }
    if pulp_simd_available() {
        kernels.push(CpuSimdKernel::Pulp);
    }
    let input: Vec<_> = answers.iter().map(|a| (metadata[&a.card_id], *a)).collect();
    let mut oracle_state = new_runtime()?;
    oracle_state.process_many(model, answers)?;
    let expected_deterministic = deterministic(&oracle_state.diagnostic_snapshot()?)?;
    let mut reports = serde_json::Map::new();
    for kernel in kernels {
        let mode = CpuExecution::Fast(kernel);
        let name = cpu_simd_kernel_name(kernel);
        let mut state = new_runtime()?;
        let before = state.diagnostic_snapshot()?;
        let (outputs, undo) = state.process_many_ordered_deferred(model, &input, true, mode)?;
        let after = state.diagnostic_snapshot()?;
        let mut pipelined = new_runtime()?;
        let (pipeline_outputs, pipeline_undo) =
            pipelined.qualify_process_pipeline(model, &input, true, kernel)?;
        if pipeline_outputs != outputs || pipelined.diagnostic_snapshot()? != after {
            bail!("{name}: block-wavefront differs from ordered Fast replay");
        }
        pipeline_undo.restore(&mut pipelined)?;
        if pipelined.diagnostic_snapshot()? != before {
            bail!("{name}: block-wavefront sparse undo differs");
        }
        pipelined.qualify_process_pipeline(model, &input, false, kernel)?;
        if pipelined.diagnostic_snapshot()? != after {
            bail!("{name}: block-wavefront state-only differs");
        }
        let mut probability_error = 0.0_f32;
        let mut logit_error = 0.0_f32;
        let mut row = 0;
        for (output, reference) in outputs.iter().zip(oracle) {
            if output.prediction.is_some() != reference.prediction.is_some() {
                bail!("{name}: Fast query eligibility differs");
            }
            if let Some(prediction) = output.prediction {
                probability_error = probability_error
                    .max((prediction.probability - golden.probabilities[row]).abs());
                logit_error =
                    logit_error.max((prediction.logit - golden.corrected_logits[row]).abs());
                row += 1;
            }
            logit_error =
                logit_error.max((output.answer_base_logit - golden.corrected_logits[row]).abs());
            row += 1;
        }
        if outputs.len() != oracle.len()
            || row != golden.probabilities.len()
            || probability_error > 2e-6
            || logit_error > 1e-5
        {
            bail!("{name}: Fast golden outputs differ: probability {probability_error}, logit {logit_error}");
        }
        let state_error = super::super::qualification::compare_snapshot(
            &state.learned,
            &root.join("state_final"),
            false,
        )
        .with_context(|| format!("{name}: Fast golden recurrent/compact state"))?;
        if deterministic(&after)? != expected_deterministic {
            bail!("{name}: Fast deterministic state differs from Oracle");
        }
        // Keep output and all feature/history state observational for queries.
        let last = answers.last().context("empty qualification history")?;
        let queries: Vec<_> = metadata
            .keys()
            .filter(|id| answers.iter().any(|a| a.card_id == **id))
            .map(|card_id| Query {
                card_id: *card_id,
                target_timestamp_ms: last.finish_ms + 300_001,
            })
            .collect();
        let reference = oracle_state.predict_many(model, &queries, 192)?;
        let mut batch_error = 0.0_f32;
        let mut scalar_results = None;
        for batch in [1, 2, 96] {
            let actual = state.predict_many_with_execution(model, &queries, batch, mode)?;
            for (a, b) in actual.iter().zip(&reference) {
                batch_error = batch_error.max((a.probability - b.probability).abs());
            }
            if actual.len() != reference.len()
                || batch_error > 2e-6
                || state.diagnostic_snapshot()? != after
            {
                bail!("{name}: Fast observational prediction/batch differs: {batch_error}");
            }
            if batch == 1 {
                scalar_results = Some(actual);
            }
        }
        undo.restore(&mut state)?;
        if state.diagnostic_snapshot()? != before {
            bail!("{name}: Fast batch undo differs");
        }
        let (replayed, _) = state.process_many_for_deferred_execution(model, &input, true, mode)?;
        if replayed != outputs || state.diagnostic_snapshot()? != after {
            bail!("{name}: Fast replay differs");
        }
        let mut state_only = new_runtime()?;
        for chunk in input.chunks(3) {
            let (output, _) =
                state_only.process_many_for_deferred_execution(model, chunk, false, mode)?;
            if !output.is_empty() {
                bail!("{name}: state-only produced outputs");
            }
            // Exercise binary save/load in the middle of the Fast history.
            let features = crate::v5o::runtime::checkpoint::prepare(5489, Some(&state_only))?;
            let mut bytes = Vec::new();
            crate::v5o::runtime::checkpoint::write(&mut bytes, &features, Some(&state_only))?;
            let (_, restored) =
                crate::v5o::runtime::checkpoint::read(&mut std::io::Cursor::new(bytes), model)?;
            state_only = restored.context("Fast checkpoint restored empty")?;
        }
        if state_only.diagnostic_snapshot()? != after
            || state_only.predict_many_with_execution(model, &queries, 1, mode)?
                != scalar_results.unwrap()
        {
            bail!("{name}: Fast state-only/binary continuation differs");
        }
        let mut failed = new_runtime()?;
        let mut invalid = input.clone();
        invalid.last_mut().unwrap().1.rating = 0;
        if failed
            .process_many_for_deferred_execution(model, &invalid, true, mode)
            .is_ok()
            || failed.diagnostic_snapshot()? != before
        {
            bail!("{name}: Fast batch failure did not roll back");
        }
        reports.insert(
            name.into(),
            json!({
                "golden_outputs_match": true, "golden_neural_and_compact_state_match": true,
                "deterministic_state_exact": true, "observational_queries": true,
                "batch_undo_replay_exact": true, "state_only_exact": true,
            "binary_continuation_exact": true, "failure_atomic": true,
            "block_pipeline_matches_ordered_exact": true,
                "max_probability_error": probability_error, "max_logit_error": logit_error,
                "max_state_error": state_error, "max_batch_probability_error": batch_error,
            }),
        );
    }
    Ok(Value::Object(reports))
}
