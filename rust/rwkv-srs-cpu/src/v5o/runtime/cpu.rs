//! V5o CPU dispatch, sharing all feature construction and publication rules.
//! Only the neural schedule differs between readable Oracle and native Fast.

use super::*;
use crate::model::{
    evaluate_interleaved_binary_cpu, selected_binary_cpu_kernel, with_serial_binary_row_kernels,
    BinaryCpuPurpose,
};
use crate::portable_simd::CpuSimdKernel;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub(crate) enum CpuExecution {
    Oracle,
    Fast(CpuSimdKernel),
}

impl CpuExecution {
    pub(crate) fn parse(mode: &str) -> Result<Self> {
        match mode {
            "oracle" => Ok(Self::Oracle),
            "fast" => Ok(Self::Fast(selected_binary_cpu_kernel())),
            _ => bail!("V5o CPU execution mode must be 'oracle' or 'fast'"),
        }
    }
}

impl RuntimeState {
    pub(crate) fn predict_many_with_execution(
        &self,
        model: &V5oOracle,
        queries: &[Query],
        batch_size: usize,
        execution: CpuExecution,
    ) -> Result<Vec<Prediction>> {
        let CpuExecution::Fast(kernel) = execution else {
            return self.predict_many(model, queries, batch_size);
        };
        self.check_model(model)?;
        if batch_size == 0 {
            bail!("V5o prediction batch_size must be positive");
        }
        let evaluate = |queries: &[Query]| -> Result<Vec<Prediction>> {
            let rows = queries
                .iter()
                .map(|q| self.query_features(*q))
                .collect::<Result<Vec<_>>>()?;
            let features: Vec<_> = rows.iter().map(|(features, _)| *features).collect();
            let states: Vec<_> = rows
                .iter()
                .map(|(_, ids)| self.learned.state_refs(ids.state_ids))
                .collect();
            let evaluated = evaluate_interleaved_binary_cpu(
                &model.weights.backbone,
                &features,
                &states,
                &vec![false; queries.len()],
                kernel,
                BinaryCpuPurpose::Observation,
            )?;
            rows.into_iter()
                .zip(evaluated.logits)
                .map(|((_, identity), logit)| self.correct(model, identity.state_ids, logit))
                .collect()
        };
        if queries.len() > batch_size && rayon::current_num_threads() > 1 {
            // Ordered collection preserves deterministic first-error order.
            // Prepare/evaluate each bounded batch on its worker; suppress
            // nested per-layer barriers exactly as the binary model Fast predictor does.
            let batches: Vec<_> = queries
                .par_chunks(batch_size)
                .map(|chunk| with_serial_binary_row_kernels(|| evaluate(chunk)))
                .collect();
            let mut output = Vec::with_capacity(queries.len());
            for result in batches {
                output.extend(result?);
            }
            Ok(output)
        } else {
            let mut output = Vec::with_capacity(queries.len());
            for chunk in queries.chunks(batch_size) {
                output.extend(evaluate(chunk)?);
            }
            Ok(output)
        }
    }

    pub(super) fn fast_answer_neural(
        &self,
        model: &V5oOracle,
        context: TimingContext,
        observation: AnswerObservation,
        identity: EncodedIdentity,
        eligible: bool,
        kernel: CpuSimdKernel,
    ) -> Result<(Option<Prediction>, super::super::oracle::OracleEvaluation)> {
        let mut features = Vec::with_capacity(if eligible { 2 } else { 1 });
        if eligible {
            features.push(
                self.query_features(Query {
                    card_id: context.metadata.card_id,
                    target_timestamp_ms: context.start_ms,
                })?
                .0,
            );
        }
        features.push(self.features(
            context,
            self.timing.answer(context, observation)?,
            identity,
            false,
        )?);
        let states = vec![self.learned.state_refs(identity.state_ids); features.len()];
        let mut commit = vec![false; features.len()];
        *commit.last_mut().unwrap() = true;
        let mut evaluated = evaluate_interleaved_binary_cpu(
            &model.weights.backbone,
            &features,
            &states,
            &commit,
            kernel,
            BinaryCpuPurpose::Processing,
        )?;
        let prediction = if eligible {
            Some(self.correct(model, identity.state_ids, evaluated.logits[0])?)
        } else {
            None
        };
        Ok((
            prediction,
            super::super::oracle::OracleEvaluation {
                base_logit: *evaluated.logits.last().expect("answer logit"),
                next_states: evaluated
                    .next_states
                    .pop()
                    .flatten()
                    .expect("committed answer state"),
            },
        ))
    }
}
