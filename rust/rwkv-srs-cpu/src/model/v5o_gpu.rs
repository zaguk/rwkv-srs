//! Public V5o GPU lifecycle. Prediction caches mirror canonical CPU state;
//! processing keeps authoritative recurrent state in a transactional resident
//! arena until a CPU observer synchronizes it. Failed staging retains the
//! committed prefix; a failed authoritative scatter poisons the executor.

use super::binary_gpu::interleaved::V5oGpuPredictor;
use super::{py_value_error, NativeLearnedModel, NativeRnn, NativeRuntime};
use crate::gpu::{py_gpu_error, py_gpu_unavailable_error};
use crate::v5o::runtime::{Query, RuntimeState};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::time::Instant;

#[derive(Debug)]
pub(crate) enum V5oGpuFailure {
    Unavailable(anyhow::Error),
    Execution(anyhow::Error),
    StateLost(anyhow::Error),
}

impl std::fmt::Display for V5oGpuFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable(e) | Self::Execution(e) | Self::StateLost(e) => write!(f, "{e:#}"),
        }
    }
}
impl std::error::Error for V5oGpuFailure {}

pub(super) fn process_error(error: anyhow::Error) -> PyErr {
    match error.downcast::<V5oGpuFailure>() {
        Ok(V5oGpuFailure::Unavailable(e)) => py_gpu_unavailable_error(e),
        Ok(V5oGpuFailure::Execution(e)) => py_gpu_error(e),
        Ok(V5oGpuFailure::StateLost(e)) => crate::gpu::py_gpu_state_lost_error(e),
        Err(e) => py_value_error(e),
    }
}

impl NativeRuntime {
    pub(super) fn synchronize_v5o_process_state(&mut self) -> PyResult<u128> {
        // An empty begin_mutation token is allowed while a CPU answer is
        // preparing; a populated transaction must remain unobservable.
        self.mutation_is_deferred()?;
        let start = Instant::now();
        if let Some(state) = self.v5o_state.as_mut() {
            match self.rnn.v5o_gpu.as_mut() {
                Some(gpu) => gpu.synchronize_replay(state).map_err(|e| {
                    if gpu.replay_poisoned() {
                        crate::gpu::py_gpu_state_lost_error(e)
                    } else {
                        py_gpu_error(e)
                    }
                })?,
                None if state.neural_is_deferred() => {
                    return Err(crate::gpu::py_gpu_state_lost_error(anyhow::anyhow!(
                        "V5o deferred recurrent state has lost its GPU executor"
                    )))
                }
                None => return Ok(0),
            }
        } else if self
            .rnn
            .v5o_gpu
            .as_ref()
            .is_some_and(V5oGpuPredictor::replay_poisoned)
        {
            return Err(crate::gpu::py_gpu_state_lost_error(anyhow::anyhow!(
                "V5o resident process state was lost during a failed GPU commit"
            )));
        }
        Ok(start.elapsed().as_nanos())
    }
}

impl NativeRnn {
    pub(super) fn ensure_v5o_gpu(&mut self) -> anyhow::Result<()> {
        if self.v5o_gpu.is_none() {
            let NativeLearnedModel::V5o(model) = &self.weights else {
                anyhow::bail!("V5o GPU prediction requires a V5o model");
            };
            self.v5o_gpu = Some(V5oGpuPredictor::with_state_precision(
                model,
                self.binary_prediction_state_limit_bytes,
                self.allow_binary_prediction_state_streaming,
                self.state_precision,
                self.gpu_prediction_math,
            )?);
        }
        Ok(())
    }

    pub(super) fn predict_v5o_gpu(
        &mut self,
        state: &RuntimeState,
        queries: &[Query],
        batch_size: usize,
    ) -> PyResult<Vec<f32>> {
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        if batch_size == 0 {
            return Err(py_value_error("V5o batch_size must be positive"));
        }
        let NativeLearnedModel::V5o(model) = &self.weights else {
            return Err(py_value_error("V5o GPU prediction requires a V5o model"));
        };
        // Validate intrinsic inputs before device initialization. Invalid rows
        // remain ValueError, never a GPU error eligible for silent CPU retry.
        let start = Instant::now();
        let prepared = state
            .prepare_gpu_queries(model, queries)
            .map_err(py_value_error)?;
        let preparation_ns = start.elapsed().as_nanos();
        self.ensure_v5o_gpu().map_err(py_gpu_unavailable_error)?;
        let NativeLearnedModel::V5o(model) = &self.weights else {
            unreachable!()
        };
        let mut gpu = self.v5o_gpu.take().expect("initialized V5o GPU");
        let values = gpu
            .predict(model, state, prepared, batch_size, preparation_ns)
            .map_err(py_gpu_error)?;
        self.v5o_gpu = Some(gpu);
        Ok(values)
    }

    /// A committed/rolled-back CPU transaction patches only journaled neural
    /// identities. A device failure discards the optional mirror, never the
    /// authoritative answer or undo transaction.
    pub(super) fn patch_v5o_gpu(
        &mut self,
        state: Option<&RuntimeState>,
        touched: Option<[Vec<i64>; 5]>,
    ) {
        let Some(mut gpu) = self.v5o_gpu.take() else {
            return;
        };
        if let Some(state) = state {
            if gpu.patch(state, touched).is_ok() {
                self.v5o_gpu = Some(gpu);
            }
        }
    }

    pub(super) fn v5o_gpu_profile(&self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        let profile = self
            .v5o_gpu
            .as_ref()
            .map(|gpu| gpu.profile(py))
            .transpose()?;
        if let Some(profile) = &profile {
            let dict = profile.bind(py);
            dict.set_item(
                "requested_prediction_math",
                self.gpu_prediction_math
                    .map_or("default", super::gpu::PredictionMath::name),
            )?;
        }
        Ok(profile)
    }
}
