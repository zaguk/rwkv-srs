//! Detached full-history reconstruction. No prefix of a rebuild is published:
//! even a failed final chunk leaves the previous canonical runtime intact.

use super::binary_gpu::interleaved::V5oGpuPredictor;
use super::v5o_gpu::V5oGpuFailure;
use super::{py_value_error, NativeLearnedModel, NativeRuntime};
use crate::v5o::{
    runtime::{Answer, CpuExecution, RuntimeState},
    CardMetadata,
};
use pyo3::prelude::*;

pub(super) struct V5oRebuild {
    pub state: RuntimeState,
    pub gpu: Option<V5oGpuPredictor>,
}

// A private replacement's failed GPU scatter cannot lose the public state.
// The old runtime is synchronized before starting private GPU execution.
fn private_gpu_error(error: anyhow::Error) -> PyErr {
    match error.downcast::<V5oGpuFailure>() {
        Ok(V5oGpuFailure::Unavailable(e)) => crate::gpu::py_gpu_unavailable_error(e),
        Ok(V5oGpuFailure::Execution(e) | V5oGpuFailure::StateLost(e)) => {
            crate::gpu::py_gpu_error(e)
        }
        Err(e) => py_value_error(e),
    }
}

impl NativeRuntime {
    pub(super) fn require_v5o_rebuild(&self) -> PyResult<()> {
        self.require_no_live_session("rebuild_retained_history")?;
        if !matches!(self.rnn.weights, NativeLearnedModel::V5o(_)) {
            return Err(py_value_error(
                "rebuild_retained_history requires a V5o model",
            ));
        }
        if !self.mutation_is_deferred()? {
            return Err(py_value_error(
                "V5o rebuild requires begin_mutation / commit_mutation publication",
            ));
        }
        Ok(())
    }

    pub(super) fn v5o_rebuild_impl(
        &mut self,
        catalog: Vec<CardMetadata>,
        answers: Vec<(CardMetadata, Answer)>,
        phase: i64,
        batch_size: usize,
        mode: &str,
    ) -> PyResult<(u64, Option<i64>, String)> {
        self.require_v5o_rebuild()?;
        if batch_size == 0 {
            return Err(py_value_error("V5o rebuild batch_size must be positive"));
        }
        let execution = if mode == "gpu" {
            None
        } else {
            Some(CpuExecution::parse(mode).map_err(py_value_error)?)
        };
        self.synchronize_v5o_process_state()?;
        let NativeLearnedModel::V5o(model) = &self.rnn.weights else {
            unreachable!()
        };
        let mut state = RuntimeState::causal_with_catalog(model, catalog, self.v5o_seed, phase)
            .map_err(py_value_error)?;
        state
            .configure_state_precision(self.rnn.state_precision)
            .map_err(py_value_error)?;
        if execution.is_none() {
            // Old canonical state now lives on the CPU. Do not retain two
            // complete resident arenas during an atomic GPU replacement.
            self.rnn.v5o_gpu = None;
        }
        let mut gpu = None;
        let size = if execution.is_none() {
            batch_size.min(1024)
        } else {
            batch_size
        };
        for chunk in answers.chunks(size) {
            match execution {
                Some(execution) => {
                    state
                        .process_many_for_deferred_execution(model, chunk, false, execution)
                        .map_err(py_value_error)?;
                }
                None => {
                    state
                        .process_many_gpu_deferred(
                            model,
                            chunk,
                            false,
                            &mut gpu,
                            self.rnn.binary_prediction_state_limit_bytes,
                            self.rnn.allow_binary_prediction_state_streaming,
                            self.rnn.gpu_prediction_math,
                        )
                        .map_err(private_gpu_error)?;
                    // These are private chunk commits, not public prefixes.
                    gpu.as_mut()
                        .expect("nonempty GPU rebuild chunk")
                        .commit_replay()
                        .map_err(crate::gpu::py_gpu_error)?;
                    state.finish_gpu_publication();
                }
            }
        }
        let history = state.history();
        self.install_v5o_rebuild(V5oRebuild { state, gpu });
        // Allocate return metadata only after the detached state is owned by
        // the transaction, so a Python delivery failure can simply drop it.
        Ok((history.count, history.last_review_id, history.hex_digest()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_gpu_state_loss_is_recoverable_but_validation_stays_a_value_error() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            for failure in [
                V5oGpuFailure::Execution(anyhow::anyhow!("private execution failed")),
                V5oGpuFailure::StateLost(anyhow::anyhow!("private scatter failed")),
            ] {
                let error = private_gpu_error(failure.into());
                assert!(error.is_instance_of::<crate::gpu::NativeGpuError>(py));
                assert!(!error.is_instance_of::<crate::gpu::NativeGpuStateLostError>(py));
            }
            let error = private_gpu_error(
                V5oGpuFailure::Unavailable(anyhow::anyhow!("private device unavailable")).into(),
            );
            assert!(error.is_instance_of::<crate::gpu::NativeGpuUnavailableError>(py));
            assert!(private_gpu_error(anyhow::anyhow!("invalid retained row"))
                .is_instance_of::<pyo3::exceptions::PyValueError>(py));
        });
    }
}
