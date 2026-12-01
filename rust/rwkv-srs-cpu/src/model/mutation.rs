//! Two-phase publication for public state-changing operations.
//!
//! Numerical executors mutate compact touched state in place, but retain the
//! corresponding first-before journal here until the Python facade has
//! materialized its result and published matching history metadata.  A failed
//! delivery can therefore restore the exact pre-call state; successful
//! publication explicitly commits and discards the journal.

use super::pipeline::PipelineMutation;
use super::state_builder::StateBuildMutation;
use super::undo::{BatchUndoFrame, RuntimeUndoFrame};
use super::{py_value_error, NativeRuntime};
use pyo3::prelude::*;

// Keep prepared payloads inline: installing the rollback token happens after
// numerical execution and must not introduce a fresh heap-allocation failure
// window merely to satisfy enum-size aesthetics.
#[allow(clippy::large_enum_variant)]
pub(super) enum PendingMutation {
    NonUndoableV1(BatchUndoFrame),
    NonUndoableV1Pipeline(PipelineMutation),
    NonUndoableV1StateBuild(StateBuildMutation),
    CommittedV1Gpu,

    NonUndoableV2o(super::v2o_runtime::V2oMutation),
    RebuildV2o(super::v2o_runtime::V2oRebuild),
    /// V2o rows the GPU scan already committed (as V1's GPU prefixes, they
    /// cannot be rolled back; abort finalizes them).
    CommittedV2oGpu,

    NonUndoableV5o(super::v5o_runtime::V5oMutation),
    RebuildV5o(super::v5o_rebuild::V5oRebuild),
    Undoable(RuntimeUndoFrame),
}

pub(super) struct PendingMutationTransaction {
    token: u64,
    mutation: Option<PendingMutation>,
}

impl PendingMutationTransaction {
    pub(super) fn new(token: u64) -> Self {
        Self {
            token,
            mutation: None,
        }
    }

    fn require_token(&self, token: u64) -> PyResult<()> {
        if self.token != token {
            return Err(py_value_error("native mutation transaction token is stale"));
        }
        Ok(())
    }

    pub(super) fn token(&self) -> u64 {
        self.token
    }

    pub(super) fn has_mutation(&self) -> bool {
        self.mutation.is_some()
    }

    fn set(&mut self, mutation: PendingMutation) -> PyResult<()> {
        if self.mutation.is_some() {
            return Err(py_value_error(
                "native mutation transaction already contains a prepared mutation",
            ));
        }
        self.mutation = Some(mutation);
        Ok(())
    }
}

impl NativeRuntime {
    pub(super) fn install_v2o_rebuild(&mut self, rebuild: super::v2o_runtime::V2oRebuild) {
        let transaction = self
            .pending_mutation
            .as_mut()
            .expect("V2o rebuild preflight");
        assert!(transaction.mutation.is_none(), "V2o rebuild preflight");
        transaction.mutation = Some(PendingMutation::RebuildV2o(rebuild));
    }

    pub(super) fn install_v2o_mutation(
        &mut self,
        mutation: super::v2o_runtime::V2oMutation,
        undoable: bool,
        live: Option<super::live_session::LiveIndexUndoFrame>,
    ) {
        let transaction = self
            .pending_mutation
            .as_mut()
            .expect("V2o transaction preflight");
        assert!(transaction.mutation.is_none(), "V2o transaction preflight");
        transaction.mutation = Some(if undoable {
            PendingMutation::Undoable(RuntimeUndoFrame {
                model: super::undo::RuntimeModelUndoFrame::V2o(mutation),
                live,
            })
        } else {
            debug_assert!(live.is_none());
            PendingMutation::NonUndoableV2o(mutation)
        });
    }

    pub(super) fn install_v5o_rebuild(&mut self, rebuild: super::v5o_rebuild::V5oRebuild) {
        let transaction = self
            .pending_mutation
            .as_mut()
            .expect("V5o rebuild preflight");
        assert!(transaction.mutation.is_none(), "V5o rebuild preflight");
        transaction.mutation = Some(PendingMutation::RebuildV5o(rebuild));
    }

    pub(super) fn install_v5o_mutation(
        &mut self,
        mutation: super::v5o_runtime::V5oMutation,
        undoable: bool,
        live: Option<super::live_session::LiveIndexUndoFrame>,
    ) {
        let transaction = self
            .pending_mutation
            .as_mut()
            .expect("V5o transaction preflight");
        assert!(transaction.mutation.is_none(), "V5o transaction preflight");
        transaction.mutation = Some(if undoable {
            PendingMutation::Undoable(RuntimeUndoFrame {
                model: super::undo::RuntimeModelUndoFrame::V5o(mutation),
                live,
            })
        } else {
            debug_assert!(live.is_none());
            PendingMutation::NonUndoableV5o(mutation)
        });
    }

    pub(super) fn mutation_is_deferred(&self) -> PyResult<bool> {
        let Some(transaction) = self.pending_mutation.as_ref() else {
            return Ok(false);
        };
        if transaction.mutation.is_some() {
            return Err(py_value_error(
                "native mutation transaction already contains a prepared mutation",
            ));
        }
        Ok(true)
    }

    pub(super) fn defer_v1_batch_mutation(&mut self, undo: BatchUndoFrame) -> PyResult<bool> {
        let Some(transaction) = self.pending_mutation.as_mut() else {
            return Ok(false);
        };
        transaction.set(PendingMutation::NonUndoableV1(undo))?;
        Ok(true)
    }

    pub(super) fn defer_v1_pipeline_mutation(
        &mut self,
        mutation: PipelineMutation,
    ) -> PyResult<bool> {
        let Some(transaction) = self.pending_mutation.as_mut() else {
            return Ok(false);
        };
        transaction.set(PendingMutation::NonUndoableV1Pipeline(mutation))?;
        Ok(true)
    }

    pub(super) fn defer_v1_state_build_mutation(
        &mut self,
        mutation: StateBuildMutation,
    ) -> PyResult<bool> {
        let Some(transaction) = self.pending_mutation.as_mut() else {
            return Ok(false);
        };
        transaction.set(PendingMutation::NonUndoableV1StateBuild(mutation))?;
        Ok(true)
    }

    pub(super) fn install_committed_v2o_gpu(&mut self) {
        let transaction = self
            .pending_mutation
            .as_mut()
            .expect("V2o transaction preflight");
        assert!(transaction.mutation.is_none(), "V2o transaction preflight");
        transaction.mutation = Some(PendingMutation::CommittedV2oGpu);
    }

    pub(super) fn defer_committed_v1_gpu_mutation(&mut self) -> PyResult<bool> {
        let Some(transaction) = self.pending_mutation.as_mut() else {
            return Ok(false);
        };
        transaction.set(PendingMutation::CommittedV1Gpu)?;
        Ok(true)
    }

    pub(super) fn defer_undoable_mutation(&mut self, frame: RuntimeUndoFrame) -> PyResult<bool> {
        let Some(transaction) = self.pending_mutation.as_mut() else {
            return Ok(false);
        };
        transaction.set(PendingMutation::Undoable(frame))?;
        Ok(true)
    }

    pub(super) fn begin_mutation_transaction(&mut self) -> PyResult<u64> {
        if self.pending_mutation.is_some() {
            return Err(py_value_error(
                "another native mutation transaction is already pending",
            ));
        }
        let token = self.next_mutation_token.max(1);
        self.next_mutation_token = token.wrapping_add(1).max(1);
        self.pending_mutation = Some(PendingMutationTransaction::new(token));
        Ok(token)
    }

    pub(super) fn commit_mutation_transaction(&mut self, token: u64) -> PyResult<()> {
        let transaction = self
            .pending_mutation
            .as_ref()
            .ok_or_else(|| py_value_error("native mutation transaction is not pending"))?;
        transaction.require_token(token)?;
        if transaction.mutation.is_none() {
            return Err(py_value_error(
                "native mutation transaction has no prepared mutation",
            ));
        }

        if let Some(PendingMutation::NonUndoableV5o(mutation)) = self
            .pending_mutation
            .as_mut()
            .and_then(|transaction| transaction.mutation.as_mut())
        {
            mutation.commit(&mut self.rnn, &mut self.v5o_state)?;
        }

        let transaction = self
            .pending_mutation
            .take()
            .expect("pending mutation checked above");
        match transaction
            .mutation
            .expect("prepared mutation checked above")
        {
            PendingMutation::NonUndoableV1(_undo) => {
                self.undo_stack.clear();
            }
            PendingMutation::NonUndoableV1Pipeline(mut mutation) => {
                mutation.commit(&mut self.rnn);
                self.undo_stack.clear();
            }
            PendingMutation::NonUndoableV1StateBuild(mut mutation) => {
                mutation.commit(&mut self.rnn);
                self.undo_stack.clear();
            }
            PendingMutation::CommittedV1Gpu => {
                self.gpu_process_committed_rows = 0;
                self.gpu_process_output = (Vec::new(), None, None);
                self.undo_stack.clear();
            }

            PendingMutation::NonUndoableV2o(mut mutation) => {
                mutation.commit(&mut self.rnn);
                self.undo_stack.clear();
            }
            PendingMutation::CommittedV2oGpu => {
                self.gpu_process_committed_rows = 0;
                self.gpu_process_output = (Vec::new(), None, None);
                self.undo_stack.clear();
            }
            PendingMutation::RebuildV2o(_rebuild) => {
                self.loaded_scope = None;
                self.undo_stack.clear();
            }

            PendingMutation::NonUndoableV5o(mutation) => {
                mutation.patch_gpu(&mut self.rnn, self.v5o_state.as_ref());
                self.undo_stack.clear();
            }
            PendingMutation::RebuildV5o(rebuild) => {
                self.v5o_state = Some(rebuild.state);
                self.rnn.v5o_gpu = rebuild.gpu;
                self.loaded_scope = None;
                self.undo_stack.clear();
            }
            PendingMutation::Undoable(frame) => {
                if let super::undo::RuntimeModelUndoFrame::V5o(mutation) = &frame.model {
                    mutation.patch_gpu(&mut self.rnn, self.v5o_state.as_ref());
                }
                self.undo_stack.push_back(frame);
                if self.undo_stack.len() > self.undo_limit {
                    self.undo_stack.pop_front();
                }
            }
        }
        self.last_mutation_finalization = Some((token, false));
        Ok(())
    }

    pub(super) fn abort_mutation_transaction(&mut self, token: u64) -> PyResult<bool> {
        let Some(transaction) = self.pending_mutation.as_ref() else {
            // Finalization is idempotently queryable because a Python signal
            // can be delivered after the native body completed but before its
            // boolean result crossed the binding boundary.
            return match self.last_mutation_finalization {
                Some((finalized_token, aborted)) if finalized_token == token => Ok(aborted),
                _ => Err(py_value_error("native mutation transaction token is stale")),
            };
        };
        transaction.require_token(token)?;
        if matches!(
            transaction.mutation,
            Some(PendingMutation::CommittedV1Gpu | PendingMutation::CommittedV2oGpu)
        ) {
            // V1's scan executor intentionally publishes successful internal
            // GPU prefixes. They cannot be rolled back without retaining the
            // full device history, so abort finalizes that native prefix and
            // directs the facade to publish matching history metadata.
            self.pending_mutation = None;
            self.gpu_process_committed_rows = 0;
            self.gpu_process_output = (Vec::new(), None, None);
            self.undo_stack.clear();
            self.last_mutation_finalization = Some((token, false));
            return Ok(false);
        }
        let transaction = self
            .pending_mutation
            .take()
            .expect("pending mutation checked above");
        let Some(mutation) = transaction.mutation else {
            self.last_mutation_finalization = Some((token, true));
            return Ok(true);
        };
        match mutation {
            PendingMutation::NonUndoableV1(undo) => {
                undo.restore(&mut self.rnn, &mut self.deterministic);
            }
            PendingMutation::NonUndoableV1Pipeline(mut mutation) => {
                mutation.abort(&mut self.deterministic);
            }
            PendingMutation::NonUndoableV1StateBuild(mut mutation) => {
                mutation.abort(&mut self.deterministic);
            }
            PendingMutation::CommittedV1Gpu | PendingMutation::CommittedV2oGpu => {
                unreachable!("committed GPU mutation handled before rollback")
            }

            PendingMutation::Undoable(frame) => {
                let RuntimeUndoFrame { model, live } = frame;
                model
                    .rollback_unpublished(
                        &mut self.rnn,
                        &mut self.deterministic,
                        &mut self.v5o_state,
                        &mut self.v2o_state,
                    )
                    .map_err(py_value_error)?;
                if let Some(live) = live {
                    self.live_session
                        .as_mut()
                        .ok_or_else(|| {
                            py_value_error("live mutation rollback has no active session")
                        })?
                        .rollback_unpublished(live)?;
                }
            }
            PendingMutation::NonUndoableV2o(mutation) => {
                mutation
                    .restore(&mut self.rnn, &mut self.v2o_state)
                    .map_err(py_value_error)?;
            }
            PendingMutation::RebuildV2o(rebuild) => {
                // A GPU replay leaves its states deferred in the scan: drop
                // them with the GPU caches, or the next synchronization
                // would write the aborted replay over the restored maps.
                self.rnn.gpu_process_scan = None;
                self.rnn.invalidate_gpu();
                super::v2o_runtime::RecurrentMaps::default().put_back(&mut self.rnn);
                rebuild.previous_maps.put_back(&mut self.rnn);
                self.v2o_state = rebuild.previous_state;
            }
            PendingMutation::NonUndoableV5o(mutation) => {
                mutation.restore(&mut self.rnn, &mut self.v5o_state)?;
            }
            PendingMutation::RebuildV5o(_rebuild) => {
                // Detached replacement: the old state, scope and undo ring
                // were never mutated, even after many private GPU chunks.
            }
        }
        self.last_mutation_finalization = Some((token, true));
        Ok(true)
    }
}
