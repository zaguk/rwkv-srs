//! First-before rollback for the ordered readable replay path. The exclusive
//! borrow prevents observation of provisional state; Drop restores it on any
//! ordinary error or unwind. Public Python publication attaches its own owning
//! transaction rather than allowing this borrow to escape through Python.

use anyhow::{bail, Result};

use super::super::encoding::EncodingBatchUndo;
use super::super::history::HistoryState;
use super::super::learned_state::LearnedBatchUndo;
use super::super::retained::RetainedBatchUndo;
use super::super::timing::TimingBatchUndo;
use super::{
    Answer, AnswerOutput, CardMetadata, CpuExecution, RuntimeState, RuntimeUndo, V5oOracle,
};

mod gpu;
mod pipeline;

#[derive(Default)]
struct BatchJournal {
    encoding: EncodingBatchUndo,
    retained: RetainedBatchUndo,
    timing: TimingBatchUndo,
    learned: LearnedBatchUndo,
    history: Option<HistoryState>,
    neural_deferred: Option<bool>,
}

impl BatchJournal {
    fn record(&mut self, undo: RuntimeUndo) {
        self.history.get_or_insert(undo.history);
        self.encoding.record(undo.encoding);
        self.retained.record(undo.retained);
        self.timing.record(undo.timing);
        self.learned.record(undo.learned);
    }

    fn restore(self, state: &mut RuntimeState) {
        if let Some(previous) = self.neural_deferred {
            state.neural_deferred = previous;
        }
        if let Some(history) = self.history {
            state.history = history;
        }
        self.learned.restore(&mut state.learned);
        self.timing.restore(&mut state.timing);
        self.retained.restore(&mut state.retained);
        self.encoding.restore(&mut state.encoding);
    }
}

pub(crate) struct BatchUndo {
    owner: u64,
    after_head: u64,
    previous_head: u64,
    journal: BatchJournal,
}

impl std::fmt::Debug for BatchUndo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("V5oBatchUndo")
            .field("owner", &self.owner)
            .field("after_head", &self.after_head)
            .finish_non_exhaustive()
    }
}

impl BatchUndo {
    pub(crate) fn gpu_touched(&self) -> Option<[Vec<i64>; 5]> {
        self.journal.learned.gpu_touched()
    }

    pub fn restore(self, state: &mut RuntimeState) -> Result<()> {
        if state.owner != self.owner || state.head != self.after_head {
            bail!("V5o batch undo is foreign, stale, or not the latest mutation");
        }
        self.journal.restore(state);
        state.head = self.previous_head;
        state.epoch = state.epoch.wrapping_add(1);
        Ok(())
    }
}

pub(super) struct BatchGuard<'a> {
    state: &'a mut RuntimeState,
    previous_head: u64,
    journal: Option<BatchJournal>,
}

impl<'a> BatchGuard<'a> {
    pub(super) fn new(state: &'a mut RuntimeState) -> Self {
        let previous_head = state.head;
        Self {
            state,
            previous_head,
            journal: Some(BatchJournal::default()),
        }
    }

    pub(super) fn apply(&mut self, model: &V5oOracle, answer: Answer) -> Result<AnswerOutput> {
        let metadata = self.state.retained.metadata(answer.card_id)?;
        self.apply_for(model, metadata, answer)
    }

    fn apply_for(
        &mut self,
        model: &V5oOracle,
        metadata: CardMetadata,
        answer: Answer,
    ) -> Result<AnswerOutput> {
        self.apply_for_execution(model, metadata, answer, CpuExecution::Oracle)
    }

    fn apply_for_execution(
        &mut self,
        model: &V5oOracle,
        metadata: CardMetadata,
        answer: Answer,
        execution: CpuExecution,
    ) -> Result<AnswerOutput> {
        let stage = self
            .state
            .prepare_answer_for_execution(model, metadata, answer, execution)?;
        let output = stage.output;
        let undo = self.state.publish(stage)?;
        self.journal
            .as_mut()
            .expect("uncommitted transaction")
            .record(undo);
        Ok(output)
    }

    fn commit(mut self) {
        self.journal = None;
    }

    fn defer(mut self) -> BatchUndo {
        BatchUndo {
            owner: self.state.owner,
            after_head: self.state.head,
            previous_head: self.previous_head,
            journal: self.journal.take().expect("uncommitted transaction"),
        }
    }
}

impl Drop for BatchGuard<'_> {
    fn drop(&mut self) {
        if let Some(journal) = self.journal.take() {
            journal.restore(self.state);
            self.state.head = self.previous_head;
            self.state.epoch = self.state.epoch.wrapping_add(1);
        }
    }
}

impl RuntimeState {
    #[cfg(any(test, feature = "v5o-qualification"))]
    pub(crate) fn qualify_process_pipeline(
        &mut self,
        model: &V5oOracle,
        answers: &[(CardMetadata, Answer)],
        output: bool,
        kernel: crate::portable_simd::CpuSimdKernel,
    ) -> Result<(Vec<AnswerOutput>, BatchUndo)> {
        pipeline::process(self, model, answers, output, kernel)
    }

    /// Applied state remains paired with an owning first-before rollback token
    /// until the public caller commits its result and history metadata.
    pub fn process_many_for_deferred(
        &mut self,
        model: &V5oOracle,
        answers: &[(CardMetadata, Answer)],
        output: bool,
    ) -> Result<(Vec<AnswerOutput>, BatchUndo)> {
        self.process_many_for_deferred_execution(model, answers, output, CpuExecution::Oracle)
    }

    pub fn process_many_for_deferred_execution(
        &mut self,
        model: &V5oOracle,
        answers: &[(CardMetadata, Answer)],
        output: bool,
        execution: CpuExecution,
    ) -> Result<(Vec<AnswerOutput>, BatchUndo)> {
        self.check_model(model)?;
        self.require_host_neural()?;
        if let CpuExecution::Fast(kernel) = execution {
            if answers.len() >= 32 && pipeline::enabled() {
                return pipeline::process(self, model, answers, output, kernel);
            }
        }
        self.process_many_ordered_deferred(model, answers, output, execution)
    }

    pub(crate) fn process_many_ordered_deferred(
        &mut self,
        model: &V5oOracle,
        answers: &[(CardMetadata, Answer)],
        output: bool,
        execution: CpuExecution,
    ) -> Result<(Vec<AnswerOutput>, BatchUndo)> {
        self.check_model(model)?;
        let mut results = Vec::with_capacity(if output { answers.len() } else { 0 });
        let mut transaction = BatchGuard::new(self);
        for (metadata, answer) in answers {
            let result = transaction.apply_for_execution(model, *metadata, *answer, execution)?;
            if output {
                results.push(result);
            }
        }
        Ok((results, transaction.defer()))
    }

    fn execute_many(
        &mut self,
        model: &V5oOracle,
        answers: &[Answer],
        output: bool,
    ) -> Result<Vec<AnswerOutput>> {
        // Empty calls must still reject a mismatched model.
        self.check_model(model)?;
        let mut results = Vec::with_capacity(if output { answers.len() } else { 0 });
        let mut transaction = BatchGuard::new(self);
        for answer in answers {
            let result = transaction.apply(model, *answer)?;
            if output {
                results.push(result);
            }
        }
        transaction.commit();
        Ok(results)
    }

    pub fn process_many(
        &mut self,
        model: &V5oOracle,
        answers: &[Answer],
    ) -> Result<Vec<AnswerOutput>> {
        self.execute_many(model, answers, true)
    }

    pub fn build_state_only(&mut self, model: &V5oOracle, answers: &[Answer]) -> Result<usize> {
        self.execute_many(model, answers, false)?;
        Ok(answers.len())
    }
}
