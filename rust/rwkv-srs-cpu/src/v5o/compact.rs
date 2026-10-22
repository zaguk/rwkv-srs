//! Small prediction-error memory, separate from neural scheduling and clocks.
//! Speculative scoring is read-only; only an explicitly paired answer commits.

use std::collections::BTreeMap;

use super::journal::MapJournal;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

pub const CHANNELS: usize = 8;
pub const RESIDUAL_LIMIT: f32 = 2.0;

#[derive(Clone, Debug)]
pub(crate) struct CompactWeights {
    card_decay: [f32; CHANNELS],
    user_decay: [f32; CHANNELS],
    card_read: [f32; CHANNELS],
    user_read: [f32; CHANNELS],
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl CompactWeights {
    pub(crate) fn new(
        card_decay_logits: [f32; CHANNELS],
        user_decay_logits: [f32; CHANNELS],
        card_read: [f32; CHANNELS],
        user_read: [f32; CHANNELS],
    ) -> Result<Self> {
        if card_decay_logits
            .iter()
            .chain(&user_decay_logits)
            .chain(&card_read)
            .chain(&user_read)
            .any(|x| !x.is_finite())
        {
            bail!("V5o compact weights must be finite");
        }
        Ok(Self {
            card_decay: card_decay_logits.map(sigmoid),
            user_decay: user_decay_logits.map(sigmoid),
            card_read,
            user_read,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PendingPrediction {
    pub card_id: i64,
    pub user_id: i64,
    pub event_id: i64,
    pub probability: f32,
    pub label: Option<bool>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompactState {
    pub cards: BTreeMap<i64, [f32; CHANNELS]>,
    pub users: BTreeMap<i64, [f32; CHANNELS]>,
    pub pending: Option<PendingPrediction>,
}

pub(crate) struct CompactUpdate {
    card_id: i64,
    user_id: i64,
    card: [f32; CHANNELS],
    user: [f32; CHANNELS],
}

pub(crate) struct CompactUndo {
    card: Option<(i64, Option<[f32; CHANNELS]>)>,
    user: Option<(i64, Option<[f32; CHANNELS]>)>,
    pending: Option<PendingPrediction>,
}

#[derive(Default)]
pub(super) struct CompactBatchUndo {
    cards: MapJournal<i64, [f32; CHANNELS]>,
    users: MapJournal<i64, [f32; CHANNELS]>,
    pending: Option<Option<PendingPrediction>>,
}

impl CompactBatchUndo {
    pub fn record(&mut self, undo: CompactUndo) {
        if let Some(entry) = undo.card {
            self.cards.record(entry);
        }
        if let Some(entry) = undo.user {
            self.users.record(entry);
        }
        self.pending.get_or_insert(undo.pending);
    }

    pub fn restore(self, state: &mut CompactState) {
        self.cards.restore(&mut state.cards);
        self.users.restore(&mut state.users);
        if let Some(pending) = self.pending {
            state.pending = pending;
        }
    }
}

impl CompactState {
    pub(crate) fn corrected_logit(
        &self,
        weights: &CompactWeights,
        card_id: i64,
        user_id: i64,
        base: f32,
    ) -> Result<f32> {
        let zero = [0.0; CHANNELS];
        let card = self.cards.get(&card_id).unwrap_or(&zero);
        let user = self.users.get(&user_id).unwrap_or(&zero);
        let card_dot: f32 = weights.card_read.iter().zip(card).map(|(w, x)| w * x).sum();
        let user_dot: f32 = weights.user_read.iter().zip(user).map(|(w, x)| w * x).sum();
        let logit = base + RESIDUAL_LIMIT * ((card_dot + user_dot) / RESIDUAL_LIMIT).tanh();
        if !base.is_finite() || !logit.is_finite() {
            bail!("V5o compact correction produced a non-finite logit");
        }
        Ok(logit)
    }

    pub(crate) fn begin_query(&mut self, pending: PendingPrediction) -> Result<()> {
        if self.pending.is_some() {
            bail!("V5o already has a pending paired query");
        }
        if !pending.probability.is_finite() || !(0.0..=1.0).contains(&pending.probability) {
            bail!("V5o pending probability must be finite and in [0, 1]");
        }
        self.pending = Some(pending);
        Ok(())
    }

    /// Validate pairing and calculate both updates before any neural or
    /// deterministic state is published. A learning/anchor answer has no
    /// prediction error and leaves both stores untouched.
    pub(crate) fn prepare_answer(
        &self,
        weights: &CompactWeights,
        card_id: i64,
        user_id: i64,
        event_id: i64,
        passed: Option<bool>,
    ) -> Result<Option<CompactUpdate>> {
        let Some(pending) = &self.pending else {
            return Ok(None);
        };
        if (pending.card_id, pending.user_id, pending.event_id) != (card_id, user_id, event_id) {
            bail!("V5o answer does not match its pending query");
        }
        if passed.is_some() && pending.label.is_some() && passed != pending.label {
            bail!("V5o answer differs from the offline query label");
        }
        let label = passed
            .or(pending.label)
            .ok_or_else(|| anyhow::anyhow!("V5o live answer requires its actual outcome"))?;
        self.prepare_innovation(weights, card_id, user_id, pending.probability, label)
            .map(Some)
    }

    /// Ordinary process() derives its own immediate probability without ever
    /// publishing a pending ranking query. Both paths share the same update.
    pub(crate) fn prepare_innovation(
        &self,
        weights: &CompactWeights,
        card_id: i64,
        user_id: i64,
        probability: f32,
        passed: bool,
    ) -> Result<CompactUpdate> {
        if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
            bail!("V5o innovation probability must be finite and in [0, 1]");
        }
        let innovation = f32::from(passed) - probability;
        let zero = [0.0; CHANNELS];
        let old_card = self.cards.get(&card_id).unwrap_or(&zero);
        let old_user = self.users.get(&user_id).unwrap_or(&zero);
        let card = std::array::from_fn(|i| {
            weights.card_decay[i] * old_card[i] + (1.0 - weights.card_decay[i]) * innovation
        });
        let user = std::array::from_fn(|i| {
            weights.user_decay[i] * old_user[i] + (1.0 - weights.user_decay[i]) * innovation
        });
        if card.iter().chain(&user).any(|x| !x.is_finite()) {
            bail!("V5o compact update produced non-finite state");
        }
        Ok(CompactUpdate {
            card_id,
            user_id,
            card,
            user,
        })
    }

    pub(crate) fn commit_answer(&mut self, update: Option<CompactUpdate>) {
        self.publish(update);
    }

    pub(crate) fn publish(&mut self, update: Option<CompactUpdate>) -> CompactUndo {
        let mut undo = CompactUndo {
            card: None,
            user: None,
            pending: self.pending.clone(),
        };
        if let Some(update) = update {
            undo.card = Some((
                update.card_id,
                self.cards.insert(update.card_id, update.card),
            ));
            undo.user = Some((
                update.user_id,
                self.users.insert(update.user_id, update.user),
            ));
            self.pending = None;
        }
        undo
    }

    pub(crate) fn undo(&mut self, undo: CompactUndo) {
        for (map, entry) in [(&mut self.cards, undo.card), (&mut self.users, undo.user)] {
            if let Some((id, previous)) = entry {
                match previous {
                    Some(previous) => {
                        map.insert(id, previous);
                    }
                    None => {
                        map.remove(&id);
                    }
                }
            }
        }
        // A stage without innovation cannot consume a paired query. In ordinary
        // processing pending is always None; paired qualification also restores
        // the exact pre-answer pending observation.
        self.pending = undo.pending;
    }

    pub fn validate(&self) -> Result<()> {
        if self
            .cards
            .values()
            .chain(self.users.values())
            .flatten()
            .any(|x| !x.is_finite() || !(-1.0..=1.0).contains(x))
        {
            bail!("V5o compact state must be finite and in [-1, 1]");
        }
        if let Some(pending) = &self.pending {
            if !pending.probability.is_finite() || !(0.0..=1.0).contains(&pending.probability) {
                bail!("V5o pending probability must be finite and in [0, 1]");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_update_is_unclipped_observation_count_decay() {
        let weights = CompactWeights::new([0.0; 8], [0.0; 8], [0.0; 8], [0.0; 8]).unwrap();
        let mut state = CompactState::default();
        assert!(state
            .prepare_answer(&weights, 1, 0, 1, Some(true))
            .unwrap()
            .is_none());
        assert!(state.cards.is_empty());
        state
            .begin_query(PendingPrediction {
                card_id: 1,
                user_id: 0,
                event_id: 2,
                probability: 0.0,
                label: None,
            })
            .unwrap();
        let before = state.clone();
        assert!(state.prepare_answer(&weights, 1, 0, 3, Some(true)).is_err());
        assert_eq!(state, before);
        let update = state.prepare_answer(&weights, 1, 0, 2, Some(true)).unwrap();
        state.commit_answer(update);
        assert_eq!(state.cards[&1], [0.5; 8]);
        assert_eq!(state.users[&0], [0.5; 8]);
        assert!(state.pending.is_none());
        state
            .begin_query(PendingPrediction {
                card_id: 2,
                user_id: 0,
                event_id: i64::MAX,
                probability: 1.0,
                label: Some(false),
            })
            .unwrap();
        let update = state
            .prepare_answer(&weights, 2, 0, i64::MAX, None)
            .unwrap();
        state.commit_answer(update);
        assert_eq!(state.cards[&1], [0.5; 8]);
        assert_eq!(state.cards[&2], [-0.5; 8]);
        assert_eq!(state.users[&0], [-0.25; 8]);
    }

    #[test]
    fn speculative_correction_is_observational_and_pending_roundtrips() {
        let weights = CompactWeights::new([0.0; 8], [0.0; 8], [1.0; 8], [1.0; 8]).unwrap();
        let mut state = CompactState::default();
        state.cards.insert(11, [0.5; 8]);
        state.users.insert(0, [-0.125; 8]);
        let before = state.clone();
        assert_eq!(
            state.corrected_logit(&weights, 11, 0, 0.25).unwrap(),
            0.25 + 2.0 * (3.0f32 / 2.0).tanh()
        );
        assert_eq!(state, before);
        state
            .begin_query(PendingPrediction {
                card_id: 11,
                user_id: 0,
                event_id: 9_007_199_254_740_993,
                probability: 0.75,
                label: None,
            })
            .unwrap();
        let restored: CompactState =
            serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
        assert_eq!(state, restored);
        assert!(state
            .prepare_answer(&weights, 11, 0, 9_007_199_254_740_993, None)
            .is_err());
    }
}
