//! Scope selects recurrent tensors, not the global causal/identity protocol.

use super::*;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Scope {
    pub card_ids: BTreeSet<i64>,
    pub note_ids: BTreeSet<i64>,
    pub deck_ids: BTreeSet<i64>,
    pub preset_ids: BTreeSet<i64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::v5o::runtime) struct PartialState {
    pub scope: Scope,
    /// Stable across answers and repeated merge-saves: only omitted neural
    /// records contribute. None means the source was already partial.
    pub omitted_digest: Option<[u8; 32]>,
}

impl Scope {
    pub(crate) fn validate(&self) -> Result<()> {
        if self.card_ids.iter().any(|id| *id < 0) {
            bail!("V5o checkpoint scope contains a negative card identity");
        }
        Ok(())
    }

    pub(crate) fn is_subset_of(&self, other: &Self) -> bool {
        self.card_ids.is_subset(&other.card_ids)
            && self.note_ids.is_subset(&other.note_ids)
            && self.deck_ids.is_subset(&other.deck_ids)
            && self.preset_ids.is_subset(&other.preset_ids)
    }

    pub(crate) fn require(&self, metadata: CardMetadata) -> Result<()> {
        if !self.card_ids.contains(&metadata.card_id)
            || metadata
                .note_id
                .is_some_and(|id| !self.note_ids.contains(&id))
            || metadata
                .deck_id
                .is_some_and(|id| !self.deck_ids.contains(&id))
            || metadata
                .preset_id
                .is_some_and(|id| !self.preset_ids.contains(&id))
        {
            bail!("V5o review identity is outside the selectively loaded checkpoint scope");
        }
        Ok(())
    }

    pub(super) fn slots(&self, state: &RuntimeState) -> Result<[BTreeSet<i64>; STREAMS]> {
        self.validate()?;
        let mut selected = std::array::from_fn(|_| BTreeSet::new());
        for (metadata, ..) in state.retained.checkpoint_cards() {
            let card = self.card_ids.contains(&metadata.card_id);
            if card {
                // Detect mismatched seed metadata at restore, before a query
                // could accidentally read an omitted hierarchy as fresh state.
                self.require(metadata)?;
            }
            let keep = [
                card,
                metadata
                    .deck_id
                    .map_or(true, |id| self.deck_ids.contains(&id)),
                metadata
                    .note_id
                    .map_or(card, |id| self.note_ids.contains(&id)),
                metadata
                    .preset_id
                    .map_or(true, |id| self.preset_ids.contains(&id)),
                true,
            ];
            let identity = state.encoding.prepare(keys(metadata))?.row;
            for stream in 0..STREAMS {
                if keep[stream] {
                    selected[stream].insert(identity.state_ids[stream]);
                }
            }
        }
        Ok(selected)
    }
}

impl RuntimeState {
    pub(crate) fn set_empty_checkpoint_scope(&mut self, scope: Scope) -> Result<()> {
        if self.history.count != 0 || self.learned.neural.iter().any(|m| !m.is_empty()) {
            bail!("V5o initial checkpoint scope requires an empty runtime");
        }
        scope.validate()?;
        self.partial_checkpoint = Some(PartialState {
            scope,
            omitted_digest: Some(omitted_hasher().finalize().into()),
        });
        Ok(())
    }

    pub(crate) fn checkpoint_scope(&self) -> Option<&Scope> {
        self.partial_checkpoint.as_ref().map(|p| &p.scope)
    }

    pub(in crate::v5o::runtime) fn require_checkpoint_scope(
        &self,
        metadata: CardMetadata,
    ) -> Result<()> {
        if let Some(scope) = self.checkpoint_scope() {
            scope.require(metadata)?;
        }
        Ok(())
    }
}

pub(super) fn omitted_hasher() -> Sha256 {
    let mut hash = Sha256::new();
    hash.update(b"rwkv_srs_v5o_omitted_neural_v1");
    hash
}
