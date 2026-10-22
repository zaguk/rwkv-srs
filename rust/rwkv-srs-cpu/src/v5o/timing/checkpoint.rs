//! Cross-check exact clocks and temporal counters against retained summaries.

use super::*;
use crate::v5o::retained::RetainedHistoryState;
use anyhow::Context;

impl TimingState {
    pub(in crate::v5o) fn validate_checkpoint(
        &self,
        retained: &RetainedHistoryState,
    ) -> Result<()> {
        let (count, finish, ordinal, phase) = retained.checkpoint_summary();
        let g = &self.globals;
        if self.rollover_phase_ms != phase
            || g.n != count
            || g.previous_finish != finish
            || g.previous_ordinal != ordinal
            || g.new_cards > count
            || (count == 0) != g.first_days.is_none()
            || g.activity_after
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0 || *v > count as f64)
        {
            bail!("V5o checkpoint timing/global summaries disagree");
        }
        let mut notes: BTreeMap<i64, i64> = BTreeMap::new();
        let mut decks: BTreeMap<i64, i64> = BTreeMap::new();
        let mut presets: BTreeMap<i64, (i64, u64)> = BTreeMap::new();
        let mut missing_deck = None;
        let mut missing_preset = None;
        let mut days: BTreeMap<i64, [u64; 2]> = BTreeMap::new();
        for (day, n) in retained.checkpoint_days() {
            days.entry(day).or_default()[0] = days
                .get(&day)
                .map_or(0, |v| v[0])
                .checked_add(n)
                .context("V5o day count overflow")?;
        }
        let mut new_cards = 0;
        let mut cards = 0;
        let mut first_days_present = count == 0;
        for (metadata, n, last_finish, position) in retained.checkpoint_cards() {
            cards += 1;
            let card = self
                .cards
                .get(&metadata.card_id)
                .context("V5o checkpoint timing card is absent")?;
            if card.metadata != metadata
                || card.last_finish != last_finish
                || card.last_position != position
                || card.first_start > card.first_finish
                || card.first_finish > last_finish
                || card.new_cards_at_last > g.new_cards
                || card.first_days[1] != self.day(card.first_start)
                || card.first_days[0] < self.day(card.first_start) - 1
                || card.first_days[0] > self.day(card.first_finish)
                || (!card.prefix_unknown && card.new_cards_at_last == 0)
            {
                bail!("invalid V5o checkpoint card timing anchors");
            }
            if let Some(global) = g.first_days {
                // The first committed card owns the initial query/answer days.
                first_days_present |= card.first_days == global;
                if global
                    .iter()
                    .any(|day| !(self.day(i64::MIN)..=self.day(i64::MAX)).contains(day))
                {
                    bail!("invalid V5o checkpoint global calendar origin");
                }
            }
            if !card.prefix_unknown {
                new_cards += 1;
                days.entry(self.day(card.first_finish)).or_default()[1] += 1;
            }
            if let Some(id) = metadata.note_id {
                notes
                    .entry(id)
                    .and_modify(|v| *v = (*v).max(last_finish))
                    .or_insert(last_finish);
            }
            if let Some(id) = metadata.deck_id {
                decks
                    .entry(id)
                    .and_modify(|v| *v = (*v).max(last_finish))
                    .or_insert(last_finish);
            } else {
                missing_deck = Some(missing_deck.map_or(last_finish, |v: i64| v.max(last_finish)));
            }
            if let Some(id) = metadata.preset_id {
                let entry = presets.entry(id).or_insert((last_finish, 0));
                entry.0 = entry.0.max(last_finish);
                entry.1 = entry
                    .1
                    .checked_add(n)
                    .context("V5o preset count overflow")?;
            } else {
                missing_preset =
                    Some(missing_preset.map_or(last_finish, |v: i64| v.max(last_finish)));
            }
        }
        if cards != self.cards.len()
            || new_cards != g.new_cards
            || self.notes != notes
            || self.decks != decks
            || self.days != days
            || g.missing_deck_finish != missing_deck
            || g.missing_preset_finish != missing_preset
            || self.presets.len() != presets.len()
            || !first_days_present
        {
            bail!("V5o checkpoint timing membership/day counts disagree");
        }
        for (id, (last_finish, n)) in presets {
            let preset = self
                .presets
                .get(&id)
                .context("V5o checkpoint preset is absent")?;
            if preset.last_finish != last_finish
                || preset.endpoint_durations.len() > 25
                || preset.endpoint_durations.len() as u64 > n
                || preset
                    .endpoint_durations
                    .iter()
                    .any(|v| !(1..=i64::MAX / 1000).contains(v))
            {
                bail!("invalid V5o checkpoint endpoint ring");
            }
        }
        Ok(())
    }
}
