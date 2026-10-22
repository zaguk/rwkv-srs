//! Semantic validation for retained summaries before checkpoint publication.

use super::*;

fn probability(value: f64) -> bool {
    value.is_finite() && (0.0..=1.0 + 1e-12).contains(&value)
}
fn moment(moment: &Moments, count: u64) -> bool {
    moment.n <= count
        && [moment.slow, moment.fast, moment.variance]
            .iter()
            .all(|v| v.is_finite() && (0.0..=4.0).contains(v))
        && (moment.n != 0 || (moment.slow == 0.0 && moment.fast == 0.0 && moment.variance == 0.0))
}
fn scope(scope: &Scope, count: u64, failures: u64) -> bool {
    scope.rating_n == count
        && scope.pass_rating_n == count - failures
        && scope.record_n <= count
        && scope.again_n <= failures
        && scope.pass_n <= count - failures
        && (scope.record_n != 0 || scope.record == [0.0; 3])
        && (scope.again_n != 0 || scope.again == 0.0)
        && (scope.pass_n != 0 || scope.pass == 0.0)
        && [scope.again, scope.pass]
            .iter()
            .all(|v| v.is_finite() && (0.0..=2.0).contains(v))
        && scope
            .record
            .iter()
            .chain(&scope.ratings)
            .all(|v| probability(*v))
        && (scope.ratings.iter().sum::<f64>() - f64::from(count > 0)).abs() < 1e-9
}

impl RetainedHistoryState {
    pub(in crate::v5o) fn checkpoint_summary(&self) -> (u64, Option<i64>, Option<i64>, i64) {
        (
            self.globals.n,
            self.globals.previous_finish,
            self.globals.previous_ordinal,
            self.rollover_phase_ms,
        )
    }

    pub(in crate::v5o) fn checkpoint_cards(
        &self,
    ) -> impl Iterator<Item = (CardMetadata, u64, i64, u64)> + '_ {
        self.cards.iter().map(|(id, card)| {
            (
                self.catalog[id],
                card.n,
                card.last_finish.expect("validated retained card"),
                card.position.expect("validated retained card"),
            )
        })
    }

    pub(in crate::v5o) fn checkpoint_days(&self) -> impl Iterator<Item = (i64, u64)> + '_ {
        self.cards
            .values()
            .flat_map(|card| card.days.iter().map(|(day, counts)| (*day, counts[0])))
    }

    pub(in crate::v5o) fn validate_checkpoint(&self) -> Result<()> {
        let rebuilt = Self::new(self.catalog.values().copied(), self.rollover_phase_ms)?;
        if rebuilt.catalog != self.catalog || rebuilt.catalog_creation != self.catalog_creation {
            bail!("invalid V5o checkpoint catalog/creation index");
        }
        let g = &self.globals;
        if g.n > i64::MAX as u64
            || g.failures > g.n
            || (g.n == 0) != g.previous_finish.is_none()
            || (g.n == 0) != g.previous_ordinal.is_none()
            || g.activity
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0 || *v > g.n as f64)
            || !scope(&g.scope, g.n, g.failures)
        {
            bail!("invalid V5o checkpoint retained global summary");
        }
        let mut total = 0u128;
        let mut failures = 0u128;
        let mut positions = BTreeSet::new();
        let mut note_members: BTreeMap<i64, BTreeMap<i64, u64>> = BTreeMap::new();
        let mut deck_counts: BTreeMap<i64, (u64, u64)> = BTreeMap::new();
        for (id, c) in &self.cards {
            let m = self
                .catalog
                .get(id)
                .context("V5o checkpoint card is absent from catalog")?;
            let n = c.n;
            if n == 0
                || n > g.n
                || c.failures > n
                || !(1..=4).contains(&c.previous_rating)
                || c.streak == 0
                || c.streak.unsigned_abs() > n
                || (c.streak < 0) != (c.previous_rating == 1)
                || c.position.is_none_or(|p| p >= g.n || !positions.insert(p))
                || c.last_finish.is_none()
                || c.last_finish > g.previous_finish
                || (c.failures == 0) != c.last_again.is_none()
                || c.last_again > c.last_finish
                || c.recent.iter().any(|v| !probability(*v))
                || c.successful_interval
                    .is_some_and(|v| !v.is_finite() || !(0.0..=32.0).contains(&v))
                || !moment(&c.all_duration, n)
                || !moment(&c.pass_duration, n - c.failures)
                || c.pass_duration.n > c.all_duration.n
            {
                bail!("invalid V5o checkpoint retained card summary");
            }
            let mut daily = [0u128; 3];
            for (day, counts) in &c.days {
                if counts[0] == 0
                    || counts[1] > counts[0]
                    || counts[2] > counts[0] - counts[1]
                    || *day < self.day(i64::MIN)
                    || *day > self.day(c.last_finish.unwrap())
                {
                    bail!("invalid V5o checkpoint retained day counts");
                }
                for i in 0..3 {
                    daily[i] += u128::from(counts[i]);
                }
            }
            if daily[0] != u128::from(n) || daily[1] != u128::from(c.failures) {
                bail!("V5o checkpoint retained day totals disagree");
            }
            if let Some(note_id) = m.note_id {
                note_members
                    .entry(note_id)
                    .or_default()
                    .insert(*id, c.position.unwrap());
            } else if c.note_snapshot != [0; 3] {
                bail!("V5o missing-note card has a sibling snapshot");
            }
            if let Some(deck_id) = m.deck_id {
                let counts = deck_counts.entry(deck_id).or_default();
                counts.0 = counts.0.checked_add(n).context("V5o deck count overflow")?;
                counts.1 = counts
                    .1
                    .checked_add(c.failures)
                    .context("V5o deck failure count overflow")?;
            }
            total += u128::from(n);
            failures += u128::from(c.failures);
        }
        if total != u128::from(g.n)
            || failures != u128::from(g.failures)
            || self.cards.values().filter_map(|c| c.last_finish).max() != g.previous_finish
            || positions.last().copied() != g.n.checked_sub(1)
            || note_members.len() != self.notes.len()
            || deck_counts.len() != self.decks.len()
        {
            bail!("V5o checkpoint retained membership/totals disagree");
        }
        for (id, members) in note_members {
            let note = self
                .notes
                .get(&id)
                .context("V5o checkpoint note state is absent")?;
            let mut counts = [0u128; 3];
            let mut creation = BTreeSet::new();
            for card_id in members.keys() {
                let c = &self.cards[card_id];
                counts[0] += u128::from(c.n);
                counts[1] += u128::from(c.failures);
                counts[2] += c.days.values().map(|day| u128::from(day[2])).sum::<u128>();
                if c.note_snapshot
                    .iter()
                    .zip(note.counts)
                    .any(|(v, current)| *v > current)
                    || c.note_snapshot[0] < c.n
                    || c.note_snapshot[1] < c.failures
                    || c.note_snapshot[1] > c.note_snapshot[0]
                    || c.note_snapshot[2] > c.note_snapshot[0] - c.note_snapshot[1]
                {
                    bail!("invalid V5o checkpoint sibling snapshot");
                }
                if let Some(created) = self.catalog[card_id].card_creation_ms {
                    creation.insert((created, *card_id));
                }
            }
            let latest = members
                .iter()
                .max_by_key(|(_, position)| *position)
                .map(|(id, _)| *id);
            if note.last != members
                || note.latest != latest
                || counts != note.counts.map(u128::from)
                || note.active_creation != creation
                || note.latest_rating != self.cards[&latest.unwrap()].previous_rating
                || self.cards[&latest.unwrap()].note_snapshot != note.counts
            {
                bail!("invalid V5o checkpoint sibling membership/counts");
            }
        }
        for (id, (n, failures)) in deck_counts {
            if !self.decks.get(&id).is_some_and(|s| scope(s, n, failures)) {
                bail!("invalid V5o checkpoint deck summary");
            }
        }
        Ok(())
    }
}
