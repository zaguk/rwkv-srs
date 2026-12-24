//! Raw revlog rows: classification, the learn-start rule and per-card raw facts
//! (contract part 1 section 1.2, part 2 section 0).

use super::HashMap;

/// One Anki revlog row. `ivl`, `lastIvl` and `usn` are not inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RawRevlogRow {
    /// `revlog.id`: the finish time in ms.
    pub(crate) id: i64,
    /// `revlog.cid`: the card's raw ID (its creation time in ms).
    pub(crate) cid: i64,
    /// `revlog.ease`: the button, 1-4; 0 for resets/rescheduling (ignored).
    pub(crate) ease: i64,
    /// `revlog.time`: the answer duration in ms.
    pub(crate) time: i64,
    /// `revlog.type`: 0 learn, 1 review, 2 relearn, 3 filtered, 4/5 manual.
    pub(crate) kind: i64,
    /// `revlog.factor`: 0 on a filtered review that did not reschedule (cram).
    pub(crate) factor: i64,
}

impl RawRevlogRow {
    /// Refuse a model row whose duration is negative, or so large that the
    /// review's start time or its duration input cannot be computed in 64
    /// bits (such a row would put a non-finite value into recurrent state).
    pub(crate) fn check_duration(&self) -> Result<(), String> {
        if !self.is_export() {
            return Ok(());
        }
        if self.time < 0 {
            return Err(format!("revlog row {} has a negative duration", self.id));
        }
        if self.time.checked_add(10).is_none() || self.id.checked_sub(self.time).is_none() {
            return Err(format!(
                "revlog row {} has a duration outside the representable range",
                self.id
            ));
        }
        Ok(())
    }

    /// A row of the research export: ease 1-4, cram included.
    ///
    /// A row whose ID or card ID is zero or negative is not one. Both
    /// are creation times in ms, so Anki cannot have written such a row. It
    /// is ignored as an unrated row is, where it would otherwise date a
    /// review to 1970 or add a review of a card that cannot exist.
    pub(crate) fn is_export(&self) -> bool {
        (1..=4).contains(&self.ease) && self.id > 0 && self.cid > 0
    }

    /// Untracked (cram): ease 1-4, filtered, factor 0.
    pub(crate) fn is_cram(&self) -> bool {
        self.is_export() && self.kind == 3 && self.factor == 0
    }

    /// A rated review: ease 1-4 and not cram.
    pub(crate) fn is_rated(&self) -> bool {
        self.is_export() && !(self.kind == 3 && self.factor == 0)
    }
}

/// Which rows of a history online processing commits to recurrent state
/// (`RowOutcome::Retained`): the rated rows of a card from its first learning
/// row on. These rows carry a placement in the history fingerprint, so the
/// rule gives a replayed snapshot and an incrementally built runtime the
/// same chain. An unrated row, a cram row and a rated row of a card that
/// never started learning touch no entity and encode no input, so the card's
/// placement does not matter for them.
///
/// A snapshot replay retains fewer rows of a card that started learning more
/// than once (only those from its last learn start), but the same cards.
#[derive(Default)]
pub(crate) struct CommittedRows {
    started: super::HashSet<i64>,
}

impl CommittedRows {
    /// Whether `row`, the next row in processing order, is committed.
    pub(crate) fn next(&mut self, row: &RawRevlogRow) -> bool {
        if !row.is_rated() {
            return false;
        }
        if row.kind == 0 {
            self.started.insert(row.cid);
            return true;
        }
        self.started.contains(&row.cid)
    }

    /// The cards of `rows` (in processing order) that have a committed row,
    /// each once, in the order of their first committed row.
    pub(crate) fn cards<'a>(rows: impl Iterator<Item = &'a RawRevlogRow>) -> Vec<i64> {
        let mut committed = Self::default();
        let mut seen = super::HashSet::default();
        let mut cards = Vec::new();
        for row in rows {
            if committed.next(row) && seen.insert(row.cid) {
                cards.push(row.cid);
            }
        }
        cards
    }
}

/// `t(X)`: every export card's earliest export row ID.
pub(crate) fn first_exports<'a>(rows: impl Iterator<Item = &'a RawRevlogRow>) -> HashMap<i64, i64> {
    let mut first_export: HashMap<i64, i64> = HashMap::default();
    for row in rows.filter(|row| row.is_export()) {
        first_export
            .entry(row.cid)
            .and_modify(|t| *t = (*t).min(row.id))
            .or_insert(row.id);
    }
    first_export
}

/// A retained review in model order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RetainedReview {
    /// Position of the row in the caller's input.
    pub(crate) ordinal: usize,
    pub(crate) finish: i64,
    pub(crate) duration: i64,
    pub(crate) start: i64,
    pub(crate) cid: i64,
    pub(crate) ease: i64,
    pub(crate) kind: i64,
    /// The card's last learn start: its genuine first review (answer only).
    pub(crate) first: bool,
    /// The card had rated rows before its last learn start (column 47).
    pub(crate) was_reset: bool,
    /// A cram row of the card lies between its previous export row and this
    /// review (column 48).
    pub(crate) untracked: bool,
}

/// What a whole raw snapshot says about retained history and first reviews.
#[derive(Debug, Default)]
pub(crate) struct SnapshotAnalysis {
    pub(crate) reviews: Vec<RetainedReview>,
    /// t(X): every export cid's earliest export row id.
    pub(crate) first_export: HashMap<i64, i64>,
    /// The user's earliest export row id.
    pub(crate) user_first_ms: Option<i64>,
}

/// Apply the raw filter, the last-learn-start rule and the cram flags to a
/// complete snapshot of raw rows (any order; ease-0 rows allowed).
pub(crate) fn analyze_snapshot(rows: &[RawRevlogRow]) -> SnapshotAnalysis {
    let mut first_export: HashMap<i64, i64> = HashMap::default();
    let mut user_first_ms: Option<i64> = None;
    for row in rows.iter().filter(|row| row.is_export()) {
        first_export
            .entry(row.cid)
            .and_modify(|t| *t = (*t).min(row.id))
            .or_insert(row.id);
        user_first_ms = Some(user_first_ms.map_or(row.id, |t| t.min(row.id)));
    }

    // Per card, in (cid, id) order with ties by input position (numpy lexsort
    // is stable). Rated and cram rows together give the cram flags; rated rows
    // alone give the learn starts.
    let mut export: Vec<usize> = (0..rows.len()).filter(|&i| rows[i].is_export()).collect();
    export.sort_by_key(|&i| (rows[i].cid, rows[i].id, i));
    let mut untracked = vec![false; rows.len()];
    for pair in export.windows(2) {
        let (previous, current) = (pair[0], pair[1]);
        if rows[previous].cid == rows[current].cid && rows[previous].is_cram() {
            untracked[current] = true;
        }
    }

    let rated: Vec<usize> = export
        .iter()
        .copied()
        .filter(|&i| rows[i].is_rated())
        .collect();
    let mut keep = vec![false; rows.len()];
    let mut first = vec![false; rows.len()];
    let mut reset = vec![false; rows.len()];
    let mut start = 0;
    while start < rated.len() {
        let cid = rows[rated[start]].cid;
        let mut end = start;
        while end < rated.len() && rows[rated[end]].cid == cid {
            end += 1;
        }
        let mut last_start: Option<usize> = None;
        for position in start..end {
            let kind = rows[rated[position]].kind;
            let learn_start =
                kind == 0 && (position == start || rows[rated[position - 1]].kind != 0);
            if learn_start {
                last_start = Some(position);
            }
        }
        if let Some(last_start) = last_start {
            let had_earlier = last_start > start;
            for (offset, &index) in rated[last_start..end].iter().enumerate() {
                keep[index] = true;
                first[index] = offset == 0;
                reset[index] = had_earlier;
            }
        }
        start = end;
    }

    let mut kept: Vec<usize> = (0..rows.len()).filter(|&i| keep[i]).collect();
    kept.sort_by_key(|&i| (rows[i].id, i));
    let reviews = kept
        .into_iter()
        .map(|i| {
            let row = rows[i];
            RetainedReview {
                ordinal: i,
                finish: row.id,
                duration: row.time,
                start: row.id - row.time,
                cid: row.cid,
                ease: row.ease,
                kind: row.kind,
                first: first[i],
                was_reset: reset[i],
                untracked: untracked[i],
            }
        })
        .collect();
    SnapshotAnalysis {
        reviews,
        first_export,
        user_first_ms,
    }
}
