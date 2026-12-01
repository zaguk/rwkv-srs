//! Incremental stored-column state (contract part 1 section 3, part 2, and the
//! v2.l/m/n summaries). Each retained review yields an optional query row and
//! an answer row of 52 float64 values, rounded to bf16 later; committing the
//! review then advances the state. Prediction-time query rows use the same
//! code without committing.

use super::HashMap;
use std::f64::consts::{E, PI};

use super::catalog::{CardContext, CardStatic};
use super::{DAY_MS, STORED_WIDTH};

pub(crate) const QUERY_CLOCK_WINDOW_MS: i64 = 300_000;
const MIN_CREATION_MS: i64 = 946_684_800_000;
const MAX_TIMESTAMP_MS: i64 = 4_102_444_800_000;
const CREATION_DELAY_SCALE: f64 = 3.604238877133071;

/// (mean, std) of the query-clock scope gaps: note, deck, preset, user.
const QUERY_GAP_STATS: [(f64, f64); 4] = [
    (10.372659283576848, 4.879214473821364),
    (0.8073000566921588, 2.7446617378541958),
    (0.25484353092828105, 1.522977433444972),
    (0.18731191412553322, 1.2868586052024495),
];
/// (mean, std) of the answer-clock scope gaps: note, deck, preset, user.
const ANSWER_GAP_STATS: [(f64, f64); 4] = [
    (9.5744578250455, 5.062502328722575),
    (1.3479174894512487, 2.827249751760017),
    (0.6450000622649555, 1.8216237797721933),
    (0.5293748476980008, 1.612484814667997),
];

pub(crate) type StoredRow = [f64; STORED_WIDTH];

#[inline]
pub(crate) fn dayof(t: i64, anchor: i64) -> i64 {
    (t - anchor).div_euclid(DAY_MS)
}

#[inline]
fn log_scaled(x: f64, mean: f64, std: f64) -> f64 {
    ((1.0 + 1e-5 + x).ln() - mean) / std
}

/// The bundle's evaluation order, `(seconds % 86400) * (2 pi / 86400)`
/// (`v2_xa_data.py`). Multiplying by 2 and pi one at a time rounds
/// differently at times; bf16 hides that except at zeros of sin and cos
/// (gaps of exactly 12 h for sin, 6 h for cos), where the sign flips.
#[inline]
fn second_of_day_angle(seconds: f64) -> f64 {
    (seconds % 86400.0) * (2.0 * PI / 86400.0)
}

#[inline]
pub(crate) fn scale_elapsed_seconds(x: f64) -> f64 {
    log_scaled(x, 9.96, 5.21)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DayCount {
    pub(crate) reviews: u64,
    pub(crate) firsts: u64,
}

/// A card's retained history so far.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CardHistory {
    pub(crate) last_finish: i64,
    pub(crate) last_index: u64,
    /// Genuine first reviews among committed rows up to and including the
    /// card's previous row.
    pub(crate) firsts_at_last: u64,
    pub(crate) first_finish: i64,
    /// dayof(Q[c0]) and dayof(S[c0]) of the card's first retained review.
    pub(crate) first_query_day: i64,
    pub(crate) first_answer_day: i64,
    /// S[c0]: start of the card's first retained review (creation delay).
    pub(crate) first_start: i64,
    pub(crate) last_pass_seconds: f64,
    pub(crate) longest_pass_seconds: f64,
    /// Distinct answer days, sorted.
    pub(crate) study_days: Vec<i64>,
}

/// Per-review values that do not come from the history state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ReviewFacts {
    pub(crate) cid: i64,
    pub(crate) finish: i64,
    pub(crate) duration: i64,
    pub(crate) ease: i64,
    pub(crate) kind: i64,
    pub(crate) first: bool,
    pub(crate) was_reset: bool,
    pub(crate) untracked: bool,
}

impl ReviewFacts {
    pub(crate) fn start(&self) -> i64 {
        self.finish - self.duration
    }
}

/// One review's model rows before rounding, and the calendar day offsets.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ReviewRows {
    pub(crate) query: Option<StoredRow>,
    pub(crate) answer: StoredRow,
    /// (day, first day) relative to the origin, query and answer clocks.
    pub(crate) query_days: (i64, i64),
    pub(crate) answer_days: (i64, i64),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct HistoryState {
    /// The day anchor; only its phase within a day matters.
    pub(crate) anchor: i64,
    /// dayof(S[0]): origin of column 17 and the calendar day offsets.
    pub(crate) origin_day: Option<i64>,
    pub(crate) last_finish: Option<i64>,
    pub(crate) index: u64,
    pub(crate) firsts: u64,
    pub(crate) day_counts: HashMap<i64, DayCount>,
    pub(crate) cards: HashMap<i64, CardHistory>,
    pub(crate) note_last: HashMap<i64, i64>,
    pub(crate) deck_last: HashMap<i64, i64>,
    pub(crate) preset_last: HashMap<i64, i64>,
}

struct FamilyInputs<'a> {
    t: i64,
    card: Option<&'a CardHistory>,
    first: bool,
    own_finish: i64,
    origin_day: i64,
    ctx: &'a CardContext,
    query_family: bool,
}

impl HistoryState {
    pub(crate) fn new(anchor: i64) -> Self {
        Self {
            anchor,
            ..Self::default()
        }
    }

    /// The query clock for a presentation starting at `start`.
    pub(crate) fn query_clock(&self, start: i64) -> i64 {
        match self.last_finish {
            Some(last) if start - last < QUERY_CLOCK_WINDOW_MS => last,
            _ => start,
        }
    }

    fn family(&self, inputs: &FamilyInputs<'_>, out: &mut StoredRow) -> Result<(), String> {
        let anchor = self.anchor;
        let t = inputs.t;
        let day_t = dayof(t, anchor);
        let first = inputs.first;
        let card = inputs.card;
        if !first && card.is_none() {
            return Err("a card's first retained review must be its learn start".to_string());
        }
        let has_p = !first && card.is_some();
        // A genuine first review has no previous row even when the history
        // holds the card (it cannot: a first review starts the card).
        let previous = if has_p { card } else { None };
        out[0] = match previous {
            None => -1.51 / 1.62,
            Some(card) => log_scaled(
                (day_t - dayof(card.last_finish, anchor)).max(0) as f64,
                1.51,
                1.62,
            ),
        };
        let first_finish = if first {
            inputs.own_finish
        } else {
            card.expect("checked above").first_finish
        };
        let cumulative_days = if first {
            0
        } else {
            (day_t - dayof(first_finish, anchor)).max(0)
        };
        out[1] = log_scaled(cumulative_days as f64, 2.14, 2.25);
        if let Some(card) = previous {
            let s = (((t - card.last_finish) as f64) / 1000.0).max(0.0);
            let angle = second_of_day_angle(s);
            out[2] = log_scaled(s, 9.96, 5.21);
            out[3] = angle.sin();
            out[4] = angle.cos();
        }
        let span_known = first || has_p;
        if span_known {
            let s = (((t - first_finish) as f64) / 1000.0).max(0.0);
            let angle = second_of_day_angle(s);
            out[5] = log_scaled(s, 10.86, 5.8);
            out[6] = angle.sin();
            out[7] = angle.cos();
        }
        let gap_days = match self.last_finish {
            Some(last) => (day_t - dayof(last, anchor)).max(0),
            None => 0,
        };
        out[16] = (E + gap_days as f64).ln().ln();
        let o = day_t - inputs.origin_day;
        out[17] = (o.rem_euclid(7) - 3) as f64 / 3.0;
        let counts = self.day_counts.get(&day_t).copied().unwrap_or_default();
        let count_first = counts.firsts + u64::from(first);
        out[20] = ((3 + count_first) as f64).ln() - 2.55;
        out[20] /= 1.41;
        out[21] = (((3 + counts.reviews) as f64).ln() - 4.59) / 1.30;
        let (stats, block) = if inputs.query_family {
            (&QUERY_GAP_STATS, 24)
        } else {
            (&ANSWER_GAP_STATS, 30)
        };
        let lasts = [
            self.note_last.get(&inputs.ctx.note_key).copied(),
            self.deck_last.get(&inputs.ctx.deck_key).copied(),
            self.preset_last.get(&inputs.ctx.preset_key).copied(),
            self.last_finish,
        ];
        for (j, last) in lasts.into_iter().enumerate() {
            if let Some(last) = last {
                let gap = ((t - last) as f64) / 1000.0;
                let (mean, std) = stats[j];
                out[block + j] = log_scaled(gap.max(0.0), mean, std);
                out[38 + j] = 1.0;
            }
        }
        let phase = (t - anchor).rem_euclid(DAY_MS);
        // The bundle's order, `(phase % DAY_MS) * (2 pi / DAY_MS)` (see
        // second_of_day_angle).
        let angle = phase as f64 * (2.0 * PI / DAY_MS as f64);
        out[block + 4] = angle.sin();
        out[block + 5] = angle.cos();
        out[36] = f64::from(u8::from(has_p));
        out[37] = f64::from(u8::from(span_known));
        Ok(())
    }

    /// Columns 13-15, 18, 19, 42-51 (the same on a review's query and answer
    /// rows).
    fn shared(
        &self,
        facts: &ReviewFacts,
        card: Option<&CardHistory>,
        ctx: &CardContext,
        card_static: &CardStatic,
        out: &mut StoredRow,
    ) {
        out[13] = f64::from(u8::from(!ctx.present));
        out[14] = f64::from(u8::from(!ctx.present));
        out[15] = f64::from(u8::from(!ctx.deck_known));
        let previous = if facts.first { None } else { card };
        let (new_between, reviews_between) = match previous {
            Some(card) => (
                self.firsts - card.firsts_at_last,
                self.index.saturating_sub(card.last_index + 1),
            ),
            None => (0, 0),
        };
        out[18] = (((3 + new_between) as f64).ln() - 2.945) / 2.011;
        out[19] = (((3 + reviews_between) as f64).ln() - 4.64) / 2.59;

        let start_of_card = match previous {
            Some(card) => card.first_start,
            None => facts.start(),
        };
        let creation = facts.cid;
        out[42] = if ctx.present
            && (MIN_CREATION_MS..MAX_TIMESTAMP_MS).contains(&creation)
            && (MIN_CREATION_MS..MAX_TIMESTAMP_MS).contains(&start_of_card)
            && creation <= start_of_card
        {
            (((start_of_card - creation) as f64) / 1000.0)
                .max(0.0)
                .ln_1p()
                / CREATION_DELAY_SCALE
        } else {
            -1.0
        };
        out[43] = card_static.order_placeholder;
        out[44] = card_static.order_trust;
        out[45] = card_static.likely_batch;
        out[46] = card_static.likely_premade;
        out[47] = f64::from(u8::from(facts.was_reset));
        out[48] = f64::from(u8::from(facts.untracked));
        let (last, longest, days) = match previous {
            Some(card) => (
                card.last_pass_seconds,
                card.longest_pass_seconds,
                card.study_days.len(),
            ),
            None => (0.0, 0.0, 0),
        };
        out[49] = scale_elapsed_seconds(last);
        out[50] = scale_elapsed_seconds(longest);
        out[51] = (days as f64).ln_1p() / 100f64.ln_1p();
    }

    /// The model rows of one retained review, from the committed state.
    pub(crate) fn review_rows(
        &self,
        facts: &ReviewFacts,
        ctx: &CardContext,
        card_static: &CardStatic,
    ) -> Result<ReviewRows, String> {
        let start = facts.start();
        let origin_day = self.origin_day.unwrap_or_else(|| dayof(start, self.anchor));
        let card = self.cards.get(&facts.cid);
        let query_clock = self.query_clock(start);

        let mut answer = [0.0; STORED_WIDTH];
        self.family(
            &FamilyInputs {
                t: start,
                card,
                first: facts.first,
                own_finish: facts.finish,
                origin_day,
                ctx,
                query_family: false,
            },
            &mut answer,
        )?;
        self.shared(facts, card, ctx, card_static, &mut answer);
        answer[8] = (((10 + facts.duration) as f64).ln() - 8.9) / 1.07;
        if (1..=4).contains(&facts.ease) {
            answer[8 + facts.ease as usize] = 1.0;
        }
        answer[22] = if facts.first {
            -2.0
        } else {
            (facts.kind - 1) as f64
        };

        let query = if facts.first {
            None
        } else {
            let mut query = [0.0; STORED_WIDTH];
            self.family(
                &FamilyInputs {
                    t: query_clock,
                    card,
                    first: false,
                    own_finish: facts.finish,
                    origin_day,
                    ctx,
                    query_family: true,
                },
                &mut query,
            )?;
            self.shared(facts, card, ctx, card_static, &mut query);
            query[23] = 1.0;
            Some(query)
        };

        let answer_day = dayof(start, self.anchor);
        let query_day = dayof(query_clock, self.anchor);
        let (first_query_day, first_answer_day) = match card {
            Some(card) if !facts.first => (card.first_query_day, card.first_answer_day),
            _ => (query_day, answer_day),
        };
        Ok(ReviewRows {
            query,
            answer,
            query_days: (query_day - origin_day, first_query_day - origin_day),
            answer_days: (answer_day - origin_day, first_answer_day - origin_day),
        })
    }

    /// A prediction-time query row for a card with retained history, at an
    /// arbitrary target time (the query clock applies the 5-minute rule
    /// against the last committed finish). Nothing is committed.
    pub(crate) fn query_row(
        &self,
        cid: i64,
        target_ms: i64,
        ctx: &CardContext,
        card_static: &CardStatic,
        was_reset: bool,
        untracked: bool,
    ) -> Result<(StoredRow, (i64, i64)), String> {
        let card = self.cards.get(&cid).ok_or_else(|| {
            format!("card {cid} has no retained answer yet; there is nothing to predict")
        })?;
        let origin_day = self
            .origin_day
            .expect("a committed card implies a committed first review");
        let query_clock = self.query_clock(target_ms);
        let facts = ReviewFacts {
            cid,
            finish: target_ms,
            duration: 0,
            ease: 0,
            kind: 0,
            first: false,
            was_reset,
            untracked,
        };
        let mut query = [0.0; STORED_WIDTH];
        self.family(
            &FamilyInputs {
                t: query_clock,
                card: Some(card),
                first: false,
                own_finish: target_ms,
                origin_day,
                ctx,
                query_family: true,
            },
            &mut query,
        )?;
        self.shared(&facts, Some(card), ctx, card_static, &mut query);
        query[23] = 1.0;
        let query_day = dayof(query_clock, self.anchor);
        Ok((
            query,
            (query_day - origin_day, card.first_query_day - origin_day),
        ))
    }

    /// Advance the state past one retained review (after `review_rows`).
    pub(crate) fn commit(&mut self, facts: &ReviewFacts, ctx: &CardContext) {
        let anchor = self.anchor;
        let start = facts.start();
        if self.origin_day.is_none() {
            self.origin_day = Some(dayof(start, anchor));
        }
        let query_clock = self.query_clock(start);
        let finish_day = dayof(facts.finish, anchor);
        let firsts_after = self.firsts + u64::from(facts.first);
        let index = self.index;
        let previous_finish = if facts.first {
            None
        } else {
            self.cards.get(&facts.cid).map(|card| card.last_finish)
        };
        let interval =
            previous_finish.map_or(0.0, |last| (((start - last) as f64) / 1000.0).max(0.0));
        let answer_day = dayof(start, anchor);
        if facts.first {
            self.cards.insert(
                facts.cid,
                CardHistory {
                    last_finish: facts.finish,
                    last_index: index,
                    firsts_at_last: firsts_after,
                    first_finish: facts.finish,
                    first_query_day: dayof(query_clock, anchor),
                    first_answer_day: answer_day,
                    first_start: start,
                    last_pass_seconds: 0.0,
                    longest_pass_seconds: 0.0,
                    study_days: Vec::new(),
                },
            );
        }
        let card = self
            .cards
            .get_mut(&facts.cid)
            .expect("a non-first retained review follows the card's first");
        if facts.ease >= 2 {
            card.last_pass_seconds = interval;
            card.longest_pass_seconds = card.longest_pass_seconds.max(interval);
        }
        if let Err(position) = card.study_days.binary_search(&answer_day) {
            card.study_days.insert(position, answer_day);
        }
        card.last_finish = facts.finish;
        card.last_index = index;
        card.firsts_at_last = firsts_after;

        let count = self.day_counts.entry(finish_day).or_default();
        count.reviews += 1;
        count.firsts += u64::from(facts.first);
        self.note_last.insert(ctx.note_key, facts.finish);
        self.deck_last.insert(ctx.deck_key, facts.finish);
        self.preset_last.insert(ctx.preset_key, facts.finish);
        self.last_finish = Some(facts.finish);
        self.index += 1;
        self.firsts = firsts_after;
    }
}
