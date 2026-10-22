//! Immutable V5o transport. Mapping and column inputs share exact parsing;
//! canonical little-endian records share the same normalized-row validation.

use crate::py_state::{
    parse_exact_bool_value, parse_exact_i64_value, parse_optional_exact_i64_value,
};
use crate::v5o::{
    history::HistoryState,
    runtime::{Answer, Query},
    CardMetadata,
};
use pyo3::{
    exceptions::{PyMemoryError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyBytes, PyDict, PyMapping},
};
use std::{ops::Range, sync::Arc, time::Instant};

mod columns;
mod retained;
mod wire;

#[derive(Clone, Copy)]
pub(super) struct QueryRow {
    pub query: Query,
    pub phase: i64,
}
#[derive(Clone, Copy)]
pub(super) struct AnswerRow {
    pub metadata: CardMetadata,
    pub answer: Answer,
    pub phase: i64,
}
#[derive(Clone)]
enum Rows {
    Query(Arc<[QueryRow]>),
    Answer(Arc<[AnswerRow]>),
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Query,
    Answer,
}
impl Kind {
    fn parse(value: &str) -> PyResult<Self> {
        match value {
            "query" => Ok(Self::Query),
            "answer" => Ok(Self::Answer),
            _ => Err(PyValueError::new_err(
                "V5o batch kind must be 'query' or 'answer'",
            )),
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::Query => "query",
            Self::Answer => "answer",
        }
    }
}
enum Row {
    Query(QueryRow),
    Answer(AnswerRow),
}

#[derive(Clone, Copy)]
struct Profile {
    parse_ns: u128,
    source: &'static str,
    source_payload_bytes: usize,
}

#[pyclass(frozen)]
#[derive(Clone)]
pub(crate) struct NativeV5oReviewBatch {
    rows: Rows,
    range: Range<usize>,
    profile: Profile,
}

fn validate_common(card_id: i64, phase: i64) -> PyResult<()> {
    if card_id < 0 {
        return Err(PyValueError::new_err("V5o card_id must be nonnegative"));
    }
    if !(0..86_400_000).contains(&phase) {
        return Err(PyValueError::new_err(
            "V5o rollover_phase_ms must be in [0, 86400000)",
        ));
    }
    Ok(())
}
impl Row {
    fn validate(&self) -> PyResult<()> {
        match self {
            Self::Query(row) => validate_common(row.query.card_id, row.phase),
            Self::Answer(row) => {
                let a = &row.answer;
                validate_common(a.card_id, row.phase)?;
                if !(1..=4).contains(&a.rating) {
                    return Err(PyValueError::new_err("V5o rating must be in [1, 4]"));
                }
                if a.duration_ms < 0
                    || i128::from(a.finish_ms) - i128::from(a.start_ms) != i128::from(a.duration_ms)
                {
                    return Err(PyValueError::new_err("V5o duration_ms must be nonnegative and equal review_finish_ms - review_start_ms"));
                }
                Ok(())
            }
        }
    }
}
fn push<T>(values: &mut Vec<T>, value: T) -> PyResult<()> {
    values
        .try_reserve(1)
        .map_err(|e| PyMemoryError::new_err(e.to_string()))?;
    values.push(value);
    Ok(())
}
/// Do not turn an untrusted Python length hint into an unbounded reservation.
fn reserve<T>(values: &mut Vec<T>, reported_len: usize) -> PyResult<()> {
    if reported_len
        .checked_mul(std::mem::size_of::<T>())
        .is_some_and(|n| n <= 256 * 1024 * 1024)
    {
        values
            .try_reserve_exact(reported_len)
            .map_err(|e| PyMemoryError::new_err(e.to_string()))?;
    }
    Ok(())
}
fn length_hint(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    match value.len() {
        Ok(n) => Ok(n),
        Err(error) if error.is_instance_of::<PyTypeError>(value.py()) => Ok(0),
        Err(error) => Err(error),
    }
}

impl NativeV5oReviewBatch {
    pub(super) fn retained_answers(
        reviews: &Bound<'_, PyAny>,
        cards: &Bound<'_, PyAny>,
        phase: i64,
    ) -> PyResult<(Vec<CardMetadata>, Vec<(CardMetadata, Answer)>)> {
        retained::parse(reviews, cards, phase)
    }

    fn collect(
        kind: Kind,
        reported_len: usize,
        source: &'static str,
        source_payload_bytes: usize,
        started: Instant,
        rows: impl IntoIterator<Item = PyResult<Row>>,
    ) -> PyResult<Self> {
        let mut queries = Vec::new();
        let mut answers = Vec::new();
        match kind {
            Kind::Query => reserve(&mut queries, reported_len)?,
            Kind::Answer => reserve(&mut answers, reported_len)?,
        }
        for row in rows {
            let row = row?;
            row.validate()?;
            match (kind, row) {
                (Kind::Query, Row::Query(row)) => push(&mut queries, row)?,
                (Kind::Answer, Row::Answer(row)) => push(&mut answers, row)?,
                _ => {
                    return Err(PyValueError::new_err(
                        "V5o batch contains a mismatched row kind",
                    ))
                }
            }
        }
        let (rows, len) = match kind {
            Kind::Query => {
                let n = queries.len();
                (Rows::Query(queries.into()), n)
            }
            Kind::Answer => {
                let n = answers.len();
                (Rows::Answer(answers.into()), n)
            }
        };
        Ok(Self {
            rows,
            range: 0..len,
            profile: Profile {
                parse_ns: started.elapsed().as_nanos(),
                source,
                source_payload_bytes,
            },
        })
    }
    fn row_kind(&self) -> Kind {
        match self.rows {
            Rows::Query(_) => Kind::Query,
            Rows::Answer(_) => Kind::Answer,
        }
    }
    pub(super) fn queries(&self) -> PyResult<&[QueryRow]> {
        match &self.rows {
            Rows::Query(rows) => Ok(&rows[self.range.clone()]),
            Rows::Answer(_) => Err(PyValueError::new_err(
                "V5o prediction requires a query batch",
            )),
        }
    }
    pub(super) fn answers(&self) -> PyResult<&[AnswerRow]> {
        match &self.rows {
            Rows::Answer(rows) => Ok(&rows[self.range.clone()]),
            Rows::Query(_) => Err(PyValueError::new_err(
                "V5o processing requires an answer batch",
            )),
        }
    }
}

#[pymethods]
impl NativeV5oReviewBatch {
    #[classattr]
    const MAGIC: &'static [u8] = wire::MAGIC;
    #[classattr]
    const SCHEMA_VERSION: u32 = wire::VERSION;
    #[classattr]
    const HEADER_SIZE: usize = wire::HEADER;
    #[classattr]
    const QUERY_RECORD_SIZE: usize = wire::QUERY_RECORD;
    #[classattr]
    const ANSWER_RECORD_SIZE: usize = wire::ANSWER_RECORD;

    #[new]
    #[pyo3(signature = (reviews, *, kind))]
    fn new(reviews: &Bound<'_, PyAny>, kind: &str) -> PyResult<Self> {
        let started = Instant::now();
        let kind = Kind::parse(kind)?;
        let length = length_hint(reviews)?;
        let rows = reviews.iter()?.enumerate().map(|(index, row)| {
            let row = row?;
            // Built-in dictionaries avoid PyMapping contains/get double lookup.
            if row.is_exact_instance_of::<PyDict>() {
                let row = row.downcast::<PyDict>()?;
                columns::parse_row(kind, |field| row.get_item(field.name()))
            } else {
                let row = row.downcast::<PyMapping>().map_err(|_| {
                    PyValueError::new_err(format!("V5o batch row {index} must be a mapping"))
                })?;
                columns::parse_row(kind, |field| {
                    if row.contains(field.name())? {
                        row.get_item(field.name()).map(Some)
                    } else {
                        Ok(None)
                    }
                })
            }
        });
        Self::collect(kind, length, "mappings", 0, started, rows)
    }
    #[staticmethod]
    fn from_columns(kind: &str, columns: &Bound<'_, PyMapping>) -> PyResult<Self> {
        columns::from_columns(Kind::parse(kind)?, columns)
    }
    #[staticmethod]
    fn from_record_buffer(py: Python<'_>, records: &[u8]) -> PyResult<Self> {
        py.allow_threads(|| wire::decode(records))
    }
    fn to_record_buffer<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        PyBytes::new_bound_with(py, wire::encoded_len(self)?, |output| {
            wire::encode(self, output)
        })
    }
    fn transport_profile<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let result = PyDict::new_bound(py);
        result.set_item("schema_version", wire::VERSION)?;
        result.set_item("kind", self.kind())?;
        result.set_item("row_count", self.range.len())?;
        result.set_item("parse_ns", self.profile.parse_ns)?;
        result.set_item("source", self.profile.source)?;
        result.set_item("source_payload_bytes", self.profile.source_payload_bytes)?;
        result.set_item("encoded_bytes", wire::encoded_len(self)?)?;
        result.set_item("native_payload_count", 1)?;
        Ok(result)
    }
    fn __len__(&self) -> usize {
        self.range.len()
    }
    fn history_prefix(&self, py: Python<'_>, limit: usize) -> PyResult<(u64, Option<i64>, String)> {
        let rows = self.answers()?;
        py.allow_threads(|| {
            let mut history = HistoryState::default();
            for row in rows.iter().take(limit) {
                history = history
                    .advance(row.metadata, row.answer, row.phase)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
            }
            Ok((history.count, history.last_review_id, history.hex_digest()))
        })
    }
    #[getter]
    fn kind(&self) -> &'static str {
        self.row_kind().name()
    }
    fn slice(&self, start: usize, stop: usize) -> PyResult<Self> {
        if start > stop || stop > self.range.len() {
            return Err(PyValueError::new_err("V5o batch slice is out of range"));
        }
        Ok(Self {
            rows: self.rows.clone(),
            range: (self.range.start + start)..(self.range.start + stop),
            profile: self.profile,
        })
    }
}
