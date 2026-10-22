//! One exact Python-value parser, shared by mapping and columnar construction.
use super::*;

#[derive(Clone, Copy)]
pub(super) enum Field {
    Card,
    Phase,
    Target,
    Review,
    Start,
    Finish,
    Duration,
    Ordinal,
    Rating,
    First,
    Note,
    Deck,
    Preset,
    Created,
}
impl Field {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Card => "card_id",
            Self::Phase => "rollover_phase_ms",
            Self::Target => "target_timestamp_ms",
            Self::Review => "review_id",
            Self::Start => "review_start_ms",
            Self::Finish => "review_finish_ms",
            Self::Duration => "duration_ms",
            Self::Ordinal => "source_ordinal",
            Self::Rating => "rating",
            Self::First => "is_original_first_review",
            Self::Note => "note_id",
            Self::Deck => "deck_id",
            Self::Preset => "preset_id",
            Self::Created => "card_creation_ms",
        }
    }
}
use Field::*;
const COMMON: [Field; 2] = [Card, Phase];
const ANSWER: [Field; 7] = [Review, Start, Finish, Duration, Ordinal, Rating, First];
const OPTIONAL: [Field; 4] = [Note, Deck, Preset, Created];

fn required<'py>(value: Option<Bound<'py, PyAny>>, field: Field) -> PyResult<Bound<'py, PyAny>> {
    value.ok_or_else(|| {
        PyValueError::new_err(format!(
            "V5o row is missing required field '{}'",
            field.name()
        ))
    })
}
pub(super) fn integer(value: Option<Bound<'_, PyAny>>, field: Field) -> PyResult<i64> {
    parse_exact_i64_value(&required(value, field)?, field.name())
}
fn optional(value: Option<Bound<'_, PyAny>>, field: Field) -> PyResult<Option<i64>> {
    value
        .map(|value| parse_optional_exact_i64_value(&value, field.name()))
        .transpose()
        .map(Option::flatten)
}
pub(super) fn parse_row<'py>(
    kind: Kind,
    value: impl FnMut(Field) -> PyResult<Option<Bound<'py, PyAny>>>,
) -> PyResult<Row> {
    parse_row_with_catalog(kind, None, value)
}

pub(super) fn parse_metadata<'py>(
    card_id: i64,
    mut value: impl FnMut(Field) -> PyResult<Option<Bound<'py, PyAny>>>,
) -> PyResult<CardMetadata> {
    Ok(CardMetadata {
        card_id,
        note_id: optional(value(Note)?, Note)?,
        deck_id: optional(value(Deck)?, Deck)?,
        preset_id: optional(value(Preset)?, Preset)?,
        card_creation_ms: optional(value(Created)?, Created)?,
    })
}

pub(super) fn parse_row_with_catalog<'py>(
    kind: Kind,
    catalog: Option<(CardMetadata, i64)>,
    mut value: impl FnMut(Field) -> PyResult<Option<Bound<'py, PyAny>>>,
) -> PyResult<Row> {
    let (card_id, phase) = match catalog {
        Some((metadata, phase)) => (metadata.card_id, phase),
        None => (integer(value(Card)?, Card)?, integer(value(Phase)?, Phase)?),
    };
    let forbidden = match kind {
        Kind::Query => Finish,
        Kind::Answer => Target,
    };
    if value(forbidden)?.is_some() {
        return Err(PyValueError::new_err(format!(
            "V5o {} cannot contain {}",
            kind.name(),
            forbidden.name()
        )));
    }
    if kind == Kind::Query {
        return Ok(Row::Query(QueryRow {
            query: Query {
                card_id,
                target_timestamp_ms: integer(value(Target)?, Target)?,
            },
            phase,
        }));
    }
    let rating = integer(value(Rating)?, Rating)?;
    // Check before narrowing, so e.g. 257 cannot alias Again.
    if !(1..=4).contains(&rating) {
        return Err(PyValueError::new_err("V5o rating must be in [1, 4]"));
    }
    let answer = Answer {
        review_id: integer(value(Review)?, Review)?,
        card_id,
        start_ms: integer(value(Start)?, Start)?,
        finish_ms: integer(value(Finish)?, Finish)?,
        duration_ms: integer(value(Duration)?, Duration)?,
        source_ordinal: integer(value(Ordinal)?, Ordinal)?,
        rating: rating as u8,
        is_original_first_review: parse_exact_bool_value(
            &required(value(First)?, First)?,
            First.name(),
        )?,
        scheduler_state: None,
    };
    let metadata = match catalog {
        Some((metadata, _)) => metadata,
        None => parse_metadata(card_id, value)?,
    };
    Ok(Row::Answer(AnswerRow {
        answer,
        metadata,
        phase,
    }))
}
pub(super) fn from_columns(
    kind: Kind,
    columns: &Bound<'_, PyMapping>,
) -> PyResult<NativeV5oReviewBatch> {
    let started = Instant::now();
    let forbidden = match kind {
        Kind::Query => Finish,
        Kind::Answer => Target,
    };
    if columns.contains(forbidden.name())? {
        return Err(PyValueError::new_err(format!(
            "V5o {} columns cannot contain {}",
            kind.name(),
            forbidden.name()
        )));
    }
    let mut values: [Option<Bound<'_, PyAny>>; 14] = std::array::from_fn(|_| None);
    let mut length = None;
    let specific: &[Field] = match kind {
        Kind::Query => &[Target],
        Kind::Answer => &ANSWER,
    };
    for &field in COMMON
        .iter()
        .chain(specific)
        .chain(if kind == Kind::Answer {
            OPTIONAL.as_slice()
        } else {
            &[]
        })
    {
        if !columns.contains(field.name())? {
            if (field as usize) >= Note as usize {
                continue;
            }
            return Err(PyValueError::new_err(format!(
                "V5o columns are missing required field '{}'",
                field.name()
            )));
        }
        let column = columns.get_item(field.name())?;
        let count = column.len().map_err(|error| {
            if error.is_instance_of::<PyTypeError>(column.py()) {
                PyValueError::new_err(format!(
                    "V5o column '{}' must be a sized sequence",
                    field.name()
                ))
            } else {
                error
            }
        })?;
        if length.is_some_and(|n| n != count) {
            return Err(PyValueError::new_err(format!(
                "V5o column '{}' has {count} rows; expected {}",
                field.name(),
                length.unwrap()
            )));
        }
        length = Some(count);
        values[field as usize] = Some(column);
    }
    let length = length.unwrap_or(0);
    NativeV5oReviewBatch::collect(
        kind,
        length,
        "columns",
        0,
        started,
        (0..length).map(|index| {
            parse_row(kind, |field| {
                values[field as usize]
                    .as_ref()
                    .map(|column| column.get_item(index))
                    .transpose()
            })
        }),
    )
}
