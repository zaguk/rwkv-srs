//! Full retained-history reconstruction: catalog membership is decided before
//! answer parsing, and current catalog metadata overrides historical metadata.

use super::*;
use std::collections::BTreeMap;

fn mapping_value<'py>(
    row: &Bound<'py, PyAny>,
    field: columns::Field,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if row.is_exact_instance_of::<PyDict>() {
        return row.downcast::<PyDict>()?.get_item(field.name());
    }
    let row = row
        .downcast::<PyMapping>()
        .map_err(|_| PyValueError::new_err("V5o retained history/catalog row must be a mapping"))?;
    if row.contains(field.name())? {
        row.get_item(field.name()).map(Some)
    } else {
        Ok(None)
    }
}

pub(super) fn parse(
    reviews: &Bound<'_, PyAny>,
    cards: &Bound<'_, PyAny>,
    phase: i64,
) -> PyResult<(Vec<CardMetadata>, Vec<(CardMetadata, Answer)>)> {
    validate_common(0, phase)?;
    let mut catalog = BTreeMap::new();
    for row in cards.iter()? {
        let row = row?;
        let card_id = columns::integer(
            mapping_value(&row, columns::Field::Card)?,
            columns::Field::Card,
        )?;
        validate_common(card_id, phase)?;
        let metadata = columns::parse_metadata(card_id, |field| mapping_value(&row, field))?;
        if catalog.insert(card_id, metadata).is_some() {
            return Err(PyValueError::new_err(
                "V5o catalog contains duplicate card_id",
            ));
        }
    }
    let mut answers = Vec::new();
    if let Ok(batch) = reviews.extract::<PyRef<'_, NativeV5oReviewBatch>>() {
        for row in batch.answers()? {
            if let Some(&metadata) = catalog.get(&row.answer.card_id) {
                push(&mut answers, (metadata, row.answer))?;
            }
        }
    } else {
        for row in reviews.iter()? {
            let row = row?;
            let card_id = columns::integer(
                mapping_value(&row, columns::Field::Card)?,
                columns::Field::Card,
            )?;
            let Some(&metadata) = catalog.get(&card_id) else {
                // Deleted rows must not influence even feature validation.
                continue;
            };
            let parsed =
                columns::parse_row_with_catalog(Kind::Answer, Some((metadata, phase)), |field| {
                    mapping_value(&row, field)
                })?;
            parsed.validate()?;
            let Row::Answer(parsed) = parsed else {
                unreachable!()
            };
            push(&mut answers, (metadata, parsed.answer))?;
        }
    }
    Ok((catalog.into_values().collect(), answers))
}
