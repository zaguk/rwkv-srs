//! V5o v1 transport: 24-byte header; homogeneous 24/96-byte query/answer rows.
use super::*;
pub(super) const MAGIC: &[u8; 8] = b"RWSV5B01";
pub(super) const VERSION: u32 = 1;
pub(super) const HEADER: usize = 24;
pub(super) const QUERY_RECORD: usize = 24;
pub(super) const ANSWER_RECORD: usize = 96;
fn record_size(kind: Kind) -> usize {
    match kind {
        Kind::Query => QUERY_RECORD,
        Kind::Answer => ANSWER_RECORD,
    }
}
fn wire_kind(kind: Kind) -> u32 {
    match kind {
        Kind::Query => 0,
        Kind::Answer => 1,
    }
}
fn i64_at(row: &[u8], offset: usize) -> i64 {
    i64::from_le_bytes(row[offset..offset + 8].try_into().unwrap())
}
fn put_i64(row: &mut [u8], offset: usize, value: i64) {
    row[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

pub(super) fn decode(bytes: &[u8]) -> PyResult<NativeV5oReviewBatch> {
    let started = Instant::now();
    if bytes.len() < HEADER || &bytes[..8] != MAGIC {
        return Err(PyValueError::new_err(
            "invalid/truncated V5o record header magic",
        ));
    }
    let header: [u32; 4] = std::array::from_fn(|i| {
        u32::from_le_bytes(bytes[8 + i * 4..12 + i * 4].try_into().unwrap())
    });
    if header[0] != VERSION || header[3] != 0 {
        return Err(PyValueError::new_err(
            "unsupported V5o record version or nonzero reserved header",
        ));
    }
    let kind = match header[1] {
        0 => Kind::Query,
        1 => Kind::Answer,
        _ => return Err(PyValueError::new_err("invalid V5o record kind")),
    };
    let size = record_size(kind);
    let payload = &bytes[HEADER..];
    if header[2] as usize != size || payload.len() % size != 0 {
        return Err(PyValueError::new_err(
            "invalid V5o record size or truncated payload",
        ));
    }
    NativeV5oReviewBatch::collect(
        kind,
        payload.len() / size,
        "record_buffer",
        bytes.len(),
        started,
        payload.chunks_exact(size).map(|row| {
            if kind == Kind::Query {
                return Ok(Row::Query(QueryRow {
                    query: Query {
                        card_id: i64_at(row, 0),
                        target_timestamp_ms: i64_at(row, 8),
                    },
                    phase: i64_at(row, 16),
                }));
            }
            if row[..4].iter().any(|flag| *flag > 1) || row[5] > 1 || row[6..8] != [0, 0] {
                return Err(PyValueError::new_err(
                    "invalid V5o answer presence/boolean/reserved bytes",
                ));
            }
            let mut optional = [None; 4];
            for i in 0..4 {
                let value = i64_at(row, 24 + i * 8);
                if row[i] == 0 && value != 0 {
                    return Err(PyValueError::new_err(
                        "V5o missing optional field must have canonical zero payload",
                    ));
                }
                optional[i] = (row[i] != 0).then_some(value);
            }
            let card_id = i64_at(row, 16);
            Ok(Row::Answer(AnswerRow {
                metadata: CardMetadata {
                    card_id,
                    note_id: optional[0],
                    deck_id: optional[1],
                    preset_id: optional[2],
                    card_creation_ms: optional[3],
                },
                answer: Answer {
                    review_id: i64_at(row, 8),
                    card_id,
                    start_ms: i64_at(row, 56),
                    finish_ms: i64_at(row, 64),
                    duration_ms: i64_at(row, 72),
                    source_ordinal: i64_at(row, 80),
                    rating: row[4],
                    is_original_first_review: row[5] != 0,
                    scheduler_state: None,
                },
                phase: i64_at(row, 88),
            }))
        }),
    )
}
pub(super) fn encoded_len(batch: &NativeV5oReviewBatch) -> PyResult<usize> {
    batch
        .range
        .len()
        .checked_mul(record_size(batch.row_kind()))
        .and_then(|n| n.checked_add(HEADER))
        .ok_or_else(|| PyValueError::new_err("V5o record buffer size overflow"))
}
pub(super) fn encode(batch: &NativeV5oReviewBatch, bytes: &mut [u8]) -> PyResult<()> {
    if bytes.len() != encoded_len(batch)? {
        return Err(PyValueError::new_err(
            "V5o output buffer has the wrong size",
        ));
    }
    bytes[..8].copy_from_slice(MAGIC);
    let kind = batch.row_kind();
    for (i, value) in [VERSION, wire_kind(kind), record_size(kind) as u32, 0]
        .into_iter()
        .enumerate()
    {
        bytes[8 + i * 4..12 + i * 4].copy_from_slice(&value.to_le_bytes());
    }
    match &batch.rows {
        Rows::Query(rows) => {
            for (row, output) in rows[batch.range.clone()]
                .iter()
                .zip(bytes[HEADER..].chunks_exact_mut(QUERY_RECORD))
            {
                put_i64(output, 0, row.query.card_id);
                put_i64(output, 8, row.query.target_timestamp_ms);
                put_i64(output, 16, row.phase);
            }
        }
        Rows::Answer(rows) => {
            for (row, output) in rows[batch.range.clone()]
                .iter()
                .zip(bytes[HEADER..].chunks_exact_mut(ANSWER_RECORD))
            {
                let m = row.metadata;
                let a = row.answer;
                for (i, optional) in [m.note_id, m.deck_id, m.preset_id, m.card_creation_ms]
                    .into_iter()
                    .enumerate()
                {
                    output[i] = u8::from(optional.is_some());
                    put_i64(output, 24 + i * 8, optional.unwrap_or(0));
                }
                output[4] = a.rating;
                output[5] = u8::from(a.is_original_first_review);
                output[6..8].fill(0);
                put_i64(output, 8, a.review_id);
                put_i64(output, 16, a.card_id);
                for (i, value) in [
                    a.start_ms,
                    a.finish_ms,
                    a.duration_ms,
                    a.source_ordinal,
                    row.phase,
                ]
                .into_iter()
                .enumerate()
                {
                    put_i64(output, 56 + i * 8, value);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(batch: &NativeV5oReviewBatch) -> Vec<u8> {
        let mut result = vec![0; encoded_len(batch).unwrap()];
        encode(batch, &mut result).unwrap();
        result
    }

    fn query_batch() -> NativeV5oReviewBatch {
        NativeV5oReviewBatch::collect(
            Kind::Query,
            2,
            "test",
            0,
            Instant::now(),
            [i64::MAX, (1_i64 << 53) + 1].into_iter().map(|id| {
                Ok(Row::Query(QueryRow {
                    query: Query {
                        card_id: id,
                        target_timestamp_ms: i64::MIN,
                    },
                    phase: 86_399_999,
                }))
            }),
        )
        .unwrap()
    }

    #[test]
    fn canonical_query_roundtrip_and_slices_share_storage() {
        let batch = query_batch();
        let encoded = bytes(&batch);
        assert_eq!(encoded.len(), HEADER + QUERY_RECORD * 2);
        let restored = decode(&encoded).unwrap();
        assert_eq!(bytes(&restored), encoded);
        let slice = batch.slice(1, 2).unwrap();
        let (Rows::Query(all), Rows::Query(selected)) = (&batch.rows, &slice.rows) else {
            panic!("wrong kind")
        };
        assert!(Arc::ptr_eq(all, selected));
        assert_eq!(slice.queries().unwrap()[0].query.card_id, (1_i64 << 53) + 1);
        assert_eq!(slice.profile.parse_ns, batch.profile.parse_ns);
        assert_eq!(bytes(&decode(&bytes(&slice)).unwrap()), bytes(&slice));
    }

    #[test]
    fn canonical_answer_roundtrip_preserves_nullable_exact_integers() {
        let row = AnswerRow {
            metadata: CardMetadata {
                card_id: i64::MAX,
                note_id: None,
                deck_id: Some(i64::MIN),
                preset_id: Some(0),
                card_creation_ms: None,
            },
            answer: Answer {
                review_id: i64::MIN,
                card_id: i64::MAX,
                start_ms: i64::MIN,
                finish_ms: i64::MIN + 1001,
                duration_ms: 1001,
                source_ordinal: i64::MAX,
                rating: 4,
                is_original_first_review: false,
                scheduler_state: None,
            },
            phase: 0,
        };
        let batch = NativeV5oReviewBatch::collect(
            Kind::Answer,
            1,
            "test",
            0,
            Instant::now(),
            [Ok(Row::Answer(row))],
        )
        .unwrap();
        let encoded = bytes(&batch);
        assert_eq!(encoded.len(), HEADER + ANSWER_RECORD);
        assert_eq!(&encoded[HEADER..HEADER + 8], &[0, 1, 1, 0, 4, 0, 0, 0]);
        let restored = decode(&encoded).unwrap();
        assert_eq!(restored.answers().unwrap()[0].metadata, row.metadata);
        assert_eq!(bytes(&restored), encoded);
        // Absence is not a sentinel ID: a hidden nonzero payload is invalid.
        let mut corrupt = encoded.clone();
        corrupt[HEADER + 24] = 1;
        assert!(decode(&corrupt).is_err());
        // Signed-i64 timestamps can have a mathematical difference > i64::MAX.
        let mut corrupt = encoded;
        put_i64(&mut corrupt[HEADER..], 64, i64::MAX);
        assert!(decode(&corrupt).is_err());
    }

    #[test]
    fn record_header_bounds_and_untrusted_reservations_are_rejected() {
        let batch = query_batch();
        let encoded = bytes(&batch);
        for n in 0..HEADER {
            assert!(decode(&encoded[..n]).is_err());
        }
        for (offset, value) in [(0, 0), (8, 2), (12, 2), (16, 96), (20, 1)] {
            let mut corrupt = encoded.clone();
            corrupt[offset] = value;
            assert!(decode(&corrupt).is_err());
        }
        assert!(decode(&encoded[..encoded.len() - 1]).is_err());
        let mut values: Vec<AnswerRow> = Vec::new();
        reserve(&mut values, usize::MAX).unwrap();
        assert_eq!(values.capacity(), 0);
    }
}
