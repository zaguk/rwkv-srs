use super::{
    tests::{fixture, payload},
    *,
};
use std::io::Cursor;

fn selection() -> Scope {
    Scope {
        card_ids: BTreeSet::from([1, 4]),
        note_ids: BTreeSet::from([10]),
        deck_ids: BTreeSet::from([20]),
        preset_ids: BTreeSet::from([30]),
    }
}

#[test]
fn selective_half_conversion_is_exact_across_repeated_merge_saves() {
    let (model, full) = fixture();
    let original = payload(12345, Some(&full));
    let (_, half) = read_scoped_with_precision(
        &mut Cursor::new(&original),
        &model,
        None,
        None,
        StatePrecision::Fp32,
        StatePrecision::Fp16,
    )
    .unwrap();
    let expected = payload(12345, half.as_ref());
    let scope = selection();
    let (_, partial) = read_scoped_with_precision(
        &mut Cursor::new(&original),
        &model,
        None,
        Some(&scope),
        StatePrecision::Fp32,
        StatePrecision::Fp16,
    )
    .unwrap();
    let partial = partial.unwrap();
    let features = prepare(12345, Some(&partial)).unwrap();
    for (backing, source) in [
        (&original, StatePrecision::Fp32),
        (&expected, StatePrecision::Fp16),
    ] {
        let mut merged = Vec::new();
        merge_with_precision(
            &mut Cursor::new(backing),
            &mut merged,
            &model,
            12345,
            Some(&partial),
            &scope,
            &features,
            source,
            StatePrecision::Fp16,
        )
        .unwrap();
        assert_eq!(merged, expected);
    }
    let saved_partial = payload(12345, Some(&partial));
    let (_, restored) = read_scoped_with_precision(
        &mut Cursor::new(&saved_partial),
        &model,
        Some(&scope),
        None,
        StatePrecision::Fp16,
        StatePrecision::Fp16,
    )
    .unwrap();
    assert_eq!(payload(12345, restored.as_ref()), saved_partial);
}

fn selected(model: &V5oOracle, bytes: &[u8], scope: &Scope) -> RuntimeState {
    read_scoped(&mut Cursor::new(bytes), model, None, Some(scope))
        .unwrap()
        .1
        .unwrap()
}

fn merge_bytes(model: &V5oOracle, original: &[u8], current: &RuntimeState) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    merge(
        &mut Cursor::new(original),
        &mut result,
        model,
        12345,
        Some(current),
        current.checkpoint_scope().unwrap(),
        &prepare(12345, Some(current))?,
    )?;
    Ok(result)
}

#[test]
fn selective_load_keeps_full_causal_state_but_only_scoped_neural_tensors() {
    let (model, full) = fixture();
    let original = payload(12345, Some(&full));
    let scope = selection();
    let partial = selected(&model, &original, &scope);
    assert_eq!(
        full.learned.neural.each_ref().map(|m| m.len()),
        [3, 1, 2, 1, 1]
    );
    assert_eq!(
        partial.learned.neural.each_ref().map(|m| m.len()),
        [1, 1, 1, 1, 1]
    );
    assert_eq!(
        prepare(12345, Some(&full)).unwrap(),
        prepare(12345, Some(&partial)).unwrap()
    );
    let query = Query {
        card_id: 1,
        target_timestamp_ms: 40000,
    };
    assert_eq!(
        partial.predict(&model, query).unwrap(),
        full.predict(&model, query).unwrap()
    );
    assert!(partial
        .predict(
            &model,
            Query {
                card_id: 2,
                ..query
            }
        )
        .unwrap_err()
        .to_string()
        .contains("scope"));
    assert_eq!(merge_bytes(&model, &original, &partial).unwrap(), original);

    let bytes = payload(12345, Some(&partial));
    assert!(bytes.len() < original.len());
    let restored = read_scoped(&mut Cursor::new(&bytes), &model, Some(&scope), None)
        .unwrap()
        .1
        .unwrap();
    assert_eq!(payload(12345, Some(&restored)), bytes);
    assert_eq!(
        restored.predict(&model, query).unwrap(),
        partial.predict(&model, query).unwrap()
    );
    assert!(merge_bytes(&model, &original, &restored).is_err());
    assert!(read(&mut Cursor::new(&bytes), &model).is_err());
    let wider = Scope {
        card_ids: BTreeSet::from([1, 2, 4]),
        ..scope.clone()
    };
    assert!(read_scoped(&mut Cursor::new(&bytes), &model, Some(&scope), Some(&wider)).is_err());
}

#[test]
fn scoped_merge_preserves_new_identity_publication_and_undo_after_save() {
    let (model, mut full) = fixture();
    let original = payload(12345, Some(&full));
    let mut partial = selected(&model, &original, &selection());
    let metadata = CardMetadata {
        card_id: 4,
        note_id: Some(10),
        deck_id: Some(20),
        preset_id: Some(30),
        card_creation_ms: Some(1004),
    };
    let answer = Answer {
        review_id: 41000,
        card_id: 4,
        start_ms: 40000,
        finish_ms: 41000,
        source_ordinal: 40000,
        rating: 3,
        duration_ms: 1000,
        is_original_first_review: true,
        scheduler_state: None,
    };
    let stage = full.prepare_answer_for(&model, metadata, answer).unwrap();
    let full_undo = full.publish(stage).unwrap();
    let stage = partial
        .prepare_answer_for(&model, metadata, answer)
        .unwrap();
    let partial_undo = partial.publish(stage).unwrap();
    let merged = merge_bytes(&model, &original, &partial).unwrap();
    assert_eq!(merged, payload(12345, Some(&full)));
    assert_eq!(merge_bytes(&model, &merged, &partial).unwrap(), merged);
    full.undo(full_undo).unwrap();
    partial.undo(partial_undo).unwrap();
    assert_eq!(merge_bytes(&model, &merged, &partial).unwrap(), original);
    assert_eq!(payload(12345, Some(&full)), original);
}

#[test]
fn omitted_tensors_remain_finite_checked_and_backing_bound() {
    let (model, mut full) = fixture();
    let original = payload(12345, Some(&full));
    let partial = selected(&model, &original, &selection());
    let second = full.learned.neural[0].get_mut(&1).unwrap();
    second.wkv_by_layer[0] = second.wkv_by_layer[0].affine(1.0, 0.125).unwrap();
    let changed = payload(12345, Some(&full));
    assert!(merge_bytes(&model, &changed, &partial)
        .unwrap_err()
        .to_string()
        .contains("omitted state"));

    let features = u64::from_le_bytes(original[..8].try_into().unwrap()) as usize;
    let mut corrupted = original;
    let second_wkv = 8 + features + 8 + (8 + 3 * 4352 * 4) + 8 + 128 * 4;
    corrupted[second_wkv..second_wkv + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    let length = corrupted.len();
    let digest = Sha256::digest(&corrupted[..length - 32]);
    corrupted[length - 32..].copy_from_slice(&digest);
    let error = read_scoped(
        &mut Cursor::new(corrupted),
        &model,
        None,
        Some(&selection()),
    );
    assert!(error.err().unwrap().to_string().contains("non-finite"));
}

#[test]
fn scope_preserves_missing_identity_namespaces_and_rejects_wrong_hierarchy() {
    let (model, full) = fixture();
    let original = payload(12345, Some(&full));
    let scope = Scope {
        card_ids: BTreeSet::from([3]),
        note_ids: BTreeSet::new(),
        deck_ids: BTreeSet::from([20]),
        preset_ids: BTreeSet::from([30]),
    };
    let partial = selected(&model, &original, &scope);
    assert_eq!(
        partial.learned.neural[2]
            .keys()
            .copied()
            .collect::<Vec<_>>(),
        [1]
    );
    assert_eq!(
        partial
            .predict(
                &model,
                Query {
                    card_id: 3,
                    target_timestamp_ms: 40000
                }
            )
            .unwrap(),
        full.predict(
            &model,
            Query {
                card_id: 3,
                target_timestamp_ms: 40000
            }
        )
        .unwrap()
    );
    let wrong = Scope {
        note_ids: BTreeSet::new(),
        ..selection()
    };
    assert!(read_scoped(&mut Cursor::new(original), &model, None, Some(&wrong)).is_err());
}
