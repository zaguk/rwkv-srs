use super::*;

type States = [BTreeMap<i64, BinaryModuleState>; 5];

fn gpu() -> Option<InterleavedGpuBackbone> {
    let weights = crate::v5o::weights::fabricated_weights();
    match InterleavedGpuBackbone::new(&weights.backbone) {
        Ok(value) => Some(value),
        Err(error) if error.to_string().contains("no hardware GPU adapter") => None,
        Err(error) => panic!("available V5o GPU failed initialization: {error:#}"),
    }
}

fn snapshot(states: &States) -> Vec<Vec<(i64, Vec<f32>)>> {
    states
        .iter()
        .enumerate()
        .map(|(stream, states)| {
            states
                .iter()
                .map(|(id, state)| {
                    let mut values = vec![0.0; [3, 4, 2, 3, 4][stream] * FLAT_STATE_LAYER_ELEMENTS];
                    flatten_state_into(state, [3, 4, 2, 3, 4][stream], &mut values).unwrap();
                    (*id, values)
                })
                .collect()
        })
        .collect()
}

fn initial_state() -> States {
    std::array::from_fn(|stream| {
        let layers = [3, 4, 2, 3, 4][stream];
        let values = (0..layers * FLAT_STATE_LAYER_ELEMENTS)
            .map(|index| ((index % 17) as f32 - 8.0) * 0.001)
            .collect();
        let flat = FlatNativeRnnModuleState::from_shared_values(Arc::new(values), 0, layers)
            .unwrap()
            .materialize()
            .unwrap();
        BTreeMap::from([(
            [1, 20, 10, 30, 0][stream],
            BinaryModuleState::from_parts(
                flat.time_x_shift_b1c_by_layer,
                flat.time_state_b1hkk_by_layer,
                flat.channel_state_b1c_by_layer,
            )
            .unwrap(),
        )])
    })
}

fn features(count: usize) -> Vec<f32> {
    (0..count * 275)
        .map(|index| ((index % 31) as f32 - 15.0) * 0.01)
        .collect()
}

#[test]
fn shader_timestamps_preserve_replay_outputs_and_exact_resident_state() {
    let _guard = crate::gpu::gpu_test_guard();
    let Some(mut control) = gpu() else { return };
    let Some(mut profiled) = gpu() else { return };
    if !profiled.executor.context.timestamp_queries {
        eprintln!("skipping shader timestamp differential: adapter has no timestamp queries");
        return;
    }
    control.executor.profile.shader_stages = None;
    profiled.executor.profile.shader_stages = Some(Box::default());
    let host = initial_state();
    let host_before = snapshot(&host);
    let state_bits = |gpu: &InterleavedGpuBackbone| {
        gpu.executor
            .read_resident_process_state()
            .unwrap()
            .states
            .into_iter()
            .map(|(key, state)| {
                (
                    key,
                    state
                        .values()
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>()
    };
    for count in [1, 16, 32] {
        let encoded = features(count);
        let ids = vec![[1, 20, 10, 30, 0]; count];
        let commits: Vec<_> = (0..count).map(|row| count == 1 || row % 2 == 1).collect();
        let expected = control
            .stage_resident_replay(&encoded, &ids, &commits, &host)
            .unwrap();
        let actual = profiled
            .stage_resident_replay(&encoded, &ids, &commits, &host)
            .unwrap();
        assert_eq!(
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        control.commit_resident_replay().unwrap();
        profiled.commit_resident_replay().unwrap();
        assert_eq!(state_bits(&control), state_bits(&profiled));
        assert_eq!(snapshot(&host), host_before);
        assert!(control.executor.profile.shader_stages.is_none());
    }
    let (executions, publications, measured) = profiled
        .executor
        .profile
        .shader_stages
        .as_ref()
        .unwrap()
        .measured();
    assert_eq!((executions, publications), (3, 3));
    use super::super::super::GpuTimestampStage as Stage;
    assert_eq!(measured.pass_counts[Stage::FeatureEncoding as usize], 1);
    assert_eq!(measured.pass_counts[Stage::TopologyGather as usize], 16);
    assert_eq!(measured.pass_counts[Stage::Replay as usize], 16);
    assert_eq!(measured.pass_counts[Stage::StateValidation as usize], 5);
    assert_eq!(measured.pass_counts[Stage::OutputHeads as usize], 1);
    assert_eq!(measured.pass_counts[Stage::ResidentPublication as usize], 5);
    assert!(measured
        .nanoseconds
        .iter()
        .all(|n| n.is_finite() && *n >= 0.0));
    assert!(measured.nanoseconds.iter().sum::<f64>() > 0.0);
    let before = state_bits(&profiled);
    super::super::super::inject_failure_after_next_binary_gpu_execute();
    let error = profiled
        .stage_resident_replay(&features(16), &[[1, 20, 10, 30, 0]; 16], &[true; 16], &host)
        .unwrap_err();
    assert!(error
        .to_string()
        .contains("injected binary-model GPU post-execution failure"));
    assert!(profiled.pending_replay.is_none());
    assert_eq!(state_bits(&profiled), before);
    assert_eq!(snapshot(&host), host_before);

    // Once scatter was submitted, no failed profiling readback may make that
    // arena appear usable or silently publish host metadata. This uses the
    // same fail-closed boundary as device loss during ordinary publication.
    profiled
        .stage_resident_replay(&features(16), &[[1, 20, 10, 30, 0]; 16], &[true; 16], &host)
        .unwrap();
    super::super::super::FAIL_PUBLICATION_TIMESTAMP_READBACK.set(true);
    let error = profiled.commit_resident_replay().unwrap_err();
    assert!(error
        .to_string()
        .contains("injected GPU publication timestamp readback failure"));
    assert!(profiled.executor.process_state_poisoned);
    assert!(profiled.pending_replay.is_some());
    assert_eq!(snapshot(&host), host_before);
    assert!(profiled.abort_resident_replay().is_err());
    assert!(profiled.executor.read_resident_process_state().is_err());
}

#[test]
fn selected_scan_never_silently_falls_back_when_compilation_is_unavailable() {
    let error = require_replay_scan(true, false, Some("adapter exposes too few bindings"))
        .unwrap_err()
        .to_string();
    assert!(error.contains("requires the optional-query associative-scan shaders"));
    assert!(error.contains("adapter exposes too few bindings"));
    assert!(require_replay_scan(true, false, None).is_err());
    assert!(require_replay_scan(true, true, None).is_ok());
    // Explicit diagnostic selection is not an automatic production fallback.
    assert!(require_replay_scan(false, false, None).is_ok());
}

#[test]
fn unavailable_scan_preserves_a_committed_resident_prefix() {
    let _guard = crate::gpu::gpu_test_guard();
    let Some(mut gpu) = gpu() else { return };
    let mut state = initial_state();
    let ids = [[1, 20, 10, 30, 0]; 16];
    let encoded = features(16);
    gpu.stage_resident_replay(&encoded[..275], &ids[..1], &[true], &state)
        .unwrap();
    gpu.commit_resident_replay().unwrap();
    let read_bits = |gpu: &InterleavedGpuBackbone| {
        gpu.executor
            .read_resident_process_state()
            .unwrap()
            .states
            .iter()
            .flat_map(|(_, s)| s.values().iter().map(|x| x.to_bits()).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };
    let before = read_bits(&gpu);
    let pipeline = gpu.executor.associative_scan.take();
    gpu.executor.variable_row_scan = true;
    gpu.executor.associative_scan_unavailable_reason = Some("injected unavailable scan".into());
    let error = gpu
        .stage_resident_replay(&encoded, &ids, &[true; 16], &state)
        .unwrap_err();
    assert!(error.to_string().contains("injected unavailable scan"));
    assert!(gpu.pending_replay.is_none());
    assert_eq!(read_bits(&gpu), before);
    // Even when processing cannot continue, explicit synchronization can
    // recover the successful prefix for an ordinary CPU continuation.
    gpu.synchronize_resident_replay(&mut state).unwrap();
    assert!(!gpu.executor.has_resident_process_state());
    gpu.executor.associative_scan = pipeline;
}

#[test]
fn scan_carry_regions_obey_adapter_alignment_without_changing_logical_rows() {
    for rows in [1, 15, 16, 17, 2048] {
        let bytes = rows * 128 * 4;
        for alignment in [16, 256, 512, 1024, 4096] {
            let stride = scan_carry_stride(bytes, alignment).unwrap();
            assert!(stride >= bytes && stride - bytes < u64::from(alignment));
            for stream in 0..5 {
                assert_eq!(stride * stream % u64::from(alignment), 0);
            }
        }
        assert_eq!(scan_carry_stride(bytes, 256).unwrap(), bytes);
    }
    assert!(scan_carry_stride(512, 0).is_err());
    assert!(scan_carry_stride(u64::MAX, 1024).is_err());
}

#[test]
fn variable_scan_plan_tracks_optional_queries_and_preserves_query_only_entities() {
    let rows = [
        (1, true),
        (1, false),
        (2, false),
        (1, false),
        (1, true),
        (2, false),
        (1, false),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (card_id, commit))| ModelRow {
        ids: BinaryResolvedIds {
            card_id,
            deck_id: 20,
            note_id: 10,
            preset_id: 30,
        },
        commit,
        output_slot: i as u32,
    })
    .collect::<Vec<_>>();
    let topology =
        ModuleTopology::build_with_state(&rows, 0, 3, BinaryGpuBatchMode::Process, true, |_| None)
            .unwrap();
    let batch = PreparedGpuBatch {
        rows,
        feature_values: features(7).into(),
        public_rows: 2,
        output_count: 7,
        feature_preparation_ns: 0,
    };
    let plan =
        ScanModulePlan::build_layout(&topology, &batch, BinaryGpuBatchMode::Process, 1, true)
            .unwrap();
    assert_eq!(plan.sequence_to_original, [0, 1, 3, 4, 6, 2, 5]);
    assert_eq!(
        plan.row_metadata
            .iter()
            .map(|m| m.previous_process_row)
            .collect::<Vec<_>>(),
        [INVALID_INDEX, 0, 0, 0, 3, INVALID_INDEX, INVALID_INDEX]
    );
    assert_eq!(
        plan.row_metadata
            .iter()
            .map(|m| m.flags & SCAN_ROW_COMMIT != 0)
            .collect::<Vec<_>>(),
        [true, false, false, true, false, false, false]
    );
    assert_eq!(
        plan.row_metadata
            .iter()
            .enumerate()
            .filter_map(|(i, m)| (m.flags & SCAN_ROW_LAST_PROCESS != 0).then_some(i))
            .collect::<Vec<_>>(),
        [3]
    );
    assert!(plan.preserve_initial_successor);
    assert_eq!(plan.transform_metadata.len(), 2);
    assert_eq!(plan.final_chunk_metadata.len(), 4);
    assert_eq!(plan.final_chunk_metadata[2].prefix_transform, 1);
    assert_eq!(
        plan.final_chunk_metadata[3].flags,
        SCAN_CHUNK_LAST | SCAN_CHUNK_PRESERVE_STATE
    );
    assert_eq!(plan.final_chunk_metadata[3].prefix_transform, INVALID_INDEX);
    assert!(ScanModulePlan::build(&topology, &batch, BinaryGpuBatchMode::Process, 1).is_err());

    let protected_chunk = scan_chunk_reviews_for_batch(1, batch.rows.len(), false);
    let protected = ScanModulePlan::build_layout(
        &topology,
        &batch,
        BinaryGpuBatchMode::Process,
        protected_chunk,
        true,
    )
    .unwrap();
    assert_eq!(protected.sequence_to_original, plan.sequence_to_original);
    assert!(protected.transform_metadata.is_empty());
    assert_eq!(protected.max_transform_run, 0);
    assert_eq!(protected.final_chunk_metadata.len(), 2);
    assert!(protected.final_chunk_metadata.iter().all(|chunk| {
        chunk.prefix_transform == INVALID_INDEX && chunk.flags & SCAN_CHUNK_LAST != 0
    }));
    assert!(protected.preserve_initial_successor);
    assert_eq!(
        protected.final_chunk_metadata[1].flags,
        SCAN_CHUNK_LAST | SCAN_CHUNK_PRESERVE_STATE
    );
}

#[test]
fn v5o_protected_scan_covers_arbitrary_model_rows() {
    for count in [1, 2, 3, 15, 16, 1023, 1024, 1025, 16383, 16384, 65534] {
        for configured in [1, 3, 512, 1024, 8192] {
            assert_eq!(
                scan_chunk_reviews_for_batch(configured, count, true),
                configured
            );
            let protected = scan_chunk_reviews_for_batch(configured, count, false);
            assert!(protected >= configured && protected * 2 >= count);
            assert_eq!(protected, configured.max(count.div_ceil(2)));
        }
    }
}

#[test]
fn protected_v5o_scan_has_no_prefix_transforms_and_restores_aborted_replay() {
    let _guard = crate::gpu::gpu_test_guard();
    let Some(mut candidate) = gpu() else { return };
    assert!(!candidate.executor.compose_scan_prefixes);
    let _chunks = BinaryGpuTestOverrides::install(Some(1), Some(131072));
    let mut state = initial_state();
    for count in [17, 72, 129] {
        let ids = vec![[1, 20, 10, 30, 0]; count];
        let commits: Vec<_> = (0..count).map(|i| i % 3 != 1).collect();
        let encoded = features(count);
        let output = candidate
            .stage_resident_replay(&encoded, &ids, &commits, &state)
            .unwrap();
        assert!(candidate.executor.profile.last_associative_scan);
        assert_eq!(
            candidate.executor.profile.last_scan_chunk_reviews,
            count.div_ceil(2)
        );
        assert_eq!(candidate.executor.profile.last_max_scan_transforms, 0);
        candidate.abort_resident_replay().unwrap();
        assert_eq!(
            candidate
                .stage_resident_replay(&encoded, &ids, &commits, &state)
                .unwrap(),
            output
        );
        candidate.commit_resident_replay().unwrap();
    }
    let before = candidate.executor.read_resident_process_state().unwrap();
    let before: Vec<_> = before
        .states
        .iter()
        .flat_map(|(_, s)| s.values().iter().map(|x| x.to_bits()).collect::<Vec<_>>())
        .collect();
    let ids = vec![[1, 20, 10, 30, 0]; 129];
    candidate
        .stage_resident_replay(&features(129), &ids, &[false; 129], &state)
        .unwrap();
    candidate.commit_resident_replay().unwrap();
    assert_eq!(candidate.executor.profile.last_max_scan_transforms, 0);
    let after = candidate.executor.read_resident_process_state().unwrap();
    assert_eq!(
        after
            .states
            .iter()
            .flat_map(|(_, s)| s.values().iter().map(|x| x.to_bits()).collect::<Vec<_>>())
            .collect::<Vec<_>>(),
        before
    );
    candidate.synchronize_resident_replay(&mut state).unwrap();
}

#[test]
fn independent_head_replay_preserves_exact_outputs_state_abort_and_queries() {
    let _guard = crate::gpu::gpu_test_guard();
    let Some(mut control) = gpu() else { return };
    let Some(mut candidate) = gpu() else { return };
    for (gpu, independent_heads) in [(&mut control, false), (&mut candidate, true)] {
        let precise_decay = gpu
            .executor
            .associative_scan
            .as_ref()
            .unwrap()
            .precise_decay;
        gpu.executor.associative_scan = Some(
            AssociativeScanPipelines::new_variable_rows(
                &gpu.executor.context,
                precise_decay,
                independent_heads,
                Default::default(),
            )
            .unwrap(),
        );
        gpu.executor.variable_row_scan = true;
        assert!(!gpu.executor.compose_scan_prefixes);
    }
    let _chunks = BinaryGpuTestOverrides::install(Some(1), Some(131072));
    let host = initial_state();
    let host_before = snapshot(&host);
    let state_bits = |gpu: &InterleavedGpuBackbone| {
        gpu.executor
            .read_resident_process_state()
            .unwrap()
            .states
            .into_iter()
            .map(|(key, state)| {
                (
                    key,
                    state
                        .values()
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>()
    };
    for count in [16, 17, 129, 2048] {
        let encoded = features(count);
        let ids = (0..count)
            .map(|row| {
                let card = 1 + (row as i64 / 13) % 3;
                [card, 20, 9 + card, 30, 0]
            })
            .collect::<Vec<_>>();
        // Each newly introduced card/note must have an answer before a query.
        let commits = (0..count)
            .map(|row| row % 13 == 0 || row % 3 != 1)
            .collect::<Vec<_>>();
        let expected = control
            .stage_resident_replay(&encoded, &ids, &commits, &host)
            .unwrap();
        let actual = candidate
            .stage_resident_replay(&encoded, &ids, &commits, &host)
            .unwrap();
        assert_eq!(
            actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        candidate.abort_resident_replay().unwrap();
        let retried = candidate
            .stage_resident_replay(&encoded, &ids, &commits, &host)
            .unwrap();
        assert_eq!(
            retried.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        control.commit_resident_replay().unwrap();
        candidate.commit_resident_replay().unwrap();
        let before = state_bits(&control);
        assert_eq!(state_bits(&candidate), before);
        for gpu in [&mut control, &mut candidate] {
            assert!(gpu.executor.profile.last_associative_scan);
            assert_eq!(gpu.executor.profile.last_max_scan_transforms, 0);
            gpu.stage_resident_replay(&encoded, &ids, &vec![false; count], &host)
                .unwrap();
            gpu.commit_resident_replay().unwrap();
            assert_eq!(state_bits(gpu), before);
        }
        assert_eq!(snapshot(&host), host_before);
    }
}

#[test]
fn variable_scan_replay_matches_legacy_and_preserves_transactional_state() {
    let _guard = crate::gpu::gpu_test_guard();
    let Some(mut legacy) = gpu() else { return };
    legacy.executor.variable_row_scan = false;
    let Some(mut candidate) = gpu() else { return };
    candidate.executor.associative_scan = Some(
        AssociativeScanPipelines::new_variable_rows(
            &candidate.executor.context,
            false,
            false,
            Default::default(),
        )
        .unwrap(),
    );
    candidate.executor.variable_row_scan = true;
    // Keep the historical short component comparison exercising composition;
    // the separate protected test exercises the production V5o policy.
    candidate.executor.compose_scan_prefixes = true;
    let _chunks = BinaryGpuTestOverrides::install(Some(3), Some(131072));
    let mut actual_state = initial_state();
    let mut expected_state = initial_state();
    let ids: Vec<_> = (0..72)
        .map(|i| {
            let card = 1 + (i / 12) % 3;
            [card, 20, 9 + card, 30, 0]
        })
        .collect();
    let commits: Vec<_> = (0..72).map(|i| i % 4 != 1).collect();
    let encoded = features(72);
    for _ in 0..2 {
        let expected = legacy
            .stage_resident_replay(&encoded, &ids, &commits, &expected_state)
            .unwrap();
        legacy.commit_resident_replay().unwrap();
        let actual = candidate
            .stage_resident_replay(&encoded, &ids, &commits, &actual_state)
            .unwrap();
        assert!(candidate.executor.profile.last_associative_scan);
        candidate.abort_resident_replay().unwrap();
        assert_eq!(
            candidate
                .stage_resident_replay(&encoded, &ids, &commits, &actual_state)
                .unwrap(),
            actual
        );
        candidate.commit_resident_replay().unwrap();
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() <= 1e-5, "scan logit {a} != legacy {b}");
        }
    }
    // A long query-only segment must preserve every recurrent byte, including
    // shifts and the sign of zero; it must not publish an identity transform.
    let before = candidate.executor.read_resident_process_state().unwrap();
    let before: Vec<_> = before
        .states
        .iter()
        .flat_map(|(_, s)| s.values().iter().map(|x| x.to_bits()).collect::<Vec<_>>())
        .collect();
    candidate
        .stage_resident_replay(&encoded, &ids, &vec![false; 72], &actual_state)
        .unwrap();
    candidate.commit_resident_replay().unwrap();
    let after = candidate.executor.read_resident_process_state().unwrap();
    assert_eq!(
        after
            .states
            .iter()
            .flat_map(|(_, s)| s.values().iter().map(|x| x.to_bits()).collect::<Vec<_>>())
            .collect::<Vec<_>>(),
        before
    );
    candidate
        .synchronize_resident_replay(&mut actual_state)
        .unwrap();
    legacy
        .synchronize_resident_replay(&mut expected_state)
        .unwrap();
    for (actual, expected) in snapshot(&actual_state)
        .iter()
        .zip(snapshot(&expected_state))
    {
        assert_eq!(actual.len(), expected.len());
        for ((id, a), (expected_id, b)) in actual.iter().zip(expected) {
            assert_eq!(*id, expected_id);
            for (a, b) in a.iter().zip(b) {
                assert!((a - b).abs() <= 1e-5, "scan state {a} != legacy {b}");
            }
        }
    }
}

#[test]
fn resident_replay_stages_without_publishing_and_aborts_only_the_current_batch() {
    let _guard = crate::gpu::gpu_test_guard();
    let Some(mut gpu) = gpu() else { return };
    let mut host = initial_state();
    let untouched = host[0][&1].clone();
    host[0].insert(999, untouched);
    let original = snapshot(&host);
    let ids = [[1, 20, 10, 30, 0]; 2];
    let features = features(2);
    let rows = features
        .chunks_exact(275)
        .map(<[f32]>::to_vec)
        .collect::<Vec<_>>();
    let control = gpu
        .evaluate(&rows, &ids, &[false, true], &host, false)
        .unwrap();
    let logits = gpu
        .stage_resident_replay(&features, &ids, &[false, true], &host)
        .unwrap();
    assert_eq!(logits, control.base_logits);
    assert_eq!(snapshot(&host), original);
    assert!(!gpu.executor.has_resident_process_state());
    assert!(gpu.synchronize_resident_replay(&mut host).is_err());
    assert!(gpu
        .evaluate(&rows, &ids, &[false, true], &host, false)
        .is_err());
    assert!(gpu
        .stage_resident_replay(&features, &ids, &[false, true], &host)
        .is_err());
    gpu.abort_resident_replay().unwrap();
    assert!(!gpu.executor.has_resident_process_state());
    assert!(gpu.commit_resident_replay().is_err());
    assert_eq!(
        gpu.stage_resident_replay(&features, &ids, &[false, true], &host)
            .unwrap(),
        logits
    );
    gpu.commit_resident_replay().unwrap();
    assert!(gpu.executor.has_resident_process_state());
    assert_eq!(snapshot(&host), original);
    assert!(gpu.require_host_replay_state().is_err());
    assert_eq!(gpu.resident_replay_transfer_bytes().1, 0);
    let prefix = gpu.executor.read_resident_process_state().unwrap();
    let prefix_values: Vec<_> = prefix
        .states
        .iter()
        .map(|(_, s)| s.values().to_vec())
        .collect();

    // Later plans gather from resident state, not the now-stale host snapshot.
    gpu.stage_resident_replay(&features, &ids, &[false, true], &host)
        .unwrap();
    assert_eq!(gpu.resident_replay_transfer_bytes().0, 0);
    gpu.abort_resident_replay().unwrap();
    let after = gpu.executor.read_resident_process_state().unwrap();
    assert_eq!(
        after
            .states
            .iter()
            .map(|(_, s)| s.values().to_vec())
            .collect::<Vec<_>>(),
        prefix_values
    );
    gpu.synchronize_resident_replay(&mut host).unwrap();
    assert!(!gpu.executor.has_resident_process_state());
    assert_ne!(snapshot(&host), original);
    let mut expected = initial_state();
    let untouched = expected[0][&1].clone();
    expected[0].insert(999, untouched);
    for (stream, values) in control.next_states.into_iter().enumerate() {
        expected[stream].extend(values);
    }
    assert_eq!(snapshot(&host), snapshot(&expected));
    let expected_bytes: u64 = prefix
        .states
        .iter()
        .map(|(_, s)| (s.values().len() * 4) as u64)
        .sum();
    assert_eq!(gpu.resident_replay_transfer_bytes().2, expected_bytes);
    gpu.synchronize_resident_replay(&mut host).unwrap();
    assert_eq!(gpu.resident_replay_transfer_bytes().2, expected_bytes);
}

#[test]
fn resident_replay_synchronization_error_keeps_both_host_and_device_ownership() {
    let _guard = crate::gpu::gpu_test_guard();
    let Some(mut gpu) = gpu() else { return };
    let mut host = initial_state();
    let original = snapshot(&host);
    gpu.stage_resident_replay(&features(1), &[[1, 20, 10, 30, 0]], &[true], &host)
        .unwrap();
    gpu.commit_resident_replay().unwrap();
    let readback = gpu.executor.read_resident_process_state().unwrap();
    let original_value = readback
        .states
        .iter()
        .find(|(key, _)| *key == EntityKey::User)
        .unwrap()
        .1
        .values()[0];
    // Corrupt the final stream: earlier readback chunks must not have been
    // published to host maps when this last finite-value validation fails.
    let buffer = gpu.executor.process_state_arenas[4]
        .as_ref()
        .unwrap()
        .shards[0]
        .buffer()
        .unwrap();
    gpu.executor
        .context
        .queue
        .write_buffer(&buffer, 0, bytemuck::bytes_of(&f32::NAN));
    assert!(gpu.synchronize_resident_replay(&mut host).is_err());
    assert_eq!(snapshot(&host), original);
    assert!(gpu.executor.has_resident_process_state());
    assert_eq!(gpu.resident_replay_transfer_bytes().2, 0);
    // Restore only the injected bytes; retry must read the same still-owned
    // arena rather than silently accepting the stale CPU snapshot.
    gpu.executor
        .context
        .queue
        .write_buffer(&buffer, 0, bytemuck::bytes_of(&original_value));
    gpu.synchronize_resident_replay(&mut host).unwrap();
    assert_ne!(snapshot(&host), original);
    assert!(!gpu.executor.has_resident_process_state());
    assert!(gpu.resident_replay_transfer_bytes().2 > 0);
}

#[test]
fn resident_replay_corruption_and_execution_failure_preserve_the_committed_prefix() {
    let _guard = crate::gpu::gpu_test_guard();
    let Some(mut gpu) = gpu() else { return };
    let mut host = initial_state();
    let ids = [[1, 20, 10, 30, 0]; 2];
    let features = features(2);
    gpu.stage_resident_replay(&features, &ids, &[false, true], &host)
        .unwrap();
    gpu.commit_resident_replay().unwrap();
    let before = gpu.executor.read_resident_process_state().unwrap();
    let before: Vec<_> = before
        .states
        .iter()
        .map(|(_, s)| s.values().to_vec())
        .collect();
    for corruption in [
        TEST_CORRUPT_PROBABILITY_READBACK,
        TEST_CORRUPT_VALIDATION_READBACK,
    ] {
        TEST_READBACK_CORRUPTION.set(corruption);
        assert!(gpu
            .stage_resident_replay(&features, &ids, &[false, true], &host)
            .is_err());
        assert!(gpu.pending_replay.is_none());
        gpu.executor.ensure_process_state_valid().unwrap();
    }
    FAIL_AFTER_EXECUTE.set(true);
    assert!(gpu
        .stage_resident_replay(&features, &ids, &[false, true], &host)
        .is_err());
    assert!(gpu.pending_replay.is_none());
    let after = gpu.executor.read_resident_process_state().unwrap();
    assert_eq!(
        after
            .states
            .iter()
            .map(|(_, s)| s.values().to_vec())
            .collect::<Vec<_>>(),
        before
    );
    gpu.synchronize_resident_replay(&mut host).unwrap();
    gpu.require_host_replay_state().unwrap();
}

#[test]
fn resident_replay_grows_across_shards_and_preserves_query_only_state() {
    let _guard = crate::gpu::gpu_test_guard();
    let Some(mut gpu) = gpu() else { return };
    for stream in 0..5 {
        let mut arena = ProcessStateArena::new(
            &gpu.executor.context,
            gpu.executor.layer_counts[stream],
            false,
        )
        .unwrap();
        arena.max_entities_per_shard = 2;
        gpu.executor.process_state_arenas[stream] = Some(arena);
    }
    let mut host: States = std::array::from_fn(|_| BTreeMap::new());
    for card in 1..=5 {
        let ids = [[card, card, card, card, 0]; 3];
        gpu.stage_resident_replay(&features(3), &ids, &[true, false, true], &host)
            .unwrap();
        gpu.commit_resident_replay().unwrap();
        assert_eq!(gpu.resident_replay_transfer_bytes().0, 0);
        assert_eq!(gpu.resident_replay_transfer_bytes().1, 0);
        assert!(host.iter().all(BTreeMap::is_empty));
    }
    for stream in 0..4 {
        let arena = gpu.executor.process_state_arenas[stream].as_ref().unwrap();
        assert_eq!(arena.shards.len(), 3);
        assert_eq!(arena.location_by_key.len(), 5);
        assert!(arena.shards.iter().all(|shard| shard.keys.len() <= 2));
    }
    let before = gpu.executor.read_resident_process_state().unwrap();
    let before: Vec<_> = before
        .states
        .iter()
        .map(|(_, s)| s.values().to_vec())
        .collect();
    gpu.stage_resident_replay(&features(1), &[[1, 1, 1, 1, 0]], &[false], &host)
        .unwrap();
    gpu.commit_resident_replay().unwrap();
    let after = gpu.executor.read_resident_process_state().unwrap();
    assert_eq!(
        after
            .states
            .iter()
            .map(|(_, s)| s.values().to_vec())
            .collect::<Vec<_>>(),
        before
    );
    gpu.synchronize_resident_replay(&mut host).unwrap();
    assert_eq!(
        host.iter().map(BTreeMap::len).collect::<Vec<_>>(),
        [5, 5, 5, 5, 1]
    );
}

#[test]
fn resident_replay_invalid_inputs_and_poison_fail_closed() {
    let _guard = crate::gpu::gpu_test_guard();
    let Some(mut gpu) = gpu() else { return };
    let mut host = initial_state();
    let ids = [[1, 20, 10, 30, 0]];
    let mut invalid = features(1);
    invalid[274] = f32::NAN;
    assert!(gpu
        .stage_resident_replay(&invalid, &ids, &[true], &host)
        .is_err());
    assert!(gpu
        .stage_resident_replay(&features(1), &ids, &[], &host)
        .is_err());
    assert!(gpu
        .stage_resident_replay(&features(1), &[[2, 20, 10, 30, 0]], &[false], &host)
        .is_err());
    assert!(gpu
        .stage_resident_replay(&features(1), &[[1, 20, 10, 30, 99]], &[true], &host)
        .is_err());
    assert!(gpu.pending_replay.is_none());
    assert!(!gpu.executor.has_resident_process_state());
    gpu.stage_resident_replay(&features(1), &ids, &[true], &host)
        .unwrap();
    gpu.commit_resident_replay().unwrap();
    let before = snapshot(&host);
    gpu.stage_resident_replay(&features(1), &ids, &[true], &host)
        .unwrap();
    gpu.executor.process_state_poisoned = true;
    assert!(gpu.commit_resident_replay().is_err());
    assert!(gpu.abort_resident_replay().is_err());
    assert!(gpu.synchronize_resident_replay(&mut host).is_err());
    assert!(gpu
        .stage_resident_replay(&features(1), &ids, &[true], &host)
        .is_err());
    assert_eq!(snapshot(&host), before);
    assert!(gpu.executor.process_state_poisoned);
}
