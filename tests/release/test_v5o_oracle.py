"""Minimal installed-wheel V5o model selection and CPU lifecycle smoke."""

import pytest

from rwkv_srs import LiveCandidateSeed, RWKV_SRS, V5oReviewBatch
from tests.release.v5o_model_fixture import write_synthetic_v5o_model


@pytest.mark.parametrize("math", [None, "fp32", "fp16"])
def test_v5o_accepts_prediction_math_without_initializing_gpu(tmp_path, math):
    model = tmp_path / "v5o.safetensors"
    write_synthetic_v5o_model(model)
    with RWKV_SRS(model=model, cpu_mode="fast", gpu_prediction_math=math) as runtime:
        assert runtime.gpu_prediction_math == (math or "fp32")
        assert runtime.gpu_profile() is None


@pytest.mark.parametrize("mode", ["oracle", "fast", "scalar"])
def test_v5o_retained_history_rebuild(tmp_path, monkeypatch, mode):
    if mode == "scalar":
        monkeypatch.setenv("RWKV_SRS_DISABLE_SIMD", "1")
        mode = "fast"
    model = tmp_path / "v5o.safetensors"
    write_synthetic_v5o_model(model)
    row = dict(
        review_id=6000,
        card_id=1,
        note_id=10,
        deck_id=20,
        preset_id=None,
        card_creation_ms=1001,
        review_start_ms=5000,
        review_finish_ms=6000,
        duration_ms=1000,
        source_ordinal=0,
        rollover_phase_ms=0,
        rating=3,
        is_original_first_review=True,
    )
    catalog = dict(
        card_id=1, note_id=None, deck_id=99, preset_id=30, card_creation_ms=900
    )
    with (
        RWKV_SRS(model=model, seed=17, cpu_mode=mode) as runtime,
        RWKV_SRS(model=model, seed=17, cpu_mode=mode) as control,
    ):
        runtime.undoable_process(row, num_threads=1)
        before = tmp_path / "before.bin"
        runtime.save_checkpoint(before)

        def fail(*args):
            raise MemoryError("test failed replacement publication")

        with monkeypatch.context() as patch:
            patch.setattr(runtime, "_prepare_process_publication", fail)
            with pytest.raises(MemoryError):
                runtime.rebuild_retained_history(
                    [row], cards=[catalog], rollover_phase_ms=0, num_threads=1
                )
        runtime.save_checkpoint(tmp_path / "after.bin")
        assert before.read_bytes() == (tmp_path / "after.bin").read_bytes()
        assert runtime.current_undo_depth == 1
        from rwkv_srs import GpuUnavailableError

        with monkeypatch.context() as patch:
            patch.setenv("RWKV_SRS_GPU_ADAPTER", "rwkv-release-test-missing-adapter")
            with pytest.raises(GpuUnavailableError) as raised:
                runtime.rebuild_retained_history(
                    [row],
                    cards=[catalog],
                    rollover_phase_ms=0,
                    mode="gpu",
                    num_threads=1,
                )
            assert raised.value.committed_rows == 0
            assert raised.value.state_recoverable
            assert raised.value.retryable_on_cpu
        runtime.save_checkpoint(tmp_path / "after-gpu.bin")
        assert before.read_bytes() == (tmp_path / "after-gpu.bin").read_bytes()
        assert runtime.current_undo_depth == 1
        assert (
            runtime.rebuild_retained_history(
                [{"card_id": 999}, row],
                cards=[catalog],
                rollover_phase_ms=0,
                num_threads=1,
            )
            == 1
        )
        assert runtime.current_undo_depth == 0
        control.build_state_only([row | catalog], num_threads=1)
        runtime.save_checkpoint(tmp_path / "rebuilt.bin")
        control.save_checkpoint(tmp_path / "control.bin")
        assert (tmp_path / "rebuilt.bin").read_bytes() == (
            tmp_path / "control.bin"
        ).read_bytes()


@pytest.mark.parametrize("mode", ["oracle", "fast", "scalar"])
def test_v5o_synthetic_cpu_lifecycle(tmp_path, monkeypatch, mode):
    if mode == "scalar":
        monkeypatch.setenv("RWKV_SRS_DISABLE_SIMD", "1")
        mode = "fast"
    model = tmp_path / "v5o.safetensors"
    write_synthetic_v5o_model(model)
    runtime = RWKV_SRS(model=model, seed=12345, cpu_mode=mode)
    try:
        assert runtime.model_version == "v5o"
        row = dict(
            review_id=6000,
            card_id=1,
            note_id=10,
            deck_id=20,
            preset_id=30,
            card_creation_ms=1001,
            review_start_ms=5000,
            review_finish_ms=6000,
            duration_ms=1000,
            source_ordinal=0,
            rollover_phase_ms=0,
            rating=3,
            is_original_first_review=True,
        )
        assert runtime.undoable_process(row, num_threads=1) is None
        query = dict(card_id=1, target_timestamp_ms=20000, rollover_phase_ms=0)
        probability = runtime.predict(query, num_threads=1)
        assert 0 < probability < 1
        assert runtime.predict_many(
            V5oReviewBatch([query, query], kind="query"), num_threads=1, mode=mode
        ) == [probability, probability]
        query_batch = V5oReviewBatch.from_columns(
            kind="query", columns={key: [value, value] for key, value in query.items()}
        )
        assert runtime.predict_many(
            V5oReviewBatch.from_buffer(query_batch.to_buffer()),
            num_threads=1,
            mode=mode,
        ) == [probability, probability]
        if mode == "fast":
            assert list(
                runtime.predict_many_f32(query_batch, mode=mode, num_threads=1)
            ) == [probability, probability]
        assert runtime.undo_last_process() == 0
        answer_batch = V5oReviewBatch.from_columns(
            kind="answer", columns={key: [value] for key, value in row.items()}
        )
        assert (
            runtime.build_state_only(
                V5oReviewBatch.from_buffer(answer_batch.to_buffer()), num_threads=1
            )
            == 1
        )
        assert runtime.predict(query, num_threads=1) == probability
        path = tmp_path / "v5o.bin"
        runtime.save_checkpoint(path)
        restored = RWKV_SRS(checkpoint=path, cpu_mode=mode)
        try:
            assert restored.processed_review_count == 1
            assert restored.check_history_consistency([row])
            assert restored.predict(query, num_threads=1) == probability
            followup = row | {
                "review_id": 21000,
                "review_start_ms": 20000,
                "review_finish_ms": 21000,
                "source_ordinal": 1,
                "is_original_first_review": False,
            }
            with restored.predict_many_live_session(
                [LiveCandidateSeed({"card_id": 1}, 0.9, 0.8, 0)],
                initial_target_timestamp_ms=17000,
                initial_rollover_phase_ms=0,
                mode=mode,
                num_threads=1,
            ) as live:
                before = live.snapshot()
                assert (
                    live.process_answer(
                        followup, requeue_after_prediction=True, num_threads=1
                    )
                    == probability
                )
                live.refresh(target_timestamp_ms=22001, rollover_phase_ms=0)
                assert live.candidate(1).last_review_finish_ms == 21000
                assert live.candidate(1).elapsed_seconds == 1.001
                assert live.undo_last_process() == 0
                assert live.snapshot() == before
                assert live.process_answer(followup, num_threads=1) == runtime.process(
                    followup, num_threads=1
                )
            restored_path = tmp_path / "restored.bin"
            # Cross the Fast block-pipeline threshold, then compare with
            # ordered scalar continuation using only fabricated reviews.
            replay = [
                followup
                | {
                    "review_id": 23000 + index * 2000,
                    "review_start_ms": 22000 + index * 2000,
                    "review_finish_ms": 23000 + index * 2000,
                    "source_ordinal": index + 2,
                    "rating": 1 + index % 4,
                }
                for index in range(32)
            ]
            expected = [restored.process(row, num_threads=1) for row in replay]
            assert runtime.process_many(replay, num_threads=2, mode=mode) == expected
            runtime.save_checkpoint(path)
            restored.save_checkpoint(restored_path)
            assert path.read_bytes() == restored_path.read_bytes()
        finally:
            restored.close()
    finally:
        runtime.close()


@pytest.mark.parametrize("mode", ["oracle", "fast", "scalar"])
def test_v5o_synthetic_selective_checkpoint(tmp_path, monkeypatch, mode):
    if mode == "scalar":
        monkeypatch.setenv("RWKV_SRS_DISABLE_SIMD", "1")
        mode = "fast"
    model = tmp_path / "v5o.safetensors"
    write_synthetic_v5o_model(model)
    rows = [
        dict(
            review_id=6000 + index * 2000,
            card_id=index + 1,
            note_id=10 if index < 2 else None,
            deck_id=20,
            preset_id=30,
            card_creation_ms=1001 + index,
            review_start_ms=5000 + index * 2000,
            review_finish_ms=6000 + index * 2000,
            duration_ms=1000,
            source_ordinal=index,
            rollover_phase_ms=0,
            rating=3,
            is_original_first_review=True,
        )
        for index in range(3)
    ]
    backing = tmp_path / "full.bin"
    with RWKV_SRS(model=model, seed=12345, cpu_mode=mode) as full:
        full.build_state_only(rows, mode=mode, num_threads=1)
        full.save_checkpoint(backing)
        original = backing.read_bytes()
        with RWKV_SRS(
            checkpoint=backing, cards=[rows[0], rows[2]], cpu_mode=mode
        ) as selected:
            queries = [
                dict(card_id=card, target_timestamp_ms=20000, rollover_phase_ms=0)
                for card in (1, 2, 3)
            ]
            for query in (queries[0], queries[2]):
                assert selected.predict(query, num_threads=1) == full.predict(
                    query, num_threads=1
                )
            with pytest.raises(ValueError, match="scope"):
                selected.predict(queries[1], num_threads=1)
            followup = rows[0] | {
                "review_id": 21000,
                "review_start_ms": 20000,
                "review_finish_ms": 21000,
                "source_ordinal": 3,
                "is_original_first_review": False,
            }
            assert selected.undoable_process(
                followup, num_threads=1
            ) == full.undoable_process(followup, num_threads=1)
            merged = tmp_path / "merged.bin"
            complete = tmp_path / "complete.bin"
            selected.save_checkpoint(merged)
            full.save_checkpoint(complete)
            assert merged.read_bytes() == complete.read_bytes()
            with RWKV_SRS(checkpoint=merged, cpu_mode=mode) as restored:
                # Omitted card 2 shares the updated note/global state with 1.
                queries = [q | {"target_timestamp_ms": 30000} for q in queries]
                assert restored.predict_many(
                    queries, mode=mode, num_threads=1
                ) == full.predict_many(queries, mode=mode, num_threads=1)
            selected.undo_last_process()
            selected.save_checkpoint(merged)
            assert merged.read_bytes() == original
