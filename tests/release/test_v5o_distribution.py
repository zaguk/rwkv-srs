"""Trained V5o in a downstream-owned model overlay, never in a generic wheel."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform

import pytest


@pytest.fixture(scope="module", params=["fp32", "fp16"])
def v5o_reference(request):
    model_id = os.environ.get("RWKV_SRS_RELEASE_V5O_MODEL_ID")
    if model_id is None:
        pytest.skip("downstream V5o model-overlay test is not active")
    name = "v5o_fp16_frozen_outputs.json" if request.param == "fp16" else "v5o_frozen_outputs.json"
    path = Path(__file__).with_name("fixtures") / name
    provenance = json.loads((path.parent / "PROVENANCE.json").read_text(encoding="utf-8"))
    expected_sha = (provenance["files"][name]["sha256"] if request.param == "fp16"
                    else os.environ["RWKV_SRS_RELEASE_V5O_REFERENCE_SHA256"])
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == expected_sha
    )
    fixture = json.loads(path.read_text(encoding="utf-8"))
    assert fixture["provenance"]["training_variant"] == "v5o-a"
    assert not fixture["provenance"]["rust_used_to_generate_expected_values"]
    assert not fixture["provenance"]["contains_real_review_data"]
    assert fixture["model_sha256"] == os.environ["RWKV_SRS_RELEASE_V5O_MODEL_SHA256"]
    assert fixture.get("state_precision", "fp32") == request.param
    return model_id, fixture


def _same(actual, expected, tolerance):
    # Do not let a missing cold prediction silently become an invented float.
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        if b is None:
            assert a is None
        else:
            assert a == pytest.approx(b, abs=tolerance, rel=0)


@pytest.mark.parametrize("mode", ["oracle", "fast"])
def test_downstream_packaged_v5o_reference_and_checkpoint(
    v5o_reference, tmp_path, mode
):
    from rwkv_srs import RWKV_SRS, V5oReviewBatch, inspect_model_artifact

    model_id, fixture = v5o_reference
    answers = fixture["answers"]
    tolerance = fixture["absolute_probability_tolerance"]
    precision = fixture.get("state_precision", "fp32")
    options = dict(model=model_id, seed=fixture["seed"], cpu_mode=mode, state_precision=precision)
    with (
        RWKV_SRS(**options) as scalar,
        RWKV_SRS(**options) as batch,
        RWKV_SRS(**options) as state,
    ):
        path = Path(scalar.model_path)
        assert scalar.model_id == model_id
        assert scalar.model_version == "v5o"
        if os.environ.get("RWKV_SRS_RELEASE_ARTIFACT_TEST") == "1":
            assert path.name == f"{model_id}.safetensors"
            assert path.parent.name == "pretrained"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == fixture["model_sha256"]
        info = inspect_model_artifact(model_id)
        assert info == scalar.model_info
        assert info.model_format == "srs_rwkv_binary_immediate_direct_v5o_v3"
        assert info.model_input_schema == "v5o_retained_shared_clock_summaries_275_v3"
        assert info.feature_state_schema == "v5o_retained_shared_feature_state_v1"
        assert (
            info.output_schema
            == "v5o_optional_immediate_pass_with_compact_innovation_v1"
        )
        assert info.tensor_count == 502
        assert info.parameter_count == 2_574_881
        assert info.source_checkpoint_sha256 == (
            "aabb4fe938043216034dfd4093ef789d5c70ce1c9215c91f5cfe5e27381e4be9"
        )
        assert scalar.capabilities.feature_width == 275
        assert not scalar.capabilities.supports_curves
        if mode == "fast":
            kernel = scalar.v5o_cpu_kernel()
            assert kernel in {"scalar", "pulp", "avx2_fma"}
            if os.environ.get("RWKV_SRS_DISABLE_SIMD") == "1":
                assert kernel == "scalar"
            elif platform.machine().lower() in {"aarch64", "arm64"}:
                assert kernel == "pulp"

        actual = []
        for index, answer in enumerate(answers):
            if index:
                check = fixture["query_checks"][index - 1]
                assert check["answers_consumed"] == index
                query = check["query"]
                expected = check["pass_probability"]
                assert scalar.predict(query, num_threads=1) == pytest.approx(
                    expected, abs=tolerance, rel=0
                )
                columns = {key: [value, value] for key, value in query.items()}
                queries = V5oReviewBatch.from_columns(kind="query", columns=columns)
                queries = V5oReviewBatch.from_buffer(queries.to_buffer())
                _same(
                    scalar.predict_many(queries, mode=mode, num_threads=1),
                    [expected] * 2,
                    tolerance,
                )
                _same(scalar.predict_many([query], mode=mode), [expected], tolerance)
                if mode == "fast":
                    _same(
                        list(scalar.predict_many_f32(queries, mode=mode)),
                        [expected] * 2,
                        tolerance,
                    )
            actual.append(scalar.process(answer, num_threads=1))
        _same(actual, fixture["process_pass_probabilities"], tolerance)
        storage = scalar.state_storage_info()
        assert storage["entities"] == [1, 1, 1, 1, 1]
        assert storage["fp16_entities"] == ([1, 0, 1, 0, 0] if precision == "fp16" else [0] * 5)
        answer_batch = V5oReviewBatch(answers, kind="answer")
        _same(
            batch.process_many(
                V5oReviewBatch.from_buffer(answer_batch.to_buffer()), mode=mode
            ),
            actual,
            tolerance,
        )
        assert state.build_state_only(answer_batch, mode=mode) == len(answers)
        catalog = {row["card_id"]: row for row in answers}
        # A full replacement must reproduce the independently frozen causal
        # replay, not retain any state from its previous complete history.
        assert state.rebuild_retained_history(
            [{"card_id": 999999999}, *answers],
            cards=catalog.values(),
            rollover_phase_ms=answers[0]["rollover_phase_ms"],
            mode=mode,
            num_threads=1,
        ) == len(answers)
        query = dict(
            fixture["query_checks"][-1]["query"],
            target_timestamp_ms=answers[-1]["review_finish_ms"] + 1001,
        )
        expected = scalar.predict(query)
        _same(batch.predict_many([query], mode=mode), [expected], tolerance)
        _same(state.predict_many([query], mode=mode), [expected], tolerance)
        checkpoint = tmp_path / "v5o.bin"
        batch.save_checkpoint(checkpoint)
        with RWKV_SRS(checkpoint=checkpoint, cpu_mode=mode, state_precision=precision) as restored:
            assert restored.model_id == model_id
            assert restored.model_version == "v5o"
            assert restored.processed_review_count == len(answers)
            assert restored.last_review_id == answers[-1]["review_id"]
            assert restored.check_history_consistency(answers)
            assert restored.predict(query) == batch.predict(query)


@pytest.mark.parametrize("mode", ["oracle", "fast"])
def test_downstream_packaged_v5o_undo_live_and_atomicity(v5o_reference, tmp_path, mode):
    from rwkv_srs import LiveCandidateSeed, RWKV_SRS

    model_id, fixture = v5o_reference
    first, second = fixture["answers"][:2]
    check = fixture["query_checks"][0]
    expected = check["pass_probability"]
    tolerance = fixture["absolute_probability_tolerance"]
    checkpoint = tmp_path / "before.bin"
    after = tmp_path / "after.bin"
    with RWKV_SRS(model=model_id, seed=fixture["seed"], cpu_mode=mode,
                  state_precision=fixture.get("state_precision", "fp32")) as runtime:
        with pytest.raises(ValueError, match="curve"):
            runtime.process(first, return_curves=True)
        assert runtime.processed_review_count == 0
        assert runtime.process(first) is None
        runtime.save_checkpoint(checkpoint)
        with pytest.raises(ValueError):
            runtime.undoable_process(dict(second, duration_ms=-1))
        runtime.save_checkpoint(after)
        assert after.read_bytes() == checkpoint.read_bytes()
        assert runtime.undoable_process(second) == pytest.approx(
            expected, abs=tolerance, rel=0
        )
        assert runtime.undo_last_process() == 0
        runtime.save_checkpoint(after)
        assert after.read_bytes() == checkpoint.read_bytes()
        with runtime.predict_many_live_session(
            [LiveCandidateSeed({"card_id": first["card_id"]}, 0.9, 0.8, 0)],
            initial_target_timestamp_ms=first["review_finish_ms"],
            initial_rollover_phase_ms=first["rollover_phase_ms"],
            mode=mode,
        ) as live:
            before = live.snapshot()
            assert live.process_answer(
                second, requeue_after_prediction=True
            ) == pytest.approx(expected, abs=tolerance, rel=0)
            live.refresh(
                target_timestamp_ms=second["review_finish_ms"] + 1001,
                rollover_phase_ms=first["rollover_phase_ms"],
            )
            assert live.candidate(first["card_id"]).elapsed_seconds == 1.001
            assert live.undo_last_process() == 0
            assert live.snapshot() == before
        assert runtime.predict(check["query"]) == pytest.approx(
            expected, abs=tolerance, rel=0
        )
        runtime.save_checkpoint(after)
        assert after.read_bytes() == checkpoint.read_bytes()


def test_downstream_packaged_v5o_gpu_recovery(v5o_reference, monkeypatch):
    from rwkv_srs import GpuUnavailableError, RWKV_SRS, V5oReviewBatch

    model_id, fixture = v5o_reference
    options = dict(model=model_id, seed=fixture["seed"], cpu_mode="fast",
                   state_precision=fixture.get("state_precision", "fp32"))
    first = V5oReviewBatch(fixture["answers"][:1], kind="answer")
    query = fixture["query_checks"][0]["query"]
    expected = fixture["query_checks"][0]["pass_probability"]
    tolerance = fixture["absolute_probability_tolerance"]
    monkeypatch.setenv("RWKV_SRS_GPU_ADAPTER", "rwkv-release-test-missing-adapter")
    with RWKV_SRS(**options) as runtime:
        with pytest.raises(GpuUnavailableError) as raised:
            runtime.build_state_only(first, mode="gpu")
        assert raised.value.committed_rows == 0
        assert raised.value.partial_results == ()
        assert raised.value.state_recoverable
        assert raised.value.retryable_on_cpu
        assert runtime.processed_review_count == 0
        assert runtime.build_state_only(first, mode="fast") == 1
        _same(
            runtime.predict_many([query], mode="gpu", fallback_mode="fast"),
            [expected],
            tolerance,
        )
    with RWKV_SRS(**options) as runtime:
        _same(
            runtime.process_many(fixture["answers"], mode="gpu", fallback_mode="fast"),
            fixture["process_pass_probabilities"],
            tolerance,
        )
        assert runtime.processed_review_count == len(fixture["answers"])
