from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from typing import Any

import pytest

from rwkv_srs import GpuUnavailableError, LiveCandidateSeed, RWKV_SRS


V1_PORT_PROBE = r"""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from rwkv_srs import LiveCandidateSeed, PredictionBatch, ReviewBatch, RWKV_SRS
from tests.release.state_precision_probe import queries, rows, saved

model, mode, precision = sys.argv[1:]
flags = (
    "RWKV_SRS_V1_ORACLE_SCALAR_CENTERED_NORM",
    "RWKV_SRS_V1_ORACLE_BORROWED_WKV",
    "RWKV_SRS_V1_FAST_DIRECT_FEATURES",
    "RWKV_SRS_V1_SCALAR_DIRECT_FEATURES",
    "RWKV_SRS_V1_ORACLE_DIRECT_FEATURES",
    "RWKV_SRS_V1_FAST_PROCESS_FEATURES",
    "RWKV_SRS_V1_ORDERED_PROCESS_FEATURES",
    "RWKV_SRS_V1_SCALAR_NATIVE_HISTORY",
)
source = rows("v1", 32)
predictions = queries("v1", 193)
outcomes = []
with TemporaryDirectory() as directory:
    path = Path(directory) / "state.bin"
    for arm in ("0", "1", None):
        for flag in flags:
            if arm is None:
                os.environ.pop(flag, None)
            else:
                os.environ[flag] = arm
        with RWKV_SRS(model=model, cpu_mode=mode, state_precision=precision,
                      seed=1729, undo_limit=4) as runtime:
            runtime.build_state_only(ReviewBatch(source[:18]), mode=mode,
                                     batch_size=7, num_threads=2)
            output = [runtime.process_many(source[18:24], mode=mode,
                                           batch_size=3, num_threads=2)]
            before_prediction = saved(runtime, path)
            output.append(runtime.predict(predictions[0], num_threads=1))
            for execution in ("oracle", "fast"):
                for batch_size, threads in ((193, 2), (17, 1)):
                    for surface in (predictions, PredictionBatch(predictions)):
                        output.append(runtime.predict_many(surface, mode=execution,
                            batch_size=batch_size, num_threads=threads))
            # Mode omission retains V1's normal/Oracle transport even when
            # this runtime was constructed with the Fast CPU profile.
            output.append(runtime.predict_many(PredictionBatch(predictions),
                                               batch_size=193, num_threads=2))
            if mode == "fast":
                output.append(list(runtime.predict_many_f32(
                    PredictionBatch(predictions), mode="fast", batch_size=193,
                    num_threads=2)))
            mixed = [*predictions[:3], dict(predictions[0], card_id=999)]
            output.append(runtime.predict_many(mixed, mode=mode, batch_size=3,
                                               num_threads=2))
            assert saved(runtime, path) == before_prediction
            output.append(runtime.process(source[24], return_curves=True,
                                          num_threads=1))
            before_undo = saved(runtime, path)
            output.append(runtime.undoable_process(source[25], return_curves=False,
                                                   num_threads=1))
            runtime.undo_last_process()
            assert saved(runtime, path) == before_undo
            output.append(runtime.process_many(ReviewBatch(source[25:29]), mode=mode,
                batch_size=3, return_curves=True, num_threads=2))
            runtime.build_state_only(iter(source[29:31]), mode=mode, batch_size=2,
                                     num_threads=2)
            before_live = saved(runtime, path)
            with runtime.predict_many_live_session(
                [LiveCandidateSeed(row, 0.9, 0.85, index)
                 for index, row in enumerate(predictions[:3])],
                mode=mode, batch_size=3, num_threads=2, refresh_limit=3,
                initial_target_timestamp_seconds=50 * 86400,
                initial_target_day_offset=50, initial_select_limit=3,
            ) as live:
                output.append(live.snapshot())
                output.append(live.process_answer(source[31], return_curves=False,
                    num_threads=1, requeue_after_prediction=True))
                live.refresh(target_timestamp_seconds=51 * 86400,
                             target_day_offset=51, select_limit=3)
                output.append(live.snapshot())
                live.undo_last_process()
            assert saved(runtime, path) == before_live
            outcomes.append((output, saved(runtime, path), runtime._history_digest,
                runtime.processed_review_count, runtime.last_review_id,
                runtime.current_undo_depth))
assert all(value == outcomes[0] for value in outcomes[1:])
print("exact combined V1 performance-port lifecycle passed")
"""


@pytest.mark.parametrize("mode", ["oracle", "fast"])
@pytest.mark.parametrize("precision", ["fp32", "fp16"])
@pytest.mark.parametrize("forced_scalar", [False, True])
def test_v1_performance_ports_preserve_complete_installed_lifecycle(
    synthetic_model: Path, mode: str, precision: str, forced_scalar: bool,
) -> None:
    env = os.environ | {"RWKV_SRS_BACKEND": "rust"}
    if forced_scalar:
        env["RWKV_SRS_DISABLE_SIMD"] = "1"
    else:
        env.pop("RWKV_SRS_DISABLE_SIMD", None)
    result = subprocess.run(
        [sys.executable, "-c", V1_PORT_PROBE, str(synthetic_model), mode, precision],
        env=env, capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "exact combined V1 performance-port lifecycle passed" in result.stdout


def _runtime(model: Path, data: dict[str, Any]) -> RWKV_SRS:
    return RWKV_SRS(
        model=model,
        seed=int(data["seed"]),
        cpu_mode="fast",
        undo_limit=4,
    )


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
@pytest.mark.parametrize("owner_thread", [False, True])
def test_gpu_prediction_math_is_runtime_only_and_preserves_cpu_and_checkpoint(
    prediction_math_model, tmp_path, precision, owner_thread,
):
    from tests.release.state_precision_probe import rows, queries

    version, model = prediction_math_model
    history = rows(version, 4)
    predictions = queries(version, 3)
    saved = []
    results = []
    for math in (None, "fp32", "fp16"):
        with RWKV_SRS(model=model, cpu_mode="fast", state_precision=precision,
                      gpu_prediction_math=math, runtime_owner_thread=owner_thread,
                      seed=17) as runtime:
            assert runtime.gpu_prediction_math == (math or "fp32")
            with pytest.raises(AttributeError):
                runtime.gpu_prediction_math = "fp32"
            results.append(runtime.process_many(history, mode="fast", return_curves=False))
            results.append(runtime.predict_many(predictions, mode="fast"))
            checkpoint = tmp_path / f"{math}.bin"
            runtime.save_checkpoint(checkpoint)
            saved.append(checkpoint.read_bytes())
            assert runtime.gpu_profile() is None
        with RWKV_SRS(checkpoint=checkpoint, cpu_mode="fast", state_precision=precision,
                      gpu_prediction_math=math, runtime_owner_thread=owner_thread) as restored:
            assert restored.gpu_prediction_math == (math or "fp32")
            assert restored.predict_many(predictions, mode="fast") == results[-1]
    assert saved[0] == saved[1] == saved[2]
    assert results[0] == results[2] == results[4]
    assert results[1] == results[3] == results[5]


@pytest.mark.parametrize("value", ["f16", "mixed", "FP16", "", True, 16, [], {}])
def test_gpu_prediction_math_rejects_invalid_option_before_model_load(value):
    with pytest.raises(ValueError, match="gpu_prediction_math"):
        RWKV_SRS(model="missing-model.safetensors", gpu_prediction_math=value)


def test_gpu_prediction_math_unavailable_preserves_cpu_recovery(prediction_math_model, monkeypatch):
    from rwkv_srs import GpuError
    from tests.release.state_precision_probe import rows, queries

    monkeypatch.setenv("RWKV_SRS_GPU_ADAPTER", "rwkv-test-nonexistent-adapter")
    version, model = prediction_math_model
    with RWKV_SRS(model=model, cpu_mode="fast", gpu_prediction_math="fp16") as runtime:
        runtime.process_many(rows(version, 4), mode="fast", return_curves=False)
        inputs = queries(version, 3)
        with pytest.raises(GpuUnavailableError):
            runtime.initialize_gpu()
        with pytest.raises(GpuError):
            runtime.predict_many(inputs, mode="gpu")
        assert runtime.predict_many(inputs, mode="gpu", fallback_mode="fast") == runtime.predict_many(inputs, mode="fast")
        assert runtime.gpu_profile() is None


@pytest.mark.skipif(os.environ.get("RWKV_SRS_RELEASE_GPU_TEST") != "1",
                    reason="opt-in installed-artifact GPU hardware qualification")
@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_installed_public_half_math_gpu(prediction_math_model, tmp_path, precision):
    from tests.release.state_precision_probe import rows, queries
    from rwkv_srs import LiveCandidateSeed, PredictionBatch, V5oReviewBatch

    version, model = prediction_math_model
    packed = PredictionBatch if version == "v1" else lambda rows: V5oReviewBatch(rows, kind="query")

    with (
        RWKV_SRS(model=model, cpu_mode="fast", state_precision=precision,
                 gpu_prediction_math="fp16", seed=17) as half,
        RWKV_SRS(model=model, cpu_mode="fast", state_precision=precision,
                 gpu_prediction_math="fp32", seed=17) as full,
    ):
        history = rows(version, 24)
        for runtime in (half, full):
            runtime.process_many(history, mode="fast", return_curves=False)
        inputs = queries(version, 257)
        expected = full.predict_many(inputs, mode="gpu")
        actual = half.predict_many(packed(inputs), mode="gpu")
        # These repeating, untrained weights are a package/lifecycle fixture,
        # not a quality cohort. Their FP16 sensitivity exceeds the trained
        # models' qualified error budget; do not impose that budget here.
        import math
        assert len(actual) == len(expected) == len(inputs)
        assert all(math.isfinite(value) and 0 <= value <= 1 for value in actual)
        assert half.predict_many(inputs, mode="gpu") == actual
        assert half.gpu_profile()["requested_prediction_math"] == "fp16"
        assert half.gpu_profile()["prediction_math"] == "fp16"
        assert full.gpu_profile()["prediction_math"] == "fp32"
        assert list(half.predict_many_f32(packed(inputs))) == actual
        before = tmp_path / "before.bin"
        after = tmp_path / "after.bin"
        half.save_checkpoint(before)
        live_rows = queries(version, 3)
        initial = dict(initial_target_timestamp_seconds=50*86400, initial_target_day_offset=50) if version == "v1" else dict(initial_target_timestamp_ms=50*86400000, initial_rollover_phase_ms=0)
        refresh = dict(target_timestamp_seconds=50*86400, target_day_offset=50) if version == "v1" else dict(target_timestamp_ms=50*86400000, rollover_phase_ms=0)
        with half.predict_many_live_session(
            [LiveCandidateSeed(row, .9, .9, i) for i, row in enumerate(live_rows)],
            mode="gpu", refresh_limit=3, initial_select_limit=0,
            **initial,
        ) as live:
            snapshot = live.snapshot()
            live.refresh(**refresh, select_limit=0)
            assert live.snapshot() == snapshot
            live.process_answer(rows(version, 25)[-1], return_curves=False,
                                requeue_after_prediction=True)
            live.undo_last_process()
            assert live.snapshot() == snapshot
        half.save_checkpoint(after)
        assert before.read_bytes() == after.read_bytes()


def test_checkpoint_roundtrip_preserves_predictions_and_metadata(
    synthetic_model: Path,
    release_data: dict[str, Any],
    tmp_path: Path,
) -> None:
    runtime = _runtime(synthetic_model, release_data)
    runtime.process_many(
        release_data["process_rows"],
        batch_size=3,
        mode="fast",
    )
    expected = runtime.predict_many(
        release_data["prediction_rows"],
        batch_size=3,
        mode="fast",
    )
    checkpoint = tmp_path / "roundtrip.bin"
    runtime.save_checkpoint(checkpoint)

    restored = RWKV_SRS(checkpoint=checkpoint, cpu_mode="fast")
    assert restored.processed_review_count == runtime.processed_review_count
    assert restored.last_review_id == runtime.last_review_id
    assert restored.predict_many(
        release_data["prediction_rows"],
        batch_size=2,
        mode="fast",
    ) == pytest.approx(expected, abs=1e-7)


def _checkpoint_parts(raw: bytes) -> tuple[dict[str, Any], bytes]:
    from rwkv_srs.backends.rust import _RUST_CHECKPOINT_BIN_MAGIC

    offset = len(_RUST_CHECKPOINT_BIN_MAGIC)
    assert raw[:offset] == _RUST_CHECKPOINT_BIN_MAGIC
    length = struct.unpack_from("<Q", raw, offset + 4)[0]
    start = offset + 12
    return json.loads(raw[start : start + length]), raw[start + length :]


def _replace_checkpoint_metadata(raw: bytes, metadata: dict[str, Any]) -> bytes:
    from rwkv_srs.backends.rust import _RUST_CHECKPOINT_BIN_MAGIC

    _, payload = _checkpoint_parts(raw)
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    return (
        raw[: len(_RUST_CHECKPOINT_BIN_MAGIC) + 4]
        + struct.pack("<Q", len(encoded)) + encoded + payload
    )


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
@pytest.mark.parametrize("owner_thread", [False, True])
def test_checkpoint_model_override_survives_model_move_and_changed_cwd(
    synthetic_model: Path, release_data: dict[str, Any], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, precision: str, owner_thread: bool,
) -> None:
    original_dir = tmp_path / "original"
    relocated_dir = tmp_path / "relocated"
    unrelated_dir = tmp_path / "unrelated"
    for directory in (original_dir, relocated_dir, unrelated_dir):
        directory.mkdir()
    original_model = original_dir / "original.safetensors"
    original_model.write_bytes(synthetic_model.read_bytes())
    checkpoint = tmp_path / "original.bin"
    relocated_checkpoint = tmp_path / "relocated.bin"
    options = dict(cpu_mode="fast", state_precision=precision,
                   runtime_owner_thread=owner_thread)
    monkeypatch.chdir(original_dir)
    with RWKV_SRS(model=Path("original.safetensors"), seed=1729, **options) as runtime:
        runtime.process_many(release_data["process_rows"], mode="fast")
        expected = runtime.predict_many(release_data["prediction_rows"], mode="fast")
        runtime.save_checkpoint(checkpoint)
    original_metadata, original_payload = _checkpoint_parts(checkpoint.read_bytes())
    assert original_metadata["model_path"] == "original.safetensors"
    relocated_model = original_model.rename(relocated_dir / "renamed.safetensors")
    monkeypatch.chdir(relocated_dir)
    with pytest.raises(FileNotFoundError):
        RWKV_SRS(checkpoint=checkpoint, **options)
    # Exercise both public path types; neither restore may consult the old path.
    replacement = "renamed.safetensors" if owner_thread else Path("renamed.safetensors")
    with RWKV_SRS(checkpoint=checkpoint, checkpoint_model=replacement, **options) as restored:
        assert restored.model_path == relocated_model.resolve()
        assert restored.model_id is None
        assert restored.predict_many(release_data["prediction_rows"], mode="fast") == expected
        restored.save_checkpoint(relocated_checkpoint)
    metadata, payload = _checkpoint_parts(relocated_checkpoint.read_bytes())
    assert payload == original_payload
    assert metadata == original_metadata | {"model_id": None, "model_path": str(relocated_model)}
    monkeypatch.chdir(unrelated_dir)
    with RWKV_SRS(checkpoint=relocated_checkpoint, **options) as restored:
        assert restored.predict_many(release_data["prediction_rows"], mode="fast") == expected
        restored.save_checkpoint(tmp_path / "again.bin")
    assert (tmp_path / "again.bin").read_bytes() == relocated_checkpoint.read_bytes()


def test_checkpoint_model_override_does_not_resolve_old_named_model(
    synthetic_model: Path, tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "named.bin"
    with RWKV_SRS(model=synthetic_model, cpu_mode="fast") as runtime:
        runtime.save_checkpoint(checkpoint)
    raw = checkpoint.read_bytes()
    metadata, payload = _checkpoint_parts(raw)
    metadata.update(model_id="unavailable-original-model-name", model_path=None)
    checkpoint.write_bytes(_replace_checkpoint_metadata(raw, metadata))
    with pytest.raises(FileNotFoundError, match="unavailable-original-model-name"):
        RWKV_SRS(checkpoint=checkpoint, cpu_mode="fast")
    with RWKV_SRS(checkpoint=checkpoint, checkpoint_model=synthetic_model,
                  cpu_mode="fast") as restored:
        restored.save_checkpoint(tmp_path / "resolved.bin")
    resolved, actual_payload = _checkpoint_parts((tmp_path / "resolved.bin").read_bytes())
    assert actual_payload == payload
    assert resolved == metadata | {"model_id": None, "model_path": str(synthetic_model.resolve())}


def test_checkpoint_model_override_rejects_different_valid_weights(
    synthetic_model: Path, tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "original.bin"
    with RWKV_SRS(model=synthetic_model, cpu_mode="fast") as runtime:
        runtime.save_checkpoint(checkpoint)
    raw = bytearray(synthetic_model.read_bytes())
    header_length = struct.unpack_from("<Q", raw)[0]
    header = json.loads(raw[8 : 8 + header_length])
    offset = 8 + header_length + header["p_linear.bias"]["data_offsets"][0]
    struct.pack_into("<f", raw, offset, struct.unpack_from("<f", raw, offset)[0] + 0.125)
    changed_model = tmp_path / "changed.safetensors"
    changed_model.write_bytes(raw)
    # This is a valid same-architecture model, not merely malformed input.
    with RWKV_SRS(model=changed_model, cpu_mode="fast"):
        pass
    with pytest.raises(ValueError, match="artifact_sha256.*mismatch|artifact_sha256.*match"):
        RWKV_SRS(checkpoint=checkpoint, checkpoint_model=changed_model, cpu_mode="fast")


@pytest.mark.parametrize("damage", ["absent", "null", "missing_field", "unknown_field"])
def test_checkpoint_model_override_requires_complete_identity(
    synthetic_model: Path, tmp_path: Path, damage: str,
) -> None:
    checkpoint = tmp_path / "identity.bin"
    with RWKV_SRS(model=synthetic_model, cpu_mode="fast") as runtime:
        runtime.save_checkpoint(checkpoint)
    raw = checkpoint.read_bytes()
    metadata, _ = _checkpoint_parts(raw)
    if damage == "absent":
        del metadata["model_identity"]
    elif damage == "null":
        metadata["model_identity"] = None
    elif damage == "missing_field":
        del metadata["model_identity"]["artifact_sha256"]
    else:
        metadata["model_identity"]["unknown_identity_field"] = "unsupported"
    checkpoint.write_bytes(_replace_checkpoint_metadata(raw, metadata))
    if damage == "absent":
        # Legacy V1 restoration remains available without a relocation override.
        with RWKV_SRS(checkpoint=checkpoint, cpu_mode="fast"):
            pass
    with pytest.raises(ValueError, match="model_identity|model identity"):
        RWKV_SRS(checkpoint=checkpoint, checkpoint_model=synthetic_model, cpu_mode="fast")


def test_checkpoint_model_override_rejects_invalid_arguments(
    synthetic_model: Path, tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "original.bin"
    with RWKV_SRS(model=synthetic_model, cpu_mode="fast") as runtime:
        runtime.save_checkpoint(checkpoint)
    with pytest.raises(ValueError, match="checkpoint"):
        RWKV_SRS(model=synthetic_model, checkpoint_model=synthetic_model, cpu_mode="fast")
    with pytest.raises(ValueError, match="model.*checkpoint|checkpoint.*model"):
        RWKV_SRS(model=synthetic_model, checkpoint=checkpoint,
                  checkpoint_model=synthetic_model, cpu_mode="fast")
    for invalid in ("named-model-not-a-path", tmp_path / "wrong.pt"):
        with pytest.raises(ValueError, match="safetensors"):
            RWKV_SRS(checkpoint=checkpoint, checkpoint_model=invalid, cpu_mode="fast")
    with pytest.raises(FileNotFoundError):
        RWKV_SRS(checkpoint=checkpoint, checkpoint_model=tmp_path / "missing.safetensors",
                  cpu_mode="fast")


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_checkpoint_model_override_preserves_selective_merge_and_conversion(
    synthetic_model: Path, release_data: dict[str, Any], tmp_path: Path, precision: str,
) -> None:
    original_model = tmp_path / "original.safetensors"
    original_model.write_bytes(synthetic_model.read_bytes())
    checkpoint = tmp_path / "full-fp32.bin"
    with _runtime(original_model, release_data) as runtime:
        runtime.process_many(release_data["process_rows"], mode="fast")
        runtime.save_checkpoint(checkpoint)
    # Establish the normal full restore/conversion before removing its model.
    with RWKV_SRS(checkpoint=checkpoint, cpu_mode="fast", state_precision=precision) as control:
        expected = control.predict_many(release_data["prediction_rows"][:1], mode="fast")
        control.save_checkpoint(tmp_path / "control.bin")
    expected_metadata, expected_payload = _checkpoint_parts((tmp_path / "control.bin").read_bytes())
    relocated_model = original_model.rename(tmp_path / "moved.safetensors")
    with RWKV_SRS(checkpoint=checkpoint, checkpoint_model=relocated_model,
                  cards=release_data["process_rows"][:1], cpu_mode="fast",
                  state_precision=precision) as restored:
        assert restored.predict_many(release_data["prediction_rows"][:1], mode="fast") == expected
        # Save merges omitted state from the backing checkpoint, including its
        # precision conversion, without attempting to reopen the old model.
        restored.save_checkpoint(tmp_path / "merged.bin")
    metadata, payload = _checkpoint_parts((tmp_path / "merged.bin").read_bytes())
    assert payload == expected_payload
    assert metadata == expected_metadata | {"model_path": str(relocated_model)}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_model_loading_rejects_nonfinite_parameters(
    synthetic_model: Path, tmp_path: Path, value: float,
) -> None:
    raw = bytearray(synthetic_model.read_bytes())
    header_length = struct.unpack_from("<Q", raw)[0]
    header = json.loads(raw[8 : 8 + header_length])
    offset = 8 + header_length + header["p_linear.bias"]["data_offsets"][0]
    struct.pack_into("<f", raw, offset, value)
    damaged = tmp_path / "nonfinite.safetensors"
    damaged.write_bytes(raw)
    with pytest.raises(ValueError, match="non-finite"):
        RWKV_SRS(model=damaged, cpu_mode="fast")


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_checkpoint_rejection_preserves_state_and_undo(
    synthetic_model: Path, release_data: dict[str, Any], tmp_path: Path,
    precision: str, value: float,
) -> None:
    with RWKV_SRS(model=synthetic_model, cpu_mode="fast", state_precision=precision,
                  seed=int(release_data["seed"]), undo_limit=4) as runtime:
        rows = release_data["process_rows"]
        runtime.process_many(rows[:-1], mode="fast")
        before_answer = tmp_path / "before-answer.bin"
        runtime.save_checkpoint(before_answer)
        runtime.undoable_process(rows[-1])
        checkpoint = tmp_path / "good.bin"
        runtime.save_checkpoint(checkpoint)
        before = checkpoint.read_bytes()
        depth = runtime.current_undo_depth
        prediction = runtime.predict_many(release_data["prediction_rows"], mode="fast")
        damaged = tmp_path / "nonfinite.bin"
        # Both V1 containers end with the global channel-state FP32 tensor;
        # card/note precision does not change this final tensor's encoding.
        damaged.write_bytes(before[:-4] + struct.pack("<f", value))
        with pytest.raises(ValueError, match="non-finite FP32"):
            runtime._rnn.restore_checkpoint_bin(damaged)
        assert runtime.current_undo_depth == depth
        assert runtime.predict_many(release_data["prediction_rows"], mode="fast") == prediction
        runtime.save_checkpoint(checkpoint)
        assert checkpoint.read_bytes() == before
        with pytest.raises(ValueError, match="non-finite FP32"):
            RWKV_SRS(checkpoint=damaged, cpu_mode="fast", state_precision=precision)
        runtime.undo_last_process()
        runtime.save_checkpoint(checkpoint)
        assert checkpoint.read_bytes() == before_answer.read_bytes()


def test_v1_preparsed_prediction_batches_preserve_list_and_compact_outputs(
    synthetic_model: Path,
    release_data: dict[str, Any],
) -> None:
    from rwkv_srs import PredictionBatch

    with _runtime(synthetic_model, release_data) as runtime:
        runtime.process_many(release_data["process_rows"], mode="fast")
        rows = release_data["prediction_rows"]
        batch = PredictionBatch(rows)
        for mode in ("oracle", "fast"):
            expected = runtime.predict_many(rows, mode=mode, batch_size=2)
            assert runtime.predict_many(batch, mode=mode, batch_size=2) == expected
        assert list(runtime.predict_many_f32(batch, mode="fast", batch_size=2)) == (
            runtime.predict_many(rows, mode="fast", batch_size=2)
        )


def test_undo_and_live_session_restore_exact_candidate_index(
    synthetic_model: Path,
    release_data: dict[str, Any],
) -> None:
    runtime = _runtime(synthetic_model, release_data)
    runtime.process_many(release_data["process_rows"], batch_size=3, mode="fast")
    seeds = [
        LiveCandidateSeed(
            row=row,
            target_retrievability=0.9,
            intraday_target_retrievability=0.85,
            tie_breaker=index % 2,
        )
        for index, row in enumerate(release_data["prediction_rows"])
    ]
    live = runtime.predict_many_live_session(
        seeds,
        initial_target_timestamp_seconds=release_data[
            "initial_target_timestamp_seconds"
        ],
        initial_target_day_offset=release_data["initial_target_day_offset"],
        order="retrievability_ascending",
        mode="fast",
        batch_size=3,
        refresh_limit=3,
    )
    before = live.snapshot()
    assert live.initial_result.active_count == len(seeds)
    prediction = live.process_answer(
        release_data["live_answer"],
        requeue_after_prediction=True,
        return_curves=False,
    )
    assert isinstance(prediction, float)
    live.refresh(
        target_timestamp_seconds=release_data["initial_target_timestamp_seconds"]
        + 60.0,
        target_day_offset=release_data["initial_target_day_offset"],
        select_limit=3,
    )
    assert live.current_undo_depth == 1
    assert live.undo_last_process() == 0
    assert live.snapshot() == before
    live.close()
    live.close()
    with pytest.raises(RuntimeError, match="closed"):
        live.current_selection(select_limit=1)


def test_cpu_batch_failure_leaves_runtime_state_unchanged(
    synthetic_model: Path,
    release_data: dict[str, Any],
    tmp_path: Path,
) -> None:
    runtime = _runtime(synthetic_model, release_data)
    runtime.process_many(release_data["process_rows"][:2], mode="fast")
    prediction_before = runtime.predict_many(
        release_data["prediction_rows"],
        mode="fast",
    )
    metadata_before = (
        runtime.processed_review_count,
        runtime.last_review_id,
    )
    before = tmp_path / "before.bin"
    after = tmp_path / "after.bin"
    runtime.save_checkpoint(before)

    invalid = dict(release_data["process_rows"][3])
    del invalid["rating"]
    with pytest.raises(ValueError):
        runtime.process_many(
            [release_data["process_rows"][2], invalid],
            batch_size=2,
            mode="fast",
        )

    runtime.save_checkpoint(after)
    assert after.read_bytes() == before.read_bytes()
    assert (
        runtime.processed_review_count,
        runtime.last_review_id,
    ) == metadata_before
    assert runtime.predict_many(
        release_data["prediction_rows"],
        mode="fast",
    ) == pytest.approx(prediction_before, abs=1e-7)


def test_gpu_unavailable_can_fall_back_without_gpu_hardware(
    synthetic_model: Path,
    release_data: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RWKV_SRS_GPU_ADAPTER", "rwkv-release-test-missing-adapter")
    baseline_rows = release_data["process_rows"][:4]
    prediction_rows = release_data["prediction_rows"]

    runtime = _runtime(synthetic_model, release_data)
    control = _runtime(synthetic_model, release_data)
    runtime.process_many(baseline_rows, mode="fast")
    control.process_many(baseline_rows, mode="fast")
    expected = control.predict_many(prediction_rows, mode="fast")

    # Force the initialization failure through the public preflight API. This
    # does not depend on a GPU being present and exposes the structured error a
    # caller can use to choose CPU Fast safely before submitting mutable work.
    strict = _runtime(synthetic_model, release_data)
    with pytest.raises(GpuUnavailableError) as raised:
        strict.initialize_gpu("predict")
    assert raised.value.committed_rows == 0
    assert raised.value.state_recoverable is True
    assert raised.value.retryable_on_cpu is True

    assert runtime.predict_many(
        prediction_rows,
        mode="gpu",
        fallback_mode="fast",
    ) == pytest.approx(expected, abs=1e-7)

    gpu_process = _runtime(synthetic_model, release_data)
    cpu_process = _runtime(synthetic_model, release_data)
    actual_process = gpu_process.process_many(
        baseline_rows,
        mode="gpu",
        fallback_mode="fast",
    )
    expected_process = cpu_process.process_many(baseline_rows, mode="fast")
    assert actual_process == pytest.approx(expected_process, abs=1e-7)
    assert gpu_process.predict_many(
        prediction_rows,
        mode="fast",
    ) == pytest.approx(
        cpu_process.predict_many(prediction_rows, mode="fast"),
        abs=1e-7,
    )
