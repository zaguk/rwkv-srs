"""Isolated precision lifecycle probe; fabricated inputs, no optional imports."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from rwkv_srs import LiveCandidateSeed, RWKV_SRS


def rows(version: str, count: int = 24) -> list[dict]:
    result = []
    for index in range(count):
        card = index % 3 + 1
        row = dict(
            review_id=index + 1,
            card_id=card,
            note_id=10 + card % 2,
            deck_id=20,
            preset_id=30,
            rating=index % 4 + 1,
        )
        if version == "v1":
            row.update(
                day_offset=index,
                elapsed_days=-1 if index < 3 else 3,
                elapsed_seconds=-1 if index < 3 else 259200,
                state=2,
                duration=1000,
            )
        else:
            start = 5000 + index * 86_400_000
            row.update(
                card_creation_ms=1000 + card,
                review_start_ms=start,
                review_finish_ms=start + 1000,
                duration_ms=1000,
                source_ordinal=index,
                rollover_phase_ms=0,
                is_original_first_review=index < 3,
            )
        result.append(row)
    return result


def queries(version: str, count: int = 3) -> list[dict]:
    if version == "v1":
        return [
            dict(
                review_id=1000 + i,
                card_id=i % 3 + 1,
                note_id=10 + (i % 3 + 1) % 2,
                deck_id=20,
                preset_id=30,
                day_offset=50,
                elapsed_days=27,
                elapsed_seconds=27 * 86400,
            )
            for i in range(count)
        ]
    return [
        dict(
            card_id=i % 3 + 1, target_timestamp_ms=50 * 86_400_000, rollover_phase_ms=0
        )
        for i in range(count)
    ]


def check_storage(runtime: RWKV_SRS, precision: str) -> dict:
    info = runtime.state_storage_info()
    assert info["state_precision"] == precision
    assert info["entities"] == [3, 1, 2, 1, 1]
    assert info["fp16_entities"] == (
        [3, 0, 2, 0, 0] if precision == "fp16" else [0] * 5
    )
    size = 2 if precision == "fp16" else 4
    assert info["payload_bytes"] == [
        3 * 3 * 4352 * size,
        4 * 4352 * 4,
        2 * 2 * 4352 * size,
        3 * 4352 * 4,
        4 * 4352 * 4,
    ]
    return info


def saved(runtime: RWKV_SRS, path: Path) -> bytes:
    runtime.save_checkpoint(path)
    return path.read_bytes()


def close_values(actual, expected, tolerance=2e-6):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        if b is None:
            assert a is None
        else:
            assert a is not None and math.isfinite(a)
            assert abs(a - b) <= tolerance, (a, b, tolerance)


def probe(model: Path, mode: str, owner: bool, gpu: bool = False) -> None:
    with TemporaryDirectory(prefix="rwkv-state-precision-") as directory:
        root = Path(directory)
        options = dict(
            model=model, seed=1729, cpu_mode=mode, runtime_owner_thread=owner
        )
        with (
            RWKV_SRS(**options) as default,
            RWKV_SRS(**options, state_precision="fp32") as explicit,
        ):
            assert default.state_precision == "fp32"
            data = rows(default.model_version)
            predictions = queries(default.model_version)
            a = default.process_many(data, batch_size=7, num_threads=2)
            b = explicit.process_many(data, batch_size=7, num_threads=2)
            assert a == b
            assert saved(default, root / "default.bin") == saved(
                explicit, root / "explicit.bin"
            )
            check_storage(default, "fp32")

        execution = "gpu" if gpu else mode
        with (
            RWKV_SRS(**options, state_precision="fp16") as batch,
            RWKV_SRS(**options, state_precision="fp16") as single,
        ):
            actual = batch.process_many(
                iter(data), mode=execution, batch_size=7, num_threads=2
            )
            if gpu:
                expected = single.process_many(
                    data, mode="gpu", batch_size=1, num_threads=1
                )
            else:
                expected = [
                    single.process(row, return_curves=False, num_threads=1)
                    for row in data
                ]
            close_values(actual, expected, 2e-4 if gpu else 2e-6)
            check_storage(batch, "fp16")
            check_storage(single, "fp16")
            before = saved(batch, root / "before.bin")
            # Header/metadata cannot relabel the encoded storage, and failed
            # native restores leave the committed state unchanged.
            offset = len(b"RWKVPCPUBINCHK1") + 4
            length = int.from_bytes(before[offset : offset + 8], "little")
            start = offset + 8
            metadata = before[start : start + length]
            assert b'"state_precision":"fp16"' in metadata
            bad_metadata = (
                before[:start]
                + metadata.replace(
                    b'"state_precision":"fp16"', b'"state_precision":"fp32"'
                )
                + before[start + length :]
            )
            for broken in (before[:-1], bad_metadata):
                bad_path = root / "broken.bin"
                bad_path.write_bytes(broken)
                try:
                    batch._rnn.restore_checkpoint_bin(bad_path)
                except ValueError:
                    pass
                else:
                    raise AssertionError("corrupt FP16 checkpoint was accepted")
                assert saved(batch, root / "after-failed-restore.bin") == before
            # Only card/note tensor payloads shrink; indexes, other streams and
            # deterministic metadata retain their full precision.
            if batch.model_version == "v1":
                from rwkv_srs.backends.rust import _load_checkpoint_dict

                full_bytes = (root / "default.bin").read_bytes()

                def metadata_size(payload):
                    offset = len(b"RWKVPCPUBINCHK1") + 4
                    return int.from_bytes(payload[offset : offset + 8], "little")

                assert (
                    len(full_bytes)
                    - metadata_size(full_bytes)
                    - (len(before) - metadata_size(before))
                    == (3 * 3 + 2 * 2) * 4352 * 2
                )
                assert batch.expected_checkpoint_size(
                    card_count=3, note_count=2, deck_count=1, preset_count=1
                ) == len(before)
                assert (
                    _load_checkpoint_dict(root / "before.bin")["state_precision"]
                    == "fp16"
                )
            if not gpu:
                assert before == saved(single, root / "single.bin")
            for prediction_mode in ("oracle", "fast") + (("gpu",) if gpu else ()):
                values = batch.predict_many(
                    predictions, mode=prediction_mode, num_threads=1
                )
                if prediction_mode != "oracle":
                    packed = batch.predict_many_f32(
                        predictions, mode=prediction_mode, num_threads=1
                    )
                    close_values(packed, values)
                assert all(math.isfinite(value) for value in values)
                if prediction_mode == "gpu":
                    profile = batch.gpu_profile("predict")
                    if batch.model_version == "v1":
                        assert profile["arithmetic"] == "float32"
                    else:
                        assert profile["prediction_arithmetic_precision"] == "f32"
                if prediction_mode == mode:
                    scalar = batch.predict(predictions[0], num_threads=1)
                    # Scalar and row-batched Fast have independently qualified
                    # kernels; this is not a bitwise cross-kernel contract.
                    close_values([scalar], values[:1], 2e-4)
            assert saved(batch, root / "after-predict.bin") == before
            check_storage(batch, "fp16")
            more = rows(batch.model_version, 25)[-1]
            batch.undoable_process(more, return_curves=False, num_threads=1)
            check_storage(batch, "fp16")
            answered = saved(batch, root / "answered.bin")
            batch.undo_last_process()
            assert saved(batch, root / "undone.bin") == before
            invalid = more | {"card_id": None}
            try:
                batch.process(invalid, return_curves=False, num_threads=1)
            except (ValueError, TypeError):
                pass
            else:
                raise AssertionError("invalid review was accepted")
            assert saved(batch, root / "invalid.bin") == before
            for precision in (None, "fp32"):
                try:
                    with RWKV_SRS(
                        checkpoint=root / "before.bin",
                        cpu_mode=mode,
                        runtime_owner_thread=owner,
                        **({} if precision is None else {"state_precision": precision}),
                    ):
                        pass
                except ValueError as error:
                    assert "FP16 checkpoint cannot be converted to FP32" in str(error)
                else:
                    raise AssertionError("FP16 checkpoint was loaded as FP32")
            # Enforce the rule natively too, not just in facade metadata checks.
            with RWKV_SRS(
                checkpoint=root / "default.bin",
                cpu_mode=mode,
                runtime_owner_thread=owner,
            ) as full_owner:
                full_before = saved(full_owner, root / "native-before.bin")
                try:
                    full_owner._rnn.restore_checkpoint_bin(root / "before.bin")
                except ValueError as error:
                    assert "cannot be converted to FP32" in str(error)
                else:
                    raise AssertionError("native restore widened an FP16 checkpoint")
                assert saved(full_owner, root / "native-after.bin") == full_before
            for precision in ("fp16",):
                with RWKV_SRS(
                    checkpoint=root / "before.bin",
                    cpu_mode=mode,
                    runtime_owner_thread=owner,
                    state_precision=precision,
                ) as restored:
                    check_storage(restored, precision)
                    assert saved(restored, root / "restored.bin") == before
                    restored.process(more, return_curves=False, num_threads=1)
                    check_storage(restored, precision)

            # Full and selective FP32 -> FP16 conversion must produce the same
            # checkpoint, including previously omitted card/note tensors.
            with RWKV_SRS(
                checkpoint=root / "default.bin",
                cpu_mode=mode,
                runtime_owner_thread=owner,
                state_precision="fp16",
            ) as converted:
                check_storage(converted, "fp16")
                converted_bytes = saved(converted, root / "converted.bin")
                for source in ("default.bin", "converted.bin"):
                    with RWKV_SRS(
                        checkpoint=root / source,
                        cards=data[:1],
                        cpu_mode=mode,
                        runtime_owner_thread=owner,
                        state_precision="fp16",
                    ) as partial:
                        for _ in range(2):
                            assert (
                                saved(partial, root / "converted-merged.bin")
                                == converted_bytes
                            )
                with RWKV_SRS(
                    checkpoint=root / "converted.bin",
                    cpu_mode=mode,
                    runtime_owner_thread=owner,
                    state_precision="fp16",
                ) as again:
                    assert saved(again, root / "converted-again.bin") == converted_bytes

            with RWKV_SRS(
                checkpoint=root / "before.bin",
                cards=data[:2],
                cpu_mode=mode,
                runtime_owner_thread=owner,
                state_precision="fp16",
            ) as selected:
                info = selected.state_storage_info()
                assert info["entities"][0] == info["fp16_entities"][0] == 2
                assert saved(selected, root / "merged.bin") == before

            # Live answers use CPU transitions even with GPU ranking. Both undo
            # and refresh must preserve the owner's compressed canonical state.
            seeds = [
                LiveCandidateSeed(
                    row=q,
                    target_retrievability=0.9,
                    intraday_target_retrievability=0.8,
                    tie_breaker=i,
                )
                for i, q in enumerate(predictions)
            ]
            clock = (
                dict(
                    initial_target_timestamp_seconds=50 * 86400,
                    initial_target_day_offset=50,
                )
                if batch.model_version == "v1"
                else dict(
                    initial_target_timestamp_ms=50 * 86_400_000,
                    initial_rollover_phase_ms=0,
                )
            )
            with batch.predict_many_live_session(
                seeds, mode=execution, num_threads=1, **clock
            ) as live:
                live.process_answer(more, num_threads=1, return_curves=False)
                live.undo_last_process()
                check_storage(batch, "fp16")
            assert saved(batch, root / "live-undone.bin") == before
            if not gpu:
                # This fallback regression is hardware-independent and must
                # never upload any state to a real adapter.
                previous = os.environ.get("RWKV_SRS_GPU_ADAPTER")
                os.environ["RWKV_SRS_GPU_ADAPTER"] = "precision-test-no-such-adapter"
                try:
                    batch.process_many(
                        [more], mode="gpu", fallback_mode=mode, num_threads=1
                    )
                finally:
                    if previous is None:
                        os.environ.pop("RWKV_SRS_GPU_ADAPTER", None)
                    else:
                        os.environ["RWKV_SRS_GPU_ADAPTER"] = previous
                assert saved(batch, root / "fallback.bin") == answered
                check_storage(batch, "fp16")

        with RWKV_SRS(**options, state_precision="fp16") as state:
            assert state.build_state_only(
                data, mode=execution, batch_size=7, num_threads=2
            ) == len(data)
            check_storage(state, "fp16")
            if not gpu:
                assert saved(state, root / "state-only.bin") == before
            if state.model_version == "v5o":
                fields = (
                    "card_id",
                    "note_id",
                    "deck_id",
                    "preset_id",
                    "card_creation_ms",
                )
                catalog = [{key: row[key] for key in fields} for row in data[:3]]
                assert state.rebuild_retained_history(
                    data,
                    cards=catalog,
                    rollover_phase_ms=0,
                    mode=execution,
                    batch_size=7,
                    num_threads=2,
                ) == len(data)
                check_storage(state, "fp16")
                assert state.check_history_consistency(data)
    print("precision lifecycle passed")


def long_gpu_probe(model: Path) -> None:
    # Cross the fused-projection threshold and the usual 512-review scan chunk
    # with repeated card/note keys. FP16 rounding prevents using affine scan
    # composition across answer boundaries for these two streams.
    options = dict(model=model, cpu_mode="fast", state_precision="fp16", seed=1729)
    with (
        RWKV_SRS(**options) as cpu,
        RWKV_SRS(**options) as gpu,
        RWKV_SRS(**options) as split,
    ):
        data = rows(cpu.model_version, 1025)
        expected = cpu.process_many(data, mode="fast", num_threads=2)
        actual = gpu.process_many(data, mode="gpu", batch_size=1025, num_threads=2)
        chunked = split.process_many(data, mode="gpu", batch_size=127, num_threads=2)
        # Small FP32 kernel differences can land on opposite FP16 rounding
        # ties. This long, artificial repeated-card trajectory is consequently
        # not bit-identical across CPU/GPU, despite exact conversion parity.
        close_values(actual, expected, 5e-4)
        differences = [abs(a - b) for a, b in zip(actual, expected) if a is not None]
        assert sum(differences) / len(differences) < 1e-4
        close_values(actual, chunked, 2e-4)
        for runtime in (cpu, gpu, split):
            check_storage(runtime, "fp16")
        next_row = rows(cpu.model_version, 1026)[-1]
        close_values(
            [gpu.process(next_row, return_curves=False, num_threads=1)],
            [cpu.process(next_row, return_curves=False, num_threads=1)],
            2e-4,
        )
        check_storage(gpu, "fp16")
    print("long precision replay passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mode", choices=("oracle", "fast"), required=True)
    parser.add_argument("--owner", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--long-gpu", action="store_true")
    args = parser.parse_args()
    probe(args.model, args.mode, args.owner, args.gpu)
    if args.long_gpu:
        long_gpu_probe(args.model)
