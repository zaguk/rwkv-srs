"""V5o public dispatch; lifecycle publication stays shared with the Rust facade."""

from __future__ import annotations

from collections import deque
from array import array
from itertools import islice
from typing import TYPE_CHECKING, Any, Literal

from rwkv_srs._api_core import (
    _validate_batch_size,
    _validate_cpu_mode,
    _validate_execution_mode,
    _validate_num_threads,
    UndoUnavailableError,
    _CHECKPOINT_VERSION,
    _INITIAL_HISTORY_DIGEST,
    _validate_fingerprint_metadata,
)
from rwkv_srs.v5o_batch import V5oReviewBatch, V5oRowKind

if TYPE_CHECKING:
    from rwkv_srs.backends.rust import RWKV_SRS, RustLivePredictionSession


def checkpoint_history(metadata: dict[str, Any]) -> tuple[int | None, int, str]:
    """Validate the facade metadata before native payload/state validation."""
    if (
        type(metadata.get("version")) is not int
        or metadata["version"] != _CHECKPOINT_VERSION
    ):
        raise ValueError("Unsupported V5o checkpoint metadata version.")
    history = metadata.get("history_fingerprint")
    if not isinstance(history, dict):
        raise ValueError("V5o checkpoint requires a history_fingerprint object.")
    if type(history.get("version")) is not int:
        raise ValueError("V5o history fingerprint version must be an integer.")
    _validate_fingerprint_metadata(history, model_version="v5o")
    count, last_id, digest = (
        history.get(key)
        for key in ("processed_review_count", "last_review_id", "digest")
    )
    if type(count) is not int or not 0 <= count < 2**64:
        raise ValueError(
            "V5o checkpoint review count must be an unsigned-64-bit integer."
        )
    if last_id is not None and (
        type(last_id) is not int or not -(2**63) <= last_id < 2**63
    ):
        raise ValueError(
            "V5o checkpoint last_review_id must be a signed-64-bit integer or null."
        )
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError("V5o checkpoint digest must be lowercase SHA-256 hexadecimal.")
    if (count == 0) != (last_id is None) or (
        count == 0 and digest != _INITIAL_HISTORY_DIGEST
    ):
        raise ValueError("V5o checkpoint empty-history metadata is inconsistent.")
    if (
        type(metadata.get("processed_review_count")) is not int
        or metadata["processed_review_count"] != count
    ):
        raise ValueError("V5o checkpoint root/history review counts disagree.")
    if (
        type(metadata.get("last_review_id")) is not type(last_id)
        or metadata.get("last_review_id") != last_id
    ):
        raise ValueError("V5o checkpoint root/history last review IDs disagree.")
    return last_id, count, digest


def execution_mode(
    value: str, fallback_mode: str | None = None, *, prediction: bool = False
) -> Literal["oracle", "fast", "gpu"]:
    mode = _validate_execution_mode(value)
    if fallback_mode is not None:
        _validate_cpu_mode(fallback_mode)
        if mode != "gpu":
            raise ValueError("fallback_mode is only valid when mode='gpu'.")
    return mode


def as_batch(rows: Any, kind: V5oRowKind) -> V5oReviewBatch:
    batch = (
        rows if isinstance(rows, V5oReviewBatch) else V5oReviewBatch(rows, kind=kind)
    )
    if batch.kind != kind:
        raise ValueError(f"V5o operation requires a {kind} batch.")
    return batch


def predict_many(
    runtime: RWKV_SRS,
    reviews: Any,
    *,
    batch_size: int | None,
    num_threads: int | None,
    mode: str,
    fallback_mode: str | None = None,
) -> list[float]:
    mode = execution_mode(mode, fallback_mode, prediction=True)
    size = (
        (1024 if mode == "gpu" else 96 if mode == "fast" else 192)
        if batch_size is None
        else _validate_batch_size(batch_size)
    )
    _validate_num_threads(num_threads)
    batch = as_batch(reviews, "query")
    if mode == "gpu":
        from rwkv_srs.backends.rust import _translate_native_gpu_error

        try:
            return runtime._rnn._native_runtime.v5o_predict_batch_gpu(
                batch._native_batch, size, num_threads
            )
        except Exception as exc:
            error = _translate_native_gpu_error(
                exc, operation="predict", phase="execute"
            )
            if error is None:
                raise
            if fallback_mode is None or not error.retryable_on_cpu:
                raise error from exc
            runtime.release_gpu()
            mode = fallback_mode
    return runtime._rnn._native_runtime.v5o_predict_batch(
        batch._native_batch, size, mode, num_threads
    )


def predict_many_f32(
    runtime: RWKV_SRS,
    reviews: Any,
    *,
    batch_size: int | None,
    num_threads: int | None,
    mode: str,
) -> array:
    if _validate_execution_mode(mode) == "oracle":
        raise ValueError("predict_many_f32 mode must be 'fast' or 'gpu'.")
    execution_mode(mode, prediction=True)
    size = (
        (1024 if mode == "gpu" else 96)
        if batch_size is None
        else _validate_batch_size(batch_size)
    )
    _validate_num_threads(num_threads)
    batch = as_batch(reviews, "query")
    native = runtime._rnn._native_runtime
    if mode == "gpu":
        from rwkv_srs.backends.rust import _translate_native_gpu_error

        try:
            encoded = native.v5o_predict_batch_gpu_f32(
                batch._native_batch, size, num_threads
            )
        except Exception as exc:
            error = _translate_native_gpu_error(
                exc, operation="predict", phase="execute"
            )
            if error is None:
                raise
            raise error from exc
    else:
        encoded = native.v5o_predict_batch_fast_f32(
            batch._native_batch, size, num_threads
        )
    output = array("f")
    output.frombytes(encoded)
    return output


def process_batch(
    runtime: RWKV_SRS,
    batch: V5oReviewBatch,
    *,
    output: bool,
    undoable: bool,
    mode: str,
    num_threads: int | None,
    result_sink: list[float | None] | None = None,
) -> list[float | None]:
    previous_metadata = runtime._undo_metadata_snapshot() if undoable else None
    before = runtime._mutation_publication_snapshot()
    sink_size = len(result_sink) if result_sink is not None else 0

    def restore_sink() -> None:
        if result_sink is not None:
            del result_sink[sink_size:]

    token = runtime._rnn.begin_mutation()
    try:
        results, count, last_id, digest = (
            runtime._rnn._native_runtime.v5o_process_batch(
                batch._native_batch, output, undoable, mode, num_threads
            )
        )
        runtime.last_review_id = last_id
        runtime.processed_review_count = count
        runtime._history_digest = digest
        runtime._undo_metadata_stack = deque(before[3]) if undoable else deque()
        if undoable:
            assert previous_metadata is not None
            runtime._undo_metadata_stack.append(previous_metadata)
            runtime._trim_undo_metadata_stack()
        if result_sink is not None:
            result_sink.extend(results)
        runtime._prepare_process_publication(results, result_sink)
    except BaseException:
        if runtime._abort_native_mutation(token, before):
            restore_sink()
        raise
    runtime._commit_native_mutation(token, before, on_abort=restore_sink)
    return results


def rebuild_retained_history(
    runtime: RWKV_SRS,
    reviews: Any,
    *,
    cards: Any,
    rollover_phase_ms: int,
    batch_size: int | None,
    num_threads: int | None,
    mode: str | None,
) -> int:
    mode = execution_mode(runtime.cpu_mode if mode is None else mode)
    size = (
        (1024 if mode == "gpu" else 10_000)
        if batch_size is None
        else _validate_batch_size(batch_size)
    )
    _validate_num_threads(num_threads)
    if isinstance(reviews, V5oReviewBatch):
        reviews = reviews._native_batch
    before = runtime._mutation_publication_snapshot()
    old_scope, old_backing = runtime._state_scope, runtime._backing_checkpoint_path

    def restore_scope() -> None:
        runtime._state_scope, runtime._backing_checkpoint_path = old_scope, old_backing

    token = runtime._rnn.begin_mutation()
    try:
        count, last_id, digest = (
            runtime._rnn._native_runtime.v5o_rebuild_retained_history(
                reviews, cards, rollover_phase_ms, size, mode, num_threads
            )
        )
        runtime.last_review_id = last_id
        runtime.processed_review_count = count
        runtime._history_digest = digest
        runtime._undo_metadata_stack = deque()
        runtime._state_scope = None
        runtime._backing_checkpoint_path = None
        runtime._prepare_process_publication(count, None)
    except BaseException as exc:
        if runtime._abort_native_mutation(token, before):
            restore_scope()
        if mode == "gpu" and isinstance(exc, Exception):
            from rwkv_srs.backends.rust import _translate_native_gpu_error

            error = _translate_native_gpu_error(
                exc, operation="process", phase="execute", state_recoverable=True
            )
            if error is not None:
                # Rebuild chunks never publish a public processed prefix.
                raise error from exc
        raise
    runtime._commit_native_mutation(token, before, on_abort=restore_scope)
    return count


def process_one(
    runtime: RWKV_SRS, review: Any, *, undoable: bool, num_threads: int | None
) -> float | None:
    mode = execution_mode(runtime.cpu_mode)
    _validate_num_threads(num_threads)
    if undoable and runtime.undo_limit == 0:
        raise UndoUnavailableError("undoable_process is disabled because undo_limit=0.")
    batch = as_batch([review], "answer")
    if not undoable:
        runtime._clear_undo_history()
    return process_batch(
        runtime,
        batch,
        output=True,
        undoable=undoable,
        mode=mode,
        num_threads=num_threads,
    )[0]


def process_live_answer(
    runtime: RWKV_SRS,
    session_token: int,
    review: Any,
    *,
    facade: RustLivePredictionSession,
    requeue: bool,
    num_threads: int | None,
) -> float | None:
    """Publish an answer, native history, and the paired Live index together."""
    _validate_num_threads(num_threads)
    batch = as_batch([review], "answer")
    previous_metadata = runtime._undo_metadata_snapshot()
    before = runtime._mutation_publication_snapshot()
    previous_generation = facade._generation

    def restore_facade() -> None:
        facade._generation = previous_generation

    token = runtime._rnn.begin_mutation()
    try:
        result, generation, count, last_id, digest = (
            runtime._rnn._native_runtime.v5o_live_process_answer(
                session_token, batch._native_batch, requeue, num_threads
            )
        )
        runtime.last_review_id = last_id
        runtime.processed_review_count = count
        runtime._history_digest = digest
        runtime._undo_metadata_stack = deque(before[3])
        runtime._undo_metadata_stack.append(previous_metadata)
        runtime._trim_undo_metadata_stack()
        facade._generation = generation
        runtime._prepare_process_publication(result, None)
    except BaseException:
        if runtime._abort_native_mutation(token, before):
            restore_facade()
        raise
    runtime._commit_native_mutation(token, before, on_abort=restore_facade)
    return result


def process_many(
    runtime: RWKV_SRS,
    reviews: Any,
    *,
    output: bool,
    batch_size: int | None,
    num_threads: int | None,
    mode: str | None,
    fallback_mode: str | None = None,
) -> list[float | None] | int:
    mode = execution_mode(runtime.cpu_mode if mode is None else mode, fallback_mode)
    size = (
        (1024 if mode == "gpu" else 10_000)
        if batch_size is None
        else _validate_batch_size(batch_size)
    )
    if mode == "gpu":
        size = min(size, 1024)
    _validate_num_threads(num_threads)
    runtime._clear_undo_history()
    if isinstance(reviews, V5oReviewBatch):
        source_batch = as_batch(reviews, "answer")
        batches = (
            source_batch.slice(start, min(start + size, len(source_batch)))
            for start in range(0, len(source_batch), size)
        )
    else:
        source = iter(reviews)
        batches = (
            as_batch(rows, "answer")
            for rows in iter(lambda: list(islice(source, size)), [])
        )
    results: list[float | None] = []
    count = 0
    for batch in batches:
        try:
            process_batch(
                runtime,
                batch,
                output=output,
                undoable=False,
                mode=mode,
                num_threads=num_threads,
                result_sink=results if output else None,
            )
        except Exception as exc:
            if mode != "gpu":
                raise
            from rwkv_srs.backends.rust import _translate_native_gpu_error

            error = _translate_native_gpu_error(
                exc,
                operation="process",
                phase="execute",
                committed_rows=count,
                partial_results=results if output else (),
                state_recoverable=True,
            )
            if error is None:
                raise
            if fallback_mode is None or not error.retryable_on_cpu:
                raise error from exc
            # The failed native stage was aborted. Synchronize only the prior
            # committed prefix before retrying this exact batch on the CPU.
            runtime.release_gpu()
            mode = fallback_mode
            process_batch(
                runtime,
                batch,
                output=output,
                undoable=False,
                mode=mode,
                num_threads=num_threads,
                result_sink=results if output else None,
            )
        count += len(batch)
    return results if output else count
