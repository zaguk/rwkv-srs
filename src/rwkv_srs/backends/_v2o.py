"""V2o public dispatch; lifecycle publication stays shared with the Rust facade.

V3o takes V2o's inputs unchanged (raw revlog rows, cards and decks tables,
card and time queries) and is dispatched here too. Its creation blocks are
derived natively from the same tables; no caller supplies one.
"""

from __future__ import annotations

import sys
from array import array
from collections import deque
from itertools import islice
from typing import TYPE_CHECKING, Any, Iterable, Literal, Mapping

from rwkv_srs._api_core import (
    GpuError,
    _CHECKPOINT_VERSION,
    _INITIAL_HISTORY_DIGEST,
    _MODEL_LABELS,
    _validate_fingerprint_metadata,
    UndoUnavailableError,
    _validate_batch_size,
    _validate_cpu_mode,
    _validate_execution_mode,
    _validate_num_threads,
)
from rwkv_srs.v2o_batch import (
    _I64_MAX,
    _I64_MIN,
    V2oReviewBatch,
    V2oRowKind,
    pack_card_ids,
    pack_cards,
    pack_decks,
)

if TYPE_CHECKING:
    from rwkv_srs.backends.rust import RWKV_SRS, RustLivePredictionSession

DAY_MS = 86_400_000


def execution_mode(
    value: str, fallback_mode: str | None = None
) -> Literal["oracle", "fast", "gpu"]:
    mode = _validate_execution_mode(value)
    if fallback_mode is not None:
        _validate_cpu_mode(fallback_mode)
        if mode != "gpu":
            raise ValueError("fallback_mode is only valid when mode='gpu'.")
    return mode


def state_mode(
    runtime: RWKV_SRS, value: str | None, operation: str
) -> Literal["oracle", "fast", "gpu"]:
    """A state-changing call's mode: CPU modes follow the process-wide profile, as for V1."""
    mode = execution_mode(runtime.cpu_mode if value is None else value)
    if mode != "gpu" and mode != runtime.cpu_mode:
        raise RuntimeError(
            f"{operation}(mode={mode!r}) cannot run on a runtime constructed "
            f"with cpu_mode={runtime.cpu_mode!r}; Rust CPU modes are process-wide. "
            f"Start a fresh interpreter and construct RWKV_SRS(cpu_mode={mode!r})."
        )
    return mode


def as_batch(rows: Any, kind: V2oRowKind) -> V2oReviewBatch:
    batch = (
        rows if isinstance(rows, V2oReviewBatch) else V2oReviewBatch(rows, kind=kind)
    )
    if batch.kind != kind:
        raise ValueError(f"V2o operation requires a {kind} batch.")
    return batch


def _query_rows(reviews: Any) -> V2oReviewBatch:
    if isinstance(reviews, Mapping):
        reviews = [reviews]
    return as_batch(reviews, "query")


def predict_many(
    runtime: RWKV_SRS,
    reviews: Any,
    *,
    batch_size: int | None,
    num_threads: int | None,
    mode: str,
    fallback_mode: str | None = None,
) -> list[float]:
    mode = execution_mode(mode, fallback_mode)
    requested_batch_size = batch_size
    batch_size = _default_predict_batch_size(mode, batch_size)
    _validate_num_threads(num_threads)
    batch = _query_rows(reviews)
    native = runtime._rnn._native_runtime
    if mode == "gpu":
        from rwkv_srs.backends.rust import _translate_native_gpu_error

        try:
            values = native.v2o_predict_batch(
                batch.to_bytes(), mode, num_threads, batch_size
            )
            return [float(v) for v in values]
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
            batch_size = _default_predict_batch_size(mode, requested_batch_size)
    values = native.v2o_predict_batch(batch.to_bytes(), mode, num_threads, batch_size)
    return [float(v) for v in values]


def predict_one(runtime: RWKV_SRS, review: Any, *, num_threads: int | None) -> float:
    """Scalar prediction on V1's scalar path (readable per-row forward)."""
    _validate_num_threads(num_threads)
    native = runtime._rnn._native_runtime
    if type(review) is dict:
        # Plain in-range ints need no transport; anything else takes the
        # batch path below, which raises the exact validation errors.
        card_id = review.get("card_id")
        target = review.get("target_timestamp_ms")
        if (
            type(card_id) is int
            and type(target) is int
            and _I64_MIN <= card_id <= _I64_MAX
            and _I64_MIN <= target <= _I64_MAX
        ):
            return float(native.v2o_predict_one(card_id, target, num_threads))
    if not isinstance(review, Mapping):
        raise TypeError("V2o query 0 must be a mapping.")
    batch = V2oReviewBatch([review], kind="query")  # validates both fields
    raw = batch.to_bytes()
    card_id = int.from_bytes(raw[:8], "little", signed=True)
    target = int.from_bytes(raw[8:16], "little", signed=True)
    return float(native.v2o_predict_one(card_id, target, num_threads))


def _default_predict_batch_size(mode: str, batch_size: int | None) -> int:
    """V1's defaults: GPU 8,192 rows, Fast 96, Oracle 192."""
    if batch_size is not None:
        return _validate_batch_size(batch_size)
    from rwkv_srs.backends.rust import (
        DEFAULT_FAST_PREDICT_MANY_BATCH_SIZE,
        DEFAULT_GPU_PREDICT_MANY_BATCH_SIZE,
        DEFAULT_PREDICT_MANY_BATCH_SIZE,
    )

    if mode == "gpu":
        return DEFAULT_GPU_PREDICT_MANY_BATCH_SIZE
    if mode == "fast":
        return DEFAULT_FAST_PREDICT_MANY_BATCH_SIZE
    return DEFAULT_PREDICT_MANY_BATCH_SIZE


def predict_many_f32(
    runtime: RWKV_SRS,
    reviews: Any,
    *,
    batch_size: int | None,
    num_threads: int | None,
    mode: str,
) -> array:
    if mode == "oracle":
        raise ValueError(
            "predict_many_f32 mode must be 'fast' or 'gpu'; "
            "the Oracle result is available through predict_many()."
        )
    mode = execution_mode(mode)
    batch_size = _default_predict_batch_size(mode, batch_size)
    _validate_num_threads(num_threads)
    batch = _query_rows(reviews)
    try:
        encoded = runtime._rnn._native_runtime.v2o_predict_batch_f32(
            batch.to_bytes(), mode, num_threads, batch_size
        )
    except Exception as exc:
        if mode != "gpu":
            raise
        from rwkv_srs.backends.rust import _translate_native_gpu_error

        error = _translate_native_gpu_error(exc, operation="predict", phase="execute")
        if error is None:
            raise
        raise error from exc
    output = array("f")
    output.frombytes(encoded)
    if sys.byteorder != "little":
        output.byteswap()
    return output


def process_batch(
    runtime: RWKV_SRS,
    batch: V2oReviewBatch,
    *,
    output: bool,
    undoable: bool,
    mode: str,
    num_threads: int | None,
    result_sink: list[float | None] | None = None,
    fully_resident: bool = False,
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
            runtime._rnn._native_runtime.v2o_process_batch(
                batch.to_bytes(), output, undoable, mode, num_threads, fully_resident
            )
        )
        results = [None if r is None else float(r) for r in results]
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
    except BaseException as exc:
        native = runtime._rnn._native_runtime
        # Finalizing a committed GPU prefix clears the native progress; take
        # it first.
        progress = native.take_gpu_process_progress() if mode == "gpu" else None
        if runtime._abort_native_mutation(token, before):
            restore_sink()
        elif mode == "gpu":
            # As in V1, the GPU scan keeps the chunks it committed before the
            # failure; publish the matching history metadata.
            count, last_id, digest, _ = native.v2o_history_metadata()
            runtime.last_review_id = last_id
            runtime.processed_review_count = count
            runtime._history_digest = digest
            runtime._undo_metadata_stack = deque()
        if mode != "gpu":
            raise
        from rwkv_srs.backends.rust import _translate_native_gpu_error

        committed, partial, _, _ = progress
        partial = [None if p != p else float(p) for p in partial]
        error = _translate_native_gpu_error(
            exc,
            operation="process",
            phase="execute",
            committed_rows=int(committed),
            partial_results=partial if output else (),
        )
        if error is None:
            raise
        raise error from exc
    runtime._commit_native_mutation(token, before, on_abort=restore_sink)
    return results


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
    execution_mode(runtime.cpu_mode if mode is None else mode, fallback_mode)
    mode = state_mode(runtime, mode, "process_many")
    if fallback_mode is not None:
        state_mode(runtime, fallback_mode, "process_many")
    from rwkv_srs.backends.rust import (
        DEFAULT_GPU_PROCESS_MANY_BATCH_SIZE,
        _prefer_fully_resident_gpu_process_state,
    )

    # V1's GPU policy: 32,767-review batches, and the fully resident arena
    # for complete calls of at least 200,000 reviews.
    default_size = DEFAULT_GPU_PROCESS_MANY_BATCH_SIZE if mode == "gpu" else 10_000
    size = default_size if batch_size is None else _validate_batch_size(batch_size)
    fully_resident = mode == "gpu" and _prefer_fully_resident_gpu_process_state(reviews)
    _validate_num_threads(num_threads)
    runtime._clear_undo_history()
    if isinstance(reviews, V2oReviewBatch):
        source = as_batch(reviews, "revlog")
        batches = (
            source.slice(start, min(start + size, len(source)))
            for start in range(0, len(source), size)
        )
    else:
        rows = iter(reviews)
        batches = (
            as_batch(chunk, "revlog")
            for chunk in iter(lambda: list(islice(rows, size)), [])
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
                fully_resident=fully_resident,
            )
        except GpuError as error:
            if fallback_mode is None or not error.retryable_on_cpu:
                error._prepend_process_progress(count, results)
                raise
            # V1's fallback: keep the committed GPU prefix, release the GPU
            # (publishing its deferred state) and finish on the CPU.
            if output:
                results.extend(error.partial_results)
            count += error.committed_rows
            runtime.release_gpu()
            mode = fallback_mode
            remainder = batch.slice(error.committed_rows, len(batch))
            process_batch(
                runtime,
                remainder,
                output=output,
                undoable=False,
                mode=mode,
                num_threads=num_threads,
                result_sink=results if output else None,
            )
            count += len(remainder)
            continue
        count += len(batch)
    return results if output else count


def process_one(
    runtime: RWKV_SRS, review: Any, *, undoable: bool, num_threads: int | None
) -> float | None:
    mode = execution_mode(runtime.cpu_mode)
    _validate_num_threads(num_threads)
    if undoable and runtime.undo_limit == 0:
        raise UndoUnavailableError("undoable_process is disabled because undo_limit=0.")
    batch = as_batch([review], "revlog")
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


def rebuild_collection(
    runtime: RWKV_SRS,
    revlog: Any,
    *,
    cards: Iterable[Mapping[str, Any]],
    decks: Iterable[Mapping[str, Any]],
    rollover_phase_ms: int,
    mode: str | None,
    num_threads: int | None,
    _return_predictions: bool = False,
    _qualification: tuple[Any, Any] | None = None,
    _qualification_blocks: Mapping[int, int] | None = None,
) -> int | tuple[int, list[float]]:
    """``_return_predictions`` also returns the replay's query probabilities
    (model-row order); ``_qualification`` injects frozen (identity, baselines)
    draws. ``_qualification_blocks`` (V3o) replaces the block rule over every
    card with a mapping that gives each card's block label. All three are
    qualification hooks, not public API."""
    mode = state_mode(runtime, mode, "rebuild_collection")
    identity, baselines = _qualification or (None, None)
    block_table = None
    if _qualification_blocks is not None:
        pairs = array("q")
        for card_id, label in _qualification_blocks.items():
            pairs.append(card_id)
            pairs.append(label)
        if sys.byteorder != "little":
            pairs.byteswap()
        block_table = pairs.tobytes()
    _validate_num_threads(num_threads)
    if type(rollover_phase_ms) is bool or not isinstance(rollover_phase_ms, int):
        raise TypeError("rollover_phase_ms must be an integer.")
    if not 0 <= rollover_phase_ms < DAY_MS:
        raise ValueError("rollover_phase_ms must lie in [0, 86400000).")
    batch = as_batch(revlog, "revlog")
    cards_bytes, decks_bytes = pack_cards(cards), pack_decks(decks)
    before = runtime._mutation_publication_snapshot()
    old_scope, old_backing = runtime._state_scope, runtime._backing_checkpoint

    def restore_scope() -> None:
        runtime._state_scope, runtime._backing_checkpoint = old_scope, old_backing

    token = runtime._rnn.begin_mutation()
    try:
        count, last_id, digest, predictions = (
            runtime._rnn._native_runtime.v2o_rebuild_collection(
                batch.to_bytes(),
                cards_bytes,
                decks_bytes,
                rollover_phase_ms,
                mode,
                num_threads,
                _return_predictions,
                identity,
                baselines,
                block_table,
            )
        )
        runtime.last_review_id = last_id
        runtime.processed_review_count = count
        runtime._history_digest = digest
        runtime._undo_metadata_stack = deque()
        runtime._state_scope = None
        runtime._backing_checkpoint = None
        runtime._prepare_process_publication(count, None)
    except BaseException as exc:
        if runtime._abort_native_mutation(token, before):
            restore_scope()
        if mode != "gpu":
            raise
        from rwkv_srs.backends.rust import _translate_native_gpu_error

        # A rebuild is detached: nothing of a failed GPU replay is committed.
        error = _translate_native_gpu_error(exc, operation="process", phase="execute")
        if error is None:
            raise
        raise error from exc
    runtime._commit_native_mutation(token, before, on_abort=restore_scope)
    if _return_predictions:
        return count, [float(p) for p in predictions]
    return count


def update_catalog(
    runtime: RWKV_SRS,
    *,
    cards: Iterable[Mapping[str, Any]] = (),
    decks: Iterable[Mapping[str, Any]] = (),
    deleted_card_ids: Iterable[Any] = (),
) -> None:
    runtime._rnn._native_runtime.v2o_update_catalog(
        pack_cards(cards), pack_decks(decks), pack_card_ids(deleted_card_ids)
    )
    runtime._undo_metadata_stack = deque()


# The history fingerprint holds two SHA-256 chains.
#
# ``digest`` chains every raw revlog row the runtime consumed, in processing
# order (revlog ID, then input position).
#
# ``catalog_digest`` chains, for each committed row, the row's ``id`` and
# ``cid`` with what the catalog said of its card when the row was processed:
# the ``note_id``, the home ``deck_id``, that deck's ``preset_id`` (0 for a
# deck without a decks row), the card's rank among its note's cards by card ID
# (0 for the first) and whether it lies in the note's first creation batch (1
# or 0: no gap above 1,000 ms between the note's cards up to it). The
# committed rows are the rated rows of a card from its first learning row on.
# Unrated rows, cram rows, rows of a card that never started learning and
# rows of a card without a cards row add nothing to it.
CATALOG_CANONICALIZATION = "rwkv-p-v2o-catalog-le-v1"
CATALOG_FIELDS = (
    "id",
    "cid",
    "note_id",
    "deck_id",
    "preset_id",
    "note_rank",
    "note_first_batch",
)

# V3o's chains have their own names. Its catalog chain covers every committed
# row, also a row of a card without a cards row, and adds two values after
# ``cid``: ``block_id``, the key of the card's creation block, and ``placed``
# (1 when the card had a cards row, and then the five placement values follow
# as in V2o; 0 otherwise, followed by five zeros).
#
# A block's key is the ID of the first card that committed a row in it. A
# snapshot is given the keys a rebuild of it would assign: the block rule over
# every card of ``cards`` and every deleted card with committed rows, named in
# the order the cards first commit. Two histories of the same rows therefore
# have the same keys exactly when they group the cards with committed rows
# the same way. Cards without committed rows have no key and do not count.
V3O_CATALOG_CANONICALIZATION = "rwkv-p-v3o-catalog-le-v1"
V3O_CATALOG_FIELDS = (
    "id",
    "cid",
    "block_id",
    "placed",
    "note_id",
    "deck_id",
    "preset_id",
    "note_rank",
    "note_first_batch",
)

HistoryMismatch = Literal["rows", "catalog"]


def _catalog_chain(model_version: str) -> tuple[str, tuple[str, ...]]:
    if model_version == "v3o":
        return V3O_CATALOG_CANONICALIZATION, V3O_CATALOG_FIELDS
    return CATALOG_CANONICALIZATION, CATALOG_FIELDS


def history_fingerprint(
    base: dict[str, Any], catalog_digest: str, *, model_version: str = "v2o"
) -> dict[str, Any]:
    """The facade's rows fingerprint with the catalog chain added."""
    canonicalization, fields = _catalog_chain(model_version)
    return {
        **base,
        "catalog_canonicalization": canonicalization,
        "catalog_fields": list(fields),
        "catalog_digest": catalog_digest,
    }


def snapshot_fingerprint(
    rows: Any, limit: int, cards: Any, decks: Any, *, model_version: str = "v2o"
) -> tuple[int, int | None, str, str]:
    """(count, last revlog id, rows digest, catalog digest) of the first
    ``limit`` raw rows under a snapshot's catalog, as a rebuild computes it."""
    if cards is None or decks is None:
        raise ValueError(
            f"A {_MODEL_LABELS[model_version]} history check needs the snapshot's catalog: pass cards= and "
            "decks=, the tables rebuild_collection takes."
        )
    batch = as_batch(
        rows if isinstance(rows, V2oReviewBatch) else list(islice(rows, limit)),
        "revlog",
    )
    from rwkv_srs import _native

    # Rows are compared in processing order however they are listed.
    return _native.v2o_history_fingerprint(
        batch.to_bytes(),
        limit,
        pack_cards(cards),
        pack_decks(decks),
        model_version == "v3o",
    )


def history_mismatch(
    expected: tuple[int, int | None, str, str],
    rows: Any,
    cards: Any,
    decks: Any,
    *,
    model_version: str = "v2o",
) -> HistoryMismatch | None:
    """Compare a snapshot with a stored fingerprint (count, last revlog id,
    rows digest, catalog digest): the part that differs, or ``None``."""
    count, last_id, digest, catalog_digest = expected
    actual = snapshot_fingerprint(
        rows, count, cards, decks, model_version=model_version
    )
    if actual[:3] != (count, last_id, digest):
        return "rows"
    if actual[3] != catalog_digest:
        return "catalog"
    return None


def runtime_history(runtime: RWKV_SRS) -> tuple[int, int | None, str, str]:
    """The committed history of a runtime: the native state is authoritative."""
    return runtime._rnn._native_runtime.v2o_history_metadata()


def _is_digest(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def checkpoint_catalog_digest(metadata: dict[str, Any]) -> str:
    """The catalog digest of metadata that ``checkpoint_history`` accepted."""
    return metadata["history_fingerprint"]["catalog_digest"]


def checkpoint_history(
    metadata: dict[str, Any], *, model_version: str = "v2o"
) -> tuple[int | None, int, str]:
    """Validate the facade metadata before native payload/state validation."""
    label = _MODEL_LABELS[model_version]
    if (
        type(metadata.get("version")) is not int
        or metadata["version"] != _CHECKPOINT_VERSION
    ):
        raise ValueError(f"Unsupported {label} checkpoint metadata version.")
    history = metadata.get("history_fingerprint")
    if not isinstance(history, dict):
        raise ValueError(f"{label} checkpoint requires a history_fingerprint object.")
    if model_version == "v2o" and history.get("version") == 1:
        raise ValueError(
            "This V2o checkpoint holds history fingerprint version 1, which "
            "does not record the notes, decks and presets its reviews were "
            "processed under; this build reads only version 2. Build it again "
            "with rebuild_collection."
        )
    _validate_fingerprint_metadata(history, model_version=model_version)
    canonicalization, fields = _catalog_chain(model_version)
    if history.get("catalog_canonicalization") != canonicalization or history.get(
        "catalog_fields"
    ) != list(fields):
        raise ValueError(f"Unsupported {label} history fingerprint catalog chain.")
    count, last_id, digest = (
        history.get(k) for k in ("processed_review_count", "last_review_id", "digest")
    )
    catalog_digest = history.get("catalog_digest")
    if type(count) is not int or not 0 <= count < 2**64:
        raise ValueError(
            f"{label} checkpoint review count must be an unsigned-64-bit integer."
        )
    if last_id is not None and (
        type(last_id) is not int or not -(2**63) <= last_id < 2**63
    ):
        raise ValueError(
            f"{label} checkpoint last_review_id must be a signed-64-bit integer or null."
        )
    if not _is_digest(digest) or not _is_digest(catalog_digest):
        raise ValueError(
            f"{label} checkpoint digests must be lowercase SHA-256 hexadecimal."
        )
    if (count == 0) != (last_id is None) or (
        count == 0
        and (
            digest != _INITIAL_HISTORY_DIGEST
            or catalog_digest != _INITIAL_HISTORY_DIGEST
        )
    ):
        raise ValueError(f"{label} checkpoint empty-history metadata is inconsistent.")
    if (
        metadata.get("processed_review_count") != count
        or metadata.get("last_review_id") != last_id
    ):
        raise ValueError(f"{label} checkpoint root/history metadata disagree.")
    return last_id, count, digest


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
    batch = as_batch([review], "revlog")
    previous_metadata = runtime._undo_metadata_snapshot()
    before = runtime._mutation_publication_snapshot()
    previous_generation = facade._generation

    def restore_facade() -> None:
        facade._generation = previous_generation

    token = runtime._rnn.begin_mutation()
    try:
        result, generation, count, last_id, digest = (
            runtime._rnn._native_runtime.v2o_live_process_answer(
                session_token, batch.to_bytes(), requeue, num_threads
            )
        )
        result = None if result is None else float(result)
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
