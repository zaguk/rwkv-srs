"""V5o-native integer-clock input transport (no V1 float timing adapter)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from importlib import import_module
from typing import Any, Literal

from rwkv_srs._api_core import ReviewInput

V5oRowKind = Literal["query", "answer"]


class V5oReviewBatch:
    """Immutable once-parsed V5o query or answer inputs.

    Queries contain ``card_id``, ``target_timestamp_ms``, and
    ``rollover_phase_ms``. Hierarchy metadata comes from committed answers.
    Answers contain ``review_id``, ``card_id``, ``review_start_ms``,
    ``review_finish_ms``, ``duration_ms``, ``source_ordinal``, ``rating``,
    ``is_original_first_review`` (bool), and ``rollover_phase_ms``. Optional
    ``note_id``, ``deck_id``, ``preset_id`` and ``card_creation_ms`` default to
    missing. IDs and clocks must be signed-64-bit integers, never floats.

    ``source_ordinal`` breaks ties between identical review-finish timestamps.
    Rows must be supplied in retained-history order. Only cards belonging to
    the current retained inventory should enter the runtime. Scheduler state
    is ignored, as it was during V5o training.

    :meth:`from_columns` avoids per-row mappings. :meth:`from_buffer` accepts
    a homogeneous, self-identifying little-endian envelope. Its 24-byte header
    contains ``magic[8] = b"RWSV5B01"``, followed by four unsigned 32-bit fields:
    schema version (1), kind (0=query, 1=answer), record size, and reserved zero.

    A query record is three signed i64 values (24 bytes): ``card_id``,
    ``target_timestamp_ms``, ``rollover_phase_ms``. An answer record is 96 bytes:
    four presence bytes for note/deck/preset/creation, a rating byte, a boolean
    first-review byte, two reserved zero bytes, then eleven signed i64 values::

        review_id, card_id, note_id, deck_id, preset_id, card_creation_ms,
        review_start_ms, review_finish_ms, duration_ms, source_ordinal,
        rollover_phase_ms

    Presence/boolean bytes must be 0 or 1. Absent optional payloads and reserved
    bytes must be zero. This schema is independent of the V1 transports and
    has no floating-point timestamp or missing-ID sentinel. Empty envelopes
    retain their explicit query/answer kind. All constructors copy into immutable
    native ownership; slices share that storage without re-parsing rows.
    """

    __slots__ = ("_native_batch",)

    MAGIC = b"RWSV5B01"
    SCHEMA_VERSION = 1
    HEADER_SIZE = 24
    QUERY_RECORD_SIZE = 24
    ANSWER_RECORD_SIZE = 96

    def __init__(self, reviews: Iterable[ReviewInput], *, kind: V5oRowKind) -> None:
        native = import_module("rwkv_srs._native")
        object.__setattr__(
            self, "_native_batch", native.NativeV5oReviewBatch(reviews, kind=kind)
        )

    @classmethod
    def from_columns(
        cls, *, kind: V5oRowKind, columns: Mapping[str, Sequence[Any]]
    ) -> V5oReviewBatch:
        """Parse equal-length named sequences directly, without row dictionaries.

        Required fields are the same as mapping construction. Optional answer
        columns may be absent or contain ``None``. Extra fields are ignored,
        except mixing query and answer timestamps is rejected. Values use the
        same strict integer/boolean validation as mapping rows. Each column
        must be sized and support zero-based positional indexing (for example,
        a list or NumPy array).
        """
        if not isinstance(columns, Mapping):
            raise TypeError("columns must be a mapping of field names to sequences.")
        native = import_module("rwkv_srs._native")
        return cls._from_native(native.NativeV5oReviewBatch.from_columns(kind, columns))

    @classmethod
    def from_buffer(cls, records: Any) -> V5oReviewBatch:
        """Parse a complete canonical record envelope into immutable native rows.

        Bytes need no intermediate Python copy. Other C-contiguous buffer
        providers are snapshotted once before parsing, so subsequent caller
        mutation cannot change this batch.
        """
        try:
            view = memoryview(records)
        except TypeError as exc:
            raise TypeError("records must support the Python buffer protocol.") from exc
        if not view.c_contiguous:
            raise ValueError("records must be C-contiguous.")
        try:
            encoded = (
                records if isinstance(records, bytes) else view.cast("B").tobytes()
            )
        except TypeError as exc:
            raise ValueError(
                "records must be castable to a contiguous byte buffer."
            ) from exc
        native = import_module("rwkv_srs._native")
        return cls._from_native(native.NativeV5oReviewBatch.from_record_buffer(encoded))

    @classmethod
    def _from_native(cls, native_batch: Any) -> V5oReviewBatch:
        result = object.__new__(cls)
        object.__setattr__(result, "_native_batch", native_batch)
        return result

    def to_buffer(self) -> bytes:
        """Encode this batch view as a canonical versioned record envelope."""
        return self._native_batch.to_record_buffer()

    def transport_profile(self) -> dict[str, int | str]:
        """Construction timing and current view size; zero source bytes means unknown."""
        return dict(self._native_batch.transport_profile())

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("V5oReviewBatch is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("V5oReviewBatch is immutable")

    def __len__(self) -> int:
        return len(self._native_batch)

    @property
    def kind(self) -> V5oRowKind:
        return self._native_batch.kind

    def slice(self, start: int, stop: int) -> V5oReviewBatch:
        return self._from_native(self._native_batch.slice(start, stop))

    def __getitem__(self, index: slice) -> V5oReviewBatch:
        if not isinstance(index, slice):
            raise TypeError(
                "V5oReviewBatch supports slices, not individual row access."
            )
        start, stop, step = index.indices(len(self))
        if step != 1:
            raise ValueError("V5oReviewBatch slices must use a step of 1.")
        return self.slice(start, max(start, stop))
