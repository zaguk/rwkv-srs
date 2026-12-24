"""V2o raw-collection input transports: revlog rows, prediction queries and catalog tables.

V2o derives every model input natively from raw Anki data, so its transports carry raw integers only:

* revlog rows (``kind="revlog"``): ``id`` (revlog.id, the finish time in ms), ``cid``, ``ease`` (0-4), ``time``
  (answer duration in ms), ``type`` (revlog.type) and ``factor`` (revlog.factor). Other revlog columns such as
  ``ivl``, ``lastIvl`` and ``usn`` may be present and are ignored. Ease-0 rows (resets, rescheduling) and cram rows
  (filtered type 3 with factor 0) are accepted: the runtime classifies every row itself.
* queries (``kind="query"``): ``card_id`` and ``target_timestamp_ms``.

Values must be signed-64-bit integers (``bool`` is rejected). Batches copy into one immutable little-endian buffer.
"""

from __future__ import annotations

import re
import sys
from array import array
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

V2oRowKind = Literal["revlog", "query"]

REVLOG_FIELDS = ("id", "cid", "ease", "time", "type", "factor")
QUERY_FIELDS = ("card_id", "target_timestamp_ms")
CARD_FIELDS = ("card_id", "note_id", "deck_id")
DECK_FIELDS = ("deck_id", "preset_id")

_I64_MIN, _I64_MAX = -(2**63), 2**63 - 1


def _int(value: Any, name: str) -> int:
    if hasattr(value, "item") and callable(value.item):
        value = value.item()
    if type(value) is bool or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    value = int(value)
    if not _I64_MIN <= value <= _I64_MAX:
        raise ValueError(f"{name} is outside the signed-64-bit range.")
    return value


def _fields(kind: V2oRowKind) -> tuple[str, ...]:
    if kind == "revlog":
        return REVLOG_FIELDS
    if kind == "query":
        return QUERY_FIELDS
    raise ValueError("V2o batch kind must be 'revlog' or 'query'.")


# One int64 value as ``memoryview.format`` spells it: ``l``, ``q`` or ``n`` (the item size says how wide it is), with
# a byte order that is little-endian here.
_INT64 = ("[@=<^]?" if sys.byteorder == "little" else "<") + "[lqn]"
_BYTES = re.compile("[@=<>!]?[Bbc]")


def _int64_rows(buffer: Any, kind: V2oRowKind) -> bytes:
    """The bytes of a buffer of little-endian int64 rows.

    A buffer that describes its items must describe these rows; plain bytes say nothing, so only their length is
    checked. Reading other items as int64 would give valid-looking rows with meaningless IDs and times.
    """
    fields = _fields(kind)
    row_bytes = 8 * len(fields)
    view = memoryview(buffer)
    if not view.c_contiguous:
        raise TypeError(f"V2o {kind} buffers must be C-contiguous.")
    if view.format.startswith("T{"):
        # A structured array: the fields by name, in order, without padding.
        record = "".join(f"{_INT64}:{field}:" for field in fields)
        typed = view.itemsize == row_bytes and re.fullmatch(f"T{{{record}}}", view.format)
    elif view.itemsize == 1:
        typed = _BYTES.fullmatch(view.format)
    else:
        typed = view.itemsize == 8 and re.fullmatch(_INT64, view.format)
    if not typed:
        raise TypeError(
            f"V2o {kind} buffers hold little-endian int64 values ({', '.join(fields)}), "
            f"got items of format {view.format!r} with {view.itemsize} bytes."
        )
    if view.nbytes % row_bytes or (
        view.ndim > 1 and view.nbytes != view.shape[0] * row_bytes
    ):
        raise ValueError(
            f"V2o {kind} buffers hold {len(fields)} little-endian int64 values per row."
        )
    return view.tobytes()


def _pack_rows(
    rows: Iterable[Mapping[str, Any]], fields: tuple[str, ...], what: str
) -> array:
    if isinstance(rows, (list, tuple)):
        # Native fast path; any failure re-packs below for the exact error.
        try:
            from rwkv_srs import _native

            encoded = _native.v2o_pack_int_rows(rows, list(fields))
        except Exception:
            pass
        else:
            packed = array("q")
            packed.frombytes(encoded)
            if array("q", [1]).tobytes() != (1).to_bytes(8, "little"):
                packed.byteswap()
            return packed
    packed = array("q")
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"{what} {index} must be a mapping.")
        for field in fields:
            if field not in row:
                raise ValueError(f"{what} {index} is missing {field!r}.")
            packed.append(_int(row[field], f"{what} {index} {field}"))
    return packed


class V2oReviewBatch:
    """Immutable V2o revlog rows or prediction queries (see the module documentation)."""

    __slots__ = ("_kind", "_data", "_width")

    def __init__(self, rows: Iterable[Mapping[str, Any]], *, kind: V2oRowKind) -> None:
        fields = _fields(kind)
        data = _pack_rows(
            rows, fields, "V2o revlog row" if kind == "revlog" else "V2o query"
        )
        self._init(kind, data)

    def _init(self, kind: V2oRowKind, data: array) -> None:
        object.__setattr__(self, "_kind", kind)
        object.__setattr__(self, "_width", len(_fields(kind)))
        if data.itemsize != 8:
            raise RuntimeError("int64 array storage must use 8-byte items.")
        object.__setattr__(self, "_data", data)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("V2oReviewBatch is immutable.")

    @classmethod
    def from_columns(
        cls, *, kind: V2oRowKind, columns: Mapping[str, Sequence[Any]]
    ) -> V2oReviewBatch:
        """Build from equal-length named sequences (lists or NumPy arrays)."""
        fields = _fields(kind)
        missing = [field for field in fields if field not in columns]
        if missing:
            raise ValueError(f"V2o columns are missing {missing}.")
        lengths = {len(columns[field]) for field in fields}
        if len(lengths) > 1:
            raise ValueError("V2o columns must have equal lengths.")
        count = lengths.pop() if lengths else 0
        data = array("q")
        cols = [columns[field] for field in fields]
        for index in range(count):
            for field, column in zip(fields, cols):
                data.append(_int(column[index], f"V2o {field}[{index}]"))
        batch = cls.__new__(cls)
        batch._init(kind, data)
        return batch

    @classmethod
    def from_buffer(cls, buffer: Any, *, kind: V2oRowKind) -> V2oReviewBatch:
        """Copy a C-contiguous little-endian int64 buffer: 6 values per revlog row or 2 per query.

        ``buffer`` is plain bytes, an int64 array of one or two dimensions, or a structured array with the fields
        of ``kind`` in order. Another item type raises ``TypeError``.
        """
        data = array("q")
        data.frombytes(_int64_rows(buffer, kind))
        if array("q", [1]).tobytes() != (1).to_bytes(8, "little"):
            data.byteswap()
        batch = cls.__new__(cls)
        batch._init(kind, data)
        return batch

    @property
    def kind(self) -> V2oRowKind:
        return self._kind

    def __len__(self) -> int:
        return len(self._data) // self._width

    def slice(self, start: int, stop: int) -> V2oReviewBatch:
        start, stop, _ = slice(start, stop).indices(len(self))
        batch = V2oReviewBatch.__new__(V2oReviewBatch)
        batch._init(self._kind, self._data[start * self._width : stop * self._width])
        return batch

    def to_bytes(self) -> bytes:
        """The little-endian int64 payload passed to the native runtime."""
        if array("q", [1]).tobytes() == (1).to_bytes(8, "little"):
            return self._data.tobytes()
        swapped = array("q", self._data)
        swapped.byteswap()
        return swapped.tobytes()


def pack_cards(cards: Iterable[Mapping[str, Any]]) -> bytes:
    """Catalog cards: ``card_id`` (cards.id), ``note_id`` (cards.nid) and ``deck_id`` (the home deck:
    cards.odid when non-zero, else cards.did)."""
    return _le(_pack_rows(cards, CARD_FIELDS, "V2o card"))


def pack_decks(decks: Iterable[Mapping[str, Any]]) -> bytes:
    """Catalog decks: ``deck_id`` and ``preset_id`` (the deck's options group); ``parent_id`` is optional."""
    packed = array("q")
    for index, row in enumerate(decks):
        if not isinstance(row, Mapping):
            raise TypeError(f"V2o deck {index} must be a mapping.")
        for field in DECK_FIELDS:
            if field not in row:
                raise ValueError(f"V2o deck {index} is missing {field!r}.")
            packed.append(_int(row[field], f"V2o deck {index} {field}"))
        parent = row.get("parent_id")
        packed.append(
            0 if parent is None else _int(parent, f"V2o deck {index} parent_id")
        )
    return _le(packed)


def pack_card_ids(card_ids: Iterable[Any]) -> bytes:
    return _le(array("q", [_int(cid, "deleted card ID") for cid in card_ids]))


def _le(data: array) -> bytes:
    if array("q", [1]).tobytes() != (1).to_bytes(8, "little"):
        data = array("q", data)
        data.byteswap()
    return data.tobytes()
