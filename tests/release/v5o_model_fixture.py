"""Redistributable V5o-shaped model, generated without trained parameters."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct

from tests.release.model_fixture import (
    expected_tensor_specs,
    _tensor_pattern,
    _write_pattern,
    _write,
)


def write_synthetic_v5o_model(path: Path) -> str:
    specs = {
        name: shape
        for name, shape in expected_tensor_specs().items()
        if name.startswith(
            ("features2card.", "rwkv_modules.", "prehead_norm.", "head_p.")
        )
    }
    specs["features2card.0.weight"] = (512, 275)
    specs["pass_linear.weight"] = (1, 512)
    specs["pass_linear.bias"] = (1,)
    for scope in ("card", "user"):
        for kind in ("decay_logit", "read"):
            specs[f"compact_prediction_innovation_{scope}_{kind}"] = (8,)
    markers = (
        "_committed_history_summaries_v4",
        "_compact_prediction_innovation_architecture_v1",
        "_interleaved_architecture_v1",
        "_presentation_day_context_v1",
        "_v5o_retained_card_sibling_scope_inputs_v3",
        "_v5o_shared_query_clock_split_inputs_v2",
    )
    for name in markers:
        specs[name] = (0,)
    specs = dict(sorted(specs.items()))
    assert len(specs) == 502
    assert sum(math.prod(shape) for shape in specs.values()) == 2_574_881
    header = {
        "__metadata__": {
            "canonical_version": "v5o",
            "model_format": "srs_rwkv_binary_immediate_direct_v5o_v3",
            "model_input_schema": "v5o_retained_shared_clock_summaries_275_v3",
            "checkpoint_sha256": "259612c15a8193995b1ac58a0d2256ade813c091f70a3818fd1d7ae6764e1af7",
            "selected_decay_update": "8000",
            "fixture": "rwkv-srs-public-synthetic-v5o",
            "origin": "generated repeating patterns; no trained parameters",
        }
    }
    cursor = 0
    for name, shape in specs.items():
        size = math.prod(shape) * (1 if name in markers else 4)
        header[name] = {
            "dtype": "U8" if name in markers else "F32",
            "shape": list(shape),
            "data_offsets": [cursor, cursor + size],
        }
        cursor += size
    encoded = json.dumps(header, ensure_ascii=True, separators=(",", ":")).encode(
        "utf-8"
    )
    encoded += b" " * (-len(encoded) % 8)
    digest = hashlib.sha256()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as output:
        _write(output, digest, struct.pack("<Q", len(encoded)))
        _write(output, digest, encoded)
        for name, shape in specs.items():
            if name not in markers:
                _write_pattern(output, digest, _tensor_pattern(name), math.prod(shape))
    return digest.hexdigest()
