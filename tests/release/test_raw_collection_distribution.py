"""V2o and V3o in a downstream-owned model overlay, never in a generic wheel.

Each weight set in the overlay has its own frozen outputs, from a numpy
reference and its reference bundle's Torch model (tests/release/fixtures/
v2o_frozen_outputs.json for rwkv-p-v2o, v2o_e15_frozen_outputs.json for
rwkv-p-v2o-e15, v3o_frozen_outputs.json for rwkv-p-v3o; no Rust, no real
review data). The installed runtime gets the fixture's identity draws through
its qualification hook and must reproduce every query probability; V3o's
blocks are the runtime's own. The CPU profile is process-wide, so each mode
runs in its own interpreter.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

FIXTURES = Path(__file__).with_name("fixtures")
# Per weight set: its model version, the overlay's environment prefix and frozen reference.
OVERLAYS = {
    "rwkv-p-v2o": (
        "v2o",
        "RWKV_SRS_RELEASE_V2O_",
        FIXTURES / "v2o_frozen_outputs.json",
    ),
    "rwkv-p-v2o-e15": (
        "v2o",
        "RWKV_SRS_RELEASE_V2O_E15_",
        FIXTURES / "v2o_e15_frozen_outputs.json",
    ),
    "rwkv-p-v3o": (
        "v3o",
        "RWKV_SRS_RELEASE_V3O_",
        FIXTURES / "v3o_frozen_outputs.json",
    ),
}


@pytest.fixture(scope="module", params=sorted(OVERLAYS))
def overlay(request):
    version, prefix, reference = OVERLAYS[request.param]
    model_id = os.environ.get(prefix + "MODEL_ID")
    if model_id is None:
        pytest.skip("downstream V2o/V3o model-overlay test is not active")
    assert (
        hashlib.sha256(reference.read_bytes()).hexdigest()
        == os.environ[prefix + "REFERENCE_SHA256"]
    )
    fixture = json.loads(reference.read_text(encoding="utf-8"))
    assert not fixture["provenance"]["rust_used_to_generate_expected_values"]
    assert not fixture["provenance"]["contains_real_review_data"]
    assert fixture["model_sha256"] == os.environ[prefix + "MODEL_SHA256"]
    return model_id, version, reference


WORKER = r"""
import json, sys, tempfile
from pathlib import Path
from rwkv_srs import RWKV_SRS, V2oReviewBatch, LiveCandidateSeed, inspect_model_artifact
from rwkv_srs import _native
from rwkv_srs.backends import _v2o

model_id, version, fixture_path, mode = sys.argv[1:5]
f = json.loads(Path(fixture_path).read_text())
assert inspect_model_artifact(model_id).model_version == version
revlog8 = [v for row in f["revlog"] for v in row]
snap = _native.v2o_qualification_snapshot(
    revlog8, [v for r in f["cards"] for v in r], [v for r in f["decks"] for v in r], f["anchor_ms"])
import array
keys = array.array("q"); keys.frombytes(snap["keys"])
n = snap["rows"]
streams = ["card_id", "note_id", "deck_id", "preset_id"]
identity = {}
for i, stream in enumerate(streams):
    identity[i], pair = {}, {}
    for r in range(n):
        key, tag = keys[r * 4 + i], f["tag_index"][stream][r]
        # native keys and reference tags must be the same partition
        assert pair.setdefault(key, tag) == tag
        identity[i][key] = f["tag_vectors"][stream][tag]
    assert len(set(pair.values())) == len(pair)
revlog = [dict(id=r[0], cid=r[1], ease=r[2], time=r[3], type=r[4], factor=r[7]) for r in f["revlog"]]
cards = [dict(card_id=c[0], note_id=c[1], deck_id=c[2]) for c in f["cards"]]
decks = [dict(deck_id=d[0], preset_id=d[1], parent_id=d[2]) for d in f["decks"]]
cpu = "fast" if mode == "gpu" else mode
rt = RWKV_SRS(model=model_id, cpu_mode=cpu)
_, probs = _v2o.rebuild_collection(
    rt, revlog, cards=cards, decks=decks, rollover_phase_ms=f["rollover_phase_ms"], mode=mode,
    num_threads=None, _return_predictions=True, _qualification=(identity, f["baselines"]))
tolerance = f["oracle_tolerance"] if mode == "oracle" else f["fast_tolerance"]
expected = f["query_probabilities"]
assert len(probs) == len(expected)
worst = max(abs(a - b) for a, b in zip(probs, expected))
assert worst <= tolerance, worst
# lifecycle on the installed package: rebuild a prefix with the runtime's own
# draws, continue, checkpoint, reload, undo and a Live answer
rows = sorted(revlog, key=lambda r: r["id"])
half = len(rows) // 2
a = RWKV_SRS(model=model_id, cpu_mode=cpu, seed=11)
a.rebuild_collection(rows[:half], cards=cards, decks=decks, rollover_phase_ms=f["rollover_phase_ms"])
b = RWKV_SRS(model=model_id, cpu_mode=cpu, seed=11)
b.rebuild_collection(rows[:half], cards=cards, decks=decks, rollover_phase_ms=f["rollover_phase_ms"])
path = Path(tempfile.mkdtemp()) / "state.bin"
a.save_checkpoint(path)
c = RWKV_SRS(checkpoint=path, cpu_mode=cpu)
tail = V2oReviewBatch(rows[half:-3], kind="revlog")
assert b.process_many(tail) == c.process_many(tail)
before = c.processed_review_count
for row in rows[-3:]:
    c.undoable_process(row)
for _ in range(3):
    c.undo_last_process()
assert c.processed_review_count == before
target = rows[-1]["id"] + 86_400_000
known = sorted({r["cid"] for r in rows[:half] if r["type"] == 0 and 1 <= r["ease"] <= 4})
seeds = [LiveCandidateSeed(row={"card_id": cid}, target_retrievability=0.9,
         intraday_target_retrievability=0.9, tie_breaker=k) for k, cid in enumerate(known[:20])]
live = c.predict_many_live_session(seeds, initial_target_timestamp_ms=target, mode=mode)
assert live.snapshot()
live.close()
print(json.dumps({"mode": mode, "worst": worst}))
"""


def _run(overlay: tuple[str, str, Path], mode: str) -> dict:
    model_id, version, fixture = overlay
    done = subprocess.run(
        [sys.executable, "-c", WORKER, model_id, version, str(fixture), mode],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("mode", ["oracle", "fast"])
def test_downstream_packaged_raw_collection_reference_and_lifecycle(overlay, mode):
    _run(overlay, mode)


def test_downstream_packaged_raw_collection_gpu(overlay):
    from rwkv_srs.backends import rust

    if not rust.gpu_available():
        pytest.skip("No supported GPU adapter")
    _run(overlay, "gpu")
