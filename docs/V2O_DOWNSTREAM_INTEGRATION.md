# V2o integration guide

V2o (`v2-xabdfhijklmn-w1-9000` and `-w1-9000e15`, native API 81+) is V1's four-rating recurrent
network (no curve heads) with 166 inputs that it derives itself from raw Anki
data. The caller supplies raw revlog rows and the collection's cards and decks;
the runtime does every conversion: day boundaries, elapsed times, learning
restarts, cram rows, deleted-card reconstruction, sibling and batch flags, and
the identity and calendar encodings.

V2o supersedes V5o, which releases after 0.1.2 no longer support. This model is
unrelated to an earlier, retired "V2o". [V3o](V3O_DOWNSTREAM_INTEGRATION.md)
takes the same inputs through the same methods; what this guide says about them
holds for V3o too, except where its own guide says otherwise.

## Model selection and distribution

V2o's model set has two weight sets of one training run. They share the input
contract, architecture and code paths; only the weights differ.

| Model ID | Weights | Training |
| --- | --- | --- |
| `rwkv-p-v2o` | `v2o-w1-9000.safetensors` | 10 base epochs (`v2-xabdfhijklmn-w1-9000`) |
| `rwkv-p-v2o-e15` | `v2o-w1-9000e15.safetensors` | the same run continued to 15 base epochs (`v2-xabdfhijklmn-w1-9000e15`); its bundle reports about 0.04% lower LogLoss (relative) on held-out users 9001–10000 |

```python
from rwkv_srs import RWKV_SRS

runtime = RWKV_SRS(model="rwkv-p-v2o")          # source checkout or packaged
runtime = RWKV_SRS(model="rwkv-p-v2o-e15")      # the 15-epoch weights
runtime = RWKV_SRS(model="/path/v2o-w1-9000.safetensors")
runtime.model_version  # "v2o"
```

The repository keeps each weight set under `tests/fixtures/models/<model ID>/`
(with `CONTRACT.json`, a tensor manifest and provenance). Generic wheels bundle
no weights; a downstream package may copy them to
`rwkv_srs/pretrained/<model ID>.safetensors` for named lookup.

Recurrent state belongs to the weights that built it: a checkpoint saved with
one weight set is rejected by the other. Switching weight sets means
rebuilding the collection with `rebuild_collection`.

## Input contract

**Revlog rows** (`V2oReviewBatch(rows, kind="revlog")`, or mappings): `id`
(revlog.id, the answer's finish time in ms), `cid`, `ease` (0–4), `time`
(answer duration in ms), `type` (revlog.type) and `factor`. Pass every row as
it is: ease-0 rows (resets, rescheduling), revlog types 4/5 and cram rows
(filtered type 3 with factor 0) are classified natively. Rows are ordered by
`id`; input order breaks ties. `rebuild_collection` sorts its rows. The
processing calls and Live answers do not: a row whose `id` is below the last
processed row's raises `ValueError` ("... is older than the last processed
row ...") and changes nothing. Call `rebuild_collection` with the complete
history then, for example when reviews from another device sync in late.

`V2oReviewBatch.from_columns(kind=..., columns={...})` and
`V2oReviewBatch.from_buffer(buffer, kind=...)` build the same batch without a
mapping per row. A buffer holds the fields in the order above as little-endian
int64 values, row after row: a NumPy int64 array, a structured array with these
field names, or plain bytes. A buffer of another number type raises `TypeError`.

Two kinds of unusual rows need no filtering by the caller:

- A rated row whose `id` or `cid` is zero or negative is ignored, as an ease-0
  row is. Both values are creation times in milliseconds, so Anki cannot have
  written such a row. It still counts as a consumed row in the history
  fingerprint.
- `type` matters only as 0 (learning) and as 3 with factor 0 (cram). A rated
  row with any other value, including one Anki does not write today, is an
  ordinary review. The model does not read the type.

**Catalog**: cards (`card_id`, `note_id`, home `deck_id` — `odid` when non-zero,
else `did`) and decks (`deck_id`, `preset_id`, optional `parent_id`). Cards with
revlog rows but no cards row are deleted cards.

**Day boundary**: `rollover_phase_ms`, the collection's day-rollover phase in
[0, 86 400 000) (the next day start modulo a day).

**Queries**: `card_id` plus `target_timestamp_ms` (the question's start time).

**Output**: the immediate probability of a pass (rating ≥ 2),
`clamp(1 − P(Again), 1e-5, 1 − 1e-5)` in float32. Rows that are not model
reviews (first reviews, ease-0, cram, dropped rows) return `None`. Curve and
hypothetical-rating requests fail with capability errors.

## Lifecycle

1. **Populate once** with `rebuild_collection(revlog, cards=..., decks=...,
   rollover_phase_ms=...)`: a replay of the complete collection. It reproduces
   the reference model's inputs exactly, and is atomic and not undoable.
2. **Process answers as they happen** with `process`, `process_many`,
   `undoable_process`/`undo_last_process`, or a Live Session.
3. **Apply catalog changes** with `update_catalog(cards=..., decks=...,
   deleted_card_ids=...)`: new cards, moves and preset changes apply to later
   rows; committed state is never rewritten. A deleted card that has reviews
   keeps everything until the next `rebuild_collection`; one with no reviews
   leaves the catalog at once.

Like V1, V2o accepts resets, deletions, deck moves and preset changes as they
happen. A learning restart is an ordinary review of the card: the card keeps
its state and the row gets a prediction. Deleting a card that has reviews
changes no prediction and no later review before a rebuild. The state then
differs from a rebuilt one, and the [history checks](#history-checks) say so.

A card can be moved to a deck, preset or note that has no reviews yet. It
stays predictable, as in V1: `predict`, `predict_many`, `predict_many_f32`
and Live Sessions treat the missing memory as empty until the card's next
review creates it. In a batch such a card is computed on the CPU one row at a
time, in every mode, and gets the value `predict` returns. A selectively
loaded runtime still refuses a move outside its scope (see below).
A card first seen as deleted is reconstructed from the current snapshot and
keeps that assignment. A fresh replay instead drops a restarted card's
earlier reviews, so the two drift apart, as V1 does; an explicit
`rebuild_collection` removes the drift at any time. Appending new reviews and
cards is exact: it equals a whole-history replay of the final snapshot.

Identity encodings are drawn once per entity from the runtime's seed and
persisted in checkpoints; re-scoring with other draws moves pooled LogLoss by
about 0.02% relative.

## History checks

A runtime that accepted a move, a preset change or a deletion is no longer
the one `rebuild_collection` builds from the collection. The history checks
tell a caller when that is so, so that it can offer a rebuild.

```python
runtime.check_history_consistency(revlog, cards=cards, decks=decks)   # bool
runtime.history_mismatch(revlog, cards=cards, decks=decks)            # None, "rows" or "catalog"

from rwkv_srs import check_checkpoint_history_consistency, checkpoint_history_mismatch
check_checkpoint_history_consistency(path, revlog, cards=cards, decks=decks)
checkpoint_history_mismatch(path, revlog, cards=cards, decks=decks)
```

All four take the snapshot as `rebuild_collection` does: the revlog rows and
the cards and decks tables. `cards` and `decks` are required. The checkpoint
functions read only the checkpoint's metadata and load no state. Every one
of them works on a selectively loaded runtime and on its merged save.

- `None` (the check is true): the snapshot matches.
- `"rows"`: the reviews are not the ones the state processed. Only as many
  rows as the state processed are compared, in `id` order however they are
  listed, so reviews added since do not count.
- `"catalog"`: the reviews are the same, but the snapshot places a card with
  committed reviews otherwise than when those reviews were processed.

A card's committed reviews are its rated rows from its first learning row
on. For such a card, `"catalog"` means one of:

- its note, its home deck or that deck's preset is another one: a moved
  card, a deck given another preset, a deck that gained or lost its decks
  row;
- it has no cards row any more, or has one again: a deleted card that has
  reviews keeps everything until a rebuild, and a rebuild reconstructs it;
- its order among its note's cards changed: an earlier card of the note was
  added or removed. That order is one of the card's inputs.

Nothing else in the tables matters: new cards and new decks, cards without
committed reviews (moved, changed or deleted), later cards of a note, and
deck parents all leave the check true.

The check compares the snapshot with what the reviews were processed under,
not with the runtime's current catalog:

- It fails as soon as the snapshot differs, before `update_catalog` is
  called, so a caller can ask its user first.
- It keeps failing after `update_catalog`, and after later reviews, until
  `rebuild_collection`.
- A change that is taken back before any review was processed under it (a
  card moved and moved back) passes again.

What the check does not see:

- **The batch input.** A card created within a second of cards of other
  notes is flagged as created in a batch. If such a neighbour without
  committed reviews is deleted, or one is added, a rebuild can compute
  another flag for the card's committed reviews. This input also depends on
  deleted cards and on the order rows arrived in, so a snapshot cannot be
  compared with it exactly.
- **Cards without a cards row.** Their notes, decks and presets are
  reconstructed, at a rebuild from the whole snapshot and online one card at
  a time. Later catalog changes can change what a rebuild reconstructs.
- **Learning restarts.** Online a restart is an ordinary review; a rebuild
  drops the card's earlier reviews.
- **The day boundary.** The rollover phase is fixed at the rebuild.

## Execution modes and precision

- **Oracle and Fast CPU** follow the constructor's process-wide `cpu_mode`, as
  for V1. `predict_many` chooses Oracle or Fast per call. Fast runs V1's
  executors (module pipeline, state-only builder, batched prediction) and
  stays within 3e-7 of Oracle on the reference users.
- **GPU processing** (`process_many`, `build_state_only` and
  `rebuild_collection` with `mode="gpu"`) runs V1's resident scan executor in
  FP32, within 4.1e-6 of Oracle with FP32 state. As with V1, chunks commit as they complete; a
  later failure reports `committed_rows` and `partial_results` and leaves a
  consistent prefix, and `fallback_mode=` finishes on the CPU.
- **GPU prediction** (`predict_many`, `predict_many_f32`, Live rankings) runs
  V1's resident predictor, which keeps an FP16 mirror of the recurrent state
  and computes in FP32. On the reference users it is within 1.0e-4 of Oracle
  (V1's contract measured up to 1.9e-4). Use Oracle or Fast when tighter
  agreement matters.
- **FP16 GPU prediction arithmetic** is an opt-in, as for V1:
  `RWKV_SRS(..., gpu_prediction_math="fp16")`. It selects V1's half kernels
  for `predict_many`, `predict_many_f32` and Live rankings with `mode="gpu"`.
  - The default, and `"fp32"`, compute in FP32.
  - The choice is fixed per runtime and is not stored in checkpoints: pass it
    again when loading one.
  - `gpu_profile()` reports `requested_prediction_math`, `prediction_math`
    (what ran) and `prediction_math_fallback_reason`. Initialization tries
    the optimized FP16 kernel, a compatible FP16 kernel, then FP32.
  - From 0.1.3 on it is checked while it runs, in `predict_many()` and
    in a Live Session alike. A call with an invalid result, or whose sampled
    rows differ from the CPU's by more than 0.02, is answered with FP32
    arithmetic, which the runtime then keeps;
    `prediction_math` then reads `"fp32"` and the reason is reported. Show
    these two fields in a diagnostic view, so that a user's report says which
    arithmetic ran.
  - It changes only GPU predictions. Answers, undo, CPU and GPU processing
    and checkpoint contents are identical to an FP32-arithmetic runtime's.
  - It is held to V1's threshold: against the FP32-arithmetic GPU values, a
    largest difference below 0.02. On the reference users the largest
    difference is 1.7e-3 and the mean at most 3.0e-4 (FP32 arithmetic is
    within 1.0e-4 of Oracle).
- `state_precision="fp16"` stores card/note state in FP16 as for V1. Each mode
  then rounds the state on its own after every review, so the modes agree less
  closely than with FP32 state: on the reference users Fast is within 5.4e-5 of
  Oracle and GPU processing within 6.2e-5. Checkpoints still reload exactly.

## Checkpoints, Live Sessions and undo

Checkpoints (container versions 7 and 8) hold the complete input state (state
format 3), the history fingerprint (version 2: one SHA-256 chain over the
rows and one over the catalog placement of each committed review) and the
recurrent state. Reloading continues exactly. Development builds before
0.1.2 wrote state formats 1 and 2 with fingerprint version 1, which says
nothing about the catalog. For such a checkpoint the history checks and the
load both raise `ValueError` and ask for `rebuild_collection`. A selective
load
(`RWKV_SRS(checkpoint=path, cards=[{"card_id": ...}, ...])`) keeps the whole
input state and only the selected cards' recurrent entities; work that would
touch other entities is refused, and saving merges back into a complete
checkpoint byte-identical to a full runtime's.

The entities that were not loaded are copied from the source file when the
runtime saves. If the file holds another state by then, for example because
another runtime saved there, `save_checkpoint` raises `ValueError` and writes
nothing: the result would combine two states. Load the checkpoint again and
process the reviews that are later than those it holds.

A load also compares the recurrent state with the reviews in the input state.
If a memory is missing, or belongs to an entity without reviews, the file is
damaged: the load raises `ValueError` and asks for `rebuild_collection`.

Live Sessions take identity-only seeds (`LiveCandidateSeed(row={"card_id":
cid}, ...)`) and exact millisecond targets (`initial_target_timestamp_ms`,
`refresh(target_timestamp_ms=...)`); the runtime supplies its own rollover
phase. Answers (`process_answer`) are raw revlog rows; GPU sessions rank on the
GPU and answer on the CPU. Undo restores the model, history and Live index
together.
