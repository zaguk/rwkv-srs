# V5o-a integration guide

> **Deprecated.** [V2o](V2O_DOWNSTREAM_INTEGRATION.md) supersedes V5o-a. V5o-a
> remains available and unchanged in 0.1.2 and will be removed in a future
> release. New integrations should use V2o.

V5o-a is available alongside V1 as an experimental model with a reported marginal
LogLoss improvement over V1 (less than 1% relative reduction).
It uses the 275-input V5o v3 architecture and supports CPU Oracle/Fast and GPU
execution. Accuracy and performance depend on the model, history, precision,
and hardware; evaluate these choices for your application.

## Model selection and distribution

In the source repository:

```python
from rwkv_srs import RWKV_SRS, V5oReviewBatch

runtime = RWKV_SRS(model="rwkv-p-v5o", seed=12345, cpu_mode="fast")
assert runtime.model_version == "v5o"
```

The source model is
`tests/fixtures/models/rwkv-p-v5o/model/v5o-a.safetensors`.
Its SHA-256 is
`cbd926611b31642e4041421b8cc3b8d800f0bcf5c28db39d4a852f0488d35a9d`.
The `rwkv-p-v5o` model ID selects V5o-a. Its runtime uses the retained-history
input and rebuild contract described below.
The generic wheel and sdist contain **no trained weights**. Pass an explicit
Safetensors path, or let a model-owning application package this file as
`rwkv_srs/pretrained/rwkv-p-v5o.safetensors`; the same named constructor then
works for its users. `inspect_model_artifact()` reports version/schema/hash
and capabilities without constructing a runtime. V1 checkpoints cannot
be used as V5o state.

## Input and output contract

Use an independent runtime per user. IDs are opaque integers, not timestamps.
Filter source history to the current card inventory **before replay**. Keep
retained reviews in `(review_finish_ms, source_ordinal)` order. Scoring masks
do not remove reviews from state-building history. Inventory/deletion changes
require a full retained-history rebuild, supported by the explicit operation
below; pruning only per-card tensors would leave shared state contaminated.

An answer contains these exact integer fields:

- `review_id`, `card_id`, `review_start_ms`, `review_finish_ms`, `duration_ms`,
  `source_ordinal`, `rating` (1–4), and `rollover_phase_ms`.
- `is_original_first_review` is a Boolean identifying genuine initial learning,
  not merely the first retained row. A mature card's retained-history anchor
  must set it to `False`.
- `note_id`, `deck_id`, `preset_id`, and `card_creation_ms` are optional integers;
  omit them or use `None` when unknown. Do not derive creation from the opaque ID.

Times and durations are integer milliseconds, not floating-point seconds.
The rollover phase is a stable UTC phase in `[0, 86_400_000)`, shared throughout
the runtime. The scheduler's learning/review/relearning state is not an input.

A query contains only `card_id`, `target_timestamp_ms`, and
`rollover_phase_ms`; hierarchy and history come from committed runtime state.
The V5o protected query clock and split query/answer features are derived
internally. Do not recreate them in a caller or substitute V1 elapsed fields.
An unseen card cannot be queried before its first retained answer.

`process()`/`undoable_process()` return a probability when a pre-answer query
exists, otherwise `None` for an initial learning/retained-anchor answer.
`process_many()` returns the corresponding list of floats or `None` values.
Queries return an immediate Pass probability. V5o has no curves or hypothetical
rating outputs; curve requests fail explicitly. `build_state_only()` suppresses
Python results but still performs eligible immediate predictions internally:
V5o's compact innovation state needs the prediction error when an answer commits.
Specifically, `passed - probability` updates both card and user compact memory,
so changing immediate processing precision can affect later predictions. Ordinary
`predict()` / `predict_many()` and Live ranking results are observational: they
do not supply that residual. Answer processing computes its own causal probability,
independently of any cached ranking probability.
For the same answer history, this residual feedback affects compact memory,
not the main RWKV tensors advanced from answer features.

`V5oReviewBatch(rows, kind="answer" | "query")` accepts mappings;
`from_columns()` and `from_buffer()` avoid repeated mapping parsing. The buffer
is versioned and independent of V1. `predict_many_f32()` supports Fast/GPU
compact FP32 output, not Oracle. Choose explicit batch `mode="oracle"`,
`"fast"`, or `"gpu"`; scalar operations use the constructor's CPU mode.

## Current catalog changes and full rebuild (native API 71+)

After deletions or changes to note/deck/preset/creation metadata, close the Live
Session and supply the **complete** current catalog and complete source history:

```python
retained_count = runtime.rebuild_retained_history(
    ordered_source_reviews,
    cards=current_cards,
    rollover_phase_ms=stable_utc_phase_ms,
    mode="fast",  # also "oracle" or "gpu"
    num_threads=8,
)
```

Catalog rows contain `card_id` and optional `note_id`, `deck_id`, `preset_id`,
`card_creation_ms`. Missing metadata is not deletion; absence from this catalog
is deletion. Include unreviewed cards too. Their metadata persists but does not
activate sibling features or consume identity draws before their first answer.
Duplicate cards or ambiguous same-note creation identities are rejected.

For mapping input, membership is checked before parsing any other answer field;
deleted rows need only an exact integer card ID. Current catalog metadata and
the explicit phase override historical row copies, which may be absent. The
surviving answer fields retain normal validation and must already be in
`(review_finish_ms, source_ordinal)` order. Times are not compressed and genuine
first-learning flags are not inferred from filtering. An existing
`V5oReviewBatch(kind="answer")` is also accepted; its rows have already passed
the normal batch-construction checks.

This is a deliberate new replay, not an incremental reparenting operation.
Identity allocation restarts causally from the **persisted runtime seed**, as
in a fresh reconstruction of that retained history. Ordinary appends still
preserve existing assignments. Success replaces all feature/neural/compact
state and history metadata, clears old undo frames, and removes selective
checkpoint scope/backing dependencies. Reopen Live afterwards. The rebuild
itself is not undoable; subsequent answers and undo work normally.

The replacement is published atomically after all execution chunks succeed.
An error or cancellation before publication leaves the old logical state,
history, checkpoint scope and undo usable; no partial rebuilt prefix is
published. GPU cache residency may change. GPU failure while executing the
private replacement is recoverable on CPU with zero committed rows; loss of
the *old* authoritative device state during its initial synchronization is
still reported as nonrecoverable. There is no automatic retry: pass a reusable
input or recreate consumed iterators before retrying explicitly.

Atomic replacement temporarily retains old and new state plus a native vector
of parsed retained rows. `batch_size` bounds execution chunks, not total RAM.
Old GPU state is synchronized and its cache released before GPU reconstruction
to avoid two full resident arenas. Empty retained history is valid and still
persists the supplied catalog and explicit phase. The method is V5o-only.

## Live, undo, checkpoints, and GPU recovery

Live Session candidates use static `{"card_id": ...}` seed rows and the common
target supplied through `initial_target_timestamp_ms` and
`initial_rollover_phase_ms`. `refresh()` accepts the corresponding exact target
and phase. `process_answer()` accepts the answer fields above and computes its
own causal probability; a cached ranking timestamp need not match question start.
Use the session's undo method while it owns the runtime. Query/refresh does not
commit answer state. Answer publication and undo include compact innovation,
feature history, recurrent state, and history-fingerprint metadata together.

Ordinary `predict()`, `predict_many()`, and `predict_many_f32()` queries may read
the committed runtime while a Live Session is active. This supports fresh,
one-card displays without changing candidate rankings, session generation, or
answer undo. CPU queries also work while the session uses GPU prediction.
Queries still reject unfinished session construction and unpublished answer
mutations; answers and undo must continue through the owning session.

Full and selective binary checkpoint save/reload and continuation are supported
with native API 70, including the selected model identity. Pass `cards=` rows
containing `card_id`, `note_id`, `deck_id`, and `preset_id` to load only selected
recurrent state; use `None` for missing hierarchy identities. Prediction rows
and Live seeds still use the ordinary V5o identity-only contract above.

If the saved model locator is unavailable, restore with
`RWKV_SRS(checkpoint=path, checkpoint_model="/new/path/v5o-a.safetensors")`.
The override is an explicit path to the exact same model artifact: its recorded
SHA-256 and complete identity must match before state is restored. It cannot
switch a checkpoint to different weights. Later saves record the replacement's
absolute path; without an override, saved lookup is unchanged. FP16 checkpoints
still require `state_precision="fp16"`.

Selective runtimes retain complete causal summaries, identity/RNG assignments
and compact state, and reject queries/answers outside the loaded scope. Normal
`save_checkpoint()` streams the omitted recurrent tensors from the full backing
file to produce a complete checkpoint, including after processing and undo.
Keep that backing file available and unchanged until the save succeeds. Later
saves use the last successful destination. A standalone partial checkpoint
retains its scope and cannot expand without the omitted state.

Selective loading reduces recurrent-state memory, but still reads and checks
the complete source payload. Backed saving uses bounded tensor scratch and an
extra validation pass; it is not a promise of faster checkpoint I/O.

GPU availability is adapter-dependent. Prediction and processing can request
`fallback_mode="fast"`; mutating fallback is allowed only for a recoverable
zero-row failure. State-only replay has no automatic fallback: inspect the typed
`GpuUnavailableError` prefix/recovery fields before retrying. Do not replay a
committed prefix twice. The release suite tests unavailable-adapter recovery
without requiring GPU hardware; that is not GPU numerical qualification.

V5o GPU prediction defaults to capability-driven FP16 **observational cache and
matrix storage**, with FP32 arithmetic. GPU feature probing/compilation can fall
back to FP32. This reduces prediction-cache memory by about half; neither the
authoritative state nor processing/checkpoint precision changes by default. Ranking
predictions never feed back into answer processing.

From native API 79, `gpu_prediction_math="fp16"` independently opts into
observational half arithmetic for GPU `predict_many()`, `predict_many_f32()` and
Live refresh. Omission remains FP32. Initialization tries optimized half kernels,
compatible half kernels, then FP32; `gpu_profile()` reports
`requested_prediction_math`, `prediction_math`, and
`prediction_math_fallback_reason`. This immutable per-runtime choice is not
checkpoint metadata and must be supplied again on restore. Explicit math choices
override the private math/storage diagnostic selectors. Processing, including
its state-producing immediate probabilities and compact feedback, remains FP32.
FP16 arithmetic can change observational predictions; validate its accuracy and
performance for the intended model, histories, and hardware.

For strict FP32 comparisons set `RWKV_SRS_V5O_GPU_PREDICTION_PRECISION=f32`
before initializing the GPU executor. The default is `auto`; diagnostic values
`f16-state` and `f16-storage` force the corresponding supported formats and fail
if unavailable. This policy is captured at initialization, not reread per call.
`gpu_profile()` reports `prediction_state_precision`,
`prediction_matrix_precision`, and `prediction_arithmetic_precision`.

Prediction-mirror uploads use typed staging by default: already-stored FP16
tensors are copied without an FP32 round trip, while FP32 tensors use the
central nearest/even conversion. Initial uploads and answer/undo/membership
patches use the same loader, independently of prediction arithmetic. This is
byte-equivalent to the previous loader and does not change canonical state or
checkpoints. `gpu_profile()["direct_state_packing"]` reports the route;
`RWKV_SRS_V5O_GPU_DIRECT_STATE_PACK=0` retains the legacy diagnostic control.

Separately, `RWKV_SRS(..., state_precision="fp16")` opts into FP16 **canonical
card/note recurrent storage**, on CPU and resident processing GPU arenas. The
default is `"fp32"`; deck/preset/collection tensors, compact innovation memory,
and retained-history summaries are unchanged. FP32 arithmetic consumes widened
state, then each committed answer rounds its card/note successors. This can
change later predictions and compact residuals, so qualify the lossy option on
your own model and history.
Prediction calls remain observational. Both owner precisions retain the existing
`auto` GPU prediction mirror/matrix policy and default FP32 arithmetic. GPU processing
packs/unpacks FP16 without requiring shader F16.

Fast CPU observational prediction borrows contiguous FP16 recurrent tensors and
widens one 32-value row at a time, avoiding full-tensor FP32 temporary allocations.
An algebraic contraction reduces the readout work, still using FP32 arithmetic,
with small changes in rounding. Scalar, batch, compact and Live prediction
surfaces share this path; non-contiguous tensors retain the prior fallback.
`RWKV_SRS_V5O_CPU_DIRECT_HALF_STATE=0` selects the legacy loader and arithmetic;
`RWKV_SRS_V5O_CPU_HALF_ALGEBRAIC=0` preserves direct loading but restores the exact
original FP32 calculation order. Processing and its pre-answer feedback
predictions cannot select either optimization.

Retained-history rebuild, Live Session, undo and checkpoint loading respect
the owner's storage choice. FP16 checkpoints store card/note tensors as FP16
(container v6), while other state retains its original representation. Supply
`state_precision="fp16"` when reloading; FP16 → FP32 loading is rejected,
including the default. An existing FP32 checkpoint (v4) can be loaded as FP16
and re-saved to convert it, including selective merge-saves. All storage
conversion uses the central nearest/even rounding policy. See the README's
optional-storage section for diagnostics and memory accounting.

Native API 80 merges selectively loaded checkpoints in one backing-file pass,
using an internally owned temporary and atomic publication after checksum,
omitted-state and history validation. Saving back to the same checkpoint path
is supported. This does not change the uncompressed v4/v6 formats or add an
fsync/power-loss durability guarantee.

On AMD adapters, dispatches of at least 2,048 queries can share projection weight loads between
two queries, including odd-sized shards. This benefits ordinary/compact batch
prediction and Live refresh without changing processing arithmetic. Smaller
calls, other vendors, and adapters that cannot compile the optional paired
shader retain the single-row path. `gpu_profile()` exposes
`fused_shared_prediction_available` and `last_fused_shared_prediction` so callers
can distinguish compiled capability from the last dispatch's actual selection.
