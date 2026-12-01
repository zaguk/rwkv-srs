# RWKV-SRS 0.1.2

Native API **81**.

## Models

- Adds **V2o**: V1's four-rating recurrent network, without curve heads, on 166
  inputs that the runtime derives itself from raw Anki data. The caller passes
  raw revlog rows (`id`, `cid`, `ease`, `time`, `type`, `factor`), the cards
  and decks tables, and the day-rollover phase. The runtime does every
  conversion. See the
  [V2o integration guide](https://github.com/zaguk/rwkv-srs/blob/v0.1.2/docs/V2O_DOWNSTREAM_INTEGRATION.md).
- V2o has two weight sets from one training run, with the same inputs and
  code: `rwkv-p-v2o` (10 base epochs) and `rwkv-p-v2o-e15` (15 base epochs).
  Both are under `tests/fixtures/models/`. Recurrent state belongs to the
  weights that built it, so switching weight sets means rebuilding.
- **V2o supersedes V5o-a. V5o-a is deprecated and will be removed in a future
  release.** It remains available and unchanged in this release, and its
  checkpoints still load. New integrations should use V2o. The
  [V5o-a guide](https://github.com/zaguk/rwkv-srs/blob/v0.1.2/docs/V5O_DOWNSTREAM_INTEGRATION.md)
  still describes its contract.
- V1 is unchanged: the same inputs, outputs and checkpoints as 0.1.1.
- Generic wheels and sdists remain model-free. Applications provide an explicit
  model path or package the repository weights themselves.

## Using V2o

- `rebuild_collection()` replays a complete collection once. After that,
  `process`, `process_many`, `undoable_process` and Live Sessions take answers
  as they happen, and `update_catalog()` applies new cards, deck moves, preset
  changes and deletions.
- As with V1, resets, deletions and moves are accepted as they happen and never
  rewrite committed state. A later `rebuild_collection()` gives the state a
  fresh replay of the current collection would give.
- Rows are processed in revlog `id` order. A row older than the last processed
  one is refused with a request to rebuild, for example when reviews from
  another device sync in late.
- The history checks take the collection's `cards` and `decks` with the
  revlog rows. They fail when the reviews differ, and also when a reviewed
  card was moved, deleted or reordered within its note or its deck's preset
  changed, because the state then differs from a rebuilt one.
  `history_mismatch()` and `checkpoint_history_mismatch()` say which.
- The output is the immediate probability of a pass. V2o has no retrievability
  curves and no hypothetical-rating outputs; requests for them fail with
  capability errors.
- Oracle and Fast CPU and GPU execution are supported, with undo, Live Sessions
  and selective `cards=` checkpoint loading with merged saves.

## Precision and checkpoints

- V2o accepts `state_precision="fp16"` for card/note state and
  `gpu_prediction_math="fp16"` for GPU predictions and Live ranking, with the
  same meaning as for V1. FP32 remains the default for both. The prediction
  option is not stored in checkpoints and must be supplied again when restoring
  one.
- V2o checkpoints use container versions 7 (FP32) and 8 (FP16 card/note
  state). They hold the complete input state and the recurrent state, and
  reloading continues exactly. V1 and V5o-a checkpoint formats are unchanged.
- The facade and extension must be upgraded together.
