# RWKV-SRS 0.1.3

Native API **87**.

## Models

- Adds **V3o** (`rwkv-p-v3o`), a new network on V2o's inputs. Beside the card,
  note, deck, preset and collection memories it keeps one for each *creation
  block*: up to 25 cards made in one sitting. The runtime works the blocks out
  from the cards table. See the
  [V3o integration guide](https://github.com/zaguk/rwkv-srs/blob/v0.1.3/docs/V3O_DOWNSTREAM_INTEGRATION.md).
  - It uses V2o's methods, rows and batch type, in the same execution modes and
    with the same precision options.
  - Its reference bundle reports 0.75% lower LogLoss than `rwkv-p-v2o-e15` and
    0.79% lower than `rwkv-p-v2o` on validation users 1–100. These users were
    also used to choose each model's checkpoint, and V3o trained on more users.
  - A call takes about 9% longer than V2o's in the median, and at most 22%
    longer over the operations timed.
- **V5o is removed**, as announced in 0.1.2. Its models and checkpoints are
  refused with a message that says so. `V5oReviewBatch` and
  `rebuild_retained_history()` are gone, and so are the constructor options
  `gpu_prediction_state_limit_bytes` and `allow_gpu_prediction_state_streaming`,
  which had no effect on other models. V2o supersedes V5o.
- V1 and V2o keep their weights, inputs and checkpoint formats. Their
  checkpoints from 0.1.2 load unchanged.
- Generic wheels remain model-free. V3o's weights are in the repository under
  `tests/fixtures/models/rwkv-p-v3o/`.

## Using V3o

- State is never exchanged between models. To switch a collection from V2o, open
  a V3o runtime and call `rebuild_collection()` with the same arguments.
- Pass every card in `cards`, unreviewed ones included: they are part of the
  order in which cards were made.
- The history checks also cover the blocks. Deleting a card, even one that was
  never reviewed, or importing cards with older IDs can therefore give
  `"catalog"` for V3o where V2o's check stays true.
- V3o checkpoints use container versions 9 (FP32) and 10 (FP16 card, note and
  block state).

## Fixed

- **FP16 GPU prediction (V1, V2o).** With `gpu_prediction_math="fp16"`, one
  user's Intel GPU gave most cards the same probability, 79.4%.
  - The likely cause is an overflow in half-precision arithmetic, when a GPU
    driver reorders the calculation. That part is now computed in FP32.
  - FP16 predictions are also compared with the CPU while they run, in
    `predict_many()` and in Live Sessions. If they disagree, the runtime
    answers with FP32 arithmetic from then on, and `gpu_profile()` says why.
  - The fix has not been confirmed on the affected computer yet.
  - Probabilities computed with this option change slightly, by up to 0.0015
    in our measurements. The default, FP32, is unchanged.
- **Live Sessions returned some outdated probabilities (every model).**
  `refresh()`, `current_selection()` and `mixed_selection()` could return a card
  with a probability from before the latest answer. They now predict such a card
  again before returning it.
- **Undo in Live Sessions (every model).** After the retention setting was
  changed and changed back, an undo could leave cards marked as eligible, or as
  not eligible, when they were not.
- **Undo in V2o.** In a collection without a decks table, undoing the first
  review of a card that has no cards row left part of it behind. Later
  predictions could then differ. The same happened when a batch failed after
  such a row.
- **Saving a partly loaded checkpoint (every model).** A runtime opened with
  `cards=` copies the state of all other cards from its source file when it
  saves. If something else had saved to that file in the meantime, the result
  was a silent mix of two states. `save_checkpoint()` now raises a `ValueError`
  and writes nothing. Load the checkpoint again and process the later reviews
  again.
- **Damaged V2o checkpoints.** A file without the memory of a reviewed card,
  note, deck or preset was loaded, and could give wrong predictions without an
  error. Loading it now raises a `ValueError` that asks for a rebuild.
- **`V2oReviewBatch.from_buffer()`** read any buffer as integers, whatever it
  held: a table of floats became reviews with meaningless IDs. Buffers of
  another type now raise a `TypeError`. Empty NumPy arrays, which failed before,
  are accepted.

## Changed

- **Live Session selections.** Because outdated cards are now predicted again:
  - a call to `current_selection()` or `mixed_selection()` can now predict. It
    can then fail as a prediction does, and it advances the generation;
  - after some answers a `refresh()` takes much longer than before, because many
    cards have to be predicted again;
  - results carry `verified_count`, the number of cards predicted this way.
- **GPU choice.** Between adapters of the same kind, Vulkan is now preferred to
  Direct3D 12. `WGPU_BACKEND` still overrides the choice.
- `gpu_device_info()` reports the GPU memory thresholds as `None`: they were
  never applied.

## Upgrading

- The facade and extension must be upgraded together.
- Remove the two constructor options named above: passing one now raises a
  `TypeError`. Rebuild any V5o collection with V2o or V3o.
