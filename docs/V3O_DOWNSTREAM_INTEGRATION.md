# V3o integration guide

V3o (`v3-acd-sym-w1-9900`, native API 87+) takes V2o's inputs through V2o's
API. An application that already runs V2o changes the model name, rebuilds the
collection once, and needs nothing else. The network differs in three ways:

- **A sixth recurrent memory, per block of cards made together.** Beside the
  card, note, deck, preset and collection memories, V3o keeps one for each
  *creation block*: up to 25 cards created in one sitting. The runtime works
  the blocks out itself.
- **The streams take turns.** V1 and V2o run all layers of one stream before
  the next stream. V3o runs one layer of each stream in turn.
- **Another memory update** in every recurrent layer, which cannot let a
  memory grow without bound.

This guide covers what is particular to V3o. Everything it does not mention is
as the [V2o integration guide](V2O_DOWNSTREAM_INTEGRATION.md) describes.

## Model selection and distribution

| Model ID | Weights | Training |
| --- | --- | --- |
| `rwkv-p-v3o` | `v3o-acd-sym-w1-9900.safetensors` | users 101–10000 (`v3-acd-sym-w1-9900`) |

```python
from rwkv_srs import RWKV_SRS

runtime = RWKV_SRS(model="rwkv-p-v3o")          # source checkout or packaged
runtime = RWKV_SRS(model="/path/v3o-acd-sym-w1-9900.safetensors")
runtime.model_version  # "v3o"
```

**Accuracy.** On validation users 1–100, V3o's LogLoss is 0.75% lower
(relative) than `rwkv-p-v2o-e15`'s and 0.79% lower than `rwkv-p-v2o`'s, as its
reference bundle reports. These users are not a clean test: each model's
checkpoint was chosen on them. V3o also trained on 1,000 more users than V2o.
No user is left on which to compare the three independently.

**Speed.** V3o does more work per review than V2o. Over the operations and
sizes that were timed, a call takes 9% longer than V2o's in the median and at
most 22% longer.

The repository keeps the weights under `tests/fixtures/models/rwkv-p-v3o/`,
with `CONTRACT.json`, a tensor manifest and provenance. Generic wheels bundle
no weights; a downstream package may copy the file to
`rwkv_srs/pretrained/rwkv-p-v3o.safetensors` for named lookup.

The artifact states its memory update and how training cut the blocks. The
runtime refuses a V3o file that does not state both as this model does.

## Inputs and output

Exactly V2o's, including the batch type: one `V2oReviewBatch` serves either
model.

- `rebuild_collection(revlog, cards=..., decks=..., rollover_phase_ms=...)`
  takes the raw revlog rows, the cards and decks tables and the day-rollover
  phase.
- `process`, `process_many`, `undoable_process`, `build_state_only`,
  `predict`, `predict_many`, `predict_many_f32`, `update_catalog` and Live
  Sessions take V2o's rows and queries.
- The output is the immediate probability of a pass. V3o has no retrievability
  curves and no hypothetical-rating outputs; requests for them fail with
  capability errors.

**Pass every card of the collection in `cards`, unreviewed ones included.**
For V3o an unreviewed card is part of the creation order, so leaving it out can
put reviewed cards into other blocks. For the same reason, pass a new card to
`update_catalog` when it is created, not only once it is reviewed.

## Creation blocks

No caller supplies a block, and none is reported. The rule, for reference:

1. A card's creation time is its ID in milliseconds. If the card's first
   revlog row is earlier than that (as after some imports), it is its note's
   ID, unless that is later than the first row too. Then the time is unknown.
   A deleted card has only its own ID.
2. Cards are ordered by creation time.
3. A sitting ends before a card when the gap to it is too long: over 10
   minutes for a sitting's first gap; after that, over five times the
   sitting's average gap so far, but at least 1 and at most 60 minutes.
4. A sitting is cut into blocks of 25 cards.
5. A card without a known time is alone in its block.

The rule covers every card of the collection, and deleted cards that still
have model reviews. Reviewing a card changes no block, except for a card whose
ID is later than its own first review.

**While the collection changes**, blocks behave as decks and notes do in V2o:

- A new card takes the next place in the creation order. It joins the latest
  block or starts one, as a rebuild would decide.
- A card keeps its block from its first committed review until the next
  `rebuild_collection`. Cards without committed reviews are regrouped freely.
- A deleted card that has reviews keeps its block until a rebuild.

## History checks

The checks and their arguments are V2o's: `check_history_consistency`,
`history_mismatch`, `check_checkpoint_history_consistency` and
`checkpoint_history_mismatch`, with the revlog rows and the `cards` and
`decks` tables. They answer `None`, `"rows"` or `"catalog"`.

**V3o has one more reason to answer `"catalog"`: a rebuild would group the
reviewed cards into other blocks.** This follows a change out of creation
order that moves a cut between blocks:

- a card is deleted, **also one that was never reviewed**;
- cards with older IDs arrive, by an import or a restored backup;
- a card without a cards row gets its first review;
- a card whose ID is later than its first review gets that review.

How far a change reaches depends on the sitting. In one of up to 25 cards, a
deletion normally changes no block. In a longer one, such as a deck imported in
one go, every later cut of the sitting moves by a card. The check stays true
when the reviewed cards are still grouped as before. Creating cards and
reviewing them in the ordinary way never makes it false. As with V2o, the check
already fails before `update_catalog` is called and keeps failing until a
rebuild. The state remains usable meanwhile: predictions and further reviews
work as before.

What V2o's check does not see, V3o's does not see either. One of those points
in full, because it follows a deletion or an import:

- **The batch input.** A reviewed card is flagged as made in a batch when
  cards of at least two notes were created without a gap of more than one
  second between them. If the only other note's card was never reviewed and is
  deleted, a rebuild clears the flag; if such a card is imported, a rebuild
  sets it. The check stays true unless a block changed as well. In a
  constructed collection the predictions of the affected cards differed from a
  rebuild's by 0.024 on average and by 0.074 at most. A batch that still has
  cards of two notes afterwards is not affected.

An application that wants to be sure after large deletions or imports can
rebuild without asking the check.

## Execution modes and precision

All of V2o's modes and options apply: Oracle, Fast and GPU, with
`state_precision="fp16"` and `gpu_prediction_math="fp16"` as opt-ins. The
largest differences found on the 15 reference users, with FP32 state unless
the row says otherwise:

| Compared | Largest difference |
| --- | --- |
| Oracle with the reference implementation | 1.9e-6 |
| Fast with Oracle (also without SIMD) | 5.4e-7 |
| GPU processing with Oracle | 1.1e-5 |
| GPU prediction with Oracle, `predict_many` | 1.9e-4 |
| GPU prediction with Oracle, Live rankings | 9.8e-4 on one user, 4.7e-4 on the others |
| `state_precision="fp16"` with FP32 state | 3.1e-4 |
| Fast with Oracle, both with `state_precision="fp16"` | 7.4e-5 |
| GPU processing with Oracle, both with `state_precision="fp16"` | 1.3e-4 |
| FP16 GPU arithmetic with FP32 GPU arithmetic | 2.6e-3 on one user, 1.7e-3 on the others (mean at most 2.9e-4) |

GPU prediction reads an FP16 copy of the recurrent state, as in V1 and V2o. A
few of V3o's predictions react more to that rounding than V2o's do. Use Oracle
or Fast when tighter agreement matters. FP16 GPU arithmetic is checked while it
runs, in `predict_many` and in Live Sessions, and falls back to FP32; see the
V2o guide for the fields that report it.

`state_precision="fp16"` applies to block memories as well as card and note
memories. Deck, preset and collection memories stay FP32.

## Checkpoints

- V3o checkpoints use container versions 9 (FP32) and 10 (FP16 card, note and
  block state). They hold V2o's input state, the table of blocks and all six
  memories, and reloading continues exactly.
- **State belongs to the weights that built it.** V3o refuses V2o's and V1's
  checkpoints and they refuse V3o's, although V2o and V3o take the same
  inputs. To switch a collection to V3o, call `rebuild_collection` on a V3o
  runtime.
- A selective load (`cards=[...]`) also loads the blocks of the selected
  cards. A card outside the selection is refused even when its block is
  loaded. Saving merges back into the complete checkpoint. If that file holds
  another state by then, the save is refused (see the
  [V2o guide](V2O_DOWNSTREAM_INTEGRATION.md#checkpoints-live-sessions-and-undo)).
- A checkpoint is somewhat larger than V2o's: each block adds a memory of the
  size of a note's (34,816 bytes in FP32). `expected_checkpoint_size` takes the
  same four counts as for V2o and adds the runtime's own blocks, so before the
  first rebuild it leaves them out.

## Moving from V2o

1. Upgrade the Python facade and the native extension together (native API 87).
2. Open the runtime with `model="rwkv-p-v3o"` and call `rebuild_collection`
   with the arguments used for V2o, with unreviewed cards in `cards`.
3. Keep V3o checkpoints under a path of their own, so that a user can switch
   back without a rebuild.
4. Offer a rebuild when a history check fails, as for V2o. Expect that to
   happen more often after deletions and imports, above all in large decks that
   were imported in one go.
