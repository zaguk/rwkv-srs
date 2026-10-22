# RWKV-SRS 0.1.1

Native API **80**.

## Models and inference

- Adds **V5o-a** alongside V1: an experimental model with a reported marginal
  LogLoss improvement over V1 (less than 1% relative reduction), intended to be
  superseded by a future model. The repository model ID `rwkv-p-v5o` selects
  `tests/fixtures/models/rwkv-p-v5o/model/v5o-a.safetensors`.
  Generic wheels and sdists remain model-free; applications provide an explicit
  model path or package the repository weights themselves.
- V5o supports Oracle/Fast CPU and GPU batches, compact prediction output,
  retained-history rebuilding, checkpoints, undo and Live Sessions. Its integer
  millisecond inputs and immediate Pass probabilities differ from V1's input
  and curve contract. An initial answer without a causal query returns `None`.
  See the [integration guide](https://github.com/zaguk/rwkv-srs/blob/v0.1.1/docs/V5O_DOWNSTREAM_INTEGRATION.md).

## Precision and performance

- Both models accept `state_precision="fp16"` for card/note state in RAM,
  resident processing VRAM, and checkpoints. FP32 remains the default.
  Processing widens stored values for FP32 calculation; deck/preset/collection
  and V5o compact feedback state retain their existing precision. All storage
  conversions share round-to-nearest-even.
- `gpu_prediction_math="fp16"` independently enables half arithmetic for GPU
  predictions and Live ranking. FP32 math remains the default. Initialization
  falls back through supported kernels, and `gpu_profile()` reports the actual
  choice. This option does not change processing or its feedback probabilities
  and must be supplied again when restoring a checkpoint.
- CPU prediction uses bounded FP16 widening and optimized FP32 readouts;
  CPU curves use compact native transport. GPU prediction uses retained state,
  direct typed uploads, and batched projection/preparation optimizations.
  Gains depend on model, batch size and hardware. FP16 state saves memory but
  does not promise faster processing.

## Checkpoints and loading

- FP16 card/note checkpoint payloads are half the FP32 size; metadata and other
  streams do not halve. FP32 checkpoints can be loaded as FP16 and re-saved.
  FP16 checkpoints require explicit `state_precision="fp16"`; conversion back
  to FP32 is rejected.
- `checkpoint_model=` restores a checkpoint after moving its model file,
  requiring the exact recorded artifact identity. It cannot substitute
  different weights or override an identity-free legacy checkpoint.
- Loading and selective merge-saving reduce temporary allocations and repeated
  backing-file reads while retaining validation and atomic publication. V5o
  selective merges use a single backing-file pass. Checkpoints remain
  uncompressed; atomic replacement is not an fsync/power-loss guarantee.
- Model and loaded checkpoint tensors reject NaN/Inf. The facade and extension
  must be upgraded together; replacing weights requires rebuilding model-bound
  recurrent state.
