# RWKV-P V3o model provenance

`model/v3o-acd-sym-w1-9900.safetensors` holds the weights of
`v3-acd-sym-w1-9900`: V2o's inputs and layers with the recurrent streams run
in round robin, plus a sixth stream whose entity is a creation block (at most
25 cards made in one sitting). The project owner supplied them on 2026-12-17
in the reference bundle `rwkv-v3-acd-sym-w1-9900-reference-20261215`, to
replace the weights of `v3-acd-w1` that were committed here before (V3o plan,
decisions D3 and D33).

Two things set this model apart from `v3-acd-w1`, and neither shows in the
tensors (same 555 names and shapes):

- **The memory update of every time-mixing layer is the symmetric erase.**
  Per head, with the row's receptance `r`, decay `w`, erase strength `a`, key
  `kd` and value `v`: `c = sqrt(a) * kd`, `S' = S diag(w) - (S c) c^T + v c^T`,
  `out = S' (sqrt(a) * r)`. `v3-acd-w1` used RWKV-7's own update,
  `S' = S diag(w) - (S kd)(a kd)^T + v (a kd)^T`, `out = S' r`. The layer's
  bonus term is unchanged.
- **Training cut the creation blocks over every card of the collection**,
  reviewed or not, which is what the runtime does (V3o plan, decision D1).
  `v3-acd-w1` was trained with blocks cut over the reviewed cards only.

The Safetensors metadata therefore states `memory_update =
symmetric_erase_v1` and `training_block_population =
every_card_of_the_collection`, and the runtime refuses a V3o artifact that
states anything else or nothing: weights of `v3-acd-w1` would otherwise load
and give plausible, wrong probabilities.

`scripts/convert_v3o_weights.py` converted the bundle's
`model/weights_fp32.npz` (SHA-256 `560abb1f…7d17f790`) into the runtime
artifact:
- SHA-256 `e7a1e11cfe7ad21320d9e58832fa2a7a15799ae2a8201e86b29b15d262ffe069`,
  11,210,272 bytes;
- 552 FP32 tensors plus three empty U8 markers (the input schema, the
  round-robin order and the block stream): 2,785,556 parameters;
- tensors identical, byte for byte, to both `weights_fp32.npz` and
  `weights_fp32.pt`.

Running the converter again gives the same tensors, and can give another file
hash: the Safetensors writer does not fix the order of the metadata keys in
the file's header. The hash above is this file's.

Streams in model order (`rwkv_modules.0` to `.5`): card (3 layers), deck (4),
note (2), block (2), preset (3), user (4). The Safetensors metadata records
the order, the depths, the schedule and the block rule's name, and
`CONTRACT.json` records the rule's constants.

Training identity: the decay-phase checkpoint at step 42,050 (SHA-256
`cd2193a6…45f2060d`), trained on users 101–10000 and selected on validation
users 1–100. Every user outside validation was trained on, so there are no
evaluation users.

The Safetensors metadata (`canonical_version = v3o`, model format, input
schema, feature hash and training checkpoint) and `CONTRACT.json` pin the
identity. Recurrent state built with these weights is rejected by every other
model, and theirs by this one; that includes state built with `v3-acd-w1`.

The project owner approved on 2026-12-21 that these weights are published with
the source repository, from release 0.1.3 on (V3o plan, decision D51). This
provenance record does not grant a public license.

No training checkpoint, research code, real-user fixtures, review data,
per-user predictions or private records are copied here. Generic wheels and
sdists never include these weights.
