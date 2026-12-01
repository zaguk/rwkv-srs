# RWKV-P V2o (15 epochs) model provenance

`model/v2o-w1-9000e15.safetensors` holds the weights of
`v2-xabdfhijklmn-w1-9000e15` ("(B_hlmn15)"): the run behind `rwkv-p-v2o`
(`v2-xabdfhijklmn-w1-9000`, 10 base epochs), continued in the same data stream
to 15 base epochs and then given the same 37,848-update cosine decay. The
project owner supplied them on 2026-11-26 in the reference bundle
`rwkv-v2-xabdfhijklmn-w1-9000e15-reference-20261126` and asked for both weight
sets to be in the V2o model set (V2o plan, decision D27).

Inputs, architecture and inference code are the same as `rwkv-p-v2o`'s: the
bundle's fixture inputs are bit-identical to the first bundle's for all seven
users, and its frozen source differs only in two training-only files.

`scripts/convert_v2o_weights.py --variant w1-9000e15` converted the bundle's
`model/weights_fp32.npz` (SHA-256 `68fa3700…53e9d72b`)
into the runtime artifact:
- SHA-256 `4907f5fb8e012bdc1fd3da9792a9fe796d16531a621c56a6fa284c7b92c75fec`,
  10,142,472 bytes;
- 492 FP32 tensors plus the empty U8 schema marker
  `_v2_xabdfhijklmn_card_summaries_166_v1`: 2,520,580 parameters;
- tensors identical, byte for byte, to both `weights_fp32.npz` and
  `weights_fp32.pt`.

Training identity: the decay-phase checkpoint at step 37,848 (SHA-256
`7de61359…d64c7561`). Base training ran 283,834 updates on users 101–9000
(the first 189,234 are `rwkv-p-v2o`'s run), with selection on validation
users 1–100 (base checkpoint 276,000) and evaluation on users 9001–10000.

The Safetensors metadata (`canonical_version = v2o`, model format, input
schema, feature hash and training checkpoint) and `CONTRACT.json` pin the
identity. The two V2o weight sets have different artifact and checkpoint
identities: recurrent state built with one is rejected by the other.

No training checkpoint, research code, real-user fixtures, review data,
per-user predictions or private records are copied here. Generic wheels and
sdists never include these weights. A downstream distribution may copy them to
`rwkv_srs/pretrained/rwkv-p-v2o-e15.safetensors` for named lookup.
