# RWKV-P V2o model provenance

`model/v2o-w1-9000.safetensors` holds the weights of `v2-xabdfhijklmn-w1-9000`
("(B_hlmn)"). The project owner supplied them on 2026-11-24 in the reference
bundle `rwkv-v2-xabdfhijklmn-w1-9000-reference-20261124` and approved
committing them here (V2o plan, decision D5). This model is unrelated to the
earlier, removed 108-input V2o.

`scripts/convert_v2o_weights.py` converted the bundle's
`model/weights_fp32.npz` (SHA-256 `508e8748…f15f7a`) into the runtime artifact:
- SHA-256 `95d22635a56b54fefabccba418a08040c96ac982b6bc7bbaee1be606c2ac5711`,
  10,142,472 bytes;
- 492 FP32 tensors plus the empty U8 schema marker
  `_v2_xabdfhijklmn_card_summaries_166_v1`: 2,520,580 parameters;
- tensors identical, byte for byte, to both `weights_fp32.npz` and
  `weights_fp32.pt`.

Training identity: the decay-phase checkpoint at step 37,848 (SHA-256
`0bc7f74f…59e1b76f`). It was trained on users 101–9000, with selection on
validation users 1–100 and evaluation on users 9001–10000.

The network is V1's architecture with a 166-input first layer and without
V1's curve heads.

The Safetensors metadata (`canonical_version = v2o`, model format, input
schema, feature hash and training checkpoint) and `CONTRACT.json` pin the
identity. Changing weights requires rebuilding recurrent state; a checkpoint
from other weights is rejected.

No training checkpoint, research code, real-user fixtures, review data,
per-user predictions or private records are copied here. Generic wheels and
sdists never include these weights. A downstream distribution may copy them to
`rwkv_srs/pretrained/rwkv-p-v2o.safetensors` for named lookup.
