# RWKV-P V5o-a model provenance

`model/v5o-a.safetensors` is the sole V5o checkpoint retained in the source
repository and public export. The project owner supplied it on 2026-09-21 and
selected it as the only distributed V5o artifact on 2026-10-11. The original
V5o weights are removed from this tree; prior commits and the separate sealed
port bundle preserve their historical qualification evidence.

The V5o-a runtime artifact has SHA-256
`cbd926611b31642e4041421b8cc3b8d800f0bcf5c28db39d4a852f0488d35a9d`
(10,360,156 bytes). Its source training checkpoint has SHA-256
`aabb4fe938043216034dfd4093ef789d5c70ce1c9215c91f5cfe5e27381e4be9`,
selected at decay step 18,000. Its 502 tensor names, shapes, and dtypes match
the original V5o v3 architecture: 496 FP32 tensors and six byte-valued
compatibility markers, 2,574,881 parameters, and 149 stored / 275 encoded
input features. `CONTRACT.json` pins the selected weights and metadata;
`model/tensor_manifest.json` describes the actual V5o-a tensor bytes.

Per the project owner, V5o-a training included deleted reviews. Selecting
these weights does not change the runtime's retained-history semantics,
features, or inference implementation. `model/model_config.json` is the
inherited architecture/reference description from the original port bundle;
its original training identities are not V5o-a training provenance. Feature
order and aggregate temporal normalization values are inherited unchanged.
The temporal metadata omits the original machine-local dataset path. Its
`statistics_sha256` retains the original reference identity; `CONTRACT.json`
records the hash of the distributed, path-redacted metadata file.
The selected artifact's own Safetensors metadata and the contract record its
actual training identity. Historical population/performance measurements for
the original weights are not numerical qualification of V5o-a.

No training checkpoint, reference Python stack, real-user goldens, review
parquets, per-user predictions, or private review records are copied here.
The aggregate normalization statistics are model metadata, not review data.
The public regression fixture at
`tests/release/fixtures/v5o_frozen_outputs.json` uses eight **fabricated**
answers from a single-card subset of the sealed bundle's synthetic fixture.
Its seven continuation probabilities are regenerated with V5o-a using the
independent sealed CPU reference, not Rust. The generator pins the selected
runtime hash, preserves reference feature preparation, matches causal identity
allocation with a single entity per stream, and independently applies the
documented zero calendar baselines. No probability is invented for the first
answer.

The model and metadata remain excluded from generic wheels and sdists. A
downstream distribution may copy V5o-a to
`rwkv_srs/pretrained/rwkv-p-v5o.safetensors`; the named `rwkv-p-v5o` selection
resolves these weights both in the source checkout and in that overlay.
Runtime/checkpoint identity binds the actual selected training checkpoint and
artifact hash. Changing weights requires rebuilding existing recurrent state,
not reusing a checkpoint from the original model. Schema, tensor-layout,
finite-parameter, and training-identity validation remain unchanged.
