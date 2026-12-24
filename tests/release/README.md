# Public release contract tests

This directory is the self-contained acceptance suite for an installed
Rust-only RWKV-SRS artifact. It deliberately depends only on Python's standard
library, `pytest`, and the installed `rwkv_srs` package. It does not import
Torch, pandas, PyArrow, internal test helpers, trained weights, or private
datasets.

`model_fixture.py` generates a small deterministic Safetensors model from the
native tensor schema. The values are name-derived repeating patterns; they are
not learned parameters and do not reproduce any external model. The generated
model hash and numerical results are frozen so that schema or execution
changes require an explicit fixture update.

`test_state_precision.py` runs isolated V1 precision lifecycle probes with
synthetic weights: FP32 defaults, strict option validation, FP16 payload sizes,
Oracle/Fast and forced-scalar execution, owner threads, scalar/batch/state-only
processing, observational prediction, checkpoint roundtrip, exact undo/Live undo,
half-sized checkpoint card/note payloads, one-way FP32 → FP16 conversion,
native/facade FP16 → FP32 rejection, repeated selective conversion/merge-save,
and unavailable-GPU recovery. It requires no GPU hardware. Native/hardware tests
separately check IEEE half-conversion boundaries and longer GPU replay.

The runtime contract also tests `checkpoint_model=` relocation using synthetic
V1 weights: changed working directories, missing named-model installations,
exact payload/prediction preservation, strict identity rejection, owner-thread
loading, FP16 and selective merge/conversion. These cases remain runnable in
the model-free installed artifact suite.

`test_runtime_contract.py` also compares V1's optional CPU performance paths
together against their disabled controls and default configuration.
Isolated Oracle/Fast, FP32/FP16 and SIMD/forced-scalar probes require exact
scalar/list/compact predictions, mature and fallback rows, sequential and
parallel batches, curved processing, state-only building, complete checkpoint
and history metadata, undo, and Live answer/refresh restoration. These are
same-executor equivalence checks, not relaxed cross-model accuracy tests, and
require no optional packages or GPU hardware.

The runtime contract also injects NaN and both infinities into fabricated model
parameters and checkpoint tensors. Rejection must preserve the existing state,
predictions, and undo frame for both FP32 and FP16 card/note storage.

Run the suite from a source checkout with an installed native extension:

```bash
RWKV_SRS_BACKEND=rust python -m pytest -q tests/release
```

`scripts/validate_public_release.py` builds artifacts, creates environments
outside the checkout, installs the wheel and rebuilt source distribution, and
runs this same suite against each installed package.

Release CI passes both Python 3.11 and 3.14 to the validator. It builds one
`cp39-abi3` wheel per OS/architecture and installs those exact same wheel bytes
under both interpreters; it does not rebuild once per Python version.

The normal artifact suite skips the model-overlay tests in
`test_model_distribution.py` / `test_raw_collection_distribution.py` and proves that
generic artifacts are model-free.
The validator deliberately copies one V1 repository model, both V2o weight sets
and V3o's weights into the installed package's `rwkv_srs/pretrained/` directory.
Separate subprocesses prove V1 named lookup/prediction and V2o's and V3o's frozen
probabilities (`fixtures/v2o_frozen_outputs.json`,
`fixtures/v2o_e15_frozen_outputs.json`, `fixtures/v3o_frozen_outputs.json`),
default and forced-scalar, without weakening the generic wheel-member contract.
The same overlays are tested after rebuilding and installing the model-free
sdist; the trained weights come from the source repository, not that artifact.

Installed-artifact tests also require `THIRD_PARTY_NOTICES.md` and
`THIRD_PARTY_LICENSES.txt` under standardized distribution metadata and reject
any project-level `License` or `License-Expression`. The source distribution
retains those files, their deterministic generator, and the pinned Rust
toolchain declaration.

The default-SIMD values use a small absolute tolerance because AVX2/FMA, Pulp,
NEON, and scalar reductions need not be bit-identical. Checkpoint and undo
state restoration checks remain exact where the public contract requires it.
