# Public Rust package release checks

The generated public repository contains the Rust/PyO3 runtime, the thin
Python facade, a compact test suite, and the runtime-supported V1, V2o and V3o
Safetensors models. It deliberately omits the internal Torch oracle,
private/reference corpora, `.pth` source checkpoints, experimental benchmarks,
and PGO training machinery. It is a generated distribution mirror of the
canonical private repository and does not operate a public contribution workflow.

The source export includes V2o (`rwkv-p-v2o`, and its 15-epoch weight set
`rwkv-p-v2o-e15`) alongside V1. V2o runs V1's network on 166 inputs that it
derives natively from raw Anki revlog rows and the collection catalog.
See its [integration contract](V2O_DOWNSTREAM_INTEGRATION.md). From 0.1.3 on it
also includes V3o (`rwkv-p-v3o`), which takes V2o's inputs and adds a recurrent
memory per block of cards created together
([integration contract](V3O_DOWNSTREAM_INTEGRATION.md)).
Model weights are excluded from generic wheels and sdists.

Package version **0.1.3** has native API **87**, which adds V3o and removes
V5o. The [release notes](RELEASE_NOTES.md) describe the changes since 0.1.2 and
upgrade requirements. The Python facade and native extension must be installed
together.

Package metadata intentionally contains no project-level license declaration.
Required third-party notices remain separate from that choice.
`THIRD_PARTY_NOTICES.md` inventories the complete locked cross-platform Cargo
graph, while `THIRD_PARTY_LICENSES.txt` retains the exact unique license and
notice texts shipped in dependency source archives. Both files are embedded in
wheel metadata and included in sdists.

The generic wheel and source distribution are model-free. Applications pass an
explicit Safetensors path. Downstream products may deliberately copy one of the
repository models from `tests/fixtures/models/` into
`rwkv_srs/pretrained/`; the artifact validator exercises this overlay and
named-model lookup separately from the generic wheel contract.

Native API 76 adds optional, per-runtime `state_precision="fp16"` storage for
card/note recurrent tensors on CPU and resident processing GPUs. FP32 remains
the default and arithmetic remains FP32. FP16 checkpoints encode card/note
tensors at half size (V1 container v5); existing FP32 formats remain
unchanged and readable. FP32 → FP16 checkpoint conversion is supported, while
FP16 → FP32 is rejected. Select `state_precision="fp16"` explicitly to load
an FP16 checkpoint. CPU/GPU/checkpoint rounding follows one central nearest/even
policy. Installed-artifact tests cover Oracle/Fast/forced-scalar execution, owner
threads, checkpoint/undo/Live lifecycle, selective merge-save and GPU-unavailable
recovery.
FP16 storage and GPU prediction arithmetic are separate public opt-ins;
alternate rounding policies are not supported.

Native API 77 adds compact CPU curve transport. The Python facade still returns
independent mutable `array('f')` curves with the same values; native transport
avoids creating a Python float for each coordinate. Rebuild the extension when
updating the facade. FP16 checkpoint loading also avoids
redundant temporary buffers while retaining finite-value and identity checks.
Checkpoint formats, public method signatures and precision defaults are unchanged.

Native API 78 adds per-runtime `gpu_prediction_math="fp16"` for V1 GPU
predictions and Live refreshes, independent of canonical storage precision.
FP32 remains the default. Initialization selects optimized FP16, compatible
FP16, or FP32 kernels and reports actual math/fallback in `gpu_profile()`.
Rebuild the extension together with the facade.
Native API 81 adds V2o: `rebuild_collection()`, `update_catalog()`, raw revlog
row input, and checkpoint containers v7 (FP32) and v8 (FP16 card/note state).
Both precision opt-ins apply to V2o, which runs V1's GPU kernels. V1 formats
and outputs are unchanged.
Native API 87 is the first released one with V3o. It uses V2o's methods and
rows, and checkpoint containers v9 (FP32) and v10 (FP16 card, note and block
state). It also removes V5o, which native APIs 79 and 80 had extended. V5o's
models and checkpoints (containers v4 and v6) are refused with a message that
says so, and those container numbers stay reserved. Native APIs 82 to 86 were
development builds.
GPU-less release tests cover configuration, checkpoint/CPU invariance, owner
threads and recovery; set `RWKV_SRS_RELEASE_GPU_TEST=1` to additionally test the
installed artifact on actual GPU hardware. See the
[prediction arithmetic contract](#gpu-prediction-math).

<a id="v1-gpu-prediction-math"></a>

## GPU prediction math

Construct a V1, V2o or V3o runtime with `gpu_prediction_math="fp16"` to opt
into full-half GPU prediction arithmetic. Each model uses its retained
input/state preparation optimizations; performance still depends on the model
and workload. V2o runs V1's kernels, and V3o runs kernels generated from them.
Use `gpu_prediction_math="fp32"` to select FP32 explicitly. Omission or `None`
defaults to FP32; the private diagnostic environment selectors remain available
only when the public option is omitted. Explicit choices belong to individual
runtimes and can coexist, including with `runtime_owner_thread=True`.

The choice applies to GPU `predict_many()`, `predict_many_f32()` and Live
Session refreshes. It is independent of `state_precision`, which controls
canonical card/note storage. CPU inference and all processing retain their
existing arithmetic. It is not checkpoint metadata: supply the option again
when restoring.

Initialization tries the optimized FP16 kernels when subgroup features permit,
then compatible FP16 kernels, then FP32. This decision is retained until the
GPU executor is released. Both math modes of every model require FP16 shader
execution for the existing state mirrors. Allocation/execution errors use the
usual GPU exceptions and caller-selected CPU `fallback_mode`.

`initialize_gpu()` and `gpu_profile()` report:

| Field | Meaning |
| --- | --- |
| `requested_prediction_math` | Explicit `"fp16"` / `"fp32"`, or `"default"`. |
| `prediction_math` | Actual `"fp16"` or `"fp32"` computation. |
| `prediction_math_fallback_reason` | Why a less specialized kernel/precision was selected, or `None`. |

FP16 can therefore appear with a fallback reason when compatible kernels
replace the optimized ones. From 0.1.3 on, FP16 arithmetic of every model
is also checked while it runs (normalization statistics in FP32, rejection of
rows with non-finite statistics, and a comparison of sampled rows with the
CPU on a predictor's first, second, fourth, eighth call and so on, with 0.02
allowed). A runtime whose call fails a check answers it with FP32 arithmetic,
keeps FP32 arithmetic from then on, and reports the reason here;
`prediction_self_checks`, `prediction_self_check_rows` and
`last_prediction_self_check_difference` count the comparisons. Among adapters
of one device type, Vulkan and Metal are preferred to Direct3D 12 from the same
release; `WGPU_BACKEND` restricts the choice. Output probabilities remain FP32 values in either
math mode; `predict_many_f32()` names the output transport.

FP16 error and performance depend on the model, workload, and GPU. There is no
universal error bound; validate the opt-in on the intended deployment. FP32
remains the default.

## Build requirements

The native crate declares Rust 1.87 as its MSRV. Public CI checks that version
explicitly while ordinary release jobs use the exact compiler pinned in
`rust-toolchain.toml`.

The native tree vendors one narrowly patched dependency:
`gemm-common` 0.19.0. Four AArch64 FP16 helpers were missing function-level
target-feature annotations, causing portable Linux and Windows ARM64 builds to
fail even though the optional kernels already use runtime feature detection.
The in-tree patch adds only those annotations; it does not enable FP16
globally or raise the ARM64 CPU baseline. Its upstream archive hash, rationale,
and removal condition are recorded beside the vendored MIT-licensed source.

## Local artifact validation

Install the build tools and run the artifact validator:

```bash
python -m pip install "maturin[zig]>=1.9,<2"
python scripts/validate_public_release.py
```

On Linux this builds and validates an `abi3` wheel tagged exactly
`manylinux_2_38`. The validator then:

1. verifies that generated third-party notices match the locked Cargo graph;
2. generates schema-conformant synthetic models if the private Cargo fixtures
   are absent and runs the complete native crate suite;
3. creates a fresh environment outside the checkout;
4. installs the wheel without source-tree imports;
5. runs `tests/release/` against the installed wheel;
6. builds a source distribution;
7. verifies that its release tests, notices, and notice generator are present
   while Torch-only source and model weights are absent;
8. installs that source distribution into a second fresh environment;
9. runs the release suite from the extracted source artifact; and
10. overlays the repository V1, V2o and V3o models into each installed generic
    wheel environment and verifies named lookup, artifact identity and V1
    native inference. For each V2o and V3o weight set it
    verifies frozen probabilities from raw rows in Oracle and Fast (with and
    without SIMD) and on a GPU when one is present, full rebuild, checkpoint
    continuation, undo and a Live session. This
    overlay is also checked against the package rebuilt from the sdist, after
    proving that artifact itself is model-free.

Use `--artifact-kind wheel` on a non-Linux target when only the native wheel
lane is needed. No test requires GPU hardware: GPU recovery is verified through
an intentionally nonexistent adapter and the typed public preflight error.

To retain the exact verified wheel and its release metadata, provide empty,
separate work and output directories:

```bash
python scripts/validate_public_release.py \
  --artifact-kind wheel \
  --expected-target linux-x86_64 \
  --work-dir /tmp/rwkv-srs-release-work \
  --output-dir /tmp/rwkv-srs-release-assets
```

Only the installed-and-tested wheel is copied to `--output-dir`. Its adjacent
`.sha256` and `.provenance.json` files bind the checksum, byte size, package and
wheel tags, source commit, target, pinned build tools, portable Cargo profile,
and tested Python versions. A validation-only sdist remains under
`--work-dir`; it is never copied into the publishable output directory.

## Target-native release CI

Public CI builds one portable `cp39-abi3` wheel on each target and installs the
same wheel under both the minimum supported Python (3.11) and newest supported
Python (3.14):

| Target ID | Hosted runner | Required native behavior |
|---|---|---|
| `linux-x86_64` | `ubuntu-24.04` | exact `manylinux_2_38`, default SIMD, forced scalar |
| `linux-aarch64` | `ubuntu-24.04-arm` | exact `manylinux_2_38`, Pulp/NEON, forced scalar |
| `macos-x86_64` | `macos-15-intel` | x86 default SIMD, forced scalar |
| `macos-aarch64` | `macos-15` | Pulp/NEON, forced scalar |
| `windows-x86_64` | `windows-2022` | x86 default SIMD, forced scalar |
| `windows-aarch64` | `windows-11-arm` | Pulp/NEON, forced scalar |

`windows-11-arm` is configured as a blocking release lane: no Windows ARM64
wheel is published unless that native runner builds, installs, and executes it
successfully.

Literal 32-bit x86/i686 is not supported. Hosted CI proves CPU execution and
typed GPU-unavailable recovery; it does not qualify Vulkan, Metal, or DX12
computation without separate target-native GPU hardware.

Ordinary release CI uses generated synthetic V1 weights. V2o's and V3o's frozen
outputs come from fabricated collections, computed without Rust by an independent
implementation of their input derivation and the reference models. It does not import
an external reference implementation, CUDA, private/full parquets, or full-cohort
result streams. Trained-model checks use explicit repository model overlays.

Fast SIMD reductions may differ in low floating-point bits across AVX2/FMA,
Pulp/NEON, and scalar execution. The frozen public suite currently accepts an
absolute probability tolerance of `5e-5` while requiring exact restoration for
checkpoint/undo state where the API promises it. The package and native
checkpoint format are pre-1.0: callers should pin an exact RWKV-SRS version,
retain checkpoint backups during upgrades, and use only Rust-native `.bin`
runtime checkpoints with this backend. Model inputs are Rust-readable
Safetensors files; Torch `.pth`/`.pt` checkpoints are not supported by the
distributed backend.

Every successful matrix lane uploads only its exact tested wheel and sidecars.
For the tag `v0.1.3`, the release job requires the Python package, Rust
crate, wheel, and tag versions all to equal `0.1.3`; downloads all six job
artifacts; rechecks their ABI, platform, architecture, hashes, sizes, targets,
and common source commit; and writes aggregate `SHA256SUMS` and
`RELEASE_PROVENANCE.json` files. It then creates a GitHub Release whose uploaded
body comes from the reviewed `docs/RELEASE_NOTES.md`, not automatically generated
commit or pull-request summaries. Local validation receipts and machine details
must stay out of public documentation and release notes.
Uploaded project assets contain only wheels and manifests. Standalone `.pyd`, `.so`,
`.dll`, or `.dylib` files and the validation-only sdist are rejected from the
release directory. GitHub may additionally display its automatic source-code
archives; those are platform-generated links, not uploaded package artifacts.

## Manual local builds

The cross-platform local builder exposes the two supported optimization modes
without requiring callers to assemble Maturin or Rust flags themselves:

```bash
python scripts/build_local_artifact.py release --artifact both
python scripts/build_local_artifact.py native --artifact both
```

`release` uses the portable `release-ci` profile and enforces
`manylinux_2_38` through Zig on Linux. `native` uses `release-local` plus
`target-cpu=native`, tags Linux wheels as host-local `linux` wheels, and must
not be redistributed to incompatible CPUs. `--artifact` accepts `wheel`,
`extension`, or `both`; outputs and `build-info.json` are written under
`dist/local/<build>/` unless `--out-dir` is supplied.

## Reproducible public export

Public exports are positive allowlists over an exact clean commit:

```bash
python scripts/public_release_export.py --check-only
python scripts/public_release_export.py --out-dir ../rwkv-srs-public
```

Every tracked path must match exactly one include or exclusion rule in
`release/public_export_policy.json`. The policy also freezes the hash of the
complete tracked path set, so a newly added file fails closed even if a broad
classification might otherwise match it.

The exporter uses `git archive`, preserves executable modes, rejects links and
unsafe destinations, and writes `PUBLIC_EXPORT_PROVENANCE.json` with the source
commit and SHA-256, size, and mode of every source-derived exported file.

Run `scripts/validate_public_release.py` from the generated tree before
publishing or mirroring it. The exporter does not scan for secrets, publish
artifacts, or initialize a remote repository; those remain explicit
release-owner steps. Initial binary distribution uses GitHub Releases only and
ordinary portable `release-ci` builds; public PGO artifacts remain deferred
until a training corpus is available.
