# rwkv-srs-cpu Rust Backend

This crate implements the native CPU and optional wgpu backend for the V1, V2o
and V3o models. V2o runs V1's network on inputs that the crate derives from raw
Anki data; V3o takes the same inputs and adds a recurrent memory per block of
cards created together.

Use it through the Python wrapper in `src/rwkv_srs`; this is not a standalone
public Rust API. The public source tree contains the Rust runtime and Python
facade, but not the private repository's frozen Torch reference implementation.

Generic wheels and source distributions contain no trained models. Repository
models may be deliberately packaged by downstream applications.

## Commands

```bash
cargo test --locked --manifest-path rust/rwkv-srs-cpu/Cargo.toml
```

From the repository root, build a portable wheel and extracted Python extension:

```bash
python scripts/build_local_artifact.py release --artifact both
```

To optimize for the local CPU instead (do not distribute this build to
different CPUs):

```bash
python scripts/build_local_artifact.py native --artifact both
```

Validate the installed wheel, rebuilt source distribution, and native suite:

```bash
python scripts/validate_public_release.py
```

The wheel should be tagged `cp39-abi3`. The chosen native limited API minimum
is `abi3-py39`, while the Python facade requires Python 3.11 or newer. See the
[root build instructions](../../README.md#build-and-test) and
[public release guide](../../docs/PUBLIC_RELEASE.md) for prerequisites,
supported targets, and artifact validation.

The generated `target/` directory and copied native extension are build outputs
and should not be committed.
