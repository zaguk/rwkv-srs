from __future__ import annotations

from importlib import metadata
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

EXPECTED_NATIVE_API_VERSION = 81
FIXTURE_DIR = Path(__file__).with_name("fixtures")
SYNTHETIC_MODEL_SHA256 = (
    "06af8329c7193896b212d63f7409587cc85d70e94679f64099196e1ffbec4dfc"
)


def test_release_fixture_provenance_matches_contents() -> None:
    provenance = json.loads(
        (FIXTURE_DIR / "PROVENANCE.json").read_text(encoding="utf-8")
    )
    assert provenance["contains_external_data"] is False
    assert provenance["contains_trained_parameters"] is False
    for relative, record in provenance["files"].items():
        path = FIXTURE_DIR / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]


def test_package_import_is_lazy_and_native_api_matches() -> None:
    code = """
import json
import sys

import rwkv_srs
lazy = "rwkv_srs._native" not in sys.modules
import rwkv_srs._native as native
from rwkv_srs import (
    LiveCandidateSeed,
    ModelArtifactInfo,
    ModelCapabilities,
    RWKV_SRS,
    inspect_model_artifact,
)

print(json.dumps({
    "backend": native.backend_name(),
    "lazy": lazy,
    "native_api_version": native.native_api_version(),
    "runtime_name": RWKV_SRS.__name__,
    "seed_name": LiveCandidateSeed.__name__,
    "model_info_name": ModelArtifactInfo.__name__,
    "model_capabilities_name": ModelCapabilities.__name__,
    "inspect_name": inspect_model_artifact.__name__,
}))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        env=os.environ.copy(),
        text=True,
    )
    value = json.loads(result.stdout)
    assert value == {
        "backend": "rust",
        "lazy": True,
        "native_api_version": EXPECTED_NATIVE_API_VERSION,
        "runtime_name": "RWKV_SRS",
        "seed_name": "LiveCandidateSeed",
        "model_info_name": "ModelArtifactInfo",
        "model_capabilities_name": "ModelCapabilities",
        "inspect_name": "inspect_model_artifact",
    }


def test_v2o_api_is_the_raw_collection_contract() -> None:
    """The original V2o was retired; the current V2o (raw-collection inputs)
    exports its own batch type, and none of the old V2o surface returns."""
    import rwkv_srs
    import rwkv_srs._native as native

    for name in ("V2oReviewBatch", "V2oRowKind"):
        assert name in rwkv_srs.__all__
        assert hasattr(rwkv_srs, name)
    assert importlib.util.find_spec("rwkv_srs.v2o_batch") is not None
    assert not hasattr(native, "NativeV2oReviewBatch")
    for name in (
        "process_v2o_batch",
        "predict_v2o_batch",
        "v2o_cpu_kernel",
        "v2o_processed_review_count",
        "v2o_gpu_profile",
    ):
        assert not hasattr(native.NativeRuntime, name)
    for name in ("v2o_rebuild_collection", "v2o_process_batch", "v2o_predict_batch"):
        assert hasattr(native.NativeRuntime, name)


def test_old_v2o_models_and_checkpoints_are_rejected(
    synthetic_model: Path,
    tmp_path: Path,
) -> None:
    """A V1-shaped artifact labelled V2o lacks the current V2o identity
    metadata, and the old V2o's checkpoint version 3 stays retired."""
    from rwkv_srs import RWKV_SRS, inspect_model_artifact

    raw = synthetic_model.read_bytes()
    header_len = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + header_len])
    header.setdefault("__metadata__", {})["canonical_version"] = "v2o"
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    retired_model = tmp_path / "retired.safetensors"
    retired_model.write_bytes(
        len(encoded).to_bytes(8, "little") + encoded + raw[8 + header_len :]
    )
    with pytest.raises(ValueError, match="missing required metadata key"):
        inspect_model_artifact(retired_model)
    with pytest.raises(ValueError, match="missing required metadata key"):
        RWKV_SRS(model=retired_model)

    # Version 3 belonged exclusively to V2o. Reject it before parsing its body.
    retired_checkpoint = tmp_path / "retired.bin"
    retired_checkpoint.write_bytes(b"RWKVPCPUBINCHK1" + (3).to_bytes(4, "little"))
    with pytest.raises(ValueError, match="version.*3"):
        RWKV_SRS(checkpoint=retired_checkpoint)
    # Native V1 CPU configuration is process-wide. Keep this low-level probe
    # isolated from the suite's public Fast runtimes.
    code = """
import sys
from rwkv_srs import _native
runtime = _native.NativeRuntime(sys.argv[1])
try:
    runtime.restore_checkpoint_bin(sys.argv[2])
except ValueError as error:
    assert "checkpoint version 3" in str(error), error
else:
    raise AssertionError("retired checkpoint unexpectedly accepted")
"""
    subprocess.run(
        [sys.executable, "-c", code, str(synthetic_model), str(retired_checkpoint)],
        check=True,
        capture_output=True,
        text=True,
    )


def test_runtime_has_no_abandoned_external_feature_apis() -> None:
    import inspect

    import rwkv_srs
    import rwkv_srs._native as native
    from rwkv_srs import RWKV_SRS
    from rwkv_srs.backends.rust import RustLivePredictionSession

    for name in (
        "AuxiliaryTable",
        "AuxiliaryQueries",
        "AuxiliarySession",
        "AuxiliaryResult",
        "AuxiliaryProcessResult",
        "DiagnosticCorrection",
    ):
        assert name not in rwkv_srs.__all__
        assert not hasattr(rwkv_srs, name)
    for name in (
        "predict_with_auxiliary",
        "predict_many_with_auxiliary",
        "process_with_auxiliary",
        "process_many_with_auxiliary",
        "predict_query_representations",
        "preview_recurrent_adapter_inputs",
        "query_representation_contract",
        "auxiliary_transport_version",
        "_process_result_publication",
    ):
        assert not hasattr(RWKV_SRS, name)
    for name in (
        "NativeAuxiliaryTable",
        "NativeAuxiliarySession",
        "NativeCorrectionInputs",
        "NativeCorrectionModel",
        "NativeTrainingControl",
        "NativeRecurrentState",
        "NativeFrozenPredictionHead",
        "train_correction",
        "refit_correction",
        "train_lightgbm",
        "train_recurrent",
        "screen_correction_features",
        "rank_correction_feature_relationships",
        "rank_memory_feature_relationships",
        "query_representation_contract",
        "auxiliary_transport_version",
        "recurrent_adapter_probe",
        "recurrent_adapter_fit_file",
    ):
        assert not hasattr(native, name)
    for name in (
        "predict_query_representations",
        "preview_recurrent_adapter_inputs",
        "preview_answer_representations",
        "live_stage_auxiliary",
        "live_auxiliary_candidate",
        "live_auxiliary_last_answer",
        "live_auxiliary_bytes",
    ):
        assert not hasattr(native.NativeRuntime, name)
    for owner, method in (
        (RWKV_SRS, "predict_many_live_session"),
        (RustLivePredictionSession, "process_answer"),
        (native.NativeRuntime, "create_live_prediction_session"),
        (native.NativeRuntime, "live_process_answer"),
    ):
        assert not any(
            name.startswith("auxiliary")
            for name in inspect.signature(getattr(owner, method)).parameters
        )


def test_model_artifact_identity_and_runtime_capabilities(
    synthetic_model: Path,
) -> None:
    from rwkv_srs import ModelCapabilities, RWKV_SRS, inspect_model_artifact

    info = inspect_model_artifact(synthetic_model)
    assert info.model_version == "v1"
    assert info.model_format == "srs_rwkv_curve_and_rating_v1"
    assert info.model_input_schema == "v1_scheduler_context_92_v1"
    assert info.feature_state_schema == "v1_deterministic_feature_state_v1"
    assert info.output_schema == "v1_curve_ahead_rating_probability_v1"
    assert info.artifact_sha256 == SYNTHETIC_MODEL_SHA256
    assert info.source_checkpoint_sha256 is None
    assert info.source_weights_sha256 is None
    assert info.capabilities == ModelCapabilities(
        feature_width=92,
        supports_curves=True,
        output_kind="retrievability_curve_and_rating_probabilities",
    )
    assert info.tensor_count == 504
    assert info.parameter_count == 2_762_884
    assert info.artifact_size_bytes == synthetic_model.stat().st_size

    # Release tests share one process-wide native CPU profile. Keep this
    # contract check aligned with the Fast-mode runtime tests in this suite.
    runtime = RWKV_SRS(model=synthetic_model, cpu_mode="fast")
    try:
        assert runtime.model_info == info
        assert runtime.model_version == "v1"
        assert runtime.capabilities == info.capabilities
    finally:
        runtime.close()


def test_artifact_run_uses_installed_rust_only_package() -> None:
    if os.environ.get("RWKV_SRS_RELEASE_ARTIFACT_TEST") != "1":
        return

    import rwkv_srs

    package_path = Path(rwkv_srs.__file__).resolve()
    distribution_root = Path(
        metadata.distribution("rwkv-srs").locate_file("")
    ).resolve()
    assert distribution_root in package_path.parents
    source_root_value = os.environ.get("RWKV_SRS_RELEASE_SOURCE_ROOT")
    if source_root_value:
        for value in source_root_value.split(os.pathsep):
            source_root = Path(value).resolve()
            source_package = source_root / "src" / "rwkv_srs"
            assert source_package not in package_path.parents
    assert importlib.util.find_spec("rwkv_srs.backends.torch") is None


def test_artifact_contains_third_party_notices_without_project_license() -> None:
    if os.environ.get("RWKV_SRS_RELEASE_ARTIFACT_TEST") != "1":
        return

    distribution = metadata.distribution("rwkv-srs")
    assert distribution.metadata.get("License") is None
    assert distribution.metadata.get("License-Expression") is None
    assert "Repository, https://github.com/zaguk/rwkv-srs" in (
        distribution.metadata.get_all("Project-URL") or ()
    )
    expected = {
        "THIRD_PARTY_LICENSES.txt",
        "THIRD_PARTY_NOTICES.md",
    }
    assert set(distribution.metadata.get_all("License-File", ())) == expected

    files = distribution.files or ()
    license_files = {
        Path(entry.name): distribution.locate_file(entry)
        for entry in files
        if ".dist-info/licenses/" in str(entry)
    }
    assert set(license_files) == {Path(name) for name in expected}
    assert (
        license_files[Path("THIRD_PARTY_NOTICES.md")]
        .read_text(encoding="utf-8")
        .startswith("# Third-party notices\n")
    )
    assert (
        license_files[Path("THIRD_PARTY_LICENSES.txt")]
        .read_text(encoding="utf-8")
        .startswith("RWKV-SRS THIRD-PARTY LICENSE TEXT ARCHIVE\n")
    )
