"""Optional half state storage works in installed, Torch-free artifacts."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

from tests.release.v5o_model_fixture import write_synthetic_v5o_model


@pytest.fixture(params=["v1", "v5o"])
def precision_model(request, synthetic_model, tmp_path):
    if request.param == "v1":
        return synthetic_model
    path = tmp_path / "v5o.safetensors"
    write_synthetic_v5o_model(path)
    return path


@pytest.mark.parametrize("mode", ["oracle", "fast"])
@pytest.mark.parametrize("owner", [False, True])
@pytest.mark.parametrize("scalar", [False, True])
def test_cpu_state_precision_lifecycle(precision_model, mode, owner, scalar):
    env = os.environ.copy()
    env["RWKV_SRS_BACKEND"] = "rust"
    if scalar:
        env["RWKV_SRS_DISABLE_SIMD"] = "1"
    else:
        env.pop("RWKV_SRS_DISABLE_SIMD", None)
    command = [
        sys.executable,
        str(Path(__file__).with_name("state_precision_probe.py")),
        "--model",
        str(precision_model),
        "--mode",
        mode,
    ]
    if owner:
        command.append("--owner")
    result = subprocess.run(
        command, capture_output=True, text=True, env=env, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "precision lifecycle passed" in result.stdout


@pytest.mark.parametrize("value", [None, True, 16, "f16", "bf16", "FP16", ""])
def test_invalid_state_precision_is_rejected_before_loading(value, tmp_path):
    from rwkv_srs import RWKV_SRS

    with pytest.raises(ValueError, match="state_precision"):
        RWKV_SRS(model=tmp_path / "missing.safetensors", state_precision=value)
