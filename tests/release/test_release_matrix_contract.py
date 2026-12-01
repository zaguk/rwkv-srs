from __future__ import annotations

import os
from pathlib import Path
import re


EXPECTED_TARGETS = {
    "linux-x86_64": "ubuntu-24.04",
    "linux-aarch64": "ubuntu-24.04-arm",
    "macos-x86_64": "macos-15-intel",
    "macos-aarch64": "macos-15",
    "windows-x86_64": "windows-2022",
    "windows-aarch64": "windows-11-arm",
}


def _release_source_root() -> Path | None:
    candidates = [Path(__file__).resolve().parents[2]]
    roots = os.environ.get("RWKV_SRS_RELEASE_SOURCE_ROOT", "")
    candidates.extend(
        Path(value).resolve() for value in roots.split(os.pathsep) if value
    )
    for root in candidates:
        if (root / ".github" / "workflows" / "public-release.yml").is_file():
            return root
    return None


def test_public_workflow_freezes_six_target_v1_v5o_execution_matrix() -> None:
    root = _release_source_root()
    if root is None:
        # An installed wheel can run this suite without retaining its source
        # checkout. Target-native execution is still covered by the artifact
        # tests; this assertion additionally protects the public CI policy
        # whenever its source tree is available.
        return

    workflow = (root / ".github" / "workflows" / "public-release.yml").read_text(
        encoding="utf-8"
    )
    entries = dict(
        re.findall(
            r"^\s+- target: ([a-z0-9_-]+)\n\s+runner: ([a-zA-Z0-9_.-]+)$",
            workflow,
            flags=re.MULTILINE,
        )
    )
    assert entries == EXPECTED_TARGETS
    assert 'python-version: "3.11"' in workflow
    assert 'python-version: "3.14"' in workflow
    assert "tested-wheel-${{ matrix.target }}" in workflow
    assert "needs: [artifacts, msrv]" in workflow
    assert "release-assets/*.whl" in workflow
    assert "release-assets/SHA256SUMS" in workflow
    assert "release-assets/RELEASE_PROVENANCE.json" in workflow
    assert "release-assets/*.pyd" not in workflow
    assert "release-assets/*.so" not in workflow
    assert "release-assets/*.tar.gz" not in workflow

    validator = (root / "scripts" / "validate_public_release.py").read_text(
        encoding="utf-8"
    )
    wheel_contract = (root / "scripts" / "rust_wheel_contract.py").read_text(
        encoding="utf-8"
    )
    assert "test_downstream_packaged_repository_model_resolves" in validator
    # The downstream overlay runs both binary models' packaged tests.
    assert '"downstream_packaged_v5o or downstream_packaged_v2o"' in validator
    assert '"tests/release/test_v2o_distribution.py"' in validator
    assert 'env.pop("RWKV_SRS_DISABLE_SIMD", None)' in validator
    assert '"rwkv_srs/v2o_batch.py"' in wheel_contract
    assert '"rwkv_srs/backends/_v2o.py"' in wheel_contract
    assert '"rwkv_srs/v5o_batch.py"' in wheel_contract
    assert '"rwkv_srs/backends/_v5o.py"' in wheel_contract
