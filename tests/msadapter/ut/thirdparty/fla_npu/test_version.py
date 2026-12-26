"""Import-time dependency checks without framework initialization or NPU hardware."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


_ADAPTER_DIR = Path(__file__).resolve().parents[5] / "mindspore/python/mindspore/msa_thirdparty"
_IMPORT_PROBE = """
import json
from importlib import metadata
from pathlib import Path
import sys

# Restrict distribution lookup to the test's real dist-info files, so the
# host's installed chip wheel cannot satisfy a missing-provider test.
def distribution(name):
    candidates = metadata.Distribution.discover(name=name, path=[sys.argv[2]])
    try:
        return next(iter(candidates))
    except StopIteration:
        raise metadata.PackageNotFoundError(name) from None

metadata.distribution = distribution
sys.path.insert(0, sys.argv[1])
try:
    import fla_npu
    from fla_npu.ops.ascendc import chunk_kda_fwd_finalize
except ImportError as exc:
    result = {"ok": False, "error": str(exc)}
else:
    assert Path(fla_npu.__file__).resolve().parent == Path(sys.argv[1]) / "fla_npu"
    assert callable(chunk_kda_fwd_finalize)
    result = {"ok": True}
result["frameworks_loaded"] = [name for name in
    ("mindspore", "torch", "torch_npu", "mindspore.msa_thirdparty._ms_ops") if name in sys.modules]
print(json.dumps(result))
"""


def _import_adapter(tmp_path, providers):
    """Import the real adapter in a fresh process with controlled distribution metadata."""
    for name, version in providers:
        directory = tmp_path / f"{name.replace('-', '_')}-probe.dist-info"
        directory.mkdir()
        contents = f"Metadata-Version: 2.1\nName: {name}\n"
        if version is not None:
            contents += f"Version: {version}\n"
        (directory / "METADATA").write_text(contents, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-c", _IMPORT_PROBE, str(_ADAPTER_DIR), str(tmp_path)],
        capture_output=True, text=True, check=True, timeout=30,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    report = json.loads(result.stdout)
    assert report["frameworks_loaded"] == []
    return report


@pytest.mark.parametrize("tier", ["a2", "a3", "a5"])
@pytest.mark.parametrize("version", ["26.10.0", "26.10.0+main.dev131fd3e", "26.10.0.post1", "26.11.0"])
def test_supported_provider_version(tmp_path, tier, version):
    """
    Feature: FLA provider version acceptance.
    Description: Probe the minimum, local build and newer release versions for each chip distribution.
    Expectation: Import succeeds without initializing either framework.
    """
    report = _import_adapter(tmp_path, [(f"flash-linear-attention-npu-{tier}", version)])
    assert report["ok"]


def test_missing_upstream_provider(tmp_path):
    """
    Feature: Missing upstream provider detection.
    Description: Import the adapter with no upstream distribution metadata.
    Expectation: Import fails with installation guidance and no framework initialization.
    """
    report = _import_adapter(tmp_path, [])
    assert not report["ok"]
    assert "requires an installed upstream FLA NPU wheel" in report["error"]
    assert "flash-linear-attention-npu-a2>=26.10.0" in report["error"]
    assert "matching your Ascend chip and CANN version" in report["error"]


@pytest.mark.parametrize("version", ["26.9.1", "26.2.0", "26.10.0rc1", "26.10.0.dev0"])
def test_old_or_prerelease_provider(tmp_path, version):
    """
    Feature: FLA provider version ordering.
    Description: Probe old releases and prereleases below the minimum.
    Expectation: Reject the provider and identify the installed and minimum versions.
    """
    name = "flash-linear-attention-npu-a2"
    report = _import_adapter(tmp_path, [(name, version)])
    assert not report["ok"]
    assert f"requires {name}>=26.10.0" in report["error"]
    assert f"found {name}=={version}" in report["error"]


@pytest.mark.parametrize("version", ["broken", None])
def test_invalid_provider_metadata(tmp_path, version):
    """
    Feature: Invalid FLA provider metadata.
    Description: Import with a malformed or missing distribution version.
    Expectation: Reject the metadata with an actionable ImportError.
    """
    report = _import_adapter(tmp_path, [("flash-linear-attention-npu-a2", version)])
    assert not report["ok"]
    assert "invalid installed version" in report["error"]


def test_conflicting_chip_providers(tmp_path):
    """
    Feature: Conflicting FLA chip providers.
    Description: Install two chip distribution metadata entries sharing fla_npu files.
    Expectation: Reject conflicting providers and identify both distributions.
    """
    providers = [("flash-linear-attention-npu-a2", "26.9.1"), ("flash-linear-attention-npu-a3", "26.11.0")]
    report = _import_adapter(tmp_path, providers)
    assert not report["ok"]
    assert "Multiple upstream FLA NPU distributions" in report["error"]
    for name, version in providers:
        assert f"{name}=={version}" in report["error"]
