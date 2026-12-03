"""Optional runtime report for the installed Prepare operator.

Loaded with ``-p chunk_kda_fwd_prepare_runtime`` so the shared third-party
conftest keeps owning the generic options and no per-library conftest is added.
"""

import hashlib
import json
import os
from pathlib import Path

DEVICE_ID = "DEVICE_ID"
DEVICE_PROOF = {"verified": 0}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record(result, tensor_type):
    """Accept one returned structure only after it lives on the allocated npu device."""
    from common.artifacts import check_output_devices

    check_output_devices(result, tensor_type, int(os.environ.get(DEVICE_ID, "0")))
    DEVICE_PROOF["verified"] += 1


def pytest_sessionfinish(session, exitstatus):
    """Record the actual bound API source, extension, SDK and device."""
    report = session.config.getoption("--runtime-report")
    if not report or exitstatus != 0:
        return
    if DEVICE_PROOF["verified"] <= 0:
        raise AssertionError("No check verified real npu device output before reporting")
    import mindspore as ms
    from mindspore.msa_thirdparty._extension import load_extension
    from fla_npu.ops.ascendc import chunk_kda_fwd_prepare

    api = Path(chunk_kda_fwd_prepare.__code__.co_filename).resolve()
    extension = Path(load_extension().__file__).resolve()
    Path(report).write_text(json.dumps({
        "api": str(api), "api_sha256": digest(api),
        "extension": str(extension), "extension_sha256": digest(extension),
        "mindspore": str(Path(ms.__file__).resolve()), "version": ms.__version__,
        "device": int(os.environ.get(DEVICE_ID, "0")), "device_type": "npu",
        "device_checks": DEVICE_PROOF["verified"],
        "device_check": "common.artifacts.check_output_devices accepted each returned tensor on npu:0",
    }, indent=2) + "\n", encoding="utf-8")
