"""Options and safe local imports for third-party acceptance tests."""

import os
import sys
from pathlib import Path

import pytest

# pytest may prepend only the selected library directory.
_THIRDPARTY_ROOT = str(Path(__file__).resolve().parent)
if _THIRDPARTY_ROOT not in sys.path:
    sys.path.insert(0, _THIRDPARTY_ROOT)
from common import dut_runtime  # pylint: disable=wrong-import-position

DEVICE_PROOF = dut_runtime.DEVICE_PROOF


def pytest_addoption(parser):
    """Keep source and installed-wheel invocations explicit on both chip types."""
    group = parser.getgroup("msadapter third-party acceptance")
    group.addoption("--reference-python", default=sys.executable,
                    help="Python with real CPU PyTorch and pinned ATK; defaults to the test interpreter")
    group.addoption("--thirdparty-output",
                    help="Optional artifact parent; defaults to a new system temporary directory")
    group.addoption("--thirdparty-chip", choices=("A2", "A5"),
                    help="Target hardware; detected from the device when omitted")

    group.addoption("--torch-npu-python", default=sys.executable,
                    help="Python with real torch_npu, ATK and upstream packages; defaults to the test interpreter")
    group.addoption("--thirdparty-upstream-module", "--cann-ops-nn-upstream-module",
                    dest="thirdparty_upstream_module", default="",
                    help="Optional upstream package override for vendor-named distributions")
    group.addoption("--runtime-report", help="Optional path for the actual DUT runtime provenance")
    group.addoption("--runtime-report-module", help="Dotted operator module to name in the optional runtime report")


@pytest.fixture(scope="session", autouse=True)
def installed_runtime():
    """Run ST against the installed MindSpore package on the allocated card."""
    import mindspore as ms

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", int(os.environ.get("DEVICE_ID", "0")))
