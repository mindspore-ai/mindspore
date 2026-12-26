"""DUT binding and runtime provenance for the cann_ops_transformer suites.

The mechanics are shared with ``common/dut_runtime.py``; this file only wires the
package name. Operators that need provenance write it through the shared helper,
so no single operator is hard-coded in a conftest that serves nine of them.
"""
import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import dut_runtime  # pylint: disable=wrong-import-position

collect_ignore = ["upstream"]

DEVICE_PROOF = dut_runtime.DEVICE_PROOF


@pytest.fixture(scope="module", autouse=True)
def activate_msadapter():
    """Register public compatibility imports even when pytest selects just one test."""
    importlib.import_module("msadapter")


def pytest_sessionfinish(session, exitstatus):
    dut_runtime.write_report(session, "cann_ops_transformer", exitstatus)
