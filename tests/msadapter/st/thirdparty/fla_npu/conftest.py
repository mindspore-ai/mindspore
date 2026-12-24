"""DUT binding and runtime provenance for the fla_npu suites.

The mechanics are shared with ``common/dut_runtime.py``; this file only wires the
package name, so one conftest can serve every fla_npu operator in the batch.
"""
import sys
from pathlib import Path

import pytest

_SUITE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SUITE_DIR.parent))
from common import dut_runtime  # pylint: disable=wrong-import-position

collect_ignore = ["upstream"]

DEVICE_PROOF = dut_runtime.DEVICE_PROOF


def pytest_collection_modifyitems(items):
    """Skip before session and module fixtures can import the FLA NPU adapter."""
    skip = pytest.mark.skip(reason="Temporarily disabled until CI provides the upstream FLA NPU wheel")
    for item in items:
        # pytest 6 exposes only fspath (py.path.local).
        path = item.path if hasattr(item, "path") else Path(str(item.fspath))
        if path.parent == _SUITE_DIR:
            item.add_marker(skip)


def pytest_sessionfinish(session, exitstatus):
    # A skipped suite has no runtime to report. Resolving an explicit API would import it.
    if "fla_npu" in sys.modules:
        dut_runtime.write_report(session, "fla_npu", exitstatus)
