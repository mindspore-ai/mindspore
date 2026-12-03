"""DUT binding and runtime provenance for the fla_npu suites.

The mechanics are shared with ``common/dut_runtime.py``; this file only wires the
package name, so one conftest can serve every fla_npu operator in the batch.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import dut_runtime  # pylint: disable=wrong-import-position

collect_ignore = ["upstream"]

DEVICE_PROOF = dut_runtime.DEVICE_PROOF


def pytest_sessionfinish(session, exitstatus):
    dut_runtime.write_report(session, "fla_npu", exitstatus)
