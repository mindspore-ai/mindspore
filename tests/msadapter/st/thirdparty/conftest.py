"""Options and safe local imports for third-party acceptance tests."""

import sys
from pathlib import Path

# pytest may prepend only the selected library directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))


def pytest_addoption(parser):
    """Keep source and installed-wheel invocations explicit on both chip types."""
    group = parser.getgroup("msadapter third-party acceptance")
    group.addoption("--reference-python",
                    help="Python with real CPU PyTorch and pinned ATK for generation/comparison")
    group.addoption("--thirdparty-output",
                    help="Optional artifact parent; defaults to a new system temporary directory")
    group.addoption("--thirdparty-chip", choices=("A2", "A5"), help="Target hardware (recorded, never filters cases)")

    group.addoption("--torch-npu-python",
                    help="Python with real torch_npu, ATK and upstream third-party packages")
    group.addoption("--thirdparty-upstream-module", "--cann-ops-nn-upstream-module",
                    dest="thirdparty_upstream_module", default="",
                    help="Optional upstream package override for vendor-named distributions")
    group.addoption("--msadapter-path", help="Optional source/SDK development path containing msadapter")
    group.addoption("--msadapter-mindspore-path",
                    help="Optional development MindSpore package overlay directory")
