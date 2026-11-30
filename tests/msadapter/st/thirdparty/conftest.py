"""Explicit external assets for third-party acceptance tests."""


def pytest_addoption(parser):
    group = parser.getgroup("msadapter third-party acceptance")
    group.addoption("--reference-python", help="Python with real CPU PyTorch and the pinned ATK installed")
    group.addoption("--thirdparty-output", help="Parent directory for fresh inputs, outputs and reports")
    group.addoption("--thirdparty-chip", choices=("A2", "A5"), help="Target hardware (recorded, never filters cases)")
