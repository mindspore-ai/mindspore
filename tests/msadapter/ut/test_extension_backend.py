"""Tests for customer Builder source selection with the backend setting."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


def run_builder_script(script, builder_module, ops_module, backend):
    env = os.environ.copy()
    env["CUSTOM_OP_BACKEND"] = backend
    env["BUILDER_MODULE"] = str(builder_module)
    env["OPS_MODULE"] = str(ops_module)
    return subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("ops_file", "class_name", "pytorch_source", "mindspore_source"),
    [
        (
            "add_custom.py",
            "AddCustomOpBuilder",
            "csrc/add_custom.cpp",
            "csrc/mindspore/add_custom.cpp",
        ),
    ],
)
@pytest.mark.parametrize("backend", ["pytorch", "mindspore"])
def test_builder_sources_select_only_matching_package_relative_path(
    ops_file, class_name, pytorch_source, mindspore_source, backend
):
    """Select the package-relative source for the configured backend."""
    fixture_root = Path(__file__).parent / "native_cpp_backend_add_custom"
    builder_module = fixture_root / "op_builder" / "builder.py"
    ops_module = fixture_root / "ops" / ops_file
    expected_source = pytorch_source if backend == "pytorch" else mindspore_source
    result = run_builder_script(
        f"""
import importlib.util, json, os, sys
builder_spec = importlib.util.spec_from_file_location('builder', os.environ['BUILDER_MODULE'])
builder = importlib.util.module_from_spec(builder_spec)
sys.modules['builder'] = builder
builder_spec.loader.exec_module(builder)
ops_spec = importlib.util.spec_from_file_location('fixture_ops', os.environ['OPS_MODULE'])
ops = importlib.util.module_from_spec(ops_spec)
ops_spec.loader.exec_module(ops)
print('RESULT=' + json.dumps(getattr(ops, {class_name!r})().sources()))
""",
        builder_module,
        ops_module,
        backend,
    )

    assert result.returncode == 0, result.stderr
    assert f'RESULT=["{expected_source}"]' in result.stdout
