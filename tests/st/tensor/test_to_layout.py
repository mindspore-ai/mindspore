# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Regression tests for indexed device arguments."""

import os
import subprocess
import sys
import textwrap

import pytest

from mindspore.ops._utils.arg_handler import str_to_enum
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_device_enum_parses_indexed_ascend_names():
    """
    Feature: Shared device enum conversion.
    Description: Parse indexed device names without creating a device tensor.
    Expectation: Indexed Ascend names resolve to the device type regardless of the configured card.
    """
    for name in ("Ascend", "npu"):
        for index in (0, 1):
            assert str_to_enum("Empty", "device", f"{name}:{index}") == str_to_enum("Empty", "device", name)
    for spec in ("npu:", "npu:-1", "npu:+1", "Ascend: 0", "Ascend:0x1", "npu:4294967296"):
        with pytest.raises(ValueError, match="Invalid device ordinal"):
            str_to_enum("Empty", "device", spec)
    for spec in ("CPU:0", "meta:0", "ascend:0", "NPU:0"):
        with pytest.raises(ValueError, match="Failed to convert"):
            str_to_enum("Empty", "device", spec)
    assert str_to_enum("Div", "rounding_mode", "floor") == str_to_enum("Div", "rounding_mode", "FLOOR")


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_device_enum_only_diagnoses_eager_requests(tmp_path):
    """
    Feature: Device ordinal diagnostics.
    Description: Parse indexed Ascend names in a CPU graph and in PyNative before Ascend initialization.
    Expectation: Both resolve the device type. Only the eager request logs a mismatch with the configured card.
    """
    # Logging is configured at import time and jit needs a source file.
    script = tmp_path / "device_enum.py"
    script.write_text(textwrap.dedent("""
        import mindspore as ms
        from mindspore._c_expression import DeviceContextManager
        from mindspore.ops._utils.arg_handler import str_to_enum

        ms.set_device("CPU")
        ms.set_context(mode=ms.GRAPH_MODE)

        @ms.jit
        def graph_enum(x):
            return x + str_to_enum("Empty", "device", "Ascend:1")

        result = graph_enum(ms.Tensor([0], ms.int64))
        ms.set_context(mode=ms.PYNATIVE_MODE)
        assert result.asnumpy()[0] == str_to_enum("Empty", "device", "Ascend")
        assert str_to_enum("Empty", "device", "npu:1") == str_to_enum("Empty", "device", "npu")
        context = DeviceContextManager.get_instance().get_device_context("Ascend")
        assert context is None or not context.initialized()
    """), encoding="utf-8")
    env = dict(os.environ, DEVICE_ID="0", GLOG_v="1", GLOG_logtostderr="1")
    env.pop("MS_SUBMODULE_LOG_v", None)
    run = subprocess.run([sys.executable, str(script)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, check=False)
    assert run.returncode == 0, run.stdout
    assert "Requested device Ascend:1" not in run.stdout
    assert run.stdout.count("Requested device npu:1 differs from the configured device Ascend:0") == 1
