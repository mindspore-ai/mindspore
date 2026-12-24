# Copyright 2024 Huawei Technologies Co., Ltd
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
"""Unit tests for custom AOT operator construction and white list checks."""

import ctypes
import os
import shutil
from unittest.mock import MagicMock
import pytest
import mindspore as ms
from mindspore.nn import Cell
import mindspore.ops as ops
from mindspore.ops import DataType, CustomRegOp
from mindspore.ops.operations import custom_ops
from mindspore.ops.operations.custom_ops import _compile_aot


@pytest.mark.skipif(not shutil.which("g++"), reason="g++ is required")
def test_aot_native_abi(tmp_path, monkeypatch):
    """Read the actual host macro from a compiled AOT operator and verify ABI-separated caching."""
    abi = int(ms.compiled_with_cxx11_abi())
    source = tmp_path / "probe.cpp"
    source.write_text('#include <string>\nextern "C" int get_abi() { return _GLIBCXX_USE_CXX11_ABI; }\n')
    monkeypatch.setenv("MS_COMPILER_CACHE_PATH", str(tmp_path))
    monkeypatch.setattr(custom_ops.context, "get_context", lambda _: "CPU")
    monkeypatch.setattr(custom_ops.Custom, "compiled_bin", [])
    for value in (abi, 1 - abi, abi):
        monkeypatch.setattr(ms, "compiled_with_cxx11_abi", lambda selected=value: bool(selected))
        path = _compile_aot(str(source))
        assert path.endswith(f".abi{value}.so")
        assert ctypes.CDLL(path).get_abi() == value
    assert len(custom_ops.Custom.compiled_bin) == 2


def test_aot_cuda_flags(tmp_path, monkeypatch):
    """Check the nvcc host ABI flag without requiring a CUDA installation."""
    abi = int(ms.compiled_with_cxx11_abi())
    monkeypatch.setenv("MS_COMPILER_CACHE_PATH", str(tmp_path))
    monkeypatch.setattr(custom_ops.context, "get_context", lambda _: "GPU")
    monkeypatch.setattr(custom_ops.Custom, "compiled_bin", [])
    compiler = MagicMock()
    compiler.check_output.return_value = "Cuda compilation tools, release 11.6, V11.6.124"
    proc = compiler.Popen.return_value.__enter__.return_value
    proc.communicate.return_value = (b"", None)
    proc.returncode = 0
    monkeypatch.setattr(custom_ops, "subprocess", compiler)
    _compile_aot(str(tmp_path / "probe.cu"))
    command = compiler.Popen.call_args.args[0]
    assert command[0] == "nvcc"
    assert f"-D_GLIBCXX_USE_CXX11_ABI={abi}" in command


class AddCustomAclnnNet(Cell):
    """Network wrapper for constructing a custom AOT add operator."""

    def __init__(self, func, out_shape, bprop):
        super().__init__()
        aclnn_ref_info = CustomRegOp("aclnnAddCustom") \
            .input(0, "x", "required") \
            .input(1, "y", "required") \
            .output(0, "z", "required") \
            .dtype_format(DataType.F16_Default, DataType.F16_Default, DataType.F16_Default) \
            .target("Ascend") \
            .get_op_info()

        self.custom_add = ops.Custom(func, out_shape, lambda x, _: x, func_type="aot", bprop=bprop,
                                     reg_info=aclnn_ref_info)

    def construct(self, x, y):
        return self.custom_add(x, y)


def test_custom_op_lambda_infer():
    """
    Feature: Testing custom operator.
    Description: Testing the use of a lambda infer.
    Expectation: The test should pass without raising any exceptions.
    """
    AddCustomAclnnNet("aclnnAddCustom", lambda x, _: x, None)


def test_custom_op_cpp_infer():
    """
    Feature: Testing custom operator.
    Description: Testing the use of cpp infer.
    Expectation: The test should pass without raising any exceptions.
    """
    script_path, _ = os.path.split(__file__)
    func = script_path + '/infer_file/add_custom_infer.cc:aclnnAddCustom'
    AddCustomAclnnNet(func, None, None)


def test_custom_op_func_type_1():
    """
    Feature: Testing custom operator.
    Description: Checking the type of the 'func' parameter for custom operation.
    Expectation: A TypeError should be raised with a message indicating that 'func' must be of type str.
    """
    try:
        AddCustomAclnnNet(None, lambda x, _: x, None)
    except TypeError as e:
        assert "'func' must be of type str" in str(e)


def test_custom_op_func_type_2():
    """
    Feature: Testing custom operator.
    Description: This test checks if the 'func' parameter is correctly formatted as 'file_name:func_name'.
    Expectation: A TypeError should be raised with a message stating that 'func' should be in the format
                 'file_name:func_name'.
    """
    try:
        AddCustomAclnnNet("aclnnAddCustom", None, None)
    except TypeError as e:
        assert "'func' should be like 'file_name:func_name'" in str(e)


def test_custom_op_white_list():
    """
    Feature: Testing custom operator.
    Description: Testing the white list path for custom operation files.
    Expectation: A TypeError should be raised with a message indicating that the file path is not legal.
    """
    os.environ['MS_CUSTOM_AOT_WHITE_LIST'] = '/tmp/white_list/'
    try:
        script_path, _ = os.path.split(__file__)
        func = script_path + '/infer_file/add_custom_infer.cc:aclnnAddCustom'
        AddCustomAclnnNet(func, None, None)
        assert False, "expected TypeError for path outside white list"
    except TypeError as e:
        assert "the legal path for the file is" in str(e)
    finally:
        os.environ.pop('MS_CUSTOM_AOT_WHITE_LIST', None)


def test_custom_op_white_list_akg_kernel_meta_bypass():
    """
    Feature: Testing custom operator white list.
    Description: A file path containing the 'akg_kernel_meta' substring but not under the real akg kernel
                 meta directory must not bypass the white list check.
    Expectation: A TypeError should be raised with a message indicating that the file path is not legal.
    """
    os.environ['MS_CUSTOM_AOT_WHITE_LIST'] = '/tmp/white_list/'
    try:
        AddCustomAclnnNet('/tmp/fake_dir/akg_kernel_meta/evil.so:aclnnAddCustom', None, None)
        assert False, "expected TypeError for akg_kernel_meta substring bypass"
    except TypeError as e:
        assert "the legal path for the file is" in str(e)
    finally:
        os.environ.pop('MS_CUSTOM_AOT_WHITE_LIST', None)
