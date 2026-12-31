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
"""Contract tests for PyTorch-compatible ``torch._assert_async``."""

# Import order intentionally installs the MSAdapter Torch proxy first.
# pylint: disable=wrong-import-order,protected-access

import importlib

import pytest

import mindspore as ms
from mindspore import msadapter as msa
import torch


def test_assert_async_export_and_import_parity():
    """
    Feature: _assert_async attribute export.
    Description: Resolve torch._assert_async and check it is not exposed as a fake module.
    Expectation: Callable is shared with msadapter and module import fails like PyTorch.
    """
    assert torch._assert_async is msa._assert_async
    assert callable(torch._assert_async)
    with pytest.raises(ImportError):
        importlib.import_module("torch._assert_async")


def test_assert_async_truthy_and_falsy_scalars():
    """
    Feature: Scalar assertion behavior.
    Description: Assert bool/int/float/complex/NaN single-element tensors.
    Expectation: Truthy values return None; falsy values raise the PyTorch message.
    """
    for value in (True, 1, -1, 1.5, float("nan"), 1 + 2j):
        assert torch._assert_async(msa.tensor(value)) is None
    for value, dtype in ((False, msa.bool_), (0, msa.int64), (0.0, msa.float32)):
        tensor = msa.tensor(value, dtype=dtype)
        with pytest.raises(RuntimeError, match="Expected Tensor with single nonzero value, but got zero"):
            torch._assert_async(tensor)
        with pytest.raises(RuntimeError, match="custom failure"):
            torch._assert_async(tensor, "custom failure")
        with pytest.raises(RuntimeError, match="custom failure"):
            torch._assert_async(input=tensor, assert_msg="custom failure")
        with pytest.raises(RuntimeError, match="Assertion is failed"):
            torch._assert_async(tensor, "")


def test_assert_async_multi_empty_and_argument_errors():
    """
    Feature: _assert_async validation and error messages.
    Description: Check multi-element/empty tensors and invalid argument forms.
    Expectation: Raises PyTorch-compatible RuntimeError/TypeError without poisoning later autograd.
    """
    with pytest.raises(RuntimeError, match="more than one value is ambiguous"):
        torch._assert_async(msa.tensor([1, 0]))
    with pytest.raises(RuntimeError, match="more than one value is ambiguous"):
        torch._assert_async(msa.tensor([1, 1]))
    with pytest.raises(RuntimeError, match="no values is ambiguous"):
        torch._assert_async(msa.tensor([], dtype=msa.bool_))
    with pytest.raises(TypeError):
        torch._assert_async(msa.tensor(False), 123)
    with pytest.raises(TypeError):
        torch._assert_async(msa.tensor(False), message="bad")
    with pytest.raises(TypeError):
        torch._assert_async(False)
    with pytest.raises(TypeError):
        torch._assert_async(msa.tensor(False), "a", "b")

    with ms.DeviceCtx("CPU", 0), msa.enable_grad():
        tensor = msa.tensor([2.0], requires_grad=True)
        with pytest.raises(RuntimeError, match="assertion"):
            torch._assert_async(msa.tensor(0), "assertion")
        tensor.sum().backward()
        assert tensor.grad.tolist() == [1.0]
