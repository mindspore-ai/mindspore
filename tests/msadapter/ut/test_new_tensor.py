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
"""Contract tests for PyTorch-compatible ``Tensor.new_tensor``."""

# Import order intentionally installs the MSAdapter Torch proxy first.
# pylint: disable=wrong-import-order,protected-access

import warnings

import pytest

import mindspore as ms
from mindspore import msadapter as msa


def test_new_tensor_defaults_and_data_kinds():
    """
    Feature: new_tensor default dtype/device and array-like inputs.
    Description: Create tensors from list/tuple/range/scalar/empty/nested data.
    Expectation: Result dtype/device follow self (not global defaults) and value/shape match PyTorch.
    """
    base = msa.tensor([1.0, 2.0], dtype=ms.float32)
    for data, expected in [
        ([3, 4], [3.0, 4.0]),
        ((3, 4), [3.0, 4.0]),
        (range(2), [0.0, 1.0]),
    ]:
        result = base.new_tensor(data)
        assert result.dtype == base.dtype
        assert result.device.type == base.device.type
        assert result.tolist() == expected
    scalar = base.new_tensor(5)
    assert scalar.shape == ()
    assert scalar.item() == 5.0
    assert scalar.dtype == ms.float32
    empty = base.new_tensor([])
    assert empty.shape == (0,)
    assert empty.dtype == ms.float32
    nested = base.new_tensor([[1, 2], [3, 4]])
    assert nested.shape == (2, 2)
    assert nested.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    int_base = msa.tensor([1, 2], dtype=ms.int32)
    assert int_base.new_tensor([6, 7]).dtype == ms.int32


def test_new_tensor_dtype_device_requires_grad():
    """
    Feature: new_tensor keyword options.
    Description: Override dtype/device/requires_grad and check leaf/dtype restrictions.
    Expectation: Result is a new leaf with correct options; invalid requires_grad dtype is rejected.
    """
    base = msa.tensor([1.0, 2.0], dtype=ms.float32)
    result = base.new_tensor([1, 2], dtype=ms.int64)
    assert result.dtype == ms.int64
    assert result.tolist() == [1, 2]
    assert base.new_tensor([1, 2], device="cpu").device.type == "cpu"
    assert base.new_tensor([1, 2], device="cpu:0").device.type == "cpu"
    req = base.new_tensor([1.0, 2.0], requires_grad=True)
    assert req.requires_grad and req.is_leaf
    assert req.dtype == ms.float32
    with ms.DeviceCtx("CPU", 0), msa.enable_grad():
        loss = req.sum()
        loss.backward()
        assert req.grad.tolist() == [1.0, 1.0]
    with pytest.raises(RuntimeError, match="Only Tensors of floating point and complex dtype"):
        base.new_tensor([1, 2], dtype=ms.int32, requires_grad=True)
    with pytest.raises(RuntimeError, match="Only Tensors of floating point and complex dtype"):
        base.new_tensor([True, False], dtype=msa.bool_, requires_grad=True)
    with pytest.raises(TypeError, match="requires_grad"):
        base.new_tensor([1.0], requires_grad=1)


def test_new_tensor_tensor_source_copy_independence():
    """
    Feature: Tensor data source copying and meta source handling.
    Description: Copy from source tensors with different dtype/requires_grad and meta source.
    Expectation: Result owns fresh storage, detaches source graph and preserves shape/dtype defaults.
    """
    base = msa.tensor([1.0, 2.0], dtype=ms.float32)
    source = msa.tensor([3.0, 4.0], dtype=ms.float64, requires_grad=True)
    with pytest.warns(UserWarning, match="copy construct from a tensor"):
        copied = base.new_tensor(source)
    assert copied.dtype == ms.float32
    assert copied.tolist() == [3.0, 4.0]
    assert not copied.requires_grad
    assert copied.data_ptr() != source.data_ptr()
    copied[0] = 9.0
    assert source.tolist() == [3.0, 4.0]
    assert not source.grad_fn
    typed = base.new_tensor(msa.tensor([1, 2], dtype=ms.int64), dtype=ms.float64)
    assert typed.dtype == ms.float64
    assert typed.dtype == ms.float64

    meta_source = msa.empty(2, dtype=ms.float32, device="meta")
    with pytest.raises(NotImplementedError, match="Cannot copy out of meta tensor"):
        base.new_tensor(meta_source)
    meta_target = base.new_tensor([1.0, 2.0], device="meta")
    assert str(meta_target.device) == "meta"


def test_new_tensor_signature_errors():
    """
    Feature: new_tensor argument binding.
    Description: Reject positional options, unknown keywords and invalid data.
    Expectation: Raises TypeError like PyTorch 2.13 binding.
    """
    base = msa.tensor([1.0])
    with pytest.raises(TypeError):
        base.new_tensor([1.0], ms.float64)
    for keyword, value in (("layout", "strided"), ("pin_memory", False)):
        with pytest.raises(TypeError):
            base.new_tensor([1.0], **{keyword: value})
    with pytest.raises(TypeError):
        base.new_tensor(None)
    with pytest.raises(TypeError):
        base.new_tensor("abc")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(TypeError):
            base.new_tensor(object())
