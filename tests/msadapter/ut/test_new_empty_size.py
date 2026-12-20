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
"""Tensor.new_empty shape parsing and native allocation."""
import numpy as np
import pytest

from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("dims, expected", [
    ((1, 4096, 0, 3584), (1, 4096, 0, 3584)),
    ((0, 2 ** 31), (0, 2 ** 31)),
    ((0,), (0,)),
    ((3,), (3,)),
    (((),), ()),
    (([],), ()),
    (((2, 3),), (2, 3)),
    (([2, 3],), (2, 3)),
    ((msa.Size((2, 3)),), (2, 3)),
    ((np.int64(2), 0), (2, 0)),
    ((1, False), (1, 0)),
])
def test_new_empty_dimensions(dims, expected):
    """
    Feature: Tensor.new_empty positional arguments.
    Description: Pass separate dimensions, shape containers and zero-element shapes.
    Expectation: Preserve exact dimensions and inherit dtype and device without reading uninitialized values.
    """
    x = msa.tensor([1.], dtype=msa.float32, device="cpu", requires_grad=True)
    result = x.new_empty(*dims)
    assert tuple(result.shape) == expected
    assert result.dtype == x.dtype and result.device == x.device
    assert not result.requires_grad


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_new_empty_keywords():
    """
    Feature: Keyword sizes and factory options.
    Description: Use the size keyword, dtype overrides, integer tensors and explicit CPU or meta devices.
    Expectation: Keep the native allocator's placement and the existing meta path.
    """
    x = msa.tensor([1.], device="cpu")
    y = x.new_empty(size=(1, 3), dtype=msa.int64, device=msa.device("cpu"))
    assert tuple(y.shape) == (1, 3) and y.dtype == msa.int64 and y.is_cpu
    assert tuple(x.new_empty(msa.tensor(2, device="cpu"), 1).shape) == (2, 1)
    z = x.new_empty(2, 0, 1, device="meta")
    assert z.is_meta and tuple(z.shape) == (2, 0, 1)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("dims, kwargs", [
    ((), {}), ((), {"size": 3}), ((), {"size": None}), ((2,), {"size": (3,)}),
    (([2], 3), {}), ((True,), {}), (([True],), {}), ((1.5,), {}), ((1, "2"), {}),
])
def test_new_empty_invalid_dimensions(dims, kwargs):
    """
    Feature: Invalid sizes.
    Description: Reject missing, duplicate, mixed or nonintegral size arguments.
    Expectation: Raise TypeError before attempting allocation.
    """
    x = msa.tensor([1.], device="cpu")
    with pytest.raises(TypeError):
        x.new_empty(*dims, **kwargs)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("dims", [(-1,), (2, -1), ((0, -1),)])
def test_new_empty_negative_dimensions(dims):
    """
    Feature: Negative dimensions.
    Description: Pass negative dimensions in both shape forms.
    Expectation: Reject negative sizes even when another dimension is zero.
    """
    x = msa.tensor([1.], device="cpu")
    with pytest.raises(RuntimeError, match="negative dimension"):
        x.new_empty(*dims)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_new_empty_leaf():
    """
    Feature: Gradient ownership.
    Description: Request a new leaf and reject non-differentiable output dtypes.
    Expectation: The factory does not attach the new buffer to its source's gradient graph.
    """
    x = msa.tensor([2.], device="cpu", requires_grad=True)
    result = x.new_empty(2, 3, requires_grad=True)
    assert result.is_leaf and result.requires_grad
    assert x.requires_grad
    with pytest.raises(RuntimeError, match="gradients"):
        x.new_empty(1, dtype=msa.int32, requires_grad=True)
    with pytest.raises(TypeError):
        x.new_empty(1, requires_grad=1)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard")
def test_new_empty_on_ascend():
    """
    Feature: Ascend placement of a zero-length dimension.
    Description: Allocate from a bfloat16 tensor using implicit and explicit current device descriptors.
    Expectation: The new tensor stays on the source NPU and does not inherit gradient tracking.
    """
    x = msa.tensor([1.], dtype=msa.bfloat16, device="npu", requires_grad=True)
    for device in (None, x.device, str(x.device)):
        result = x.new_empty(1, 4096, 0, 3584, device=device)
        assert tuple(result.shape) == (1, 4096, 0, 3584)
        assert result.device == x.device and result.dtype == msa.bfloat16
        assert not result.requires_grad
