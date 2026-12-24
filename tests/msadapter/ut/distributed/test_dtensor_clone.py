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
"""Test clone dispatch for tensor subclasses and jagged NestedTensor inputs."""

import numpy as np
import pytest

from tests.mark_utils import arg_mark

# Import MindSpore first to register the msadapter alias before importing nested.
# pylint: disable=wrong-import-order
from mindspore import msadapter, ops
from msadapter.nested import NestedTensor, nested_tensor_from_jagged


@pytest.fixture(name="clone_api", params=["method", "function"])
def _clone_api(request):
    """Exercise the public method and function with the same assertions."""
    if request.param == "method":
        return lambda value: value.clone()
    return msadapter.clone


class _LayoutTensor(msadapter.Tensor):
    """Test tensor that preserves shard layout through the clone hook."""

    def __new__(cls, local, layout):
        result = msadapter.Tensor._make_subclass(cls, local, local.requires_grad)
        result.local = local
        result.layout_info = layout
        return result

    def to_local(self):
        """Return the local shard used by the subclass for computation."""
        return self.local

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        del types, kwargs
        if func not in (msadapter.Tensor.clone, msadapter.clone):
            return NotImplemented
        source, = args
        return cls(func(source.to_local()), source.layout_info)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_clone_dispatches_to_tensor_subclass(clone_api):
    """
    Feature: Tensor subclass clone dispatch.
    Description: Clone a layout-bearing subclass through both public APIs.
    Expectation: The hook preserves layout and copies local storage independently.
    """
    source = _LayoutTensor(ops.ones((2, 3), msadapter.float32), (4, 3))
    result = clone_api(source)
    assert isinstance(result, _LayoutTensor)
    assert result.layout_info == source.layout_info
    np.testing.assert_array_equal(result.local.asnumpy(), source.local.asnumpy())
    assert result.local.data_ptr() != source.local.data_ptr()
    if result.local.device.type != "cpu":
        result.local.zero_()
        np.testing.assert_array_equal(result.local.asnumpy(), np.zeros((2, 3)))
    np.testing.assert_array_equal(source.local.asnumpy(), np.ones((2, 3)))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_clone_subclass_backward(clone_api):
    """
    Feature: Tensor subclass clone backward.
    Description: Backpropagate through the cloned local shard.
    Expectation: Gradients reach the original shard through both clone APIs.
    """
    local = ops.ones((2, 3), msadapter.float32)
    local.requires_grad_(True)
    source = _LayoutTensor(local, (4, 3))
    clone_api(source).to_local().sum().backward()
    np.testing.assert_array_equal(local.grad.asnumpy(), np.ones((2, 3)))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_clone_subclass_no_grad(clone_api):
    """
    Feature: Tensor subclass clone under no_grad.
    Description: Clone a gradient-tracking shard with gradient recording disabled.
    Expectation: Neither output tracks gradients and the input is unchanged.
    """
    local = ops.ones((2, 3), msadapter.float32)
    local.requires_grad_(True)
    source = _LayoutTensor(local, (4, 3))
    with msadapter.no_grad():
        result = clone_api(source)
    assert source.requires_grad and local.requires_grad
    assert not result.requires_grad and not result.local.requires_grad
    assert result.layout_info == source.layout_info


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_clone_nested_tensor(clone_api):
    """
    Feature: NestedTensor clone dispatch.
    Description: Clone compact jagged data through the method and functional APIs.
    Expectation: Preserve offsets and gradients while copying the values.
    """
    values = ops.ones((3, 2), msadapter.float32)
    values.requires_grad_(True)
    offsets = msadapter.tensor([0, 1, 3], dtype=msadapter.int64)
    source = nested_tensor_from_jagged(values, offsets=offsets)
    result = clone_api(source)
    assert isinstance(result, NestedTensor)
    assert result is not source
    assert result.values().data_ptr() != values.data_ptr()
    np.testing.assert_array_equal(result.offsets().asnumpy(), offsets.asnumpy())
    np.testing.assert_array_equal(result.values().asnumpy(), values.asnumpy())
    result.values().sum().backward()
    np.testing.assert_array_equal(values.grad.asnumpy(), np.ones((3, 2)))
    with msadapter.no_grad():
        assert not clone_api(source).values().requires_grad
