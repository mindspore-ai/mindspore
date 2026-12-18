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
"""Tests for ``DTensor.clone`` keeping the distributed layout.

Only native DTensor tests require the wrapper subclass constructor.
"""

import numpy as np
import pytest

# ``msadapter.distributed`` depends on the top-level ``msadapter`` alias that
# ``from mindspore import msadapter`` registers, so this order must be kept.
# pylint: disable=wrong-import-order
from mindspore import msadapter, ops
from msadapter.distributed.device_mesh import DeviceMesh
from msadapter.distributed.tensor import DTensor, Shard, distribute_tensor

# The clone contract intentionally checks the DTensor private layout fields.
# pylint: disable=protected-access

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

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func not in (msadapter.Tensor.clone, msadapter.clone):
            return NotImplemented
        source, = args
        return cls(func(source.local), source.layout_info)


@pytest.mark.env_onecard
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


@pytest.mark.env_onecard
def test_clone_subclass_backward(clone_api):
    """
    Feature: Tensor subclass clone backward.
    Description: Backpropagate through the cloned local shard.
    Expectation: Gradients reach the original shard through both clone APIs.
    """
    local = ops.ones((2, 3), msadapter.float32)
    local.requires_grad_(True)
    source = _LayoutTensor(local, (4, 3))
    result = clone_api(source)
    result.local.sum().backward()
    np.testing.assert_array_equal(local.grad.asnumpy(), np.ones((2, 3)))


@pytest.mark.env_onecard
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


def _make_dtensor(shape, placements, requires_grad=False):
    mesh = DeviceMesh("ascend", [0])
    local_global = msadapter.ones(shape, requires_grad=requires_grad)
    return distribute_tensor(local_global, mesh, placements=placements)


@pytest.mark.env_onecard
@pytest.mark.skipif(
    not hasattr(msadapter.Tensor, "_make_wrapper_subclass"),
    reason="Tensor._make_wrapper_subclass C++ impl is not available in this build",
)
class TestDTensorClone:
    """Verify clone returns a DTensor and preserves layout / value semantics."""

    def test_clone_returns_dtensor(self, clone_api):
        """
        Feature: DTensor.clone.
        Description: clone a Shard(0) DTensor.
        Expectation: the result is still a DTensor.
        """
        dt = _make_dtensor((8,), [Shard(0)])
        cloned = clone_api(dt)
        assert isinstance(cloned, DTensor)
        assert tuple(cloned.shape) == tuple(dt.shape)

    def test_clone_preserves_spec(self, clone_api):
        """
        Feature: DTensor.clone.
        Description: clone a Shard(0) DTensor.
        Expectation: the distributed layout spec is preserved.
        """
        dt = _make_dtensor((8,), [Shard(0)])
        cloned = clone_api(dt)
        assert cloned._spec == dt._spec
        assert cloned.device_mesh == dt.device_mesh
        assert cloned._spec.placements == dt._spec.placements

    def test_clone_creates_independent_local_tensor(self, clone_api):
        """
        Feature: DTensor.clone.
        Description: clone a Shard(0) DTensor and compare the local tensor.
        Expectation: the local tensor owns independent storage with equal values.
        """
        dt = _make_dtensor((8,), [Shard(0)])
        cloned = clone_api(dt)
        assert cloned is not dt
        assert cloned._local_tensor is not dt._local_tensor
        np.testing.assert_array_equal(
            cloned._local_tensor.asnumpy(), dt._local_tensor.asnumpy()
        )
        cloned._local_tensor.zero_()
        np.testing.assert_array_equal(cloned._local_tensor.asnumpy(), np.zeros((8,)))
        np.testing.assert_array_equal(dt._local_tensor.asnumpy(), np.ones((8,)))

    def test_clone_follows_requires_grad(self, clone_api):
        """
        Feature: DTensor.clone.
        Description: clone a DTensor built from a requires_grad tensor.
        Expectation: the clone's requires_grad matches its local tensor.
        """
        dt = _make_dtensor((8,), [Shard(0)], requires_grad=True)
        cloned = clone_api(dt)
        assert cloned.requires_grad is True
        assert cloned._local_tensor.requires_grad == cloned.requires_grad
        with msadapter.no_grad():
            detached = clone_api(dt)
        assert dt.requires_grad
        assert not detached.requires_grad
        assert not detached._local_tensor.requires_grad
