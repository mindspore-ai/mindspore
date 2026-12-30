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
"""Check explicit tensor factory placement and leaf gradients on Ascend."""
import os

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@pytest.fixture(name="device", scope="module")
def ascend_device() -> str:
    """Select the assigned NPU before allocating inputs."""
    card = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", card)
    ms.set_context(mode=ms.PYNATIVE_MODE)
    return f"npu:{card}"


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("kind", ["list", "array", "scalar"])
def test_tensor_index_device(device, kind):
    """
    Feature: MSAdapter tensor factory.
    Description: Use explicitly placed integral data as indices of a device table.
    Expectation: The indices and table share the requested NPU and preserve the lookup values.
    """
    data = {"list": [1, 1, 2], "array": np.array([1, 1, 2], np.int64), "scalar": 2}[kind]
    ids = msa.tensor(data, device=device, dtype=msa.int64)
    table = msa.tensor([3, 4, 5], dtype=msa.int64).to(device)
    assert ids.device == table.device == msa.device(device)
    assert ids.dtype == msa.int64
    np.testing.assert_array_equal(table[ids].asnumpy(), np.asarray(data) + 3)


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_tensor_leaf_and_context(device):
    """
    Feature: MSAdapter tensor factory gradient flags.
    Description: Request gradients using a device descriptor and construct CPU and meta tensors.
    Expectation: The NPU result is a leaf with local gradients and placement does not leak to other calls.
    """
    before = ms.get_current_device()
    x = msa.tensor([1., 2.], device=msa.device(device), requires_grad=True)
    assert x.device == msa.device(device)
    assert x.is_leaf and x.requires_grad
    x.square().sum().backward()
    assert x.grad.device == x.device
    np.testing.assert_array_equal(x.grad.asnumpy(), [2., 4.])
    assert msa.tensor([1], device="cpu").device.type == "cpu"
    assert msa.tensor([1], device="meta").device.type == "meta"
    after = ms.get_current_device()
    assert (after.device_target, after.device_id) == (before.device_target, before.device_id)


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("dtype", [msa.float32, msa.int64])
@pytest.mark.parametrize("factory", ["tensor", "as_tensor"])
def test_list_on_current_npu(device, dtype, factory):
    """
    Feature: Explicit NPU placement.
    Description: Construct a list tensor inside a matching device scope.
    Expectation: The result is on the requested NPU with unchanged dtype and values.
    """
    with msa.device(device):
        for target in ("npu", device, msa.device(device)):
            out = getattr(msa, factory)([3, -4], dtype=dtype, device=target)
            assert out.device == msa.device(device) and out.dtype == dtype
            np.testing.assert_array_equal(out.asnumpy(), [3, -4])


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("source_grad", [False, True])
@pytest.mark.parametrize("shape", [(), (32, 32)])
def test_new_full_leaf_gradient(device, source_grad, shape):
    """
    Feature: Tensor.new_full with an inherited device.
    Description: Backpropagate through a scalar or matrix created from a source with or without gradients.
    Expectation: The result accumulates its own gradient without connecting to the source.
    """
    x = msa.ones((32, 32), device=device, requires_grad=source_grad)
    y = x.new_full(shape, 1.25, requires_grad=True)
    assert y.requires_grad and y.is_leaf and y.grad_fn is None
    assert tuple(y.shape) == shape and y.device == x.device and y.dtype == x.dtype
    np.testing.assert_array_equal(y.asnumpy(), np.full(shape, 1.25))
    (y * 1.5).sum().backward()
    assert x.grad is None and x.requires_grad == source_grad
    assert y.grad is not None and tuple(y.grad.shape) == shape
    np.testing.assert_array_equal(y.grad.asnumpy(), np.full(shape, 1.5))
    assert y.grad.sum().item() == (1536. if shape else 1.5)


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_new_full_grad_options(device):
    """
    Feature: Tensor.new_full gradient flags.
    Description: Omit or disable gradients, then request them inside no_grad with a dtype override.
    Expectation: Only the factory argument determines whether a floating point result requires gradients.
    """
    x = msa.ones((2,), device=device, requires_grad=True)
    for options in ({}, {"requires_grad": False}, {"requires_grad": None}):
        y = x.new_full((2,), 2., **options)
        assert not y.requires_grad and y.is_leaf and y.grad_fn is None
    with msa.no_grad():
        y = x.new_full((2,), 1.25, dtype=msa.float16, requires_grad=True)
        assert not msa.is_grad_enabled()
    assert y.dtype == msa.float16 and y.requires_grad and y.is_leaf and y.grad_fn is None
    np.testing.assert_array_equal(y.asnumpy(), [1.25, 1.25])


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_new_full_invalid_grad(device):
    """
    Feature: Tensor.new_full gradient validation.
    Description: Pass a non-boolean flag or request gradients on an integer result.
    Expectation: Reject invalid flags and non-differentiable output dtypes.
    """
    x = msa.ones((2,), device=device, requires_grad=True)
    with pytest.raises(TypeError, match="requires_grad"):
        x.new_full((2,), 1., requires_grad=1)
    with pytest.raises(RuntimeError, match="floating point"):
        x.new_full((2,), 1, dtype=msa.int32, requires_grad=True)


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("target", [None, "npu", "cpu"])
def test_new_full_independent_storage(device, target):
    """
    Feature: Tensor.new_full from a non-leaf view.
    Description: Write to the result and run two independent backward passes on it.
    Expectation: The source remains unchanged and only the result accumulates gradients.
    """
    x = msa.ones((2, 3), dtype=msa.float16, device=device, requires_grad=True)
    source = (x * 2).transpose(0, 1)
    y = source.new_full((3, 2), 1.25, device=target, requires_grad=True)
    assert y.dtype == msa.float16
    assert y.device == msa.device("cpu" if target == "cpu" else device)
    assert y.is_leaf and y.grad_fn is None
    with msa.no_grad():
        y.fill_(3.)
    np.testing.assert_array_equal(source.asnumpy(), np.full((3, 2), 2.))
    np.testing.assert_array_equal(y.asnumpy(), np.full((3, 2), 3.))
    for _ in range(2):
        (y * 1.5).sum().backward()
    assert y.grad is not None and tuple(y.grad.shape) == (3, 2)
    np.testing.assert_array_equal(y.grad.asnumpy(), np.full((3, 2), 3.))
    assert x.grad is None


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("enabled", [False, True])
def test_new_full_restores_grad_mode_on_error(device, enabled):
    """
    Feature: Tensor.new_full gradient mode.
    Description: Reject a malformed shape with gradient recording enabled or disabled.
    Expectation: The caller's gradient mode survives the factory exception.
    """
    x = msa.ones((2,), device=device, requires_grad=True)
    with msa.set_grad_enabled(enabled):
        with pytest.raises(TypeError):
            x.new_full("bad", 1.)
        assert msa.is_grad_enabled() == enabled
        assert (x * 2).requires_grad == enabled


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("method", ["npu", "cuda"])
def test_module_device_round_trip(device, method):
    """
    Feature: Module device conversion.
    Description: Move a child parameter, its gradient and a transposed buffer to the NPU and back.
    Expectation: The module and parameter keep their identities, values and buffer layout survive both moves.
    """
    module = msa.nn.Module()
    module.child = msa.nn.Module()
    weight = msa.nn.Parameter(msa.tensor([2., 3.], device="cpu"))
    module.child.weight = weight
    view = msa.tensor([[1., 2., 3.], [4., 5., 6.]], device="cpu").transpose(0, 1)
    module.child.register_buffer("view", view)
    (weight * 2.).sum().backward()

    def check_state(target):
        assert module.child.weight is weight
        assert weight.device == weight.grad.device == module.child.view.device == target
        assert weight.requires_grad and weight.is_leaf
        assert module.child.view.stride() == view.stride()
        np.testing.assert_array_equal(weight.asnumpy(), [2., 3.])
        np.testing.assert_array_equal(weight.grad.asnumpy(), [2., 2.])
        np.testing.assert_array_equal(module.child.view.asnumpy(), [[1., 4.], [2., 5.], [3., 6.]])

    npu = msa.device(device)
    assert getattr(module, method)(npu) is module
    check_state(npu)
    assert module.cpu() is module
    check_state(msa.device("cpu"))
