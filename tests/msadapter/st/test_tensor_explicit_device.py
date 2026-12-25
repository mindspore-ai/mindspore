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
