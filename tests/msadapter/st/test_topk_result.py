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
"""Ascend topk named fields, routing selections and gradients."""

import os
from unittest.mock import patch

import numpy as np
import pytest
import mindspore as ms
from mindspore import msadapter as msa
from mindspore.msadapter.ops import comparison
import torch  # pylint: disable=wrong-import-order  # Activate the Adapter proxy first.
from tests.mark_utils import arg_mark


@pytest.fixture(name="ascend_device", scope="module")
def configure_ascend_device():
    """Use the assigned card, including a nonzero physical device ID."""
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device_id)
    return f"npu:{device_id}"


def _select(source, method, k=2, dim=-1, largest=True, sorted_output=True):
    """Exercise both the proxy function and the bound Tensor method."""
    assert source.device.type in ("npu", "cuda")
    if method:
        return source.topk(k, dim=dim, largest=largest, sorted=sorted_output)
    return torch.topk(source, k, dim=dim, largest=largest, sorted=sorted_output)


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
@pytest.mark.parametrize("method", [False, True])
@pytest.mark.parametrize("dtype", [msa.float32, msa.float16, msa.bfloat16])
@pytest.mark.parametrize("dim,largest,sorted_output", [(-1, True, True), (0, False, True),
                                                       (1, False, False), (0, True, False)])
def test_topk_named_values_indices(method, dtype, dim, largest, sorted_output, ascend_device):
    """
    Feature: Named topk values and indices on Ascend.
    Description: Select largest/smallest elements along different dimensions and dtypes.
    Expectation: Fields match tuple entries, reference values and gathered indices.
    """
    data = np.array([[1, 7, 4, 2], [8, 3, 6, 5], [0, 10, 9, 11]], dtype=np.float32)
    source = msa.tensor(data, dtype=dtype).to(ascend_device)
    k = 2
    result = _select(source, method, k=k, dim=dim, largest=largest, sorted_output=sorted_output)
    assert isinstance(result, tuple)
    values, indices = result
    assert result[0] is values
    assert result[1] is indices
    with pytest.raises(AttributeError):
        result.values = values
    with pytest.raises(AttributeError):
        result.indices = indices
    assert values is result.values
    assert indices is result.indices
    assert values.device == source.device
    assert indices.device == source.device
    assert values.dtype == dtype
    assert indices.dtype == msa.int64
    actual = values.float().asnumpy()
    index_array = indices.asnumpy()
    expected_indices = np.argsort(-data if largest else data, axis=dim)
    expected_indices = np.take(expected_indices, np.arange(k), axis=dim)
    expected = np.take_along_axis(data, expected_indices, axis=dim)
    np.testing.assert_array_equal(actual, np.take_along_axis(data, index_array, axis=dim))
    if sorted_output:
        np.testing.assert_array_equal(actual, expected)
    else:
        np.testing.assert_array_equal(np.sort(actual, axis=dim), np.sort(expected, axis=dim))


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
@pytest.mark.parametrize("method", [False, True])
def test_topk_ties_and_router_fields(method, ascend_device):
    """
    Feature: Router-style named topk access.
    Description: Read selected expert scores and indices when the maximum scores are tied.
    Expectation: Both experts are selected without assuming an order for tied indices.
    """
    source = msa.tensor([[3., 3., 1., 0.]]).to(ascend_device)
    result = _select(source, method)
    scores, experts = result.values, result.indices
    np.testing.assert_array_equal(scores.asnumpy(), [[3., 3.]])
    np.testing.assert_array_equal(np.sort(experts.asnumpy(), axis=-1), [[0, 1]])


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
@pytest.mark.parametrize("method", [False, True])
def test_topk_named_values_gradient(method, ascend_device):
    """
    Feature: Autograd through named topk values.
    Description: Backpropagate through named values using an explicit gradient on the assigned NPU.
    Expectation: Selected input positions receive unit gradients and all others receive zero.
    """
    source = msa.tensor([[1., 4., 3., 2.]]).to(ascend_device)
    source.requires_grad_(True)
    result = _select(source, method)
    gradient = msa.tensor([[1., 1.]]).to(ascend_device)
    assert gradient.device == source.device
    result.values.backward(gradient)
    assert source.grad.device == source.device
    np.testing.assert_array_equal(source.grad.asnumpy(), [[0., 1., 1., 0.]])


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
@pytest.mark.parametrize("method", [False, True])
def test_topk_fallback_named_fields(method, ascend_device):
    """
    Feature: Topk fallback named results.
    Description: Select elements with PyBoost disabled through both Adapter entry points.
    Expectation: The fallback preserves named access, values and indices.
    """
    source = msa.tensor([[1., 4., 3., 2.]]).to(ascend_device)
    with patch.object(comparison, "use_pyboost", return_value=False):
        result = _select(source, method)
    np.testing.assert_array_equal(result.values.asnumpy(), [[4., 3.]])
    np.testing.assert_array_equal(result.indices.asnumpy(), [[1, 2]])
