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
"""Regression for the two-input AddN lowering after Ascend tuple unfolding."""
import numpy as np
import pytest

import mindspore as ms
from tests.mark_utils import arg_mark


class AddNNet(ms.nn.Cell):
    def construct(self, x, y):
        return ms.ops.addn((x, y))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.float64])
@pytest.mark.parametrize('shape', [(), (3,)])
def test_addn_two_inputs_after_unfold(dtype, shape):
    """
    Feature: Ascend two-input AddN lowering.
    Description: Execute scalar and vector AddN in graph O0 without changing dtype.
    Expectation: The sum, output shape and dtype match the two original inputs.
    """
    ms.set_context(mode=ms.GRAPH_MODE, device_target='Ascend', jit_level='O0')
    x = ms.Tensor(np.full(shape, 2), dtype)
    y = ms.Tensor(np.full(shape, 3), dtype)
    out = AddNNet()(x, y)
    assert out.shape == shape
    assert out.dtype == dtype
    np.testing.assert_array_equal(out.asnumpy(), np.full(shape, 5, np.float32))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.float64])
def test_addn_two_inputs_gradient(dtype):
    """
    Feature: Ascend two-input AddN shape and gradient contracts.
    Description: Run two static shapes and differentiate both original tensor inputs.
    Expectation: Static outputs remain elementwise sums and each input gradient is one.
    """
    ms.set_context(mode=ms.GRAPH_MODE, device_target='Ascend', jit_level='O0')
    net = AddNNet()
    for length in (3, 7):
        x = ms.Tensor(np.arange(length), dtype)
        y = ms.Tensor(np.ones(length), dtype)
        out = net(x, y)
        assert out.shape == (length,)
        assert out.dtype == dtype
        np.testing.assert_array_equal(out.asnumpy(), np.arange(length) + 1)
        dx, dy = ms.grad(net, (0, 1))(x, y)
        assert dx.dtype == dtype and dy.dtype == dtype
        np.testing.assert_array_equal(dx.asnumpy(), np.ones(length))
        np.testing.assert_array_equal(dy.asnumpy(), np.ones(length))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('mismatch', ['shape', 'dtype'])
def test_addn_two_inputs_retains_infer_rejection(mismatch):
    """
    Feature: AddN input validation before graph lowering.
    Description: Use broadcastable unequal shapes or unequal tensor dtypes.
    Expectation: Existing AddN inference rejects inputs rather than adopting Add promotion or broadcasting.
    """
    ms.set_context(mode=ms.GRAPH_MODE, device_target='Ascend', jit_level='O0')
    x = ms.Tensor(np.ones((2, 3)), ms.float32)
    y = ms.Tensor(np.ones((1, 3) if mismatch == 'shape' else (2, 3)),
                  ms.float32 if mismatch == 'shape' else ms.float16)
    with pytest.raises(ValueError if mismatch == 'shape' else TypeError):
        AddNNet()(x, y)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_addn_two_inputs_float64_precision():
    """
    Feature: Ascend two-input AddN Float64 precision.
    Description: Add double values distinguishable from Float32 and exceeding its range.
    Expectation: The Float64 sum preserves the full input precision without narrowing casts.
    """
    ms.set_context(mode=ms.GRAPH_MODE, device_target='Ascend', jit_level='O0')
    x = np.array([1.00000003, 1e100], np.float64)
    y = np.array([0.00000002, 1e100], np.float64)
    out = AddNNet()(ms.Tensor(x), ms.Tensor(y))
    assert out.dtype == ms.float64
    np.testing.assert_array_equal(out.asnumpy(), x + y)
