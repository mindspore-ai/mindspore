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
"""Ascend PyNative Tensor.unflatten contracts."""
import numpy as np
import pytest
import mindspore as ms
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard',
          mem_peak=1024)
@pytest.mark.parametrize('shape,dim,sizes,expected', [
    ((2, 12, 3), 1, (3, 4), (2, 3, 4, 3)),
    ((2, 12, 3), -2, [3, -1], (2, 3, 4, 3)),
    ((2, 0, 3), 1, (3, -1), (2, 3, 0, 3)),
    ((0,), 0, (0, 1), (0, 1)),
    ((2, 12), 1, (-1,), (2, 12)),
])
def test_unflatten_shape(shape, dim, sizes, expected):
    """
    Feature: Tensor.unflatten.
    Description: Preserve surrounding dimensions and infer the selected dimension, including empty inputs.
    Expectation: Output shape, dtype and values match the resolved shape.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    output = ms.Tensor(data).unflatten(dim=dim, sizes=sizes)
    assert output.shape == expected
    assert output.dtype == ms.float32
    np.testing.assert_array_equal(output.asnumpy(), data.reshape(expected))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard',
          mem_peak=1024)
def test_unflatten_noncontiguous_alias():
    """
    Feature: Tensor.unflatten view.
    Description: Unflatten a transposed tensor with a nonzero storage offset and modify the shared data.
    Expectation: Values, strides, storage offset and aliasing are preserved.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    data = np.arange(60, dtype=np.float32).reshape(5, 12)
    base = ms.Tensor(data)
    input_x = base.narrow(0, 1, 4).transpose(0, 1)
    output = input_x.unflatten(0, (3, 4))
    np.testing.assert_array_equal(output.asnumpy(), data[1:].T.reshape(3, 4, 4))
    assert tuple(output.stride()) == (4, 1, 12)
    assert output.storage_offset() == input_x.storage_offset()
    output.add_(10)
    np.testing.assert_array_equal(base.asnumpy()[1:], data[1:] + 10)
    np.testing.assert_array_equal(base.asnumpy()[0], data[0])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard',
          mem_peak=1024)
def test_unflatten_backward():
    """
    Feature: Tensor.unflatten automatic differentiation.
    Description: Differentiate a nonlinear function through unflatten twice.
    Expectation: First and second derivatives equal 2*x and 2.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    data = np.arange(24, dtype=np.float32).reshape(2, 12) / 10
    input_x = ms.Tensor(data)

    def forward(x):
        y = x.unflatten(1, (3, 4))
        return (y * y).sum()

    first = ms.grad(forward)
    np.testing.assert_allclose(first(input_x).asnumpy(), 2 * data)
    np.testing.assert_allclose(ms.grad(lambda x: first(x).sum())(input_x).asnumpy(), np.full_like(data, 2))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard',
          mem_peak=1024)
@pytest.mark.parametrize('shape,dim,sizes,error', [
    ((0, 12), 1, (5,), ValueError),
    ((2, 0), 1, (0, -1), ValueError),
    ((2, 12), 1, (), ValueError),
    ((2, 12), 1, (-1, -1), ValueError),
    ((2, 12), 1, (-2, 6), ValueError),
    ((), 0, (1,), ValueError),
    ((2, 12), 2, (3, 4), IndexError),
    ((2, 12), -3, (3, 4), IndexError),
])
def test_unflatten_invalid(shape, dim, sizes, error):
    """
    Feature: Tensor.unflatten validation.
    Description: Reject invalid dimensions and selected-dimension size decompositions.
    Expectation: An error occurs before returning a view.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    input_x = ms.Tensor(np.ones(shape, dtype=np.float32))
    ms.runtime.synchronize()
    with pytest.raises(error):
        input_x.unflatten(dim, sizes)
        ms.runtime.synchronize()
