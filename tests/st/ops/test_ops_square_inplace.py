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
"""Tests for Tensor.square_."""

import numpy as np
import pytest
import mindspore as ms
from mindspore import mint
from mindspore.graph.api import _pynative_executor
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=512)
@pytest.mark.parametrize('dtype', [ms.uint8, ms.int8, ms.int16, ms.int32, ms.int64,
                                  ms.float16, ms.bfloat16, ms.float32, ms.float64,
                                  ms.complex64, ms.complex128])
def test_square_inplace_values_identity_alias(dtype):
    """
    Feature: Tensor.square_ in Ascend PyNative.
    Description: Check values, dtype, object identity and an existing view.
    Expectation: Inplace square preserves the tensor and updates aliases.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor([0, 1, 2, 3], dtype)
    alias = x.view(2, 2)
    address = x.data_ptr()
    result = x.square_()
    assert result is x
    assert result.dtype == dtype
    assert result.data_ptr() == address
    result_array = result.asnumpy()
    alias_array = alias.asnumpy()
    if dtype == ms.bfloat16:
        result_array = result_array.astype(np.float32)
        alias_array = alias_array.astype(np.float32)
    np.testing.assert_array_equal(result_array, [0, 1, 4, 9])
    np.testing.assert_array_equal(alias_array, [[0, 1], [4, 9]])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=512)
@pytest.mark.parametrize('shape', [(), (0,), (2, 0, 3), (2, 3)])
def test_square_inplace_shapes(shape):
    """
    Feature: Tensor.square_ shape preservation.
    Description: Cover scalar, empty and dense tensors.
    Expectation: Shape and object identity are preserved.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor(np.ones(shape, np.float32))
    assert x.square_() is x
    assert x.shape == shape
    np.testing.assert_array_equal(x.asnumpy(), np.ones(shape, np.float32))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=512)
def test_square_inplace_noncontiguous():
    """
    Feature: Tensor.square_ on a strided view.
    Description: Square a transpose and observe its base tensor.
    Expectation: Values and strides match the inplace contract.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    base = ms.Tensor(data)
    view = mint.transpose(base, 0, 1)
    strides = view.stride()
    assert view.square_() is view
    assert view.stride() == strides
    np.testing.assert_array_equal(view.asnumpy(), data.T ** 2)
    np.testing.assert_array_equal(base.asnumpy(), data ** 2)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=512)
@pytest.mark.parametrize('dtype', [ms.float16, ms.bfloat16, ms.float32, ms.float64])
def test_square_inplace_gradients(dtype):
    """
    Feature: Tensor.square_ automatic differentiation.
    Description: Differentiate a nonleaf inplace square twice at signed inputs.
    Expectation: The first derivative is 2*x and the second is 2.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    def forward(x):
        return mint.clone(x).square_()

    data = np.array([-3., -1., 0., 2.], np.float32)
    x = ms.Tensor(data, dtype)
    first = ms.grad(forward)(x)
    second = ms.grad(ms.grad(forward))(x)
    np.testing.assert_array_equal(first.asnumpy(), 2 * data)
    np.testing.assert_array_equal(second.asnumpy(), np.full_like(data, 2))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=512)
def test_square_inplace_bool_rejected():
    """
    Feature: Tensor.square_ invalid dtype.
    Description: A bool tensor cannot receive the promoted integer result.
    Expectation: The public call reports a runtime error before mutation.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    with pytest.raises(RuntimeError, match='bool'):
        ms.Tensor([True, False]).square_()
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=512)
def test_square_inplace_leaf_rejected():
    """
    Feature: Tensor.square_ leaf gradient protection.
    Description: Attempt to overwrite a leaf tensor that requires gradients.
    Expectation: Existing autograd rules reject the inplace write.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    previous = _pynative_executor.grad_flag()
    _pynative_executor.set_grad_flag(True)
    try:
        x = ms.Tensor([1., 2.], ms.float32)
        x.requires_grad_()
        with pytest.raises(RuntimeError, match='leaf'):
            x.square_()
            ms.runtime.synchronize()
    finally:
        _pynative_executor.set_grad_flag(previous)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=512)
@pytest.mark.parametrize('dtype', [ms.complex64, ms.complex128])
def test_square_inplace_complex_gradient(dtype):
    """
    Feature: Tensor.square_ complex differentiation.
    Description: Use nonzero imaginary inputs and an explicit complex sensitivity.
    Expectation: The gradient is dout * 2 * conj(input).
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    def forward(x):
        return mint.clone(x).square_()

    data = np.array([1 + 2j, -3 + 0.5j], np.complex128)
    sensitivity = np.array([2 - 1j, 1 + 3j], np.complex128)
    x = ms.Tensor(data, dtype)
    dout = ms.Tensor(sensitivity, dtype)
    gradient = ms.ops.GradOperation(sens_param=True)(forward)(x, dout)
    np.testing.assert_array_equal(gradient.asnumpy(), sensitivity * 2 * data.conj())
