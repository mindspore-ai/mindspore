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
"""Python double scalar recovery and the double exponents emitted by power bprop."""
import numpy as np
import pytest
import mindspore as ms
from mindspore._c_expression import MSContext
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=512)
@pytest.mark.parametrize('minimum', [1.00000003, 1e-20, 10000000001., 1e100, 1e-100, -1e-100,
                                     0., -0., float('inf'), -float('inf'), float('nan')])
def test_python_double_scalar_recovery(minimum):
    """
    Feature: Shared Python floating-point scalar recovery.
    Description: Exercise AddScalar, Muls and LessScalar with tiny, large and nonfinite Python doubles.
    Expectation: Double inputs retain scalar values; comparisons match NumPy and scalar zero signs match Ascend PTA.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    zeros = ms.Tensor(np.zeros(2, np.float64))
    ones = ms.Tensor(np.ones(2, np.float64))
    added = ms.mint.add(zeros, minimum)
    multiplied = ms.mint.mul(ones, minimum)
    assert added.dtype == ms.float64
    assert multiplied.dtype == ms.float64
    np.testing.assert_array_equal(added.asnumpy(), np.zeros(2, np.float64) + minimum)
    np.testing.assert_array_equal(multiplied.asnumpy(), np.ones(2, np.float64) * minimum)
    # For positive FP64 inputs, Muls preserves the scalar zero sign on 910B but returns +0 on 950.
    if minimum == 0.:
        soc = MSContext.get_instance().get_ascend_soc_version()
        expected_sign = np.signbit(minimum) if soc == 'ascend910b' else False
        np.testing.assert_array_equal(np.signbit(multiplied.asnumpy()), np.full(2, expected_sign, np.bool_))
    values = (np.array([minimum * 0.99999999, minimum * 1.00000001], np.float64)
              if np.isfinite(minimum) else np.array([-1., 1.], np.float64))
    np.testing.assert_array_equal(ms.mint.less(ms.Tensor(values), minimum).asnumpy(), np.less(values, minimum))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=512)
@pytest.mark.parametrize('dtype, numpy_dtype', [(ms.float16, np.float16), (ms.float32, np.float32)])
def test_scalar_recovery_preserves_tensor_dtype(dtype, numpy_dtype):
    """
    Feature: Shared scalar recovery does not change result type inference.
    Description: Multiply lower precision tensors by a Python float whose double representation is retained.
    Expectation: Output shape and dtype stay unchanged and values round to the input tensor dtype.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = np.array([1., 2.], numpy_dtype)
    output = ms.mint.mul(ms.Tensor(values), 1.00000003)
    assert output.dtype == dtype
    assert output.shape == values.shape
    np.testing.assert_array_equal(output.asnumpy(), values * numpy_dtype(1.00000003))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=512)
@pytest.mark.parametrize('dtype, numpy_dtype', [(ms.float32, np.float32), (ms.float64, np.float64)])
@pytest.mark.parametrize('exponent', [2, 2.0, 3.5])
def test_power_second_derivative_double_exponent(dtype, numpy_dtype, exponent):
    """
    Feature: PowTensorScalar higher derivatives.
    Description: Differentiate twice after power bprop emits an FP64 scalar exponent.
    Expectation: First and second derivatives accept the generated exponent and preserve tensor dtype.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = np.array([1., 4.], numpy_dtype)
    tensor = ms.Tensor(values)
    def function(value):
        return (value ** exponent).sum()
    first = ms.grad(function)(tensor)
    second = ms.grad(ms.grad(function))(tensor)
    assert first.dtype == dtype
    assert second.dtype == dtype
    tolerance = 1e-6 if dtype == ms.float32 else 1e-12
    np.testing.assert_allclose(first.asnumpy(), exponent * values ** (exponent - 1), rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(second.asnumpy(), exponent * (exponent - 1) * values ** (exponent - 2),
                               rtol=tolerance, atol=tolerance)
