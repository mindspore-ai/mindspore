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
"""Exercise complex Number conversion through a stock PyBoost public API."""
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, mint
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('dtype', ['float32', 'float64', 'bfloat16', 'complex64', 'complex128'])
def test_pyboost_complex_number_precision_and_cache(dtype):
    """
    Feature: PyBoost complex Number arguments.
    Description: Vary the imaginary component and double precision bits with cache enabled.
    Expectation: Weak scalar promotion preserves the expected dtype and complete scalar value.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    source = np.array([1., 2.], dtype='float32' if dtype == 'bfloat16' else dtype)
    tensor = Tensor(source, getattr(ms, dtype))
    expected_dtype = np.complex128 if dtype in ('float64', 'complex128') else np.complex64
    for scalar in (1 + 2j, 1 - 3j, complex(1 + 2 ** -30, 2 + 2 ** -29), 1 + 2j):
        output = mint.mul(tensor, scalar)
        expected = source.astype(expected_dtype) * expected_dtype(scalar)
        assert output.dtype == (ms.complex128 if expected_dtype == np.complex128 else ms.complex64)
        np.testing.assert_array_equal(output.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
def test_pyboost_complex_number_keeps_real_scalar_conversion():
    """
    Feature: PyBoost Number conversion compatibility.
    Description: Interleave bool, int, float and complex scalars and reject a nonnumeric object.
    Expectation: Each scalar keeps its category, and unsupported objects still raise TypeError.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    tensor = Tensor([1., 2.], ms.float32)
    for scalar in (True, 2, 0.5, 1 + 2j, 0.5, 2, True):
        output = mint.mul(tensor, scalar)
        expected_dtype = np.complex64 if isinstance(scalar, complex) else np.float32
        assert output.dtype == (ms.complex64 if isinstance(scalar, complex) else ms.float32)
        np.testing.assert_array_equal(output.asnumpy(), np.array([1., 2.], expected_dtype) * scalar)
    with pytest.raises(TypeError):
        mint.mul(tensor, object())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
def test_pyboost_complex_number_rejects_unsupported_complex32():
    """
    Feature: PyBoost complex Number promotion boundary.
    Description: Multiply a float16 tensor by a Python complex scalar.
    Expectation: Unsupported complex32 promotion is rejected instead of silently using complex64.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    with pytest.raises(TypeError, match='complex32'):
        mint.mul(Tensor([1., 2.], ms.float16), 1 + 2j).asnumpy()
