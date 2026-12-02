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
"""Public Tensor.sqrt_ value, alias and gradient contracts."""
import numpy as np
import pytest
import mindspore as ms
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.bfloat16, ms.float64])
@pytest.mark.parametrize('shape', [(), (2, 3), (2, 0, 3)])
def test_sqrt_inplace_values(dtype, shape):
    """
    Feature: Tensor.sqrt_.
    Description: Preserve identity and metadata for scalar, dense and empty inputs.
    Expectation: The input is updated to its element-wise square root.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = np.full(shape, 1.234567890123, dtype=np.float64 if dtype == ms.float64 else np.float32)
    x = ms.Tensor(values, dtype)
    alias = x
    y = x.sqrt_()
    assert y is x
    assert alias is x
    assert y.shape == shape
    assert y.dtype == dtype
    actual = y.float().asnumpy() if dtype == ms.bfloat16 else y.asnumpy()
    alias_values = alias.float().asnumpy() if dtype == ms.bfloat16 else alias.asnumpy()
    tolerance = 1e-12 if dtype == ms.float64 else 1e-2 if dtype == ms.bfloat16 else 1e-3
    np.testing.assert_allclose(actual, np.sqrt(values), rtol=tolerance)
    np.testing.assert_allclose(alias_values, np.sqrt(values), rtol=tolerance)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_sqrt_inplace_alias():
    """
    Feature: Tensor.sqrt_.
    Description: Update a transposed view and its base without changing the object.
    Expectation: Both aliases observe the square root values.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = np.arange(1, 13, dtype=np.float32).reshape(3, 4)
    base = ms.Tensor(values)
    view = base.transpose(0, 1)
    result = view.sqrt_()
    assert result is view
    np.testing.assert_allclose(base.asnumpy(), np.sqrt(values), rtol=1e-6)
    np.testing.assert_allclose(result.asnumpy(), np.sqrt(values).T, rtol=1e-6)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_sqrt_inplace_special_values():
    """
    Feature: Tensor.sqrt_.
    Description: Square root of negative values, signed zero, infinity and NaN.
    Expectation: IEEE results agree with NumPy.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = np.array([-1.0, -0.0, 0.0, np.inf, np.nan], dtype=np.float32)
    with np.errstate(invalid='ignore'):
        expected = np.sqrt(values)
    x = ms.Tensor(values)
    result = x.sqrt_().asnumpy()
    np.testing.assert_allclose(result, expected, equal_nan=True)
    assert np.signbit(result[1])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.bfloat16, ms.float64])
def test_sqrt_inplace_gradients(dtype):
    """
    Feature: Tensor.sqrt_ autograd.
    Description: Differentiate an in-place square root of a non-leaf tensor twice.
    Expectation: First and second derivatives match the analytical formulas.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    def forward(x):
        intermediate = x * 1.0
        return intermediate.sqrt_().sum()

    values = np.array([1.123456789, 4.345678901, 9.567890123],
                      dtype=np.float64 if dtype == ms.float64 else np.float32)
    x = ms.Tensor(values, dtype)
    first = ms.grad(forward)
    actual_first = first(x)
    actual_second = ms.grad(lambda z: first(z).sum())(x)
    assert actual_first.dtype == dtype
    assert actual_second.dtype == dtype
    tolerance = 1e-12 if dtype == ms.float64 else 1e-2 if dtype == ms.bfloat16 else 1e-3
    first_values = actual_first.float().asnumpy() if dtype == ms.bfloat16 else actual_first.asnumpy()
    second_values = actual_second.float().asnumpy() if dtype == ms.bfloat16 else actual_second.asnumpy()
    np.testing.assert_allclose(first_values, 0.5 / np.sqrt(values), rtol=tolerance)
    np.testing.assert_allclose(second_values, -0.25 / values ** 1.5, rtol=tolerance)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.complex64, ms.complex128])
def test_sqrt_inplace_complex(dtype):
    """
    Feature: Tensor.sqrt_ complex autograd.
    Description: Preserve complex values and apply conjugation in both derivatives.
    Expectation: Non-real inputs agree with the analytical complex derivatives.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = np.array([1 + 2j, 4 - 3j, -2 + 1j], dtype=np.complex128)
    x = ms.Tensor(values, dtype)
    result = x.sqrt_()
    assert result is x
    assert result.dtype == dtype
    tolerance = 1e-12 if dtype == ms.complex128 else 1e-6
    np.testing.assert_allclose(result.asnumpy(), np.sqrt(values), rtol=tolerance)

    def forward(z):
        intermediate = z * 1.0
        return intermediate.sqrt_().real().sum()

    first = ms.grad(forward)
    x = ms.Tensor(values, dtype)
    actual_first = first(x)
    assert actual_first.dtype == dtype
    np.testing.assert_allclose(actual_first.asnumpy(), np.conj(0.5 / np.sqrt(values)), rtol=tolerance)
    second = ms.grad(lambda z: first(z).real().sum())(x)
    assert second.dtype == dtype
    np.testing.assert_allclose(second.asnumpy(), np.conj(-0.25 / values ** 1.5), rtol=tolerance)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_sqrt_inplace_offset_view():
    """
    Feature: Tensor.sqrt_ aliasing.
    Description: Update a strided view with a nonzero storage offset.
    Expectation: Only the view elements in the base storage change.
    """
    from mindspore.ops.auto_generate.gen_ops_def import as_strided
    ms.set_context(mode=ms.PYNATIVE_MODE)
    base = ms.Tensor([1., 4., 9., 16., 25.], ms.float32)
    view = as_strided(base, (2,), (2,), 1)
    assert view.sqrt_() is view
    np.testing.assert_array_equal(view.asnumpy(), [2., 4.])
    np.testing.assert_array_equal(base.asnumpy(), [1., 2., 9., 4., 25.])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.int32, ms.int64, ms.bool_])
def test_sqrt_inplace_rejects_integral(dtype):
    """
    Feature: Tensor.sqrt_ dtype validation.
    Description: Integer and boolean input cannot preserve a square root dtype.
    Expectation: The native kernel rejects the unsupported dtype.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor([1, 4, 9], dtype)
    with pytest.raises(RuntimeError, match='161002|dtype|type'):
        x.sqrt_()
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_sqrt_inplace_rejects_leaf():
    """
    Feature: Tensor.sqrt_ autograd safety.
    Description: A leaf tensor requiring gradients cannot be modified in place.
    Expectation: The existing in-place autograd guard raises.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor([4.], ms.float32)
    with pytest.raises(RuntimeError, match='leaf'):
        ms.grad(lambda z: z.sqrt_().sum())(x)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_sqrt_inplace_saved_output_version():
    """
    Feature: Tensor.sqrt_ saved-output tracking.
    Description: A subsequent mutation invalidates the saved output for backward.
    Expectation: Backward detects the changed tensor version.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    def forward(x):
        result = (x * 1.0).sqrt_()
        result.add_(1.0)
        return result.sum()

    with pytest.raises(RuntimeError, match='version|modified'):
        ms.grad(forward)(ms.Tensor([4.], ms.float32))
        ms.runtime.synchronize()
