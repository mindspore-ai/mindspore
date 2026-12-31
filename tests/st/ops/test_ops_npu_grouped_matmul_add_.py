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
"""Normal Ascend PyNative tests for mint.npu.npu_grouped_matmul_add_."""
import inspect
import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, mint
from mindspore.mint.npu import npu_grouped_matmul_add_
from mindspore._c_expression import MSContext
from tests.mark_utils import arg_mark


def _configure():
    """Select the execution mode implemented by this interface."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")


def _skip_on_a2(reason):
    """Skip variants whose group_list interpretation is only passed on Ascend 950."""
    soc = MSContext.get_instance().get_ascend_soc_version().lower()
    if "ascend950" not in soc:
        pytest.skip(reason)


def _group_ends(group_list, group_list_type):
    """Convert group sizes or cumulative ends to cumulative end positions."""
    if group_list_type == 1:
        return np.cumsum(group_list, dtype=np.int64)
    return group_list.astype(np.int64)


def _reference(self_values, x_values, weight_values, group_list, group_list_type):
    """Compute the K-axis grouped matrix multiplication accumulation in float32."""
    result = self_values.astype(np.float32).copy()
    start = 0
    for index, end in enumerate(_group_ends(group_list, group_list_type)):
        end = int(end)
        x_slice = x_values[start:end].astype(np.float32)
        weight_slice = weight_values[start:end].astype(np.float32)
        result[index] += x_slice.T @ weight_slice
        start = end
    return result


def _values(shape, seed):
    """Return small binary fractions representable by all tested floating dtypes."""
    rng = np.random.default_rng(seed)
    return (rng.integers(-3, 4, size=shape).astype(np.float32) / 8).astype(np.float32)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=512)
@pytest.mark.parametrize('dtype', [ms.float16, ms.bfloat16])
@pytest.mark.parametrize('kwargs', [{}, {'group_list_type': 0}, {'group_list_type': None}],
                         ids=['omitted', 'zero', 'none'])
def test_npu_grouped_matmul_add_inplace_forward(dtype, kwargs):
    """
    Feature: mint.npu.npu_grouped_matmul_add_.
    Description: Omitted, zero and None group_list_type all select cumulative ends, including an empty group.
    Expectation: The result aliases the updated self and both equal the original self plus the grouped products.
    """
    _configure()
    x_values = _values((256, 32), 1)
    weight_values = _values((256, 64), 2)
    group_list = np.array([64, 64, 192, 256], dtype=np.int64)
    self_values = _values((4, 32, 64), 3)
    self_tensor = Tensor(self_values, ms.float32)
    x = Tensor(x_values, dtype)
    weight = Tensor(weight_values, dtype)
    out = npu_grouped_matmul_add_(self_tensor, x, weight, Tensor(group_list, ms.int64), **kwargs)
    expected = _reference(self_values, x.astype(ms.float32).asnumpy(),
                          weight.astype(ms.float32).asnumpy(), group_list, 0)
    assert out.shape == (4, 32, 64) and out.dtype == ms.float32
    assert out.data_ptr() == self_tensor.data_ptr()
    tolerance = 1e-2 if dtype == ms.bfloat16 else 1e-3
    np.testing.assert_allclose(out.astype(ms.float32).asnumpy(), expected, rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(self_tensor.asnumpy(), expected, rtol=tolerance, atol=tolerance)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=512)
@pytest.mark.parametrize('dtype', [ms.float16, ms.bfloat16])
def test_npu_grouped_matmul_add_inplace_group_sizes(dtype):
    """
    Feature: mint.npu.npu_grouped_matmul_add_ on Ascend 950.
    Description: Interpret group_list as per-group sizes with group_list_type=1.
    Expectation: The result equals the grouped accumulation computed from the cumulative ends.
    """
    _configure()
    _skip_on_a2('group_list_type=1 is passed to CANN only on Ascend 950')
    x_values = _values((256, 32), 4)
    weight_values = _values((256, 64), 5)
    group_list = np.array([64, 0, 128, 64], dtype=np.int64)
    self_values = _values((4, 32, 64), 6)
    self_tensor = Tensor(self_values, ms.float32)
    out = npu_grouped_matmul_add_(self_tensor, Tensor(x_values, dtype), Tensor(weight_values, dtype),
                                  Tensor(group_list, ms.int64), group_list_type=1)
    expected = _reference(self_values, x_values.astype(np.float32), weight_values.astype(np.float32),
                          group_list, 1)
    tolerance = 1e-2 if dtype == ms.bfloat16 else 1e-3
    assert out.data_ptr() == self_tensor.data_ptr()
    assert out.shape == (4, 32, 64) and out.dtype == ms.float32
    np.testing.assert_allclose(out.astype(ms.float32).asnumpy(), expected, rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(self_tensor.asnumpy(), expected, rtol=tolerance, atol=tolerance)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=512)
def test_npu_grouped_matmul_add_inplace_noncontiguous_inputs():
    """
    Feature: mint.npu.npu_grouped_matmul_add_.
    Description: Pass strided x and weight views with default keyword arguments.
    Expectation: The strided views are read according to their logical shape and values.
    """
    _configure()
    x_base = _values((256, 64), 7)
    weight_base = _values((256, 128), 8)
    group_list = np.array([128, 256], dtype=np.int64)
    self_values = _values((2, 32, 64), 9)
    x = Tensor(x_base, ms.float16)[:, ::2]
    weight = Tensor(weight_base, ms.float16)[:, ::2]
    assert not x.is_contiguous() and not weight.is_contiguous()
    self_tensor = Tensor(self_values, ms.float32)
    out = npu_grouped_matmul_add_(self_tensor, x, weight, Tensor(group_list, ms.int64),
                                  transpose_x=True, transpose_weight=False, group_type=2,
                                  group_list_type=0)
    expected = _reference(self_values, x_base[:, ::2].astype(np.float32),
                          weight_base[:, ::2].astype(np.float32), group_list, 0)
    assert out.data_ptr() == self_tensor.data_ptr()
    np.testing.assert_allclose(out.astype(ms.float32).asnumpy(), expected, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(self_tensor.asnumpy(), expected, rtol=1e-3, atol=1e-3)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=128)
def test_npu_grouped_matmul_add_inplace_signature():
    """
    Feature: mint.npu.npu_grouped_matmul_add_ public signature.
    Description: Check the exposed positional and keyword-only parameter names and defaults.
    Expectation: The signature matches the fixed torch_npu contract.
    """
    signature = inspect.signature(mint.npu.npu_grouped_matmul_add_)
    assert list(signature.parameters) == [
        'self', 'x', 'weight', 'group_list', 'transpose_x', 'transpose_weight', 'group_type', 'group_list_type']
    assert signature.parameters['transpose_x'].default is True
    assert signature.parameters['transpose_weight'].default is False
    assert signature.parameters['group_type'].default == 2
    assert signature.parameters['group_list_type'].default == 0
    for name in ('transpose_x', 'transpose_weight', 'group_type', 'group_list_type'):
        assert signature.parameters[name].kind == inspect.Parameter.KEYWORD_ONLY
    assert mint.npu.npu_grouped_matmul_add_ is npu_grouped_matmul_add_
    assert 'npu_grouped_matmul_add_' in mint.npu.__all__


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=128)
@pytest.mark.parametrize('kwargs', [
    {'transpose_x': False}, {'transpose_weight': True}, {'group_type': 1}, {'group_list_type': 2}
])
def test_npu_grouped_matmul_add_inplace_rejected_options(kwargs):
    """
    Feature: mint.npu.npu_grouped_matmul_add_ argument contract.
    Description: Pass keyword values that the fixed upstream contract does not support.
    Expectation: The call is rejected with ValueError.
    """
    _configure()
    self_tensor = Tensor(_values((2, 16, 16), 10), ms.float32)
    x = Tensor(_values((64, 16), 11), ms.float16)
    weight = Tensor(_values((64, 16), 12), ms.float16)
    group_list = Tensor(np.array([32, 64], dtype=np.int64), ms.int64)
    ms.runtime.synchronize()
    with pytest.raises(ValueError):
        npu_grouped_matmul_add_(self_tensor, x, weight, group_list, **kwargs)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=128)
@pytest.mark.parametrize('case', ['self_dtype', 'x_dtype', 'dtype_mismatch', 'group_list_dtype',
                                  'self_rank', 'shape_mismatch'])
def test_npu_grouped_matmul_add_inplace_invalid_operands(case):
    """
    Feature: mint.npu.npu_grouped_matmul_add_ operand contract.
    Description: Pass unsupported dtypes or mismatched shapes to the public API.
    Expectation: The inferred contract raises TypeError or ValueError before execution.
    """
    _configure()
    self_tensor = Tensor(_values((2, 16, 16), 13), ms.float32)
    x = Tensor(_values((64, 16), 14), ms.float16)
    weight = Tensor(_values((64, 16), 15), ms.float16)
    group_list = Tensor(np.array([32, 64], dtype=np.int64), ms.int64)
    expected_error = ValueError
    if case == 'self_dtype':
        self_tensor = Tensor(_values((2, 16, 16), 16), ms.float16)
        expected_error = TypeError
    elif case == 'x_dtype':
        x = Tensor(_values((64, 16), 17), ms.float32)
        expected_error = TypeError
    elif case == 'dtype_mismatch':
        weight = Tensor(_values((64, 16), 18), ms.bfloat16)
        expected_error = TypeError
    elif case == 'group_list_dtype':
        group_list = Tensor(np.array([32, 64], dtype=np.int32), ms.int32)
        expected_error = TypeError
    elif case == 'self_rank':
        self_tensor = Tensor(_values((2, 16), 19), ms.float32)
    else:
        weight = Tensor(_values((64, 32), 20), ms.float16)
    ms.runtime.synchronize()
    with pytest.raises(expected_error):
        npu_grouped_matmul_add_(self_tensor, x, weight, group_list)
        ms.runtime.synchronize()
