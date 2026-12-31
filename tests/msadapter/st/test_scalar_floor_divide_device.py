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
"""Ascend regression tests for floor division with a Python scalar operand."""

import numpy as np
import pytest

from mindspore import msadapter as torch
from tests.mark_utils import arg_mark


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
@pytest.mark.parametrize("dtype,values,scalar,expected", [
    (torch.int64, [0, 1, 2, 3, 4], 2, [0, 0, 1, 1, 2]),
    (torch.float32, [0.0, 1.0, 2.5, -1.5], 2, [0.0, 0.0, 1.0, -1.0]),
])
def test_floordiv_with_python_scalar_stays_on_device(dtype, values, scalar, expected):
    """
    Feature: Floor division of an Ascend tensor by a Python scalar.
    Description: Run the ``//`` operator while the dispatch device check is enabled.
    Expectation: The result stays on Ascend and matches the host reference.
    """
    operand = torch.tensor(values, dtype=dtype, device="npu")
    result = operand // scalar
    assert result.device == operand.device
    assert result.dtype == dtype
    np.testing.assert_allclose(result.asnumpy(), np.array(expected, dtype=np.float64), rtol=1e-6, atol=1e-6)


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
def test_floor_divide_function_with_python_scalar_stays_on_device():
    """
    Feature: ``torch.floor_divide`` with a Python scalar operand.
    Description: Call the functional form on an Ascend tensor and a tensor operand for comparison.
    Expectation: Both calls keep the operand device and the values agree with the reference.
    """
    operand = torch.tensor([5, 7, 9, 11], dtype=torch.int64, device="npu")
    by_scalar = torch.floor_divide(operand, 3)
    by_tensor = torch.floor_divide(operand, torch.tensor([3, 3, 3, 3], dtype=torch.int64, device="npu"))
    assert by_scalar.device == operand.device
    np.testing.assert_array_equal(by_scalar.asnumpy(), [1, 2, 3, 3])
    np.testing.assert_array_equal(by_tensor.asnumpy(), [1, 2, 3, 3])
