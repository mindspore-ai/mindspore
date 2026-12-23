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
"""Tests for shared Torch-compatible dtype promotion helpers."""
import pytest

import mindspore as ms
from mindspore.common.type_promotion import can_cast, promote_dtype, promote_tensors


@pytest.mark.parametrize("dtype1, dtype2, expected", [
    (ms.bool_, ms.int8, ms.int8),
    (ms.bool_, ms.uint8, ms.uint8),
    (ms.int8, ms.int16, ms.int16),
    (ms.int32, ms.int64, ms.int64),
    (ms.int8, ms.uint8, ms.int16),
    (ms.int32, ms.uint8, ms.int32),
    (ms.int32, ms.float16, ms.float16),
    (ms.int64, ms.bfloat16, ms.bfloat16),
    (ms.float16, ms.bfloat16, ms.float32),
    (ms.bfloat16, ms.float32, ms.float32),
    (ms.float32, ms.float64, ms.float64),
    (ms.uint16, ms.float32, ms.float32),
    (ms.uint64, ms.bfloat16, ms.bfloat16),
    (ms.bool_, ms.complex64, ms.complex64),
    (ms.int64, ms.complex64, ms.complex64),
    (ms.float16, ms.complex64, ms.complex64),
    (ms.float64, ms.complex64, ms.complex128),
    (ms.complex64, ms.complex128, ms.complex128),
    (ms.float8_e4m3fn, ms.float8_e4m3fn, ms.float8_e4m3fn),
])
def test_promote_dtype(dtype1, dtype2, expected):
    """
    Feature: shared promote_dtype.
    Description: Promote symmetric dense dtype pairs like Torch.
    Expectation: The common dtype matches Torch type promotion.
    """
    assert promote_dtype(dtype1, dtype2) == expected
    assert promote_dtype(dtype2, dtype1) == expected


@pytest.mark.parametrize("dtype1, dtype2", [
    (ms.bool_, ms.uint16),
    (ms.int8, ms.uint32),
    (ms.uint16, ms.uint64),
    (ms.complex64, ms.uint16),
    (ms.complex128, ms.uint64),
    (ms.float8_e4m3fn, ms.float16),
    (ms.float8_e5m2, ms.int8),
    (ms.bool_, ms.float8_e4m3fn),
])
def test_promote_dtype_rejects_unsupported(dtype1, dtype2):
    """
    Feature: shared promote_dtype errors.
    Description: Promote unsupported wide-unsigned and mixed Float8 dtype pairs.
    Expectation: A RuntimeError reports the unsupported promotion.
    """
    with pytest.raises(RuntimeError):
        promote_dtype(dtype1, dtype2)


@pytest.mark.parametrize("from_dtype, to_dtype, expected", [
    (ms.bool_, ms.float32, True),
    (ms.int64, ms.uint8, True),
    (ms.int64, ms.float16, True),
    (ms.float32, ms.bfloat16, True),
    (ms.float16, ms.complex64, True),
    (ms.complex64, ms.float32, False),
    (ms.float32, ms.int64, False),
    (ms.int64, ms.bool_, False),
    (ms.complex64, ms.complex128, True),
])
def test_can_cast(from_dtype, to_dtype, expected):
    """
    Feature: shared can_cast.
    Description: Check Torch safe casting categories for out dtype validation.
    Expectation: Casting follows Torch's category ordering.
    """
    assert can_cast(from_dtype, to_dtype) is expected


def test_promote_tensors_casts_to_common_dtype():
    """
    Feature: shared promote_tensors.
    Description: Promote and cast input and prepend tensors to a common dtype.
    Expectation: Both tensors use the promoted dtype without changing values.
    """
    input_tensor = ms.Tensor([1, 2], ms.int32)
    prepend = ms.Tensor([0], ms.float16)

    promoted_input, promoted_prepend = promote_tensors(input_tensor, prepend)

    assert promoted_input.dtype == ms.float16
    assert promoted_prepend.dtype == ms.float16
    assert promoted_input.asnumpy().tolist() == [1.0, 2.0]
    assert promoted_prepend.asnumpy().tolist() == [0.0]
