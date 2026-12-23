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
"""Dtype-only promotion through the public adapter API."""
import pytest

from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("left, right, expected", [
    (msa.bool, msa.int8, msa.int8),
    (msa.int8, msa.uint8, msa.int16),
    (msa.uint8, msa.int64, msa.int64),
    (msa.int32, msa.int64, msa.int64),
    (msa.int64, msa.float16, msa.float16),
    (msa.uint64, msa.bfloat16, msa.bfloat16),
    (msa.float16, msa.bfloat16, msa.float32),
    (msa.bfloat16, msa.float32, msa.float32),
    (msa.float16, msa.float64, msa.float64),
    (msa.int64, msa.complex64, msa.complex64),
    (msa.float64, msa.complex64, msa.complex128),
    (msa.complex64, msa.complex128, msa.complex128),
])
def test_promote_types(left, right, expected):
    """
    Feature: Public dtype promotion.
    Description: Cover both orders and the type1 and type2 keyword arguments.
    Expectation: Promotion is symmetric and agrees with PyTorch.
    """
    assert msa.promote_types(left, right) == expected
    assert msa.promote_types(type1=right, type2=left) == expected


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("dtype", [
    msa.bool, msa.uint8, msa.int8, msa.int16, msa.int32, msa.int64, msa.float16, msa.bfloat16,
    msa.float32, msa.float64, msa.complex64, msa.complex128, msa.uint16, msa.uint32, msa.uint64,
    msa.float8_e4m3fn, msa.float8_e5m2, msa.float8_e8m0fnu, msa.float8_e4m3fnuz, msa.float8_e5m2fnuz,
])
def test_promote_types_identity(dtype):
    """
    Feature: Identical input types.
    Description: Include wide unsigned and float8 dtypes.
    Expectation: Identical inputs return the original dtype.
    """
    assert msa.promote_types(dtype, dtype) == dtype


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("left, right", [
    (msa.uint16, msa.bool), (msa.uint32, msa.int64), (msa.uint64, msa.uint8),
    (msa.uint16, msa.uint64), (msa.uint32, msa.complex128),
    (msa.float8_e4m3fn, msa.float16), (msa.float8_e5m2fnuz, msa.float8_e4m3fnuz),
])
def test_promote_types_unsupported(left, right):
    """
    Feature: Unsupported promotions.
    Description: Combine wide unsigned and float8 dtypes with incompatible dtypes.
    Expectation: Both orders raise RuntimeError.
    """
    with pytest.raises(RuntimeError):
        msa.promote_types(left, right)
    with pytest.raises(RuntimeError):
        msa.promote_types(right, left)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("value", [None, True, 1, float, "float32", []])
def test_promote_types_bad_input(value):
    """
    Feature: Argument validation.
    Description: Pass non-dtype objects in either position or as identical inputs.
    Expectation: Raise TypeError before inspecting promotion rules.
    """
    with pytest.raises(TypeError, match="type1"):
        msa.promote_types(value, value)
    with pytest.raises(TypeError, match="type2"):
        msa.promote_types(msa.float32, value)
