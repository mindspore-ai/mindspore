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

"""Ascend PyNative tests for mint.ones."""

import numpy as np

import mindspore as ms
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
def test_mint_ones_int64_pynative():
    """
    Feature: Ascend PyNative mint.ones with int64 output.
    Description: Create scalar, empty and non-empty tensors with explicit and default dtypes.
    Expectation: The requested shape and dtype are preserved and every element equals one.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    for shape in ((), (0,), (2, 0), (4096,), (128, 128), (3, 7, 1)):
        result = ms.mint.ones(shape, dtype=ms.int64)
        assert result.shape == shape
        assert result.dtype == ms.int64
        np.testing.assert_array_equal(result.asnumpy(), np.ones(shape, dtype=np.int64))

    default = ms.mint.ones((2, 3))
    assert default.dtype == ms.float32
    np.testing.assert_array_equal(default.asnumpy(), np.ones((2, 3), dtype=np.float32))
    other = ms.mint.ones((2, 3), dtype=ms.int32)
    assert other.dtype == ms.int32
    np.testing.assert_array_equal(other.asnumpy(), np.ones((2, 3), dtype=np.int32))
