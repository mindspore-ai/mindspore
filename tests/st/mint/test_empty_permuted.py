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
"""Storage contracts for mint.empty_permuted; uninitialized values are never compared."""
import itertools
import math

import numpy as np
import pytest
import mindspore as ms
from mindspore import mint
from mindspore.ops.auto_generate import as_strided
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=512)
@pytest.mark.parametrize('shape', [(), (2,), (2, 3, 5), (2, 0, 3), (1, 2, 1), (2, 3, 2, 4)])
def test_empty_permuted_storage(shape):
    """
    Feature: mint.empty_permuted.
    Description: Write through physical storage and check every logical element for every permutation.
    Expectation: Correct shape, stride and actual storage order, including scalar and empty tensors.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    for layout in itertools.permutations(range(len(shape))):
        output = mint.empty_permuted(shape, layout, dtype=ms.float32)
        count = math.prod(shape)
        physical_shape = tuple(shape[dim] for dim in layout)
        reference = np.arange(count, dtype=np.float32).reshape(physical_shape)
        inverse = np.argsort(layout).tolist()
        expected = reference.transpose(inverse)
        expected_strides = tuple(value // reference.itemsize for value in expected.strides)
        # NumPy uses all-zero strides for empty arrays; the factory retains dense strides.
        if count:
            assert tuple(output.stride()) == expected_strides
            linear = as_strided(output, (count,), (1,))
            linear.copy_(ms.Tensor(np.arange(count, dtype=np.float32)))
            np.testing.assert_array_equal(output.asnumpy(), expected)
        else:
            expected_stride = [0] * len(shape)
            step = 1
            for dim in reversed(layout):
                expected_stride[dim] = step
                step *= max(shape[dim], 1)
            assert tuple(output.stride()) == tuple(expected_stride)
        assert output.shape == shape
        assert output.dtype == ms.float32


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=512)
@pytest.mark.parametrize('dtype', [ms.bool_, ms.uint8, ms.int8, ms.int16, ms.int32, ms.int64,
                                   ms.float16, ms.bfloat16, ms.float32, ms.float64,
                                   ms.complex64, ms.complex128])
def test_empty_permuted_dtype(dtype):
    """
    Feature: mint.empty_permuted.
    Description: Check output metadata for every supported native factory dtype.
    Expectation: Requested dtype and inverse physical strides are retained.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    output = mint.empty_permuted([2, 3, 5], [1, 2, 0], dtype=dtype, pin_memory=None)
    ms.runtime.synchronize()
    assert output.dtype == dtype
    assert output.shape == (2, 3, 5)
    assert tuple(output.stride()) == (1, 10, 2)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=512)
@pytest.mark.parametrize('shape,layout,error', [
    ((2, 3), (0,), RuntimeError), ((2, 3), (0, 0), RuntimeError),
    ((2, 3), (-1, 0), RuntimeError), ((2, 3), (0, 2), RuntimeError),
    ((-1, 3), (1, 0), ValueError), ((True, 3), (0, 1), TypeError),
    ((2, 3), (True, False), TypeError), ((2.0, 3), (0, 1), TypeError),
    (2, (0,), TypeError), ((2, 3), None, TypeError)])
def test_empty_permuted_invalid(shape, layout, error):
    """
    Feature: mint.empty_permuted.
    Description: Validate malformed logical dimensions and physical layouts.
    Expectation: Invalid input is rejected before exposing a tensor view.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    with pytest.raises(error):
        mint.empty_permuted(shape, layout)
        ms.runtime.synchronize()
