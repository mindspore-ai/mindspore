# Copyright 2024 Huawei Technologies Co., Ltd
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
"""Tests for indexing and slicing contiguous tensor handles."""

import numpy as np
import pytest
from tests.mark_utils import arg_mark
from mindspore import Tensor, context
from mindspore.hal.contiguous_tensors_handle import combine_tensor_list_contiguous


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu'],
          level_mark='level1',
          card_mark='onecard', mem_peak=1024.00)
def test_combine_tensor_list_contiguous_ascend_gpu():
    """
    Feature: test combine tensor list contiguous
    Description: tensor list contiguous mem test
    Expectation: run success
    """
    x = Tensor(np.array([1, 2, 3]).astype(np.float32))
    y = Tensor(np.array([4, 5, 6]).astype(np.float32))
    z = x + y  # [5, 7, 9]
    e = x + y
    handle = combine_tensor_list_contiguous([z, x, y, e], True)
    assert handle[1].asnumpy() == Tensor(np.array([7]).astype(np.float32))
    assert np.allclose(handle[0: 2].asnumpy(), np.array([5, 7]).astype(np.float32))
    expect_out1 = Tensor(np.zeros(128).astype(np.float32))
    expect_out2 = Tensor(np.zeros(128).astype(np.float32))
    expect_out1[0:3] = expect_out1[0:3] + z
    assert np.allclose(handle[384:].asnumpy(), expect_out1.asnumpy())
    assert np.allclose(handle[:128].asnumpy(), expect_out1.asnumpy())
    expect_out2[1:4] = expect_out2[1:4] + x
    assert np.allclose(handle[127:255].asnumpy(), expect_out2.asnumpy())
    assert np.allclose(handle.slice_by_tensor_index(0, 1).asnumpy(), z.asnumpy())
    assert np.allclose(handle.slice_by_tensor_index(1, 2).asnumpy(), np.array([1, 2, 3]).astype(np.float32))


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level1',
          card_mark='onecard')
def test_combine_tensor_list_contiguous_cpu():
    """
    Feature: test combine tensor list contiguous
    Description: tensor list contiguous mem test
    Expectation: run success
    """
    x = Tensor(np.array([1, 2, 3]).astype(np.float32))
    y = Tensor(np.array([4, 5, 6]).astype(np.float32))
    z = x + y  # [5, 7, 9]
    e = x + y
    handle = combine_tensor_list_contiguous([z, x, y, e], True)
    assert handle[1].asnumpy() == Tensor(np.array([7]).astype(np.float32))
    assert np.allclose(handle[0: 2].asnumpy(), np.array([5, 7]).astype(np.float32))
    expect_out1 = Tensor(np.zeros(3).astype(np.float32))
    expect_out1[0:3] = expect_out1[0:3] + z
    assert np.allclose(handle[9:].asnumpy(), expect_out1.asnumpy())
    assert np.allclose(handle[:3].asnumpy(), expect_out1.asnumpy())
    assert np.allclose(handle.slice_by_tensor_index(0, 1).asnumpy(), z.asnumpy())
    assert np.allclose(handle.slice_by_tensor_index(1, 2).asnumpy(), np.array([1, 2, 3]).astype(np.float32))


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu'],
          level_mark='level1',
          card_mark='onecard', mem_peak=1024.00)
def test_combine_tensor_list_contiguous_index_oob_ascend_gpu():
    """
    Feature: test combine tensor list contiguous index boundary check on Ascend/GPU
    Description: verify integer indexing at handle_shape raises ValueError instead of OOB access
    Expectation: valid boundary index succeeds and out-of-bounds indices raise ValueError
    """
    x = Tensor(np.array([1, 2, 3]).astype(np.float32))
    y = Tensor(np.array([4, 5, 6]).astype(np.float32))
    z = x + y
    e = x + y
    handle = combine_tensor_list_contiguous([z, x, y, e], True)
    sentinel = Tensor(np.full((128,), 123456.0, dtype=np.float32)) + Tensor(np.zeros((128,), dtype=np.float32))
    handle_len = int(handle.handle_shape)

    last_elem = handle[handle_len - 1]
    assert last_elem.shape == (1,)
    assert np.allclose(last_elem.asnumpy(), np.array([0.0], dtype=np.float32))

    with pytest.raises(ValueError):
        _ = handle[handle_len]
    with pytest.raises(ValueError):
        _ = handle[handle_len + 1]
    with pytest.raises(ValueError):
        _ = handle[-1]
    with pytest.raises(ValueError):
        _ = handle[0:handle_len + 1]
    assert np.allclose(sentinel[0].asnumpy(), np.array(123456.0, dtype=np.float32))


@arg_mark(plat_marks=['cpu_linux'],
          level_mark='level1',
          card_mark='onecard')
def test_combine_tensor_list_contiguous_index_oob_cpu():
    """
    Feature: test combine tensor list contiguous index boundary check on CPU
    Description: verify integer indexing at handle_shape and fractional handle_shape tail raises ValueError
    Expectation: valid boundary index succeeds and out-of-bounds indices raise ValueError
    """
    prev_device = context.get_context('device_target')
    context.set_context(device_target='CPU')
    try:
        a = Tensor(np.arange(64, dtype=np.float32))
        b = Tensor(np.arange(64, 128, dtype=np.float32))
        handle = combine_tensor_list_contiguous([a, b], True)
        sentinel = Tensor(np.full((128,), 424242.0, dtype=np.float32)) + Tensor(np.zeros((128,), dtype=np.float32))
        handle_len = int(handle.handle_shape)
        assert handle_len == 128
        assert np.allclose(handle[handle_len - 1].asnumpy(), np.array([127.0], dtype=np.float32))

        with pytest.raises(ValueError):
            _ = handle[handle_len]
        with pytest.raises(ValueError):
            _ = handle[handle_len + 1]
        with pytest.raises(ValueError):
            _ = handle[-1]
        with pytest.raises(ValueError):
            _ = handle[0:handle_len + 1]
        assert np.allclose(sentinel[0].asnumpy(), np.array(424242.0, dtype=np.float32))

        small = Tensor(np.array([1, 2, 3], dtype=np.float32))
        small_handle = combine_tensor_list_contiguous([small], True)
        assert np.allclose(small_handle[2].asnumpy(), np.array([3.0], dtype=np.float32))
        with pytest.raises(ValueError):
            _ = small_handle[3]

        f32_tensor = Tensor(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        i8_tensor = Tensor(np.array([7], dtype=np.int8))
        mixed_handle = combine_tensor_list_contiguous([f32_tensor, i8_tensor], True)
        assert mixed_handle.total_padding_size == 13
        assert np.allclose(mixed_handle[2].asnumpy(), np.array([3.0], dtype=np.float32))
        with pytest.raises(ValueError):
            _ = mixed_handle[3]
    finally:
        context.set_context(device_target=prev_device)
