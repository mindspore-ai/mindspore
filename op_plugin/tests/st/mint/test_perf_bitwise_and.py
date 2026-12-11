# Copyright 2025 Huawei Technologies Co., Ltd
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
"""BitwiseAnd op performance test case"""
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import numpy as np
import torch
import pytest
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark

np.random.seed(12345)

def generate_random_input(shape, dtype):
    """Generate random test input data for bitwise operations"""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(0, 100, shape).astype(dtype)
    if dtype == np.bool_:
        return np.random.choice([True, False], shape).astype(dtype)
    raise ValueError(f"Unsupported dtype {dtype} for bitwise operations")


def bitwise_and_forward_perf(input1, input2):
    """Measure MindSpore bitwise_and forward performance"""
    op = mint.bitwise_and

    for _ in range(1000):
        output = op(input1, input2)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(input1, input2)
    _pynative_executor.sync()
    end = time.time()

    return end - start


def bitwise_and_expect_forward_perf(input1, input2):
    """Measure PyTorch bitwise_and forward performance"""
    op = torch.bitwise_and

    for _ in range(1000):
        output = op(input1, input2)

    start = time.time()
    for _ in range(1000):
        output = op(input1, input2)
    end = time.time()

    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_bitwise_and_perf(mode):
    """
    Feature: Standard forward performance.
    Description: Test bitwise_and op performance.
    Expectation: Expect performance to meet requirements.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input_data1 = generate_random_input(shape, np.int32)
    input_data2 = generate_random_input(shape, np.int32)

    ms_perf = bitwise_and_forward_perf(ms.Tensor(input_data1, dtype=ms.int32),
                                       ms.Tensor(input_data2, dtype=ms.int32))
    expect_perf = bitwise_and_expect_forward_perf(torch.from_numpy(input_data1), torch.from_numpy(input_data2))

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('dtype', [np.int8, np.int16, np.int32, np.int64, np.uint8, np.bool_])
def test_bitwise_and_perf_dtypes(mode, dtype):
    """
    Feature: Performance test with different data types.
    Description: Test bitwise_and op performance across supported data types.
    Expectation: Expect performance to meet requirements for all data types.
    """
    shape = (8, 8, 8, 8, 8, 8)
    input_data1 = generate_random_input(shape, dtype)
    input_data2 = generate_random_input(shape, dtype)

    dtype_map = {
        np.int8: ms.int8,
        np.int16: ms.int16,
        np.int32: ms.int32,
        np.int64: ms.int64,
        np.uint8: ms.uint8,
        np.bool_: ms.bool_,
    }
    ms_dtype = dtype_map.get(dtype, ms.int32)

    ms_perf = bitwise_and_forward_perf(ms.Tensor(input_data1, dtype=ms_dtype),
                                       ms.Tensor(input_data2, dtype=ms_dtype))
    expect_perf = bitwise_and_expect_forward_perf(torch.from_numpy(input_data1), torch.from_numpy(input_data2))

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('shape', [(100, 100), (50, 50, 50), (20, 20, 20, 20)])
def test_bitwise_and_perf_shapes(mode, shape):
    """
    Feature: Performance test with different tensor shapes.
    Description: Test bitwise_and op performance across different tensor shapes.
    Expectation: Expect performance to meet requirements for all shapes.
    """
    input_data1 = generate_random_input(shape, np.int32)
    input_data2 = generate_random_input(shape, np.int32)

    ms_perf = bitwise_and_forward_perf(ms.Tensor(input_data1, dtype=ms.int32),
                                       ms.Tensor(input_data2, dtype=ms.int32))
    expect_perf = bitwise_and_expect_forward_perf(torch.from_numpy(input_data1), torch.from_numpy(input_data2))

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_bitwise_and_perf_scalar(mode):
    """
    Feature: Performance test with scalar parameter.
    Description: Test bitwise_and op performance with scalar parameter.
    Expectation: Expect performance to meet requirements for scalar operations.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input_data = generate_random_input(shape, np.int32)
    scalar = 5

    ms_perf = bitwise_and_forward_perf(ms.Tensor(input_data, dtype=ms.int32), scalar)
    expect_perf = bitwise_and_expect_forward_perf(torch.from_numpy(input_data), scalar)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
