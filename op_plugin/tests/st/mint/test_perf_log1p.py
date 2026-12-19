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

"""log1p op performance test case"""
# pylint: disable=unused-variable
import time
import numpy as np
import mindspore as ms
from mindspore import mint, ops
from tests.utils.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    """Generate test data for log1p (x > -1)."""
    if np.issubdtype(dtype, np.complexfloating):
        # For complex types, generate real and imaginary parts > -1
        real_part = np.random.uniform(-0.9, 10, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(-0.9, 10, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        # For integer types (all values > -1 by using non-negative integers)
        return np.random.randint(0, 100, shape).astype(dtype)
    # For floating types, ensure x > -1
    return np.random.uniform(-0.9, 10, shape).astype(dtype)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_perf_log1p():
    """
    Feature: Performance test for log1p operator
    Description: Test log1p performance with large tensors
    Expectation: Execution completes within reasonable time
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Test shape: large tensor
    shape = (1000, 1000)
    dtype = np.float32

    # Generate input
    x = generate_random_input(shape, dtype)
    ms_x = ms.Tensor(x)

    # Warmup
    for _ in range(5):
        _ = mint.log1p(ms_x)

    # Sync before timing
    if ms.context.get_context("device_target") == "CPU":
        ops.sync()

    # Performance test
    start_time = time.time()
    iterations = 100
    for _ in range(iterations):
        output = mint.log1p(ms_x)

    # Sync after computation
    if ms.context.get_context("device_target") == "CPU":
        ops.sync()

    end_time = time.time()
    avg_time = (end_time - start_time) / iterations
    print(f"Average time for log1p on {shape} tensor: {avg_time * 1000:.3f} ms")

    # Basic correctness check
    assert output.shape == shape
    assert output.dtype == ms.float32
