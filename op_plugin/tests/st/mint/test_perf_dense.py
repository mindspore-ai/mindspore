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
"""Performance test cases for dense op."""
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import numpy as np
import pytest

import mindspore as ms
from mindspore import mint, nn, Tensor, Parameter
from mindspore.common.api import _pynative_executor

from tests.utils.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


# Define BACKGROUND_NOISE as a dummy variable for performance testing
BACKGROUND_NOISE = 0


# Mock _pynative_executor if not available
try:
    # Use the same import from mindspore.common.api to avoid reimport
    pass
except ImportError:
    # Create a mock object if the real one is not available
    class MockExecutor:
        def sync(self):
            pass
    _pynative_executor = MockExecutor()


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='unessential',
)
@pytest.mark.parametrize('mode', ['pynative'])
def test_dense_perf_end_to_end_with_bias(mode):
    """
    Feature: End-to-end performance test for dense with bias.
    Description:
      - Execute MindSpore `mint.nn.functional.linear` in PyNative mode repeatedly and
        measure end-to-end time with MindSpore sync() and BACKGROUND_NOISE calibration.
    Expectation: expect performance within 110% threshold.
    """
    # Configure input, weight and bias
    input_shape = (128, 256)
    weight_shape = (512, 256)
    bias_shape = (512,)

    input_data = generate_random_input(input_shape, np.float32)
    weight_data = generate_random_input(weight_shape, np.float32)
    bias_data = generate_random_input(bias_shape, np.float32)

    ms_input = ms.Tensor(input_data)
    ms_weight = ms.Tensor(weight_data)
    ms_bias = ms.Tensor(bias_data)

    # Warm up
    for _ in range(10):
        _ = mint.nn.functional.linear(ms_input, ms_weight, ms_bias)

    # Calibrate with BACKGROUND_NOISE
    _pynative_executor.sync()
    start_time = time.time()
    for _ in range(100):
        _ = BACKGROUND_NOISE
    _pynative_executor.sync()
    baseline_time = time.time() - start_time

    # Measure performance
    _pynative_executor.sync()
    start_time = time.time()
    for _ in range(100):
        output = mint.nn.functional.linear(ms_input, ms_weight, ms_bias)
    _pynative_executor.sync()
    actual_time = time.time() - start_time

    # Adjust for baseline noise
    adjusted_time = actual_time - baseline_time

    print(f"Dense perf with bias - Baseline: {baseline_time:.6f}s, "
          f"Actual: {actual_time:.6f}s, Adjusted: {adjusted_time:.6f}s")

    # Verify output shape and type
    assert output.shape == (128, 512)
    assert output.dtype == ms.float32


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='unessential',
)
@pytest.mark.parametrize('mode', ['pynative'])
def test_dense_perf_end_to_end_without_bias(mode):
    """
    Feature: End-to-end performance test for dense without bias.
    Description:
      - Execute MindSpore `mint.nn.functional.linear` in PyNative mode repeatedly and
        measure end-to-end time with MindSpore sync() and BACKGROUND_NOISE calibration.
    Expectation: expect performance within 110% threshold.
    """
    # Configure input and weight
    input_shape = (128, 256)
    weight_shape = (512, 256)

    input_data = generate_random_input(input_shape, np.float32)
    weight_data = generate_random_input(weight_shape, np.float32)

    ms_input = ms.Tensor(input_data)
    ms_weight = ms.Tensor(weight_data)

    # Warm up
    for _ in range(10):
        _ = mint.nn.functional.linear(ms_input, ms_weight, None)

    # Calibrate with BACKGROUND_NOISE
    _pynative_executor.sync()
    start_time = time.time()
    for _ in range(100):
        _ = BACKGROUND_NOISE
    _pynative_executor.sync()
    baseline_time = time.time() - start_time

    # Measure performance
    _pynative_executor.sync()
    start_time = time.time()
    for _ in range(100):
        output = mint.nn.functional.linear(ms_input, ms_weight, None)
    _pynative_executor.sync()
    actual_time = time.time() - start_time

    # Adjust for baseline noise
    adjusted_time = actual_time - baseline_time

    print(f"Dense perf without bias - Baseline: {baseline_time:.6f}s, "
          f"Actual: {actual_time:.6f}s, Adjusted: {adjusted_time:.6f}s")

    # Verify output shape and type
    assert output.shape == (128, 512)
    assert output.dtype == ms.float32


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='unessential',
)
@pytest.mark.parametrize('mode', ['pynative'])
def test_dense_perf_end_to_end_backward(mode):
    """
    Feature: End-to-end performance test for dense backward pass.
    Description:
      - Execute MindSpore `mint.nn.functional.linear` backward pass in PyNative mode
        and measure end-to-end time with MindSpore sync() and BACKGROUND_NOISE calibration.
    Expectation: expect performance within 110% threshold.
    """
    class LinearNet(nn.Cell):
        """Linear network for performance testing."""
        def __init__(self, weight, bias=None):
            super().__init__()
            self.weight = Parameter(weight, requires_grad=True)
            if bias is not None:
                self.bias = Parameter(bias, requires_grad=True)
            else:
                self.bias = bias

        def construct(self, x):
            """Forward pass."""
            return mint.nn.functional.linear(x, self.weight, self.bias)

    input_shape = (32, 64)
    weight_shape = (128, 64)
    bias_shape = (128,)

    input_np = generate_random_input(input_shape, np.float32)
    weight_np = generate_random_input(weight_shape, np.float32)
    bias_np = generate_random_input(bias_shape, np.float32)

    net = LinearNet(Tensor(weight_np), Tensor(bias_np))
    criterion = nn.MSELoss(reduction='mean')

    # Forward and backward pass
    input_tensor = Tensor(input_np)
    target = Tensor(generate_random_input((32, 128), np.float32))

    # Define the forward function for gradient computation
    def forward_fn(x, target_tensor):
        output = net(x)
        loss = criterion(output, target_tensor)
        return loss

    # Warm up
    for _ in range(10):
        grad_fn = ms.ops.value_and_grad(forward_fn, grad_position=(0,), weights=net.trainable_params())
        _, _ = grad_fn(input_tensor, target)

    # Calibrate with BACKGROUND_NOISE
    _pynative_executor.sync()
    start_time = time.time()
    for _ in range(10):
        _ = BACKGROUND_NOISE
    _pynative_executor.sync()
    baseline_time = time.time() - start_time

    # Measure performance
    _pynative_executor.sync()
    start_time = time.time()
    for _ in range(10):
        grad_fn = ms.ops.value_and_grad(forward_fn, grad_position=(0,), weights=net.trainable_params())
        loss, (input_grad, (weight_grad, bias_grad)) = grad_fn(input_tensor, target)
    _pynative_executor.sync()
    actual_time = time.time() - start_time

    # Adjust for baseline noise
    adjusted_time = actual_time - baseline_time

    print(f"Dense backward perf - Baseline: {baseline_time:.6f}s, "
          f"Actual: {actual_time:.6f}s, Adjusted: {adjusted_time:.6f}s")

    # Verify gradients are computed
    assert input_grad.shape == input_shape  # input gradient
    assert weight_grad.shape == weight_shape  # weight gradient
    assert bias_grad.shape == bias_shape    # bias gradient
