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
""" mint.nn.Conv3d performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
from torch import nn
import numpy as np
import pytest


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.randn(*shape).astype(dtype)


def create_ms_conv3d(in_channels, out_channels, kernel_size, stride=1, padding=0):
    """Create MindSpore Conv3d module."""
    conv = mint.nn.Conv3d(
        in_channels, out_channels, kernel_size,
        stride=stride, padding=padding, bias=True, dtype=ms.float32
    )
    return conv


def create_torch_conv3d(in_channels, out_channels, kernel_size, stride=1, padding=0):
    """Create PyTorch Conv3d module."""
    conv = nn.Conv3d(
        in_channels, out_channels, kernel_size,
        stride=stride, padding=padding, bias=True, dtype=torch.float32
    )
    return conv


def sync_weights(ms_conv, torch_conv):
    """Synchronize weights between MindSpore and PyTorch conv modules."""
    weight_np = torch_conv.weight.detach().numpy()
    ms_conv.weight = ms.Parameter(ms.Tensor(weight_np), name='weight')
    if torch_conv.bias is not None:
        bias_np = torch_conv.bias.detach().numpy()
        ms_conv.bias = ms.Parameter(ms.Tensor(bias_np), name='bias')


def conv3d_forward_perf(ms_conv, input_tensor):
    """Get MindSpore Conv3d forward performance."""
    print("================shape: ", input_tensor.shape)

    # Warm-up
    for _ in range(100):
        output = ms_conv(input_tensor)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(100):
        output = ms_conv(input_tensor)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore Conv3d e2e time: {end - start}")
    return end - start


def generate_expect_forward_perf(torch_conv, input_tensor):
    """Get PyTorch Conv3d forward performance."""
    print("================shape: ", input_tensor.shape)

    # Warm-up
    for _ in range(100):
        output = torch_conv(input_tensor)

    start = time.time()
    for _ in range(100):
        output = torch_conv(input_tensor)
    end = time.time()

    print(f"PyTorch Conv3d e2e time: {end - start}")
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_nn_conv3d_perf_basic(mode):
    """
    Feature: standard forward performance for mint.nn.Conv3d.
    Description: test Conv3d performance with moderate size.
    Expectation: expect performance OK.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")

    batch, in_ch, out_ch = 4, 32, 32
    kernel_size = 3
    d, h, w = 16, 32, 32

    input_np = generate_random_input((batch, in_ch, d, h, w), np.float32)

    # Create convolutions
    torch_conv = create_torch_conv3d(in_ch, out_ch, kernel_size, padding=1)
    ms_conv = create_ms_conv3d(in_ch, out_ch, kernel_size, padding=1)
    sync_weights(ms_conv, torch_conv)

    ms_input = ms.Tensor(input_np)
    torch_input = torch.tensor(input_np, dtype=torch.float32)

    ms_perf = conv3d_forward_perf(ms_conv, ms_input)
    expect_perf = generate_expect_forward_perf(torch_conv, torch_input)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_nn_conv3d_perf_large_channels(mode):
    """
    Feature: forward performance for mint.nn.Conv3d with large channels.
    Description: test Conv3d performance with many input/output channels.
    Expectation: expect performance OK.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")

    batch, in_ch, out_ch = 2, 64, 128
    kernel_size = 3
    d, h, w = 8, 16, 16

    input_np = generate_random_input((batch, in_ch, d, h, w), np.float32)

    torch_conv = create_torch_conv3d(in_ch, out_ch, kernel_size, padding=1)
    ms_conv = create_ms_conv3d(in_ch, out_ch, kernel_size, padding=1)
    sync_weights(ms_conv, torch_conv)

    ms_input = ms.Tensor(input_np)
    torch_input = torch.tensor(input_np, dtype=torch.float32)

    ms_perf = conv3d_forward_perf(ms_conv, ms_input)
    expect_perf = generate_expect_forward_perf(torch_conv, torch_input)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_nn_conv3d_perf_large_spatial(mode):
    """
    Feature: forward performance for mint.nn.Conv3d with large spatial size.
    Description: test Conv3d performance with large depth, height and width.
    Expectation: expect performance OK.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")

    batch, in_ch, out_ch = 1, 16, 16
    kernel_size = 3
    d, h, w = 32, 64, 64

    input_np = generate_random_input((batch, in_ch, d, h, w), np.float32)

    torch_conv = create_torch_conv3d(in_ch, out_ch, kernel_size, padding=1)
    ms_conv = create_ms_conv3d(in_ch, out_ch, kernel_size, padding=1)
    sync_weights(ms_conv, torch_conv)

    ms_input = ms.Tensor(input_np)
    torch_input = torch.tensor(input_np, dtype=torch.float32)

    ms_perf = conv3d_forward_perf(ms_conv, ms_input)
    expect_perf = generate_expect_forward_perf(torch_conv, torch_input)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_nn_conv3d_perf_deep_network(mode):
    """
    Feature: forward performance for mint.nn.Conv3d with deep network.
    Description: test Conv3d performance with multiple layers.
    Expectation: expect performance OK.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")

    batch, in_ch, out_ch = 2, 32, 32
    kernel_size = 3
    d, h, w = 8, 16, 16

    input_np = generate_random_input((batch, in_ch, d, h, w), np.float32)

    # Create multiple layers
    torch_conv1 = create_torch_conv3d(in_ch, out_ch, kernel_size, padding=1)
    torch_conv2 = create_torch_conv3d(out_ch, out_ch, kernel_size, padding=1)

    ms_conv1 = create_ms_conv3d(in_ch, out_ch, kernel_size, padding=1)
    ms_conv2 = create_ms_conv3d(out_ch, out_ch, kernel_size, padding=1)

    sync_weights(ms_conv1, torch_conv1)
    sync_weights(ms_conv2, torch_conv2)

    ms_input = ms.Tensor(input_np)
    torch_input = torch.tensor(input_np, dtype=torch.float32)

    def ms_forward(x):
        x = ms_conv1(x)
        x = ms_conv2(x)
        return x

    def torch_forward(x):
        x = torch_conv1(x)
        x = torch_conv2(x)
        return x

    # Warm-up
    for _ in range(100):
        _ = ms_forward(ms_input)
        _ = torch_forward(torch_input)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(100):
        _ = ms_forward(ms_input)
    _pynative_executor.sync()
    end = time.time()
    ms_perf = end - start

    start = time.time()
    for _ in range(100):
        _ = torch_forward(torch_input)
    end = time.time()
    expect_perf = end - start

    print(f"MindSpore Conv3d (2 layers) e2e time: {ms_perf}")
    print(f"PyTorch Conv3d (2 layers) e2e time: {expect_perf}")

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
