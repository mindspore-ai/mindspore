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
""" mint.nn.ConvTranspose2d performance test case """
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


def create_ms_conv_transpose2d(in_channels, out_channels, kernel_size, stride=1, padding=0):
    """Create MindSpore ConvTranspose2d module."""
    conv = mint.nn.ConvTranspose2d(
        in_channels, out_channels, kernel_size,
        stride=stride, padding=padding, bias=True, dtype=ms.float32
    )
    return conv


def create_torch_conv_transpose2d(in_channels, out_channels, kernel_size, stride=1, padding=0):
    """Create PyTorch ConvTranspose2d module."""
    conv = nn.ConvTranspose2d(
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


def conv_transpose2d_forward_perf(ms_conv, input_tensor):
    """Get MindSpore ConvTranspose2d forward performance."""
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

    print(f"MindSpore ConvTranspose2d e2e time: {end - start}")
    return end - start


def generate_expect_forward_perf(torch_conv, input_tensor):
    """Get PyTorch ConvTranspose2d forward performance."""
    print("================shape: ", input_tensor.shape)

    # Warm-up
    for _ in range(100):
        output = torch_conv(input_tensor)

    start = time.time()
    for _ in range(100):
        output = torch_conv(input_tensor)
    end = time.time()

    print(f"PyTorch ConvTranspose2d e2e time: {end - start}")
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_nn_conv_transpose2d_perf_basic(mode):
    """
    Feature: standard forward performance for mint.nn.ConvTranspose2d.
    Description: test ConvTranspose2d performance with moderate size.
    Expectation: expect performance OK.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")

    batch, in_ch, out_ch = 8, 64, 64
    kernel_size = 3
    h, w = 32, 32

    input_np = generate_random_input((batch, in_ch, h, w), np.float32)

    # Create convolutions
    torch_conv = create_torch_conv_transpose2d(in_ch, out_ch, kernel_size, padding=1)
    ms_conv = create_ms_conv_transpose2d(in_ch, out_ch, kernel_size, padding=1)
    sync_weights(ms_conv, torch_conv)

    ms_input = ms.Tensor(input_np)
    torch_input = torch.tensor(input_np, dtype=torch.float32)

    ms_perf = conv_transpose2d_forward_perf(ms_conv, ms_input)
    expect_perf = generate_expect_forward_perf(torch_conv, torch_input)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_nn_conv_transpose2d_perf_large_channels(mode):
    """
    Feature: forward performance for mint.nn.ConvTranspose2d with large channels.
    Description: test ConvTranspose2d performance with many input/output channels.
    Expectation: expect performance OK.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")

    batch, in_ch, out_ch = 4, 128, 256
    kernel_size = 3
    h, w = 16, 16

    input_np = generate_random_input((batch, in_ch, h, w), np.float32)

    torch_conv = create_torch_conv_transpose2d(in_ch, out_ch, kernel_size, padding=1)
    ms_conv = create_ms_conv_transpose2d(in_ch, out_ch, kernel_size, padding=1)
    sync_weights(ms_conv, torch_conv)

    ms_input = ms.Tensor(input_np)
    torch_input = torch.tensor(input_np, dtype=torch.float32)

    ms_perf = conv_transpose2d_forward_perf(ms_conv, ms_input)
    expect_perf = generate_expect_forward_perf(torch_conv, torch_input)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_nn_conv_transpose2d_perf_large_spatial(mode):
    """
    Feature: forward performance for mint.nn.ConvTranspose2d with large spatial size.
    Description: test ConvTranspose2d performance with large height and width.
    Expectation: expect performance OK.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")

    batch, in_ch, out_ch = 2, 32, 32
    kernel_size = 3
    h, w = 64, 64

    input_np = generate_random_input((batch, in_ch, h, w), np.float32)

    torch_conv = create_torch_conv_transpose2d(in_ch, out_ch, kernel_size, padding=1)
    ms_conv = create_ms_conv_transpose2d(in_ch, out_ch, kernel_size, padding=1)
    sync_weights(ms_conv, torch_conv)

    ms_input = ms.Tensor(input_np)
    torch_input = torch.tensor(input_np, dtype=torch.float32)

    ms_perf = conv_transpose2d_forward_perf(ms_conv, ms_input)
    expect_perf = generate_expect_forward_perf(torch_conv, torch_input)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_nn_conv_transpose2d_perf_stride(mode):
    """
    Feature: forward performance for mint.nn.ConvTranspose2d with stride.
    Description: test ConvTranspose2d performance with stride=2 for upsampling.
    Expectation: expect performance OK.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")

    batch, in_ch, out_ch = 4, 64, 64
    kernel_size = 4
    stride = 2
    padding = 1
    h, w = 32, 32

    input_np = generate_random_input((batch, in_ch, h, w), np.float32)

    torch_conv = create_torch_conv_transpose2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding)
    ms_conv = create_ms_conv_transpose2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding)
    sync_weights(ms_conv, torch_conv)

    ms_input = ms.Tensor(input_np)
    torch_input = torch.tensor(input_np, dtype=torch.float32)

    ms_perf = conv_transpose2d_forward_perf(ms_conv, ms_input)
    expect_perf = generate_expect_forward_perf(torch_conv, torch_input)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
