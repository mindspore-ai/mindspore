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
"""PixelShuffle op test case"""
# pylint: disable=not-callable
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import jit, mint, ops
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate random input data for testing."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def pixel_shuffle_forward_func(input_x, upscale_factor):
    """Forward function for mint.nn.functional.pixel_shuffle."""
    return mint.nn.functional.pixel_shuffle(input_x, upscale_factor)


def pixel_shuffle_backward_func(input_x, upscale_factor):
    """Backward function for mint.nn.functional.pixel_shuffle."""
    def forward(x):
        return mint.nn.functional.pixel_shuffle(x, upscale_factor)

    return ops.grad(forward, (0,))(input_x)


KBK_PIXEL_SHUFFLE_FORWARD = jit(pixel_shuffle_forward_func, backend="ms_backend", jit_level="O0")
KBK_PIXEL_SHUFFLE_BACKWARD = jit(pixel_shuffle_backward_func, backend="ms_backend", jit_level="O0")


def set_mode(mode):
    """Set execution mode."""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def pixel_shuffle_forward(mode, input_x, upscale_factor):
    """PixelShuffle forward wrapper."""
    if mode == "pynative":
        return pixel_shuffle_forward_func(input_x, upscale_factor)
    return KBK_PIXEL_SHUFFLE_FORWARD(input_x, upscale_factor)


def pixel_shuffle_backward(mode, input_x, upscale_factor):
    """PixelShuffle backward wrapper."""
    if mode == "pynative":
        return pixel_shuffle_backward_func(input_x, upscale_factor)
    return KBK_PIXEL_SHUFFLE_BACKWARD(input_x, upscale_factor)


def compare_forward_backward(mode, input_x, upscale_factor, ms_dtype=None, torch_dtype=None):
    """Compare forward and backward results between torch and MindSpore."""
    if torch_dtype is None:
        torch_input = torch.tensor(input_x, requires_grad=True)
    else:
        torch_input = torch.tensor(input_x, dtype=torch_dtype, requires_grad=True)
    torch_out = torch.nn.functional.pixel_shuffle(torch_input, upscale_factor)
    torch_out.backward(torch.ones_like(torch_out))
    torch_grad = torch_input.grad.detach().numpy()

    if ms_dtype is None:
        ms_input = ms.Tensor(input_x)
    else:
        ms_input = ms.Tensor(input_x, dtype=ms_dtype)
    ms_out = pixel_shuffle_forward(mode, ms_input, upscale_factor)
    ms_grad = pixel_shuffle_backward(mode, ms_input, upscale_factor)

    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(torch_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_pixel_shuffle_std(mode):
    """
    Feature: Standard PixelShuffle forward and backward.
    Description: Test standard PixelShuffle functionality.
    Expectation: Results match PyTorch.
    """
    set_mode(mode)
    input_x = generate_random_input((1, 9, 4, 4), np.float32)
    compare_forward_backward(mode, input_x, upscale_factor=3)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_pixel_shuffle_dtype_coverage(mode, dtype):
    """
    Feature: Dtype coverage.
    Description: Test float32 and float64 inputs.
    Expectation: Results match PyTorch.
    """
    set_mode(mode)
    input_x = generate_random_input((2, 8, 3, 3), dtype)
    torch_dtype = torch.float32 if dtype == np.float32 else torch.float64
    ms_dtype = ms.float32 if dtype == np.float32 else ms.float64
    compare_forward_backward(mode, input_x, upscale_factor=2, ms_dtype=ms_dtype, torch_dtype=torch_dtype)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (0, 4, 2, 2),
    (2, 4, 0, 2),
    (2, 4, 2, 0),
])
def test_pixel_shuffle_empty_tensor(mode, shape):
    """
    Feature: Empty tensor handling.
    Description: Test empty inputs with valid 4D format.
    Expectation: Forward results match PyTorch.
    """
    set_mode(mode)
    input_x = np.empty(shape, dtype=np.float32)
    torch_out = torch.nn.functional.pixel_shuffle(torch.tensor(input_x), 2)
    ms_out = pixel_shuffle_forward(mode, ms.Tensor(input_x), 2)
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan'])
def test_pixel_shuffle_special_values(mode, special_type):
    """
    Feature: Special value handling.
    Description: Test inf and nan propagation.
    Expectation: Results match PyTorch.
    """
    set_mode(mode)
    input_x = generate_random_input((1, 4, 2, 2), np.float32)
    if special_type == 'inf':
        input_x[0, 0, 0, 0] = np.inf
        input_x[0, 1, 1, 1] = -np.inf
    else:
        input_x[0, 2, 0, 1] = np.nan

    compare_forward_backward(mode, input_x, upscale_factor=2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape,is_valid', [
    ((), False),
    ((4,), False),
    ((1, 4), False),
    ((4, 2, 2), True),
    ((1, 4, 2, 2), True),
    ((1, 1, 4, 2, 2), True),
    ((1, 1, 1, 4, 2, 2), True),
    ((1, 1, 1, 1, 4, 2, 2), True),
    ((1, 1, 1, 1, 1, 4, 2, 2), True),
])
def test_pixel_shuffle_dimensions_0d_to_8d(mode, shape, is_valid):
    """
    Feature: Dimension coverage.
    Description: Cover 0D-8D input dimensions.
    Expectation: Valid dimensions match torch, invalid dimensions raise in both frameworks.
    """
    set_mode(mode)
    input_x = np.array(0.5, dtype=np.float32) if shape == () else generate_random_input(shape, np.float32)

    if is_valid:
        compare_forward_backward(mode, input_x, upscale_factor=2)
    else:
        with pytest.raises((RuntimeError, ValueError)):
            _ = torch.nn.functional.pixel_shuffle(torch.tensor(input_x), 2)
        with pytest.raises((RuntimeError, ValueError)):
            _ = pixel_shuffle_forward(mode, ms.Tensor(input_x), 2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_pixel_shuffle_dynamic_shape_variants(mode):
    """
    Feature: Dynamic-shape style coverage.
    Description: Execute one test over varying valid shapes.
    Expectation: Forward/backward results match torch for all variants.
    """
    set_mode(mode)
    for shape in [(1, 4, 2, 2), (2, 4, 3, 3), (1, 1, 4, 2, 2)]:
        input_x = generate_random_input(shape, np.float32)
        compare_forward_backward(mode, input_x, upscale_factor=2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_pixel_shuffle_bf16(mode):
    """
    Feature: bf16 coverage.
    Description: Verify bf16 forward behavior.
    Expectation: Pynative forward matches torch; KBK raises unsupported-dtype error.
    """
    set_mode(mode)
    input_x = generate_random_input((1, 4, 2, 2), np.float32)
    torch_input = torch.tensor(input_x).to(torch.bfloat16)
    torch_out = torch.nn.functional.pixel_shuffle(torch_input, 2)

    ms_input = ms.Tensor(input_x, ms.bfloat16)
    if mode == 'pynative':
        ms_out = pixel_shuffle_forward(mode, ms_input, 2)
        allclose_nparray(torch_out.detach().float().numpy(), ms_out.float().asnumpy(), rtol=0, atol=0)
    else:
        with pytest.raises((RuntimeError, TypeError, ValueError)):
            _ = pixel_shuffle_forward(mode, ms_input, 2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_pixel_shuffle_non_contiguous(mode):
    """
    Feature: Non-contiguous input support.
    Description: Test non-contiguous input forward/backward against torch.
    Expectation: Results match PyTorch.
    """
    set_mode(mode)
    input_x = generate_random_input((4, 4, 4, 4), np.float32)
    upscale_factor = 2

    torch_base = torch.tensor(input_x, requires_grad=True)
    torch_input = torch_base.transpose(2, 3)
    torch_input.retain_grad()
    assert not torch_input.is_contiguous()

    torch_out = torch.nn.functional.pixel_shuffle(torch_input, upscale_factor)
    torch_out.backward(torch.ones_like(torch_out))
    torch_grad = torch_input.grad.detach().numpy()

    ms_input = mint.transpose(ms.Tensor(input_x), 2, 3)
    assert not ms_input.is_contiguous()
    ms_out = pixel_shuffle_forward(mode, ms_input, upscale_factor)
    ms_grad = pixel_shuffle_backward(mode, ms_input, upscale_factor)

    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(torch_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_pixel_shuffle_vmap(batch_size):
    """
    Feature: Vmap coverage.
    Description: Test vmap behavior for multiple batch sizes.
    Expectation: Results match per-sample torch computation.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    input_x = generate_random_input((batch_size, 4, 2, 2), np.float32)
    ms_input = ms.Tensor(input_x)

    def single_pixel_shuffle(x):
        return mint.nn.functional.pixel_shuffle(x, 2)

    ms_out = ops.vmap(single_pixel_shuffle, in_axes=0, out_axes=0)(ms_input)

    torch_out = []
    for i in range(batch_size):
        sample = torch.tensor(input_x[i])
        torch_out.append(torch.nn.functional.pixel_shuffle(sample, 2).numpy())
    torch_out = np.stack(torch_out, axis=0)

    allclose_nparray(torch_out, ms_out.asnumpy(), rtol=0, atol=0)
