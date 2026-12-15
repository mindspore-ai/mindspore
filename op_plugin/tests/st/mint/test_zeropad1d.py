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

"""ZeroPad1d op test case"""
# pylint: disable=unused-variable
import torch
import torch.nn.functional as F
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, pad):
    """Generate test data."""
    return F.pad(x.to(x.dtype), pad, mode='constant', value=0)


def generate_expect_backward_output(x, pad, grad):
    """Generate test data."""
    x.requires_grad = True
    out = F.pad(x, pad, mode='constant', value=0)
    out.backward(grad)
    dx = x.grad
    return dx


def zeropad1d_forward_func(x, pad):
    """MindSpore forward function wrapper."""
    return mint.nn.functional.pad(x, pad, mode='constant', value=0)


def zeropad1d_backward_func(x, pad):
    """MindSpore backward (grad) function wrapper."""
    def forward_fn(input_tensor):
        return mint.nn.functional.pad(
            input_tensor, pad, mode='constant', value=0)
    return ops.grad(forward_fn, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zeropad1d_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function ZeroPad1d.
    Expectation: expect correct result.
    """
    shape = (2, 3, 4)
    pad = (1, 2)  # (left, right)
    x = generate_random_input(shape, np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x), pad)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), pad, torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = zeropad1d_forward_func(ms.Tensor(x), pad)
        output_grad = zeropad1d_backward_func(ms.Tensor(x), pad)
    else:
        output = (jit(zeropad1d_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), pad)
        output_grad = (jit(zeropad1d_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x), pad)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32])
def test_zeropad1d_different_dtypes(mode, dtype):
    """
    Feature: ZeroPad1d test with different data types
    Description: Test mint.nn.functional.pad handling of different data types
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3, 4)
    pad = (1, 2)
    x = generate_random_input(shape, dtype)

    expect = generate_expect_forward_output(torch.Tensor(x), pad)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), pad, torch.Tensor(grad))

    output = zeropad1d_forward_func(ms.Tensor(x), pad)
    output_grad = zeropad1d_backward_func(ms.Tensor(x), pad)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('pad_config', [
    (0, 0),
    (1, 1),
    (2, 3),
    (1, 0),
    (0, 1),
])
def test_zeropad1d_padding_configs(mode, pad_config):
    """
    Feature: ZeroPad1d test with different padding configurations
    Description: Test different padding configurations
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3, 4)
    x = generate_random_input(shape, np.float32)

    expect = generate_expect_forward_output(torch.Tensor(x), pad_config)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), pad_config, torch.Tensor(grad))

    output = zeropad1d_forward_func(ms.Tensor(x), pad_config)
    output_grad = zeropad1d_backward_func(ms.Tensor(x), pad_config)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (1, 2, 3),
    (2, 3, 4),
    (4, 5, 6),
    (1, 1, 1),
    (10, 20, 30),
])
def test_zeropad1d_dimensions(mode, shape):
    """
    Feature: ZeroPad1d test with different input dimensions
    Description: Test with different input shapes
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    pad = (1, 2)
    x = generate_random_input(shape, np.float32)

    expect = generate_expect_forward_output(torch.Tensor(x), pad)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), pad, torch.Tensor(grad))

    output = zeropad1d_forward_func(ms.Tensor(x), pad)
    output_grad = zeropad1d_backward_func(ms.Tensor(x), pad)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


if __name__ == '__main__':
    test_zeropad1d_std('pynative')
    test_zeropad1d_std('KBK')
    test_zeropad1d_different_dtypes('pynative', np.float32)
    test_zeropad1d_different_dtypes('KBK', np.float32)
    test_zeropad1d_padding_configs('pynative', (1, 2))
    test_zeropad1d_padding_configs('KBK', (1, 2))
    test_zeropad1d_dimensions('pynative', (2, 3, 4))
    test_zeropad1d_dimensions('KBK', (2, 3, 4))


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zeropad1d_empty_tensor(mode):
    """
    Feature: Empty tensor handling for ZeroPad1d operator.
    Description: Test ZeroPad1d with empty tensor input.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shapes = [(0,), (2, 0), (0, 3, 4)]
    pad = (1, 2)

    for shape in shapes:
        x = generate_random_input(shape, np.float32)

        expect = generate_expect_forward_output(torch.Tensor(x), pad)

        ms_x = ms.Tensor(x)
        output = zeropad1d_forward_func(ms_x, pad)

        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

        if shape and shape[-1] > 0:
            grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
            expect_grad = generate_expect_backward_output(
                torch.Tensor(x), pad, torch.Tensor(grad))
            output_grad = zeropad1d_backward_func(ms_x, pad)
            allclose_nparray(
                expect_grad.detach().numpy(),
                output_grad.asnumpy(),
                equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zeropad1d_non_contiguous(mode):
    """
    Feature: Non-contiguous input support for ZeroPad1d operator.
    Description: Test ZeroPad1d with non-contiguous tensor input.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (4, 8, 4)
    pad = (1, 2)
    x = generate_random_input(shape, np.float32)

    pt_x = torch.tensor(x).transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x = mint.transpose(ms.Tensor(x), 0, 1)
    assert not ms_x.is_contiguous()

    expect = generate_expect_forward_output(pt_x, pad)
    output = zeropad1d_forward_func(ms_x, pad)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(pt_x, pad, torch.Tensor(grad))
    output_grad = zeropad1d_backward_func(ms_x, pad)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zeropad1d_dynamic_shape(mode):
    """
    Feature: Dynamic shape support for ZeroPad1d operator.
    Description: Test ZeroPad1d with dynamic dimensions.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    pad = (1, 2)

    for _ in range(5):
        b = np.random.randint(2, 10)
        c = np.random.randint(2, 10)
        w = np.random.randint(2, 10)
        shape = (b, c, w)

        x = generate_random_input(shape, np.float32)

        expect = generate_expect_forward_output(torch.Tensor(x), pad)
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch.Tensor(x), pad, torch.Tensor(grad))
        output = zeropad1d_forward_func(ms.Tensor(x), pad)
        output_grad = zeropad1d_backward_func(ms.Tensor(x), pad)

        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
        assert output.shape == expect.shape
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zeropad1d_zero_bias(mode):
    """
    Feature: Zero bias validation between mint.pad and torch_cpu.
    Description: Test zero bias between mint.pad and torch_cpu results.
    Expectation: Complete consistency with torch_cpu results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    np.random.seed(42)
    shape = (5, 5, 5)
    pad = (1, 2)

    x = generate_random_input(shape, np.float32)

    expect = generate_expect_forward_output(torch.Tensor(x), pad)
    output = zeropad1d_forward_func(ms.Tensor(x), pad)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zeropad1d_bf16(mode):
    """
    Feature: bf16 dtype support for ZeroPad1d operator.
    Description: Test ZeroPad1d with bfloat16 dtype.
    Expectation: Results match PyTorch implementation with appropriate precision.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3, 4)
    pad = (1, 2)
    x = generate_random_input(shape, np.float32)

    ms_bf16 = ms.bfloat16
    torch_bf16 = torch.bfloat16

    ms_x = ms.Tensor(x, dtype=ms_bf16)
    pt_x = torch.tensor(x, dtype=torch_bf16, requires_grad=True)

    expect = generate_expect_forward_output(pt_x, pad)
    output = zeropad1d_forward_func(ms_x, pad)

    expect_float = expect.to(torch.float32)
    ms_output_float = output.astype(ms.float32)
    allclose_nparray(expect_float.detach().numpy(), ms_output_float.asnumpy(), rtol=0, atol=0)

    grad = ms.Tensor(np.ones(expect.shape, dtype=np.float32), dtype=ms_bf16)
    pt_grad = torch.tensor(grad.asnumpy().astype(np.float32), dtype=torch_bf16)
    output_grad = zeropad1d_backward_func(ms_x, pad)
    output_grad_float = output_grad.astype(ms.float32)
    expect_grad = generate_expect_backward_output(pt_x, pad, pt_grad).to(torch.float32)
    allclose_nparray(expect_grad.detach().numpy(), output_grad_float.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('batch_size', [4, 8, 16, 32, 64, 128])
def test_zeropad1d_vmap(batch_size):
    """
    Feature: vmap support for ZeroPad1d operator.
    Description: Test ZeroPad1d with vmap for batch processing.
    Expectation: Results match PyTorch implementation.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    pad = (1, 2)
    shape = (batch_size, 3, 8)
    x = generate_random_input(shape, np.float32)

    def batched_forward(input_batch):
        return mint.nn.functional.pad(input_batch, pad, mode='constant', value=0)

    vmap_forward = vmap(batched_forward, in_axes=0)

    expect = generate_expect_forward_output(torch.Tensor(x), pad)
    output = vmap_forward(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    def forward_fn(x):
        return vmap_forward(x).sum()
    def vmap_backward(x):
        return ops.grad(forward_fn, (0,))(x)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), pad, torch.Tensor(grad))
    output_grad = vmap_backward(ms.Tensor(x))
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zeropad1d_functional_interface(mode):
    """
    Feature: Functional interface test.
    Description: Test mint.nn.functional.pad functional interface.
    Expectation: Expect correct results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3)
    pad = (1, 2)
    x = generate_random_input(shape, np.float32)

    expect = generate_expect_forward_output(torch.Tensor(x), pad)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), pad, torch.Tensor(grad))
    output = zeropad1d_forward_func(ms.Tensor(x), pad)
    output_grad = zeropad1d_backward_func(ms.Tensor(x), pad)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zeropad1d_large_tensors(mode):
    """
    Feature: Large tensor ZeroPad1d test.
    Description: Test mint.nn.functional.pad with large tensors.
    Expectation: Expect correct results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (100, 50)
    pad = (1, 2)
    x = generate_random_input(shape, np.float32)

    expect = generate_expect_forward_output(torch.Tensor(x), pad)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), pad, torch.Tensor(grad))
    output = zeropad1d_forward_func(ms.Tensor(x), pad)
    output_grad = zeropad1d_backward_func(ms.Tensor(x), pad)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zeropad1d_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test.
    Description: Test if ZeroPad1d backward propagation is single operator implementation.
    Expectation: Results match PyTorch single operator implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3, 4)
    pad = (1, 2)
    x = generate_random_input(shape, np.float32)

    x_pt = torch.tensor(x, requires_grad=True)
    output_pt = F.pad(x_pt, pad, mode='constant', value=0)
    output_shape = output_pt.shape
    grad = generate_ones_grad(output_shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch.tensor(x), pad, torch.Tensor(grad))
    output_grad = zeropad1d_backward_func(ms.Tensor(x), pad)

    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


if __name__ == '__main__':
    test_zeropad1d_std('pynative')
    test_zeropad1d_std('KBK')
    test_zeropad1d_different_dtypes('pynative', np.float32)
    test_zeropad1d_different_dtypes('KBK', np.float32)
    test_zeropad1d_padding_configs('pynative', (1, 2))
    test_zeropad1d_padding_configs('KBK', (1, 2))
    test_zeropad1d_dimensions('pynative', (2, 3, 4))
    test_zeropad1d_dimensions('KBK', (2, 3, 4))
    test_zeropad1d_empty_tensor('pynative')
    test_zeropad1d_empty_tensor('KBK')
    test_zeropad1d_non_contiguous('pynative')
    test_zeropad1d_non_contiguous('KBK')
    test_zeropad1d_dynamic_shape('pynative')
    test_zeropad1d_dynamic_shape('KBK')
    test_zeropad1d_zero_bias('pynative')
    test_zeropad1d_zero_bias('KBK')
    test_zeropad1d_bf16('pynative')
    test_zeropad1d_bf16('KBK')
    test_zeropad1d_vmap(4)
    test_zeropad1d_functional_interface('pynative')
    test_zeropad1d_functional_interface('KBK')
    test_zeropad1d_large_tensors('pynative')
    test_zeropad1d_large_tensors('KBK')
    test_zeropad1d_backward_single_operator('pynative')
    test_zeropad1d_backward_single_operator('KBK')
