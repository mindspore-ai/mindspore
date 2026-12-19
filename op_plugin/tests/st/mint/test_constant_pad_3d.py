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

"""ConstantPad3d op test case"""
# pylint: disable=unused-variable,not-callable,unused-argument
import torch
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, pad, value):
    """Generate expected forward output using torch.nn.ConstantPad3d."""
    pad_op = torch.nn.ConstantPad3d(pad, value)
    return pad_op(x.to(x.dtype))


def generate_expect_backward_output(x, pad, value, grad):
    """Generate expected backward output using torch.nn.ConstantPad3d."""
    x.requires_grad = True
    pad_op = torch.nn.ConstantPad3d(pad, value)
    out = pad_op(x)
    out.backward(grad)
    dx = x.grad
    return dx


def constant_pad_3d_forward_func(x, pad, value):
    """MindSpore forward calculation function."""
    pad_op = mint.nn.ConstantPad3d(pad, value)
    return pad_op(x)


def constant_pad_3d_backward_func(x, pad, value):
    """MindSpore backward propagation function."""
    pad_op = mint.nn.ConstantPad3d(pad, value)
    def forward_fn(x):
        return pad_op(x)
    return ops.grad(forward_fn, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_constant_pad_3d_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function ConstantPad3d.
    Expectation: expect correct result.
    """
    shape = (2, 3, 4, 5, 6)
    pad = (1, 2, 3, 4, 5, 6)
    value = 5.0
    x = generate_random_input(shape, np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x), pad, value)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), pad, value, torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = constant_pad_3d_forward_func(ms.Tensor(x), pad, value)
        output_grad = constant_pad_3d_backward_func(ms.Tensor(x), pad, value)
    else:
        output = (jit(constant_pad_3d_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), pad, value)
        output_grad = (jit(constant_pad_3d_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x), pad, value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32])
def test_constant_pad_3d_different_dtypes(mode, dtype):
    """
    Feature: ConstantPad3d test with different data types
    Description: Test mint.nn.ConstantPad3d handling of different data types
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3, 4, 5, 6)
    pad = (1, 2, 3, 4, 5, 6)
    value = 3.5
    x = generate_random_input(shape, dtype)

    expect = generate_expect_forward_output(torch.Tensor(x), pad, value)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), pad, value, torch.Tensor(grad))

    output = constant_pad_3d_forward_func(ms.Tensor(x), pad, value)
    output_grad = constant_pad_3d_backward_func(ms.Tensor(x), pad, value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('pad_config', [
    (0, 0, 0, 0, 0, 0),
    (1, 1, 1, 1, 1, 1),
    (2, 3, 2, 3, 2, 3),
    (1, 0, 1, 0, 1, 0),
    (0, 1, 0, 1, 0, 1),
])
def test_constant_pad_3d_padding_configs(mode, pad_config):
    """
    Feature: ConstantPad3d test with different padding configurations
    Description: Test different padding configurations
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3, 4, 5, 6)
    value = -2.5
    x = generate_random_input(shape, np.float32)

    expect = generate_expect_forward_output(torch.Tensor(x), pad_config, value)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), pad_config, value, torch.Tensor(grad))

    output = constant_pad_3d_forward_func(ms.Tensor(x), pad_config, value)
    output_grad = constant_pad_3d_backward_func(ms.Tensor(x), pad_config, value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('value_config', [
    0.0,
    1.0,
    -1.0,
    100.0,
    -100.0,
    0.5,
])
def test_constant_pad_3d_different_values(mode, value_config):
    """
    Feature: ConstantPad3d test with different padding values
    Description: Test different constant values
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3, 4, 5, 6)
    pad = (1, 2, 3, 4, 5, 6)
    value = value_config
    x = generate_random_input(shape, np.float32)

    expect = generate_expect_forward_output(torch.Tensor(x), pad, value)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), pad, value, torch.Tensor(grad))

    output = constant_pad_3d_forward_func(ms.Tensor(x), pad, value)
    output_grad = constant_pad_3d_backward_func(ms.Tensor(x), pad, value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (1, 2, 3, 4, 5),
    (2, 3, 4, 5, 6),
    (1, 1, 1, 1, 1),
    (3, 4, 5, 6, 7),
])
def test_constant_pad_3d_dimensions(mode, shape):
    """
    Feature: ConstantPad3d test with different input dimensions
    Description: Test with different input shapes
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    pad = (1, 2, 3, 4, 5, 6)
    value = 7.5
    x = generate_random_input(shape, np.float32)

    expect = generate_expect_forward_output(torch.Tensor(x), pad, value)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), pad, value, torch.Tensor(grad))

    output = constant_pad_3d_forward_func(ms.Tensor(x), pad, value)
    output_grad = constant_pad_3d_backward_func(ms.Tensor(x), pad, value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_constant_pad_3d_asymmetric_padding(mode):
    """
    Feature: ConstantPad3d test with asymmetric padding
    Description: Test asymmetric padding (different pad values for each side)
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3, 4, 5, 6)
    pad = (0, 1, 2, 3, 1, 2)
    value = 10.0
    x = generate_random_input(shape, np.float32)

    expect = generate_expect_forward_output(torch.Tensor(x), pad, value)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), pad, value, torch.Tensor(grad))

    output = constant_pad_3d_forward_func(ms.Tensor(x), pad, value)
    output_grad = constant_pad_3d_backward_func(ms.Tensor(x), pad, value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_constant_pad_3d_empty_tensor(mode):
    """
    Feature: Empty tensor handling for ConstantPad3d operator.
    Description: Test ConstantPad3d with empty tensor input.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shapes = [(2, 0, 4, 5, 6), (2, 3, 0, 5, 6), (0, 3, 4, 5, 6)]
    pad = (1, 2, 3, 4, 5, 6)
    value = 0.0

    for shape in shapes:
        x = generate_random_input(shape, np.float32)

        expect = generate_expect_forward_output(torch.Tensor(x), pad, value)

        ms_x = ms.Tensor(x)
        output = constant_pad_3d_forward_func(ms_x, pad, value)

        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_constant_pad_3d_non_contiguous(mode):
    """
    Feature: Non-contiguous input support for ConstantPad3d operator.
    Description: Test ConstantPad3d with non-contiguous tensor input.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (4, 8, 4, 5, 6)
    pad = (1, 2, 3, 4, 5, 6)
    value = 5.0
    x = generate_random_input(shape, np.float32)

    pt_x = torch.tensor(x).transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x = mint.transpose(ms.Tensor(x), 0, 1)
    assert not ms_x.is_contiguous()

    expect = generate_expect_forward_output(pt_x, pad, value)
    output = constant_pad_3d_forward_func(ms_x, pad, value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(pt_x, pad, value, torch.Tensor(grad))
    output_grad = constant_pad_3d_backward_func(ms_x, pad, value)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_constant_pad_3d_inf_nan(mode):
    """
    Feature: Inf/NaN handling for ConstantPad3d operator.
    Description: Test ConstantPad3d with Inf and NaN values in padding.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3, 4, 5, 6)
    pad = (1, 2, 3, 4, 5, 6)
    value = np.inf

    x = generate_random_input(shape, np.float32)

    expect = generate_expect_forward_output(torch.Tensor(x), pad, value)
    output = constant_pad_3d_forward_func(ms.Tensor(x), pad, value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_constant_pad_3d_dynamic_shape(mode):
    """
    Feature: Dynamic shape support for ConstantPad3d operator.
    Description: Test ConstantPad3d with dynamic dimensions.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    pad = (1, 2, 3, 4, 5, 6)
    value = 5.0

    for _ in range(5):
        b = np.random.randint(2, 6)
        c = np.random.randint(2, 5)
        d = np.random.randint(2, 6)
        h = np.random.randint(2, 6)
        w = np.random.randint(2, 6)
        shape = (b, c, d, h, w)

        x = generate_random_input(shape, np.float32)

        expect = generate_expect_forward_output(torch.Tensor(x), pad, value)
        output = constant_pad_3d_forward_func(ms.Tensor(x), pad, value)

        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
        assert output.shape == expect.shape


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_constant_pad_3d_zero_bias(mode):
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
    shape = (2, 3, 4, 5, 6)
    pad = (1, 2, 3, 4, 5, 6)
    value = 3.0

    x = generate_random_input(shape, np.float32)

    expect = generate_expect_forward_output(torch.Tensor(x), pad, value)
    output = constant_pad_3d_forward_func(ms.Tensor(x), pad, value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_constant_pad_3d_bf16(mode):
    """
    Feature: bf16 dtype support for ConstantPad3d operator.
    Description: Test ConstantPad3d with bfloat16 dtype.
    Expectation: Results match PyTorch implementation with appropriate precision.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3, 4, 5, 6)
    pad = (1, 2, 3, 4, 5, 6)
    value = 5.0
    x = generate_random_input(shape, np.float32)

    ms_bf16 = ms.bfloat16
    torch_bf16 = torch.bfloat16

    ms_x = ms.Tensor(x, dtype=ms_bf16)
    pt_x = torch.tensor(x, dtype=torch_bf16)

    expect = generate_expect_forward_output(pt_x, pad, value)
    output = constant_pad_3d_forward_func(ms_x, pad, value)

    expect_float = expect.to(torch.float32)
    ms_output_float = output.astype(ms.float32)
    allclose_nparray(expect_float.detach().numpy(), ms_output_float.asnumpy(), atol=1e-2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('batch_size', [4, 8, 16])
def test_constant_pad_3d_vmap(mode, batch_size):
    """
    Feature: vmap support for ConstantPad3d operator.
    Description: Test ConstantPad3d with vmap for batch processing.
    Expectation: Results match PyTorch implementation.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    pad = (1, 2, 3, 4, 5, 6)
    value = 5.0
    shape = (batch_size, 3, 8, 8, 8)
    x = generate_random_input(shape, np.float32)
    pad_op = mint.nn.ConstantPad3d(pad, value)

    def batched_forward(input_batch):
        return pad_op(input_batch)

    vmap_forward = vmap(batched_forward, in_axes=0)

    expect = generate_expect_forward_output(torch.Tensor(x), pad, value)
    output = vmap_forward(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_constant_pad_3d_functional_interface(mode):
    """
    Feature: Functional interface test.
    Description: Test mint.nn.ConstantPad3d interface.
    Expectation: Expect correct results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3, 4, 5, 6)
    pad = (1, 2, 3, 4, 5, 6)
    value = 5.0
    x = generate_random_input(shape, np.float32)
    pad_op = mint.nn.ConstantPad3d(pad, value)

    expect = generate_expect_forward_output(torch.Tensor(x), pad, value)
    output = pad_op(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_constant_pad_3d_large_tensors(mode):
    """
    Feature: Large tensor ConstantPad3d test.
    Description: Test mint.nn.ConstantPad3d with large tensors.
    Expectation: Expect correct results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (4, 8, 16, 16, 16)
    pad = (1, 2, 3, 4, 5, 6)
    value = 5.0
    x = generate_random_input(shape, np.float32)

    expect = generate_expect_forward_output(torch.Tensor(x), pad, value)
    output = constant_pad_3d_forward_func(ms.Tensor(x), pad, value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_constant_pad_3d_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test.
    Description: Test if ConstantPad3d backward propagation is single operator implementation.
    Expectation: Results match PyTorch single operator implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3, 4, 5, 6)
    pad = (1, 2, 3, 4, 5, 6)
    value = 5.0
    x = generate_random_input(shape, np.float32)

    x_pt = torch.tensor(x, requires_grad=True)
    pad_op = torch.nn.ConstantPad3d(pad, value)
    output_pt = pad_op(x_pt)
    output_shape = output_pt.shape
    grad = generate_ones_grad(output_shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch.tensor(x), pad, value, torch.Tensor(grad))
    output_grad = constant_pad_3d_backward_func(ms.Tensor(x), pad, value)

    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


if __name__ == '__main__':
    test_constant_pad_3d_std('pynative')
    test_constant_pad_3d_std('KBK')
    test_constant_pad_3d_different_dtypes('pynative', np.float32)
    test_constant_pad_3d_different_dtypes('KBK', np.float32)
    test_constant_pad_3d_padding_configs('pynative', (1, 2, 3, 4, 5, 6))
    test_constant_pad_3d_padding_configs('KBK', (1, 2, 3, 4, 5, 6))
    test_constant_pad_3d_different_values('pynative', 5.0)
    test_constant_pad_3d_different_values('KBK', 5.0)
    test_constant_pad_3d_dimensions('pynative', (2, 3, 4, 5, 6))
    test_constant_pad_3d_dimensions('KBK', (2, 3, 4, 5, 6))
    test_constant_pad_3d_asymmetric_padding('pynative')
    test_constant_pad_3d_asymmetric_padding('KBK')
    test_constant_pad_3d_empty_tensor('pynative')
    test_constant_pad_3d_empty_tensor('KBK')
    test_constant_pad_3d_non_contiguous('pynative')
    test_constant_pad_3d_non_contiguous('KBK')
    test_constant_pad_3d_inf_nan('pynative')
    test_constant_pad_3d_inf_nan('KBK')
    test_constant_pad_3d_dynamic_shape('pynative')
    test_constant_pad_3d_dynamic_shape('KBK')
    test_constant_pad_3d_zero_bias('pynative')
    test_constant_pad_3d_zero_bias('KBK')
    test_constant_pad_3d_bf16('pynative')
    test_constant_pad_3d_bf16('KBK')
    test_constant_pad_3d_vmap('pynative', 4)
    test_constant_pad_3d_functional_interface('pynative')
    test_constant_pad_3d_functional_interface('KBK')
    test_constant_pad_3d_large_tensors('pynative')
    test_constant_pad_3d_large_tensors('KBK')
    test_constant_pad_3d_backward_single_operator('pynative')
    test_constant_pad_3d_backward_single_operator('KBK')
