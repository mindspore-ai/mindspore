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
"""gelu op test case"""
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import mint, ops, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate random input data for testing"""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-10, 10, shape).astype(dtype)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input data with special values for operator testing"""
    if special_type == "inf":
        x = np.random.uniform(-1, 1, shape).astype(dtype)
        x.flat[::5] = np.inf
        x.flat[1::5] = -np.inf
        return x
    if special_type == "nan":
        x = np.random.uniform(-1, 1, shape).astype(dtype)
        x.flat[2::5] = np.nan
        return x
    return generate_random_input(shape, dtype)


def gelu_forward_func(x, approximate='none', interface='functional'):
    """Forward function for gelu"""
    if interface == 'functional':
        return mint.nn.functional.gelu(x, approximate=approximate)
    net = mint.nn.GELU(approximate=approximate)
    return net(x)


def gelu_backward_func(x, approximate='none', interface='functional'):
    """Backward function for gelu"""
    return ops.grad(gelu_forward_func, (0,))(x, approximate, interface)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('approximate', ['none', 'tanh'])
def test_gelu_std(mode, approximate):
    """
    Feature: Standard forward and backward features
    Description: Test standard forward and backward functionality of gelu
    Expectation: Expect correct result consistent with PyTorch
    """
    x_np = generate_random_input((2, 3, 4), np.float32)
    x_ms = ms.Tensor(x_np)
    x_pt = torch.tensor(x_np, requires_grad=True)

    expect = torch.nn.functional.gelu(x_pt, approximate=approximate)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = gelu_forward_func(x_ms, approximate)
        output_grad = gelu_backward_func(x_ms, approximate)
    else:
        output = (jit(gelu_forward_func, backend="ms_backend", jit_level="O0"))(x_ms, approximate)
        output_grad = (jit(gelu_backward_func, backend="ms_backend", jit_level="O0"))(x_ms, approximate)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad_output = torch.ones_like(expect)
    expect.backward(grad_output)
    expect_grad = x_pt.grad
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [ms.float32, ms.float64, ms.bfloat16])
@pytest.mark.parametrize('approximate', ['none', 'tanh'])
@pytest.mark.parametrize('interface', ['functional', 'nn'])
def test_gelu_dtype_coverage(mode, dtype, approximate, interface):
    """
    Feature: Data type coverage test
    Description: Test gelu with various data types
    Expectation: Results match PyTorch implementation
    """
    ms_to_torch_dtype = {
        ms.float32: torch.float32,
        ms.float64: torch.float64,
        ms.bfloat16: torch.bfloat16
    }

    x_np = generate_random_input((3, 3), np.float32 if dtype == ms.bfloat16 else ms.dtype_to_nptype(dtype))
    x_ms = ms.Tensor(x_np, dtype=dtype)
    x_pt = torch.tensor(x_np, dtype=ms_to_torch_dtype[dtype], requires_grad=True)

    expect = torch.nn.functional.gelu(x_pt, approximate=approximate)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = gelu_forward_func(x_ms, approximate, interface)
        output_grad = gelu_backward_func(x_ms, approximate, interface)
    else:
        output = (jit(gelu_forward_func, backend="ms_backend", jit_level="O0"))(x_ms, approximate, interface)
        output_grad = (jit(gelu_backward_func, backend="ms_backend", jit_level="O0"))(x_ms, approximate, interface)

    if dtype == ms.bfloat16:
        allclose_nparray(expect.detach().to(torch.float32).numpy(),
                         output.astype(ms.float32).asnumpy(), equal_nan=True)
        grad_output = torch.ones_like(expect)
        expect.backward(grad_output)
        expect_grad = x_pt.grad
        allclose_nparray(expect_grad.detach().to(torch.float32).numpy(),
                         output_grad.astype(ms.float32).asnumpy(), equal_nan=True)
    else:
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
        grad_output = torch.ones_like(expect)
        expect.backward(grad_output)
        expect_grad = x_pt.grad
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (), (1,), (5,), (3, 4), (2, 3, 4),
    (2, 2, 3, 4), (2, 2, 2, 3, 4), (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4), (2, 1, 2, 1, 2, 2, 3, 4)
])
@pytest.mark.parametrize('interface', ['functional', 'nn'])
def test_gelu_dimensions(mode, shape, interface):
    """
    Feature: Dimension coverage test
    Description: Test gelu with 0D to 8D inputs
    Expectation: Results match PyTorch implementation
    """
    x_np = generate_random_input(shape, np.float32)
    x_ms = ms.Tensor(x_np)
    x_pt = torch.tensor(x_np, requires_grad=True)

    expect = torch.nn.functional.gelu(x_pt)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = gelu_forward_func(x_ms, interface=interface)
        output_grad = gelu_backward_func(x_ms, interface=interface)
    else:
        output = (jit(gelu_forward_func, backend="ms_backend", jit_level="O0"))(x_ms, interface=interface)
        output_grad = (jit(gelu_backward_func, backend="ms_backend", jit_level="O0"))(x_ms, interface=interface)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad_output = torch.ones_like(expect)
    expect.backward(grad_output)
    expect_grad = x_pt.grad
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan'])
@pytest.mark.parametrize('interface', ['functional', 'nn'])
def test_gelu_special_values(mode, special_type, interface):
    """
    Feature: Special value handling test
    Description: Test gelu with inf and nan values
    Expectation: Results match PyTorch implementation
    """
    x_np = generate_special_input((2, 3, 4), np.float32, special_type)
    x_ms = ms.Tensor(x_np)
    x_pt = torch.tensor(x_np, requires_grad=True)

    expect = torch.nn.functional.gelu(x_pt)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = gelu_forward_func(x_ms, interface=interface)
        output_grad = gelu_backward_func(x_ms, interface=interface)
    else:
        output = (jit(gelu_forward_func, backend="ms_backend", jit_level="O0"))(x_ms, interface=interface)
        output_grad = (jit(gelu_backward_func, backend="ms_backend", jit_level="O0"))(x_ms, interface=interface)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad_output = torch.ones_like(expect)
    expect.backward(grad_output)
    expect_grad = x_pt.grad
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('interface', ['functional', 'nn'])
def test_gelu_empty_tensor(mode, interface):
    """
    Feature: Empty tensor handling test
    Description: Test gelu with empty tensor input
    Expectation: Results match PyTorch implementation
    """
    shape = (0, 3, 4)
    x_np = generate_random_input(shape, np.float32)
    x_ms = ms.Tensor(x_np)
    x_pt = torch.tensor(x_np, requires_grad=True)

    expect = torch.nn.functional.gelu(x_pt)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = gelu_forward_func(x_ms, interface=interface)
        output_grad = gelu_backward_func(x_ms, interface=interface)
    else:
        output = (jit(gelu_forward_func, backend="ms_backend", jit_level="O0"))(x_ms, interface=interface)
        output_grad = (jit(gelu_backward_func, backend="ms_backend", jit_level="O0"))(x_ms, interface=interface)

    assert output.shape == expect.shape
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad_output = torch.ones_like(expect)
    expect.backward(grad_output)
    expect_grad = x_pt.grad
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('interface', ['functional', 'nn'])
def test_gelu_non_contiguous(mode, interface):
    """
    Feature: Non-contiguous tensor support test
    Description: Test gelu with non-contiguous tensor input
    Expectation: Results match PyTorch implementation
    """
    x_np = generate_random_input((2, 3, 4), np.float32)
    x_ms = mint.transpose(ms.Tensor(x_np), 0, 1)

    # Force PyTorch to use contiguous calculation to match the SLEEF path used in kernel
    x_pt_base = torch.tensor(x_np, requires_grad=True)
    x_pt = x_pt_base.transpose(0, 1)
    expect = torch.nn.functional.gelu(x_pt.contiguous())

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = gelu_forward_func(x_ms, interface=interface)
        output_grad = gelu_backward_func(x_ms, interface=interface)
    else:
        output = (jit(gelu_forward_func, backend="ms_backend", jit_level="O0"))(x_ms, interface=interface)
        output_grad = (jit(gelu_backward_func, backend="ms_backend", jit_level="O0"))(x_ms, interface=interface)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad_output = torch.ones_like(expect)
    expect.backward(grad_output)
    # Transpose the PyTorch gradient back to match MindSpore's output shape (3, 2, 4)
    expect_grad = x_pt_base.grad.transpose(0, 1)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_gelu_vmap(mode):
    """
    Feature: vmap support test
    Description: Test gelu with vmap
    Expectation: Results match manual batching
    """
    def gelu_func(x):
        return mint.nn.functional.gelu(x)

    x_np = generate_random_input((8, 2, 3), np.float32)
    x_ms = ms.Tensor(x_np)

    if mode == 'pynative':
        single_gelu = gelu_func
        single_gelu_grad = ops.grad(gelu_func)
    else:
        single_gelu = jit(gelu_func, backend="ms_backend", jit_level="O0")
        single_gelu_grad = jit(ops.grad(gelu_func), backend="ms_backend", jit_level="O0")

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        vmap_gelu = ops.vmap(gelu_func, in_axes=0, out_axes=0)
        output = vmap_gelu(x_ms)

        vmap_grad_gelu = ops.vmap(ops.grad(gelu_func), in_axes=0, out_axes=0)
        output_grad = vmap_grad_gelu(x_ms)
    else:
        vmap_gelu = ops.vmap(gelu_func, in_axes=0, out_axes=0)
        output = (jit(vmap_gelu, backend="ms_backend", jit_level="O0"))(x_ms)

        vmap_grad_gelu = ops.vmap(ops.grad(gelu_func), in_axes=0, out_axes=0)
        output_grad = (jit(vmap_grad_gelu, backend="ms_backend", jit_level="O0"))(x_ms)

    expect = ops.stack([single_gelu(x_ms[i]) for i in range(x_ms.shape[0])])
    allclose_nparray(expect.asnumpy(), output.asnumpy(), equal_nan=True)

    expect_grad = ops.stack([single_gelu_grad(x_ms[i]) for i in range(x_ms.shape[0])])
    allclose_nparray(expect_grad.asnumpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_gelu_dynamic_shape(mode):
    """
    Feature: Dynamic shape support test
    Description: Test gelu with dynamic shape
    Expectation: Results match static shape
    """
    x_np = generate_random_input((2, 3), np.float32)
    x_ms = ms.Tensor(x_np)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    @jit(input_signature=(ms.Tensor(shape=[None, None], dtype=ms.float32),))
    def forward_func(x):
        return mint.nn.functional.gelu(x)

    def gelu_to_grad(x):
        return mint.nn.functional.gelu(x, approximate='none')

    @jit(input_signature=(ms.Tensor(shape=[None, None], dtype=ms.float32),))
    def backward_func(x):
        return ops.grad(gelu_to_grad)(x)

    output = forward_func(x_ms)
    output_grad = backward_func(x_ms)

    x_pt = torch.tensor(x_np, requires_grad=True)
    expect = torch.nn.functional.gelu(x_pt)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad_output = torch.ones_like(expect)
    expect.backward(grad_output)
    expect_grad = x_pt.grad
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('approximate', ['none', 'tanh'])
def test_gelu_nn_module(mode, approximate):
    """
    Feature: nn.GELU module test
    Description: Test mint.nn.GELU module functionality
    Expectation: Proper functionality and correct results
    """
    x_np = generate_random_input((2, 3), np.float32)
    x_ms = ms.Tensor(x_np)
    x_pt = torch.tensor(x_np, requires_grad=True)

    ms_gelu = mint.nn.GELU(approximate=approximate)
    pt_gelu = torch.nn.GELU(approximate=approximate)

    expect = pt_gelu(x_pt)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = ms_gelu(x_ms)
        output_grad = gelu_backward_func(x_ms, approximate, interface='nn')
    else:
        output = (jit(ms_gelu.construct, backend="ms_backend", jit_level="O0"))(x_ms)
        output_grad = (jit(gelu_backward_func, backend="ms_backend", jit_level="O0"))(x_ms, approximate, interface='nn')

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad_output = torch.ones_like(expect)
    expect.backward(grad_output)
    expect_grad = x_pt.grad
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)
