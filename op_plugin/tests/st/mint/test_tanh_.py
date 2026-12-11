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
"""tanh_ op test case"""
# pylint: disable=unused-variable
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import jit, mint, vmap

from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate random input data."""
    return np.random.uniform(-5, 5, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input data with special values."""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x.flat[0] = np.inf
        x.flat[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x.flat[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e2, 1e3, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-6, 1e-6, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def generate_ones_grad(shape, dtype):
    """Generate gradient input with all ones."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x):
    """Generate expected forward output using PyTorch."""
    x = x * 1
    x.tanh_()
    return x


def generate_expect_backward_output(x, grad):
    """Generate expected backward output using PyTorch."""
    x_leaf = x.detach().requires_grad_(True)
    out = torch.tanh_(x_leaf * 1)
    out.backward(grad)
    return x_leaf.grad


def tanh__forward_func(x):
    """MindSpore forward function wrapper."""
    x = x * 1
    return x.tanh_()


def tanh__backward_func(x):
    """MindSpore backward function wrapper."""
    return ms.grad(tanh__forward_func, (0,))(x)


KBK_TANH_INPLACE_FORWARD = jit(tanh__forward_func, backend="ms_backend", jit_level="O0")
KBK_TANH_INPLACE_BACKWARD = jit(tanh__backward_func, backend="ms_backend", jit_level="O0")


def tanh__forward(mode, x):
    """tanh_ forward wrapper."""
    if mode == 'pynative':
        return tanh__forward_func(x)
    return KBK_TANH_INPLACE_FORWARD(x)


def tanh__backward(mode, x):
    """tanh_ backward wrapper."""
    if mode == 'pynative':
        return tanh__backward_func(x)
    return KBK_TANH_INPLACE_BACKWARD(x)


def set_mode(mode):
    """Set MindSpore execution mode."""
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tanh__std(mode):
    """
    Feature: standard forward and backward for tanh_.
    Description: test Tensor.tanh_ with float32 input.
    Expectation: match PyTorch exactly.
    """
    set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.tensor(x))
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.tensor(x), torch.tensor(grad))
    output = tanh__forward(mode, ms.Tensor(x))
    output_grad = tanh__backward(mode, ms.Tensor(x))
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
def test_tanh__dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for tanh_.
    Description: test Tensor.tanh_ with float16/float32/float64.
    Expectation: match PyTorch exactly.
    """
    set_mode(mode)
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    x = generate_random_input((3, 3), dtype)
    torch_x = torch.tensor(x, dtype=torch_dtype_map[dtype])
    expect = generate_expect_forward_output(torch_x)
    output = tanh__forward(mode, ms.Tensor(x))
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if dtype in (np.float32, np.float64):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))
        output_grad = tanh__backward(mode, ms.Tensor(x))
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),  # 0D
    (1,),  # 1D
    (2, 3),  # 2D
    (2, 3, 4),  # 3D
    (2, 2, 3, 4),  # 4D
    (2, 2, 2, 3, 4),  # 5D
    (2, 1, 2, 2, 3, 4),  # 6D
    (1, 2, 1, 2, 2, 3, 4),  # 7D
    (2, 1, 2, 1, 2, 2, 3, 4),  # 8D
])
def test_tanh__dimensions(mode, shape):
    """
    Feature: dimension coverage for tanh_.
    Description: test Tensor.tanh_ with 0D to 8D inputs.
    Expectation: match PyTorch exactly.
    """
    set_mode(mode)
    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))
    output = tanh__forward(mode, ms.Tensor(x))
    output_grad = tanh__backward(mode, ms.Tensor(x))
    assert output.shape == expect.shape
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'zero', 'large', 'small'])
def test_tanh__special_values(mode, special_type):
    """
    Feature: special value handling for tanh_.
    Description: test Tensor.tanh_ with inf/nan/zero/large/small.
    Expectation: match PyTorch exactly.
    """
    set_mode(mode)
    x = generate_special_input((2, 3, 4), np.float32, special_type)
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))
    output = tanh__forward(mode, ms.Tensor(x))
    output_grad = tanh__backward(mode, ms.Tensor(x))
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tanh__empty_tensor(mode):
    """
    Feature: empty tensor handling for tanh_.
    Description: test Tensor.tanh_ with empty tensor inputs.
    Expectation: match PyTorch exactly.
    """
    set_mode(mode)
    for shape in [(0,), (2, 0), (0, 3, 4)]:
        x = generate_random_input(shape, np.float32)
        torch_x = torch.tensor(x, dtype=torch.float32)
        expect = generate_expect_forward_output(torch_x)
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))
        output = tanh__forward(mode, ms.Tensor(x))
        output_grad = tanh__backward(mode, ms.Tensor(x))
        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tanh__non_contiguous(mode):
    """
    Feature: non-contiguous input support for tanh_.
    Description: test Tensor.tanh_ with non-contiguous tensor input.
    Expectation: match PyTorch exactly.
    """
    set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()
    expect = generate_expect_forward_output(pt_x)
    # Preserve the non-contiguous layout of the upstream grad so PyTorch and
    # MindSpore run the same backward path bit-for-bit.
    expect_grad = generate_expect_backward_output(pt_x, torch.ones_like(expect))

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()
    output = tanh__forward(mode, ms_x)
    output_grad = tanh__backward(mode, ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=2e-5, atol=1e-6, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=2e-5, atol=1e-6, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_tanh__dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and dynamic rank support for tanh_.
    Description: test Tensor.tanh_ with multiple dynamic-shape-like inputs.
    Expectation: match PyTorch exactly.
    """
    set_mode(mode)
    base_shapes = [
        (None, 3),
        (5, None),
        (None, None),
        (2, None, 4),
    ]
    if has_dynamic_rank:
        base_shapes.extend([
            (None,),
            (3, None, None, 2),
        ])

    for dynamic_shape in base_shapes:
        concrete_shape = tuple(np.random.randint(1, 11) if dim is None else dim for dim in dynamic_shape)
        x = generate_random_input(concrete_shape, np.float32)
        torch_x = torch.tensor(x, dtype=torch.float32)
        expect = generate_expect_forward_output(torch_x)
        grad = generate_ones_grad(concrete_shape, np.float32)
        expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))
        output = tanh__forward(mode, ms.Tensor(x))
        output_grad = tanh__backward(mode, ms.Tensor(x))
        assert output.shape == concrete_shape
        assert output_grad.shape == concrete_shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tanh__bf16(mode):
    """
    Feature: bf16 support for tanh_.
    Description: test Tensor.tanh_ with bfloat16 input.
    Expectation: match PyTorch exactly after cast to float32.
    """
    set_mode(mode)
    x = generate_random_input((3, 3), np.float32)
    ms_x = ms.Tensor(x, dtype=ms.bfloat16)
    pt_x = torch.tensor(x, dtype=torch.bfloat16)
    expect = generate_expect_forward_output(pt_x).to(torch.float32)
    output = tanh__forward(mode, ms_x).astype(ms.float32)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = ms.Tensor(np.ones(expect.shape, dtype=np.float32), dtype=ms.bfloat16)
    pt_grad = torch.tensor(grad.asnumpy().astype(np.float32), dtype=torch.bfloat16)
    expect_grad = generate_expect_backward_output(pt_x, pt_grad).to(torch.float32)
    output_grad = tanh__backward(mode, ms_x).astype(ms.float32)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_tanh__vmap(mode, batch_size):
    """
    Feature: vmap support for tanh_.
    Description: test Tensor.tanh_ with vmap over batch dimension.
    Expectation: match PyTorch exactly.
    """
    # ValueError: vmap currently not support the side effect op: InplaceTanh
    pytest.skip("Vmap currently not support the side effect op: InplaceTanh")

    set_mode(mode)
    x = generate_random_input((batch_size, 3, 4), np.float32)

    # forward
    def tanh_forward_vmap_ms_func(x):
        return x.tanh_()

    if mode == 'pynative':
        tanh_forward_vmap_ms = vmap(tanh_forward_vmap_ms_func, in_axes=0, out_axes=0)
    else:
        tanh_forward_vmap_ms = jit(
            vmap(tanh_forward_vmap_ms_func, in_axes=0, out_axes=0),
            backend="ms_backend",
            jit_level="O0"
        )

    def tanh_forward_vmap_pt_func(x):
        return x.clone().tanh_()

    tanh_forward_vmap_pt = torch.vmap(tanh_forward_vmap_pt_func, in_dims=0)

    output_ms = tanh_forward_vmap_ms(ms.Tensor(x))
    output_pt = tanh_forward_vmap_pt(torch.tensor(x, dtype=torch.float32))
    allclose_nparray(output_pt.detach().numpy(), output_ms.asnumpy(), equal_nan=True)

    # backward
    def tanh_forward_single(x):
        return x.tanh_()

    grad_fn = ms.grad(tanh_forward_single, (0,))
    if mode == 'pynative':
        vmap_grad_fn = vmap(grad_fn, in_axes=0, out_axes=0)
    else:
        vmap_grad_fn = jit(
            vmap(grad_fn, in_axes=0, out_axes=0),
            backend="ms_backend",
            jit_level="O0"
        )
    output_grad_ms = vmap_grad_fn(ms.Tensor(x))

    # PyTorch expected grad
    torch_x = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    grad = generate_ones_grad((batch_size, 3, 4), np.float32)
    output_pt_for_grad = torch.tanh(torch_x)
    output_pt_for_grad.backward(torch.tensor(grad, dtype=torch.float32))
    expect_grad = torch_x.grad

    allclose_nparray(expect_grad.detach().numpy(), output_grad_ms.asnumpy(), equal_nan=True)
