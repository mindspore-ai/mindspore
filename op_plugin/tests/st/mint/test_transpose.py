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
# pylint: disable=unused-variable
"""transpose op test case (aligned with torch.transpose)."""
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, mint, vmap, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray

np.random.seed(42)


def generate_random_input(shape, dtype=np.float32):
    """Generate random input data."""
    return np.random.randn(*shape).astype(dtype)


def generate_ones_grad(shape, dtype=np.float32):
    """Generate gradient with all ones."""
    return np.ones(shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate special input data (inf, nan, zero, large, small)."""
    if special_type == 'inf':
        x = np.ones(shape, dtype=dtype)
        if x.size > 0:
            x.flat[0] = np.inf
            x.flat[-1] = -np.inf
        return x
    if special_type == 'nan':
        x = np.ones(shape, dtype=dtype)
        if x.size > 0:
            x.flat[0] = np.nan
        return x
    if special_type == 'zero':
        return np.zeros(shape, dtype=dtype)
    if special_type == 'large':
        return np.random.uniform(1e6, 1e9, size=shape).astype(dtype)
    if special_type == 'small':
        return np.random.uniform(-1e-9, 1e-9, size=shape).astype(dtype)
    return generate_random_input(shape, dtype)


def expect_forward(x, dim0, dim1):
    """Expected forward: torch.transpose."""
    return torch.transpose(x, dim0, dim1)


def expect_backward(x, dim0, dim1, grad):
    """Expected backward using PyTorch."""
    x_leaf = x.detach().clone().requires_grad_(True)
    out = torch.transpose(x_leaf, dim0, dim1)
    out.backward(torch.tensor(grad, dtype=out.dtype))
    return x_leaf.grad


def transpose_forward(mode, x, dim0, dim1):
    """Forward: mint.transpose."""
    if mode == "pynative":
        return mint.transpose(x, dim0, dim1)
    return jit(mint.transpose, backend="ms_backend", jit_level="O0")(x, dim0, dim1)


def _transpose_backward_impl(x, dim0, dim1, grad_out):
    """Backward impl: grad of (transpose(x) * grad_out).sum() w.r.t. x."""
    def loss(x_in):
        return (mint.transpose(x_in, dim0, dim1) * grad_out).sum()
    return ops.grad(loss, (0,))(x)


def transpose_backward(mode, x, dim0, dim1, grad_out):
    """Backward: grad of (transpose(x) * grad_out).sum() w.r.t. x."""
    if mode == "pynative":
        return _transpose_backward_impl(x, dim0, dim1, grad_out)
    return jit(_transpose_backward_impl, backend="ms_backend", jit_level="O0")(x, dim0, dim1, grad_out)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_transpose_std(mode):
    """
    Feature: standard forward and backward for transpose.
    Description: input shape (2,3,4), dim0=0, dim1=1, pynative and KBK mode.
    Expectation: results match PyTorch transpose.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x_np = generate_random_input((2, 3, 4))
    dim0, dim1 = 0, 1
    pt_x = torch.tensor(x_np)
    expect = expect_forward(pt_x, dim0, dim1)
    grad_np = generate_ones_grad(expect.shape)
    expect_grad = expect_backward(pt_x, dim0, dim1, grad_np)
    ms_x = ms.Tensor(x_np)
    ms_grad = ms.Tensor(grad_np)
    output = transpose_forward(mode, ms_x, dim0, dim1)
    output_grad = transpose_backward(mode, ms_x, dim0, dim1, ms_grad)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape,dim0,dim1', [
    ((4, 8), 0, 1),
    ((4, 8, 16), 0, 2),
    ((2, 3, 4, 5), 1, 3),
])
def test_transpose_shapes(mode, shape, dim0, dim1):
    """
    Feature: transpose with various shapes and dim pairs.
    Description: parametrized shapes (4,8), (4,8,16), (2,3,4,5) and dim pairs, pynative and KBK.
    Expectation: results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x_np = generate_random_input(shape)
    pt_x = torch.tensor(x_np)
    expect = expect_forward(pt_x, dim0, dim1)
    grad_np = generate_ones_grad(expect.shape)
    expect_grad = expect_backward(pt_x, dim0, dim1, grad_np)
    ms_x = ms.Tensor(x_np)
    ms_grad = ms.Tensor(grad_np)
    output = transpose_forward(mode, ms_x, dim0, dim1)
    output_grad = transpose_backward(mode, ms_x, dim0, dim1, ms_grad)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float16])
def test_transpose_dtype(mode, dtype):
    """
    Feature: transpose dtype coverage.
    Description: float32 and float16 input, shape (2,4,6), dim0=0 dim1=1, pynative and KBK.
    Expectation: results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    torch_dtype = torch.float32 if dtype == np.float32 else torch.float16
    x_np = generate_random_input((2, 4, 6)).astype(dtype)
    pt_x = torch.tensor(x_np, dtype=torch_dtype)
    expect = expect_forward(pt_x, 0, 1)
    grad_np = generate_ones_grad(expect.shape, dtype)
    expect_grad = expect_backward(pt_x, 0, 1, grad_np)
    ms_x = ms.Tensor(x_np)
    ms_grad = ms.Tensor(grad_np)
    output = transpose_forward(mode, ms_x, 0, 1)
    output_grad = transpose_backward(mode, ms_x, 0, 1, ms_grad)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_transpose_negative_dims(mode):
    """
    Feature: transpose with negative dim indices.
    Description: input shape (2,3,4), dim0=-1 dim1=-2, pynative and KBK.
    Expectation: results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x_np = generate_random_input((2, 3, 4))
    pt_x = torch.tensor(x_np)
    expect = expect_forward(pt_x, -1, -2)
    grad_np = generate_ones_grad(expect.shape)
    expect_grad = expect_backward(pt_x, -1, -2, grad_np)
    ms_x = ms.Tensor(x_np)
    ms_grad = ms.Tensor(grad_np)
    output = transpose_forward(mode, ms_x, -1, -2)
    output_grad = transpose_backward(mode, ms_x, -1, -2, ms_grad)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_transpose_non_contiguous(mode):
    """
    Feature: non-contiguous input support for transpose.
    Description: build non-contiguous tensor with mint.transpose(0,1), then transpose(0,2), pynative and KBK.
    Expectation: results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((2, 3, 4))
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()
    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()
    expect = expect_forward(pt_x, 0, 2)
    grad_np = generate_ones_grad(expect.shape)
    expect_grad = expect_backward(pt_x, 0, 2, grad_np)
    ms_grad = ms.Tensor(grad_np)
    output = transpose_forward(mode, ms_x, 0, 2)
    output_grad = transpose_backward(mode, ms_x, 0, 2, ms_grad)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape,dim0,dim1', [
    ((2, 3), 0, 1),
    ((2, 3, 4), 0, 2),
    ((2, 2, 3, 4), 0, 3),
    ((2, 2, 2, 3, 4), 0, 4),
    ((2, 1, 2, 2, 3, 4), 0, 5),
    ((1, 2, 1, 2, 2, 3, 4), 0, 6),
    ((2, 1, 2, 1, 2, 2, 3, 4), 0, 7),
])
def test_transpose_dimensions(mode, shape, dim0, dim1):
    """
    Feature: dimension coverage for transpose (2D to 8D).
    Description: parametrized shapes from 2D to 8D and corresponding dim pairs, pynative and KBK.
    Expectation: results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x_np = generate_random_input(shape)
    pt_x = torch.tensor(x_np)
    expect = expect_forward(pt_x, dim0, dim1)
    grad_np = generate_ones_grad(expect.shape)
    expect_grad = expect_backward(pt_x, dim0, dim1, grad_np)
    ms_x = ms.Tensor(x_np)
    ms_grad = ms.Tensor(grad_np)
    output = transpose_forward(mode, ms_x, dim0, dim1)
    output_grad = transpose_backward(mode, ms_x, dim0, dim1, ms_grad)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'zero', 'large', 'small'])
def test_transpose_special_values(mode, special_type):
    """
    Feature: special value handling for transpose.
    Description: input with inf, nan, zero, large or small values, shape (2,3,4), pynative and KBK.
    Expectation: results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x_np = generate_special_input((2, 3, 4), np.float32, special_type)
    pt_x = torch.tensor(x_np)
    expect = expect_forward(pt_x, 0, 1)
    grad_np = generate_ones_grad(expect.shape)
    expect_grad = expect_backward(pt_x, 0, 1, grad_np)
    ms_x = ms.Tensor(x_np)
    ms_grad = ms.Tensor(grad_np)
    output = transpose_forward(mode, ms_x, 0, 1)
    output_grad = transpose_backward(mode, ms_x, 0, 1, ms_grad)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_transpose_empty_tensor(mode):
    """
    Feature: empty tensor handling for transpose.
    Description: shapes (0,2), (2,0), (0,3,4), dim0=0 dim1=1, pynative and KBK.
    Expectation: results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    for shape in [(0, 2), (2, 0), (0, 3, 4)]:
        x_np = np.zeros(shape, dtype=np.float32)
        pt_x = torch.tensor(x_np)
        expect = expect_forward(pt_x, 0, 1)
        grad_np = generate_ones_grad(expect.shape)
        expect_grad = expect_backward(pt_x, 0, 1, grad_np)
        ms_x = ms.Tensor(x_np)
        ms_grad = ms.Tensor(grad_np)
        output = transpose_forward(mode, ms_x, 0, 1)
        output_grad = transpose_backward(mode, ms_x, 0, 1, ms_grad)
        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_transpose_dynamic_shape(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for transpose.
    Description: dynamic shapes with None dims and optional dynamic rank, plus special value loop, pynative and KBK.
    Expectation: results match PyTorch and output shape is correct.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    base_shapes = [(None, 3), (5, None), (None, None), (2, None, 4), (None, 2, 3)]
    if has_dynamic_rank:
        base_shapes.extend([(3, None, None, 2), (2, None, 3, 4)])
    for dynamic_shape in base_shapes:
        concrete_shape = tuple(
            np.random.randint(1, 11) if d is None else d for d in dynamic_shape
        )
        if len(concrete_shape) < 2:
            continue
        dim0, dim1 = 0, len(concrete_shape) - 1
        x_np = generate_random_input(concrete_shape)
        pt_x = torch.tensor(x_np)
        expect = expect_forward(pt_x, dim0, dim1)
        grad_np = generate_ones_grad(expect.shape)
        expect_grad = expect_backward(pt_x, dim0, dim1, grad_np)
        ms_x = ms.Tensor(x_np)
        ms_grad = ms.Tensor(grad_np)
        output = transpose_forward(mode, ms_x, dim0, dim1)
        output_grad = transpose_backward(mode, ms_x, dim0, dim1, ms_grad)
        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)
    for special_type in ["inf", "nan", "zero", "large", "small"]:
        concrete_shape = (np.random.randint(2, 11), np.random.randint(2, 11))
        x_np = generate_special_input(concrete_shape, np.float32, special_type)
        pt_x = torch.tensor(x_np)
        expect = expect_forward(pt_x, 0, 1)
        grad_np = generate_ones_grad(expect.shape)
        expect_grad = expect_backward(pt_x, 0, 1, grad_np)
        ms_x = ms.Tensor(x_np)
        ms_grad = ms.Tensor(grad_np)
        output = transpose_forward(mode, ms_x, 0, 1)
        output_grad = transpose_backward(mode, ms_x, 0, 1, ms_grad)
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_transpose_bf16(mode):
    """
    Feature: bf16 dtype support for transpose.
    Description: bfloat16 input shape (2,4,6), dim0=0 dim1=1, forward and backward, pynative and KBK.
    Expectation: results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x_np = generate_random_input((2, 4, 6)).astype(np.float32)
    pt_x = torch.tensor(x_np, dtype=torch.bfloat16, requires_grad=True)
    expect = expect_forward(pt_x, 0, 1)
    grad_np = np.ones(expect.shape, dtype=np.float32)
    expect_grad = expect_backward(pt_x, 0, 1, grad_np)
    ms_x = ms.Tensor(x_np, dtype=ms.bfloat16)
    ms_grad = ms.Tensor(grad_np, dtype=ms.bfloat16)
    output = transpose_forward(mode, ms_x, 0, 1)
    output_grad = transpose_backward(mode, ms_x, 0, 1, ms_grad)
    allclose_nparray(expect.detach().float().numpy(),
                    output.asnumpy().astype(np.float32), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().float().numpy(),
                    output_grad.asnumpy().astype(np.float32), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_transpose_vmap(mode, batch_size):
    """
    Feature: vmap support for transpose.
    Description: vmap over batch dim with batch_size 8/16/32/64/128, dim0=-2 dim1=-1, pynative and KBK.
    Expectation: results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # TransposeExtView requires dim0/dim1 in [-2, 2); use -2,-1 to swap last two dims.
    dim0, dim1 = -2, -1
    x_np = generate_random_input((batch_size, 2, 3))
    pt_x = torch.tensor(x_np)
    expect = torch.transpose(pt_x, dim0, dim1)
    grad_np = generate_ones_grad(expect.shape)
    pt_x_leaf = pt_x.detach().clone().requires_grad_(True)
    torch.transpose(pt_x_leaf, dim0, dim1).backward(torch.tensor(grad_np))
    expect_grad = pt_x_leaf.grad
    def batched_forward(x):
        return mint.transpose(x, dim0, dim1)
    vmap_fwd = vmap(batched_forward, in_axes=0)
    if mode == 'KBK':
        vmap_fwd = jit(vmap_fwd, backend="ms_backend", jit_level="O0")
    ms_x = ms.Tensor(x_np)
    ms_grad = ms.Tensor(grad_np)
    output = vmap_fwd(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    def batched_loss(x, grad_out):
        return (vmap_fwd(x) * grad_out).sum()
    def batched_backward(x, grad_out):
        return ops.grad(batched_loss, (0,))(x, grad_out)
    if mode == 'KBK':
        batched_backward = jit(batched_backward, backend="ms_backend", jit_level="O0")
    output_grad = batched_backward(ms_x, ms_grad)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)
