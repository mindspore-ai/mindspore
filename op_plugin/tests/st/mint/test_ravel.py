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
"""mint.ravel op test case."""

import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import jit, mint, ops, vmap

from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype=np.float32, low=-2.0, high=2.0):
    """Generate random input tensor with specified shape and dtype."""
    if dtype == np.bool_:
        return (np.random.uniform(0.0, 1.0, size=shape) > 0.5).astype(np.bool_)
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-10, 11, size=shape).astype(dtype)
    return np.random.uniform(low, high, size=shape).astype(dtype)


def to_numpy(torch_tensor):
    """Convert torch tensor to numpy array."""
    if torch_tensor.dtype == torch.bfloat16:
        return torch_tensor.detach().to(torch.float32).cpu().numpy()
    return torch_tensor.detach().cpu().numpy()


def set_mode(mode):
    """Set MindSpore execution mode."""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def ravel_forward_func(x):
    """Forward function for ravel operation."""
    return mint.ravel(x)


def ravel_backward_func(x):
    """Backward function for ravel operation."""
    return ops.grad(ravel_forward_func, (0,))(x)


KBK_RAVEL_FORWARD = jit(ravel_forward_func, backend="ms_backend", jit_level="O0")
KBK_RAVEL_BACKWARD = jit(ravel_backward_func, backend="ms_backend", jit_level="O0")


def run_ravel_forward(mode, x):
    """Run ravel forward in specified mode."""
    if mode == "pynative":
        return ravel_forward_func(x)
    return KBK_RAVEL_FORWARD(x)


def run_ravel_backward(mode, x):
    """Run ravel backward in specified mode."""
    if mode == "pynative":
        return ravel_backward_func(x)
    return KBK_RAVEL_BACKWARD(x)


def torch_ravel_forward(x):
    """Torch forward reference for ravel."""
    return torch.ravel(x)


def torch_ravel_backward(x):
    """Torch backward reference for ravel."""
    x = x.clone().requires_grad_(True)
    out = torch.ravel(x)
    out.backward(torch.ones_like(out))
    return x.grad


def check_ravel_case(mode, x_np, ms_dtype=None, torch_dtype=None, with_backward=True):
    """Check ravel forward and backward against torch reference."""
    ms_x = ms.Tensor(x_np, dtype=ms_dtype) if ms_dtype is not None else ms.Tensor(x_np)
    torch_x = torch.tensor(x_np, dtype=torch_dtype) if torch_dtype is not None else torch.tensor(x_np)

    expect = torch_ravel_forward(torch_x)
    output = run_ravel_forward(mode, ms_x)
    output_np = output.float().asnumpy() if output.dtype == ms.bfloat16 else output.asnumpy()
    allclose_nparray(to_numpy(expect), output_np, equal_nan=True)

    if not with_backward:
        return

    expect_grad = torch_ravel_backward(torch_x)
    output_grad = run_ravel_backward(mode, ms_x)
    output_grad_np = output_grad.float().asnumpy() if output_grad.dtype == ms.bfloat16 else output_grad.asnumpy()
    allclose_nparray(to_numpy(expect_grad), output_grad_np, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ravel_default(mode):
    """
    Feature: mint.ravel
    Description: default-parameter scenario.
    Expectation: match torch forward and backward.
    """
    set_mode(mode)
    x_np = generate_random_input((2, 3, 4), np.float32)
    check_ravel_case(mode, x_np, with_backward=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape",
    [
        (),
        (6,),
        (2, 3),
        (2, 3, 4),
        (2, 2, 3, 4),
        (2, 1, 2, 1, 2),
        (2, 1, 2, 1, 2, 1),
        (2, 1, 2, 1, 2, 1, 2),
        (2, 1, 2, 1, 2, 1, 2, 1),
    ],
)
def test_ravel_dimension_0d_to_8d(mode, shape):
    """
    Feature: mint.ravel
    Description: 0D-8D dimension coverage.
    Expectation: match torch forward and backward.
    """
    set_mode(mode)
    x_np = generate_random_input(shape, np.float32)
    check_ravel_case(mode, x_np, with_backward=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int32, np.bool_])
def test_ravel_dtype_coverage(mode, dtype):
    """
    Feature: mint.ravel
    Description: supported dtype coverage aligned with pytorch cpu.
    Expectation: forward matches torch, and backward for float dtype.
    """
    set_mode(mode)
    x_np = generate_random_input((3, 4), dtype)
    with_backward = dtype in [np.float16, np.float32]
    check_ravel_case(mode, x_np, with_backward=with_backward)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ravel_bfloat16(mode):
    """
    Feature: mint.ravel
    Description: bf16 support.
    Expectation: match torch forward and backward.
    """
    set_mode(mode)
    x_np = generate_random_input((3, 4, 5), np.float32)
    check_ravel_case(mode, x_np, ms_dtype=ms.bfloat16, torch_dtype=torch.bfloat16, with_backward=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ravel_empty_inf_nan_and_value_ranges(mode):
    """
    Feature: mint.ravel
    Description: empty tensor, inf/nan, and value-range coverage.
    Expectation: match torch forward and backward.
    """
    set_mode(mode)

    empty = np.empty((0, 3), dtype=np.float32)
    check_ravel_case(mode, empty, with_backward=True)

    x_inf_nan = np.array([[1.0, np.inf, np.nan], [2.0, -np.inf, 3.0]], dtype=np.float32)
    check_ravel_case(mode, x_inf_nan, with_backward=True)

    x_large_small = np.array([[1e9, -1e9], [1e-9, -1e-9]], dtype=np.float32)
    check_ravel_case(mode, x_large_small, with_backward=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ravel_dynamic_shape_rank(mode):
    """
    Feature: mint.ravel
    Description: dynamic-like shape/rank variations.
    Expectation: match torch forward and backward.
    """
    set_mode(mode)
    for shape in [(2, 3, 4), (3, 4, 5, 6), (2, 1, 4, 5, 6)]:
        x_np = generate_random_input(shape, np.float32)
        check_ravel_case(mode, x_np, with_backward=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ravel_non_contiguous(mode):
    """
    Feature: mint.ravel
    Description: non-contiguous input support.
    Expectation: match torch forward and backward.
    """
    set_mode(mode)
    x_np = generate_random_input((2, 3, 4), np.float32)

    torch_x = torch.tensor(x_np, dtype=torch.float32).transpose(0, 2)
    ms_x = mint.transpose(ms.Tensor(x_np), 0, 2)
    assert not torch_x.is_contiguous()
    assert not ms_x.is_contiguous()

    expect = torch_ravel_forward(torch_x)
    output = run_ravel_forward(mode, ms_x)
    allclose_nparray(to_numpy(expect), output.asnumpy(), equal_nan=True)

    expect_grad = torch_ravel_backward(torch_x)
    output_grad = run_ravel_backward(mode, ms_x)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ravel_input_constraints(mode):
    """
    Feature: mint.ravel
    Description: invalid input constraints.
    Expectation: raise errors.
    """
    set_mode(mode)
    with pytest.raises((TypeError, RuntimeError, ValueError)):
        ravel_forward_func([1, 2, 3])


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_ravel_vmap(mode, batch_size):
    """
    Feature: mint.ravel
    Description: vmap support with batch size 8/16/32/64/128.
    Expectation: match torch forward and backward.
    """
    set_mode(mode)

    x_np = generate_random_input((batch_size, 3, 4), np.float32)
    ms_x = ms.Tensor(x_np)
    torch_x = torch.tensor(x_np, dtype=torch.float32)

    def single_forward(t):
        return mint.ravel(t)

    single_backward = ops.grad(single_forward, (0,))
    vmap_forward = vmap(single_forward, in_axes=0, out_axes=0)
    vmap_backward = vmap(single_backward, in_axes=0, out_axes=0)

    if mode == "KBK":
        vmap_forward = jit(vmap_forward, backend="ms_backend", jit_level="O0")
        vmap_backward = jit(vmap_backward, backend="ms_backend", jit_level="O0")

    ms_out = vmap_forward(ms_x)
    ms_grad = vmap_backward(ms_x)

    torch_out = torch.reshape(torch_x, (batch_size, -1))
    torch_grad_list = []
    for i in range(batch_size):
        torch_grad_list.append(to_numpy(torch_ravel_backward(torch_x[i])))
    torch_grad = np.stack(torch_grad_list, axis=0)

    allclose_nparray(torch_out.detach().cpu().numpy(), ms_out.asnumpy(), equal_nan=True)
    allclose_nparray(torch_grad, ms_grad.asnumpy(), equal_nan=True)
