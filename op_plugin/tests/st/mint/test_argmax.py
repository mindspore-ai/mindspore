#!/usr/bin/env python3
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
"""argmax op test case"""
# pylint: disable=unused-variable
import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import context, jit, mint, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def _set_mode(mode):
    """Set MindSpore execution mode."""
    ms.set_device("CPU")
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_random_input(shape, dtype):
    """Generate random input data."""
    return np.random.uniform(-10, 10, size=shape).astype(dtype)


def generate_expect_forward_output(x, dim=None, keepdim=False):
    """Generate expected forward output using PyTorch."""
    if dim is None:
        return torch.argmax(x)
    return torch.argmax(x, dim=dim, keepdim=keepdim)


def argmax_forward_func(x, dim=None, keepdim=False):
    """MindSpore argmax forward wrapper."""
    if dim is None:
        return mint.argmax(x)
    return mint.argmax(x, dim=dim, keepdim=keepdim)


KBK_ARGMAX_FORWARD = jit(argmax_forward_func, backend="ms_backend", jit_level="O0")


def argmax_forward(mode, x, dim=None, keepdim=False):
    """Run argmax forward under pynative/KBK mode."""
    if mode == "pynative":
        return argmax_forward_func(x, dim=dim, keepdim=keepdim)
    return KBK_ARGMAX_FORWARD(x, dim=dim, keepdim=keepdim)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_argmax_std(mode):
    """
    Feature: standard forward features.
    Description: test argmax with typical parameters.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((4, 5, 6), np.float32)
    dim = 1
    keepdim = False

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, dim=dim, keepdim=keepdim)

    ms_x = ms.Tensor(x_np)
    out = argmax_forward(mode, ms_x, dim=dim, keepdim=keepdim)

    allclose_nparray(expect.detach().numpy(), out.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int32, np.int64])
def test_argmax_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for argmax operator.
    Description: test argmax with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((3, 4, 5), dtype)
    torch_dtype = getattr(torch, dtype.__name__)
    ms_dtype = getattr(ms, dtype.__name__)

    torch_x = torch.tensor(x_np, dtype=torch_dtype)
    expect = generate_expect_forward_output(torch_x, dim=1, keepdim=False)

    ms_x = ms.Tensor(x_np, dtype=ms_dtype)
    out = argmax_forward(mode, ms_x, dim=1, keepdim=False)

    allclose_nparray(expect.detach().numpy(), out.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dim", [None, 0, 1, 2, -1, -2])
@pytest.mark.parametrize("keepdim", [True, False])
def test_argmax_params(mode, dim, keepdim):
    """
    Feature: dim and keepdim parameter coverage.
    Description: test argmax with different dim and keepdim values.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((3, 4, 5), np.float32)

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, dim=dim, keepdim=keepdim)

    ms_x = ms.Tensor(x_np)
    out = argmax_forward(mode, ms_x, dim=dim, keepdim=keepdim)

    allclose_nparray(expect.detach().numpy(), out.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_argmax_non_contiguous(mode):
    """
    Feature: non-contiguous input support.
    Description: test argmax with non-contiguous tensor input using transpose.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((3, 4, 5), np.float32)

    # torch non-contiguous tensor using transpose
    torch_x_base = torch.tensor(x_np, dtype=torch.float32)
    torch_x = torch_x_base.transpose(0, 1)
    assert not torch_x.is_contiguous()

    # mint non-contiguous tensor using mint.transpose
    ms_x_base = ms.Tensor(x_np)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    # Test forward with dim specified
    expect = generate_expect_forward_output(torch_x, dim=1, keepdim=False)
    out = argmax_forward(mode, ms_x, dim=1, keepdim=False)

    allclose_nparray(expect.detach().numpy(), out.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_argmax_vmap(mode, batch_size):
    """
    Feature: vmap support with various batch sizes.
    Description: test argmax with vmap over batch dimension.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((batch_size, 4, 5), np.float32)
    dim = 1

    # Torch reference: apply argmax on each sample in batch
    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect_list = []
    for i in range(batch_size):
        expect_list.append(torch.argmax(torch_x[i], dim=dim))
    expect = torch.stack(expect_list)

    # MindSpore vmap
    ms_x = ms.Tensor(x_np)

    def argmax_single(x_single):
        return mint.argmax(x_single, dim=dim)

    if mode == "pynative":
        vmap_fn = vmap(argmax_single, in_axes=0, out_axes=0)
    else:
        vmap_fn = vmap(jit(argmax_single, backend="ms_backend", jit_level="O0"), in_axes=0, out_axes=0)

    out = vmap_fn(ms_x)

    allclose_nparray(expect.detach().numpy(), out.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_argmax_dynamic_shape(mode):
    """
    Feature: dynamic shape support.
    Description:
        - KBK: compile once with dynamic shape and run with different sizes.
        - pynative: run with different sizes in eager mode.
    Expectation: results match PyTorch implementation.
    """
    dim = 1

    if mode == "KBK":
        _set_mode(mode)

        def fn(inp):
            return mint.argmax(inp, dim=dim)

        dyn_fn = jit(
            fn,
            backend="ms_backend",
            jit_level="O0",
            input_signature=(ms.Tensor(shape=[None, 4, 5], dtype=ms.float32),),
        )

        ms_forward = dyn_fn
    else:
        _set_mode(mode)

        def ms_forward(inp):
            return mint.argmax(inp, dim=dim)

    for n in [2, 5, 10]:
        x_np = generate_random_input((n, 4, 5), np.float32)

        # torch reference
        torch_x = torch.tensor(x_np, dtype=torch.float32)
        expect = torch.argmax(torch_x, dim=dim)

        ms_x = ms.Tensor(x_np)
        out = ms_forward(ms_x)

        allclose_nparray(expect.detach().numpy(), out.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("ndim", [0, 1, 2, 3, 4, 5, 6, 7, 8])
def test_argmax_dim_coverage(mode, ndim):
    """
    Feature: input dimensionality coverage.
    Description: test argmax with inputs from 0D to 8D.
    Expectation: behavior aligns with torch for supported dimensions.
    """
    _set_mode(mode)

    # Generate shape based on ndim
    if ndim == 0:
        shape = ()
    elif ndim == 1:
        shape = (5,)
    elif ndim == 2:
        shape = (3, 4)
    elif ndim == 3:
        shape = (2, 3, 4)
    elif ndim == 4:
        shape = (2, 3, 4, 5)
    elif ndim == 5:
        shape = (2, 3, 4, 5, 2)
    elif ndim == 6:
        shape = (2, 3, 4, 5, 2, 2)
    elif ndim == 7:
        shape = (2, 3, 4, 5, 2, 2, 2)
    else:  # ndim == 8
        shape = (2, 3, 4, 5, 2, 2, 2, 2)

    x_np = generate_random_input(shape, np.float32)

    # Select dim based on ndim
    if ndim == 0:
        dim = None
    elif ndim == 1:
        dim = 0
    else:
        dim = -1

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, dim=dim, keepdim=False)

    ms_x = ms.Tensor(x_np)
    out = argmax_forward(mode, ms_x, dim=dim, keepdim=False)

    allclose_nparray(expect.detach().numpy(), out.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_argmax_empty_tensor(mode):
    """
    Feature: empty tensor support.
    Description: test argmax with empty tensor.
    Expectation: results match PyTorch implementation.
    """
    pytest.skip("mint.argmax doest not support empty tensor")

    _set_mode(mode)
    x_np = np.empty((0, 3, 4), dtype=np.float32)
    dim = 1

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, dim=dim, keepdim=False)

    ms_x = ms.Tensor(x_np)
    out = argmax_forward(mode, ms_x, dim=dim, keepdim=False)

    allclose_nparray(expect.detach().numpy(), out.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_argmax_special_values(mode):
    """
    Feature: special values handling.
    Description: test argmax with inf, -inf, nan values.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = np.array([1.0, np.inf, -np.inf, np.nan, 2.0, np.nan], dtype=np.float32)

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = torch.argmax(torch_x)

    ms_x = ms.Tensor(x_np)
    out = argmax_forward(mode, ms_x, dim=None, keepdim=False)

    allclose_nparray(expect.detach().numpy(), out.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_argmax_all_negative_values(mode):
    """
    Feature: all negative values handling.
    Description: test argmax with all negative values.
    Expectation: should return index of maximum (least negative) value.
    """
    _set_mode(mode)
    x_np = np.array([-5.0, -2.0, -8.0, -1.0, -9.0], dtype=np.float32)

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = torch.argmax(torch_x)

    ms_x = ms.Tensor(x_np)
    out = argmax_forward(mode, ms_x, dim=None, keepdim=False)

    allclose_nparray(expect.detach().numpy(), out.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_argmax_keepdim_true(mode):
    """
    Feature: keepdim=True parameter.
    Description: test argmax with keepdim=True preserves dimensions.
    Expectation: output shape should have reduced dimension retained.
    """
    _set_mode(mode)
    x_np = generate_random_input((3, 4, 5), np.float32)

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = torch.argmax(torch_x, dim=1, keepdim=True)

    ms_x = ms.Tensor(x_np)
    out = argmax_forward(mode, ms_x, dim=1, keepdim=True)

    allclose_nparray(expect.detach().numpy(), out.asnumpy())
    assert out.asnumpy().shape == expect.shape


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_argmax_large_tensor(mode):
    """
    Feature: large tensor support.
    Description: test argmax with large input tensor.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((100, 200, 50), np.float32)
    dim = 2

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = torch.argmax(torch_x, dim=dim)

    ms_x = ms.Tensor(x_np)
    out = argmax_forward(mode, ms_x, dim=dim)

    allclose_nparray(expect.detach().numpy(), out.asnumpy())
