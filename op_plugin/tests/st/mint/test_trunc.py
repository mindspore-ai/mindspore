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
"""trunc op test case."""

import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import mint, ops, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate random input for trunc tests."""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-20, 20, shape).astype(dtype)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def to_numpy(torch_tensor):
    """Convert torch tensor to numpy array."""
    if torch_tensor.dtype == torch.bfloat16:
        return torch_tensor.detach().to(torch.float32).cpu().numpy()
    return torch_tensor.detach().cpu().numpy()


def trunc_forward_func(x):
    """Forward function for trunc."""
    return mint.trunc(x)


def trunc_backward_func(x):
    """Backward function for trunc."""
    return ops.grad(trunc_forward_func, (0,))(x)


def trunc_forward(mode, x):
    """Run trunc forward in pynative or KBK mode."""
    if mode == "pynative":
        return trunc_forward_func(x)
    return jit(trunc_forward_func, backend="ms_backend", jit_level="O0")(x)


def trunc_backward(mode, x):
    """Run trunc backward in pynative or KBK mode."""
    if mode == "pynative":
        return trunc_backward_func(x)
    return jit(trunc_backward_func, backend="ms_backend", jit_level="O0")(x)


def set_mode(mode):
    """Set MindSpore execution mode."""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_expect_forward_output(x):
    """Generate expected torch forward output."""
    return torch.trunc(x)


def generate_expect_backward_output(x):
    """Generate expected torch backward output."""
    x = x.clone().requires_grad_(True)
    out = torch.trunc(x)
    out.backward(torch.ones_like(out))
    return x.grad


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_trunc_default(mode):
    """
    Feature: trunc forward and backward default behavior.
    Description: Test trunc with float32 input in pynative and KBK modes.
    Expectation: Forward and backward results match torch.
    """
    set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x)

    expect = generate_expect_forward_output(torch_x)
    expect_grad = generate_expect_backward_output(torch_x)
    output = trunc_forward(mode, ms.Tensor(x))
    output_grad = trunc_backward(mode, ms.Tensor(x))

    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(), (5,), (2, 3), (2, 3, 4), (2, 2, 3, 4), (2, 1, 2, 1, 2, 2, 3, 4)])
def test_trunc_dimensions(mode, shape):
    """
    Feature: trunc dimension coverage.
    Description: Test trunc with scalar to 8D float32 inputs in pynative and KBK modes.
    Expectation: Forward and backward results match torch.
    """
    set_mode(mode)
    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x)

    expect = generate_expect_forward_output(torch_x)
    expect_grad = generate_expect_backward_output(torch_x)
    output = trunc_forward(mode, ms.Tensor(x))
    output_grad = trunc_backward(mode, ms.Tensor(x))

    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int32, np.int64])
def test_trunc_dtype(mode, dtype):
    """
    Feature: trunc dtype coverage.
    Description: Test trunc with float and integer dtypes in pynative and KBK modes.
    Expectation: Forward results match torch and supported backward results match torch.
    """
    set_mode(mode)
    x = generate_random_input((4, 5), dtype)
    torch_x = torch.tensor(x)

    expect = generate_expect_forward_output(torch_x)
    output = trunc_forward(mode, ms.Tensor(x))
    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if np.issubdtype(dtype, np.floating) and dtype != np.float16:
        expect_grad = generate_expect_backward_output(torch_x)
        output_grad = trunc_backward(mode, ms.Tensor(x))
        allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_trunc_bfloat16(mode):
    """
    Feature: trunc bfloat16 coverage.
    Description: Test trunc with bfloat16 input in pynative and KBK modes.
    Expectation: Forward and backward results match torch after float32 cast for compare.
    """
    set_mode(mode)
    x = generate_random_input((3, 4), np.float32)

    torch_x = torch.tensor(x, dtype=torch.bfloat16)
    ms_x = ms.Tensor(x, dtype=ms.bfloat16)
    expect = generate_expect_forward_output(torch_x)
    expect_grad = generate_expect_backward_output(torch_x)
    output = trunc_forward(mode, ms_x)
    output_grad = trunc_backward(mode, ms_x)
    allclose_nparray(to_numpy(expect), output.float().asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.float().asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_trunc_broadcasted_input(mode):
    """
    Feature: trunc broadcasted input coverage.
    Description: Test trunc with input materialized from a broadcasted float32 array.
    Expectation: Forward and backward results match torch.
    """
    set_mode(mode)
    base = generate_random_input((1, 1, 5), np.float32)
    x = np.broadcast_to(base, (3, 4, 5)).copy()
    torch_x = torch.tensor(x)

    expect = generate_expect_forward_output(torch_x)
    expect_grad = generate_expect_backward_output(torch_x)
    output = trunc_forward(mode, ms.Tensor(x))
    output_grad = trunc_backward(mode, ms.Tensor(x))

    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_trunc_empty_inf_nan_and_value_ranges(mode):
    """
    Feature: trunc special value coverage.
    Description: Test trunc with empty tensors, inf/nan values and extreme value ranges.
    Expectation: Forward matches torch; empty tensor backward also matches torch.
    """
    set_mode(mode)

    for shape in ((0,), (2, 0), (2, 0, 3)):
        x = generate_random_input(shape, np.float32)
        torch_x = torch.tensor(x)
        expect = generate_expect_forward_output(torch_x)
        expect_grad = generate_expect_backward_output(torch_x)

        output = trunc_forward(mode, ms.Tensor(x))
        output_grad = trunc_backward(mode, ms.Tensor(x))
        allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)

    special = np.array([np.inf, -np.inf, np.nan, 1.5, -2.4], dtype=np.float32)
    expect = generate_expect_forward_output(torch.tensor(special))
    output = trunc_forward(mode, ms.Tensor(special))
    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    range_values = np.array([1e9, -1e9, 1e-9, -1e-9], dtype=np.float32)
    torch_range_values = torch.tensor(range_values)
    expect = generate_expect_forward_output(torch_range_values)
    expect_grad = generate_expect_backward_output(torch_range_values)
    output = trunc_forward(mode, ms.Tensor(range_values))
    output_grad = trunc_backward(mode, ms.Tensor(range_values))
    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_trunc_dynamic_shape_rank(mode):
    """
    Feature: trunc dynamic-like shape coverage.
    Description: Test trunc with multiple float32 shapes in pynative and KBK modes.
    Expectation: Forward and backward results match torch for each shape.
    """
    set_mode(mode)
    for shape in ((2, 3), (3, 4, 5), (2, 1, 3, 4)):
        x = generate_random_input(shape, np.float32)
        torch_x = torch.tensor(x)
        expect = generate_expect_forward_output(torch_x)
        expect_grad = generate_expect_backward_output(torch_x)

        output = trunc_forward(mode, ms.Tensor(x))
        output_grad = trunc_backward(mode, ms.Tensor(x))
        allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_trunc_vmap(mode, batch_size):
    """
    Feature: trunc vmap coverage.
    Description: Test trunc forward and backward under vmap with several batch sizes.
    Expectation: Vmap forward and backward results match torch.
    """
    set_mode(mode)
    x = generate_random_input((batch_size, 5), np.float32)
    ms_x = ms.Tensor(x)

    single_backward = ops.grad(trunc_forward_func, (0,))
    vmap_forward = vmap(trunc_forward_func, in_axes=0, out_axes=0)
    vmap_backward = vmap(single_backward, in_axes=0, out_axes=0)
    if mode == "KBK":
        vmap_forward = jit(vmap_forward, backend="ms_backend", jit_level="O0")
        vmap_backward = jit(vmap_backward, backend="ms_backend", jit_level="O0")

    output = vmap_forward(ms_x)
    output_grad = vmap_backward(ms_x)

    torch_x_req = torch.tensor(x, requires_grad=True)
    expect = torch.trunc(torch_x_req)
    expect.backward(torch.ones_like(expect))
    expect_grad = torch_x_req.grad

    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_trunc_non_contiguous(mode):
    """
    Feature: trunc non-contiguous input coverage.
    Description: Test trunc with non-contiguous input created by transpose in both modes.
    Expectation: Forward and backward results match torch.
    """
    set_mode(mode)
    x = generate_random_input((4, 5, 6), np.float32)

    torch_x = torch.tensor(x).transpose(0, 1)
    ms_x = mint.transpose(ms.Tensor(x), 0, 1)
    assert not torch_x.is_contiguous()
    assert not ms_x.is_contiguous()

    expect = generate_expect_forward_output(torch_x)
    expect_grad = generate_expect_backward_output(torch_x)
    output = trunc_forward(mode, ms_x)
    output_grad = trunc_backward(mode, ms_x)

    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)
