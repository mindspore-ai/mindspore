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
"""triu op test case."""

import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import mint, ops, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


def generate_random_input(shape, dtype):
    """Generate random input data."""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-20, 20, shape).astype(dtype)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def to_numpy(torch_tensor):
    """Convert torch tensor to numpy."""
    if torch_tensor.dtype == torch.bfloat16:
        return torch_tensor.detach().to(torch.float32).cpu().numpy()
    return torch_tensor.detach().cpu().numpy()


def triu_forward_func(x, diagonal=0):
    """MindSpore triu forward function."""
    return mint.triu(x, diagonal=diagonal)


def triu_backward_func(x, diagonal=0):
    """MindSpore triu backward function."""
    return ops.grad(triu_forward_func, (0,))(x, diagonal)


def triu_forward(mode, x, diagonal=0):
    """Run triu forward in pynative or KBK mode."""
    if mode == "pynative":
        return triu_forward_func(x, diagonal)
    return jit(triu_forward_func, backend="ms_backend", jit_level="O0")(x, diagonal)


def triu_backward(mode, x, diagonal=0):
    """Run triu backward in pynative or KBK mode."""
    if mode == "pynative":
        return triu_backward_func(x, diagonal)
    return jit(triu_backward_func, backend="ms_backend", jit_level="O0")(x, diagonal)


def set_mode(mode):
    """Set MindSpore execution mode."""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_expect_forward_output(x, diagonal=0):
    """Generate expected forward output by PyTorch."""
    return torch.triu(x, diagonal=diagonal)


def generate_expect_backward_output(x, diagonal=0):
    """Generate expected backward output by PyTorch."""
    x = x.clone().requires_grad_(True)
    out = torch.triu(x, diagonal=diagonal)
    out.backward(torch.ones_like(out))
    return x.grad


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_triu_default(mode):
    """
    Feature: triu default parameter forward and backward.
    Description: Test default diagonal on a 2D float32 tensor in pynative and KBK modes.
    Expectation: Forward outputs and backward gradients match PyTorch.
    """
    set_mode(mode)
    x = generate_random_input((5, 5), np.float32)
    torch_x = torch.tensor(x)

    expect = generate_expect_forward_output(torch_x)
    expect_grad = generate_expect_backward_output(torch_x)
    output = triu_forward(mode, ms.Tensor(x))
    output_grad = triu_backward(mode, ms.Tensor(x))

    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(2, 2), (2, 3, 4), (2, 2, 3, 4), (2, 1, 2, 1, 2, 2, 3, 4)])
def test_triu_dimensions(mode, shape):
    """
    Feature: triu legal dimension coverage.
    Description: Test 2D to 8D float32 tensors with diagonal=1 in pynative and KBK modes.
    Expectation: Forward outputs and backward gradients match PyTorch.
    """
    set_mode(mode)
    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x)

    expect = generate_expect_forward_output(torch_x, 1)
    expect_grad = generate_expect_backward_output(torch_x, 1)
    output = triu_forward(mode, ms.Tensor(x), 1)
    output_grad = triu_backward(mode, ms.Tensor(x), 1)

    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int32, np.int64])
def test_triu_dtype(mode, dtype):
    """
    Feature: triu dtype coverage.
    Description: Test float and integer dtypes with diagonal=-1 in pynative and KBK modes.
    Expectation: Forward outputs match PyTorch, and backward gradients match PyTorch for differentiable dtypes.
    """
    set_mode(mode)
    x = generate_random_input((4, 4), dtype)
    torch_x = torch.tensor(x)

    expect = generate_expect_forward_output(torch_x, -1)
    output = triu_forward(mode, ms.Tensor(x), -1)
    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        expect_grad = generate_expect_backward_output(torch_x, -1)
        output_grad = triu_backward(mode, ms.Tensor(x), -1)
        allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_triu_bfloat16(mode):
    """
    Feature: triu bfloat16 support.
    Description: Test bfloat16 input on a 2D tensor in pynative and KBK modes.
    Expectation: Forward outputs and backward gradients match PyTorch after float32 cast for compare.
    """
    set_mode(mode)
    x = generate_random_input((4, 4), np.float32)

    torch_x = torch.tensor(x, dtype=torch.bfloat16)
    ms_x = ms.Tensor(x, dtype=ms.bfloat16)

    expect = generate_expect_forward_output(torch_x, 0)
    expect_grad = generate_expect_backward_output(torch_x, 0)
    output = triu_forward(mode, ms_x, 0)
    output_grad = triu_backward(mode, ms_x, 0)
    allclose_nparray(to_numpy(expect), output.float().asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.float().asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_triu_broadcasting(mode):
    """
    Feature: triu broadcasting-like input scene.
    Description: Test broadcast_to generated input tensor in pynative and KBK modes.
    Expectation: Forward outputs and backward gradients match PyTorch.
    """
    set_mode(mode)
    base = generate_random_input((1, 1, 4, 4), np.float32)
    x = np.broadcast_to(base, (2, 3, 4, 4)).copy()
    torch_x = torch.tensor(x)

    expect = generate_expect_forward_output(torch_x, 0)
    expect_grad = generate_expect_backward_output(torch_x, 0)
    output = triu_forward(mode, ms.Tensor(x), 0)
    output_grad = triu_backward(mode, ms.Tensor(x), 0)

    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_triu_empty_inf_nan_and_value_ranges(mode):
    """
    Feature: triu empty tensor, special value and value range coverage.
    Description: Test empty tensors, inf/nan and large/small float32 values in pynative and KBK modes.
    Expectation: Forward outputs and backward gradients match PyTorch for legal differentiable cases.
    """
    set_mode(mode)

    for shape in ((0, 4), (4, 0), (2, 0, 3)):
        x = generate_random_input(shape, np.float32)
        torch_x = torch.tensor(x)
        expect = generate_expect_forward_output(torch_x, 0)
        expect_grad = generate_expect_backward_output(torch_x, 0)

        output = triu_forward(mode, ms.Tensor(x), 0)
        output_grad = triu_backward(mode, ms.Tensor(x), 0)
        allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)

    special = np.array([[np.inf, 1.0], [np.nan, -np.inf]], dtype=np.float32)
    torch_special = torch.tensor(special)
    expect = generate_expect_forward_output(torch_special, 0)
    output = triu_forward(mode, ms.Tensor(special), 0)
    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    large_small = np.array([[1e9, -1e9], [1e-9, -1e-9]], dtype=np.float32)
    expect = generate_expect_forward_output(torch.tensor(large_small), 0)
    output = triu_forward(mode, ms.Tensor(large_small), 0)
    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    expect_grad = generate_expect_backward_output(torch.tensor(large_small), 0)
    output_grad = triu_backward(mode, ms.Tensor(large_small), 0)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_triu_dynamic_shape_rank_and_attributes(mode):
    """
    Feature: triu dynamic shape, dynamic rank and attribute coverage.
    Description: Test legal dynamic-like shapes and multiple diagonal attributes in pynative and KBK modes.
    Expectation: Forward outputs and backward gradients match PyTorch.
    """
    set_mode(mode)
    cases = [((2, 3, 4), 0), ((3, 5, 5), -1), ((2, 1, 4, 4), 2)]
    for shape, diagonal in cases:
        x = generate_random_input(shape, np.float32)
        torch_x = torch.tensor(x)
        expect = generate_expect_forward_output(torch_x, diagonal)
        expect_grad = generate_expect_backward_output(torch_x, diagonal)

        output = triu_forward(mode, ms.Tensor(x), diagonal)
        output_grad = triu_backward(mode, ms.Tensor(x), diagonal)
        allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_triu_vmap(mode, batch_size):
    """
    Feature: triu vmap support.
    Description: Test batch sizes 8, 16, 32, 64 and 128 with diagonal=1 in pynative and KBK modes.
    Expectation: Forward outputs and backward gradients match PyTorch.
    """
    set_mode(mode)
    x = generate_random_input((batch_size, 4, 4), np.float32)
    ms_x = ms.Tensor(x)
    diagonal = 1

    def single_forward(t):
        return mint.triu(t, diagonal=diagonal)

    single_backward = ops.grad(single_forward, (0,))
    vmap_forward = vmap(single_forward, in_axes=0, out_axes=0)
    vmap_backward = vmap(single_backward, in_axes=0, out_axes=0)
    if mode == "KBK":
        vmap_forward = jit(vmap_forward, backend="ms_backend", jit_level="O0")
        vmap_backward = jit(vmap_backward, backend="ms_backend", jit_level="O0")

    output = vmap_forward(ms_x)
    output_grad = vmap_backward(ms_x)

    torch_x_req = torch.tensor(x, requires_grad=True)
    expect = torch.triu(torch_x_req, diagonal=diagonal)
    expect.backward(torch.ones_like(expect))
    expect_grad = torch_x_req.grad

    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_triu_non_contiguous(mode):
    """
    Feature: triu non-contiguous input support.
    Description: Construct non-contiguous input with transpose in pynative and KBK modes.
    Expectation: Forward outputs and backward gradients match PyTorch.
    """
    set_mode(mode)
    x = generate_random_input((3, 4, 5), np.float32)

    torch_x = torch.tensor(x).transpose(0, 1)
    ms_x = mint.transpose(ms.Tensor(x), 0, 1)
    assert not torch_x.is_contiguous()
    assert not ms_x.is_contiguous()

    expect = generate_expect_forward_output(torch_x, -1)
    expect_grad = generate_expect_backward_output(torch_x, -1)
    output = triu_forward(mode, ms_x, -1)
    output_grad = triu_backward(mode, ms_x, -1)
    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)
