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
"""round op test case."""

import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import context, jit, mint, ops, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def set_mode(mode):
    """Set running mode."""
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_random_input(shape, dtype):
    """Generate input data."""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-2000, 2000, shape).astype(dtype)
    return np.random.uniform(-2000, 2000, shape).astype(dtype)


def generate_special_input(shape, special_type):
    """Generate float input data with special values."""
    x = np.random.uniform(-10, 10, shape).astype(np.float32)
    flat = x.reshape(-1)
    if special_type == "inf":
        flat[0] = np.inf
        flat[-1] = -np.inf
    elif special_type == "nan":
        flat[0] = np.nan
    return x


def to_numpy(torch_tensor):
    """Convert torch tensor to numpy, handling bf16."""
    if torch_tensor.dtype == torch.bfloat16:
        return torch_tensor.detach().to(torch.float32).cpu().numpy()
    return torch_tensor.detach().cpu().numpy()


def generate_expect_forward_output(x, decimals=0):
    """Generate expected forward output using PyTorch."""
    if not x.dtype.is_floating_point and not x.dtype.is_complex:
        if decimals == 0:
            return x.clone()
        # The current torch cpu build does not support integer round with decimals.
        # Use NumPy semantics to construct a stable expected tensor for integer inputs.
        x_np = x.detach().cpu().numpy()
        y_np = np.round(x_np, decimals=decimals).astype(x_np.dtype, copy=False)
        return torch.from_numpy(y_np)
    return torch.round(x, decimals=decimals)


def generate_expect_backward_output(x, decimals=0):
    """Generate expected backward output using PyTorch."""
    x_leaf = x.detach().clone().requires_grad_(True)
    out = torch.round(x_leaf, decimals=decimals)
    out.backward(torch.ones_like(out))
    return x_leaf.grad


def round_forward_func(x, decimals=0):
    """MindSpore round forward function."""
    return mint.round(x, decimals=decimals)


def round_backward_func(x, decimals=0):
    """MindSpore round backward function."""
    return ops.grad(round_forward_func, (0,))(x, decimals)


def normalize_decimals(decimals):
    """Normalize numpy integer scalars to Python int for KBK compatibility."""
    if isinstance(decimals, np.generic):
        return int(decimals)
    return decimals


def round_forward(mode, x, decimals=0):
    """Round forward wrapper for different running modes."""
    decimals = normalize_decimals(decimals)
    if mode == "pynative":
        return round_forward_func(x, decimals)
    return jit(round_forward_func, backend="ms_backend", jit_level="O0")(x, decimals)


def round_backward(mode, x, decimals=0):
    """Round backward wrapper for different running modes."""
    decimals = normalize_decimals(decimals)
    if mode == "pynative":
        return round_backward_func(x, decimals)
    return jit(round_backward_func, backend="ms_backend", jit_level="O0")(x, decimals)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_round_std(mode):
    """Feature: default round. Description: forward/backward with decimals=0. Expectation: match torch."""
    set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)

    expect = generate_expect_forward_output(torch_x)
    expect_grad = generate_expect_backward_output(torch_x)
    output = round_forward(mode, ms.Tensor(x), 0)
    output_grad = round_backward(mode, ms.Tensor(x), 0)

    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("decimals", [0, 2, -2])
@pytest.mark.parametrize("decimals_kind", ["python_int", "int32_tensor", "int64_tensor"])
def test_round_decimals_attr(mode, decimals, decimals_kind):
    """Feature: decimals attr. Description: verify different decimals carriers. Expectation: match torch."""
    set_mode(mode)
    x = (generate_random_input((3, 4), np.float32) * 100.0).astype(np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)

    if decimals_kind == "python_int":
        decimals_input = decimals
    elif decimals_kind == "int32_tensor":
        decimals_input = ms.Tensor(decimals, ms.int32)
    else:
        decimals_input = ms.Tensor(decimals, ms.int64)

    expect = generate_expect_forward_output(torch_x, decimals=decimals)
    expect_grad = generate_expect_backward_output(torch_x, decimals=decimals)
    output = round_forward(mode, ms.Tensor(x), decimals_input)
    output_grad = round_backward(mode, ms.Tensor(x), decimals_input)

    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_round_dtype_coverage(mode, dtype):
    """Feature: dtype coverage. Description: verify supported dtypes. Expectation: match torch."""
    set_mode(mode)
    x = generate_random_input((4, 5), dtype)
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map[dtype])
    decimals = 2

    expect = generate_expect_forward_output(torch_x, decimals=decimals)
    output = round_forward(mode, ms.Tensor(x), decimals)
    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if dtype != np.float16:
        expect_grad = generate_expect_backward_output(torch_x, decimals=decimals)
        output_grad = round_backward(mode, ms.Tensor(x), decimals)
        allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(), (1,), (5,), (2, 3), (2, 3, 4), (2, 2, 3, 4), (2, 1, 2, 2, 3, 4),
                                   (1, 2, 1, 2, 2, 3, 4), (2, 1, 2, 1, 2, 2, 3, 4)])
def test_round_dimensions(mode, shape):
    """Feature: dimension coverage. Description: verify 0D-8D. Expectation: match torch."""
    set_mode(mode)
    x = (generate_random_input(shape, np.float32) * 10.0).astype(np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    decimals = -1

    expect = generate_expect_forward_output(torch_x, decimals=decimals)
    expect_grad = generate_expect_backward_output(torch_x, decimals=decimals)
    output = round_forward(mode, ms.Tensor(x), decimals)
    output_grad = round_backward(mode, ms.Tensor(x), decimals)

    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["inf", "nan"])
def test_round_special_values(mode, special_type):
    """Feature: special values. Description: verify inf/nan behavior. Expectation: match torch."""
    set_mode(mode)
    x = generate_special_input((2, 3, 4), special_type)
    torch_x = torch.tensor(x, dtype=torch.float32)
    decimals = 3

    expect = generate_expect_forward_output(torch_x, decimals=decimals)
    expect_grad = generate_expect_backward_output(torch_x, decimals=decimals)
    output = round_forward(mode, ms.Tensor(x), decimals)
    output_grad = round_backward(mode, ms.Tensor(x), decimals)

    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_round_empty_tensor(mode):
    """Feature: empty tensor. Description: verify empty shape inputs. Expectation: match torch."""
    set_mode(mode)
    for shape in ((0,), (2, 0), (2, 0, 3)):
        x = generate_random_input(shape, np.float32)
        torch_x = torch.tensor(x, dtype=torch.float32)

        expect = generate_expect_forward_output(torch_x, decimals=2)
        expect_grad = generate_expect_backward_output(torch_x, decimals=2)
        output = round_forward(mode, ms.Tensor(x), 2)
        output_grad = round_backward(mode, ms.Tensor(x), 2)

        allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_round_value_ranges(mode):
    """Feature: value range coverage. Description: large/small values with +/- decimals. Expectation: match torch."""
    set_mode(mode)
    x = np.array([1e9, -1e9, 1e-9, -1e-9, 12345.6789, -98765.4321], dtype=np.float64)
    torch_x = torch.tensor(x, dtype=torch.float64)

    for decimals in (0, 4, -4):
        expect = generate_expect_forward_output(torch_x, decimals=decimals)
        expect_grad = generate_expect_backward_output(torch_x, decimals=decimals)
        output = round_forward(mode, ms.Tensor(x), decimals)
        output_grad = round_backward(mode, ms.Tensor(x), decimals)

        allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("has_dynamic_rank", [False, True])
def test_round_dynamic_shape_rank(mode, has_dynamic_rank):
    """
    Feature: dynamic shape/rank.
    Description: verify dynamic-like shape changes and attr changes.
    Expectation: success and match torch.
    """
    set_mode(mode)
    base_shapes = [(None, 3), (5, None), (None, None), (2, None, 4)]
    if has_dynamic_rank:
        base_shapes.extend([(None,), (3, None, None, 2)])

    for dynamic_shape in base_shapes:
        concrete_shape = tuple(np.random.randint(1, 10) if dim is None else dim for dim in dynamic_shape)
        x = generate_random_input(concrete_shape, np.float32)
        torch_x = torch.tensor(x, dtype=torch.float32)

        for decimals in (0, 2, -2):
            expect = generate_expect_forward_output(torch_x, decimals=decimals)
            expect_grad = generate_expect_backward_output(torch_x, decimals=decimals)
            output = round_forward(mode, ms.Tensor(x), decimals)
            output_grad = round_backward(mode, ms.Tensor(x), decimals)

            allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
            allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_round_non_contiguous(mode):
    """Feature: non-contiguous input. Description: verify transpose view input. Expectation: match torch."""
    set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32).transpose(0, 1)
    ms_x = mint.transpose(ms.Tensor(x), 0, 1)
    assert not torch_x.is_contiguous()
    assert not ms_x.is_contiguous()

    decimals = 2
    expect = generate_expect_forward_output(torch_x, decimals=decimals)
    expect_grad = generate_expect_backward_output(torch_x, decimals=decimals)
    output = round_forward(mode, ms_x, decimals)
    output_grad = round_backward(mode, ms_x, decimals)

    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_round_broadcasting(mode):
    """Feature: broadcasting. Description: verify broadcasted input tensor. Expectation: match torch."""
    set_mode(mode)
    base = generate_random_input((1, 1, 5), np.float32)
    torch_x = torch.tensor(base, dtype=torch.float32).expand(3, 4, 5)
    ms_x = mint.broadcast_to(ms.Tensor(base), (3, 4, 5))
    decimals = -1

    expect = generate_expect_forward_output(torch_x, decimals=decimals)
    expect_grad = generate_expect_backward_output(torch_x, decimals=decimals)
    output = round_forward(mode, ms_x, decimals)
    output_grad = round_backward(mode, ms_x, decimals)

    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("decimals", [np.int32(2), np.int64(-2)])
def test_round_implicit_conversion(mode, decimals):
    """Feature: implicit conversion. Description: numpy integer decimals are accepted. Expectation: match torch."""
    set_mode(mode)
    x = generate_random_input((3, 4), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    decimals_int = int(decimals)

    expect = generate_expect_forward_output(torch_x, decimals=decimals_int)
    expect_grad = generate_expect_backward_output(torch_x, decimals=decimals_int)
    output = round_forward(mode, ms.Tensor(x), decimals)
    output_grad = round_backward(mode, ms.Tensor(x), decimals)

    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_round_bfloat16(mode):
    """Feature: bf16 support. Description: verify bf16 forward/backward. Expectation: match torch."""
    set_mode(mode)
    x = generate_random_input((3, 4), np.float32)
    ms_x = ms.Tensor(x, dtype=ms.bfloat16)
    torch_x = torch.tensor(x, dtype=torch.bfloat16)
    decimals = 2

    expect = generate_expect_forward_output(torch_x, decimals=decimals)
    expect_grad = generate_expect_backward_output(torch_x, decimals=decimals)
    output = round_forward(mode, ms_x, decimals).astype(ms.float32)
    output_grad = round_backward(mode, ms_x, decimals).astype(ms.float32)

    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_round_vmap(mode, batch_size):
    """Feature: vmap support. Description: verify batched forward/backward. Expectation: match torch."""
    set_mode(mode)
    decimals = 2
    x = generate_random_input((batch_size, 5), np.float32)
    ms_x = ms.Tensor(x)

    vmap_forward = vmap(round_forward_func, in_axes=(0, None), out_axes=0)
    single_backward = ops.grad(round_forward_func, (0,))
    vmap_backward = vmap(single_backward, in_axes=(0, None), out_axes=0)
    if mode == "KBK":
        vmap_forward = jit(vmap_forward, backend="ms_backend", jit_level="O0")
        vmap_backward = jit(vmap_backward, backend="ms_backend", jit_level="O0")

    output = vmap_forward(ms_x, decimals)
    output_grad = vmap_backward(ms_x, decimals)

    torch_x = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    expect = generate_expect_forward_output(torch_x, decimals=decimals)
    expect.backward(torch.ones_like(expect))
    expect_grad = torch_x.grad

    allclose_nparray(to_numpy(expect), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)
