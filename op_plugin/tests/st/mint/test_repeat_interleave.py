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
"""repeat_interleave op test case."""
import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import jit, mint, ops, vmap

from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray

np.random.seed(42)

RTOL = 0
ATOL = 0

NP_TO_TORCH = {
    np.bool_: torch.bool,
    np.int8: torch.int8,
    np.uint8: torch.uint8,
    np.int16: torch.int16,
    np.int32: torch.int32,
    np.int64: torch.int64,
    np.float16: torch.float16,
    np.float32: torch.float32,
    np.float64: torch.float64,
    np.complex64: torch.complex64,
    np.complex128: torch.complex128,
}

NP_TO_MS = {
    np.bool_: ms.bool_,
    np.int8: ms.int8,
    np.uint8: ms.uint8,
    np.int16: ms.int16,
    np.int32: ms.int32,
    np.int64: ms.int64,
    np.float16: ms.float16,
    np.float32: ms.float32,
    np.float64: ms.float64,
    np.complex64: ms.complex64,
    np.complex128: ms.complex128,
}


def generate_random_input(shape, dtype):
    """Generate random test data."""
    if np.issubdtype(dtype, np.bool_):
        return np.random.choice([False, True], size=shape).astype(dtype)
    if np.issubdtype(dtype, np.integer):
        if dtype == np.uint8:
            return np.random.randint(0, 100, shape).astype(dtype)
        return np.random.randint(-100, 100, shape).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        real_dtype = np.float32 if dtype == np.complex64 else np.float64
        real = np.random.uniform(-2, 2, shape).astype(real_dtype)
        imag = np.random.uniform(-2, 2, shape).astype(real_dtype)
        return (real + 1j * imag).astype(dtype)
    return np.random.uniform(-2, 2, shape).astype(dtype)


def generate_value_range_input(shape, dtype, range_type):
    """Generate special value-range inputs."""
    if np.issubdtype(dtype, np.bool_):
        if range_type == "zero":
            return np.zeros(shape, dtype=np.bool_)
        return np.ones(shape, dtype=np.bool_)

    if np.issubdtype(dtype, np.integer):
        if range_type == "zero":
            return np.zeros(shape, dtype=dtype)
        if range_type == "negative":
            if dtype == np.uint8:
                return np.full(shape, 7, dtype=dtype)
            return np.full(shape, -7, dtype=dtype)
        if range_type == "large":
            value = 120 if dtype == np.int8 else 250 if dtype == np.uint8 else 32760 if dtype == np.int16 else 10 ** 6
            return np.full(shape, value, dtype=dtype)
        return np.full(shape, 1, dtype=dtype)

    if np.issubdtype(dtype, np.complexfloating):
        real_dtype = np.float32 if dtype == np.complex64 else np.float64
        if range_type == "zero":
            return np.zeros(shape, dtype=dtype)
        if range_type == "negative":
            real = np.full(shape, -3.5, dtype=real_dtype)
            imag = np.full(shape, -1.25, dtype=real_dtype)
            return (real + 1j * imag).astype(dtype)
        if range_type == "large":
            real = np.full(shape, 1e6, dtype=real_dtype)
            imag = np.full(shape, -1e6, dtype=real_dtype)
            return (real + 1j * imag).astype(dtype)
        real = np.full(shape, 1e-6, dtype=real_dtype)
        imag = np.full(shape, -1e-6, dtype=real_dtype)
        return (real + 1j * imag).astype(dtype)

    if range_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if range_type == "negative":
        return np.full(shape, -3.5, dtype=dtype)
    if range_type == "large":
        return np.full(shape, 1e6, dtype=dtype)
    return np.full(shape, 1e-6, dtype=dtype)


def to_numpy_ms(tensor):
    """Convert MindSpore tensor to numpy for comparison."""
    if tensor.dtype == ms.bfloat16:
        return tensor.float().asnumpy()
    return tensor.asnumpy()


def to_numpy_torch(tensor):
    """Convert torch tensor to numpy for comparison."""
    if tensor.dtype == torch.bfloat16:
        return tensor.float().detach().numpy()
    return tensor.detach().numpy()


def need_backward(dtype):
    """Only floating point and complex types need backward."""
    return np.issubdtype(dtype, np.floating) or np.issubdtype(dtype, np.complexfloating)


def repeat_interleave_forward_func(x, repeats, dim=None, output_size=None):
    """MindSpore functional forward wrapper."""
    return mint.repeat_interleave(x, repeats, dim=dim, output_size=output_size)


def repeat_interleave_forward_tensor_func(x, repeats, dim=None, output_size=None):
    """MindSpore tensor method forward wrapper."""
    return x.repeat_interleave(repeats, dim, output_size=output_size)


def _sum_repeat_interleave_functional(inp, rep, axis, size):
    """Functional scalarized wrapper for backward."""
    out = repeat_interleave_forward_func(inp, rep, axis, size)
    if inp.dtype in (ms.complex64, ms.complex128):
        return ops.real(out).sum()
    return out.sum()


def _sum_repeat_interleave_tensor(inp, rep, axis, size):
    """Tensor-method scalarized wrapper for backward."""
    out = repeat_interleave_forward_tensor_func(inp, rep, axis, size)
    if inp.dtype in (ms.complex64, ms.complex128):
        return ops.real(out).sum()
    return out.sum()


def repeat_interleave_backward_func(x, repeats, dim=None, output_size=None):
    """MindSpore functional backward wrapper."""
    return ops.grad(_sum_repeat_interleave_functional, (0,))(x, repeats, dim, output_size)


def repeat_interleave_backward_tensor_func(x, repeats, dim=None, output_size=None):
    """MindSpore tensor-method backward wrapper."""
    return ops.grad(_sum_repeat_interleave_tensor, (0,))(x, repeats, dim, output_size)


def run_with_mode(mode, func, *args):
    """Run function in pynative or KBK mode."""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        return func(*args)
    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    return jit(func, backend="ms_backend", jit_level="O0")(*args)


def create_torch_tensor(x_np, torch_dtype=None, requires_grad=False):
    """Create torch tensor with optional dtype override."""
    dtype = torch_dtype if torch_dtype is not None else NP_TO_TORCH[x_np.dtype.type]
    return torch.tensor(x_np, dtype=dtype, requires_grad=requires_grad)


def create_ms_tensor(x_np, ms_dtype=None):
    """Create MindSpore tensor with optional dtype override."""
    dtype = ms_dtype if ms_dtype is not None else NP_TO_MS[x_np.dtype.type]
    return ms.Tensor(x_np, dtype=dtype)


def check_case(
    mode,
    forward_func,
    backward_func,
    x_np,
    repeats,
    torch_repeats=None,
    dim=None,
    output_size=None,
    check_backward=True,
    ms_dtype=None,
    torch_dtype=None,
):
    """Run one repeat_interleave case and compare with PyTorch."""
    torch_x = create_torch_tensor(x_np, torch_dtype=torch_dtype, requires_grad=check_backward)
    ms_x = create_ms_tensor(x_np, ms_dtype=ms_dtype)

    ref_repeats = repeats if torch_repeats is None else torch_repeats
    expect = torch.repeat_interleave(torch_x, repeats=ref_repeats, dim=dim, output_size=output_size)
    output = run_with_mode(mode, forward_func, ms_x, repeats, dim, output_size)
    allclose_nparray(to_numpy_torch(expect), to_numpy_ms(output), rtol=RTOL, atol=ATOL, equal_nan=True)

    if check_backward:
        if torch_x.dtype.is_complex:
            expect.real.sum().backward()
        else:
            expect.sum().backward()
        output_grad = run_with_mode(mode, backward_func, ms_x, repeats, dim, output_size)
        allclose_nparray(to_numpy_torch(torch_x.grad), to_numpy_ms(output_grad), rtol=RTOL, atol=ATOL, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_repeat_interleave_functional_interface(mode):
    """
    Feature: functional interface coverage.
    Description: verify mint.repeat_interleave with scalar repeats.
    Expectation: results match torch.
    """
    x_np = generate_random_input((2, 3), np.float32)
    check_case(mode, repeat_interleave_forward_func, repeat_interleave_backward_func, x_np, repeats=2, dim=1,
               check_backward=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_repeat_interleave_tensor_interface(mode):
    """
    Feature: tensor interface coverage.
    Description: verify Tensor.repeat_interleave with tensor repeats.
    Expectation: results match torch.
    """
    x_np = generate_random_input((2, 3), np.float32)
    repeats_np = np.array([1, 0, 2], dtype=np.int64)
    check_case(
        mode,
        repeat_interleave_forward_tensor_func,
        repeat_interleave_backward_tensor_func,
        x_np,
        repeats=create_ms_tensor(repeats_np, ms.int64),
        torch_repeats=torch.tensor(repeats_np, dtype=torch.int64),
        dim=1,
        output_size=3,
        check_backward=True,
    )


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_repeat_interleave_default_flatten(mode):
    """
    Feature: default parameter coverage.
    Description: verify default dim=None and output_size=None flatten behavior.
    Expectation: results match torch.
    """
    x_np = generate_random_input((2, 3), np.float32)
    check_case(mode, repeat_interleave_forward_func, repeat_interleave_backward_func, x_np, repeats=2, dim=None,
               output_size=None, check_backward=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "dtype",
    [
        np.bool_,
        np.int8,
        np.uint8,
        np.int16,
        np.int32,
        np.int64,
        np.float16,
        np.float32,
        np.float64,
        np.complex64,
        np.complex128,
    ],
)
def test_repeat_interleave_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage.
    Description: verify scalar repeats for all supported CPU-aligned dtypes.
    Expectation: forward matches torch; backward runs only for float and complex dtypes.
    """
    x_np = generate_random_input((2, 3, 4), dtype)
    check_case(mode, repeat_interleave_forward_func, repeat_interleave_backward_func, x_np, repeats=2, dim=2,
               check_backward=need_backward(dtype))


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_repeat_interleave_bfloat16(mode):
    """
    Feature: bfloat16 dtype support.
    Description: verify scalar repeats forward/backward with bfloat16 tensors.
    Expectation: results match torch.
    """
    x_np = generate_random_input((2, 3), np.float32)
    check_case(
        mode,
        repeat_interleave_forward_func,
        repeat_interleave_backward_func,
        x_np,
        repeats=2,
        dim=1,
        output_size=6,
        check_backward=True,
        ms_dtype=ms.bfloat16,
        torch_dtype=torch.bfloat16,
    )


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_repeat_interleave_repeats_input_types(mode):
    """
    Feature: repeats input type coverage.
    Description: verify python int, numpy scalars, int32 Tensor and int64 Tensor repeats.
    Expectation: results match torch.
    """
    x_np = generate_random_input((3, 4), np.float32)

    check_case(mode, repeat_interleave_forward_func, repeat_interleave_backward_func, x_np, repeats=2, dim=1,
               check_backward=True)
    if mode == "pynative":
        check_case(mode, repeat_interleave_forward_func, repeat_interleave_backward_func, x_np, repeats=np.int32(2),
                   dim=1, check_backward=True)
        check_case(mode, repeat_interleave_forward_func, repeat_interleave_backward_func, x_np, repeats=np.int64(2),
                   dim=1, check_backward=True)

    repeats_tensor_np = np.array([1, 2, 0, 1], dtype=np.int32)
    check_case(
        mode,
        repeat_interleave_forward_func,
        repeat_interleave_backward_func,
        x_np,
        repeats=create_ms_tensor(repeats_tensor_np, ms.int32),
        torch_repeats=torch.tensor(repeats_tensor_np, dtype=torch.int32),
        dim=1,
        output_size=4,
        check_backward=True,
    )
    check_case(
        mode,
        repeat_interleave_forward_func,
        repeat_interleave_backward_func,
        x_np,
        repeats=create_ms_tensor(repeats_tensor_np.astype(np.int64), ms.int64),
        torch_repeats=torch.tensor(repeats_tensor_np.astype(np.int64), dtype=torch.int64),
        dim=1,
        output_size=4,
        check_backward=True,
    )


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape,dim",
    [
        ((), None),
        ((2,), 0),
        ((2, 3), 1),
        ((2, 2, 3), -1),
        ((2, 2, 2, 2), -1),
        ((2, 2, 2, 2, 2), -1),
        ((2, 2, 2, 2, 2, 2), -1),
        ((2, 2, 2, 2, 2, 2, 2), -1),
        ((2, 2, 2, 2, 2, 2, 2, 2), -1),
    ],
)
def test_repeat_interleave_dimensions(mode, shape, dim):
    """
    Feature: dimension coverage.
    Description: verify 0D-8D input coverage.
    Expectation: forward/backward match torch.
    """
    x_np = generate_random_input(shape, np.float32)
    check_case(mode, repeat_interleave_forward_func, repeat_interleave_backward_func, x_np, repeats=2, dim=dim,
               check_backward=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("range_type", ["zero", "negative", "large", "small"])
@pytest.mark.parametrize("dtype", [np.int16, np.float32, np.complex64])
def test_repeat_interleave_value_ranges(mode, range_type, dtype):
    """
    Feature: input value range coverage.
    Description: verify zero, negative, large and small values.
    Expectation: results match torch.
    """
    x_np = generate_value_range_input((2, 3), dtype, range_type)
    check_case(mode, repeat_interleave_forward_func, repeat_interleave_backward_func, x_np, repeats=2, dim=1,
               check_backward=need_backward(dtype))


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_repeat_interleave_empty_tensor(mode):
    """
    Feature: empty tensor support.
    Description: verify empty input and zero-repeat empty output.
    Expectation: forward results match torch.
    """
    x_np = generate_random_input((0, 3), np.float32)
    check_case(mode, repeat_interleave_forward_func, repeat_interleave_backward_func, x_np, repeats=2, dim=0,
               output_size=0, check_backward=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_repeat_interleave_zero_repeats_backward(mode):
    """
    Feature: zero repeats backward coverage.
    Description: verify zero-repeat output and zero gradient propagation.
    Expectation: forward/backward match torch.
    """
    x_np = generate_random_input((2, 3), np.float32)
    check_case(mode, repeat_interleave_forward_func, repeat_interleave_backward_func, x_np, repeats=0, dim=1,
               output_size=0, check_backward=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special", ["inf", "nan", "complex_inf_nan"])
def test_repeat_interleave_special_values(mode, special):
    """
    Feature: special value handling.
    Description: verify inf/nan propagation for float and complex inputs.
    Expectation: forward/backward match torch.
    """
    if special == "complex_inf_nan":
        x_np = np.array(
            [[np.inf + 1j, 2 - 3j], [1 + np.nan * 1j, -np.inf + 4j]],
            dtype=np.complex64,
        )
        check_case(mode, repeat_interleave_forward_func, repeat_interleave_backward_func, x_np, repeats=2, dim=0,
                   check_backward=True)
        return

    x_np = np.array([[1.0, -2.0], [3.0, 4.0]], dtype=np.float32)
    if special == "inf":
        x_np[0, 0] = np.inf
        x_np[1, 1] = -np.inf
    else:
        x_np[0, 1] = np.nan
    check_case(mode, repeat_interleave_forward_func, repeat_interleave_backward_func, x_np, repeats=2, dim=0,
               check_backward=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_repeat_interleave_constraints(mode):
    """
    Feature: legal constraint combination coverage.
    Description: verify negative dim, output_size and repeats-length-matching cases.
    Expectation: results match torch.
    """
    x_np = generate_random_input((2, 3, 4), np.float32)
    repeats_np = np.array([1, 0, 2, 1], dtype=np.int64)
    check_case(
        mode,
        repeat_interleave_forward_func,
        repeat_interleave_backward_func,
        x_np,
        repeats=create_ms_tensor(repeats_np, ms.int64),
        torch_repeats=torch.tensor(repeats_np, dtype=torch.int64),
        dim=-1,
        output_size=4,
        check_backward=True,
    )

    flatten_repeats_np = np.ones(x_np.size, dtype=np.int64)
    check_case(
        mode,
        repeat_interleave_forward_func,
        repeat_interleave_backward_func,
        x_np,
        repeats=create_ms_tensor(flatten_repeats_np, ms.int64),
        torch_repeats=torch.tensor(flatten_repeats_np, dtype=torch.int64),
        dim=None,
        output_size=int(flatten_repeats_np.sum()),
        check_backward=True,
    )


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_repeat_interleave_backward_float_complex(mode):
    """
    Feature: backward coverage.
    Description: verify backward only for floating-point and complex inputs.
    Expectation: gradients match torch.
    """
    for dtype in (np.float16, np.float32, np.float64, np.complex64, np.complex128):
        x_np = generate_random_input((2, 3), dtype)
        check_case(mode, repeat_interleave_forward_func, repeat_interleave_backward_func, x_np, repeats=2, dim=1,
                   check_backward=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_repeat_interleave_non_contiguous(mode):
    """
    Feature: non-contiguous input support.
    Description: verify forward/backward on transpose-built non-contiguous input.
    Expectation: results match torch.
    """
    x_np = generate_random_input((2, 3, 4), np.float32)

    pt_x = torch.tensor(x_np, dtype=torch.float32).transpose(0, 1).detach().clone().requires_grad_(True)
    ms_x = mint.transpose(ms.Tensor(x_np, dtype=ms.float32), 0, 1)
    assert not pt_x.is_contiguous()
    assert not ms_x.is_contiguous()

    repeats_np = np.array([2, 1], dtype=np.int64)
    torch_repeats = torch.tensor(repeats_np, dtype=torch.int64)
    ms_repeats = ms.Tensor(repeats_np, dtype=ms.int64)

    expect = torch.repeat_interleave(pt_x, repeats=torch_repeats, dim=1, output_size=3)
    output = run_with_mode(mode, repeat_interleave_forward_func, ms_x, ms_repeats, 1, 3)
    allclose_nparray(to_numpy_torch(expect), to_numpy_ms(output), rtol=RTOL, atol=ATOL, equal_nan=True)

    expect.sum().backward()
    output_grad = run_with_mode(mode, repeat_interleave_backward_func, ms_x, ms_repeats, 1, 3)
    allclose_nparray(to_numpy_torch(pt_x.grad), to_numpy_ms(output_grad), rtol=RTOL, atol=ATOL, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("has_dynamic_rank", [False, True])
def test_repeat_interleave_dynamic_shape_rank_attr(mode, has_dynamic_rank):
    """
    Feature: dynamic shape/rank/attribute coverage.
    Description: verify dynamic-like shape, rank, dim and output_size combinations.
    Expectation: forward/backward match torch.
    """
    base_shapes = [(None, 3), (2, None, 4), (None, None)]
    if has_dynamic_rank:
        base_shapes.extend([(None,), (None, None, None)])

    for shape_tmpl in base_shapes:
        concrete_shape = tuple(np.random.randint(1, 5) if item is None else item for item in shape_tmpl)
        x_np = generate_random_input(concrete_shape, np.float32)

        check_case(mode, repeat_interleave_forward_func, repeat_interleave_backward_func, x_np, repeats=2, dim=-1,
                   output_size=None, check_backward=True)

        flatten_size = int(np.prod(concrete_shape))
        repeats_np = np.ones(flatten_size, dtype=np.int64)
        check_case(
            mode,
            repeat_interleave_forward_func,
            repeat_interleave_backward_func,
            x_np,
            repeats=create_ms_tensor(repeats_np, ms.int64),
            torch_repeats=torch.tensor(repeats_np, dtype=torch.int64),
            dim=None,
            output_size=flatten_size,
            check_backward=True,
        )


def _repeat_interleave_vmap_body(inp):
    return repeat_interleave_forward_func(inp, 2, 1)


def repeat_interleave_vmap_forward(x):
    """Vmap forward helper."""
    return vmap(_repeat_interleave_vmap_body, in_axes=0)(x)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_repeat_interleave_vmap(mode, batch_size):
    """
    Feature: vmap support.
    Description: verify vmap with batch sizes 8, 16, 32, 64 and 128.
    Expectation: forward/backward match torch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = generate_random_input((batch_size, 2, 3), np.float32)
    torch_x = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    expect = torch.repeat_interleave(torch_x, repeats=2, dim=2)
    output = repeat_interleave_vmap_forward(ms.Tensor(x_np, dtype=ms.float32))
    allclose_nparray(to_numpy_torch(expect), to_numpy_ms(output), rtol=RTOL, atol=ATOL, equal_nan=True)

    expect.sum().backward()

    def vmap_forward_sum(inp):
        out = repeat_interleave_vmap_forward(inp)
        return out.sum()

    output_grad = ops.grad(vmap_forward_sum, (0,))(ms.Tensor(x_np, dtype=ms.float32))
    allclose_nparray(to_numpy_torch(torch_x.grad), to_numpy_ms(output_grad), rtol=RTOL, atol=ATOL, equal_nan=True)
