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
"""repeat op test case."""
import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import jit, mint, ops, vmap

from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray

np.random.seed(42)

NP_TO_TORCH = {
    np.int8: torch.int8,
    np.uint8: torch.uint8,
    np.int32: torch.int32,
    np.int64: torch.int64,
    np.float16: torch.float16,
    np.float32: torch.float32,
    np.float64: torch.float64,
}

NP_TO_MS = {
    np.int8: ms.int8,
    np.uint8: ms.uint8,
    np.int32: ms.int32,
    np.int64: ms.int64,
    np.float16: ms.float16,
    np.float32: ms.float32,
    np.float64: ms.float64,
}


def generate_random_input(shape, dtype):
    """Generate random test data."""
    if np.issubdtype(dtype, np.integer):
        if dtype == np.uint8:
            return np.random.randint(0, 100, shape).astype(dtype)
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(-2, 2, shape).astype(dtype)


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


def repeat_forward_func(x, repeats, use_sequence=False):
    """MindSpore forward function wrapper."""
    if use_sequence:
        return x.repeat(repeats)
    return x.repeat(*tuple(repeats))


def repeat_backward_func(x, repeats, use_sequence=False):
    """MindSpore backward function wrapper."""
    return ops.grad(repeat_forward_func, (0,))(x, repeats, use_sequence)


def run_with_mode(mode, func, *args):
    """Run function in pynative or KBK mode."""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        return func(*args)
    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    return jit(func, backend="ms_backend", jit_level="O0")(*args)


def check_case(mode, x_np, repeats, check_backward=True, ms_dtype=None, torch_dtype=None, use_sequence=False):
    """Check one repeat case."""
    torch_x = torch.tensor(
        x_np,
        dtype=torch_dtype if torch_dtype is not None else NP_TO_TORCH[x_np.dtype.type],
        requires_grad=check_backward,
    )
    ms_x = ms.Tensor(x_np, dtype=ms_dtype if ms_dtype is not None else NP_TO_MS[x_np.dtype.type])

    expect = torch_x.repeat(*tuple(repeats))
    output = run_with_mode(mode, repeat_forward_func, ms_x, repeats, use_sequence)
    allclose_nparray(to_numpy_torch(expect), to_numpy_ms(output), equal_nan=True)

    if check_backward:
        expect.backward(torch.ones_like(expect))
        output_grad = run_with_mode(mode, repeat_backward_func, ms_x, repeats, use_sequence)
        allclose_nparray(to_numpy_torch(torch_x.grad), to_numpy_ms(output_grad), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_repeat_std(mode):
    """
    Feature: standard repeat forward/backward.
    Description: verify Tensor.repeat with normal tuple repeats.
    Expectation: results match torch.
    """
    x_np = generate_random_input((2, 3), np.float32)
    check_case(mode, x_np, repeats=(2, 1), check_backward=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("repeats", [(2, 3), [2, 3]])
def test_repeat_sequence_overload(mode, repeats):
    """
    Feature: sequence overload support.
    Description: verify Tensor.repeat(repeats=sequence) with tuple/list inputs.
    Expectation: results match torch.
    """
    x_np = generate_random_input((2, 3), np.float32)
    check_case(mode, x_np, repeats=repeats, check_backward=True, use_sequence=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int8, np.uint8, np.int32, np.int64])
def test_repeat_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage.
    Description: verify repeat with supported dtypes.
    Expectation: forward matches torch; backward matches torch for float dtypes.
    """
    x_np = generate_random_input((2, 3), dtype)
    need_backward = np.issubdtype(dtype, np.floating)
    check_case(mode, x_np, repeats=(2, 2), check_backward=need_backward)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape,repeats",
    [
        ((), (2,)),
        ((2,), (3,)),
        ((2, 3), (2, 1)),
        ((2, 2, 3), (1, 2, 1)),
        ((2, 2, 2, 2), (1, 1, 2, 1)),
        ((2, 2, 2, 2, 2), (1, 1, 1, 2, 1)),
        ((2, 2, 2, 2, 2, 2), (1, 1, 1, 1, 2, 1)),
        ((2, 2, 2, 2, 2, 2, 2), (1, 1, 1, 1, 1, 2, 1)),
        ((2, 2, 2, 2, 2, 2, 2, 2), (1, 1, 1, 1, 1, 1, 2, 1)),
    ],
)
def test_repeat_dimensions(mode, shape, repeats):
    """
    Feature: dimension coverage.
    Description: verify 0D-8D input coverage.
    Expectation: forward/backward match torch.
    """
    x_np = generate_random_input(shape, np.float32)
    check_case(mode, x_np, repeats=repeats, check_backward=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape,repeats", [((0,), (3,)), ((0, 3), (2, 1))])
def test_repeat_empty_tensor(mode, shape, repeats):
    """
    Feature: empty tensor support.
    Description: verify repeat on empty inputs.
    Expectation: forward/backward match torch.
    """
    x_np = generate_random_input(shape, np.float32)
    check_case(mode, x_np, repeats=repeats, check_backward=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special", ["inf", "nan"])
def test_repeat_special_values(mode, special):
    """
    Feature: special value handling.
    Description: verify inf/nan propagation and backward stability.
    Expectation: forward/backward match torch.
    """
    x_np = np.array([[1.0, -2.0], [3.0, 4.0]], dtype=np.float32)
    if special == "inf":
        x_np[0, 0] = np.inf
        x_np[1, 1] = -np.inf
    else:
        x_np[0, 1] = np.nan
    check_case(mode, x_np, repeats=(2, 2), check_backward=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_repeat_non_contiguous(mode):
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

    repeats = (2, 1, 1)
    expect = pt_x.repeat(*repeats)
    output = run_with_mode(mode, repeat_forward_func, ms_x, repeats, False)
    allclose_nparray(to_numpy_torch(expect), to_numpy_ms(output), equal_nan=True)

    expect.backward(torch.ones_like(expect))
    output_grad = run_with_mode(mode, repeat_backward_func, ms_x, repeats, False)
    allclose_nparray(to_numpy_torch(pt_x.grad), to_numpy_ms(output_grad), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("has_dynamic_rank", [False, True])
def test_repeat_dynamic_shape_style(mode, has_dynamic_rank):
    """
    Feature: dynamic shape/rank style coverage.
    Description: verify multiple dynamic-like shape and repeats combinations.
    Expectation: forward/backward match torch.
    """
    base_shapes = [(None,), (2, None), (2, None, 3)]
    if has_dynamic_rank:
        base_shapes.extend([(None, None), (None, None, None)])

    for shape_tmpl in base_shapes:
        concrete_shape = tuple(np.random.randint(1, 4) if item is None else item for item in shape_tmpl)
        x_np = generate_random_input(concrete_shape, np.float32)

        rank = len(concrete_shape)
        if rank == 0:
            repeats = (2,)
        else:
            repeats = tuple([1] + [2 if i == rank - 1 else 1 for i in range(rank)])
        check_case(mode, x_np, repeats=repeats, check_backward=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_repeat_bfloat16(mode):
    """
    Feature: bfloat16 dtype support.
    Description: verify repeat forward/backward with bfloat16 tensors.
    Expectation: results match torch.
    """
    x_np = generate_random_input((2, 3), np.float32)
    check_case(
        mode,
        x_np,
        repeats=(2, 1),
        check_backward=True,
        ms_dtype=ms.bfloat16,
        torch_dtype=torch.bfloat16,
    )


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_repeat_vmap(mode, batch_size):
    """
    Feature: vmap support for repeat operator.
    Description: verify repeat forward/backward with vmap for batch processing.
    Expectation: results match torch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = generate_random_input((batch_size, 2, 3), np.float32)
    repeats = (2, 1)

    pt_x = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    # (B, 2, 3) -> (B, 4, 3)
    expect = pt_x.repeat(1, *repeats)
    grad_np = np.ones(expect.shape, dtype=expect.detach().numpy().dtype)
    expect.backward(torch.tensor(grad_np))
    expect_grad = pt_x.grad

    def batched_forward(x):
        return x.repeat(*repeats)

    vmap_fwd = vmap(batched_forward, in_axes=0)
    if mode == "KBK":
        vmap_fwd = jit(vmap_fwd, backend="ms_backend", jit_level="O0")

    ms_x = ms.Tensor(x_np, dtype=ms.float32)
    output = vmap_fwd(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    def batched_loss(x, grad_out):
        return (vmap_fwd(x) * grad_out).sum()

    def batched_backward(x, grad_out):
        return ops.grad(batched_loss, (0,))(x, grad_out)

    if mode == "KBK":
        batched_backward = jit(batched_backward, backend="ms_backend", jit_level="O0")

    ms_grad = ms.Tensor(grad_np, dtype=ms.float32)
    output_grad = batched_backward(ms_x, ms_grad)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)
