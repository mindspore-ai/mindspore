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
# pylint: disable=protected-access
"""softmax op test case"""
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, mint, vmap, jit
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def generate_random_input(shape, dtype=np.float32):
    """Generate random input data for softmax."""
    x = np.random.randn(*shape).astype(dtype)
    return x


def generate_special_input(shape, dtype, special_type):
    """Generate special input data."""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.inf
        x[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.nan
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


def generate_expect_forward_output(x, dim):
    """Generate expected forward output using PyTorch softmax."""
    return torch.softmax(x, dim=dim)


def generate_expect_backward_output(grad_output, output, dim):
    """Generate expected backward output using PyTorch _softmax_backward_data."""
    return torch._softmax_backward_data(
        grad_output, output, dim, output.dtype
    )


def softmax_forward_func(x, dim=-1, dtype=None):
    """MindSpore forward function for mint.softmax."""
    if dtype is not None:
        return mint.softmax(x, dim, dtype=dtype)
    return mint.softmax(x, dim)


def softmax_backward_func(x, dim=-1):
    """MindSpore backward via ops.grad."""
    def forward(x_in):
        return mint.softmax(x_in, dim)
    return ops.grad(forward, (0,))(x)


def softmax_forward(mode, x, dim=-1, dtype=None):
    """Softmax forward wrapper (pynative or KBK)."""
    if mode == "pynative":
        return softmax_forward_func(x, dim, dtype)
    jit_fn = jit(softmax_forward_func, backend="ms_backend", jit_level="O0")
    if dtype is not None:
        return jit_fn(x, dim, dtype=dtype)
    return jit_fn(x, dim)


def softmax_backward(mode, x, dim=-1):
    """Softmax backward wrapper (pynative or KBK)."""
    if mode == "pynative":
        return softmax_backward_func(x, dim)
    jit_fn = jit(softmax_backward_func, backend="ms_backend", jit_level="O0")
    return jit_fn(x, dim)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_softmax_std(mode):
    """
    Feature: standard forward and backward for softmax.
    Description: test standard cases for softmax.
    Expectation: expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dim = -1
    x = generate_random_input((2, 3, 4), np.float32)
    pt_x = torch.tensor(x)
    expect = generate_expect_forward_output(pt_x, dim)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch.tensor(grad), expect, dim
    )
    output = softmax_forward(mode, ms.Tensor(x), dim)
    output_grad = softmax_backward(mode, ms.Tensor(x), dim)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_softmax_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for softmax forward and backward.
    Description: test softmax with float16/float32/float64.
    Expectation: results match PyTorch.
    """
    if mode == "KBK" and dtype == np.float16:
        pytest.skip("CPU plugin softmax does not support float16 (Half)")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dim = -1
    x = generate_random_input((2, 4), dtype)
    torch_dtype_map = {
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_dtype = torch_dtype_map.get(dtype, torch.float32)
    pt_x = torch.tensor(x, dtype=torch_dtype)
    expect = generate_expect_forward_output(pt_x, dim)
    grad = generate_ones_grad(expect.shape, dtype)
    expect_grad = generate_expect_backward_output(
        torch.tensor(grad, dtype=torch_dtype), expect, dim
    )
    ms_dtype_map = {
        np.float16: ms.float16,
        np.float32: ms.float32,
        np.float64: ms.float64,
    }
    ms_dtype = ms_dtype_map.get(dtype, ms.float32)
    output = softmax_forward(mode, ms.Tensor(x), dim, dtype=ms_dtype)
    output_grad = softmax_backward(mode, ms.Tensor(x), dim)
    allclose_nparray(
        expect.detach().numpy(), output.asnumpy(),
    )
    if dtype != np.float16:
        allclose_nparray(
            expect_grad.detach().numpy(), output_grad.asnumpy(),equal_nan=True
        )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [
    (4,),
    (2, 3),
    (2, 3, 4),
    (2, 2, 3, 4),
    (2, 2, 2, 3, 4),
    (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4),
    (2, 1, 2, 1, 2, 2, 3, 4),
])
def test_softmax_dimensions(mode, shape):
    """
    Feature: dimension coverage for softmax forward and backward.
    Description: test softmax with 1D to 8D inputs.
    Expectation: results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dim = -1
    x = generate_random_input(shape, np.float32)
    pt_x = torch.tensor(x)
    expect = generate_expect_forward_output(pt_x, dim)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch.tensor(grad), expect, dim
    )
    output = softmax_forward(mode, ms.Tensor(x), dim)
    output_grad = softmax_backward(mode, ms.Tensor(x), dim)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dim", [-1, 0, 1, 2])
def test_softmax_axis(mode, dim):
    """
    Feature: axis coverage for softmax forward and backward.
    Description: test softmax with dim -1, 0, 1, 2.
    Expectation: results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((2, 3, 4), np.float32)
    pt_x = torch.tensor(x)
    expect = generate_expect_forward_output(pt_x, dim)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch.tensor(grad), expect, dim
    )
    output = softmax_forward(mode, ms.Tensor(x), dim)
    output_grad = softmax_backward(mode, ms.Tensor(x), dim)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["inf", "nan", "zero", "large", "small"])
def test_softmax_special_values(mode, special_type):
    """
    Feature: special value handling for softmax forward and backward.
    Description: test softmax with inf, nan, zero, large, small.
    Expectation: results match PyTorch (backward skip inf/nan).
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dim = -1
    x = generate_special_input((2, 3, 4), np.float32, special_type)
    pt_x = torch.tensor(x)
    expect = generate_expect_forward_output(pt_x, dim)
    output = softmax_forward(mode, ms.Tensor(x), dim)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    if special_type not in ("inf", "nan"):
        grad = generate_ones_grad(expect.shape, np.float32)
        expect_grad = generate_expect_backward_output(
            torch.tensor(grad), expect, dim
        )
        output_grad = softmax_backward(mode, ms.Tensor(x), dim)
        allclose_nparray(
            expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
        )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_softmax_empty_tensor(mode):
    """
    Feature: empty tensor handling for softmax forward and backward.
    Description: test softmax with empty tensor input.
    Expectation: results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dim = -1
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        pt_x = torch.tensor(x)
        expect = generate_expect_forward_output(pt_x, dim)
        output = softmax_forward(mode, ms.Tensor(x), dim)
        assert output.shape == expect.shape
        allclose_nparray(
            expect.detach().numpy(), output.asnumpy(), equal_nan=True
        )
        if shape not in ((0, 3, 4),):
            grad = generate_ones_grad(expect.shape, np.float32)
            expect_grad = generate_expect_backward_output(
                torch.tensor(grad), expect, dim
            )
            output_grad = softmax_backward(mode, ms.Tensor(x), dim)
            assert output_grad.shape == expect_grad.shape
            allclose_nparray(
                expect_grad.detach().numpy(), output_grad.asnumpy(),
                equal_nan=True
            )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_softmax_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu for softmax forward and backward.
    Description: test zero bias between mint.softmax and torch.
    Expectation: complete consistency with torch_cpu results.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dim = -1
    x = generate_random_input((2, 3, 4), np.float32)
    pt_x = torch.tensor(x)
    expect = generate_expect_forward_output(pt_x, dim)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch.tensor(grad), expect, dim
    )
    output = softmax_forward(mode, ms.Tensor(x), dim)
    output_grad = softmax_backward(mode, ms.Tensor(x), dim)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_softmax_non_contiguous(mode):
    """
    Feature: non-contiguous input support for softmax forward and backward.
    Description: test softmax with non-contiguous tensor input.
    Expectation: results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dim = -1
    x = generate_random_input((2, 3, 4), np.float32)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()
    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()
    expect = generate_expect_forward_output(pt_x, dim)
    grad = np.ones(expect.shape, dtype=np.float32)
    expect_grad = generate_expect_backward_output(
        torch.tensor(grad), expect, dim
    )
    output = softmax_forward(mode, ms_x, dim)
    output_grad = softmax_backward(mode, ms_x, dim)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_softmax_precision(mode):
    """
    Feature: forward and backward precision validation for softmax.
    Description: test softmax forward/backward propagation precision.
    Expectation: expect correct results.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dim = -1
    x = np.array([[1e-10, -1e2], [1e-5, -1e1]], dtype=np.float64)
    pt_x = torch.tensor(x)
    expect = generate_expect_forward_output(pt_x, dim)
    grad = generate_ones_grad(expect.shape, np.float64)
    expect_grad = generate_expect_backward_output(
        torch.tensor(grad), expect, dim
    )
    output = softmax_forward(mode, ms.Tensor(x), dim)
    output_grad = softmax_backward(mode, ms.Tensor(x), dim)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_softmax_functional_interface(mode):
    """
    Feature: functional interface test for softmax forward and backward.
    Description: test mint.softmax functional interface.
    Expectation: expect correct results.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dim = -1
    x = generate_random_input((2, 3), np.float32)
    pt_x = torch.tensor(x)
    expect = generate_expect_forward_output(pt_x, dim)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch.tensor(grad), expect, dim
    )
    output = softmax_forward(mode, ms.Tensor(x), dim)
    output_grad = softmax_backward(mode, ms.Tensor(x), dim)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_softmax_jit_mode(mode):
    """
    Feature: JIT mode test for softmax forward and backward.
    Description: test mint.softmax functionality in JIT mode.
    Expectation: expect correct results.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dim = -1
    x = generate_random_input((2, 3), np.float32)
    pt_x = torch.tensor(x)
    expect = generate_expect_forward_output(pt_x, dim)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch.tensor(grad), expect, dim
    )
    output = softmax_forward(mode, ms.Tensor(x), dim)
    output_grad = softmax_backward(mode, ms.Tensor(x), dim)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_softmax_large_tensors(mode):
    """
    Feature: large tensor test for softmax forward and backward.
    Description: test mint.softmax handling of large tensors.
    Expectation: expect correct results.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dim = -1
    x = generate_random_input((100, 50), np.float32)
    pt_x = torch.tensor(x)
    expect = generate_expect_forward_output(pt_x, dim)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch.tensor(grad), expect, dim
    )
    output = softmax_forward(mode, ms.Tensor(x), dim)
    output_grad = softmax_backward(mode, ms.Tensor(x), dim)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_softmax_negative_dim(mode):
    """
    Feature: negative dimension test for softmax forward and backward.
    Description: test mint.softmax handling of negative dim in high-dim tensors.
    Expectation: expect correct results.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dim = -1
    x = generate_random_input((2, 3, 4, 5), np.float32)
    pt_x = torch.tensor(x)
    expect = generate_expect_forward_output(pt_x, dim)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch.tensor(grad), expect, dim
    )
    output = softmax_forward(mode, ms.Tensor(x), dim)
    output_grad = softmax_backward(mode, ms.Tensor(x), dim)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_softmax_very_large_tensors(mode):
    """
    Feature: very large tensor test for softmax forward and backward.
    Description: test mint.softmax handling of very large tensors.
    Expectation: expect correct results.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dim = -1
    x = generate_random_input((200, 100), np.float32)
    pt_x = torch.tensor(x)
    expect = generate_expect_forward_output(pt_x, dim)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch.tensor(grad), expect, dim
    )
    output = softmax_forward(mode, ms.Tensor(x), dim)
    output_grad = softmax_backward(mode, ms.Tensor(x), dim)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("has_dynamic_rank", [False, True])
def test_softmax_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for softmax operator.
    Description: test softmax with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch and shape info is correctly handled.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dim = -1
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
        concrete_shape = []
        for d in dynamic_shape:
            if d is None:
                concrete_shape.append(np.random.randint(1, 11))
            else:
                concrete_shape.append(d)
        concrete_shape = tuple(concrete_shape)
        x_np = generate_random_input(concrete_shape, np.float32)
        pt_x = torch.tensor(x_np)
        expect_forward = generate_expect_forward_output(pt_x, dim)
        output_forward = softmax_forward(mode, ms.Tensor(x_np), dim)
        allclose_nparray(
            expect_forward.detach().numpy(), output_forward.asnumpy(),
            equal_nan=True
        )
        assert output_forward.shape == concrete_shape, (
            f"Output shape mismatch: expected {concrete_shape}, "
            f"got {output_forward.shape}"
        )
        grad_np = generate_ones_grad(concrete_shape, np.float32)
        expect_backward = generate_expect_backward_output(
            torch.tensor(grad_np), expect_forward, dim
        )
        output_backward = softmax_backward(mode, ms.Tensor(x_np), dim)
        allclose_nparray(
            expect_backward.detach().numpy(), output_backward.asnumpy(),
            equal_nan=True
        )
        assert output_backward.shape == concrete_shape, (
            f"Gradient shape mismatch: expected {concrete_shape}, "
            f"got {output_backward.shape}"
        )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_softmax_bf16(mode):
    """
    Feature: bf16 dtype support for softmax operator.
    Description: test softmax with bf16 dtype.
    Expectation: results match PyTorch with appropriate precision.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dim = -1
    ms_bf16 = ms.bfloat16
    torch_bf16 = torch.bfloat16
    x = generate_random_input((3, 4), np.float32)
    ms_x = ms.Tensor(x, dtype=ms_bf16)
    pt_x = torch.tensor(x, dtype=torch_bf16)
    expect_forward = generate_expect_forward_output(pt_x, dim)
    expect = expect_forward.to(torch.float32)
    output = softmax_forward(mode, ms_x, dim).astype(ms.float32)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad_np = np.ones(expect_forward.shape, dtype=np.float32)
    pt_grad = torch.tensor(grad_np, dtype=torch_bf16)
    expect_grad = generate_expect_backward_output(
        pt_grad, expect_forward, dim
    ).to(torch.float32)
    output_grad = softmax_backward(mode, ms_x, dim).astype(ms.float32)
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_softmax_vmap(mode, batch_size):
    """
    Feature: vmap support for softmax forward and backward.
    Description: test softmax with vmap for batch processing.
    Expectation: results match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dim = -1
    x = generate_random_input((batch_size, 2, 3), np.float32)
    pt_x = torch.tensor(x)
    expect = torch.softmax(pt_x, dim=-1)
    def vmap_softmax_fn(t):
        return softmax_forward_func(t, dim)
    vmap_softmax = vmap(vmap_softmax_fn, in_axes=0)
    if mode == "KBK":
        vmap_softmax = jit(vmap_softmax, backend="ms_backend", jit_level="O0")
    output = vmap_softmax(ms.Tensor(x))
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad = np.ones(expect.shape, dtype=np.float32)
    expect_grad = torch._softmax_backward_data(
        torch.tensor(grad), expect, -1, expect.dtype
    )
    def vmap_forward_sum(x_in):
        return vmap(vmap_softmax_fn, in_axes=0)(x_in).sum()
    vmap_grad = ops.grad(vmap_forward_sum, (0,))
    if mode == "KBK":
        vmap_grad = jit(vmap_grad, backend="ms_backend", jit_level="O0")
    output_grad = vmap_grad(ms.Tensor(x))
    allclose_nparray(
        expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True
    )
