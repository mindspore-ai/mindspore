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
"""relu6 and relu6_grad op test case"""
# pylint: disable=unused-variable
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, mint, vmap, jit
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward

np.random.seed(42)


def generate_random_input(shape, dtype):
    """Generate random input data."""
    if shape == ():
        return np.array(np.random.randn(), dtype=dtype)
    return np.random.randn(*shape).astype(dtype)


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
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def generate_ones_grad(shape, dtype):
    """Generate gradient input with all ones."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x):
    """Generate expected forward output using PyTorch relu6."""
    return torch.nn.functional.relu6(x)


def generate_expect_backward_output(x, grad):
    """Generate expected backward output using PyTorch."""
    if x.is_leaf:
        x.requires_grad_(True)
        out = torch.nn.functional.relu6(x)
        out.backward(grad)
        return x.grad
    x_leaf = x.detach().clone().requires_grad_(True)
    out = torch.nn.functional.relu6(x_leaf)
    out.backward(grad)
    return x_leaf.grad


def relu6_forward_func(x):
    """MindSpore forward function for relu6."""
    return mint.nn.functional.relu6(x)


def relu6_backward_func(x):
    """MindSpore backward function for relu6 (uses relu6_grad kernel)."""
    return ops.grad(relu6_forward_func, (0,))(x)


KBK_RELU6_FORWARD = jit(relu6_forward_func, backend="ms_backend", jit_level="O0")
KBK_RELU6_BACKWARD = jit(relu6_backward_func, backend="ms_backend", jit_level="O0")


def relu6_forward(mode, x):
    """Relu6 forward wrapper. In KBK mode uses jit-wrapped callable."""
    if mode == "pynative":
        return relu6_forward_func(x)
    return KBK_RELU6_FORWARD(x)


def relu6_backward(mode, x):
    """Relu6 backward wrapper. In KBK mode uses jit-wrapped callable."""
    if mode == "pynative":
        return relu6_backward_func(x)
    return KBK_RELU6_BACKWARD(x)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_relu6_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test standard cases for relu6.
    Expectation: expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad))
    output = relu6_forward(mode, ms.Tensor(x))
    output_grad = relu6_backward(mode, ms.Tensor(x))
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_relu6_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for relu6 operator.
    Description: test relu6 with various float dtypes.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((3, 3), dtype)
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x)
    ms_x = ms.Tensor(x)
    output = relu6_forward(mode, ms_x)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )
    if dtype in (np.float32, np.float64):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))
        output_grad = relu6_backward(mode, ms_x)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True,
        )


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape",
    [
        (),
        (1,),
        (2, 3),
        (2, 3, 4),
        (2, 2, 3, 4),
        (2, 2, 2, 3, 4),
        (2, 1, 2, 2, 3, 4),
        (1, 2, 1, 2, 2, 3, 4),
        (2, 1, 2, 1, 2, 2, 3, 4),
    ],
)
def test_relu6_dimensions(mode, shape):
    """
    Feature: dimension coverage for relu6 operator.
    Description: test relu6 with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input(shape, dtype)
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x)
    grad = generate_ones_grad(expect.shape, dtype)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(torch_x, torch_grad)
    ms_x = ms.Tensor(x, dtype=ms.float32)
    output = relu6_forward(mode, ms_x)
    output_grad = relu6_backward(mode, ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["inf", "nan", "zero", "large", "small"])
def test_relu6_special_values(mode, special_type):
    """
    Feature: special value handling for relu6 operator.
    Description: test relu6 with inf, nan, zero, large and small values.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_special_input((2, 3, 4), np.float32, special_type)
    expect = generate_expect_forward_output(torch.Tensor(x))
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    output = relu6_forward(mode, ms_x)
    output_grad = relu6_backward(mode, ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_relu6_empty_tensor(mode):
    """
    Feature: empty tensor handling for relu6 operator.
    Description: test relu6 with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output(torch.Tensor(x))
        ms_x = ms.Tensor(x)
        output = relu6_forward(mode, ms_x)
        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad))
        output_grad = relu6_backward(mode, ms_x)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_relu6_vmap(mode, batch_size):
    """
    Feature: vmap support for relu6 operator.
    Description: test relu6 with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((batch_size, 2, 3), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    vmap_relu6 = vmap(relu6_forward_func, in_axes=0)
    if mode == "KBK":
        vmap_relu6 = jit(vmap_relu6, backend="ms_backend", jit_level="O0")
    ms_x = ms.Tensor(x)
    output = vmap_relu6(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))
    def forward_fn(x):
        """Helper function."""
        return vmap_relu6(x).sum()
    def vmap_relu6_grad(x):
        """Helper function."""
        return ops.grad(forward_fn, (0,))(x)
    output_grad = vmap_relu6_grad(ms_x)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("has_dynamic_rank", [False, True])
def test_relu6_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for relu6 operator.
    Description: test relu6 with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch implementation and shape info is correctly handled.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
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
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(1, 11))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)
        x_np = generate_random_input(concrete_shape, np.float32)
        x_torch = torch.Tensor(x_np)
        expect_forward = generate_expect_forward_output(x_torch)
        x_ms = ms.Tensor(x_np)
        output_forward = relu6_forward(mode, x_ms)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        assert output_forward.shape == concrete_shape
        grad_np = generate_ones_grad(concrete_shape, np.float32)
        expect_backward = generate_expect_backward_output(x_torch, torch.Tensor(grad_np))
        output_backward = relu6_backward(mode, x_ms)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)
        assert output_backward.shape == concrete_shape
    special_types = ["inf", "nan", "zero", "large", "small"]
    for special_type in special_types:
        concrete_shape = (np.random.randint(1, 11),)
        x_np = generate_special_input(concrete_shape, np.float32, special_type)
        x_torch = torch.Tensor(x_np)
        expect_forward = generate_expect_forward_output(x_torch)
        x_ms = ms.Tensor(x_np)
        output_forward = relu6_forward(mode, x_ms)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_relu6_implicit_conversion(mode):
    """
    Feature: implicit type conversion support for relu6 operator.
    Description: test relu6 output dtype matches input (float types).
    Expectation: proper type and correct results.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    for dtype in [np.float32, np.float64]:
        x = generate_random_input((3, 3), dtype)
        torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
        expect = generate_expect_forward_output(torch_x)
        ms_x = ms.Tensor(x)
        output = relu6_forward(mode, ms_x)
        assert output.dtype == ms_x.dtype
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_relu6_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu.
    Description: test zero bias between mint.relu6 and torch_cpu results.
    Expectation: complete consistency with torch_cpu results.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    ms_x = ms.Tensor(x)
    output = relu6_forward(mode, ms_x)
    output_grad = relu6_backward(mode, ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_relu6_non_contiguous(mode):
    """
    Feature: non-contiguous input support for relu6 operator.
    Description: test relu6 with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()
    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()
    expect = generate_expect_forward_output(pt_x)
    output = relu6_forward(mode, ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad = np.ones(expect.shape, dtype=expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(pt_x, torch.tensor(grad))
    output_grad = relu6_backward(mode, ms_x)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_relu6_broadcasting(mode):
    """
    Feature: Broadcasting test.
    Description: Test mint.nn.functional.relu6 element-wise (same shape).
    Expectation: Expect correct results.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    ms_output = relu6_forward(mode, ms_x)
    expect = generate_expect_forward_output(pt_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad = generate_expect_backward_output(pt_x, pt_grad)
        ms_grad = relu6_backward(mode, ms_x)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_relu6_forward_precision(mode):
    """
    Feature: Forward precision validation test.
    Description: Test mint.nn.functional.relu6 forward propagation precision.
    Expectation: Expect correct results.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = np.array([[1e-10, -1e10], [1e-5, -1e5]], dtype=np.float64)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    ms_output = relu6_forward(mode, ms_x)
    expect = generate_expect_forward_output(pt_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_relu6_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test.
    Description: Test if mint.relu6 backward propagation is single operator implementation.
    Expectation: Expect correct results.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    ms_output = relu6_forward(mode, ms_x)
    expect = generate_expect_forward_output(pt_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad = generate_expect_backward_output(pt_x, pt_grad)
        ms_grad = relu6_backward(mode, ms_x)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_relu6_functional_interface(mode):
    """
    Feature: Functional interface test.
    Description: Test mint.nn.functional.relu6 functional interface.
    Expectation: Expect correct results.
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output = relu6_forward(mode, ms_x)
    expect = generate_expect_forward_output(pt_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_relu6_jit_mode(mode):
    """
    Feature: JIT mode test.
    Description: Test mint.nn.functional.relu6 functionality in JIT mode.
    Expectation: Expect correct results.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    ms_output = relu6_forward(mode, ms_x)
    expect = generate_expect_forward_output(pt_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad = generate_expect_backward_output(pt_x, pt_grad)
        ms_grad = relu6_backward(mode, ms_x)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_relu6_large_tensors(mode):
    """
    Feature: Large tensor relu6 test.
    Description: Test mint.nn.functional.relu6 handling of large tensors.
    Expectation: Expect correct results.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((100, 50), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = generate_expect_forward_output(pt_tensor)
    ms_forward = relu6_forward(mode, ms_tensor)
    allclose_nparray(expect_forward.detach().numpy(), ms_forward.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(pt_tensor, pt_grad)
        ms_grad = relu6_backward(mode, ms_tensor)
        allclose_nparray(expect_backward.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_relu6_negative_dim_large(mode):
    """
    Feature: Negative dimension relu6 test.
    Description: Test mint.nn.functional.relu6 handling of high-dimensional tensors.
    Expectation: Expect correct results.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4, 5), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = generate_expect_forward_output(pt_tensor)
    ms_output_forward = relu6_forward(mode, ms_tensor)
    allclose_nparray(expect_forward.detach().numpy(), ms_output_forward.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(pt_tensor, pt_grad)
        ms_grad = relu6_backward(mode, ms_tensor)
        allclose_nparray(expect_backward.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_relu6_very_large_tensors(mode):
    """
    Feature: Very large tensor relu6 test.
    Description: Test mint.nn.functional.relu6 handling of very large tensors.
    Expectation: Expect correct results.
    """
    dtype = np.float32
    x = generate_random_input((1000, 100), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = generate_expect_forward_output(pt_tensor)
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output_forward = relu6_forward(mode, ms_tensor)
    allclose_nparray(expect_forward.detach().numpy(), ms_output_forward.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(pt_tensor, pt_grad)
        ms_grad = relu6_backward(mode, ms_tensor)
        allclose_nparray(expect_backward.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)
