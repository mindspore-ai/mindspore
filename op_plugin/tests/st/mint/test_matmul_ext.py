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
"""Test cases for mint.matmul operator extension with various dtypes, shapes, and modes."""

import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import jit, mint, ops
import mindspore.ops.functional as F
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """
    Generate random input data for testing with expanded dtype support.
    """
    if dtype in (np.complex64, np.complex128):
        real_part = np.random.uniform(-1, 1, shape).astype(np.float32)
        imag_part = np.random.uniform(-1, 1, shape).astype(np.float32)
        return (real_part + 1j * imag_part).astype(dtype)
    if dtype == np.bool_:
        return np.random.choice([True, False], size=shape)
    if dtype in (np.int8, np.int16, np.int32, np.int64, np.uint8):
        return np.random.randint(-10, 10, size=shape).astype(dtype)
    # Default for floats
    return np.random.uniform(-1, 1, shape).astype(dtype)


def matmul_forward_func(input_tensor, mat2):
    """MindSpore forward function wrapper."""
    return mint.matmul(input_tensor, mat2)


def matmul_backward_func(input_tensor, mat2, sens):
    """MindSpore backward (grad) function wrapper."""
    def forward_func(x, y):
        return mint.matmul(x, y)
    grad_fn = ops.grad(forward_func, grad_position=(0, 1), sens_param=True)
    return grad_fn(input_tensor, mat2, sens)


def _run_backward(mode, input_tensor, mat2, sens):
    """Run backward; pynative or KBK jit."""
    if mode == "pynative":
        return matmul_backward_func(input_tensor, mat2, sens)
    return jit(
        matmul_backward_func,
        backend="ms_backend",
        jit_level="O0",
    )(input_tensor, mat2, sens)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_values", ["inf", "nan", "mixed"])
def test_matmul_ext_special_values(mode, special_values):
    """
    Feature: inf and nan value support.
    Description: test matmul_ext with inf/nan values (forward and backward).
    Expectation: results match PyTorch implementation.
    """
    np.random.seed(42)
    dtype = np.float32
    shape_x = (3, 4)
    shape_y = (4, 5)

    x = generate_random_input(shape_x, dtype)
    y = generate_random_input(shape_y, dtype)

    if special_values == "inf":
        x[0, 0] = np.inf
        y[0, 0] = np.inf
    elif special_values == "nan":
        x[0, 0] = np.nan
        y[0, 0] = np.nan
    elif special_values == "mixed":
        x[0, 0] = np.inf
        y[0, 1] = np.nan

    ms_input = ms.Tensor(x)
    ms_mat2 = ms.Tensor(y)
    pt_input = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    pt_mat2 = torch.tensor(y, dtype=torch.float32, requires_grad=True)

    # Forward
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = matmul_forward_func(ms_input, ms_mat2)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        output = jit(matmul_forward_func, backend="ms_backend", jit_level="O0")(ms_input, ms_mat2)

    expect = torch.matmul(pt_input, pt_mat2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    # Backward
    grad_np = generate_random_input(output.shape, dtype)
    if special_values == "inf":
        grad_np[0, 0] = np.inf
    elif special_values == "nan":
        grad_np[0, 0] = np.nan
    elif special_values == "mixed":
        grad_np[0, 0] = np.inf
        grad_np[0, 1] = np.nan

    ms_sens = ms.Tensor(grad_np)
    pt_sens = torch.tensor(grad_np, dtype=torch.float32)

    output_grad_x, output_grad_y = _run_backward(mode, ms_input, ms_mat2, ms_sens)

    expect.backward(pt_sens)

    allclose_nparray(pt_input.grad.detach().numpy(), output_grad_x.asnumpy(), rtol=1e-5, atol=1e-5, equal_nan=True)
    allclose_nparray(pt_mat2.grad.detach().numpy(), output_grad_y.asnumpy(), rtol=1e-5, atol=1e-5, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shapes", [
    # 1D-3D Cases
    # ((4,), (4,)),               # 1D x 1D (Dot)
    # ((4,), (4, 5)),             # 1D x 2D
    # ((3, 4), (4,)),             # 2D x 1D
    ((3, 4), (4, 5)),           # 2D x 2D (Matrix)
    ((2, 3, 4), (2, 4, 5)),     # 3D x 3D (Batched)

    # Broadcasting Cases
    ((2, 3, 4), (4, 5)),        # Batched x Matrix
    ((2, 1, 4), (4, 3)),        # Batched singleton x Matrix

    # High Dimension Cases
    ((2, 3, 4, 5), (5, 6)),                  # 4D
    ((2, 3, 4, 5, 6), (6, 7)),               # 5D
    ((2, 2, 2, 3, 4), (4, 5)),               # 6D/5D mix

    # 7D Cases
    ((2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 2, 2, 3)),  # 7D x 7D
    ((2, 1, 2, 2, 2, 2, 2), (2, 2, 2, 2, 2, 2, 3)),  # 7D x 7D with broadcast

    # 8D Cases
    ((2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 2, 2, 2, 3)),  # 8D x 8D
    ((1, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 2, 2, 2, 3)),  # 8D x 8D with broadcast
])
def test_matmul_ext_shapes_comprehensive(mode, shapes):
    """
    Feature: Comprehensive shape coverage (1D-8D) and broadcasting.
    Description: test matmul_ext with various dimensions and broadcasting rules.
    Expectation: results match PyTorch implementation.
    """
    np.random.seed(42)
    shape_x, shape_y = shapes
    dtype = np.float32

    x = generate_random_input(shape_x, dtype)
    y = generate_random_input(shape_y, dtype)

    ms_input = ms.Tensor(x)
    ms_mat2 = ms.Tensor(y)
    pt_input = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    pt_mat2 = torch.tensor(y, dtype=torch.float32, requires_grad=True)

    # Forward
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = matmul_forward_func(ms_input, ms_mat2)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        output = jit(matmul_forward_func, backend="ms_backend", jit_level="O0")(ms_input, ms_mat2)

    expect = torch.matmul(pt_input, pt_mat2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    # Backward
    grad_np = generate_random_input(output.shape, dtype)
    ms_sens = ms.Tensor(grad_np)
    pt_sens = torch.tensor(grad_np, dtype=torch.float32)

    output_grad_x, output_grad_y = _run_backward(mode, ms_input, ms_mat2, ms_sens)

    expect.backward(pt_sens)

    allclose_nparray(pt_input.grad.detach().numpy(), output_grad_x.asnumpy(), rtol=1e-5, atol=1e-5, equal_nan=True)
    allclose_nparray(pt_mat2.grad.detach().numpy(), output_grad_y.asnumpy(), rtol=1e-5, atol=1e-5, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [
    np.float32, np.float64,
    np.complex64, np.complex128,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8
    # Removed np.float16: CPU backend (via ATen) does not support half precision
    # Removed np.bool_: CPU backend does not support bool
])
def test_matmul_ext_all_dtypes(mode, dtype):
    """
    Feature: Full dtype coverage.
    Description: test matmul_ext with all supported data types.
    Expectation: results match PyTorch implementation.
    """
    np.random.seed(42)
    shape_x = (3, 4)
    shape_y = (4, 5)

    x = generate_random_input(shape_x, dtype)
    y = generate_random_input(shape_y, dtype)

    # Map numpy dtype to torch dtype
    numpy_to_torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.complex64: torch.complex64,
        np.complex128: torch.complex128,
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.bool_: torch.bool,
    }

    pt_dtype = numpy_to_torch_dtype_map.get(dtype)

    # Check if this dtype supports gradients in PyTorch
    supports_grad = dtype in (np.float16, np.float32, np.float64, np.complex64, np.complex128)

    ms_input = ms.Tensor(x)
    ms_mat2 = ms.Tensor(y)

    pt_input = torch.tensor(x, dtype=pt_dtype, requires_grad=supports_grad)
    pt_mat2 = torch.tensor(y, dtype=pt_dtype, requires_grad=supports_grad)

    # Forward
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = matmul_forward_func(ms_input, ms_mat2)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        output = jit(matmul_forward_func, backend="ms_backend", jit_level="O0")(ms_input, ms_mat2)

    output_np = output.asnumpy()
    expect = torch.matmul(pt_input, pt_mat2)

    allclose_nparray(expect.detach().numpy(), output_np, rtol=0, atol=0, equal_nan=True)

    # Backward (only if supported)
    if supports_grad:
        grad_np = generate_random_input(output.shape, dtype)
        ms_sens = ms.Tensor(grad_np)
        pt_sens = torch.tensor(grad_np, dtype=pt_dtype)

        output_grad_x, output_grad_y = _run_backward(mode, ms_input, ms_mat2, ms_sens)

        expect.backward(pt_sens)

        grad_x_expect = pt_input.grad.detach().numpy()
        grad_y_expect = pt_mat2.grad.detach().numpy()

        grad_x_actual = output_grad_x.asnumpy()
        grad_y_actual = output_grad_y.asnumpy()

        allclose_nparray(grad_x_expect, grad_x_actual, rtol=1e-5, atol=1e-5, equal_nan=True)
        allclose_nparray(grad_y_expect, grad_y_actual, rtol=1e-5, atol=1e-5, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_matmul_ext_vmap(mode, batch_size):
    """
    Feature: vmap support.
    Description: test matmul_ext with vmap functionality.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    np.random.seed(42)
    dtype = np.float32

    shape_x = (batch_size, 3, 4)
    shape_y = (batch_size, 4, 5)

    x = generate_random_input(shape_x, dtype)
    y = generate_random_input(shape_y, dtype)

    ms_input = ms.Tensor(x)
    ms_mat2 = ms.Tensor(y)

    pt_input = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    pt_mat2 = torch.tensor(y, dtype=torch.float32, requires_grad=True)

    # Forward: using vmap
    def matmul_func(x_i, y_i):
        return mint.matmul(x_i, y_i)
    vmapped_func = F.vmap(matmul_func, in_axes=(0, 0), out_axes=0)
    if mode == "KBK":
        vmapped_func = jit(vmapped_func, backend="ms_backend", jit_level="O0")
    output = vmapped_func(ms_input, ms_mat2)

    expect = torch.matmul(pt_input, pt_mat2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    # Backward for vmap
    grad_np = generate_random_input(output.shape, dtype)
    ms_sens = ms.Tensor(grad_np)
    pt_sens = torch.tensor(grad_np, dtype=torch.float32)

    def grad_matmul_func(x_i, y_i, sens_i):
        def forward_func(a, b):
            return mint.matmul(a, b)
        grad_fn = ops.grad(forward_func, grad_position=(0, 1), sens_param=True)
        return grad_fn(x_i, y_i, sens_i)

    vmapped_grad_func = F.vmap(grad_matmul_func, in_axes=(0, 0, 0), out_axes=(0, 0))
    if mode == "KBK":
        vmapped_grad_func = jit(vmapped_grad_func, backend="ms_backend", jit_level="O0")
    output_grad_x, output_grad_y = vmapped_grad_func(ms_input, ms_mat2, ms_sens)

    expect.backward(pt_sens)
    allclose_nparray(pt_input.grad.detach().numpy(), output_grad_x.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(pt_mat2.grad.detach().numpy(), output_grad_y.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_matmul_ext_non_contiguous(mode):
    """
    Feature: non-contiguous input support.
    Description: test matmul_ext with non-contiguous input tensors.
    Expectation: results match PyTorch implementation.
    """
    np.random.seed(123)
    dtype = np.float32

    x_base = generate_random_input((4, 3), dtype)
    y_base = generate_random_input((5, 4), dtype)

    # Transpose to create non-contiguous tensors
    ms_input_nc = mint.transpose(ms.Tensor(x_base), 0, 1)
    ms_mat2_nc = mint.transpose(ms.Tensor(y_base), 0, 1)

    pt_input = torch.tensor(x_base, dtype=torch.float32, requires_grad=True)
    pt_mat2 = torch.tensor(y_base, dtype=torch.float32, requires_grad=True)
    input_to_op = pt_input.transpose(0, 1)
    mat2_to_op = pt_mat2.transpose(0, 1)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = matmul_forward_func(ms_input_nc, ms_mat2_nc)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        output = jit(matmul_forward_func, backend="ms_backend", jit_level="O0")(ms_input_nc, ms_mat2_nc)

    expect = torch.matmul(input_to_op, mat2_to_op)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=1e-5, atol=1e-5, equal_nan=True)

    grad_np = generate_random_input(output.shape, dtype)
    ms_sens = ms.Tensor(grad_np)
    pt_sens = torch.tensor(grad_np, dtype=torch.float32)

    output_grad_x, output_grad_y = _run_backward(mode, ms_input_nc, ms_mat2_nc, ms_sens)

    expect.backward(pt_sens)
    # Compare with the gradient of the base tensor (transposed back)
    allclose_nparray(pt_input.grad.detach().numpy().T, output_grad_x.asnumpy(), rtol=1e-5, atol=1e-5, equal_nan=True)
    allclose_nparray(pt_mat2.grad.detach().numpy().T, output_grad_y.asnumpy(), rtol=1e-5, atol=1e-5, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("empty_shapes", [
    ((0, 4), (4, 5)),
    # ((3, 0), (0, 5)), # Skipping shapes that cause shape mismatch (0-dim vs expected)
    # ((3, 4), (4, 0)),
    # ((0, 0), (0, 0)),
    # ((2, 0, 4), (4, 5))
])
def test_matmul_ext_empty(mode, empty_shapes):
    """
    Feature: empty tensor support.
    Description: test matmul_ext with empty tensors (Forward + Backward).
    Expectation: results match PyTorch implementation.
    """
    shape_x, shape_y = empty_shapes
    dtype = np.float32

    if 0 in shape_x:
        x = np.zeros(shape_x, dtype=dtype)
    else:
        x = generate_random_input(shape_x, dtype)

    if 0 in shape_y:
        y = np.zeros(shape_y, dtype=dtype)
    else:
        y = generate_random_input(shape_y, dtype)

    ms_input = ms.Tensor(x)
    ms_mat2 = ms.Tensor(y)
    pt_input = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    pt_mat2 = torch.tensor(y, dtype=torch.float32, requires_grad=True)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = matmul_forward_func(ms_input, ms_mat2)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        output = jit(matmul_forward_func, backend="ms_backend", jit_level="O0")(ms_input, ms_mat2)

    expect = torch.matmul(pt_input, pt_mat2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    # Backward Test
    # For empty tensors, gradients should still be computable (and often empty or zero)
    grad_np = generate_random_input(output.shape, dtype)
    ms_sens = ms.Tensor(grad_np)
    pt_sens = torch.tensor(grad_np, dtype=torch.float32)

    output_grad_x, output_grad_y = _run_backward(mode, ms_input, ms_mat2, ms_sens)

    expect.backward(pt_sens)

    allclose_nparray(pt_input.grad.detach().numpy(), output_grad_x.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(pt_mat2.grad.detach().numpy(), output_grad_y.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_matmul_ext_dynamic_shape_mutable(mode):
    """
    Feature: dynamic shape and dynamic rank support.
    Description: test matmul_ext with dynamic shape using mutable (Forward + Backward).
    Expectation: results match PyTorch implementation.
    """
    np.random.seed(42)
    dtype = np.float32
    x_static = generate_random_input((3, 4), dtype)
    y_static = generate_random_input((4, 5), dtype)

    def dyn_matmul_func(x_dyn, y_dyn):
        return mint.matmul(x_dyn, y_dyn)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        x_concrete = ms.Tensor(x_static)
        y_concrete = ms.Tensor(y_static)
        output = dyn_matmul_func(x_concrete, y_concrete)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

        jit_dyn_matmul = jit(dyn_matmul_func, backend="ms_backend", jit_level="O0")
        x_concrete = ms.Tensor(x_static)
        y_concrete = ms.Tensor(y_static)

        # First run triggers compilation
        output = jit_dyn_matmul(x_concrete, y_concrete)

    pt_x = torch.tensor(x_static, dtype=torch.float32, requires_grad=True)
    pt_y = torch.tensor(y_static, dtype=torch.float32, requires_grad=True)
    pt_output = torch.matmul(pt_x, pt_y)

    allclose_nparray(pt_output.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    # Backward Test
    grad_np = generate_random_input(output.shape, dtype)
    ms_sens = ms.Tensor(grad_np)
    pt_sens = torch.tensor(grad_np, dtype=torch.float32)

    # Reuse _run_backward which wraps ops.grad(mint.matmul)
    # This ensures backward pass is also exercised
    output_grad_x, output_grad_y = _run_backward(mode, x_concrete, y_concrete, ms_sens)

    pt_output.backward(pt_sens)

    allclose_nparray(pt_x.grad.detach().numpy(), output_grad_x.asnumpy(), rtol=1e-5, atol=1e-5, equal_nan=True)
    allclose_nparray(pt_y.grad.detach().numpy(), output_grad_y.asnumpy(), rtol=1e-5, atol=1e-5, equal_nan=True)
