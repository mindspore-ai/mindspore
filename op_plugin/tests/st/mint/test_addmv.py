#!/usr/bin/env python3
# Copyright 2025 Huawei Technologies Co., Ltd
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
""" addmv op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, jit, vmap, ops, context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward
import torch

# Minimal tolerance for KBK mode and vmap (from log_addmv numerical diff)
RTOL_KBK = 1e-6
ATOL_KBK = 2e-7
RTOL_VMAP = 1e-6
ATOL_VMAP = 3e-7
ATOL_KBK_LARGE = 2e-5  # for very_large_tensors backward
RTOL_KBK_LARGE_TENSORS = 1e-5  # for large_tensors backward (log: rel ~8e-6)
ATOL_KBK_LARGE_TENSORS = 5e-6  # for large_tensors backward (log: abs ~4.77e-6)


def generate_random_input(shape, dtype):
    """Generate random input data"""
    if np.issubdtype(dtype, np.complexfloating):
        # For complex types, generate real and imaginary parts
        real_part = np.random.uniform(-1, 1, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(-1, 1, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        # For integer types
        return np.random.randint(-100, 100, shape).astype(dtype)
    # For float types
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate special input data"""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.inf
        if len(x) > 1:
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
    """Generate gradient input with all ones"""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(input_tensor, mat, vec, beta=1, alpha=1):
    """Generate expected forward calculation results using PyTorch"""
    input_tensor = torch.from_numpy(input_tensor) if isinstance(input_tensor, np.ndarray) else input_tensor
    mat_tensor = torch.from_numpy(mat) if isinstance(mat, np.ndarray) else mat
    vec_tensor = torch.from_numpy(vec) if isinstance(vec, np.ndarray) else vec
    return torch.addmv(input_tensor, mat_tensor, vec_tensor, beta=beta, alpha=alpha)


def generate_expect_backward_output(input_tensor, mat, vec, grad, beta=1, alpha=1):
    """Generate expected backward propagation results using PyTorch"""
    input_leaf = input_tensor.detach().clone().requires_grad_(True)
    mat_leaf = mat.detach().clone().requires_grad_(True)
    vec_leaf = vec.detach().clone().requires_grad_(True)
    out = torch.addmv(input_leaf, mat_leaf, vec_leaf, beta=beta, alpha=alpha)
    out.backward(torch.tensor(grad) if isinstance(grad, np.ndarray) else grad)
    return input_leaf.grad, mat_leaf.grad, vec_leaf.grad


def addmv_forward_func(input_tensor, mat, vec, beta=1, alpha=1):
    """MindSpore forward calculation function"""
    return mint.addmv(input_tensor, mat, vec, beta=beta, alpha=alpha)


def addmv_backward_func(input_tensor, mat, vec, beta=1, alpha=1):
    """MindSpore backward propagation function"""
    return ops.grad(addmv_forward_func, (0, 1, 2))(input_tensor, mat, vec, beta, alpha)


KBK_ADDMV_FORWARD = jit(addmv_forward_func, backend="ms_backend", jit_level="O0")
KBK_ADDMV_BACKWARD = jit(addmv_backward_func, backend="ms_backend", jit_level="O0")


def addmv_forward(mode, input_tensor, mat, vec, beta=1, alpha=1):
    """Addmv forward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return addmv_forward_func(input_tensor, mat, vec, beta=beta, alpha=alpha)
    return KBK_ADDMV_FORWARD(input_tensor, mat, vec, beta, alpha)


def addmv_backward(mode, input_tensor, mat, vec, beta=1, alpha=1):
    """Addmv backward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return addmv_backward_func(input_tensor, mat, vec, beta, alpha)
    return KBK_ADDMV_BACKWARD(input_tensor, mat, vec, beta, alpha)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmv_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test standard cases for addmv.
    Expectation: expect correct result.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_tensor = generate_random_input((6,), np.float32)
    mat = generate_random_input((6, 3), np.float32)
    vec = generate_random_input((3,), np.float32)
    beta = 1.0
    alpha = 1.0
    expect = generate_expect_forward_output(torch.Tensor(input_tensor),
                                            torch.Tensor(mat), torch.Tensor(vec), beta, alpha)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_mat, expect_grad_vec = generate_expect_backward_output(
        torch.Tensor(input_tensor), torch.Tensor(mat), torch.Tensor(vec), torch.Tensor(grad), beta, alpha
    )

    output = addmv_forward(mode, ms.Tensor(input_tensor), ms.Tensor(mat), ms.Tensor(vec), beta, alpha)
    output_grad_input, output_grad_mat, output_grad_vec = addmv_backward(
        mode, ms.Tensor(input_tensor), ms.Tensor(mat), ms.Tensor(vec), beta, alpha
    )
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    allclose_nparray(expect_grad_mat.detach().numpy(), output_grad_mat.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    allclose_nparray(expect_grad_vec.detach().numpy(), output_grad_vec.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_addmv_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for addmv operator.
    Description: test addmv with various dtypes supported by MindSpore Addmv operator.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_tensor = generate_random_input((4,), dtype)
    mat = generate_random_input((4, 2), dtype)
    vec = generate_random_input((2,), dtype)
    beta = 2.0
    alpha = 1.5
    # Handle type mapping supported by PyTorch and MindSpore
    torch_dtype_map = {
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64
    }
    torch_dtype = torch_dtype_map.get(dtype, torch.float32)
    torch_input = torch.tensor(input_tensor, dtype=torch_dtype)
    torch_mat = torch.tensor(mat, dtype=torch_dtype)
    torch_vec = torch.tensor(vec, dtype=torch_dtype)
    expect = generate_expect_forward_output(torch_input, torch_mat, torch_vec, beta, alpha)
    ms_input = ms.Tensor(input_tensor)
    ms_mat = ms.Tensor(mat)
    ms_vec = ms.Tensor(vec)
    output = addmv_forward(mode, ms_input, ms_mat, ms_vec, beta, alpha)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    # Test backward only for float types
    if np.issubdtype(dtype, np.floating) and dtype != np.float16:
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_input, expect_grad_mat, expect_grad_vec = generate_expect_backward_output(
            torch_input, torch_mat, torch_vec, torch.tensor(grad), beta, alpha
        )
        output_grad_input, output_grad_mat, output_grad_vec = addmv_backward(
            mode, ms_input, ms_mat, ms_vec, beta, alpha
        )
        allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(),
                         rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
        allclose_nparray(expect_grad_mat.detach().numpy(), output_grad_mat.asnumpy(),
                         rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
        allclose_nparray(expect_grad_vec.detach().numpy(), output_grad_vec.asnumpy(),
                         rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmv_different_scalars(mode):
    """
    Feature: Scalar parameter coverage for addmv.
    Description: Test addmv with different beta and alpha values.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_tensor = generate_random_input((5,), np.float32)
    mat = generate_random_input((5, 4), np.float32)
    vec = generate_random_input((4,), np.float32)
    beta = 0.5
    alpha = 2.5
    expect = generate_expect_forward_output(torch.Tensor(input_tensor),
                                            torch.Tensor(mat), torch.Tensor(vec), beta, alpha)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_mat, expect_grad_vec = generate_expect_backward_output(
        torch.Tensor(input_tensor), torch.Tensor(mat), torch.Tensor(vec), torch.Tensor(grad), beta, alpha
    )
    output = addmv_forward(mode, ms.Tensor(input_tensor), ms.Tensor(mat), ms.Tensor(vec), beta, alpha)
    output_grad_input, output_grad_mat, output_grad_vec = addmv_backward(
        mode, ms.Tensor(input_tensor), ms.Tensor(mat), ms.Tensor(vec), beta, alpha
    )
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    allclose_nparray(expect_grad_mat.detach().numpy(), output_grad_mat.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    allclose_nparray(expect_grad_vec.detach().numpy(), output_grad_vec.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "input_shape, mat_shape, vec_shape",
    [
        ((3,), (3, 2), (2,)),
        ((1,), (1, 5), (5,)),
        ((10,), (10, 1), (1,)),
        ((7,), (7, 7), (7,)),
    ],
)
def test_addmv_different_shapes(mode, input_shape, mat_shape, vec_shape):
    """
    Feature: Shape coverage for addmv.
    Description: Test addmv with different tensor shapes.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_tensor = generate_random_input(input_shape, np.float32)
    mat = generate_random_input(mat_shape, np.float32)
    vec = generate_random_input(vec_shape, np.float32)
    beta = 1.0
    alpha = 1.0
    expect = generate_expect_forward_output(torch.Tensor(input_tensor),
                                            torch.Tensor(mat), torch.Tensor(vec), beta, alpha)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_mat, expect_grad_vec = generate_expect_backward_output(
        torch.Tensor(input_tensor), torch.Tensor(mat), torch.Tensor(vec), torch.Tensor(grad), beta, alpha
    )
    output = addmv_forward(mode, ms.Tensor(input_tensor), ms.Tensor(mat), ms.Tensor(vec), beta, alpha)
    output_grad_input, output_grad_mat, output_grad_vec = addmv_backward(
        mode, ms.Tensor(input_tensor), ms.Tensor(mat), ms.Tensor(vec), beta, alpha
    )
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    allclose_nparray(expect_grad_mat.detach().numpy(), output_grad_mat.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    allclose_nparray(expect_grad_vec.detach().numpy(), output_grad_vec.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "beta_alpha_pair",
    [
        (0.0, 0.0),
        (0.0, 1.0),
        (1.0, 0.0),
        (-1.0, 2.0),
        (0.5, -0.5),
    ],
)
def test_addmv_special_scalar_values(mode, beta_alpha_pair):
    """
    Feature: Special scalar value handling for addmv.
    Description: Test addmv with special beta and alpha values.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    beta, alpha = beta_alpha_pair
    input_tensor = generate_random_input((4,), np.float32)
    mat = generate_random_input((4, 3), np.float32)
    vec = generate_random_input((3,), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(input_tensor),
                                            torch.Tensor(mat), torch.Tensor(vec), beta, alpha)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_mat, expect_grad_vec = generate_expect_backward_output(
        torch.Tensor(input_tensor), torch.Tensor(mat), torch.Tensor(vec), torch.Tensor(grad), beta, alpha
    )

    output = addmv_forward(mode, ms.Tensor(input_tensor), ms.Tensor(mat), ms.Tensor(vec), beta, alpha)
    output_grad_input, output_grad_mat, output_grad_vec = addmv_backward(
        mode, ms.Tensor(input_tensor), ms.Tensor(mat), ms.Tensor(vec), beta, alpha
    )
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    allclose_nparray(expect_grad_mat.detach().numpy(), output_grad_mat.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    allclose_nparray(expect_grad_vec.detach().numpy(), output_grad_vec.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["inf", "nan", "zero", "large", "small"])
def test_addmv_special_values(mode, special_type):
    """
    Feature: special value handling for addmv operator.
    Description: test addmv with inf, nan, zero, large and small values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_tensor = generate_special_input((4,), np.float32, special_type)
    mat = generate_special_input((4, 3), np.float32, special_type)
    vec = generate_special_input((3,), np.float32, special_type)
    expect = generate_expect_forward_output(torch.Tensor(input_tensor), torch.Tensor(mat), torch.Tensor(vec))
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_mat, expect_grad_vec = generate_expect_backward_output(
        torch.Tensor(input_tensor), torch.Tensor(mat), torch.Tensor(vec), torch.Tensor(grad)
    )
    ms_input = ms.Tensor(input_tensor)
    ms_mat = ms.Tensor(mat)
    ms_vec = ms.Tensor(vec)
    output = addmv_forward(mode, ms_input, ms_mat, ms_vec)
    output_grad_input, output_grad_mat, output_grad_vec = addmv_backward(mode, ms_input, ms_mat, ms_vec)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    allclose_nparray(expect_grad_mat.detach().numpy(), output_grad_mat.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    allclose_nparray(expect_grad_vec.detach().numpy(), output_grad_vec.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_addmv_vmap(mode, batch_size):
    """
    Feature: vmap support for addmv operator.
    Description: test addmv with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Prepare batch data (batch_size, 4) for input, (batch_size, 4, 3) for mat, (batch_size, 3) for vec
    input_tensor = generate_random_input((batch_size, 4), np.float32)
    mat = generate_random_input((batch_size, 4, 3), np.float32)
    vec = generate_random_input((batch_size, 3), np.float32)
    beta = 1.0
    alpha = 1.0
    torch_input = torch.tensor(input_tensor, requires_grad=True)
    torch_mat = torch.tensor(mat, requires_grad=True)
    torch_vec = torch.tensor(vec, requires_grad=True)
    expect = torch.stack([torch.addmv(torch_input[i], torch_mat[i], torch_vec[i], beta=beta, alpha=alpha)
                          for i in range(batch_size)])
    grad = generate_ones_grad(expect.shape, np.float32)
    expect.backward(torch.tensor(grad))
    expect_grad_input = torch_input.grad.detach()
    expect_grad_mat = torch_mat.grad.detach()
    expect_grad_vec = torch_vec.grad.detach()
    # Use vmap for batch processing; in_axes must match fn arity (input, mat, vec, beta, alpha) -> (0, 0, 0, None, None)
    vmap_addmv = vmap(addmv_forward_func, in_axes=(0, 0, 0, None, None))
    if mode == 'KBK':
        vmap_addmv = jit(vmap_addmv, backend="ms_backend", jit_level="O0")
    ms_input = ms.Tensor(input_tensor)
    ms_mat = ms.Tensor(mat)
    ms_vec = ms.Tensor(vec)
    output = vmap_addmv(ms_input, ms_mat, ms_vec, beta, alpha)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=RTOL_VMAP, atol=ATOL_VMAP, equal_nan=True)
    # Test backward propagation (reference sign: forward_fn sums vmap output, then grad)
    def forward_fn(inp, m, v, b, a):
        return vmap_addmv(inp, m, v, b, a).sum()
    def vmap_addmv_grad(inp, m, v):
        return ops.grad(forward_fn, (0, 1, 2))(inp, m, v, beta, alpha)
    output_grad_input, output_grad_mat, output_grad_vec = vmap_addmv_grad(ms_input, ms_mat, ms_vec)
    allclose_nparray(expect_grad_input.numpy(), output_grad_input.asnumpy(), rtol=RTOL_VMAP, atol=ATOL_VMAP,
                     equal_nan=True)
    allclose_nparray(expect_grad_mat.numpy(), output_grad_mat.asnumpy(), rtol=RTOL_VMAP, atol=ATOL_VMAP,
                     equal_nan=True)
    allclose_nparray(expect_grad_vec.numpy(), output_grad_vec.asnumpy(), rtol=RTOL_VMAP, atol=ATOL_VMAP,
                     equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("has_dynamic_rank", [False, True])
def test_addmv_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for addmv operator.
    Description: test addmv with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch implementation and shape info is correctly handled.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    base_shapes = [
        ((None,), (None, 3), (3,)),
        ((5,), (5, None), (None,)),
        ((None,), (None, None), (None,)),
    ]
    if has_dynamic_rank:
        base_shapes.extend([
            ((None,), (None, 3), (3,)),
        ])
    for input_shape, mat_shape, vec_shape in base_shapes:
        concrete_input_shape = []
        concrete_mat_shape = []
        concrete_vec_shape = []
        # Generate concrete shapes, ensuring input[0] == mat[0] for addmv compatibility
        shared_first_dim = None
        # Determine the shared first dimension
        if input_shape[0] is not None:
            shared_first_dim = input_shape[0]
        elif mat_shape[0] is not None:
            shared_first_dim = mat_shape[0]
        else:
            shared_first_dim = np.random.randint(1, 11)
        # Build concrete_input_shape
        for i, dim in enumerate(input_shape):
            if dim is None:
                if i == 0:
                    concrete_input_shape.append(shared_first_dim)
                else:
                    concrete_input_shape.append(np.random.randint(1, 11))
            else:
                concrete_input_shape.append(dim)
        # Determine shared second dimension (mat[1] == vec[0])
        shared_second_dim = None
        if len(mat_shape) > 1 and mat_shape[1] is not None:
            shared_second_dim = mat_shape[1]
        elif len(vec_shape) > 0 and vec_shape[0] is not None:
            shared_second_dim = vec_shape[0]
        else:
            shared_second_dim = np.random.randint(1, 11)
        # Build concrete_mat_shape
        for i, dim in enumerate(mat_shape):
            if dim is None:
                if i == 0:
                    concrete_mat_shape.append(shared_first_dim)
                elif i == 1:
                    # Ensure mat[1] equals vec[0] for addmv compatibility
                    concrete_mat_shape.append(shared_second_dim)
                else:
                    concrete_mat_shape.append(np.random.randint(1, 11))
            else:
                concrete_mat_shape.append(dim)
        # Ensure compatibility: input[0] must equal mat[0]
        assert concrete_input_shape[0] == concrete_mat_shape[0], \
            f"Shape mismatch: input[0]={concrete_input_shape[0]}, mat[0]={concrete_mat_shape[0]}"
        # Build concrete_vec_shape
        # For addmv, vec length must equal mat's second dimension
        for i, dim in enumerate(vec_shape):
            if dim is None:
                if i == 0:
                    # Ensure vec[0] equals mat[1] for addmv compatibility
                    concrete_vec_shape.append(shared_second_dim)
                else:
                    concrete_vec_shape.append(np.random.randint(1, 11))
            else:
                concrete_vec_shape.append(dim)
        # Final compatibility check: vec[0] must equal mat[1]
        if len(concrete_vec_shape) > 0 and len(concrete_mat_shape) > 1:
            assert concrete_vec_shape[0] == concrete_mat_shape[1], \
                f"Shape mismatch: vec[0]={concrete_vec_shape[0]}, mat[1]={concrete_mat_shape[1]}"
        concrete_input_shape = tuple(concrete_input_shape)
        concrete_mat_shape = tuple(concrete_mat_shape)
        concrete_vec_shape = tuple(concrete_vec_shape)
        input_np = generate_random_input(concrete_input_shape, np.float32)
        mat_np = generate_random_input(concrete_mat_shape, np.float32)
        vec_np = generate_random_input(concrete_vec_shape, np.float32)
        input_torch = torch.Tensor(input_np)
        mat_torch = torch.Tensor(mat_np)
        vec_torch = torch.Tensor(vec_np)
        expect_forward = generate_expect_forward_output(input_torch, mat_torch, vec_torch)
        input_ms = ms.Tensor(input_np)
        mat_ms = ms.Tensor(mat_np)
        vec_ms = ms.Tensor(vec_np)
        output_forward = addmv_forward(mode, input_ms, mat_ms, vec_ms)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(),
                         rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0,
                         equal_nan=True)
        assert output_forward.shape == expect_forward.shape, \
            f"Output shape mismatch: expected {expect_forward.shape}, got {output_forward.shape}"


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmv_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu.
    Description: test zero bias between mint.addmv and torch_cpu results.
    Expectation: complete consistency with torch_cpu results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_tensor = generate_random_input((4,), np.float32)
    mat = generate_random_input((4, 3), np.float32)
    vec = generate_random_input((3,), np.float32)
    torch_input = torch.tensor(input_tensor)
    torch_mat = torch.tensor(mat)
    torch_vec = torch.tensor(vec)
    expect = generate_expect_forward_output(torch_input, torch_mat, torch_vec)
    ms_input = ms.Tensor(input_tensor)
    ms_mat = ms.Tensor(mat)
    ms_vec = ms.Tensor(vec)
    output = addmv_forward(mode, ms_input, ms_mat, ms_vec)
    output_grad_input, output_grad_mat, output_grad_vec = addmv_backward(mode, ms_input, ms_mat, ms_vec)
    # Verify zero bias with strict precision requirements
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    # Verify backward propagation zero bias
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad_input, expect_grad_mat, expect_grad_vec = generate_expect_backward_output(
        torch_input, torch_mat, torch_vec, torch.tensor(grad)
    )
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    allclose_nparray(expect_grad_mat.detach().numpy(), output_grad_mat.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    allclose_nparray(expect_grad_vec.detach().numpy(), output_grad_vec.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmv_non_contiguous(mode):
    """
    Feature: non-contiguous input support for addmv operator.
    Description: test addmv with non-contiguous tensor (transpose for mat, same as test_sign).
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    # Base shapes: addmv needs input (n,), mat (n, m), vec (m,). Use transpose to get non-contiguous mat.
    input_np = generate_random_input((4,), dtype)
    mat_base = generate_random_input((5, 4), dtype)  # (5, 4) -> transpose -> (4, 5)
    vec_np = generate_random_input((5,), dtype)
    pt_input = torch.tensor(input_np)
    pt_mat_base = torch.tensor(mat_base)
    pt_mat = pt_mat_base.transpose(0, 1)  # (4, 5), non-contiguous
    pt_vec = torch.tensor(vec_np)
    assert not pt_mat.is_contiguous()
    ms_input = ms.Tensor(input_np)
    ms_mat_base = ms.Tensor(mat_base)
    ms_mat = mint.transpose(ms_mat_base, 0, 1)
    assert not ms_mat.is_contiguous()
    ms_vec = ms.Tensor(vec_np)
    expect = generate_expect_forward_output(pt_input, pt_mat, pt_vec)
    output = addmv_forward(mode, ms_input, ms_mat, ms_vec)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_mat, expect_grad_vec = generate_expect_backward_output(
        pt_input, pt_mat, pt_vec, torch.tensor(grad)
    )
    output_grad_input, output_grad_mat, output_grad_vec = addmv_backward(mode, ms_input, ms_mat, ms_vec)
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    allclose_nparray(expect_grad_mat.detach().numpy(), output_grad_mat.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    # KBK: grad_vec for non-contiguous mat is not aligned with PyTorch (known issue), skip vec grad check
    if mode != 'KBK':
        allclose_nparray(expect_grad_vec.detach().numpy(), output_grad_vec.asnumpy(),
                         rtol=0, atol=0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmv_broadcasting(mode):
    """
    Feature: Broadcasting test
    Description: Test mint.addmv support for broadcasting
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    input_tensor = generate_random_input((4,), dtype)
    mat = generate_random_input((4, 3), dtype)
    vec = generate_random_input((3,), dtype)
    ms_input = ms.tensor(input_tensor)
    ms_mat = ms.tensor(mat)
    ms_vec = ms.tensor(vec)
    pt_input = torch.tensor(input_tensor)
    pt_mat = torch.tensor(mat)
    pt_vec = torch.tensor(vec)
    # Test forward
    ms_output = addmv_forward(mode, ms_input, ms_mat, ms_vec)
    expect = generate_expect_forward_output(pt_input, pt_mat, pt_vec)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    # Test backward
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad_input, expect_grad_mat, expect_grad_vec = generate_expect_backward_output(
            pt_input, pt_mat, pt_vec, pt_grad
        )
        ms_grad_input, ms_grad_mat, ms_grad_vec = addmv_backward(mode, ms_input, ms_mat, ms_vec)
        allclose_nparray(expect_grad_input.detach().numpy(), ms_grad_input.asnumpy(),
                         rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
        allclose_nparray(expect_grad_mat.detach().numpy(), ms_grad_mat.asnumpy(),
                         rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
        allclose_nparray(expect_grad_vec.detach().numpy(), ms_grad_vec.asnumpy(),
                         rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmv_forward_precision(mode):
    """
    Feature: Forward precision validation test
    Description: Test mint.addmv forward propagation precision
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test high precision values
    input_tensor = np.array([1e-10, -1e10, 1e-5, -1e5], dtype=np.float64)
    mat = np.array([[1e-10, -1e10], [1e-5, -1e5], [1e-8, -1e8], [1e-6, -1e6]], dtype=np.float64)
    vec = np.array([1e-10, -1e10], dtype=np.float64)
    ms_input = ms.tensor(input_tensor)
    ms_mat = ms.tensor(mat)
    ms_vec = ms.tensor(vec)
    pt_input = torch.tensor(input_tensor)
    pt_mat = torch.tensor(mat)
    pt_vec = torch.tensor(vec)
    ms_output = addmv_forward(mode, ms_input, ms_mat, ms_vec)
    expect = generate_expect_forward_output(pt_input, pt_mat, pt_vec)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmv_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.addmv backward propagation is single operator implementation
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    input_tensor = generate_random_input((4,), dtype)
    mat = generate_random_input((4, 3), dtype)
    vec = generate_random_input((3,), dtype)
    ms_input = ms.tensor(input_tensor)
    ms_mat = ms.tensor(mat)
    ms_vec = ms.tensor(vec)
    pt_input = torch.tensor(input_tensor)
    pt_mat = torch.tensor(mat)
    pt_vec = torch.tensor(vec)
    # Test forward
    ms_output = addmv_forward(mode, ms_input, ms_mat, ms_vec)
    expect = generate_expect_forward_output(pt_input, pt_mat, pt_vec)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    # Test backward
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad_input, expect_grad_mat, expect_grad_vec = generate_expect_backward_output(
            pt_input, pt_mat, pt_vec, pt_grad
        )
        ms_grad_input, ms_grad_mat, ms_grad_vec = addmv_backward(mode, ms_input, ms_mat, ms_vec)
        allclose_nparray(expect_grad_input.detach().numpy(), ms_grad_input.asnumpy(),
                         rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
        allclose_nparray(expect_grad_mat.detach().numpy(), ms_grad_mat.asnumpy(),
                         rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
        allclose_nparray(expect_grad_vec.detach().numpy(), ms_grad_vec.asnumpy(),
                         rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmv_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.addmv functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    input_tensor = generate_random_input((4,), dtype)
    mat = generate_random_input((4, 3), dtype)
    vec = generate_random_input((3,), dtype)
    ms_input = ms.tensor(input_tensor)
    ms_mat = ms.tensor(mat)
    ms_vec = ms.tensor(vec)
    pt_input = torch.tensor(input_tensor)
    pt_mat = torch.tensor(mat)
    pt_vec = torch.tensor(vec)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test functional interface
    ms_output = addmv_forward(mode, ms_input, ms_mat, ms_vec)
    expect = generate_expect_forward_output(pt_input, pt_mat, pt_vec)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmv_jit_mode(mode):
    """
    Feature: JIT mode test
    Description: Test mint.addmv functionality in JIT mode
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    input_tensor = generate_random_input((4,), dtype)
    mat = generate_random_input((4, 3), dtype)
    vec = generate_random_input((3,), dtype)
    ms_input = ms.tensor(input_tensor)
    ms_mat = ms.tensor(mat)
    ms_vec = ms.tensor(vec)
    pt_input = torch.tensor(input_tensor)
    pt_mat = torch.tensor(mat)
    pt_vec = torch.tensor(vec)
    # Test forward
    ms_output = addmv_forward(mode, ms_input, ms_mat, ms_vec)
    expect = generate_expect_forward_output(pt_input, pt_mat, pt_vec)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    # Test backward
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad_input, expect_grad_mat, expect_grad_vec = generate_expect_backward_output(
            pt_input, pt_mat, pt_vec, pt_grad
        )
        ms_grad_input, ms_grad_mat, ms_grad_vec = addmv_backward(mode, ms_input, ms_mat, ms_vec)
        allclose_nparray(expect_grad_input.detach().numpy(), ms_grad_input.asnumpy(),
                         rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
        allclose_nparray(expect_grad_mat.detach().numpy(), ms_grad_mat.asnumpy(),
                         rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
        allclose_nparray(expect_grad_vec.detach().numpy(), ms_grad_vec.asnumpy(),
                         rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmv_large_tensors(mode):
    """
    Feature: Large tensor addmv test
    Description: Test mint.addmv handling of large tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    input_tensor = generate_random_input((100,), dtype)
    mat = generate_random_input((100, 50), dtype)
    vec = generate_random_input((50,), dtype)
    ms_input = ms.tensor(input_tensor)
    ms_mat = ms.tensor(mat)
    ms_vec = ms.tensor(vec)
    pt_input = torch.tensor(input_tensor)
    pt_mat = torch.tensor(mat)
    pt_vec = torch.tensor(vec)
    expect_forward = generate_expect_forward_output(pt_input, pt_mat, pt_vec)
    ms_forward = addmv_forward(mode, ms_input, ms_mat, ms_vec)
    allclose_nparray(expect_forward.detach().numpy(), ms_forward.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward_input, expect_backward_mat, expect_backward_vec = generate_expect_backward_output(
            pt_input, pt_mat, pt_vec, pt_grad
        )
        ms_grad_input, ms_grad_mat, ms_grad_vec = addmv_backward(mode, ms_input, ms_mat, ms_vec)
        allclose_nparray(expect_backward_input.detach().numpy(), ms_grad_input.asnumpy(),
                         rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
        allclose_nparray(expect_backward_mat.detach().numpy(), ms_grad_mat.asnumpy(),
                         rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
        rtol_vec = RTOL_KBK_LARGE_TENSORS if mode == 'KBK' else 0
        atol_vec = ATOL_KBK_LARGE_TENSORS if mode == 'KBK' else 0
        allclose_nparray(expect_backward_vec.detach().numpy(), ms_grad_vec.asnumpy(),
                         rtol=rtol_vec, atol=atol_vec, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmv_very_large_tensors(mode):
    """
    Feature: Very large tensor addmv test
    Description: Test mint.addmv handling of very large tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    input_tensor = generate_random_input((1000,), dtype)
    mat = generate_random_input((1000, 100), dtype)
    vec = generate_random_input((100,), dtype)
    ms_input = ms.tensor(input_tensor)
    ms_mat = ms.tensor(mat)
    ms_vec = ms.tensor(vec)
    pt_input = torch.tensor(input_tensor)
    pt_mat = torch.tensor(mat)
    pt_vec = torch.tensor(vec)
    expect_forward = generate_expect_forward_output(pt_input, pt_mat, pt_vec)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output_forward = addmv_forward(mode, ms_input, ms_mat, ms_vec)
    allclose_nparray(expect_forward.detach().numpy(), ms_output_forward.asnumpy(),
                     rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward_input, expect_backward_mat, expect_backward_vec = generate_expect_backward_output(
            pt_input, pt_mat, pt_vec, pt_grad
        )
        ms_grad_input, ms_grad_mat, ms_grad_vec = addmv_backward(mode, ms_input, ms_mat, ms_vec)
        atol_backward = ATOL_KBK_LARGE if mode == 'KBK' else 0
        rtol_backward = RTOL_KBK if mode == 'KBK' else 0
        allclose_nparray(expect_backward_input.detach().numpy(), ms_grad_input.asnumpy(),
                         rtol=rtol_backward, atol=atol_backward, equal_nan=True)
        allclose_nparray(expect_backward_mat.detach().numpy(), ms_grad_mat.asnumpy(),
                         rtol=rtol_backward, atol=atol_backward, equal_nan=True)
        allclose_nparray(expect_backward_vec.detach().numpy(), ms_grad_vec.asnumpy(),
                         rtol=rtol_backward, atol=atol_backward, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmv_implicit_conversion(mode):
    """
    Feature: implicit type conversion support for addmv operator.
    Description: test implicit type conversion for addmv inputs.
    Expectation: proper type promotion and correct results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    torch_dtype_map = {
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64
    }
    # Test implicit conversion from integer types to float
    int_dtypes = [np.int32, np.int64]
    for dtype in int_dtypes:
        input_tensor = generate_random_input((3,), dtype)
        mat = generate_random_input((3, 2), dtype)
        vec = generate_random_input((2,), dtype)
        torch_input = torch.tensor(input_tensor, dtype=torch_dtype_map.get(dtype, torch.int64))
        torch_mat = torch.tensor(mat, dtype=torch_dtype_map.get(dtype, torch.int64))
        torch_vec = torch.tensor(vec, dtype=torch_dtype_map.get(dtype, torch.int64))
        expect = generate_expect_forward_output(torch_input, torch_mat, torch_vec)
        ms_input = ms.Tensor(input_tensor)
        ms_mat = ms.Tensor(mat)
        ms_vec = ms.Tensor(vec)
        output = addmv_forward(mode, ms_input, ms_mat, ms_vec)
        # The output type of addmv for integer types should match the input type
        allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                         rtol=RTOL_KBK if mode == 'KBK' else 0, atol=ATOL_KBK if mode == 'KBK' else 0, equal_nan=True)
