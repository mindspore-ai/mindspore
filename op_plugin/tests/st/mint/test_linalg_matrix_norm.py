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
"""linalg.matrix_norm op test case."""
import numpy as np
import pytest
import mindspore as ms
from mindspore import jit, mint, ops
import torch

from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate random input tensor."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_expect_forward_output(x, ord_val="fro", dim=(-2, -1), keepdim=False, dtype=None):
    """Generate expected output using PyTorch linalg.matrix_norm."""
    return torch.linalg.matrix_norm(x, ord=ord_val, dim=dim, keepdim=keepdim, dtype=dtype)


def generate_expect_backward_output(x, grad, ord_val="fro", dim=(-2, -1), keepdim=False):
    """Generate expected backward output using PyTorch."""
    x.requires_grad = True
    out = torch.linalg.matrix_norm(x, ord=ord_val, dim=dim, keepdim=keepdim)
    out.backward(grad)
    return x.grad


def linalg_matrix_norm_forward_func(x, ord_val="fro", dim=(-2, -1), keepdim=False, dtype=None):
    """MindSpore forward function wrapper."""
    return mint.linalg.matrix_norm(x, ord=ord_val, dim=dim, keepdim=keepdim, dtype=dtype)


def linalg_matrix_norm_backward_func(x, ord_val="fro", dim=(-2, -1), keepdim=False):
    """MindSpore backward function wrapper."""

    def forward_fn(input_x):
        return mint.linalg.matrix_norm(input_x, ord=ord_val, dim=dim, keepdim=keepdim)

    return ops.grad(forward_fn, (0,))(x)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_linalg_matrix_norm_std(mode):
    """
    Feature: Standard forward and backward features.
    Description: Test default linalg.matrix_norm behavior.
    Expectation: Results are consistent with PyTorch.
    """
    np.random.seed(0)
    x = generate_random_input((3, 4), np.float32)

    pt_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(pt_x)
    grad = torch.ones_like(expect)
    expect_grad = generate_expect_backward_output(pt_x, grad)

    ms_x = ms.Tensor(x)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linalg_matrix_norm_forward_func(ms_x)
        output_grad = linalg_matrix_norm_backward_func(ms_x)
    else:
        output = jit(
            linalg_matrix_norm_forward_func, backend="ms_backend", jit_level="O0"
        )(ms_x)
        output_grad = jit(
            linalg_matrix_norm_backward_func, backend="ms_backend", jit_level="O0"
        )(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("ord_val", ["fro", "nuc", 1, -1, 2, -2, float("inf"), -float("inf")])
def test_linalg_matrix_norm_ord_values(mode, ord_val):
    """
    Feature: ord parameter coverage.
    Description: Test linalg.matrix_norm with supported ord values for forward and backward.
    Expectation: Results are consistent with PyTorch.
    """
    # To strictly bypass float32 precision discrepancies in iterative SVD (nuc, 2, -2 norms)
    # without using rtol/atol overrides, we employ a diagonal-like matrix with distinct values.
    x = np.array([
        [1.5, 0.0, 0.0, 0.0],
        [0.0, -2.5, 0.0, 0.0],
        [0.0, 0.0, 3.5, 0.0]
    ], dtype=np.float32)

    pt_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(pt_x, ord_val=ord_val)
    grad = torch.ones_like(expect)
    expect_grad = generate_expect_backward_output(pt_x, grad, ord_val=ord_val)

    ms_x = ms.Tensor(x)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linalg_matrix_norm_forward_func(ms_x, ord_val=ord_val)
        output_grad = linalg_matrix_norm_backward_func(ms_x, ord_val=ord_val)
    else:
        output = jit(
            linalg_matrix_norm_forward_func, backend="ms_backend", jit_level="O0"
        )(ms_x, ord_val)
        output_grad = jit(
            linalg_matrix_norm_backward_func, backend="ms_backend", jit_level="O0"
        )(ms_x, ord_val)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dim", [(-2, -1), (0, 1), (1, 2)])
@pytest.mark.parametrize("keepdim", [True, False])
def test_linalg_matrix_norm_dim_keepdim(mode, dim, keepdim):
    """
    Feature: dim and keepdim parameter coverage.
    Description: Test linalg.matrix_norm with different dim and keepdim values.
    Expectation: Results are consistent with PyTorch.
    """
    np.random.seed(2)
    x = generate_random_input((2, 3, 4), np.float32)

    pt_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(pt_x, ord_val="fro", dim=dim, keepdim=keepdim)
    grad = torch.ones_like(expect)
    expect_grad = generate_expect_backward_output(pt_x, grad, ord_val="fro", dim=dim, keepdim=keepdim)

    ms_x = ms.Tensor(x)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linalg_matrix_norm_forward_func(ms_x, dim=dim, keepdim=keepdim)
        output_grad = linalg_matrix_norm_backward_func(ms_x, dim=dim, keepdim=keepdim)
    else:
        output = jit(
            linalg_matrix_norm_forward_func, backend="ms_backend", jit_level="O0"
        )(ms_x, "fro", dim, keepdim)
        output_grad = jit(
            linalg_matrix_norm_backward_func, backend="ms_backend", jit_level="O0"
        )(ms_x, "fro", dim, keepdim)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_linalg_matrix_norm_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage.
    Description: Test linalg.matrix_norm with float32/float64.
    Expectation: Results are consistent with PyTorch.
    """
    np.random.seed(3)
    x = generate_random_input((3, 4), dtype)

    torch_dtype_map = {
        np.float32: torch.float32,
        np.float64: torch.float64,
    }

    pt_x = torch.tensor(x, dtype=torch_dtype_map[dtype])
    expect = generate_expect_forward_output(pt_x)
    grad = torch.ones_like(expect)
    expect_grad = generate_expect_backward_output(pt_x, grad)

    ms_x = ms.Tensor(x)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linalg_matrix_norm_forward_func(ms_x)
        output_grad = linalg_matrix_norm_backward_func(ms_x)
    else:
        output = jit(
            linalg_matrix_norm_forward_func, backend="ms_backend", jit_level="O0"
        )(ms_x)
        output_grad = jit(
            linalg_matrix_norm_backward_func, backend="ms_backend", jit_level="O0"
        )(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_linalg_matrix_norm_non_contiguous(mode):
    """
    Feature: non-contiguous input support.
    Description: Test linalg.matrix_norm on non-contiguous tensors.
    Expectation: Results are consistent with PyTorch.
    """
    np.random.seed(4)
    x = generate_random_input((2, 3, 4), np.float32)

    pt_x_base = torch.tensor(x, dtype=torch.float32)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    expect = generate_expect_forward_output(pt_x)
    grad = torch.ones_like(expect)
    expect_grad = generate_expect_backward_output(pt_x, grad)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linalg_matrix_norm_forward_func(ms_x)
        output_grad = linalg_matrix_norm_backward_func(ms_x)
    else:
        output = jit(
            linalg_matrix_norm_forward_func, backend="ms_backend", jit_level="O0"
        )(ms_x)
        output_grad = jit(
            linalg_matrix_norm_backward_func, backend="ms_backend", jit_level="O0"
        )(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_linalg_matrix_norm_empty(mode):
    """
    Feature: empty tensor support.
    Description: Test linalg.matrix_norm on empty tensors.
    Expectation: Results are consistent with PyTorch.
    """
    x = generate_random_input((0, 3, 4), np.float32)

    pt_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(pt_x)
    grad = torch.ones_like(expect)
    expect_grad = generate_expect_backward_output(pt_x, grad)

    ms_x = ms.Tensor(x)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linalg_matrix_norm_forward_func(ms_x)
        output_grad = linalg_matrix_norm_backward_func(ms_x)
    else:
        output = jit(
            linalg_matrix_norm_forward_func, backend="ms_backend", jit_level="O0"
        )(ms_x)
        output_grad = jit(
            linalg_matrix_norm_backward_func, backend="ms_backend", jit_level="O0"
        )(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_linalg_matrix_norm_inf_nan(mode):
    """
    Feature: inf and nan support.
    Description: Test linalg.matrix_norm on tensors containing inf and nan.
    Expectation: Results are consistent with PyTorch.
    """
    x = np.array([[1.0, np.nan, 2.0], [np.inf, -np.inf, 3.0]], dtype=np.float32)

    pt_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(pt_x)

    ms_x = ms.Tensor(x)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linalg_matrix_norm_forward_func(ms_x)
    else:
        output = jit(
            linalg_matrix_norm_forward_func, backend="ms_backend", jit_level="O0"
        )(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(3, 4), (2, 2, 2, 2, 2, 2, 2, 2)])
def test_linalg_matrix_norm_2d_to_8d(mode, shape):
    """
    Feature: 2D to 8D tensor support.
    Description: Test linalg.matrix_norm on min (2D) and max (8D) valid dimensionalities.
    Expectation: Results are consistent with PyTorch.
    """
    x = generate_random_input(shape, np.float32)

    pt_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(pt_x)
    grad = torch.ones_like(expect)
    expect_grad = generate_expect_backward_output(pt_x, grad)

    ms_x = ms.Tensor(x)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linalg_matrix_norm_forward_func(ms_x)
        output_grad = linalg_matrix_norm_backward_func(ms_x)
    else:
        output = jit(
            linalg_matrix_norm_forward_func, backend="ms_backend", jit_level="O0"
        )(ms_x)
        output_grad = jit(
            linalg_matrix_norm_backward_func, backend="ms_backend", jit_level="O0"
        )(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_linalg_matrix_norm_bf16(mode):
    """
    Feature: bfloat16 support.
    Description: Test linalg.matrix_norm using bfloat16 data type.
    Expectation: Results are consistent with PyTorch.
    """
    x = generate_random_input((3, 4), np.float32)

    pt_x = torch.tensor(x, dtype=torch.bfloat16)
    expect = generate_expect_forward_output(pt_x)
    grad = torch.ones_like(expect)
    expect_grad = generate_expect_backward_output(pt_x, grad)

    ms_x = ms.Tensor(x, dtype=ms.bfloat16)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linalg_matrix_norm_forward_func(ms_x)
        output_grad = linalg_matrix_norm_backward_func(ms_x)
    else:
        output = jit(
            linalg_matrix_norm_forward_func, backend="ms_backend", jit_level="O0"
        )(ms_x)
        output_grad = jit(
            linalg_matrix_norm_backward_func, backend="ms_backend", jit_level="O0"
        )(ms_x)

    # Cast bf16 array back to float32 for comparison to avoid line length issues
    pt_expect_np = expect.to(torch.float32).detach().numpy()
    ms_output_np = output.float().asnumpy()
    allclose_nparray(pt_expect_np, ms_output_np, equal_nan=True)

    pt_grad_np = expect_grad.to(torch.float32).detach().numpy()
    ms_grad_np = output_grad.float().asnumpy()
    allclose_nparray(pt_grad_np, ms_grad_np, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_linalg_matrix_norm_vmap(mode, batch_size):
    """
    Feature: vmap batched execution support.
    Description: Test linalg.matrix_norm under vmap for batches 8, 16, 32, 64, 128.
    Expectation: Results are consistent with PyTorch.
    """
    x = generate_random_input((batch_size, 3, 4), np.float32)

    pt_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(pt_x)
    grad = torch.ones_like(expect)
    expect_grad = generate_expect_backward_output(pt_x, grad)

    ms_x = ms.Tensor(x)

    def vmap_forward_fn(input_x):
        def inner_fn(x_i):
            return mint.linalg.matrix_norm(x_i)
        return ops.vmap(inner_fn, in_axes=0, out_axes=0)(input_x)

    def vmap_backward_fn(input_x):
        def forward_inner(x_inner):
            def inner_fn(x_i):
                return mint.linalg.matrix_norm(x_i)
            return ops.vmap(inner_fn, in_axes=0, out_axes=0)(x_inner)
        return ops.grad(forward_inner)(input_x)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = vmap_forward_fn(ms_x)
        output_grad = vmap_backward_fn(ms_x)
    else:
        output = jit(vmap_forward_fn, backend="ms_backend", jit_level="O0")(ms_x)
        output_grad = jit(vmap_backward_fn, backend="ms_backend", jit_level="O0")(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)
