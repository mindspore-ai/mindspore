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

"""mint.diff op test case"""
# pylint: disable=unused-variable
import torch
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit, vmap, context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


def generate_random_input(shape, dtype):
    """Generate test data."""
    if np.issubdtype(dtype, np.complexfloating):
        real_part = np.random.uniform(-10, 10, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(-10, 10, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    if np.issubdtype(dtype, np.bool_):
        return np.random.choice([True, False], shape).astype(dtype)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate gradient of ones for backward tests."""
    return np.ones(shape).astype(dtype)


def torch_expect_forward(x, n=1, dim=-1, prepend=None, append=None):
    """PyTorch reference forward."""
    return torch.diff(x, n=n, dim=dim, prepend=prepend, append=append)


def torch_expect_backward(x, n, dim, prepend, append, grad):
    """PyTorch reference gradient w.r.t. input."""
    x = x.clone().detach().requires_grad_(True)
    out = torch_expect_forward(x, n, dim, prepend, append)
    out.backward(grad)
    return x.grad


def diff_forward_func(x, n=1, dim=-1, prepend=None, append=None):
    """MindSpore forward wrapper."""
    return mint.diff(x, n, dim, prepend, append)


def diff_backward_func(x, n=1, dim=-1, prepend=None, append=None):
    """MindSpore backward (grad w.r.t. first tensor input)."""

    def forward_fn(x_):
        return mint.diff(x_, n, dim, prepend, append).sum()

    return ops.grad(forward_fn, (0,))(x)


def _run_forward(mode, ms_x, n, dim, prepend, append):
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        return diff_forward_func(ms_x, n, dim, prepend, append)
    context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    fn = jit(diff_forward_func, backend="ms_backend", jit_level="O0")
    return fn(ms_x, n, dim, prepend, append)


def _run_backward(mode, ms_x, n, dim, prepend, append):
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        return diff_backward_func(ms_x, n, dim, prepend, append)
    context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    fn = jit(diff_backward_func, backend="ms_backend", jit_level="O0")
    return fn(ms_x, n, dim, prepend, append)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_diff_std(mode):
    """
    Feature: Standard forward and backward for mint.diff.
    Description: Default n=1, dim=-1, no prepend/append.
    Expectation: Match torch.diff with zero tolerance.
    """
    np.random.seed(42)
    x = generate_random_input((2, 3, 8), np.float32)
    n, dim = 1, -1
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = torch_expect_forward(torch_x, n, dim, None, None)

    ms_x = ms.Tensor(x)
    output = _run_forward(mode, ms_x, n, dim, None, None)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = torch_expect_backward(torch_x, n, dim, None, None, torch.tensor(grad))
    output_grad = _run_backward(mode, ms_x, n, dim, None, None)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32,
    np.int8, np.int32, np.int64,
    np.uint8, np.bool_,
])
def test_diff_different_dtypes(mode, dtype):
    """
    Feature: mint.diff with multiple dtypes.
    Description: Align with torch_cpu supported dtypes.
    Expectation: Forward matches; backward where differentiable.
    """
    np.random.seed(0)
    x = generate_random_input((2, 4, 6), dtype)
    torch_dtype_map = {
        np.int8: torch.int8,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.bool_: torch.bool,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map[dtype])
    n, dim = 1, 1
    expect = torch_expect_forward(torch_x, n, dim, None, None)
    ms_x = ms.Tensor(x)
    output = _run_forward(mode, ms_x, n, dim, None, None)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = torch_expect_backward(torch_x, n, dim, None, None, torch.tensor(grad))
        output_grad = _run_backward(mode, ms_x, n, dim, None, None)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('rank', list(range(1, 9)))
def test_diff_ranks_1d_to_8d(mode, rank):
    """
    Feature: mint.diff on tensors rank 1 through 8.
    Description: Diff along last dimension; inner size large enough for n=2.
    Expectation: Match torch.diff.
    """
    np.random.seed(2)
    shape = tuple(max(2, i + 2) for i in range(rank))
    x = generate_random_input(shape, np.float32)
    n, dim = 2, -1
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = torch_expect_forward(torch_x, n, dim, None, None)
    ms_x = ms.Tensor(x)
    output = _run_forward(mode, ms_x, n, dim, None, None)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = torch_expect_backward(torch_x, n, dim, None, None, torch.tensor(grad))
    output_grad = _run_backward(mode, ms_x, n, dim, None, None)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('n,dim', [
    (1, 0),
    (2, 1),
    (3, -2),
])
def test_diff_n_and_dim(mode, n, dim):
    """
    Feature: Various n and dim for mint.diff.
    Description: Higher-order differences on non-last axes.
    Expectation: Match torch.diff.
    """
    np.random.seed(3)
    x = generate_random_input((4, 8, 10), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = torch_expect_forward(torch_x, n, dim, None, None)
    ms_x = ms.Tensor(x)
    output = _run_forward(mode, ms_x, n, dim, None, None)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = torch_expect_backward(torch_x, n, dim, None, None, torch.tensor(grad))
    output_grad = _run_backward(mode, ms_x, n, dim, None, None)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('which', ['prepend', 'append'])
def test_diff_prepend_only_or_append_only(mode, which):
    """
    Feature: mint.diff with only prepend or only append.
    Description: Boundary tensors along dim without the other optional.
    Expectation: Match torch.diff forward and backward.
    """
    np.random.seed(11)
    x = generate_random_input((2, 3, 6), np.float32)
    n, dim = 1, -1
    boundary_np = generate_random_input((2, 3, 2), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    pt_b = torch.tensor(boundary_np, dtype=torch.float32)
    ms_x = ms.Tensor(x)
    ms_b = ms.Tensor(boundary_np)
    if which == 'prepend':
        expect = torch_expect_forward(torch_x, n, dim, pt_b, None)
        ms_pre, ms_app = ms_b, None
        pt_pre, pt_app = pt_b, None
    else:
        expect = torch_expect_forward(torch_x, n, dim, None, pt_b)
        ms_pre, ms_app = None, ms_b
        pt_pre, pt_app = None, pt_b

    output = _run_forward(mode, ms_x, n, dim, ms_pre, ms_app)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = torch_expect_backward(torch_x, n, dim, pt_pre, pt_app, torch.tensor(grad))
    output_grad = _run_backward(mode, ms_x, n, dim, ms_pre, ms_app)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_diff_prepend_append(mode):
    """
    Feature: mint.diff with prepend and append tensors.
    Description: Optional boundary values along diff dim.
    Expectation: Match torch.diff.
    """
    np.random.seed(4)
    x = generate_random_input((2, 3, 6), np.float32)
    prepend_np = generate_random_input((2, 3, 1), np.float32)
    append_np = generate_random_input((2, 3, 1), np.float32)
    n, dim = 1, -1
    torch_x = torch.tensor(x, dtype=torch.float32)
    pt_pre = torch.tensor(prepend_np, dtype=torch.float32)
    pt_app = torch.tensor(append_np, dtype=torch.float32)
    expect = torch_expect_forward(torch_x, n, dim, pt_pre, pt_app)

    ms_x = ms.Tensor(x)
    ms_pre = ms.Tensor(prepend_np)
    ms_app = ms.Tensor(append_np)
    output = _run_forward(mode, ms_x, n, dim, ms_pre, ms_app)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = torch_expect_backward(torch_x, n, dim, pt_pre, pt_app, torch.tensor(grad))
    output_grad = _run_backward(mode, ms_x, n, dim, ms_pre, ms_app)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_diff_default_arguments(mode):
    """
    Feature: Default parameters for mint.diff.
    Description: Explicit defaults n=1, dim=-1, prepend=None, append=None.
    Expectation: Same as torch.diff defaults.
    """
    np.random.seed(5)
    x = generate_random_input((3, 5, 9), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = torch.diff(torch_x)
    ms_x = ms.Tensor(x)
    output = _run_forward(mode, ms_x, 1, -1, None, None)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = torch_expect_backward(torch_x, 1, -1, None, None, torch.tensor(grad))
    output_grad = _run_backward(mode, ms_x, 1, -1, None, None)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_diff_functional_and_tensor_method(mode):
    """
    Feature: Functional mint.diff vs Tensor.diff.
    Description: Backward is validated for mint.diff (pynative and KBK).
        Tensor.diff forward is checked in PyNative only (ops.diff path).
    Expectation: mint.diff matches torch forward/backward; Tensor.diff forward matches torch.
    """
    np.random.seed(6)
    x = generate_random_input((2, 7), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    n, dim = 1, 0
    expect = torch_expect_forward(torch_x, n, dim, None, None)
    ms_x = ms.Tensor(x)
    out_fn = _run_forward(mode, ms_x, n, dim, None, None)
    allclose_nparray(expect.detach().numpy(), out_fn.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = torch_expect_backward(torch_x, n, dim, None, None, torch.tensor(grad))
    output_grad = _run_backward(mode, ms_x, n, dim, None, None)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)

    context.set_context(mode=ms.PYNATIVE_MODE)
    out_method = ms_x.diff(n, dim, None, None)
    allclose_nparray(expect.detach().numpy(), out_method.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_diff_empty_tensor(mode):
    """
    Feature: Empty batch dimension with mint.diff.
    Description: Shape (0, 8) along diff dim -1.
    Expectation: Match torch.diff shape and values.
    """
    x = np.empty((0, 8), dtype=np.float32)
    n, dim = 1, -1
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = torch_expect_forward(torch_x, n, dim, None, None)
    ms_x = ms.Tensor(x)
    output = _run_forward(mode, ms_x, n, dim, None, None)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = torch_expect_backward(torch_x, n, dim, None, None, torch.tensor(grad))
    output_grad = _run_backward(mode, ms_x, n, dim, None, None)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_diff_special_values_inf_nan(mode):
    """
    Feature: inf and nan along the difference axis.
    Description: Align with torch_cpu finite difference semantics.
    Expectation: Forward and backward match torch.
    """
    x_inf = np.array([[1.0, np.inf, 3.0, 4.0]], dtype=np.float32)
    n, dim = 1, -1
    for x_np in [x_inf, np.array([[1.0, np.nan, 3.0, 5.0]], dtype=np.float32)]:
        torch_x = torch.tensor(x_np, dtype=torch.float32)
        expect = torch_expect_forward(torch_x, n, dim, None, None)
        ms_x = ms.Tensor(x_np)
        output = _run_forward(mode, ms_x, n, dim, None, None)
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = torch_expect_backward(torch_x, n, dim, None, None, torch.tensor(grad))
        output_grad = _run_backward(mode, ms_x, n, dim, None, None)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_diff_non_contiguous(mode):
    """
    Feature: Non-contiguous input via transpose.
    Description: Gradient compared on the base contiguous storage layout.
    Expectation: Match torch.diff after aligning MindSpore grad layout.
    """
    np.random.seed(7)
    dtype = np.float32
    x_np = generate_random_input((2, 3, 5, 4), dtype)
    ms_x_nc = mint.transpose(ms.Tensor(x_np), 2, 3)
    pt_x_base = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    pt_x_nc = pt_x_base.transpose(2, 3)
    assert not ms_x_nc.is_contiguous()
    assert not pt_x_nc.is_contiguous()
    n, dim = 1, -1
    expect = torch_expect_forward(pt_x_nc, n, dim, None, None)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = diff_forward_func(ms_x_nc, n, dim, None, None)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        output = jit(diff_forward_func, backend="ms_backend", jit_level="O0")(
            ms_x_nc, n, dim, None, None)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect.backward(torch.tensor(grad))
    expect_grad_base = pt_x_base.grad.detach().numpy()

    if mode == 'pynative':
        output_grad = diff_backward_func(ms_x_nc, n, dim, None, None)
    else:
        output_grad = jit(diff_backward_func, backend="ms_backend", jit_level="O0")(
            ms_x_nc, n, dim, None, None)
    ms_grad_np = output_grad.asnumpy()
    ms_grad_base = np.transpose(ms_grad_np, (0, 1, 3, 2))
    allclose_nparray(expect_grad_base, ms_grad_base, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_diff_dynamic_shape(mode):
    """
    Feature: Dynamic shape under one compiled path.
    Description: Two distinct 3D shapes, same n and dim.
    Expectation: Forward and backward match torch for each.
    """
    np.random.seed(9)
    n, dim = 1, -1
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    for shape in [(2, 4, 7), (3, 5, 9)]:
        x = generate_random_input(shape, np.float32)
        ms_x = ms.Tensor(x)
        torch_x = torch.tensor(x, dtype=torch.float32)
        expect = torch_expect_forward(torch_x, n, dim, None, None)

        if mode == 'pynative':
            output = diff_forward_func(ms_x, n, dim, None, None)
            grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
            expect_grad = torch_expect_backward(
                torch_x, n, dim, None, None, torch.tensor(grad))
            output_grad = diff_backward_func(ms_x, n, dim, None, None)
        else:
            fwd_jit = jit(diff_forward_func, backend="ms_backend", jit_level="O0")
            bwd_jit = jit(diff_backward_func, backend="ms_backend", jit_level="O0")
            output = fwd_jit(ms_x, n, dim, None, None)
            grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
            expect_grad = torch_expect_backward(
                torch_x, n, dim, None, None, torch.tensor(grad))
            output_grad = bwd_jit(ms_x, n, dim, None, None)

        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_diff_dynamic_rank(mode):
    """
    Feature: Dynamic rank under the same n/dim entry.
    Description: 2D vs 3D inputs with the same jit in KBK.
    Expectation: Forward and backward match torch for each rank.
    """
    np.random.seed(12)
    n, dim = 1, -1
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    for shape in [(4, 9), (2, 3, 9)]:
        x = generate_random_input(shape, np.float32)
        ms_x = ms.Tensor(x)
        torch_x = torch.tensor(x, dtype=torch.float32)
        expect = torch_expect_forward(torch_x, n, dim, None, None)

        if mode == 'pynative':
            output = diff_forward_func(ms_x, n, dim, None, None)
            grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
            expect_grad = torch_expect_backward(
                torch_x, n, dim, None, None, torch.tensor(grad))
            output_grad = diff_backward_func(ms_x, n, dim, None, None)
        else:
            fwd_jit = jit(diff_forward_func, backend="ms_backend", jit_level="O0")
            bwd_jit = jit(diff_backward_func, backend="ms_backend", jit_level="O0")
            output = fwd_jit(ms_x, n, dim, None, None)
            grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
            expect_grad = torch_expect_backward(
                torch_x, n, dim, None, None, torch.tensor(grad))
            output_grad = bwd_jit(ms_x, n, dim, None, None)

        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_diff_value_range(mode):
    """
    Feature: Representative magnitude range along the difference axis.
    Description: SKILL checklist input value ranges; finite large/small mix vs uniform random.
    Expectation: Forward and backward match torch.diff; rtol=0, atol=0.
    """
    x = np.array(
        [[1e-6, 1e2, -3e3, 2e-4, 9e5]],
        dtype=np.float32,
    )
    n, dim = 1, -1
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = torch_expect_forward(torch_x, n, dim, None, None)
    ms_x = ms.Tensor(x)
    output = _run_forward(mode, ms_x, n, dim, None, None)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = torch_expect_backward(
        torch_x, n, dim, None, None, torch.tensor(grad))
    output_grad = _run_backward(mode, ms_x, n, dim, None, None)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        rtol=0,
        atol=0,
        equal_nan=True,
    )


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_diff_vmap(mode, batch_size):
    """
    Feature: vmap batching for mint.diff.
    Description: Batch dimension 0; diff on inner axes.
    Expectation: Matches per-example torch.diff; backward via vmap grad.
    """
    np.random.seed(10)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((batch_size, 3, 6), np.float32)
    n, dim = 1, -1
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = torch.stack([
        torch.diff(torch_x[i], n=n, dim=dim) for i in range(batch_size)])

    ms_x = ms.Tensor(x)

    def vmap_fn(t):
        return mint.diff(t, n, dim, None, None)

    vmap_diff = vmap(vmap_fn, in_axes=0)
    if mode == 'KBK':
        vmap_diff = jit(vmap_diff, backend="ms_backend", jit_level="O0")
    output = vmap_diff(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_list = []
    for i in range(batch_size):
        xi = torch.tensor(x[i], requires_grad=True)
        torch.diff(xi, n=n, dim=dim).backward(torch.tensor(grad[i]))
        expect_grad_list.append(xi.grad.detach().numpy())
    expect_grad = np.stack(expect_grad_list)

    def forward_fn(x_):
        return vmap_diff(x_).sum()

    def vmap_diff_grad(x_):
        return ops.grad(forward_fn, (0,))(x_)

    vmap_grad_fn = vmap_diff_grad
    if mode == 'KBK':
        vmap_grad_fn = jit(vmap_diff_grad, backend="ms_backend", jit_level="O0")
    output_grad = vmap_grad_fn(ms_x)
    allclose_nparray(expect_grad, output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_diff_backward_single_operator(mode):
    """
    Feature: Single-operator backward path sanity check.
    Description: Same as std case with explicit grad comparison.
    Expectation: Grad matches torch.
    """
    x = generate_random_input((2, 3, 8), np.float32)
    n, dim = 1, -1
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = torch_expect_forward(torch_x, n, dim, None, None)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = torch_expect_backward(torch_x, n, dim, None, None, torch.tensor(grad))
    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        out = diff_forward_func(ms_x, n, dim, None, None)
        g = diff_backward_func(ms_x, n, dim, None, None)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        out = jit(diff_forward_func, backend="ms_backend", jit_level="O0")(
            ms_x, n, dim, None, None)
        g = jit(diff_backward_func, backend="ms_backend", jit_level="O0")(
            ms_x, n, dim, None, None)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), g.asnumpy(), equal_nan=True)
