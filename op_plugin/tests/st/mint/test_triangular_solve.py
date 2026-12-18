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
"""triangular_solve op test case"""
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import jit, mint, ops
from mindspore.nn import Cell

from tests.utils.grad import GradOfAllInputs
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


np.random.seed(42)
torch.manual_seed(42)


NP_TO_MS_TYPE = {
    np.float32: ms.float32,
    np.float64: ms.float64,
}

NP_TO_TORCH_TYPE = {
    np.float32: torch.float32,
    np.float64: torch.float64,
}


def generate_rhs(shape, dtype, special=None):
    """Generate rhs input data."""
    out = np.random.uniform(-2, 2, shape).astype(dtype)

    if special == "inf_nan" and out.size > 0 and not np.issubdtype(dtype, np.integer):
        flat = out.reshape(-1)
        flat[0] = np.inf
        if flat.size > 1:
            flat[-1] = np.nan
    return out.astype(dtype)


def generate_triangular_matrix(shape, dtype, upper=True, unitriangular=False,
                               special=None):
    """Generate an invertible triangular matrix."""
    n = shape[-1]
    matrix = np.random.uniform(-2, 2, shape).astype(dtype)

    matrix = np.triu(matrix) if upper else np.tril(matrix)

    if n > 0:
        diag = np.arange(n)
        if unitriangular:
            matrix[..., diag, diag] = 1
        else:
            diag_values = np.random.uniform(1, 3, size=shape[:-1]).astype(dtype)
            matrix[..., diag, diag] = diag_values

    if special == "inf_nan" and matrix.size > 0 and not unitriangular:
        flat = matrix.reshape(-1)
        flat[0] = np.inf
        if flat.size > 1:
            flat[-1] = np.nan

    return matrix.astype(dtype)


class TriangularSolveNet(Cell):
    """MindSpore triangular_solve network."""

    def __init__(self, upper=True, transpose=False, unitriangular=False):
        super().__init__()
        self.upper = upper
        self.transpose = transpose
        self.unitriangular = unitriangular

    def construct(self, rhs, matrix):
        return mint.triangular_solve(rhs, matrix, self.upper, self.transpose, self.unitriangular)[0]


class TriangularSolveTupleNet(Cell):
    """MindSpore triangular_solve tuple network."""

    def __init__(self, upper=True, transpose=False, unitriangular=False):
        super().__init__()
        self.upper = upper
        self.transpose = transpose
        self.unitriangular = unitriangular

    def construct(self, rhs, matrix):
        return mint.triangular_solve(rhs, matrix, self.upper, self.transpose, self.unitriangular)


def triangular_solve_sum(rhs, matrix):
    """Return sum of triangular_solve solution for grad test."""
    return mint.triangular_solve(rhs, matrix)[0].sum()


class TriangularSolveFactory:
    """Factory for triangular_solve forward/backward compare."""

    def __init__(self, upper=True, transpose=False, unitriangular=False):
        self.upper = upper
        self.transpose = transpose
        self.unitriangular = unitriangular
        self.grad_output_np = None

    def forward_pytorch_impl(self, rhs, matrix):
        """Run PyTorch forward triangular_solve."""
        out = torch.triangular_solve(rhs, matrix, self.upper, self.transpose, self.unitriangular)
        self.pt_solution = out[0]
        self.pt_cloned = out[1]
        return out

    def grad_pytorch_impl(self, rhs, matrix):
        """Run PyTorch backward triangular_solve with explicit sensitivity."""
        rhs_leaf = rhs.detach().clone().requires_grad_(True)
        matrix_leaf = matrix.detach().clone().requires_grad_(True)
        solution = torch.triangular_solve(
            rhs_leaf, matrix_leaf, self.upper, self.transpose, self.unitriangular
        )[0]
        grad_output = np.random.uniform(-1, 1, size=solution.shape)
        grad_output = grad_output.astype(solution.detach().cpu().numpy().dtype)
        self.grad_output_np = grad_output
        solution.backward(torch.tensor(grad_output, dtype=solution.dtype))
        return rhs_leaf.grad, matrix_leaf.grad

    def forward_mindspore_impl(self, rhs, matrix):
        net = TriangularSolveTupleNet(self.upper, self.transpose, self.unitriangular)
        if ms.get_context('mode') == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        return net(rhs, matrix)

    def grad_mindspore_impl(self, rhs, matrix):
        net = TriangularSolveNet(self.upper, self.transpose, self.unitriangular)
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        grad_output = ms.tensor(self.grad_output_np)
        if ms.get_context('mode') == ms.GRAPH_MODE:
            grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")
        return grad_net(rhs, matrix, grad_output)


def set_mode(mode):
    """Set MindSpore execution mode."""
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def compare_forward(rhs_np, matrix_np, dtype, upper=True, transpose=False, unitriangular=False):
    """Compare forward result between MindSpore and PyTorch."""
    torch_rhs = torch.tensor(rhs_np, dtype=NP_TO_TORCH_TYPE[dtype])
    torch_matrix = torch.tensor(matrix_np, dtype=NP_TO_TORCH_TYPE[dtype])
    ms_rhs = ms.tensor(rhs_np, dtype=NP_TO_MS_TYPE[dtype])
    ms_matrix = ms.tensor(matrix_np, dtype=NP_TO_MS_TYPE[dtype])
    factory = TriangularSolveFactory(upper, transpose, unitriangular)
    expect_solution, expect_cloned = factory.forward_pytorch_impl(torch_rhs, torch_matrix)
    ms_solution, ms_cloned = factory.forward_mindspore_impl(ms_rhs, ms_matrix)
    allclose_nparray(
        expect_solution.detach().cpu().numpy(), ms_solution.asnumpy(),
        rtol=0, atol=0, equal_nan=True
    )
    allclose_nparray(
        expect_cloned.detach().cpu().numpy(), ms_cloned.asnumpy(),
        rtol=0, atol=0, equal_nan=True
    )
    return factory, ms_rhs, ms_matrix


def compare_backward(factory, rhs_np, matrix_np, dtype):
    torch_rhs = torch.tensor(rhs_np, dtype=NP_TO_TORCH_TYPE[dtype])
    torch_matrix = torch.tensor(matrix_np, dtype=NP_TO_TORCH_TYPE[dtype])
    expect_rhs_grad, expect_matrix_grad = factory.grad_pytorch_impl(torch_rhs, torch_matrix)
    ms_rhs = ms.tensor(rhs_np, dtype=NP_TO_MS_TYPE[dtype])
    ms_matrix = ms.tensor(matrix_np, dtype=NP_TO_MS_TYPE[dtype])
    ms_rhs_grad, ms_matrix_grad = factory.grad_mindspore_impl(ms_rhs, ms_matrix)
    allclose_nparray(expect_rhs_grad.detach().cpu().numpy(), ms_rhs_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(
        expect_matrix_grad.detach().cpu().numpy(), ms_matrix_grad.asnumpy(),
        rtol=0, atol=0, equal_nan=True
    )


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_triangular_solve_forward_backward_default(mode, dtype):
    """
    Feature: triangular_solve default-parameter forward and backward.
    Description: Test default parameter setting with float32/float64 in pynative and KBK modes.
    Expectation: Forward outputs and backward gradients match PyTorch.
    """
    set_mode(mode)
    matrix = generate_triangular_matrix((4, 4), dtype, upper=True)
    rhs = generate_rhs((4, 3), dtype)
    factory, _, _ = compare_forward(rhs, matrix, dtype)
    if needs_backward(dtype):
        compare_backward(factory, rhs, matrix, dtype)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('upper,transpose,unitriangular', [
    (True, False, False),
    (False, False, False),
    (True, True, False),
    (False, True, True),
])
def test_triangular_solve_attr_combinations(mode, dtype, upper, transpose, unitriangular):
    """
    Feature: triangular_solve attribute combinations.
    Description: Test upper, transpose and unitriangular combinations in pynative and KBK modes.
    Expectation: Forward outputs and backward gradients match PyTorch.
    """
    set_mode(mode)
    matrix = generate_triangular_matrix((2, 4, 4), dtype, upper=upper, unitriangular=unitriangular)
    rhs = generate_rhs((2, 4, 2), dtype)
    factory, _, _ = compare_forward(rhs, matrix, dtype, upper, transpose, unitriangular)
    if needs_backward(dtype):
        compare_backward(factory, rhs, matrix, dtype)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape_a,shape_b', [
    ((4, 4), (4, 2)),
    ((2, 4, 4), (2, 4, 3)),
    ((2, 3, 4, 4), (2, 3, 4, 2)),
    ((1, 2, 1, 4, 4), (1, 2, 1, 4, 2)),
    ((1, 1, 2, 1, 4, 4), (1, 1, 2, 1, 4, 2)),
])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_triangular_solve_shape_dtype(mode, shape_a, shape_b, dtype):
    """
    Feature: triangular_solve shape and float dtype coverage.
    Description: Test float32 and float64 inputs on 2D to 6D legal shapes in pynative and KBK modes.
    Expectation: Forward outputs and backward gradients match PyTorch.
    """
    set_mode(mode)
    matrix = generate_triangular_matrix(shape_a, dtype, upper=True)
    rhs = generate_rhs(shape_b, dtype)
    factory, _, _ = compare_forward(rhs, matrix, dtype)
    compare_backward(factory, rhs, matrix, dtype)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_triangular_solve_value_special_empty(mode, dtype):
    """
    Feature: triangular_solve value range, special value and empty tensor coverage.
    Description: Test regular values, inf, nan and empty tensor inputs in pynative and KBK modes.
    Expectation: Forward outputs and backward gradients match PyTorch.
    """
    set_mode(mode)

    for rhs_shape, matrix_shape in [((4, 2), (4, 4)), ((0, 4, 2), (0, 4, 4)), ((2, 4, 0), (2, 4, 4))]:
        matrix = generate_triangular_matrix(matrix_shape, dtype, upper=True)
        rhs = generate_rhs(rhs_shape, dtype)
        compare_forward(rhs, matrix, dtype)

    matrix = generate_triangular_matrix((4, 4), dtype, upper=True, special='inf_nan')
    rhs = generate_rhs((4, 2), dtype, special='inf_nan')
    factory, _, _ = compare_forward(rhs, matrix, dtype)
    if needs_backward(dtype):
        compare_backward(factory, rhs, matrix, dtype)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_triangular_solve_non_contiguous(mode, dtype):
    """
    Feature: triangular_solve non-contiguous inputs.
    Description: Construct non-contiguous rhs and matrix with transpose in pynative and KBK modes.
    Expectation: Forward outputs and backward gradients match PyTorch.
    """
    set_mode(mode)
    matrix_np = generate_triangular_matrix((2, 4, 4), dtype, upper=False)
    rhs_np = generate_rhs((2, 2, 4), dtype)

    pt_matrix_base = torch.tensor(matrix_np, dtype=NP_TO_TORCH_TYPE[dtype])
    pt_rhs_base = torch.tensor(rhs_np, dtype=NP_TO_TORCH_TYPE[dtype])
    pt_matrix = pt_matrix_base.transpose(-1, -2)
    pt_rhs = pt_rhs_base.transpose(-1, -2)
    assert not pt_matrix.is_contiguous()
    assert not pt_rhs.is_contiguous()

    ms_matrix_base = ms.tensor(matrix_np, dtype=NP_TO_MS_TYPE[dtype])
    ms_rhs_base = ms.tensor(rhs_np, dtype=NP_TO_MS_TYPE[dtype])
    ms_matrix = mint.transpose(ms_matrix_base, -1, -2)
    ms_rhs = mint.transpose(ms_rhs_base, -1, -2)
    assert not ms_matrix.is_contiguous()
    assert not ms_rhs.is_contiguous()

    factory = TriangularSolveFactory(False, False, False)
    expect_solution, expect_cloned = factory.forward_pytorch_impl(pt_rhs, pt_matrix)
    ms_solution, ms_cloned = factory.forward_mindspore_impl(ms_rhs, ms_matrix)
    allclose_nparray(
        expect_solution.detach().cpu().numpy(), ms_solution.asnumpy(),
        rtol=0, atol=0, equal_nan=True
    )
    allclose_nparray(
        expect_cloned.detach().cpu().numpy(), ms_cloned.asnumpy(),
        rtol=0, atol=0, equal_nan=True
    )

    if needs_backward(dtype):
        expect_rhs_grad, expect_matrix_grad = factory.grad_pytorch_impl(pt_rhs, pt_matrix)
        ms_rhs_grad, ms_matrix_grad = factory.grad_mindspore_impl(ms_rhs, ms_matrix)
        allclose_nparray(
            expect_rhs_grad.detach().cpu().numpy(), ms_rhs_grad.asnumpy(),
            rtol=0, atol=0, equal_nan=True
        )
        allclose_nparray(
            expect_matrix_grad.detach().cpu().numpy(), ms_matrix_grad.asnumpy(),
            rtol=0, atol=0, equal_nan=True
        )


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['KBK'])
@pytest.mark.parametrize('dynamic_rank', [False, True])
def test_triangular_solve_dynamic_shape_rank(mode, dynamic_rank):
    """
    Feature: triangular_solve dynamic shape and dynamic rank support.
    Description: Test legal dynamic shape and dynamic rank inputs in KBK mode with forward and backward compare.
    Expectation: Forward outputs and backward gradients match PyTorch.
    """
    set_mode(mode)

    net = TriangularSolveTupleNet()

    if dynamic_rank:
        dyn_rhs = ms.Tensor(shape=None, dtype=ms.float32)
        dyn_matrix = ms.Tensor(shape=None, dtype=ms.float32)
        input_pairs = [
            ((4, 2), (4, 4)),
            ((2, 4, 3), (2, 4, 4)),
        ]
    else:
        dyn_rhs = ms.Tensor(shape=[None, 4, None], dtype=ms.float32)
        dyn_matrix = ms.Tensor(shape=[None, 4, 4], dtype=ms.float32)
        input_pairs = [
            ((2, 4, 2), (2, 4, 4)),
            ((3, 4, 1), (3, 4, 4)),
        ]

    net.set_inputs(dyn_rhs, dyn_matrix)
    net = jit(net, backend="ms_backend", jit_level="O0")

    for rhs_shape, matrix_shape in input_pairs:
        rhs_np = generate_rhs(rhs_shape, np.float32)
        matrix_np = generate_triangular_matrix(matrix_shape, np.float32, upper=True)
        torch_rhs = torch.tensor(rhs_np)
        torch_matrix = torch.tensor(matrix_np)
        torch_out = torch.triangular_solve(torch_rhs, torch_matrix)
        ms_rhs = ms.tensor(rhs_np)
        ms_matrix = ms.tensor(matrix_np)
        ms_out = net(ms_rhs, ms_matrix)
        allclose_nparray(torch_out[0].detach().numpy(), ms_out[0].asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(torch_out[1].detach().numpy(), ms_out[1].asnumpy(), rtol=0, atol=0, equal_nan=True)

        torch_rhs_grad_ref = torch.tensor(rhs_np, dtype=torch.float32, requires_grad=True)
        torch_matrix_grad_ref = torch.tensor(matrix_np, dtype=torch.float32, requires_grad=True)
        torch.triangular_solve(torch_rhs_grad_ref, torch_matrix_grad_ref)[0].sum().backward()
        expect_rhs_grad = torch_rhs_grad_ref.grad
        expect_matrix_grad = torch_matrix_grad_ref.grad
        grad_fn = ops.grad(triangular_solve_sum, (0, 1))
        ms_rhs_grad, ms_matrix_grad = grad_fn(ms_rhs, ms_matrix)
        allclose_nparray(
            expect_rhs_grad.detach().cpu().numpy(), ms_rhs_grad.asnumpy(),
            rtol=0, atol=0, equal_nan=True
        )
        allclose_nparray(
            expect_matrix_grad.detach().cpu().numpy(), ms_matrix_grad.asnumpy(),
            rtol=0, atol=0, equal_nan=True
        )
