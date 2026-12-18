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
"""Tensor.scatter_add_ inplace op test case."""

import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import ops, jit, mint
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    return np.random.uniform(-10, 10, shape).astype(dtype)


def set_mode(mode):
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


class ScatterAddNet(ms.nn.Cell):
    def construct(self, input_x, dim, index, src):
        input_x.scatter_add_(dim, index, src)
        return input_x


def scatter_add_forward_func(input_x, dim, index, src):
    return ScatterAddNet()(input_x, dim, index, src)


def scatter_add_backward_func(input_x, dim, index, src):
    """
    Backward: use inner forward that does out = inp * 1 then in-place on out,
    so MindSpore does not see in-place on a leaf (same as test_masked_fill_.py).
    """
    def forward_for_grad(inp, d, idx, s):
        out = inp * 1.0
        return ScatterAddNet()(out, d, idx, s)
    grad_fn = ops.grad(forward_for_grad, (0, 3))
    return grad_fn(input_x, dim, index, src)


KBK_SCATTER_ADD_FORWARD = jit(scatter_add_forward_func, backend="ms_backend", jit_level="O0")
KBK_SCATTER_ADD_BACKWARD = jit(scatter_add_backward_func, backend="ms_backend", jit_level="O0")


def scatter_add_forward(mode, input_x, dim, index, src):
    if mode == "pynative":
        return scatter_add_forward_func(input_x, dim, index, src)
    return KBK_SCATTER_ADD_FORWARD(input_x, dim, index, src)


def scatter_add_backward(mode, input_x, dim, index, src):
    if mode == "pynative":
        return scatter_add_backward_func(input_x, dim, index, src)
    return KBK_SCATTER_ADD_BACKWARD(input_x, dim, index, src)


def to_numpy(t):
    if t.dtype == torch.bfloat16:
        return t.detach().to(torch.float32).cpu().numpy()
    return t.detach().cpu().numpy()


def _pt_leaf_and_non_leaf(data, dtype=None):
    """
    Return (leaf, non_leaf) for PyTorch in-place ops.
    In-place is done on non_leaf (= leaf * 1.0); backward fills leaf.grad.
    Same pattern as test_masked_fill_.py / test_add_.py.
    """
    leaf = torch.tensor(data.copy(), dtype=dtype, requires_grad=True)
    return leaf, leaf * 1.0


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_scatter_add_inplace_default(mode):
    """
    Feature: Tensor.scatter_add_ default.
    Description: Forward and backward match PyTorch.
    Expectation: rtol=0, atol=0.
    """
    set_mode(mode)
    np.random.seed(0)
    x_np = generate_random_input((5, 5), np.float32)
    src_np = generate_random_input((3, 3), np.float32)
    index_np = np.array([[0, 0, 0], [2, 2, 2], [4, 4, 4]], dtype=np.int64)
    dim = 0
    pt_x_leaf, pt_x = _pt_leaf_and_non_leaf(x_np)
    pt_src = torch.tensor(src_np.copy(), dtype=torch.float32, requires_grad=True)
    pt_index = torch.tensor(index_np)
    pt_out = pt_x.scatter_add_(dim, pt_index, pt_src)
    grad_out = torch.ones_like(pt_out)
    pt_out.backward(grad_out)
    ms_x = ms.Tensor(x_np.copy(), dtype=ms.float32)
    ms_src = ms.Tensor(src_np.copy(), dtype=ms.float32)
    ms_index = ms.Tensor(index_np, dtype=ms.int64)
    out = scatter_add_forward(mode, ms_x, dim, ms_index, ms_src)
    dx, dsrc = scatter_add_backward(mode, ms.Tensor(x_np.copy()), dim, ms_index, ms.Tensor(src_np.copy()))
    allclose_nparray(to_numpy(pt_out), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(pt_x_leaf.grad), dx.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(pt_src.grad), dsrc.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_scatter_add_inplace_dtype(mode, dtype):
    """
    Feature: Tensor.scatter_add_ dtype.
    Description: float16 and float32.
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    np.random.seed(1)
    x_np = generate_random_input((4, 5), dtype)
    src_np = generate_random_input((2, 2), dtype)
    index_np = np.array([[1, 2], [1, 2]], dtype=np.int64)
    dim = 1
    torch_dtype = torch.float32 if dtype == np.float32 else torch.float16
    pt_x_leaf, pt_x = _pt_leaf_and_non_leaf(x_np, torch_dtype)
    pt_src = torch.tensor(src_np.copy(), dtype=torch_dtype, requires_grad=True)
    pt_index = torch.tensor(index_np)
    pt_out = pt_x.scatter_add_(dim, pt_index, pt_src)
    pt_out.backward(torch.ones_like(pt_out))
    ms_x = ms.Tensor(x_np.copy(), dtype=ms.float32 if dtype == np.float32 else ms.float16)
    ms_src = ms.Tensor(src_np.copy(), dtype=ms.float32 if dtype == np.float32 else ms.float16)
    ms_index = ms.Tensor(index_np, dtype=ms.int64)
    out = scatter_add_forward(mode, ms_x, dim, ms_index, ms_src)
    dx, dsrc = scatter_add_backward(mode, ms.Tensor(x_np.copy(), dtype=out.dtype), dim, ms_index,
                                    ms.Tensor(src_np.copy(), dtype=out.dtype))
    allclose_nparray(to_numpy(pt_out), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(pt_x_leaf.grad), dx.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(pt_src.grad), dsrc.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_scatter_add_inplace_bfloat16(mode):
    """
    Feature: Tensor.scatter_add_ bfloat16.
    Description: bfloat16 dtype.
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    np.random.seed(0)
    x_np = generate_random_input((3, 4), np.float32)
    src_np = generate_random_input((2, 2), np.float32)
    index_np = np.array([[0, 1], [2, 3]], dtype=np.int64)
    dim = 1
    pt_x_leaf, pt_x = _pt_leaf_and_non_leaf(x_np, torch.bfloat16)
    pt_src = torch.tensor(src_np.copy(), dtype=torch.bfloat16, requires_grad=True)
    pt_index = torch.tensor(index_np)
    pt_out = pt_x.scatter_add_(dim, pt_index, pt_src)
    pt_out.backward(torch.ones_like(pt_out))
    ms_x = ms.Tensor(x_np.copy(), dtype=ms.bfloat16)
    ms_src = ms.Tensor(src_np.copy(), dtype=ms.bfloat16)
    ms_index = ms.Tensor(index_np, dtype=ms.int64)
    out = scatter_add_forward(mode, ms_x, dim, ms_index, ms_src)
    dx, dsrc = scatter_add_backward(mode, ms.Tensor(x_np.copy(), dtype=ms.bfloat16), dim, ms_index,
                                    ms.Tensor(src_np.copy(), dtype=ms.bfloat16))
    allclose_nparray(to_numpy(pt_out), out.float().asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(pt_x_leaf.grad), dx.float().asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(pt_src.grad), dsrc.float().asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_scatter_add_inplace_empty(mode):
    """
    Feature: Tensor.scatter_add_ empty tensor.
    Description: Empty index/src along scatter dim.
    Expectation: No crash, match PyTorch.
    """
    set_mode(mode)
    x_np = np.zeros((2, 0, 4), dtype=np.float32)
    src_np = np.zeros((2, 0, 4), dtype=np.float32)
    index_np = np.zeros((2, 0, 4), dtype=np.int64)
    dim = 1
    pt_x_leaf, pt_x = _pt_leaf_and_non_leaf(x_np)
    pt_src = torch.tensor(src_np.copy(), dtype=torch.float32, requires_grad=True)
    pt_index = torch.tensor(index_np)
    pt_out = pt_x.scatter_add_(dim, pt_index, pt_src)
    pt_out.backward(torch.ones_like(pt_out))
    ms_x = ms.Tensor(x_np.copy())
    ms_src = ms.Tensor(src_np.copy())
    ms_index = ms.Tensor(index_np, dtype=ms.int64)
    out = scatter_add_forward(mode, ms_x, dim, ms_index, ms_src)
    dx, dsrc = scatter_add_backward(mode, ms.Tensor(x_np.copy()), dim, ms_index, ms.Tensor(src_np.copy()))
    allclose_nparray(to_numpy(pt_out), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(pt_x_leaf.grad), dx.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(pt_src.grad), dsrc.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_scatter_add_inplace_nan_inf(mode):
    """
    Feature: Tensor.scatter_add_ with nan/inf.
    Description: Special values propagate.
    Expectation: Match PyTorch with equal_nan=True.
    """
    set_mode(mode)
    x_np = np.array([[1.0, 2.0, np.nan, 4.0, 5.0]], dtype=np.float32)
    src_np = np.array([[np.inf, -np.inf]], dtype=np.float32)
    index_np = np.array([[2, 4]], dtype=np.int64)
    dim = 1
    pt_x_leaf, pt_x = _pt_leaf_and_non_leaf(x_np)
    pt_src = torch.tensor(src_np.copy(), dtype=torch.float32, requires_grad=True)
    pt_index = torch.tensor(index_np)
    pt_out = pt_x.scatter_add_(dim, pt_index, pt_src)
    pt_out.backward(torch.ones_like(pt_out))
    ms_x = ms.Tensor(x_np.copy())
    ms_src = ms.Tensor(src_np.copy())
    ms_index = ms.Tensor(index_np, dtype=ms.int64)
    out = scatter_add_forward(mode, ms_x, dim, ms_index, ms_src)
    dx, dsrc = scatter_add_backward(mode, ms.Tensor(x_np.copy()), dim, ms_index, ms.Tensor(src_np.copy()))
    allclose_nparray(to_numpy(pt_out), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(pt_x_leaf.grad), dx.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(pt_src.grad), dsrc.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_scatter_add_inplace_value_ranges(mode):
    """
    Feature: Tensor.scatter_add_ input value ranges.
    Description: Large and small value ranges.
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    x_np = np.array([[1e9, -1e9, 1e-9, 0.0, -1e-9]], dtype=np.float32)
    src_np = np.array([[1.0, 2.0]], dtype=np.float32)
    index_np = np.array([[1, 3]], dtype=np.int64)
    dim = 1
    pt_x_leaf, pt_x = _pt_leaf_and_non_leaf(x_np)
    pt_src = torch.tensor(src_np.copy(), dtype=torch.float32, requires_grad=True)
    pt_index = torch.tensor(index_np)
    pt_out = pt_x.scatter_add_(dim, pt_index, pt_src)
    pt_out.backward(torch.ones_like(pt_out))
    ms_x = ms.Tensor(x_np.copy())
    ms_src = ms.Tensor(src_np.copy())
    ms_index = ms.Tensor(index_np, dtype=ms.int64)
    out = scatter_add_forward(mode, ms_x, dim, ms_index, ms_src)
    dx, dsrc = scatter_add_backward(mode, ms.Tensor(x_np.copy()), dim, ms_index, ms.Tensor(src_np.copy()))
    allclose_nparray(to_numpy(pt_out), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(pt_x_leaf.grad), dx.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(pt_src.grad), dsrc.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("input_shape,index_src_shape,dim", [
    ((6,), (4,), 0),
    ((3, 4), (3, 2), 1),
    ((2, 3, 4), (2, 2, 4), 1),
    ((2, 2, 3, 4), (2, 2, 2, 4), 2),
    ((2, 2, 2, 3, 4), (2, 2, 2, 2, 4), 3),
    ((2, 2, 2, 2, 3, 4), (2, 2, 2, 2, 2, 4), 4),
    ((2, 2, 2, 2, 2, 3, 4), (2, 2, 2, 2, 2, 2, 4), 5),
    ((2, 2, 2, 2, 2, 2, 3, 4), (2, 2, 2, 2, 2, 2, 2, 4), 6),
])
def test_scatter_add_inplace_dimensions(mode, input_shape, index_src_shape, dim):
    """
    Feature: Tensor.scatter_add_ various dimensions.
    Description: 1D-8D inputs.
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    np.random.seed(2)
    x_np = generate_random_input(input_shape, np.float32)
    src_np = generate_random_input(index_src_shape, np.float32)
    index_np = np.random.randint(0, input_shape[dim], size=index_src_shape, dtype=np.int64)
    pt_x_leaf, pt_x = _pt_leaf_and_non_leaf(x_np)
    pt_src = torch.tensor(src_np.copy(), dtype=torch.float32, requires_grad=True)
    pt_index = torch.tensor(index_np)
    pt_out = pt_x.scatter_add_(dim, pt_index, pt_src)
    pt_out.backward(torch.ones_like(pt_out))
    ms_x = ms.Tensor(x_np.copy())
    ms_src = ms.Tensor(src_np.copy())
    ms_index = ms.Tensor(index_np, dtype=ms.int64)
    out = scatter_add_forward(mode, ms_x, dim, ms_index, ms_src)
    dx, dsrc = scatter_add_backward(mode, ms.Tensor(x_np.copy()), dim, ms_index, ms.Tensor(src_np.copy()))
    allclose_nparray(to_numpy(pt_out), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(pt_x_leaf.grad), dx.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(pt_src.grad), dsrc.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_scatter_add_inplace_non_contiguous(mode):
    """
    Feature: Tensor.scatter_add_ non-contiguous input.
    Description: base (2,3,4) and src_base (2,3,4) transpose(0,1) -> (3,2,4);
                 index same shape as transposed input, scatter dim=1.
    Expectation: Forward/Backward match PyTorch.
    """
    set_mode(mode)
    np.random.seed(3)
    base_np = np.random.uniform(-2.0, 2.0, (2, 3, 4)).astype(np.float32)
    src_np = np.random.uniform(-2.0, 2.0, (2, 3, 4)).astype(np.float32)
    index_np = np.random.randint(0, 2, (3, 2, 4), dtype=np.int64)
    dim = 1
    base_leaf = torch.tensor(base_np, dtype=torch.float32, requires_grad=True)
    src_leaf = torch.tensor(src_np, dtype=torch.float32, requires_grad=True)
    pt_x = (base_leaf * 1.0).transpose(0, 1)  # (3,2,4)
    pt_src = (src_leaf * 1.0).transpose(0, 1)
    pt_index = torch.tensor(index_np, dtype=torch.int64)
    pt_out = pt_x.scatter_add_(dim, pt_index, pt_src)
    pt_out.backward(torch.ones_like(pt_out))
    ms_base = ms.Tensor(base_np)
    ms_src_base = ms.Tensor(src_np)
    ms_x = mint.transpose(ms_base, 0, 1)       # (3,2,4)
    ms_src = mint.transpose(ms_src_base, 0, 1) # (3,2,4)
    ms_index = ms.Tensor(index_np, dtype=ms.int64)
    def forward(inp, d, idx, s):
        inp_copy = inp * 1.0
        inp_copy.scatter_add_(d, idx, s)
        return inp_copy
    ms_out = forward(ms_x, dim, ms_index, ms_src)
    grad_fn = ops.grad(forward, (0, 3))
    ms_dx, ms_dsrc = grad_fn(ms_x, dim, ms_index, ms_src)
    ms_dx_base = mint.transpose(ms_dx, 0, 1)
    ms_dsrc_base = mint.transpose(ms_dsrc, 0, 1)
    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(base_leaf.grad.detach().numpy(), ms_dx_base.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(src_leaf.grad.detach().numpy(), ms_dsrc_base.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_scatter_add_inplace_dynamic_shape(mode):
    """
    Feature: Tensor.scatter_add_ multiple shapes in one test.
    Description: Dynamic shape/rank coverage.
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    cases = [
        ((5, 5), (3, 3), np.array([[0, 0, 0], [2, 2, 2], [4, 4, 4]], dtype=np.int64), 0),
        ((4, 6), (4, 2), np.array([[0, 2], [1, 3], [2, 4], [3, 5]], dtype=np.int64), 1),
    ]
    for input_shape, src_shape, index_np, dim in cases:
        np.random.seed(4)
        x_np = generate_random_input(input_shape, np.float32)
        src_np = generate_random_input(src_shape, np.float32)
        pt_x_leaf, pt_x = _pt_leaf_and_non_leaf(x_np)
        pt_src = torch.tensor(src_np.copy(), dtype=torch.float32, requires_grad=True)
        pt_index = torch.tensor(index_np)
        pt_out = pt_x.scatter_add_(dim, pt_index, pt_src)
        pt_out.backward(torch.ones_like(pt_out))
        ms_x = ms.Tensor(x_np.copy())
        ms_src = ms.Tensor(src_np.copy())
        ms_index = ms.Tensor(index_np, dtype=ms.int64)
        out = scatter_add_forward(mode, ms_x, dim, ms_index, ms_src)
        dx, dsrc = scatter_add_backward(mode, ms.Tensor(x_np.copy()), dim, ms_index, ms.Tensor(src_np.copy()))
        allclose_nparray(to_numpy(pt_out), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(to_numpy(pt_x_leaf.grad), dx.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(to_numpy(pt_src.grad), dsrc.asnumpy(), rtol=0, atol=0, equal_nan=True)
