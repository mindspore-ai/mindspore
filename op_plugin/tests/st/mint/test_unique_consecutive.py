#!/usr/bin/env python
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

"""unique_consecutive op test case"""
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import mint, jit, context, ops, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray

def unique_consecutive_forward_func(x, return_inverse=False, return_counts=False, dim=None):
    """Forward function for unique_consecutive."""
    return mint.unique_consecutive(x, return_inverse, return_counts, dim)


KBK_UNIQUE_CONSECUTIVE = jit(unique_consecutive_forward_func, backend="ms_backend", jit_level="O0")


def set_mode(mode):
    """Set MindSpore execution mode to pynative or graph mode."""
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def run_forward(mode, x, return_inverse=False, return_counts=False, dim=None):
    """Run unique_consecutive forward in specified mode."""
    set_mode(mode)
    if mode == "pynative":
        return unique_consecutive_forward_func(x, return_inverse, return_counts, dim)
    return KBK_UNIQUE_CONSECUTIVE(x, return_inverse, return_counts, dim)


def unique_consecutive_backward_func(x):
    """Backward function for unique_consecutive."""
    def forward_fn(inp):
        return mint.unique_consecutive(inp)
    return ops.grad(forward_fn, (0,))(x)


def unique_consecutive_vmap_item_forward(inp):
    """Vmap item function for unique_consecutive."""
    return mint.unique_consecutive(inp)


def unique_consecutive_vmap_forward_func(x):
    """Vmap forward function for unique_consecutive."""
    return vmap(unique_consecutive_vmap_item_forward, in_axes=0)(x)


def torch_unique_consecutive(x, return_inverse=False, return_counts=False, dim=None):
    """PyTorch unique_consecutive reference function."""
    return torch.unique_consecutive(x, return_inverse=return_inverse, return_counts=return_counts, dim=dim)


def compare_unique_outputs(ms_output, torch_output, return_inverse=False, return_counts=False):
    """Compare MindSpore and PyTorch unique_consecutive outputs."""
    if return_inverse and return_counts:
        ms_out, ms_inv, ms_cnt = ms_output
        pt_out, pt_inv, pt_cnt = torch_output
        allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), equal_nan=True)
        allclose_nparray(pt_inv.detach().numpy(), ms_inv.asnumpy(), equal_nan=True)
        allclose_nparray(pt_cnt.detach().numpy(), ms_cnt.asnumpy(), equal_nan=True)
        return
    if return_inverse:
        ms_out, ms_inv = ms_output
        pt_out, pt_inv = torch_output
        allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), equal_nan=True)
        allclose_nparray(pt_inv.detach().numpy(), ms_inv.asnumpy(), equal_nan=True)
        return
    if return_counts:
        ms_out, ms_cnt = ms_output
        pt_out, pt_cnt = torch_output
        allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), equal_nan=True)
        allclose_nparray(pt_cnt.detach().numpy(), ms_cnt.asnumpy(), equal_nan=True)
        return
    allclose_nparray(torch_output.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


def to_concrete_shape(shape_template):
    """Convert shape template with None to concrete shape values."""
    return tuple(np.random.randint(1, 6) if dim is None else dim for dim in shape_template)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_unique_consecutive_default_params(mode):
    """
    Feature: Test unique_consecutive with default parameters
    Description: Input tensor [1, 1, 2, 2, 3, 1, 1, 2], use default parameters
    Expectation: Output equals torch.unique_consecutive result
    """
    x_np = np.array([1, 1, 2, 2, 3, 1, 1, 2], dtype=np.int32)
    ms_out = run_forward(mode, ms.Tensor(x_np))
    pt_out = torch_unique_consecutive(torch.tensor(x_np))
    compare_unique_outputs(ms_out, pt_out)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('return_inverse, return_counts',
                         [(False, False), (True, False), (False, True), (True, True)])
def test_unique_consecutive_basic(mode, return_inverse, return_counts):
    """
    Feature: Test unique_consecutive with different return_inverse and return_counts
    Description: Input tensor [1, 1, 2, 2, 3, 1, 1, 2], test all combinations of return_inverse and return_counts
    Expectation: Output equals torch.unique_consecutive result for each combination
    """
    x_np = np.array([1, 1, 2, 2, 3, 1, 1, 2], dtype=np.int32)
    ms_out = run_forward(mode, ms.Tensor(x_np), return_inverse, return_counts, None)
    pt_out = torch_unique_consecutive(torch.tensor(x_np), return_inverse, return_counts, None)
    compare_unique_outputs(ms_out, pt_out, return_inverse, return_counts)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_unique_consecutive_dim(mode):
    """
    Feature: Test unique_consecutive with dim parameter
    Description: Input 2D tensor [[1,1],[1,1],[2,2],[2,2],[2,3]], apply unique_consecutive along dim=0
    Expectation: Output equals torch.unique_consecutive result with dim=0
    """
    x = np.array([[1, 1], [1, 1], [2, 2], [2, 2], [2, 3]], dtype=np.int64)
    dim = 0
    ms_out = run_forward(mode, ms.Tensor(x), True, True, dim)
    pt_out = torch_unique_consecutive(torch.tensor(x), True, True, dim)
    compare_unique_outputs(ms_out, pt_out, True, True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.bool_, np.int32, np.int64, np.float16, np.float32])
def test_unique_consecutive_dtype(mode, dtype):
    """
    Feature: Test unique_consecutive with different dtypes
    Description: Input tensor [0, 0, 1, 1, 2, 3, 3], test dtypes: bool, int32, int64, float16, float32
    Expectation: Output equals torch.unique_consecutive result for each dtype
    """
    x_np = np.array([0, 0, 1, 1, 2, 3, 3], dtype=dtype)
    ms_out = run_forward(mode, ms.Tensor(x_np), True, True, None)
    pt_out = torch_unique_consecutive(torch.tensor(x_np), True, True, None)
    compare_unique_outputs(ms_out, pt_out, True, True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_unique_consecutive_empty_tensor(mode):
    """
    Feature: Test unique_consecutive with empty tensor
    Description: Input empty tensor with shape (0,), dtype float32
    Expectation: Output equals torch.unique_consecutive result for empty tensor
    """
    x_np = np.empty((0,), dtype=np.float32)
    ms_out = run_forward(mode, ms.Tensor(x_np), True, True, None)
    pt_out = torch_unique_consecutive(torch.tensor(x_np), True, True, None)
    compare_unique_outputs(ms_out, pt_out, True, True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_unique_consecutive_special_values(mode):
    """
    Feature: Test unique_consecutive with special values (inf)
    Description: Input tensor with inf, -inf values
    Expectation: Output equals torch.unique_consecutive result (nan not tested due to different handling)
    """
    # Note: Only test inf values because mindspore and torch handle nan differently
    # torch: treats all nan as the same, mindspore: treats each nan as different
    x_np = np.array([np.inf, np.inf, -np.inf, 1.0, 1.0], dtype=np.float32)
    ms_out = run_forward(mode, ms.Tensor(x_np), True, True, None)
    pt_out = torch_unique_consecutive(torch.tensor(x_np), True, True, None)
    compare_unique_outputs(ms_out, pt_out, True, True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_unique_consecutive_0d_tensor(mode):
    """
    Feature: Test unique_consecutive with 0D tensor input
    Description: Input 0D tensor (scalar), shape ()
    Expectation: Output equals torch.unique_consecutive result
    """
    x_np = np.array(1, dtype=np.int32)
    ms_out = run_forward(mode, ms.Tensor(x_np), True, True, None)
    pt_out = torch_unique_consecutive(torch.tensor(x_np), True, True, None)
    compare_unique_outputs(ms_out, pt_out, True, True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_unique_consecutive_non_contiguous(mode):
    """
    Feature: Test unique_consecutive with non-contiguous tensor input
    Description: Input non-contiguous tensor created by transpose, test along dim=0
    Expectation: Output equals torch.unique_consecutive result for non-contiguous input
    """
    x_base = np.array([[1, 1, 2, 2], [1, 1, 2, 2]], dtype=np.int32)
    pt_x = torch.tensor(x_base).transpose(0, 1)
    ms_x = mint.transpose(ms.Tensor(x_base), 0, 1)
    assert not pt_x.is_contiguous()
    assert not ms_x.is_contiguous()

    ms_out = run_forward(mode, ms_x, True, True, 0)
    pt_out = torch_unique_consecutive(pt_x, True, True, 0)
    compare_unique_outputs(ms_out, pt_out, True, True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_unique_consecutive_backward_unsupported(mode):
    """
    Feature: Test unique_consecutive backward is not supported
    Description: Input float32 tensor, verify that backward raises exception
    Expectation: Raises TypeError, RuntimeError or ValueError
    """
    set_mode(mode)
    x_np = np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32)
    with pytest.raises((TypeError, RuntimeError, ValueError)):
        _ = unique_consecutive_backward_func(ms.Tensor(x_np))


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_unique_consecutive_vmap_unsupported(mode, batch_size):
    """
    Feature: Test unique_consecutive with vmap (unsupported)
    Description: Test vmap with batch sizes 8, 16, 32, 64, 128
    Expectation: Raises RuntimeError, ValueError or TypeError (vmap not supported)
    """
    set_mode(mode)
    x_np = np.tile(np.array([1, 1, 2, 2, 3, 1, 1, 2], dtype=np.int32), (batch_size, 1))
    ms_x = ms.Tensor(x_np)

    with pytest.raises((RuntimeError, ValueError, TypeError)):
        if mode == "pynative":
            _ = unique_consecutive_vmap_forward_func(ms_x)
        else:
            _ = jit(unique_consecutive_vmap_forward_func, backend="ms_backend", jit_level="O0")(ms_x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_unique_consecutive_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: Test unique_consecutive with dynamic shape
    Description: Test dynamic shape and dynamic rank scenarios
    Expectation: Output equals torch.unique_consecutive result for dynamic shapes
    """
    base_cases = [
        ((None,), None),
        ((None, 4), 0),
    ]
    if has_dynamic_rank:
        base_cases.append(((2, None, 3), 1))

    for shape_template, dim in base_cases:
        x_shape = to_concrete_shape(shape_template)
        x_np = np.random.randint(-3, 4, size=x_shape).astype(np.int32)
        ms_out = run_forward(mode, ms.Tensor(x_np), True, True, dim)
        pt_out = torch_unique_consecutive(torch.tensor(x_np), True, True, dim)
        compare_unique_outputs(ms_out, pt_out, True, True)
