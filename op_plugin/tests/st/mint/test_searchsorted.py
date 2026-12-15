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
"""searchsorted op test case."""

import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import jit, mint, ops, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


RTOL = 0
ATOL = 0


def set_mode(mode):
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def searchsorted_forward_func(sorted_sequence, values, out_int32=False, right=False):
    return mint.searchsorted(sorted_sequence, values, out_int32=out_int32, right=right)


def searchsorted_backward_input_func(sorted_sequence, values):
    def grad_target(x, y):
        return mint.searchsorted(x, y).astype(ms.float32)

    return ops.grad(grad_target, (0, 1))(sorted_sequence, values)


def searchsorted_backward_sorted_func(sorted_sequence, values):
    return searchsorted_backward_input_func(sorted_sequence, values)[0]


def searchsorted_backward_values_func(sorted_sequence, values):
    return searchsorted_backward_input_func(sorted_sequence, values)[1]


def searchsorted_side_left_func(sorted_sequence, values):
    return mint.searchsorted(sorted_sequence, values, out_int32=False, right=False, side="left", sorter=None)


def searchsorted_side_right_func(sorted_sequence, values):
    return mint.searchsorted(sorted_sequence, values, out_int32=False, right=False, side="right", sorter=None)


def searchsorted_side_conflict_func(sorted_sequence, values):
    return mint.searchsorted(sorted_sequence, values, out_int32=False, right=True, side="left", sorter=None)


KBK_SEARCHSORTED_FORWARD = jit(searchsorted_forward_func, backend="ms_backend", jit_level="O0")
KBK_SEARCHSORTED_BACKWARD = jit(searchsorted_backward_input_func, backend="ms_backend", jit_level="O0")
KBK_SEARCHSORTED_SIDE_LEFT = jit(searchsorted_side_left_func, backend="ms_backend", jit_level="O0")
KBK_SEARCHSORTED_SIDE_RIGHT = jit(searchsorted_side_right_func, backend="ms_backend", jit_level="O0")
KBK_SEARCHSORTED_SIDE_CONFLICT = jit(searchsorted_side_conflict_func, backend="ms_backend", jit_level="O0")


def searchsorted_forward(mode, sorted_sequence, values, out_int32=False, right=False):
    if mode == "pynative":
        return searchsorted_forward_func(sorted_sequence, values, out_int32, right)
    return KBK_SEARCHSORTED_FORWARD(sorted_sequence, values, out_int32, right)


def searchsorted_backward(mode, sorted_sequence, values):
    if mode == "pynative":
        return searchsorted_backward_input_func(sorted_sequence, values)
    return KBK_SEARCHSORTED_BACKWARD(sorted_sequence, values)


def assert_zero_grad(mode, sorted_sequence, values):
    """Assert searchsorted gradients wrt both inputs are zeros."""
    ms_grad_sorted, ms_grad_values = searchsorted_backward(mode, ms.Tensor(sorted_sequence), ms.Tensor(values))
    allclose_nparray(np.zeros_like(sorted_sequence), ms_grad_sorted.asnumpy(), rtol=RTOL, atol=ATOL, equal_nan=True)
    allclose_nparray(np.zeros_like(values), ms_grad_values.asnumpy(), rtol=RTOL, atol=ATOL, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("out_int32,right", [(False, False), (False, True)])
def test_searchsorted_forward(mode, out_int32, right):
    """
    Feature: searchsorted forward on CPU.
    Description: Verify forward output and zero gradients for out_int32/right combinations in pynative and KBK.
    Expectation: Output matches torch and gradients of both inputs are zeros.
    """
    set_mode(mode)
    sorted_sequence = np.array([[1.0, 2.0, 2.0, 5.0], [0.5, 1.5, 3.5, 4.5]], dtype=np.float32)
    values = np.array([[2.0, 3.0, 4.0, 5.0], [0.0, 1.5, 4.0, 6.0]], dtype=np.float32)

    ms_out = searchsorted_forward(mode, ms.Tensor(sorted_sequence), ms.Tensor(values), out_int32=out_int32, right=right)
    torch_out = torch.searchsorted(
        torch.tensor(sorted_sequence), torch.tensor(values), out_int32=out_int32, right=right
    )
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=RTOL, atol=ATOL, equal_nan=True)
    assert_zero_grad(mode, sorted_sequence.astype(np.float32), values.astype(np.float32))


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("side,right,torch_right", [("left", False, False), ("right", False, True)])
def test_searchsorted_side_alias(mode, side, right, torch_right):
    """
    Feature: searchsorted side alias semantics.
    Description: Verify side="left"/"right" matches the expected torch right flag in pynative and KBK.
    Expectation: Output matches torch.
    """
    set_mode(mode)
    sorted_sequence = np.array([[1.0, 2.0, 2.0, 5.0], [0.5, 1.5, 3.5, 4.5]], dtype=np.float32)
    values = np.array([[2.0, 3.0, 4.0, 5.0], [0.0, 1.5, 4.0, 6.0]], dtype=np.float32)
    ms_sorted = ms.Tensor(sorted_sequence)
    ms_values = ms.Tensor(values)
    if mode == "pynative":
        ms_out = mint.searchsorted(
            ms_sorted, ms_values, out_int32=False, right=right, side=side, sorter=None
        )
    else:
        side_func = KBK_SEARCHSORTED_SIDE_LEFT if side == "left" else KBK_SEARCHSORTED_SIDE_RIGHT
        ms_out = side_func(ms_sorted, ms_values)
    torch_out = torch.searchsorted(
        torch.tensor(sorted_sequence), torch.tensor(values), out_int32=False, right=torch_right
    )
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=RTOL, atol=ATOL, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("side,right", [("left", False), ("right", False)])
def test_searchsorted_side_alias_backward_zero(mode, side, right):
    """
    Feature: searchsorted side alias backward behavior.
    Description: Verify zero-gradient semantics for side alias cases in pynative and KBK.
    Expectation: Gradients of both inputs are zeros.
    """
    set_mode(mode)
    sorted_sequence = np.array([[1.0, 2.0, 2.0, 5.0], [0.5, 1.5, 3.5, 4.5]], dtype=np.float32)
    values = np.array([[2.0, 3.0, 4.0, 5.0], [0.0, 1.5, 4.0, 6.0]], dtype=np.float32)

    def grad_target(x, y):
        return mint.searchsorted(x, y, out_int32=False, right=right, side=side, sorter=None).astype(ms.float32)

    if mode == "pynative":
        ms_grad_sorted, ms_grad_values = ops.grad(grad_target, (0, 1))(ms.Tensor(sorted_sequence), ms.Tensor(values))
    else:
        ms_grad_sorted, ms_grad_values = jit(ops.grad(grad_target, (0, 1)), backend="ms_backend", jit_level="O0")(
            ms.Tensor(sorted_sequence), ms.Tensor(values)
        )

    allclose_nparray(np.zeros_like(sorted_sequence), ms_grad_sorted.asnumpy(), rtol=RTOL, atol=ATOL, equal_nan=True)
    allclose_nparray(np.zeros_like(values), ms_grad_values.asnumpy(), rtol=RTOL, atol=ATOL, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_searchsorted_side_conflict(mode):
    """
    Feature: searchsorted input constraint check.
    Description: Verify side and right conflict raises an exception in pynative and KBK.
    Expectation: ValueError is raised.
    """
    set_mode(mode)
    sorted_sequence = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    values = np.array([2.5], dtype=np.float32)

    with pytest.raises(ValueError):
        if mode == "pynative":
            _ = mint.searchsorted(
                ms.Tensor(sorted_sequence),
                ms.Tensor(values),
                out_int32=False,
                right=True,
                side="left",
                sorter=None,
            )
        else:
            _ = KBK_SEARCHSORTED_SIDE_CONFLICT(ms.Tensor(sorted_sequence), ms.Tensor(values))


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32, np.int32])
@pytest.mark.parametrize(
    "shape",
    [
        (6,),
        (2, 5),
        (3, 4),
        (2, 3, 4),
        (1, 2, 3, 4),
        (1, 2, 1, 3, 4),
        (1, 1, 2, 1, 3, 4),
        (1, 2, 1, 2, 1, 3, 4),
        (1, 1, 1, 2, 1, 1, 3, 4),
    ],
)
def test_searchsorted_dtype_shape(mode, dtype, shape):
    """
    Feature: searchsorted dtype and shape coverage.
    Description: Verify 1D-8D float32/int32 inputs in pynative and KBK with zero-gradient semantics.
    Expectation: Output matches torch and gradients of both inputs are zeros.
    """
    set_mode(mode)
    if np.issubdtype(dtype, np.integer):
        sorted_sequence = np.sort(np.random.randint(-5, 10, shape).astype(dtype), axis=-1)
        values = np.random.randint(-5, 10, shape).astype(dtype)
        torch_dtype = torch.int32
    else:
        sorted_sequence = np.sort(np.random.uniform(-5.0, 10.0, shape).astype(dtype), axis=-1)
        values = np.random.uniform(-5.0, 10.0, shape).astype(dtype)
        torch_dtype = torch.float32

    ms_out = searchsorted_forward(mode, ms.Tensor(sorted_sequence), ms.Tensor(values), out_int32=False, right=False)
    torch_out = torch.searchsorted(torch.tensor(sorted_sequence, dtype=torch_dtype),
                                   torch.tensor(values, dtype=torch_dtype), out_int32=False, right=False)
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=RTOL, atol=ATOL, equal_nan=True)
    if np.issubdtype(dtype, np.integer):
        assert_zero_grad(mode, sorted_sequence.astype(np.float32), values.astype(np.float32))
    else:
        assert_zero_grad(mode, sorted_sequence, values)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_searchsorted_scalar_values(mode):
    """
    Feature: searchsorted scalar values input.
    Description: Verify scalar values input in pynative and KBK with zero-gradient semantics.
    Expectation: Output matches torch and gradients of both inputs are zeros.
    """
    set_mode(mode)
    sorted_sequence = np.array([1.0, 2.0, 2.0, 5.0], dtype=np.float32)
    value = np.array(2.5, dtype=np.float32)

    ms_out = searchsorted_forward(mode, ms.Tensor(sorted_sequence), ms.Tensor(value), out_int32=False, right=False)
    torch_out = torch.searchsorted(torch.tensor(sorted_sequence), torch.tensor(value), out_int32=False, right=False)
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=RTOL, atol=ATOL, equal_nan=True)
    assert_zero_grad(mode, sorted_sequence, np.array(value, dtype=np.float32))


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_searchsorted_backward_zero(mode):
    """
    Feature: searchsorted backward behavior.
    Description: Verify gradients with respect to both inputs are zeros in pynative and KBK.
    Expectation: Gradients of both inputs are zeros.
    """
    set_mode(mode)
    sorted_sequence = np.array([[1.0, 2.0, 3.0], [0.5, 1.5, 4.0]], dtype=np.float32)
    values = np.array([[2.5, 1.0], [2.0, 4.5]], dtype=np.float32)

    assert_zero_grad(mode, sorted_sequence, values)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_searchsorted_empty_non_contiguous_dynamic(mode):
    """
    Feature: searchsorted special input coverage.
    Description: Verify empty tensors, inf/nan, non-contiguous inputs and multiple dynamic-style shapes.
    Expectation: Output matches torch and gradients of both inputs are zeros.
    """
    set_mode(mode)

    empty_sorted = np.empty((2, 0), dtype=np.float32)
    values = np.array([[1.0, 2.0], [-1.0, 3.0]], dtype=np.float32)
    ms_out = searchsorted_forward(mode, ms.Tensor(empty_sorted), ms.Tensor(values), out_int32=False, right=False)
    torch_out = torch.searchsorted(torch.tensor(empty_sorted), torch.tensor(values), out_int32=False, right=False)
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=RTOL, atol=ATOL, equal_nan=True)
    assert ms_out.dtype == ms.int64
    assert_zero_grad(mode, empty_sorted, values)

    special_sorted = np.array([[-np.inf, -1.0, 0.0, np.inf], [-5.0, np.nan, np.inf, np.inf]], dtype=np.float32)
    special_values = np.array([[-np.inf, -0.5, np.nan, np.inf], [-6.0, -5.0, 3.0, np.inf]], dtype=np.float32)
    ms_out = searchsorted_forward(
        mode, ms.Tensor(special_sorted), ms.Tensor(special_values), out_int32=False, right=True
    )
    torch_out = torch.searchsorted(
        torch.tensor(special_sorted), torch.tensor(special_values), out_int32=False, right=True
    )
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=RTOL, atol=ATOL, equal_nan=True)
    assert_zero_grad(mode, special_sorted, special_values)

    sorted_base = np.sort(np.random.uniform(-2.0, 8.0, (5, 3)).astype(np.float32), axis=0)
    values_base = np.random.uniform(-2.0, 8.0, (5, 3)).astype(np.float32)
    ms_non_contig_sorted = mint.transpose(ms.Tensor(sorted_base), 0, 1)
    ms_non_contig_values = mint.transpose(ms.Tensor(values_base), 0, 1)
    torch_non_contig_sorted = torch.tensor(sorted_base).transpose(0, 1)
    torch_non_contig_values = torch.tensor(values_base).transpose(0, 1)
    ms_out = searchsorted_forward(
        mode, ms_non_contig_sorted, ms_non_contig_values, out_int32=False, right=True
    )
    torch_out = torch.searchsorted(torch_non_contig_sorted, torch_non_contig_values, out_int32=False, right=True)
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=RTOL, atol=ATOL, equal_nan=True)
    assert_zero_grad(mode, ms_non_contig_sorted.asnumpy(), ms_non_contig_values.asnumpy())

    for shape in [(7,), (2, 6), (3, 2, 5)]:
        sorted_sequence = np.sort(np.random.uniform(-3.0, 3.0, shape).astype(np.float32), axis=-1)
        values = np.random.uniform(-3.0, 3.0, shape).astype(np.float32)
        ms_out = searchsorted_forward(mode, ms.Tensor(sorted_sequence), ms.Tensor(values), out_int32=False, right=False)
        torch_out = torch.searchsorted(
            torch.tensor(sorted_sequence), torch.tensor(values), out_int32=False, right=False
        )
        allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=RTOL, atol=ATOL, equal_nan=True)
        assert_zero_grad(mode, sorted_sequence, values)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_searchsorted_dynamic_shape_rank(mode):
    """
    Feature: searchsorted dynamic shape and rank.
    Description: Verify dynamic shape and dynamic rank execution in pynative and KBK with zero gradients.
    Expectation: Output matches torch and gradients of both inputs are zeros.
    """
    set_mode(mode)

    class SearchSortedNet(ms.nn.Cell):
        def construct(self, sorted_sequence, values):
            return mint.searchsorted(sorted_sequence, values, out_int32=False, right=False)

    net = SearchSortedNet()

    dyn_shape_sorted = ms.Tensor(shape=[None, None], dtype=ms.float32)
    dyn_shape_values = ms.Tensor(shape=[None, None], dtype=ms.float32)
    net.set_inputs(dyn_shape_sorted, dyn_shape_values)
    for shape in [(2, 4), (3, 5)]:
        sorted_sequence = np.sort(np.random.uniform(-2.0, 5.0, shape).astype(np.float32), axis=-1)
        values = np.random.uniform(-2.0, 5.0, shape).astype(np.float32)
        output = net(ms.Tensor(sorted_sequence), ms.Tensor(values))
        expect = torch.searchsorted(
            torch.tensor(sorted_sequence), torch.tensor(values), out_int32=False, right=False
        )
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=RTOL, atol=ATOL, equal_nan=True)
        assert_zero_grad(mode, sorted_sequence, values)

    dyn_rank_sorted = ms.Tensor(shape=None, dtype=ms.float32)
    dyn_rank_values = ms.Tensor(shape=None, dtype=ms.float32)
    net.set_inputs(dyn_rank_sorted, dyn_rank_values)
    for shape in [(6,), (2, 3, 4)]:
        sorted_sequence = np.sort(np.random.uniform(-2.0, 5.0, shape).astype(np.float32), axis=-1)
        values = np.random.uniform(-2.0, 5.0, shape).astype(np.float32)
        output = net(ms.Tensor(sorted_sequence), ms.Tensor(values))
        expect = torch.searchsorted(torch.tensor(sorted_sequence), torch.tensor(values), out_int32=False, right=False)
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=RTOL, atol=ATOL, equal_nan=True)
        assert_zero_grad(mode, sorted_sequence, values)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_searchsorted_vmap(mode, batch_size):
    """
    Feature: searchsorted vmap support.
    Description: Verify vmap forward and zero-gradient semantics for batch sizes 8, 16, 32, 64 and 128.
    Expectation: Output matches torch and gradients of both inputs are zeros.
    """
    set_mode(mode)
    sorted_sequence = np.sort(np.random.uniform(-5.0, 5.0, (batch_size, 3, 4)).astype(np.float32), axis=-1)
    values = np.random.uniform(-5.0, 5.0, (batch_size, 3, 4)).astype(np.float32)
    ms_sorted = ms.Tensor(sorted_sequence)
    ms_values = ms.Tensor(values)

    def single_forward(s, v):
        return mint.searchsorted(s, v, out_int32=False, right=False)

    vmap_forward = vmap(single_forward, in_axes=(0, 0), out_axes=0)
    if mode == "KBK":
        vmap_forward = jit(vmap_forward, backend="ms_backend", jit_level="O0")

    ms_out = vmap_forward(ms_sorted, ms_values)
    torch_out = torch.searchsorted(
        torch.tensor(sorted_sequence), torch.tensor(values), out_int32=False, right=False
    )
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=RTOL, atol=ATOL, equal_nan=True)

    vmap_backward = vmap(searchsorted_backward_sorted_func, in_axes=(0, 0), out_axes=0)
    vmap_backward_values = vmap(searchsorted_backward_values_func, in_axes=(0, 0), out_axes=0)
    if mode == "KBK":
        vmap_backward = jit(vmap_backward, backend="ms_backend", jit_level="O0")
        vmap_backward_values = jit(vmap_backward_values, backend="ms_backend", jit_level="O0")

    ms_grad_sorted = vmap_backward(ms_sorted, ms_values)
    ms_grad_values = vmap_backward_values(ms_sorted, ms_values)
    allclose_nparray(np.zeros_like(sorted_sequence), ms_grad_sorted.asnumpy(), rtol=RTOL, atol=ATOL, equal_nan=True)
    allclose_nparray(np.zeros_like(values), ms_grad_values.asnumpy(), rtol=RTOL, atol=ATOL, equal_nan=True)
