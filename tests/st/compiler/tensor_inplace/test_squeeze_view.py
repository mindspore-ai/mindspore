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
# ==============================================================================
"""Regression tests for Squeeze aliases in O0 graphs."""

import numpy as np
import pytest

import mindspore as ms
from mindspore import mint, ops
from tests.mark_utils import arg_mark


def tensor_squeeze(input_x, axis):
    """Exercise the Tensor method overload."""
    return input_x.squeeze(axis)


@pytest.fixture(autouse=True)
def pynative_context():
    """Restore the execution mode after each JIT and PyNative test."""
    previous_mode = ms.get_context("mode")
    ms.set_context(mode=ms.PYNATIVE_MODE)
    yield
    ms.set_context(mode=previous_mode)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize("squeeze_fn", [mint.squeeze, ops.squeeze, tensor_squeeze], ids=["mint", "ops", "tensor"])
@pytest.mark.parametrize("intermediate", [False, True])
def test_squeeze_graph_alias(squeeze_fn, intermediate):
    """
    Feature: Squeeze preserves graph input and intermediate aliases.
    Description: Read the base around a view mutation and mutate both returned aliases.
    Expectation: Reads observe program order and all aliases share subsequent writes.
    """
    @ms.jit(jit_level="O0", backend="ms_backend")
    def forward(input_x):
        base = input_x + 0 if intermediate else input_x
        view = squeeze_fn(base, 1)
        before = base * 2
        view.mul_(3)
        after = base * 2
        return base, view, before, after

    input_data = np.arange(1, 7, dtype=np.float32).reshape(2, 1, 3)
    input_x = ms.Tensor(input_data.copy())
    base, view, before, after = forward(input_x)
    np.testing.assert_array_equal(before.asnumpy(), input_data * 2)
    np.testing.assert_array_equal(after.asnumpy(), input_data * 6)
    np.testing.assert_array_equal(base.asnumpy(), input_data * 3)
    np.testing.assert_array_equal(view.asnumpy(), (input_data * 3).squeeze(1))

    view.mul_(2)
    np.testing.assert_array_equal(base.asnumpy(), input_data * 6)
    base.add_(1)
    np.testing.assert_array_equal(view.asnumpy(), (input_data * 6 + 1).squeeze(1))
    np.testing.assert_array_equal(input_x.asnumpy(), input_data if intermediate else input_data * 6 + 1)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize("input_shape, axis, output_shape", [
    ((2, 1, 3), 1, (2, 3)),
    ((2, 1, 3), -2, (2, 3)),
    ((1, 2, 1, 3), (0, 2), (2, 3)),
    ((1, 2, 1, 3), (), (2, 3)),
    ((2, 3), 1, (2, 3)),
    ((), 0, ()),
])
def test_squeeze_returned_alias(input_shape, axis, output_shape):
    """
    Feature: Squeeze returns aliases without requiring an in-graph mutation.
    Description: Squeeze positive, negative, multiple and no-op axes, including a scalar.
    Expectation: Shapes are correct and writes propagate in both directions after return.
    """
    @ms.jit(jit_level="O0", backend="ms_backend")
    def forward(input_x):
        return input_x, mint.squeeze(input_x, axis)

    input_data = np.full(input_shape, 2, dtype=np.float32)
    input_x = ms.Tensor(input_data.copy())
    base, view = forward(input_x)
    assert view.shape == output_shape
    np.testing.assert_array_equal(view.asnumpy(), input_data.reshape(output_shape))
    view.mul_(3)
    np.testing.assert_array_equal(base.asnumpy(), input_data * 3)
    np.testing.assert_array_equal(input_x.asnumpy(), input_data * 3)
    input_x.add_(1)
    np.testing.assert_array_equal(view.asnumpy(), (input_data * 3 + 1).reshape(output_shape))


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize("transpose", [False, True])
def test_squeeze_view_storage_layout(transpose):
    """
    Feature: Squeeze preserves storage offsets and non-contiguous strides.
    Description: Squeeze an offset slice, optionally transposed, and mutate the result.
    Expectation: Only the corresponding elements of the original tensor change.
    """
    @ms.jit(jit_level="O0", backend="ms_backend")
    def forward(input_x):
        source = mint.narrow(input_x, 0, 1, 2)
        if transpose:
            source = mint.transpose(source, 0, 2)
        view = mint.squeeze(source, 1)
        view.mul_(3)
        return input_x, view

    input_data = np.arange(1, 13, dtype=np.float32).reshape(3, 1, 4)
    input_x = ms.Tensor(input_data.copy())
    base, view = forward(input_x)
    expected = input_data.copy()
    expected[1:] *= 3
    expected_view = expected[1:].squeeze(1)
    if transpose:
        expected_view = expected_view.T
    np.testing.assert_array_equal(base.asnumpy(), expected)
    np.testing.assert_array_equal(input_x.asnumpy(), expected)
    np.testing.assert_array_equal(view.asnumpy(), expected_view)
    view.mul_(2)
    expected[1:] *= 2
    np.testing.assert_array_equal(base.asnumpy(), expected)
    np.testing.assert_array_equal(input_x.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=4.0)
def test_squeeze_dynamic_shape_alias():
    """
    Feature: Squeeze preserves aliases across dynamic-shape invocations.
    Description: Change input sizes and retain outputs while making subsequent calls.
    Expectation: Every view aliases its own input and previous results stay valid.
    """
    @ms.jit(jit_level="O0", backend="ms_backend", dynamic=1)
    def forward(input_x):
        view = mint.squeeze(input_x, 1)
        view.mul_(3)
        return input_x, view

    saved_views = []
    for rows in (2, 4, 3):
        input_data = np.arange(1, rows * 3 + 1, dtype=np.float32).reshape(rows, 1, 3)
        input_x = ms.Tensor(input_data.copy())
        base, view = forward(input_x)
        assert view.shape == (rows, 3)
        np.testing.assert_array_equal(base.asnumpy(), input_data * 3)
        view.add_(1)
        np.testing.assert_array_equal(input_x.asnumpy(), input_data * 3 + 1)
        expected = (input_data * 3 + 1).squeeze(1)
        np.testing.assert_array_equal(view.asnumpy(), expected)
        saved_views.append((view, expected))

    for view, expected in saved_views:
        np.testing.assert_array_equal(view.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=4.0)
def test_squeeze_inplace_gradient():
    """
    Feature: Squeeze aliases participate in graph-mode differentiation.
    Description: Differentiate both an intermediate and its mutated squeeze view.
    Expectation: Both output paths include the in-place multiplier in the input gradient.
    """
    @ms.jit(jit_level="O0", backend="ms_backend")
    def forward(input_x):
        base = input_x * 2
        view = mint.squeeze(base, 1)
        view.mul_(3)
        return base.sum() + view.sum()

    input_data = np.arange(1, 7, dtype=np.float32).reshape(2, 1, 3)
    gradient = ms.grad(forward)(ms.Tensor(input_data))
    np.testing.assert_array_equal(gradient.asnumpy(), np.full_like(input_data, 12))
