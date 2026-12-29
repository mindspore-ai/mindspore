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
"""Ascend AICPU CumulativeLogsumexp system tests."""
import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, nn
from mindspore.ops import operations as P
from tests.mark_utils import arg_mark


def _ref_logaddexp(a, b):
    if np.isnan(a) or np.isnan(b):
        return np.nan
    if a == b:
        return a if np.isinf(a) else a + np.log(2.0)
    max_val = a if a > b else b
    min_val = b if a > b else a
    if np.isinf(max_val) or np.isinf(min_val):
        return max_val
    return max_val + np.log1p(np.exp(min_val - max_val))


def _ref_cumulative_logsumexp(x_np, axis, exclusive=False, reverse=False):
    dtype = x_np.dtype
    rank = x_np.ndim
    ax = axis + rank if axis < 0 else axis
    x64 = x_np.astype(np.float64)
    if reverse:
        x64 = np.flip(x64, axis=ax)
    x_moved = np.ascontiguousarray(np.moveaxis(x64, ax, -1))
    out = np.empty(x_moved.shape, dtype=np.float64)
    depth = x_moved.shape[-1]
    excl_map = {
        np.float16: -65504.0,
        np.float32: -3.4028234663852886e+38,
        np.float64: -1.7976931348623157e+308,
    }
    excl_val = np.float64(excl_map[dtype.type])
    flat_in = x_moved.reshape(-1, depth)
    flat_out = out.reshape(-1, depth)
    for row in range(flat_in.shape[0]):
        if depth == 0:
            continue
        if exclusive:
            flat_out[row, 0] = excl_val
            acc = flat_in[row, 0]
            for d in range(1, depth):
                flat_out[row, d] = acc
                if d + 1 < depth:
                    acc = _ref_logaddexp(acc, flat_in[row, d])
        else:
            acc = flat_in[row, 0]
            flat_out[row, 0] = acc
            for d in range(1, depth):
                acc = _ref_logaddexp(acc, flat_in[row, d])
                flat_out[row, d] = acc
    out = np.moveaxis(out, -1, ax)
    if reverse:
        out = np.flip(out, axis=ax)
    return out.astype(dtype)


def _assert_equal_with_specials(actual, expect, dtype):
    tol = {np.float16: 1e-2, np.float32: 1e-5, np.float64: 1e-12}[dtype]
    assert actual.shape == expect.shape
    assert actual.dtype == expect.dtype
    assert np.array_equal(np.isnan(actual), np.isnan(expect))
    assert np.array_equal(np.isposinf(actual), np.isposinf(expect))
    assert np.array_equal(np.isneginf(actual), np.isneginf(expect))
    finite_mask = np.isfinite(expect)
    if np.any(finite_mask):
        assert np.allclose(actual[finite_mask], expect[finite_mask], rtol=tol, atol=tol)


class CumulativeLogsumexpNet(nn.Cell):
    def __init__(self, exclusive=False, reverse=False):
        super().__init__()
        self.op = P.CumulativeLogsumexp(exclusive=exclusive, reverse=reverse)

    def construct(self, x, axis):
        return self.op(x, axis)


def _run_non_finite_cases(dtype):
    vectors = [
        [-np.inf, -np.inf, 1.0, 2.0],
        [-np.inf, -np.inf, -np.inf],
        [np.inf, np.inf, 1.0, 2.0],
        [-np.inf, 1.0, np.inf, -np.inf, 2.0],
        [np.nan, 1.0, 2.0],
        [1.0, np.nan, 2.0, -np.inf],
        [np.inf, np.nan, 1.0],
    ]
    axis = Tensor(np.array(0, dtype=np.int32))
    for vec in vectors:
        x_np = np.array(vec, dtype=dtype)
        for exclusive in (False, True):
            for reverse in (False, True):
                net = CumulativeLogsumexpNet(exclusive=exclusive, reverse=reverse)
                out = net(Tensor(x_np), axis).asnumpy()
                expect = _ref_cumulative_logsumexp(x_np, 0, exclusive=exclusive, reverse=reverse)
                _assert_equal_with_specials(out, expect, dtype)


def _run_multi_axis_cases(dtype, use_int16):
    rng = np.random.default_rng(1026)
    x_np = rng.uniform(-4.0, 4.0, size=(3, 4, 5)).astype(dtype)
    for axis_val in (0, 1, 2, -1, -2):
        axis_dtype = np.int16 if (use_int16 and axis_val in (0, -1)) else np.int32
        axis_tensor = Tensor(np.array(axis_val, dtype=axis_dtype))
        for exclusive in (False, True):
            for reverse in (False, True):
                net = CumulativeLogsumexpNet(exclusive=exclusive, reverse=reverse)
                out = net(Tensor(x_np), axis_tensor).asnumpy()
                expect = _ref_cumulative_logsumexp(x_np, axis_val, exclusive=exclusive, reverse=reverse)
                _assert_equal_with_specials(out, expect, dtype)

    x_depth1 = rng.uniform(-4.0, 4.0, size=(3, 1, 5)).astype(dtype)
    axis_tensor = Tensor(np.array(1, dtype=np.int32))
    for exclusive in (False, True):
        for reverse in (False, True):
            net = CumulativeLogsumexpNet(exclusive=exclusive, reverse=reverse)
            out = net(Tensor(x_depth1), axis_tensor).asnumpy()
            expect = _ref_cumulative_logsumexp(x_depth1, 1, exclusive=exclusive, reverse=reverse)
            _assert_equal_with_specials(out, expect, dtype)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1024.00)
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_cumulative_logsumexp_non_finite_graph(dtype):
    """
    Feature: Ascend AICPU CumulativeLogsumexp non-finite stability in graph mode.
    Description: Verify consecutive -inf, +inf, mixed inf, and NaN propagation across exclusive/reverse flags.
    Expectation: Outputs match numerically stable LogSumExp reference without NaN corruption.
    """
    ms.set_context(mode=ms.GRAPH_MODE, device_target="Ascend")
    _run_non_finite_cases(dtype)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1024.00)
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_cumulative_logsumexp_non_finite_pynative(dtype):
    """
    Feature: Ascend AICPU CumulativeLogsumexp non-finite stability in pynative mode.
    Description: Verify consecutive -inf, +inf, mixed inf, and NaN propagation across exclusive/reverse flags.
    Expectation: Outputs match numerically stable LogSumExp reference without NaN corruption.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
    _run_non_finite_cases(dtype)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1024.00)
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_cumulative_logsumexp_multi_axis_and_flags_graph(dtype):
    """
    Feature: Ascend AICPU CumulativeLogsumexp multi-axis and attribute combinations in graph mode.
    Description: Test positive/negative axes, int16/int32 axis dtype, depth==1, exclusive and reverse combinations.
    Expectation: Outputs match reference across all axes and preserve exclusive finite min semantics.
    """
    ms.set_context(mode=ms.GRAPH_MODE, device_target="Ascend")
    _run_multi_axis_cases(dtype, use_int16=True)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1024.00)
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_cumulative_logsumexp_multi_axis_and_flags_pynative(dtype):
    """
    Feature: Ascend AICPU CumulativeLogsumexp multi-axis and attribute combinations in pynative mode.
    Description: Test positive/negative axes, depth==1, exclusive and reverse combinations.
    Expectation: Outputs match reference across all axes and preserve exclusive finite min semantics.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
    _run_multi_axis_cases(dtype, use_int16=False)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1024.00)
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("axis_val", [0, 1, 2])
def test_cumulative_logsumexp_parallel_sharding(dtype, axis_val):
    """
    Feature: Ascend AICPU CumulativeLogsumexp ParallelFor multi-threaded sharding.
    Description: Run tensors above ParallelFor byte thresholds across all axes and verify race-free accuracy.
    Expectation: Outputs are deterministic and match reference across all slices.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
    rng = np.random.default_rng(2026 + axis_val)
    x_np = rng.uniform(-3.0, 3.0, size=(64, 16, 64)).astype(dtype)
    x_np[0, :3, 0] = -np.inf
    x_np[1, :2, 1] = np.inf
    x_np[2, 1, 2] = np.nan
    axis_tensor = Tensor(np.array(axis_val, dtype=np.int32))
    for exclusive, reverse in ((False, False), (True, True)):
        net = CumulativeLogsumexpNet(exclusive=exclusive, reverse=reverse)
        out1 = net(Tensor(x_np), axis_tensor).asnumpy()
        out2 = net(Tensor(x_np), axis_tensor).asnumpy()
        expect = _ref_cumulative_logsumexp(x_np, axis_val, exclusive=exclusive, reverse=reverse)
        _assert_equal_with_specials(out1, expect, dtype)
        assert np.array_equal(out1, out2, equal_nan=True)
