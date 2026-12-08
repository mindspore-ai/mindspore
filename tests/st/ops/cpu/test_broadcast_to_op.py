# Copyright 2021 Huawei Technologies Co., Ltd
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
"""Tests for static and dynamic BroadcastTo kernels."""

from tests.mark_utils import arg_mark

import numpy as np
import pytest

import mindspore as ms
import mindspore.context as context
from mindspore.ops import operations as P
from mindspore.ops.operations import _inner_ops as inner
from mindspore import Tensor
from mindspore.nn import Cell
from mindspore.graph.api import _pynative_executor


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
def test_broadcast():
    context.set_context(mode=context.GRAPH_MODE, device_target='CPU')

    shape = (4, 5, 2, 3, 4, 5, 6)
    x_np = np.random.rand(2, 3, 1, 5, 1).astype(np.float32)
    output = P.BroadcastTo(shape)(Tensor(x_np))
    expect = np.broadcast_to(x_np, shape)
    assert np.allclose(output.asnumpy(), expect)

    shape = (3, 5, 7, 4, 5, 6)
    x_np = np.arange(20).reshape((4, 5, 1)).astype(np.int32)
    output = P.BroadcastTo(shape)(Tensor(x_np))
    expect = np.broadcast_to(x_np, shape)
    assert np.allclose(output.asnumpy(), expect)

    shape = (8, 5, 7, 4, 5, 6)
    x_np = np.arange(24).reshape((1, 4, 1, 6)).astype(np.bool_)
    output = P.BroadcastTo(shape)(Tensor(x_np))
    expect = np.broadcast_to(x_np, shape)
    assert np.allclose(output.asnumpy(), expect)

    shape = (3, 4, 5, 2, 3, 4, 5, 7)
    x_np = np.random.rand(2, 3, 1, 5, 1).astype(np.float16)
    output = P.BroadcastTo(shape)(Tensor(x_np))
    expect = np.broadcast_to(x_np, shape)
    assert np.allclose(output.asnumpy(), expect)

    shape = (3, 4, 5, 6)
    x_np = np.random.rand(3, 1, 5, 1).astype(np.float32)
    output = P.BroadcastTo(shape)(Tensor(x_np))
    expect = np.broadcast_to(x_np, shape)
    assert np.allclose(output.asnumpy(), expect)

    x1_np = np.random.rand(3, 1, 5, 1).astype(np.float16)
    output = P.BroadcastTo(shape)(Tensor(x1_np))
    expect = np.broadcast_to(x1_np, shape)
    assert np.allclose(output.asnumpy(), expect)

    shape = (2, 3, 4, 5)
    x1_np = np.random.rand(4, 5).astype(np.float32)
    output = P.BroadcastTo(shape)(Tensor(x1_np))
    expect = np.broadcast_to(x1_np, shape)
    assert np.allclose(output.asnumpy(), expect)

    shape = (4, 5)
    x1_np = np.ones((1,)).astype(np.bool_)
    output = P.BroadcastTo(shape)(Tensor(x1_np))
    expect = np.broadcast_to(x1_np, shape)
    assert np.allclose(output.asnumpy(), expect)


def broadcast_to_dtype(dtype):
    """
    Basic function to test data type of BroadcastTo.
    """
    shape = (2, 3, 4, 5)
    x1_np = np.random.rand(4, 5).astype(dtype)
    output = P.BroadcastTo(shape)(Tensor(x1_np))
    expect = np.broadcast_to(x1_np, shape)
    assert np.allclose(output.asnumpy(), expect)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level1', card_mark='onecard')
def test_broadcast_to_dtype():
    """
    Feature: Test supported data types of BroadCastTo.
    Description: all data types
    Expectation: success.
    """
    types = [np.float16, np.float32, np.float64, np.int8, np.int16, np.int32, np.int64,
             np.uint8, np.uint16, np.uint32, np.uint64, np.complex64, np.complex128]
    for dtype in types:
        broadcast_to_dtype(dtype=dtype)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
def test_broadcast_dyn_init():
    """
    Test running the op with -1's in the init shape to support varied inputs.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target='CPU')

    ms_shape = (-1, 4, 5, 6)
    np_shape = (3, 4, 5, 6)
    x_np = np.random.rand(3, 1, 5, 1).astype(np.float32)
    output = P.BroadcastTo(ms_shape)(Tensor(x_np))
    expect = np.broadcast_to(x_np, np_shape)
    assert np.allclose(output.asnumpy(), expect)

    x1_np = np.random.rand(3, 1, 5, 1).astype(np.float16)
    output = P.BroadcastTo(ms_shape)(Tensor(x1_np))
    expect = np.broadcast_to(x1_np, np_shape)
    assert np.allclose(output.asnumpy(), expect)

    ms_shape = (2, 3, -1, 5)
    np_shape = (2, 3, 4, 5)
    x1_np = np.random.rand(4, 5).astype(np.float32)
    output = P.BroadcastTo(ms_shape)(Tensor(x1_np))
    expect = np.broadcast_to(x1_np, np_shape)
    assert np.allclose(output.asnumpy(), expect)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level2', card_mark='onecard')
def test_broadcast_dyn_invalid_init():
    """
    Test running the op with -1's in the init shape in incorrect positions.
    Expected to fail.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target='CPU')
    ms_shape = (2, -1, 4, 5)
    x_np = np.random.rand(4, 5).astype(np.float32)
    with pytest.raises(ValueError) or pytest.raises(RuntimeError):
        P.BroadcastTo(ms_shape)(Tensor(x_np))
        _pynative_executor.sync()


class BroadcastToNet(Cell):
    """
    Construct of dynamic input for BroadcastTo.
    """

    def __init__(self, shape):
        super().__init__()
        self.broadcastto = P.BroadcastTo(shape)

    def construct(self, input_x):
        return self.broadcastto(input_x)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
def test_broadcast_to_dynamic_shape():
    """
    Feature: Test dynamic shape of BroadcastTo operator
    Description: dynamic input
    Expectation: success.
    """
    shape = (2, 2, 3)
    input_x_np = np.random.randn(2, 3).astype(np.float32)
    input_x = Tensor(input_x_np)
    input_dyn = Tensor(shape=[None, 3], dtype=input_x.dtype)
    broadcast_to_net = BroadcastToNet(shape)
    broadcast_to_net.set_inputs(input_dyn)
    output = broadcast_to_net(input_x)
    expect = np.broadcast_to(input_x_np, shape)
    assert np.allclose(output.asnumpy(), expect)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
def test_broadcast_exception():
    """
    Feature: Test invalid input and target shape in of BroadcastTo.
    Description: target shape is empty, but input shape is not empty.
    Expectation: the result match with expected result.
    """
    with pytest.raises(Exception) as info:
        shape = (0,)
        x_np = np.random.randint(1, 4)
        P.BroadcastTo(shape)(Tensor(x_np))
        _pynative_executor.sync()
        assert "ValueError: For 'BroadcastTo', each dimension pair, input_x shape and target shape must be equal or \
        input dimension is 1 or target dimension is -1. But got input_x shape: [const vector][], target shape: \
        [const vector][0]." in str(info.value)


class DynamicBroadcastToNet(Cell):
    """
    Construct of dynamic shape DynamicBroadcastTo.
    """

    def __init__(self):
        super().__init__()
        self.shape = P.Shape()
        self.d_broadcastto = inner.DynamicBroadcastTo()

    def construct(self, input_x, target):
        return self.d_broadcastto(input_x, self.shape(target))


@arg_mark(plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level1", card_mark="onecard")
def test_dynamic_broadcast_to_all_dtypes():
    """
    Feature: Test DynamicBroadcastTo CPU kernel across all supported dtypes.
    Description: Run DynamicBroadcastTo in dynamic graph mode and PyNative mode with tensor shape
                 for narrow, wide, float, complex, and bool dtypes (regression for 4-byte OOB R/W).
    Expectation: Outputs match numpy.broadcast_to bit-for-bit without memory corruption or crash.
    """
    cases = [
        (ms.int8, np.array([[10, -20, 30, -40]], dtype=np.int8)),
        (ms.int16, np.array([[10, -20, 300, -400]], dtype=np.int16)),
        (ms.int32, np.array([[10, -20, 300000, -400000]], dtype=np.int32)),
        (ms.int64, np.array([[-1, -2, (1 << 62) + 7, -(1 << 62) - 9]], dtype=np.int64)),
        (ms.uint8, np.array([[10, 20, 200, 250]], dtype=np.uint8)),
        (ms.uint16, np.array([[10, 20, 40000, 65535]], dtype=np.uint16)),
        (ms.uint32, np.array([[10, 20, 3000000000, 4000000000]], dtype=np.uint32)),
        (ms.uint64, np.array([[0x1122334455667788, 0x99AABBCCDDEEFF00]], dtype=np.uint64)),
        (ms.float16, np.array([[1.5, -2.5, 3.25, 4.0]], dtype=np.float16)),
        (ms.float32, np.array([[1.25, -2.5, 3.75, 4.5]], dtype=np.float32)),
        (ms.float64, np.array([[1.123456789012345, -2.987654321098765]], dtype=np.float64)),
        (ms.complex64, np.array([[1.5 + 2.5j, -3.5 + 4.5j]], dtype=np.complex64)),
        (ms.complex128, np.array([[1.123456789012345 + 2.987654321098765j]], dtype=np.complex128)),
        (ms.bool_, np.array([[True, False, True, False]], dtype=np.bool_)),
    ]

    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    for ms_dtype, x_np in cases:
        target_shape = (3, x_np.shape[1])
        net = DynamicBroadcastToNet()
        net.set_inputs(Tensor(shape=[None, None], dtype=ms_dtype), Tensor(shape=[None, None], dtype=ms.float32))
        out = net(Tensor(x_np), Tensor(np.zeros(target_shape, dtype=np.float32)))
        expect = np.broadcast_to(x_np, target_shape)
        assert out.dtype == ms_dtype
        assert np.array_equal(out.asnumpy(), expect)

    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    dyn_bcast = inner.DynamicBroadcastTo()
    for shape_dtype in (ms.int32, ms.int64):
        for ms_dtype, x_np in cases:
            target_shape = (2, x_np.shape[1])
            out = dyn_bcast(Tensor(x_np), Tensor(list(target_shape), shape_dtype))
            expect = np.broadcast_to(x_np, target_shape)
            assert out.dtype == ms_dtype
            assert np.array_equal(out.asnumpy(), expect)


@arg_mark(plat_marks=["cpu_linux", "cpu_windows", "cpu_macos"], level_mark="level1", card_mark="onecard")
def test_dynamic_broadcast_to_narrow_dtype_large_buffer():
    """
    Feature: Test DynamicBroadcastTo CPU kernel for narrow dtypes on large buffers.
    Description: Broadcast large int8, uint8, and uint16 tensors in dynamic graph mode to catch OOB writes.
    Expectation: Outputs match numpy.broadcast_to without buffer overflow or segmentation fault.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    num_elems = 1024 * 1024
    for ms_dtype, np_dtype in ((ms.int8, np.int8), (ms.uint8, np.uint8), (ms.uint16, np.uint16)):
        x_np = (np.arange(num_elems, dtype=np.int64) % 127).astype(np_dtype).reshape(1, num_elems)
        target_shape = (2, num_elems)
        net = DynamicBroadcastToNet()
        net.set_inputs(Tensor(shape=[None, None], dtype=ms_dtype), Tensor(shape=[None, None], dtype=ms.float32))
        out = net(Tensor(x_np), Tensor(np.zeros(target_shape, dtype=np.float32)))
        expect = np.broadcast_to(x_np, target_shape)
        assert np.array_equal(out.asnumpy(), expect)
