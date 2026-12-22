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
"""Check MSAdapter matmul output routing without running a device kernel."""
import unittest
from unittest.mock import Mock, PropertyMock, patch

import mindspore as ms
from mindspore import msadapter as msa


def _matrix(shape):
    """A plain tensor descriptor with no allocated storage."""
    tensor = Mock(spec=ms.Tensor)
    tensor._ms_device = "Ascend:0"  # pylint: disable=protected-access
    tensor.shape = shape
    tensor.dtype = ms.bfloat16
    tensor.requires_grad = False
    tensor.is_contiguous.return_value = True
    return tensor


class TestMatmulOutDispatch(unittest.TestCase):
    """Only matching, untracked Ascend buffers may bypass the generic out path."""

    def test_matmul_out_dispatch(self):
        """
        Feature: MSAdapter matmul with a preallocated destination.
        Description: Vary the input layout, device, shape, dtype, gradient and execution mode.
        Expectation: Direct writes are selected only for eligible calls, without changing ordinary matmul.
        """
        blas = msa.ops.blas
        x, y, out = _matrix((2, 3, 4)), _matrix((2, 4, 5)), _matrix((2, 3, 5))
        with patch.object(blas, "on_orange_pi", return_value=False), \
                patch.object(blas, "use_pyboost", return_value=True), \
                patch.object(ms, "get_context", return_value=ms.PYNATIVE_MODE) as mode, \
                patch.object(blas, "call_ms_func") as fallback, \
                patch.object(ms.ops.auto_generate, "inplace_matmul_op") as direct:
            self.assertIs(blas.matmul(x, y, out=out), out)
            direct.assert_called_once_with(out, x, y)
            fallback.assert_not_called()
            self.assertIs(blas.matmul(x, y), fallback.return_value)
            for obj, field, value in ((out, "_ms_device", "CPU"), (x, "_ms_device", "Ascend:1"),
                                      (y, "_ms_device", "Ascend:1"), (out, "_ms_device", "meta"),
                                      (out, "shape", (0,)), (out, "shape", (2, 3, 4)), (y, "shape", (1, 4, 5)),
                                      (out, "dtype", ms.float32), (x, "requires_grad", True),
                                      (out, "requires_grad", True), (out.is_contiguous, "return_value", False),
                                      (mode, "return_value", ms.GRAPH_MODE)):
                with self.subTest(field=field, value=value), patch.object(obj, field, value):
                    self.assertIs(blas.matmul(x, y, out=out), fallback.return_value)
                    fallback.assert_called_with(ms.mint.matmul, x, y, out=out)
            with patch.dict(msa.AUTO_CAST_ENABLED, npu=True):
                self.assertIs(blas.matmul(x, y, out=out), fallback.return_value)
            direct.assert_called_once()

    def test_matmul_out_defers_device_queries(self):
        """
        Feature: Matmul output dispatch.
        Description: Reject incompatible tensors before reading device properties.
        Expectation: Fallback performs no device queries and aliased arguments are queried once.
        """
        check = msa.ops.blas._can_write_matmul_out  # pylint: disable=protected-access
        x, y, out = _matrix((2, 2)), _matrix((2, 2)), _matrix((2, 2))
        device = PropertyMock(return_value="Ascend:0")
        with patch.object(ms, "get_context", return_value=ms.PYNATIVE_MODE), \
                patch.object(type(x), "_ms_device", device, create=True), \
                patch.object(type(y), "_ms_device", device, create=True), \
                patch.object(type(out), "_ms_device", device, create=True):
            self.assertTrue(check(out, out, out))
            device.assert_called_once_with()
            device.reset_mock()
            for obj, name, value in ((out, "dtype", ms.float32), (y, "requires_grad", True),
                                     (x, "shape", (3, 2)), (out, "is_contiguous", Mock(return_value=False))):
                with self.subTest(name=name), patch.object(obj, name, value):
                    self.assertFalse(check(x, y, out))
            device.assert_not_called()
