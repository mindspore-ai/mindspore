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
"""Check which calls retain native sqrt dispatch."""
import unittest
from unittest.mock import Mock, patch

import mindspore as ms
from mindspore import msadapter as msa


class TestSqrtDispatch(unittest.TestCase):
    """Keep the FP32 Ascend gradient rule local to eager training."""

    @patch("msadapter.ops.pointwise._AscendSqrt")
    @patch("msadapter.ops.pointwise._sqrt")
    def test_fallback(self, native, custom):
        """
        Feature: MSAdapter sqrt dispatch.
        Description: Vary device, mode, dtype and gradient requirements.
        Expectation: Unsupported cases call the original implementation.
        """
        cases = [
            ("cpu", ms.float32, ms.PYNATIVE_MODE, True),
            ("npu", ms.float16, ms.PYNATIVE_MODE, True),
            ("npu", ms.bfloat16, ms.PYNATIVE_MODE, True),
            ("npu", ms.float32, ms.GRAPH_MODE, True),
            ("npu", ms.float32, ms.PYNATIVE_MODE, False),
        ]
        for device, dtype, mode, need_grad in cases:
            with self.subTest(device=device, dtype=dtype, mode=mode, need_grad=need_grad):
                x = Mock(spec=ms.Tensor, device=msa.device(device), dtype=dtype, requires_grad=need_grad)
                with patch.object(ms, "get_context", return_value=mode), patch.object(msa, "is_grad_enabled",
                                                                                     return_value=True):
                    self.assertIs(msa.sqrt(x), native.return_value)
        custom.apply.assert_not_called()

    @patch("msadapter.ops.pointwise._AscendSqrt")
    @patch("msadapter.ops.pointwise._sqrt")
    def test_grad_mode_and_out(self, native, custom):
        """
        Feature: Ascend FP32 sqrt dispatch.
        Description: Toggle gradient recording on the same tensor and supply an output buffer.
        Expectation: Only the differentiable call without an output buffer uses the custom rule.
        """
        x = Mock(spec=ms.Tensor, device=msa.device("npu"), dtype=ms.float32, requires_grad=True)
        out = object()
        with patch.object(ms, "get_context", return_value=ms.PYNATIVE_MODE) as mode, \
                patch.object(msa, "is_grad_enabled", return_value=False) as enabled:
            self.assertIs(msa.sqrt(x), native.return_value)
            mode.assert_not_called()
            enabled.return_value = True
            self.assertIs(msa.sqrt(x), custom.apply.return_value)
            self.assertIs(msa.sqrt(x, out=out), native.return_value)
            native.assert_called_with(x, out=out)
        custom.apply.assert_called_once_with(x)

    @patch("msadapter.ops.pointwise._sqrt")
    def test_non_tensor_passthrough(self, native):
        """
        Feature: Native sqrt argument validation.
        Description: Pass a Python scalar without Tensor attributes.
        Expectation: The native implementation decides whether the input is supported.
        """
        self.assertIs(msa.sqrt(4.0), native.return_value)
        native.assert_called_once_with(4.0, out=None)
