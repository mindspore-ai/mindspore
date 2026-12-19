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
"""Device-independent checks for MSAdapter rsqrt dispatch."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mindspore as ms
from mindspore import msadapter as msa


class TestRsqrtDispatch(unittest.TestCase):
    """Check dispatch without executing kernels or changing global execution mode."""

    @patch("msadapter.ops.pointwise._AscendRsqrt")
    @patch("msadapter.ops.pointwise._rsqrt")
    def test_native_fallback(self, native, custom):
        """
        Feature: MSAdapter rsqrt dispatch.
        Description: Change the device, input dtype or mode of a differentiable FP32 NPU call.
        Expectation: Each non-target configuration uses the native implementation.
        """
        cases = (("cpu", msa.float32, ms.PYNATIVE_MODE),
                 ("npu", msa.float16, ms.PYNATIVE_MODE),
                 ("npu", msa.bfloat16, ms.PYNATIVE_MODE),
                 ("npu", msa.float32, ms.GRAPH_MODE))
        for device, dtype, mode in cases:
            with self.subTest(device=device, dtype=dtype, mode=mode):
                x = SimpleNamespace(device=SimpleNamespace(type=device), dtype=dtype, requires_grad=True)
                with patch.object(ms, "get_context", return_value=mode), patch.object(msa, "is_grad_enabled",
                                                                                     return_value=True):
                    self.assertIs(msa.rsqrt(x), native.return_value)
                    custom.apply.assert_not_called()
