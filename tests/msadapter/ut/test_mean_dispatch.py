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
"""Check which calls retain native mean dispatch."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mindspore as ms
from mindspore import msadapter as msa
from mindspore.msadapter.ops import reduction


class TestMeanDispatch(unittest.TestCase):
    """Keep the FP32 Ascend gradient rule local to eager training."""

    @patch.object(reduction, "_AscendMean")
    @patch.object(reduction, "_mean")
    def test_training_dispatch(self, native, custom):
        """
        Feature: Ascend FP32 mean dispatch.
        Description: Toggle gradient recording on the same nonempty PyNative input.
        Expectation: Only the training call uses the custom backward rule.
        """
        x = SimpleNamespace(device=msa.device("npu"), dtype=ms.float32, requires_grad=True, ndim=2, shape=(2, 3))
        with patch.object(ms, "get_context", return_value=ms.PYNATIVE_MODE), \
                patch.object(msa, "is_grad_enabled", return_value=True) as enabled:
            self.assertIs(msa.mean(x, -1, True), custom.apply.return_value)
            custom.apply.assert_called_once_with(x, -1, True)
            native.assert_not_called()
            enabled.return_value = False
            self.assertIs(msa.mean(x, -1, True), native.return_value)
            native.assert_called_once_with(x, -1, True, None)

    @patch.object(reduction, "_AscendMean")
    @patch.object(reduction, "_mean")
    def test_fallback(self, native, custom):
        """
        Feature: MSAdapter mean dispatch.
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
                x = SimpleNamespace(device=msa.device(device), dtype=dtype, requires_grad=need_grad,
                                    ndim=2, shape=(2, 3))
                with patch.object(ms, "get_context", return_value=mode), \
                        patch.object(msa, "is_grad_enabled", return_value=True):
                    self.assertIs(msa.mean(x), native.return_value)
        custom.apply.assert_not_called()

    @patch.object(reduction, "_mean")
    def test_empty_or_cast(self, native):
        """
        Feature: Mean with an empty dimension or a dtype change.
        Description: Pass inputs outside the nonempty FP32 reduction path.
        Expectation: The native operation owns dtype conversion and empty reductions.
        """
        x = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=ms.float32,
                            requires_grad=True, ndim=2, shape=(2, 0))
        with patch.object(ms, "get_context", return_value=ms.PYNATIVE_MODE), \
                patch.object(msa, "is_grad_enabled", return_value=True):
            self.assertIs(msa.mean(x, -1), native.return_value)
            x.shape = (2, 3)
            self.assertIs(msa.mean(x, dtype=ms.float16), native.return_value)
