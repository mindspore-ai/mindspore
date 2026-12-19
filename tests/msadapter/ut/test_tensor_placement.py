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
"""Device validation and default handling for the Adapter tensor factory."""
import unittest
from unittest.mock import patch

import mindspore as ms
from mindspore import msadapter as msa


class TestTensorPlacement(unittest.TestCase):
    """Validate factory arguments independently of available accelerators."""

    def test_default(self):
        """
        Feature: Tensor creation without an explicit device.
        Description: Construct a floating-point leaf with no placement override.
        Expectation: The factory preserves the original constructor arguments.
        """
        with patch.object(msa, "Tensor") as constructor:
            result = msa.tensor([2.0], dtype=msa.float32, requires_grad=True)
            constructor.assert_called_once_with([2.0], dtype=msa.float32)
            self.assertTrue(result.requires_grad)
            self.assertIs(result, constructor.return_value)

    def test_native_device(self):
        """
        Feature: CPU and meta tensor placement.
        Description: Request a native device with explicit dtype and gradient settings.
        Expectation: The shared placement helper receives the device and returns the result directly.
        """
        for requested in ("cpu", "meta"):
            with self.subTest(device=requested), patch.object(msa, "create_tensor_on_device") as constructor:
                result = msa.tensor([2.0], dtype=msa.float32, device=requested, requires_grad=True)
                constructor.assert_called_once_with([2.0], msa.float32, requested)
                self.assertTrue(result.requires_grad)
                self.assertIs(result, constructor.return_value)

    def test_indexed_npu(self):
        """
        Feature: Explicit NPU placement.
        Description: Request the second of two mocked NPUs and enable gradients.
        Expectation: The requested index reaches the native context and the transferred tensor becomes a leaf.
        """
        with patch.object(msa.cuda, "device_count", return_value=2), patch.object(ms, "DeviceCtx") as context, \
                patch.object(msa, "create_tensor_on_device") as constructor:
            result = msa.tensor([2.0], device=msa.device("npu:1"), requires_grad=True)
            context.assert_called_once_with("Ascend", 1)
            context.return_value.__enter__.assert_called_once_with()
            constructor.assert_called_once()
            self.assertEqual(constructor.call_args.args[0:2], ([2.0], None))
            self.assertEqual(constructor.call_args.args[2], msa.device("npu:1"))
            constructor.return_value.detach.assert_called_once_with()
            self.assertTrue(result.requires_grad)
            self.assertIs(result, constructor.return_value.detach.return_value)

    def test_out_of_range_device(self):
        """
        Feature: NPU device validation.
        Description: Request an unavailable index through the npu and cuda aliases.
        Expectation: Reject the index before switching devices or creating a tensor.
        """
        with patch.object(msa.cuda, "device_count", return_value=1), patch.object(ms, "DeviceCtx") as context, \
                patch.object(msa, "create_tensor_on_device") as constructor:
            for requested in ("npu:1", "cuda:1"):
                with self.subTest(device=requested), self.assertRaisesRegex(RuntimeError, "Invalid NPU device index 1"):
                    msa.tensor([1], device=requested)
            context.assert_not_called()
            constructor.assert_not_called()

    def test_invalid_device(self):
        """
        Feature: Tensor factory device validation.
        Description: Request an unsupported device or an invalid device descriptor.
        Expectation: A bad request cannot silently allocate a CPU tensor.
        """
        with self.assertRaises(ValueError):
            msa.tensor([1], device="invalid")
        with self.assertRaises(TypeError):
            msa.tensor([1], device=True)
