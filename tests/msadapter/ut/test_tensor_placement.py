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
        Expectation: The native factory receives no device override and the requested gradient flag.
        """
        with patch.object(msa, "_tensor_ctor") as constructor:
            result = msa.tensor([2.0], dtype=msa.float32, requires_grad=True)
            constructor.assert_called_once_with([2.0], dtype=msa.float32, device=None, requires_grad=True,
                                                pin_memory=False, default_dtype=msa.get_default_dtype())
            self.assertIs(result, constructor.return_value)

    def test_native_device(self):
        """
        Feature: CPU and meta tensor placement.
        Description: Request a native device with explicit dtype and gradient settings.
        Expectation: The native factory receives the normalized target without switching the NPU context.
        """
        for requested, target in (("cpu", "CPU"), ("meta", "meta")):
            with self.subTest(device=requested), patch.object(ms, "DeviceCtx") as context, \
                    patch.object(msa, "_tensor_ctor") as constructor:
                result = msa.tensor([2.0], dtype=msa.float32, device=requested, requires_grad=True)
                context.assert_not_called()
                constructor.assert_called_once_with([2.0], dtype=msa.float32, device=target, requires_grad=True,
                                                    pin_memory=False, default_dtype=msa.get_default_dtype())
                self.assertIs(result, constructor.return_value)

    def test_indexed_npu(self):
        """
        Feature: Explicit NPU placement.
        Description: Request the second of two mocked NPUs and enable gradients.
        Expectation: The factory receives the requested index and gradient flag inside the NPU context.
        """
        with patch.object(msa.cuda, "device_count", return_value=2), patch.object(ms, "DeviceCtx") as context, \
                patch.object(msa, "_tensor_ctor") as constructor:
            result = msa.tensor([2.0], device=msa.device("npu:1"), requires_grad=True)
            context.assert_called_once_with("Ascend", 1)
            context.return_value.__enter__.assert_called_once_with()
            constructor.assert_called_once_with([2.0], dtype=None, device="Ascend:1", requires_grad=True,
                                                pin_memory=False, default_dtype=msa.get_default_dtype())
            context.return_value.__exit__.assert_called_once_with(None, None, None)
            self.assertIs(result, constructor.return_value)

    def test_indexless_npu_uses_current_index(self):
        """
        Feature: Device selection for tensor construction.
        Description: Request an unindexed accelerator and then explicitly request card zero.
        Expectation: The scope and native argument agree, including when zero overrides the current index.
        """
        current = ms.device_manager.DeviceInfo("Ascend", 1)
        for requested, index in (("cuda", 1), ("npu:0", 0)):
            with self.subTest(device=requested), patch.object(ms, "get_current_device", return_value=current), \
                    patch.object(msa.cuda, "device_count", return_value=2), patch.object(ms, "DeviceCtx") as context, \
                    patch.object(msa, "_tensor_ctor") as constructor:
                msa.tensor([1.0], device=requested)
                context.assert_called_once_with("Ascend", index)
                self.assertEqual(constructor.call_args.kwargs["device"], f"Ascend:{index}")

    def test_mint_factories_preserve_explicit_device_index(self):
        """
        Feature: Explicit device indices for creation and random operators.
        Description: Pass an indexed accelerator to factories with a native device argument.
        Expectation: The native device parser receives the requested index, including through like factories.
        """
        source = msa.tensor([1.0], device="cpu")
        factories = {
            "empty": ((2,),), "empty_like": (source,), "eye": (2,),
            "zeros_like": (source,), "ones_like": (source,), "full_like": (source, 2.0),
            "rand": (2,), "rand_like": (source,), "randn": (2,), "randn_like": (source,),
            "randint": (3, (2,)), "randint_like": (source, 3),
        }
        for name, args in factories.items():
            with self.subTest(factory=name), patch.object(ms.mint, name, return_value=source) as native:
                getattr(msa, name)(*args, device="npu:1")
                self.assertEqual(native.call_args.kwargs["device"], "Ascend:1")

    def test_factories_with_device_name_checks(self):
        """
        Feature: Device selection for full and randperm.
        Description: Pass an indexed accelerator to factories that match device names in Python.
        Expectation: Both factories select the Ascend path.
        """
        for name, args in (("full", ((2,), 1.0)), ("randperm", (3,))):
            with self.subTest(factory=name), patch.object(ms.mint, name) as native:
                getattr(msa, name)(*args, device=msa.device("cuda:1"))
                self.assertEqual(native.call_args.kwargs["device"], "Ascend")

    def test_meta_source_requires_data_for_cpu(self):
        """
        Feature: Explicit device overrides for tensor and as_tensor.
        Description: Try to materialize a Meta tensor on CPU within a Meta scope.
        Expectation: Both native factories reject the copy and leave the scope active.
        """
        with msa.device("meta"):
            source = msa.tensor([1.0])
            for factory in (msa.tensor, msa.as_tensor):
                with self.subTest(factory=factory.__name__), self.assertRaisesRegex(RuntimeError, "Cannot copy.*meta"):
                    factory(source, device="cpu")
                self.assertTrue(msa.tensor([1.0]).is_meta)

    def test_factory_error_restores_outer_device(self):
        """
        Feature: Nested device contexts during tensor construction.
        Description: Redirect the NPU context to a CPU index and raise an error inside the factory.
        Expectation: The factory observes the requested index and its failure restores the outer scope.
        """
        inner = ms.DeviceCtx("CPU", 1)

        def fail_factory(*_args, **_kwargs):
            self.assertEqual(ms.get_current_device(), ("CPU", 1))
            raise RuntimeError("factory failed")

        with msa.device("cpu:0"), patch.object(msa.cuda, "device_count", return_value=2), \
                patch.object(ms, "DeviceCtx", return_value=inner) as context, \
                patch.object(msa, "_tensor_ctor", side_effect=fail_factory):
            with self.assertRaisesRegex(RuntimeError, "factory failed"):
                msa.tensor([2.0], device="npu:1")
            context.assert_called_once_with("Ascend", 1)
            self.assertEqual(ms.get_current_device(), ("CPU", 0))

    def test_out_of_range_device(self):
        """
        Feature: NPU device validation.
        Description: Request an unavailable index through the npu and cuda aliases.
        Expectation: Reject the index before switching devices or creating a tensor.
        """
        with patch.object(msa.cuda, "device_count", return_value=1), patch.object(ms, "DeviceCtx") as context, \
                patch.object(msa, "_tensor_ctor") as constructor:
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
