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
"""Arange device selection without executing device kernels."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mindspore as ms
from mindspore import msadapter as msa
from mindspore.msadapter.ops import creation
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard')
class TestArangeDevice(unittest.TestCase):
    """Factories are mocked; real device contexts must still be restored."""

    def test_requested_device_and_arguments(self):
        """
        Feature: Arange explicit device selection.
        Description: Call both factory branches with string/object CPU, indexed NPU and meta devices.
        Expectation: Factories see the requested device and unchanged range/dtype; the context is restored.
        """
        original = ms.get_current_device()
        device_id = int(os.environ.get('DEVICE_ID', '0'))
        devices = [('cpu', ('CPU', 0)), (f'npu:{device_id}', ('Ascend', device_id)), ('meta', ('meta', 0))]
        seen = []

        def factory(*args, **kwargs):
            seen.append((ms.get_current_device(), args, kwargs))
            return SimpleNamespace(requires_grad=False)

        for name, expected in devices:
            for requested in (name, msa.device(name)):
                for mint in (False, True):
                    with self.subTest(device=requested, mint=mint):
                        seen.clear()

                        with ms.DeviceCtx('CPU', 0), \
                                patch.object(creation, '_use_mint_creation', return_value=mint), \
                                patch.object(creation, 'has_arange', True), \
                                patch.object(creation, 'on_orange_pi', return_value=False), \
                                patch.object(ms.mint, 'arange', side_effect=factory), \
                                patch.object(creation.ops, 'arange', side_effect=factory):
                            result = msa.arange(1, 7, 2, device=requested, dtype=msa.float32, requires_grad=True)
                            self.assertEqual(ms.get_current_device(), ('CPU', 0))
                        self.assertEqual(seen, [(expected, (1, 7, 2), {'dtype': msa.float32})])
                        self.assertTrue(result.requires_grad)
        self.assertEqual(ms.get_current_device(), original)

    def test_default_device_and_dtype_are_preserved(self):
        """
        Feature: Arange default device.
        Description: Omit device/dtype inside a meta context, with computation mocked.
        Expectation: The active device remains meta and dtype inference is delegated unchanged.
        """
        with ms.DeviceCtx('meta', 0), \
                patch.object(creation, '_use_mint_creation', return_value=False), \
                patch.object(creation, 'on_orange_pi', return_value=False), \
                patch.object(creation.ops, 'arange', return_value=SimpleNamespace()) as factory:
            result = msa.arange(4)
            self.assertEqual(ms.get_current_device(), ('meta', 0))
        factory.assert_called_once_with(4, None, 1, dtype=None)
        self.assertFalse(result.requires_grad)

    def test_dispatch_uses_requested_device(self):
        """
        Feature: Arange backend selection.
        Description: Request CPU inside a meta scope, with the CPU plugin disabled and factories mocked.
        Expectation: Dispatch sees CPU and selects the ops fallback, then restores meta.
        """
        with ms.DeviceCtx('meta', 0), \
                patch.object(creation, 'use_mint_pynative', return_value=True), \
                patch.object(creation, 'HAS_OP_PLUGIN', False), \
                patch.object(creation, 'has_arange', True), \
                patch.object(ms.mint, 'arange') as mint_factory, \
                patch.object(creation.ops, 'arange', return_value=SimpleNamespace()) as ops_factory:
            msa.arange(4, device='cpu')
            self.assertEqual(ms.get_current_device(), ('meta', 0))
        mint_factory.assert_not_called()
        ops_factory.assert_called_once()

    def test_factory_error_restores_device(self):
        """
        Feature: Arange exception safety.
        Description: Fail the factory inside an explicit CPU scope nested in meta.
        Expectation: The original exception propagates and the surrounding device remains meta.
        """
        with ms.DeviceCtx('meta', 0), \
                patch.object(creation, '_use_mint_creation', return_value=False), \
                patch.object(creation.ops, 'arange', side_effect=ValueError('invalid range')):
            with self.assertRaisesRegex(ValueError, 'invalid range'):
                msa.arange(4, device='cpu')
            self.assertEqual(ms.get_current_device(), ('meta', 0))

    def test_invalid_device_rejected_before_factory(self):
        """
        Feature: Arange device validation.
        Description: Request an unsupported device while factories are mocked.
        Expectation: Device validation fails without calling either factory or changing the active context.
        """
        original = ms.get_current_device()
        with patch.object(ms.mint, 'arange') as mint_factory, patch.object(creation.ops, 'arange') as ops_factory:
            with self.assertRaisesRegex(ValueError, 'Unsupported device'):
                msa.arange(4, device='invalid')
        mint_factory.assert_not_called()
        ops_factory.assert_not_called()
        self.assertEqual(ms.get_current_device(), original)
