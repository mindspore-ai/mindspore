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
"""LayerNorm construction contracts without CPU inplace initialization."""

import unittest
from unittest.mock import call, patch

import numpy as np
from mindspore import msadapter as msa
from msadapter.nn.modules import normalization


def _host_empty(shape, **kwargs):
    """Use host data only; the mock records device forwarding separately."""
    dtype = kwargs.get('dtype') or msa.float32
    return msa.Tensor(np.empty(shape, dtype=np.float32), dtype=dtype)


class TestLayerNormDevice(unittest.TestCase):
    """Check factory routing and PyTorch-compatible positional arguments."""

    def test_device_dtype_and_parameter_switches(self):
        """
        Feature: LayerNorm factory device and dtype.
        Description: Construct with string/object devices, optional dtype and all affine/bias combinations.
        Expectation: Only enabled parameters are allocated, with exact device/dtype forwarding.
        """
        devices = (None, 'cpu', msa.device('cpu'), 'meta', msa.device('meta'), 'npu:1', msa.device('npu:1'))
        for device in devices:
            for dtype in (None, msa.float16, msa.float32):
                for affine, bias in ((False, False), (False, True), (True, False), (True, True)):
                    with self.subTest(device=device, dtype=dtype, affine=affine, bias=bias):
                        options = {} if device is None else {'device': device}
                        with patch.object(normalization.ops, 'empty', side_effect=_host_empty) as factory, \
                                patch.object(normalization.LayerNorm, 'reset_parameters', autospec=True) as reset:
                            layer = msa.nn.LayerNorm((2, 3), elementwise_affine=affine, bias=bias,
                                                     dtype=dtype, **options)
                        count = int(affine) + int(affine and bias)
                        self.assertEqual(factory.call_args_list, [call((2, 3), dtype=dtype, device=device)] * count)
                        self.assertEqual(layer.weight is not None, affine)
                        self.assertEqual(layer.bias is not None, affine and bias)
                        self.assertEqual(len(list(layer.parameters())), count)
                        reset.assert_called_once_with(layer)

    def test_real_host_and_meta_factory_metadata(self):
        """
        Feature: LayerNorm factory metadata on CPU and meta.
        Description: Use actual factories but isolate reset_parameters, with integer and sequence shapes.
        Expectation: Device, dtype, shape and gradient properties are preserved without initialization writes.
        """
        for device in ('cpu', msa.device('cpu'), 'meta', msa.device('meta')):
            for shape in (3, [2, 3], (2, 3)):
                for dtype in (msa.float16, msa.float32):
                    with self.subTest(device=device, shape=shape, dtype=dtype):
                        with patch.object(normalization.LayerNorm, 'reset_parameters'):
                            layer = msa.nn.LayerNorm(shape, device=device, dtype=dtype)
                        expected_shape = (shape,) if isinstance(shape, int) else tuple(shape)
                        self.assertEqual(layer.normalized_shape, expected_shape)
                        for parameter in layer.parameters():
                            self.assertEqual(str(parameter.device), str(device))
                            self.assertEqual(tuple(parameter.shape), expected_shape)
                            self.assertEqual(parameter.dtype, dtype)
                            self.assertTrue(parameter.requires_grad)
                            if str(device) == 'meta':
                                self.assertEqual(parameter.data_ptr(), 0)

    def test_positional_device_dtype_and_defaults(self):
        """
        Feature: PyTorch-compatible LayerNorm constructor arguments.
        Description: Pass device fifth and optional dtype sixth, and check default construction.
        Expectation: Factories receive the exact device/dtype; eps, bias and default behavior remain unchanged.
        """
        with patch.object(normalization.ops, 'empty', side_effect=_host_empty) as factory, \
                patch.object(normalization.LayerNorm, 'reset_parameters'):
            for device in (None, 'cpu', msa.device('meta'), msa.device('npu:1')):
                for dtype_args in ((), (msa.float16,)):
                    with self.subTest(device=device, dtype_args=dtype_args):
                        layer = msa.nn.LayerNorm(3, 1e-4, True, False, device, *dtype_args)
                        dtype = dtype_args[0] if dtype_args else None
                        factory.assert_called_once_with((3,), dtype=dtype, device=device)
                        self.assertEqual(layer.eps, 1e-4)
                        self.assertEqual(layer.weight.dtype, dtype or msa.float32)
                        self.assertIsNone(layer.bias)
                        factory.reset_mock()
            default_layer = msa.nn.LayerNorm(3)
            self.assertEqual(factory.call_args_list, [call((3,), dtype=None, device=None)] * 2)
            self.assertEqual(default_layer.eps, 1e-5)
            self.assertTrue(default_layer.elementwise_affine)
            self.assertIsNotNone(default_layer.bias)

    def test_factory_error_propagates(self):
        """
        Feature: LayerNorm factory error propagation.
        Description: Reject a device in the weight factory before initialization.
        Expectation: The original exception propagates, with no reset_parameters call.
        """
        error = ValueError('unsupported device')
        with patch.object(normalization.ops, 'empty', side_effect=error) as factory, \
                patch.object(normalization.LayerNorm, 'reset_parameters') as reset:
            with self.assertRaises(ValueError) as caught:
                msa.nn.LayerNorm(3, device='invalid-device')
            self.assertIs(caught.exception, error)
            factory.assert_called_once_with((3,), dtype=None, device='invalid-device')
            reset.assert_not_called()
