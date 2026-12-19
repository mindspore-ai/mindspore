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
"""Parameter meta metadata must describe its native tensor, not a cached flag."""

import copy
import unittest
import warnings
from unittest.mock import Mock, patch

import numpy as np
from mindspore import msadapter as msa
from msadapter.distributed.fsdp import _init_utils


class TestParameterMeta(unittest.TestCase):
    """Metadata-only construction and ordinary host-data negative controls."""

    def test_meta_construction(self):
        """
        Feature: Parameter meta construction.
        Description: Wrap scalar, empty and nonempty meta tensors with both gradient flags and floating dtypes.
        Expectation: Device, dtype, shape and requested gradient flag are preserved with no data address.
        """
        for shape in ((), (0, 3), (2, 3)):
            for dtype in (msa.float16, msa.float32, msa.bfloat16):
                for requires_grad in (False, True):
                    with self.subTest(shape=shape, dtype=dtype, requires_grad=requires_grad):
                        source = msa.empty(shape, device='meta', dtype=dtype)
                        self.assertTrue(source.is_meta)
                        parameter = msa.nn.Parameter(source, requires_grad=requires_grad)
                        self.assertTrue(parameter.is_meta)
                        self.assertEqual(str(parameter.device), 'meta')
                        self.assertEqual(tuple(parameter.shape), shape)
                        self.assertEqual(parameter.dtype, dtype)
                        self.assertEqual(parameter.requires_grad, requires_grad)
                        self.assertEqual(parameter.data_ptr(), 0)
                        self.assertEqual(source.data_ptr(), 0)

    def test_meta_rewrap_and_deepcopy(self):
        """
        Feature: Parameter meta reconstruction.
        Description: Wrap and deepcopy an existing meta Parameter.
        Expectation: New objects remain meta without data storage and keep the original shape and dtype.
        """
        for requires_grad in (False, True):
            source = msa.nn.Parameter(msa.empty((2, 3), device='meta'), requires_grad=requires_grad)
            for parameter in (msa.nn.Parameter(source, requires_grad=requires_grad), copy.deepcopy(source)):
                self.assertIsNot(parameter, source)
                self.assertIsInstance(parameter, msa.nn.Parameter)
                self.assertEqual(parameter.requires_grad, source.requires_grad)
                self.assertTrue(parameter.is_meta)
                self.assertEqual(str(parameter.device), 'meta')
                self.assertEqual(tuple(parameter.shape), (2, 3))
                self.assertEqual(parameter.dtype, source.dtype)
                self.assertEqual(parameter.data_ptr(), 0)
            self.assertTrue(source.is_meta)

    def test_host_parameter_is_not_meta(self):
        """
        Feature: Ordinary Parameter construction.
        Description: Construct parameters from host data with both requested gradient flags, without running operators.
        Expectation: Parameters stay non-meta and preserve values, dtype and shared data address.
        """
        values = np.array([[1., 2.], [3., 4.]], dtype=np.float32)
        for requires_grad in (False, True):
            source = msa.Tensor(values)
            parameter = msa.nn.Parameter(source, requires_grad=requires_grad)
            self.assertFalse(parameter.is_meta)
            self.assertNotEqual(str(parameter.device), 'meta')
            self.assertEqual(parameter.dtype, msa.float32)
            self.assertEqual(parameter.requires_grad, requires_grad)
            self.assertEqual(parameter.data_ptr(), source.data_ptr())
            np.testing.assert_array_equal(parameter.asnumpy(), values)

    def test_module_registration_preserves_meta_identity(self):
        """
        Feature: Module registration of meta parameters.
        Description: Register one meta Parameter under two names without replacing the object.
        Expectation: Both references retain the same parameter and native meta state.
        """
        parameter = msa.nn.Parameter(msa.empty((2, 3), device='meta'))
        module = msa.nn.Module()
        module.register_parameter('weight', parameter)
        module.register_parameter('tied_weight', parameter)
        self.assertIs(module.weight, parameter)
        self.assertIs(module.tied_weight, parameter)
        self.assertTrue(module.weight.is_meta)
        self.assertEqual(module.weight.data_ptr(), 0)

    def test_python_attributes_do_not_override_native_meta_state(self):
        """
        Feature: Native Parameter meta source of truth.
        Description: Copy stale Python meta flags from an older parameter into meta and ordinary parameters.
        Expectation: The native device, not arbitrary dictionary entries, determines is_meta.
        """
        for source in (msa.empty((2,), device='meta'), msa.Tensor(np.array([1., 2.], dtype=np.float32))):
            parameter = msa.nn.Parameter(source)
            expected = source.is_meta
            parameter.__dict__.update({'meta': not expected, '_is_meta': not expected})
            self.assertEqual(parameter.is_meta, expected)

    def test_fsdp_meta_missing_to_empty_diagnostic(self):
        """
        Feature: FSDP default meta initialization diagnostics.
        Description: Materialize a meta-parameter module without a callable to_empty implementation.
        Expectation: Fail before device access or mutation, without a misleading reset_parameters warning.
        """
        module = msa.nn.Module()
        module.register_parameter('weight', msa.nn.Parameter(msa.empty((2,), device='meta')))
        device_handle = Mock()
        with patch.object(module, 'to_empty', None, create=True), warnings.catch_warnings(record=True) as caught:
            with self.assertRaisesRegex(NotImplementedError, 'requires Module.to_empty'):
                _init_utils._materialize_meta_module(  # pylint: disable=protected-access
                    module, None, set(), device_handle)
        device_handle.current_device.assert_not_called()
        self.assertFalse(caught)
        self.assertTrue(module.weight.is_meta)
        self.assertEqual(module.weight.data_ptr(), 0)

    def test_fsdp_meta_custom_to_empty_is_preserved(self):
        """
        Feature: FSDP custom meta initialization capability.
        Description: Supply callable to_empty and reset_parameters on a module with a meta parameter.
        Expectation: Existing materialization callbacks run with the requested device and recurse flag.
        """
        module = msa.nn.Module()
        module.register_parameter('weight', msa.nn.Parameter(msa.empty((2,), device='meta')))
        with patch.object(module, 'to_empty', create=True) as to_empty, \
                patch.object(module, 'reset_parameters', create=True) as reset:
            _init_utils._materialize_meta_module(  # pylint: disable=protected-access
                module, 'npu:0', set(), Mock())
        to_empty.assert_called_once_with(device='npu:0', recurse=False)
        reset.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
