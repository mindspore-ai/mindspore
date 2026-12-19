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
"""Linear factory contracts; initialization is isolated from these metadata tests."""

# Version assertions intentionally verify the native inplace mutation contract.
# pylint: disable=protected-access

import unittest
from unittest.mock import call, patch

import numpy as np
from mindspore import msadapter as msa
from msadapter.nn.modules import linear


def _host_empty(*shape, **kwargs):
    """Return host-only data while the mock separately records the requested device."""
    if isinstance(shape[0], tuple):
        shape = shape[0]
    return msa.Tensor(np.empty(shape, dtype=np.float32), dtype=kwargs['dtype'])


class TestLinearDevice(unittest.TestCase):
    """Verify argument forwarding without executing CPU or meta initialization writes."""

    def test_device_dtype_forwarding(self):
        """
        Feature: Linear factory arguments.
        Description: Construct with default, string and object devices, optional dtype and both bias settings.
        Expectation: Weight and optional bias factories receive the exact requested device and dtype.
        """
        devices = (None, 'cpu', msa.device('cpu'), 'meta', msa.device('meta'), 'npu:1', msa.device('npu:1'))
        for device in devices:
            for dtype in (None, msa.float16, msa.float32):
                for bias in (False, True):
                    with self.subTest(device=device, dtype=dtype, bias=bias):
                        options = {} if device is None else {'device': device}
                        with patch.object(linear.ops, 'empty', side_effect=_host_empty) as factory, \
                                patch.object(linear.Linear, 'reset_parameters', autospec=True) as reset:
                            layer = linear.Linear(3, 2, bias=bias, dtype=dtype, **options)
                        expected = [call((2, 3), dtype=dtype, device=device)]
                        if bias:
                            expected.append(call(2, dtype=dtype, device=device))
                        self.assertEqual(factory.call_args_list, expected)
                        reset.assert_called_once_with(layer)
                        self.assertEqual(layer.bias is not None, bias)

    def test_host_and_meta_factory_metadata(self):
        """
        Feature: Linear construction on the requested device.
        Description: Use real CPU/meta factories with reset_parameters mocked, without any initialization writes.
        Expectation: Parameters have the requested device, dtype and shapes; meta data pointers remain zero.
        """
        # This isolates factory forwarding; it is not acceptance of meta initialization or Parameter.is_meta.
        for device in ('cpu', msa.device('cpu'), 'meta', msa.device('meta')):
            for dtype in (msa.float16, msa.float32):
                for bias in (False, True):
                    with self.subTest(device=device, dtype=dtype, bias=bias):
                        with patch.object(linear.Linear, 'reset_parameters'):
                            layer = linear.Linear(3, 2, bias=bias, dtype=dtype, device=device)
                        self.assertEqual(tuple(layer.weight.shape), (2, 3))
                        parameters = [layer.weight]
                        if bias:
                            self.assertEqual(tuple(layer.bias.shape), (2,))
                            parameters.append(layer.bias)
                        else:
                            self.assertIsNone(layer.bias)
                        for parameter in parameters:
                            self.assertEqual(str(parameter.device).lower(), str(device).lower())
                            self.assertEqual(parameter.dtype, dtype)
                            self.assertTrue(parameter.requires_grad)
                            if str(device) == 'meta':
                                self.assertEqual(parameter.data_ptr(), 0)

    def test_factory_error_propagates(self):
        """
        Feature: Linear factory failure handling.
        Description: Have the factory reject a requested device before initialization.
        Expectation: The same error propagates and reset_parameters is not entered.
        """
        error = ValueError('unsupported device')
        with patch.object(linear.ops, 'empty', side_effect=error) as factory, \
                patch.object(linear.Linear, 'reset_parameters') as reset:
            with self.assertRaises(ValueError) as caught:
                linear.Linear(3, 2, device='invalid-device')
        self.assertIs(caught.exception, error)
        factory.assert_called_once_with((2, 3), dtype=None, device='invalid-device')
        reset.assert_not_called()


class TestMetaUniformInit(unittest.TestCase):
    """Meta initialization must preserve metadata without allocating sample data."""

    def test_uniform_meta_preserves_identity_and_metadata(self):
        """
        Feature: Uniform initialization of meta tensors and Parameters.
        Description: Initialize scalar, empty and matrix tensors with float and integer dtypes on meta.
        Expectation: No samples are allocated; identity and metadata persist, and the version increases once.
        """
        for shape in ((), (0, 3), (2, 3)):
            for dtype in (msa.float16, msa.float32, msa.int32):
                for parameter in (False, True):
                    with self.subTest(shape=shape, dtype=dtype, parameter=parameter):
                        tensor = msa.empty(shape, device='meta', dtype=dtype)
                        if parameter:
                            tensor = msa.nn.Parameter(tensor, requires_grad=dtype != msa.int32)
                        requires_grad = tensor.requires_grad
                        version = tensor._version
                        with patch.object(msa.nn.init, 'initializer', side_effect=AssertionError('allocated samples')):
                            result = msa.nn.init.uniform_(tensor, -0.5, 0.5)
                        self.assertIs(result, tensor)
                        self.assertEqual(tensor._version, version + 1)
                        self.assertEqual(tensor.device.type, 'meta')
                        self.assertEqual(tuple(tensor.shape), shape)
                        self.assertEqual(tensor.dtype, dtype)
                        self.assertEqual(tensor.requires_grad, requires_grad)
                        self.assertIsNone(tensor.grad_fn)
                        self.assertEqual(tensor.data_ptr(), 0)

    def test_uniform_meta_argument_types_and_no_sampling_bounds(self):
        """
        Feature: Meta uniform initialization argument contracts.
        Description: Pass invalid argument types and numeric bounds that do not require meta sampling.
        Expectation: Bad types raise without changing versions; numeric bounds do not launch data kernels.
        """
        tensor = msa.empty((2, 3), device='meta')
        for kwargs in ({'a': 'bad'}, {'b': 1j}, {'generator': object()}):
            with self.subTest(kwargs=kwargs):
                version = tensor._version
                with self.assertRaises(TypeError):
                    msa.nn.init.uniform_(tensor, **kwargs)
                self.assertEqual(tensor._version, version)
        # Like the reference meta backend, no sampling-dependent bounds/dtype checks are executed.
        for a, b in ((2., 1.), (1., 1.), (float('nan'), 1.)):
            self.assertIs(msa.nn.init.uniform_(tensor, a, b), tensor)
        self.assertEqual(tensor.device.type, 'meta')
        self.assertEqual(tensor.data_ptr(), 0)

    def test_uniform_argument_errors_are_device_independent(self):
        """
        Feature: Uniform initialization argument diagnostics across devices.
        Description: Pass invalid bounds and generators to host and meta tensors.
        Expectation: Errors identify the parameter and type, before sampling or version changes.
        """
        for tensor in (msa.Tensor(np.zeros((2, 3), dtype=np.float32)), msa.empty((2, 3), device='meta')):
            for name, value in (('a', 'bad'), ('b', 1j), ('generator', object())):
                with self.subTest(device=tensor.device, argument=name):
                    version = tensor._version
                    with patch.object(msa.nn.init, 'initializer') as samples:
                        with self.assertRaises(TypeError) as caught:
                            msa.nn.init.uniform_(tensor, **{name: value})
                    self.assertIn("For 'uniform_'", str(caught.exception))
                    self.assertIn(f"'{name}'", str(caught.exception))
                    self.assertIn(str(type(value)), str(caught.exception))
                    samples.assert_not_called()
                    self.assertEqual(tensor._version, version)

    def test_linear_meta_real_initialization(self):
        """
        Feature: Linear meta construction with real reset_parameters.
        Description: Construct and reset Linear with both bias settings, without mocking its initialization.
        Expectation: Registered parameters stay on meta, no sample buffer is allocated, and versions advance.
        """
        for dtype in (msa.float16, msa.float32):
            for bias in (False, True):
                with self.subTest(dtype=dtype, bias=bias):
                    with patch.object(msa.nn.init, 'initializer', side_effect=AssertionError('allocated samples')):
                        layer = msa.nn.Linear(3, 2, device='meta', dtype=dtype, bias=bias)
                        parameters = list(layer.parameters())
                        versions = [parameter._version for parameter in parameters]
                        layer.reset_parameters()
                    self.assertEqual(len(parameters), 2 if bias else 1)
                    for parameter, version in zip(parameters, versions):
                        self.assertEqual(parameter.device.type, 'meta')
                        self.assertEqual(parameter.dtype, dtype)
                        self.assertTrue(parameter.requires_grad)
                        self.assertEqual(parameter.data_ptr(), 0)
                        self.assertEqual(parameter._version, version + 1)

    def test_kaiming_meta_keeps_validation(self):
        """
        Feature: Kaiming initialization validation on meta.
        Description: Initialize with an invalid fan mode, nonlinearity or tensor rank.
        Expectation: Existing validation errors are preserved before any initialization or version update.
        """
        for shape, kwargs in (((2, 3), {'mode': 'invalid'}), ((2, 3), {'nonlinearity': 'invalid'}), ((3,), {})):
            with self.subTest(shape=shape, kwargs=kwargs):
                tensor = msa.empty(shape, device='meta')
                version = tensor._version
                with self.assertRaises(ValueError):
                    msa.nn.init.kaiming_uniform_(tensor, **kwargs)
                self.assertEqual(tensor._version, version)


if __name__ == "__main__":
    unittest.main()
