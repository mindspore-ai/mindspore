# Copyright 2023 Huawei Technologies Co., Ltd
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
"""
Gradient computation utilities for MindSpore testing.

This module provides various gradient computation classes and utility functions
for testing MindSpore operations. It includes classes for computing gradients
with respect to different inputs and parameters, as well as utility functions
for numerical comparison.

Classes:
    _Grad: Base gradient computation class
    GradOfFirstInput: Gradient computation for the first input only
    GradOfAllInputs: Gradient computation for all inputs
    GradOfAllParams: Gradient computation for all parameters
    GradOfAllInputsAndParams: Gradient computation for all inputs and parameters
    GradOfDefault: Default gradient computation
    HighGrad: High-order gradient computation

Functions:
    allclose_nparray: Compare numpy arrays with tolerance
    _count_unequal_element: Count unequal elements between arrays
"""
import time
import os
import stat
from mindspore.nn import Cell
from mindspore.ops.composite import GradOperation
from mindspore.common import ParameterTuple
import numpy as np


class _Grad(Cell):
    """
    Base gradient computation class.

    This class provides the foundation for gradient computation operations
    in MindSpore. It handles both input gradients and parameter gradients
    with support for dynamic shapes and performance monitoring.

    Args:
        grad: Gradient operation to be applied
        network: The network for which gradients are computed
        wrt_params (bool): Whether to compute gradients with respect to
            parameters (default: False)
        real_inputs_count (int, optional): Number of real inputs when
            using dynamic shapes (default: None)
    """

    def __init__(self, grad, network, wrt_params=False, real_inputs_count=None):
        super().__init__()
        self.network = network
        self.grad = grad
        self.sens_param = self.grad.sens_param
        self.wrt_params = wrt_params
        self.real_inputs_count = real_inputs_count
        if self.wrt_params:
            self.params = ParameterTuple(self.network.trainable_params())

    def __call__(self, *inputs):
        """
        Call the gradient computation with performance monitoring.

        Args:
            *inputs: Variable number of input tensors

        Returns:
            The computed gradients
        """
        if self.sens_param and self._dynamic_shape_inputs is not None:
            # not support dynamic shape sens
            if self.real_inputs_count is None:
                dyn_inputs = self._dynamic_shape_inputs[:-1]
                real_sens = inputs[-1:]
            else:
                idx = self.real_inputs_count
                dyn_inputs = self._dynamic_shape_inputs[:idx]
                real_sens = inputs[idx:]
            static_sens = list(dyn_inputs) + list(real_sens)
            super().set_inputs(*static_sens)

        a = time.perf_counter()
        out = super().__call__(*inputs)
        b = time.perf_counter()
        if os.environ.get("perf") == '1':
            phase = os.environ.get("PHASE")
            flags = os.O_WRONLY | os.O_CREAT
            modes = stat.S_IWUSR | stat.S_IRUSR
            with os.fdopen(os.open(phase, flags, modes), 'w') as f:
                f.write(str(b - a))
        return out

    def construct(self, *inputs):
        """
        Construct method for gradient computation.

        Args:
            *inputs: Variable number of input tensors

        Returns:
            The computed gradients
        """
        if self.wrt_params:
            if self.real_inputs_count is None or self.sens_param is False:
                return self.grad(self.network, self.params)(*inputs)
            real_inputs = inputs[:self.real_inputs_count]
            sense_param_inputs = inputs[self.real_inputs_count:]
            return self.grad(self.network, self.params)(*real_inputs, sense_param_inputs)
        if self.real_inputs_count is None or self.sens_param is False:
            return self.grad(self.network)(*inputs)
        real_inputs = inputs[:self.real_inputs_count]
        sense_param_inputs = inputs[self.real_inputs_count:]
        return self.grad(self.network)(*real_inputs, sense_param_inputs)


class GradOfFirstInput(_Grad):
    """
    Gradient computation for the first input only.

    This class computes gradients with respect to only the first input
    of the network, ignoring all other inputs.

    Args:
        network: The network for which gradients are computed
        sens_param (bool): Whether to use sensitivity parameter
            (default: True)
        real_inputs_count (int, optional): Number of real inputs when
            using dynamic shapes (default: None)
    """

    def __init__(self, network, sens_param=True, real_inputs_count=None):
        super().__init__(grad=GradOperation(sens_param=sens_param),
                         network=network, real_inputs_count=real_inputs_count)


class GradOfAllInputs(_Grad):
    """
    Gradient computation for all inputs.

    This class computes gradients with respect to all inputs of the network.

    Args:
        network: The network for which gradients are computed
        sens_param (bool): Whether to use sensitivity parameter
            (default: True)
        real_inputs_count (int, optional): Number of real inputs when
            using dynamic shapes (default: None)
    """

    def __init__(self, network, sens_param=True, real_inputs_count=None):
        super().__init__(grad=GradOperation(get_all=True, sens_param=sens_param),
                         network=network, real_inputs_count=real_inputs_count)


class GradOfAllParams(_Grad):
    """
    Gradient computation for all parameters.

    This class computes gradients with respect to all parameters of the network.

    Args:
        network: The network for which gradients are computed
        sens_param (bool): Whether to use sensitivity parameter
            (default: True)
        real_inputs_count (int, optional): Number of real inputs when
            using dynamic shapes (default: None)
    """

    def __init__(self, network, sens_param=True, real_inputs_count=None):
        super().__init__(grad=GradOperation(get_by_list=True, sens_param=sens_param),
                         network=network, wrt_params=True, real_inputs_count=real_inputs_count)


class GradOfAllInputsAndParams(_Grad):
    """
    get grads of all inputs and params
    """
    def __init__(self, network, sens_param=True, real_inputs_count=None):
        super().__init__(grad=GradOperation(get_all=True, get_by_list=True,
                                            sens_param=sens_param),
                         network=network, wrt_params=True, real_inputs_count=real_inputs_count)


class GradOfDefault(_Grad):
    """
    get default grad
    """

    def __init__(self, network, sens_param=False, real_inputs_count=None):
        super().__init__(grad=GradOperation(get_all=False, get_by_list=False,
                                            sens_param=sens_param),
                         network=network, wrt_params=False, real_inputs_count=real_inputs_count)


class HighGrad(Cell):
    """
    get any order of grad
    """
    def __init__(self, network, grad_list, sens_param=False, real_inputs_count=None):
        super().__init__()
        self.grads = [network,]
        for i in range(len(grad_list)-1):
            grad = grad_list[i](self.grads[i], sens_param=False)
            self.grads.append(grad)
        self.final_grad = grad_list[-1](self.grads[-1],
                                        sens_param=sens_param, real_inputs_count=real_inputs_count)

    def construct(self, *inputs):
        return self.final_grad(*inputs)


def _count_unequal_element(data_expected, data_me, rtol, atol):
    assert data_expected.shape == data_me.shape
    total_count = len(data_expected.flatten())
    error = np.abs(data_expected - data_me)
    greater = np.greater(error, atol + np.abs(data_me) * rtol)
    loss_count = np.count_nonzero(greater)
    assert (loss_count / total_count) < rtol, \
        "\ndata_expected_std:{0}\ndata_me_error:{1}\nloss:{2}". \
            format(data_expected[greater], data_me[greater], error[greater])


def allclose_nparray(data_expected, data_me, rtol, atol, equal_nan=True):
    """
    Compare numpy arrays with tolerance.

    This function compares two numpy arrays with specified tolerance values.
    It handles NaN values and provides detailed error information when
    arrays are not close enough.

    Args:
        data_expected: Expected numpy array
        data_me: Actual numpy array to compare
        rtol: Relative tolerance
        atol: Absolute tolerance
        equal_nan (bool): Whether to treat NaN values as equal
            (default: True)

    Raises:
        AssertionError: If arrays are not close enough within tolerance
    """
    if np.any(np.isnan(data_expected)) or np.any(np.isnan(data_me)):
        assert np.allclose(data_expected, data_me, rtol, atol, equal_nan=equal_nan)
    elif not np.allclose(data_expected, data_me, rtol, atol, equal_nan=equal_nan):
        _count_unequal_element(data_expected, data_me, rtol, atol)
    else:
        assert np.array(data_expected).shape == np.array(data_me).shape
