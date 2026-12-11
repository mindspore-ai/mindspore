# Copyright 2025 Huawei Technologies Co., Ltd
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
Test utilities module for MindSpore operations testing.

This module provides various gradient computation utilities and testing tools
for comparing PyTorch and MindSpore implementations. It includes gradient
classes for different input scenarios and utility functions for numerical
comparison.

Classes:
    GradOfFirstInput: Gradient computation for the first input only
    GradOfAllInputs: Gradient computation for all inputs
    GradOfAllInputsAndParams: Gradient computation for all inputs and
        parameters
    GradOfAllParams: Gradient computation for all parameters only
    HighGrad: High-order gradient computation
    GradOfDefault: Default gradient computation

Functions:
    allclose_nparray: Compare numpy arrays with tolerance
"""

from tests.utils.grad import (GradOfFirstInput, GradOfAllInputs,
                              GradOfAllInputsAndParams, GradOfAllParams,
                              HighGrad, GradOfDefault, allclose_nparray)
__all__ = ['GradOfFirstInput', 'GradOfAllInputs', 'GradOfAllInputsAndParams',
           'GradOfAllParams', 'HighGrad', 'GradOfDefault', 'allclose_nparray']
