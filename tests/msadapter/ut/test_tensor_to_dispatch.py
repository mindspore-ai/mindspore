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
"""Tensor.to exposes actual copies once through the Torch dispatch protocol."""

import numpy as np

import mindspore as ms
from mindspore import msadapter as msa


def _input(values=(2., 3.), dtype=msa.float32):
    return msa.tensor(values, dtype=dtype, device="cpu")


def _assert_values(tensor, values):
    # Consuming the result also makes callback assertions valid in asynchronous mode.
    np.testing.assert_array_equal(ms.Tensor.asnumpy(tensor), values)


def test_cpu_reuses_transposed_cpu_storage():
    """
    Feature: Tensor.cpu on CPU views
    Description: Call cpu(non_blocking=True) on a transposed view and backpropagate its sum.
    Expectation: The result keeps the view pointer and strides, and the source receives unit gradients.
    """
    source = _input([[1., 2., 3.], [4., 5., 6.]]).requires_grad_()
    view = source.transpose(0, 1)
    result = view.cpu(non_blocking=True)
    assert result.device.type == "cpu"
    assert result.stride() == view.stride()
    assert result.data_ptr() == view.data_ptr()
    result.sum().backward()
    _assert_values(source.grad, np.ones((2, 3), np.float32))
