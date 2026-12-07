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
"""Ascend data replacement and gradient regressions for native Parameter meta state."""

import numpy as np
import pytest
import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
def test_parameter_meta_tracks_native_data_replacement():
    """
    Feature: Parameter meta state follows native data.
    Description: Replace meta storage with a real Ascend tensor through the native data update, then restore meta.
    Expectation: Identity and registration are preserved while is_meta follows the actual device and pointer.
    """
    meta = msa.empty((2, 3), device='meta', dtype=msa.float32)
    parameter = msa.nn.Parameter(meta)
    module = msa.nn.Module()
    module.register_parameter('weight', parameter)
    module.register_parameter('tied_weight', parameter)
    assert parameter.is_meta
    assert parameter.data_ptr() == 0
    values = np.arange(6, dtype=np.float32).reshape(2, 3)
    actual = msa.Tensor(values).to('npu')
    # Exercise the native storage replacement, not the separately tracked Adapter .data setter.
    parameter._update_data(actual)  # pylint: disable=protected-access
    ms.runtime.synchronize()
    assert not parameter.is_meta
    assert str(parameter.device) == str(actual.device)
    assert parameter.data_ptr() == actual.data_ptr() != 0
    np.testing.assert_array_equal(parameter.asnumpy(), values)
    assert module.weight is module.tied_weight is parameter
    parameter._update_data(meta)  # pylint: disable=protected-access
    assert parameter.is_meta
    assert str(parameter.device) == 'meta'
    assert parameter.data_ptr() == 0
    assert module.weight is parameter


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
def test_non_meta_parameter_gradient():
    """
    Feature: Ordinary Ascend Parameter gradients.
    Description: Backpropagate through a non-meta Parameter constructed from Ascend data.
    Expectation: The parameter remains non-meta and obtains the analytical gradient.
    """
    values = np.array([1., 2., 3.], dtype=np.float32)
    parameter = msa.nn.Parameter(msa.Tensor(values).to('npu'))
    assert not parameter.is_meta
    (parameter * parameter).sum().backward()
    ms.runtime.synchronize()
    np.testing.assert_array_equal(parameter.grad.asnumpy(), 2 * values)
    assert not parameter.is_meta
