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
"""Arange placement and host sequence-boundary regression on an Ascend worker."""

import os

import numpy as np
import pytest
import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@pytest.fixture(name='ascend_device', scope='module')
def configure_ascend_device():
    """Select the assigned card before any device execution."""
    device_id = int(os.environ.get('DEVICE_ID', '0'))
    ms.set_device('Ascend', device_id)
    return f'npu:{device_id}'


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
@pytest.mark.parametrize('kind', ['cpu', 'npu', 'default', 'meta'])
def test_arange_device_values(kind, ascend_device):
    """
    Feature: Arange explicit and default placement.
    Description: Create sequences on CPU, the assigned Ascend card and meta while the default target is Ascend.
    Expectation: Shape, dtype and placement match the request, real values are correct and context is restored.
    """
    before = ms.get_current_device()
    requested = {'cpu': 'cpu', 'npu': ascend_device, 'default': None, 'meta': 'meta'}[kind]
    for device in (requested, msa.device(requested)) if requested is not None else (None,):
        result = msa.arange(1, 7, 2, dtype=msa.int64, device=device)
        expected = 'npu' if kind in ('npu', 'default') else kind
        assert result.device.type.lower() == expected
        if expected == 'npu':
            assert result.device.index == before.device_id
        assert tuple(result.shape) == (3,)
        assert result.dtype == msa.int64
        assert not result.requires_grad
        assert ms.get_current_device() == before
        if kind != 'meta':
            np.testing.assert_array_equal(result.asnumpy(), [1, 3, 5])
        else:
            assert result.is_meta


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
def test_arange_host_sequence_boundaries(ascend_device):
    """
    Feature: Host input sequence boundaries during Ascend training.
    Description: Create CPU indices using input.device and select EOD positions without a placement workaround.
    Expectation: Both tensors stay on CPU, boundaries are [1, 3], and the active Ascend device is unchanged.
    """
    assert str(msa.device(ascend_device)).startswith('npu:')
    before = ms.get_current_device()
    with msa.device('cpu'):
        tokens = msa.tensor([4, 2, 7, 2], dtype=msa.int64)
    indices = msa.arange(4, dtype=tokens.dtype, device=tokens.device)
    assert indices.device.type.lower() == 'cpu'
    selected = indices[tokens == 2]
    np.testing.assert_array_equal(selected.asnumpy(), [1, 3])
    assert ms.get_current_device() == before


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
def test_arange_float_and_error_restore(ascend_device):
    """
    Feature: Arange range and gradient metadata on an explicit device.
    Description: Create descending floating values and then request an invalid zero step.
    Expectation: Values, dtype and requires_grad persist, and errors do not leak the temporary device scope.
    """
    before = ms.get_current_device()
    result = msa.arange(2.0, 0.0, -0.5, device=ascend_device, dtype=msa.float32, requires_grad=True)
    np.testing.assert_array_equal(result.asnumpy(), [2.0, 1.5, 1.0, 0.5])
    assert result.dtype == msa.float32
    assert result.requires_grad
    with pytest.raises((ValueError, RuntimeError), match="[Ss]tep"):
        msa.arange(0, 4, 0, device='cpu')
    assert ms.get_current_device() == before
