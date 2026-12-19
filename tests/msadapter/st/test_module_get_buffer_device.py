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
"""Ascend buffer lookup for Router and RoPE-style derived state."""

import os

import numpy as np
import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard')
def test_get_buffer_keeps_npu_identity_and_nested_state():
    """
    Feature: Module.get_buffer on real Ascend buffers.
    Description: Query nested Router counters, shared RoPE frequencies and a None placeholder.
    Expectation: Lookup preserves object, pointer, device, values and state_dict persistence without copies.
    """
    device_id = int(os.environ.get('DEVICE_ID', '0'))
    ms.set_device('Ascend', device_id)
    ms.set_context(mode=ms.PYNATIVE_MODE)
    root = msa.nn.Module()
    root.router = msa.nn.Module()
    root.rope = msa.nn.Module()
    counters = msa.tensor([0, 2], dtype=msa.int64).to(f'npu:{device_id}')
    frequencies = msa.tensor([1., 0.5], dtype=msa.float32).to(f'npu:{device_id}')
    assert counters.device == msa.device('npu', device_id)
    assert frequencies.device == msa.device('npu', device_id)
    root.router.register_buffer('tokens_per_expert', counters, persistent=False)
    root.rope.register_buffer('inv_freq', frequencies, persistent=False)
    root.rope.register_buffer('original_inv_freq', frequencies)
    root.rope.register_buffer('placeholder', None)
    ms.runtime.synchronize()
    for name, value in (('router.tokens_per_expert', counters), ('rope.inv_freq', frequencies),
                        ('rope.original_inv_freq', frequencies)):
        pointer = value.data_ptr()
        result = root.get_buffer(name)
        assert result is value
        assert result.data_ptr() == pointer
        assert result.device == msa.device('npu', device_id)
    assert root.get_buffer('rope.placeholder') is None
    assert set(root.state_dict(keep_vars=True)) == {'rope.original_inv_freq'}
    np.testing.assert_array_equal(counters.asnumpy(), [0, 2])
    np.testing.assert_array_equal(frequencies.asnumpy(), [1., 0.5])
