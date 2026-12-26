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
"""Meta view operations under an Ascend default device."""

import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.01)
def test_meta_shard_views_on_ascend():
    """
    Feature: Meta inputs to view operators.
    Description: Split meta tensors and flatten a shard with Ascend as the default device.
    Expectation: Views preserve meta placement, dtype and sizes without allocating Ascend storage.
    """
    ms.set_device('Ascend')
    source = msa.empty((16, 8), device="meta", dtype=msa.float32)
    shards = msa.chunk(source, 8, dim=0)
    assert len(shards) == 8
    for shard in shards:
        assert shard.is_meta and shard.shape == (2, 8)
    for flat in (shards[1].view(-1), ms.mint.reshape(shards[1], (16,))):
        assert flat.is_meta and flat.shape == (16,) and flat.dtype == source.dtype
    uneven = ms.mint.chunk(source, 3, 1)
    assert [part.shape for part in uneven] == [(16, 3), (16, 3), (16, 2)]
    assert all(part.is_meta for part in uneven)
