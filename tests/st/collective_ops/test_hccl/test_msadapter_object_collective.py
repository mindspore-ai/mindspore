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
"""Run with msrun and at least two Ascend workers; no barrier workaround is needed."""

import os

import mindspore as ms
from mindspore.msadapter import distributed as dist
from tests.mark_utils import arg_mark


def _payload(rank, variant):
    """Generate deterministic objects with equal and unequal serialized lengths."""
    if variant == 0:
        return {'rank': rank}
    if variant == 1:
        return None if rank == 0 else {'text': 'x' * (4097 + rank), 'empty': []}
    return {'rank': rank, 'nested': [(), {}, [], True, '中文', bytes(range(256)) * (rank + 1)]}


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='allcards', mem_peak=0.1)
def test_msadapter_object_collective_device():
    """
    Feature: Ascend object collective serialization and device consistency.
    Description: Gather equal/unequal nested objects, exercise a subgroup and broadcast on the same backend.
    Expectation: Every rank reconstructs exact objects without CPU/NPU device mismatch or nonmember mutation.
    """
    if 'DEVICE_ID' not in os.environ:
        raise RuntimeError('Launch with msrun so each worker has a local DEVICE_ID')
    ms.set_device('Ascend', int(os.environ['DEVICE_ID']))
    dist.init_process_group('hccl')
    try:
        size, rank = dist.get_world_size(), dist.get_rank()
        assert size >= 2, 'Launch with at least two Ascend workers'
        for variant in range(3):
            output = [None] * size
            assert dist.all_gather_object(output, _payload(rank, variant)) is None
            assert output == [_payload(index, variant) for index in range(size)]
        singleton = dist.new_group(ranks=[1], backend='hccl')
        output = ['unchanged']
        dist.all_gather_object(output, _payload(rank, 2), group=singleton)
        assert output == ([_payload(1, 2)] if rank == 1 else ['unchanged'])
        # The serializer is shared with broadcast_object_list; verify its explicit-device caller too.
        objects = [_payload(0, 2), None] if rank == 0 else [None, None]
        dist.broadcast_object_list(objects, src=0)
        assert objects == [_payload(0, 2), None]
        # Match both wire dtypes on the shared serializer's point-to-point path.
        if rank == 0:
            dist.send_object_list([_payload(0, 2), None], dst=1)
        elif rank == 1:
            received = [None, None]
            assert dist.recv_object_list(received, src=0) == 0
            assert received == [_payload(0, 2), None]
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    test_msadapter_object_collective_device()
