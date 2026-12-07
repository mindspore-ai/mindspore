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
"""Run with msrun and at least two Ascend workers; no CPU collective execution."""

import os

import numpy as np
import mindspore as ms
from mindspore import msadapter as msa
from msadapter import distributed as dist
from tests.mark_utils import arg_mark


def _check_collectives(group, count, rank_value):
    """Check real outputs, Work completion and group-size-dependent averaging."""
    total = count * (count + 1) / 2 if count > 1 else rank_value
    for dtype in (msa.float32, msa.float16):
        for op, expected in ((dist.ReduceOp.SUM, total), (dist.ReduceOp.AVG, total / count)):
            for asynchronous in (False, True):
                value = msa.full((count * 4,), float(rank_value), dtype=dtype).to('npu')
                work = dist.all_reduce(value, op=op, group=group, async_op=asynchronous)
                if asynchronous:
                    assert work is not None
                    work.wait()
                else:
                    assert work is None
                np.testing.assert_allclose(value.asnumpy(), expected, rtol=1e-3, atol=1e-3)
                value = msa.full((count * 4,), float(rank_value), dtype=dtype).to('npu')
                output = msa.empty((4,), dtype=dtype).to('npu')
                work = dist.reduce_scatter_tensor(output, value, op=op, group=group, async_op=asynchronous)
                if asynchronous:
                    assert work is not None
                    work.wait()
                else:
                    assert work is None
                np.testing.assert_allclose(output.asnumpy(), expected, rtol=1e-3, atol=1e-3)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='allcards', mem_peak=0.1)
def test_msadapter_sum_avg_collectives():
    """
    Feature: Adapter SUM and AVG reduction on Ascend.
    Description: Use different rank inputs with FP32/FP16, sync/async and world/singleton groups.
    Expectation: SUM and AVG produce distinct correct values and asynchronous work completes.
    """
    # msrun assigns each worker a local DEVICE_ID before launching it.
    if 'DEVICE_ID' not in os.environ:
        raise RuntimeError('Launch this test with msrun so each worker has a local DEVICE_ID')
    ms.set_device('Ascend', int(os.environ['DEVICE_ID']))
    dist.init_process_group('hccl')
    try:
        size, rank = dist.get_world_size(), dist.get_rank()
        assert size >= 2, 'Launch with at least two Ascend workers'
        _check_collectives(None, size, rank + 1)
        singleton = dist.new_group(ranks=[0], backend='hccl')
        if rank == 0:
            _check_collectives(singleton, 1, 1)
        dist.barrier()
    finally:
        # The native default-group teardown finalizes all groups, including singleton.
        dist.destroy_process_group()


if __name__ == '__main__':
    test_msadapter_sum_avg_collectives()
