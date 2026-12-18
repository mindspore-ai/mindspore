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
"""Run with msrun and at least two Ascend workers."""

import os

import numpy as np
import mindspore as ms
from mindspore import msadapter as msa
from mindspore.msadapter import distributed as dist
from mindspore.msadapter.distributed.distributed_c10d import _get_process_group_name
from mindspore.ops.auto_generate.gen_ops_prim import dist_comm_barrier_op
from tests.mark_utils import arg_mark


def _check_barrier(group):
    """Cover public Work semantics and the native device scratch buffer."""
    for asynchronous in (False, True):
        work = dist.barrier(group=group, async_op=asynchronous)
        if asynchronous:
            assert work is not None
            work.wait()
        else:
            assert work is None
        ms.runtime.synchronize()

        output, handle = dist_comm_barrier_op(_get_process_group_name(group), asynchronous)
        handle.wait()
        ms.runtime.synchronize()
        assert output.device.type == 'npu'
        assert output.dtype == msa.float32
        assert output.shape == ()
        np.testing.assert_array_equal(output.asnumpy(), np.array(0, dtype=np.float32))


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='allcards', mem_peak=0.1)
def test_msadapter_barrier_device_buffer():
    """
    Feature: Ascend barrier device buffer and completion semantics.
    Description: Run barrier first, then sync/async world and singleton-group barriers repeatedly.
    Expectation: Barriers complete with a zero FP32 NPU scalar and preserve subsequent collectives.
    """
    if 'DEVICE_ID' not in os.environ:
        raise RuntimeError('Launch with msrun so each worker has a local DEVICE_ID')
    ms.set_device('Ascend', int(os.environ['DEVICE_ID']))
    dist.init_process_group('hccl')
    try:
        # Do not warm up with a tensor collective: barrier must work as the first operation.
        assert dist.barrier() is None
        size, rank = dist.get_world_size(), dist.get_rank()
        assert size >= 2, 'Launch with at least two Ascend workers'
        for _ in range(3):
            _check_barrier(dist.group.WORLD)
        singleton = dist.new_group(ranks=[0], backend='hccl')
        if rank == 0:
            _check_barrier(singleton)
        dist.barrier()
        value = msa.full((1,), float(rank + 1), device='npu', dtype=msa.float32)
        dist.all_reduce(value)
        np.testing.assert_array_equal(value.asnumpy(), [size * (size + 1) / 2])
        del value
        _check_barrier(dist.group.WORLD)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    test_msadapter_barrier_device_buffer()
