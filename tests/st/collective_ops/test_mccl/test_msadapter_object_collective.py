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
"""Run with msrun and two or more CPU workers."""
import os

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa
from mindspore.msadapter import distributed as dist
from mindspore.ops.auto_generate.gen_ops_prim import dist_comm_all_gather_op
from tests.mark_utils import arg_mark


def _check_output_sizes(outputs, source):
    """Check eager and native CPU validation before entering the collective."""
    wrong_shape = list(outputs)
    # Equal element counts are insufficient for MCCL's shape contract.
    wrong_shape[1] = msa.zeros((2, 1), dtype=source.dtype)
    for async_op in (False, True):
        with pytest.raises(ValueError, match="tensor_list length must equal group size"):
            dist.all_gather(outputs[:-1], source, async_op=async_op)
        with pytest.raises(ValueError, match=r"tensor_list\[1\] must have the same shape"):
            dist.all_gather(wrong_shape, source, async_op=async_op)

    # Bypass Python validation to exercise the native guards, including a shorter output.
    group = ms.communication.GlobalComm.WORLD_COMM_GROUP
    with pytest.raises(ValueError, match="tensor_list length must equal rank_size"):
        dist_comm_all_gather_op(outputs[:-1], source, len(outputs), group, False)
        outputs[0].asnumpy()
    wrong_shape[1] = msa.zeros(1, dtype=source.dtype)
    with pytest.raises(ValueError, match=r"tensor_list\[1\] must have the same shape"):
        dist_comm_all_gather_op(wrong_shape, source, len(outputs), group, False)
        wrong_shape[1].asnumpy()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='allcards')
def test_cpu_all_gather_views():
    """
    Feature: CPU AllGather for distributed checkpoints.
    Description: Gather from sliced inputs into output views, then collect unequal objects.
    Expectation: Valid views preserve offsets. Invalid output counts, shapes and strides are rejected.
    """
    ms.set_device('CPU')
    if os.getenv('MS_ROLE') == 'MS_SCHED':
        ms.communication.init('mccl')
        return
    rank, size = int(os.environ['RANK_ID']), int(os.environ['MS_WORKER_NUM'])
    assert size >= 2
    dist.init_process_group('gloo', rank=rank, world_size=size)
    try:
        source = msa.tensor([0, rank + 1, 0], dtype=msa.int32)
        buffer = msa.zeros(size + 2, dtype=msa.int32)
        views = [buffer[i + 1:i + 2] for i in range(size)]
        dist.all_gather(views, source[1:2])
        np.testing.assert_array_equal(buffer.asnumpy(), [0, *range(1, size + 1), 0])

        source = msa.tensor([rank, -1, rank + 1], dtype=msa.int32)
        outputs = [msa.zeros(2, dtype=msa.int32) for _ in range(size)]
        dist.all_gather(outputs, source[::2])
        for i, output in enumerate(outputs):
            np.testing.assert_array_equal(output.asnumpy(), [i, i + 1])

        _check_output_sizes(outputs, source[:2])

        # A strided view in any position must fail before the collective writes to a copy.
        outputs[1] = msa.zeros(4, dtype=msa.int32)[1::2]
        for async_op in (False, True):
            with pytest.raises(ValueError, match=r"tensor_list\[1\] must be contiguous"):
                dist.all_gather(outputs, source[:2], async_op=async_op)

        # Exercise the native guard without the adapter's eager check.
        with pytest.raises(ValueError, match=r"tensor_list\[1\] must be contiguous"):
            ms.mint.distributed.all_gather(outputs, source[:2])
            outputs[1].asnumpy()

        plans = [None] * size
        dist.all_gather_object(plans, {'rank': rank, 'chunks': list(range(rank))})
        assert plans == [{'rank': i, 'chunks': list(range(i))} for i in range(size)]
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    test_cpu_all_gather_views()
