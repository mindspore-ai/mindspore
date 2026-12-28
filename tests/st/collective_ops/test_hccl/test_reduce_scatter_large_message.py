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
"""Test large-message HCCL reduce_scatter_tensor (2 cards).

Run with:
msrun --worker_num=2 --local_worker_num=2 --master_port=1129 --join=True \
  tests/st/collective_ops/test_hccl/test_reduce_scatter_large_message.py
"""

import os
import numpy as np
import pytest

from mindspore import Tensor, context
from mindspore import dtype as mstype
from mindspore.communication.management import init, get_rank, get_group_size
from mindspore.ops.communication import reduce_scatter_tensor, set_comm_ops_inplace

os.environ['HCCL_WHITELIST_DISABLE'] = str(1)
context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
init()


def test_hccl_reduce_scatter_tensor_large_message():
    """
    Feature: Large-message reduce_scatter_tensor.
    Description: Reduce-scatter full input >4 MiB across two ranks using sum reduction.
    Expectation: Output contains the summed per-rank slice instead of HCCL ret:6.
    """
    rank = get_rank()
    world_size = get_group_size()
    if world_size != 2:
        pytest.skip("large-message regression expects 2 workers")
    per_rank = 1024 * 1024  # bf16 output 2 MiB per rank, input 4 MiB total
    input_tensor = Tensor(np.full((world_size * per_rank,), rank + 1, dtype=np.float32), mstype.bfloat16)
    output_tensor = Tensor(np.zeros((per_rank,), dtype=np.float32), mstype.bfloat16)
    set_comm_ops_inplace(False)
    set_comm_ops_inplace(True)
    result = reduce_scatter_tensor(output_tensor, input_tensor, op="sum", async_op=False)
    if isinstance(result, tuple):
        result = result[0]
    expected = world_size * (world_size + 1) / 2
    assert result.shape == (per_rank,)
    assert np.allclose(result.asnumpy().astype(np.float32), expected)
