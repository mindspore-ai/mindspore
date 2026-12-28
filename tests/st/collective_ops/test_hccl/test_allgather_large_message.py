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
"""Test large-message HCCL all_gather_into_tensor (2 cards).

Run with:
msrun --worker_num=2 --local_worker_num=2 --master_port=1128 --join=True \
  tests/st/collective_ops/test_hccl/test_allgather_large_message.py
"""

import os
import numpy as np
import pytest

from mindspore import Tensor, context
from mindspore import dtype as mstype
from mindspore.communication.management import init, get_rank, get_group_size
from mindspore.ops.communication import all_gather_into_tensor, set_comm_ops_inplace

os.environ['HCCL_WHITELIST_DISABLE'] = str(1)
context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
init()


def test_hccl_all_gather_into_tensor_large_message():
    """
    Feature: Large-message all_gather_into_tensor.
    Description: Gather 4 MiB bf16 input per rank, exceeding the HCCL concurrent channel switch.
    Expectation: Returns rank-major gathered output with each rank's distinct value.
    """
    rank = get_rank()
    world_size = get_group_size()
    if world_size != 2:
        pytest.skip("large-message regression expects 2 workers")
    numel = 2 * 1024 * 1024  # 4 MiB per rank in bfloat16
    input_tensor = Tensor(np.full((numel,), rank + 1, dtype=np.float32), mstype.bfloat16)
    set_comm_ops_inplace(False)
    output, handle = all_gather_into_tensor(None, input_tensor, async_op=True)
    handle.wait()
    result = output.asnumpy()
    assert result.shape == (world_size * numel,)
    for source_rank in range(world_size):
        block = result[source_rank * numel:(source_rank + 1) * numel]
        assert np.allclose(block, np.full((numel,), source_rank + 1, dtype=np.float32))
