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
"""KDA state maps for context parallelism on Ascend."""
import os

import numpy as np
import pytest

from tests.mark_utils import arg_mark


@pytest.fixture(name="backend", scope="module")
def _backend():
    import mindspore as ms
    import msadapter as torch
    from fla_npu.ops import ascendc

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", int(os.environ.get("DEVICE_ID", "0")))
    return torch, ascendc


def _tensor(torch, data, dtype):
    return torch.tensor(data, dtype=dtype).npu()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=256.0)
@pytest.mark.parametrize("backward", [False, True])
def test_kda_state_subinterval(backend, backward):
    """
    Feature: KDA state summaries for packed sequences.
    Description: Exclude the first chunk and use zero decay logits and zero weights in the selected chunk.
    Expectation: The linear map is identity and the constant is the selected outer product.
    """
    torch, ops = backend
    keys = np.zeros((1, 2, 128, 128), dtype=np.float32)
    values = np.zeros_like(keys)
    keys[:, :, (0, 64), 3] = 2
    values[:, :, 0, 5] = 16
    values[:, :, 64, 5] = 4
    k = _tensor(torch, keys, torch.bfloat16)
    u = _tensor(torch, values, torch.bfloat16)
    w = torch.zeros_like(k)
    gate = torch.zeros_like(k, dtype=torch.bfloat16 if backward else torch.float32)
    expected = np.zeros((2, 128, 256), dtype=np.float32)
    expected[:, :, 128:] = np.eye(128)
    if backward:
        out = ops.pre_process_bwd_kernel_merged(k, k, w, u, w, 0.5, 64, gk=gate, cu_seqlens=[64, 128])
        expected[:, 3, 5] = 4
    else:
        out = ops.pre_process_fwd_kernel_merged(k, w, u, gk=gate, cu_seqlens=[64, 128])
        expected[:, 3, 5] = 8
        expected = expected[None]
    assert out.dtype == torch.float32
    np.testing.assert_array_equal(out.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=256.0)
@pytest.mark.parametrize("forward,rank", [(True, 2), (False, 0)])
@pytest.mark.parametrize("value_first", [False, True])
def test_kda_state_merge_in_place(backend, forward, rank, value_first):
    """
    Feature: Merge two state maps before or after the receiving rank.
    Description: Apply asymmetric constants and a non-unit linear map. Ignore the function return value.
    Expectation: h contains the composed map in the requested orientation, excluding the receiver.
    """
    torch, ops = backend
    packed = np.zeros((3, 2, 128, 256), dtype=np.float32)
    packed[:, :, 3, 5] = np.array([1, 4, 16])[:, None]
    packed[:, :, :, 128:] = np.eye(128) * 2
    h = _tensor(torch, np.full((2, 128, 128), -1, dtype=np.float32), torch.float32)
    maps = _tensor(torch, packed, torch.float32)
    ops.merge_fwd_bwd_kernel(h, maps, 2, rank, forward=forward, state_v_first=value_first)
    expected = np.zeros((2, 128, 128), dtype=np.float32)
    expected[:, 3, 5] = 6 if forward else 36
    np.testing.assert_array_equal(h.asnumpy(), expected.swapaxes(-1, -2) if value_first else expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=256.0)
def test_kda_state_invalid_arguments(backend):
    """
    Feature: KDA state input validation.
    Description: Pass ambiguous gates, invalid windows, a bad rank interval and incompatible output storage.
    Expectation: Each call fails before launching a kernel.
    """
    torch, ops = backend
    k = _tensor(torch, np.zeros((1, 2, 64, 128), dtype=np.float32), torch.bfloat16)
    gate = k.float()
    with pytest.raises(ValueError, match="exactly one"):
        ops.pre_process_fwd_kernel_merged(k, k, k, g=k, gk=gate, cu_seqlens=[0, 64])
    with pytest.raises(ValueError, match="increasing"):
        ops.pre_process_fwd_kernel_merged(k, k, k, gk=gate, cu_seqlens=[32, 32])
    with pytest.raises(ValueError, match="exactly one"):
        ops.pre_process_bwd_kernel_merged(k, k, k, k, k, 1.0, 64, gk=k, cu_seqlens=[0, 32, 64])
    maps = _tensor(torch, np.zeros((2, 2, 128, 256), dtype=np.float32), torch.float32)
    h = _tensor(torch, np.zeros((2, 128, 128), dtype=np.float32), torch.float32)
    with pytest.raises(ValueError, match="rank"):
        ops.merge_fwd_bwd_kernel(h, maps, 1, 0)
    with pytest.raises(ValueError, match="contiguous"):
        ops.merge_fwd_bwd_kernel(h.transpose(-2, -1), maps, 1, 1)
