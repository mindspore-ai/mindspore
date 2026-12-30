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
"""Ascend C state operations for context-parallel KDA."""
from .chunk_fwd_h import _host_ints


def _validate_summary_shapes(inputs, backward):
    """Check packed query, key and value shapes and return the shared value shape."""
    shape = tuple(inputs[0].shape)
    if len(shape) != 4 or shape[0] != 1 or shape[1] <= 0 or shape[3] != 128:
        raise ValueError("Expected packed keys with shape [1, HK, T, 128].")
    if backward and tuple(inputs[1].shape) != shape:
        raise ValueError("Query and key shapes must match.")
    values = inputs[2:] if backward else inputs[1:]
    target = tuple(values[0].shape)
    if (len(target) != 4 or target[0] != 1 or target[2:] != shape[2:] or target[1] <= 0 or
            target[1] % shape[1] or any(tuple(x.shape) != target for x in values)):
        raise ValueError("Expected value tensors with shape [1, HV, T, 128] and HV divisible by HK.")
    return target


def _summary(inputs, g, gk, cu_seqlens, chunk_size, backward, scale):
    """Validate the gate and packed intervals, then compute forward or backward KDA state maps."""
    from mindspore.msa_thirdparty._extension import load_extension

    if (g is None) == (gk is None):
        raise ValueError("Specify exactly one of g and gk.")
    if chunk_size != 64 and (backward or chunk_size is not None):
        raise ValueError("Only chunk_size=64 is supported.")
    target = _validate_summary_shapes(inputs, backward)
    gate = g if gk is None else gk
    if tuple(gate.shape) != (target[:-1] if gk is None else target):
        raise ValueError("Expected g with shape [1, HV, T] or gk with shape [1, HV, T, 128].")
    offsets = _host_ints(cu_seqlens)
    if not offsets or len(offsets) < 2 or (backward and len(offsets) != 2):
        raise ValueError("Expected at least one packed interval for forward and exactly one for backward.")
    if offsets[0] < 0 or offsets[-1] > target[2] or any(a >= b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("cu_seqlens must be strictly increasing within [0, T].")
    tensors = [tensor.contiguous() for tensor in (*inputs, gate)]
    return load_extension().fla_npu.kda_state_summary(tensors, offsets, backward, gk is not None, float(scale))


def pre_process_fwd_kernel_merged(k, w, u, g=None, *, gk=None, bg=None, v=None, cu_seqlens=None, chunk_size=64):
    """Return one FP32 [HV, 128, 256] affine state map per packed forward interval.

    Use BF16 keys, weights and values in [1, H, T, 128] layout. Pass a scalar gate g or a key-wise gate gk.
    Offsets refer to the original token axis, so a window can start after token zero or end before T.
    """
    if bg is not None or v is not None:
        raise NotImplementedError("DPLR inputs bg and v are unsupported.")
    return _summary((k, w, u), g, gk, cu_seqlens, chunk_size, False, 1.0)


def pre_process_bwd_kernel_merged(q, k, w, d_o, dv, scale, chunk_size, *, g=None, gk=None, cu_seqlens=None):
    """Return the FP32 [HV, 128, 256] reverse affine map for one packed interval.

    Pass two offsets and exactly one gate. The last axis holds the local gradient followed by the linear map.
    """
    return _summary((q, k, w, d_o, dv), g, gk, cu_seqlens, chunk_size, True, scale)


def merge_fwd_bwd_kernel(h, ag_hm, pre_or_post_num_ranks, rank, *, forward=True, state_v_first=False):
    """Compose the gathered prefix or suffix maps and write the incoming state into h in place."""
    from mindspore.msa_thirdparty._extension import load_extension

    shape = tuple(ag_hm.shape)
    if (len(shape) != 4 or shape[2:] != (128, 256) or not 1 <= shape[0] <= 1024 or not 1 <= shape[1] <= 256):
        raise ValueError("Expected [S, HV, 128, 256] with 1 <= S <= 1024 and 1 <= HV <= 256.")
    if tuple(h.shape) != (shape[1], 128, 128) or h.dtype != ag_hm.dtype or not h.is_contiguous():
        raise ValueError("h must be contiguous [HV, 128, 128] with the same dtype as ag_hm.")
    count = int(pre_or_post_num_ranks)
    rank = int(rank)
    if not 0 <= rank < shape[0] or not 1 <= count <= shape[0]:
        raise ValueError("Invalid rank or number of state maps.")
    available = rank if forward else shape[0] - 1 - rank
    if shape[0] > 1 and count > available:
        raise ValueError("Not enough ranks in the requested direction.")
    result = load_extension().fla_npu.kda_state_merge(
        ag_hm.contiguous(), count, rank, bool(forward), bool(state_v_first))
    h.copy_(result)
    return h


npu_pre_process_fwd_kernel_merged = pre_process_fwd_kernel_merged
npu_pre_process_bwd_kernel_merged = pre_process_bwd_kernel_merged
npu_merge_fwd_bwd_kernel = merge_fwd_bwd_kernel
