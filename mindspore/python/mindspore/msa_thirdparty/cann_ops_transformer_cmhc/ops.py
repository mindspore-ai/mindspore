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
"""Four-stream cMHC Pre on Ascend."""
import math
from importlib import import_module

from mindspore import msadapter as torch


def _extension():
    try:
        return import_module("mindspore.msa_thirdparty._cmhc_pre")
    except ImportError as exc:
        raise ImportError("mhc_pre_cmhc requires an Ascend MindSpore build with _cmhc_pre.") from exc


class _CmhcPre(torch.autograd.Function):
    """Retain normalization and mixing intermediates for first-order gradients."""

    @staticmethod
    def forward(ctx, x, phi, alpha, bias, perm_mats, norm_eps, hc_eps):
        hidden, post, residual, inv, mix, pre, coeff = _extension().forward(
            x, phi, alpha, bias, perm_mats, norm_eps, hc_eps)
        ctx.save_for_backward(x, phi, alpha, perm_mats, inv, mix, pre, post, coeff)
        ctx.hc_eps = hc_eps
        return hidden, post, residual

    @staticmethod
    def backward(ctx, dh, dp, dr):
        """Compute input and parameter gradients, treating unused outputs as zero gradients."""
        x, phi, alpha, perm_mats, inv, mix, pre, post, coeff = ctx.saved_tensors
        if dh is None:
            dh = x.new_zeros((*x.shape[:-2], x.shape[-1]))
        if dp is None:
            dp = torch.zeros_like(post)
        if dr is None:
            dr = post.new_zeros((*post.shape[:-1], 16))
        gradients = _extension().backward(
            x, phi, alpha, dh.contiguous(), dp.contiguous(), dr.unflatten(-1, (4, 4)).contiguous(),
            inv.unsqueeze(-1).contiguous(), mix, pre, post, perm_mats, coeff, ctx.hc_eps)
        return (*gradients, None, None, None)


def mhc_pre_cmhc(x, phi, alpha, bias, perm_mats, norm_eps=1e-6, hc_eps=1e-6):
    """Apply unweighted cMHC Pre to an FP16 or BF16 tensor shaped [T, 4, D] or [B, S, 4, D].

    The FP32 projection, scales, bias and fixed permutations have shapes [32, 4*D],
    [3], [32] and [24, 4, 4]. The last dimensions of the results are D, 4 and 16.
    Requires the CANN MhcPreCmhc operators on Ascend.
    """
    if x.ndim not in (3, 4) or x.shape[-2] != 4 or any(dim <= 0 for dim in x.shape):
        raise ValueError("Expected nonempty x with shape [T, 4, D] or [B, S, 4, D].")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("x must have dtype float16 or bfloat16.")
    if x.device.type != "npu":
        raise ValueError("mhc_pre_cmhc requires an NPU tensor.")
    for name, tensor, shape in (("phi", phi, (32, 4 * x.shape[-1])), ("alpha", alpha, (3,)),
                                ("bias", bias, (32,)), ("perm_mats", perm_mats, (24, 4, 4))):
        if tuple(tensor.shape) != shape or tensor.device != x.device:
            raise ValueError(f"{name} must have shape {shape} on {x.device}.")
        if tensor.dtype != torch.float32:
            raise TypeError(f"{name} must have dtype float32.")
    if perm_mats.requires_grad:
        raise ValueError("perm_mats must be constant.")
    if not all(math.isfinite(eps) and eps > 0 for eps in (norm_eps, hc_eps)):
        raise ValueError("norm_eps and hc_eps must be positive and finite.")
    inputs = tuple(t.contiguous() for t in (x, phi, alpha, bias, perm_mats))
    if torch.is_grad_enabled() and any(t.requires_grad for t in inputs[:4]):
        return _CmhcPre.apply(*inputs, float(norm_eps), float(hc_eps))
    return tuple(_extension().inference(*inputs, float(norm_eps), float(hc_eps)))
