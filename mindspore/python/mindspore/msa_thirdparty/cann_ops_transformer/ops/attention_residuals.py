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
"""MindSpore bridge for the CANN transformer block-attention residuals fusion."""

from mindspore import msadapter as torch
from mindspore.msa_thirdparty._extension import load_extension
from .mhc.block_attention_residuals_grad import block_attention_residuals_backward

DEFAULT_NORM_EPS = 1.0e-6


class _BlockAttentionResiduals(torch.autograd.Function):  # pylint: disable=abstract-method
    """Keep native FP32 statistics for first-order training gradients."""

    @staticmethod
    def forward(ctx, partial, history, projection, norm, valid_block_num, norm_eps):
        """Save all inputs, including frozen ones used by the other gradients."""
        ops = load_extension().cann_ops_transformer
        output, inv_norm, probs = ops._block_attention_residuals_train(  # pylint: disable=protected-access
            partial, history, projection, norm, valid_block_num, norm_eps)
        ctx.save_for_backward(partial, history, projection, norm, inv_norm, probs)
        ctx.valid_block_num = valid_block_num
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """The native gradient kernel requires a two-dimensional projection."""
        partial, history, projection, norm, inv_norm, probs = ctx.saved_tensors
        weight = projection.unsqueeze(0) if projection.dim() == 1 else projection
        dx, dh, dw, dn = block_attention_residuals_backward(
            partial, history, weight, norm, grad_output.contiguous(), inv_norm, probs,
            valid_block_num=ctx.valid_block_num)
        return dx, dh, dw.reshape(projection.shape), dn, None, None


def block_attention_residuals(partial_block, block_res, proj_weight, norm_weight, valid_block_num=-1,
                              norm_eps=DEFAULT_NORM_EPS):
    r"""Fuse completed residual blocks with the current residual through depth attention.

    The concatenated rows are `block_res` followed by `partial_block` as the last
    row. Each row is RMS-normalized, scored with ``norm_weight * proj_weight``,
    mixed by a softmax over the rows and combined with the **original** values:

    .. math::
        v_{t,i,h} = \begin{cases} block\_res_{t,i,h} & i < N \\ partial\_block_{t,h} & i = N \end{cases}

        inv\_rms_{t,i} = 1 / \sqrt{\frac{1}{H}\sum_{h} v_{t,i,h}^2 + norm\_eps}

        probs_{t,i} = softmax_i\left(\sum_h v_{t,i,h} \, inv\_rms_{t,i} \, norm\_weight_h \, proj\_weight_{0,h}\right)

        hidden\_states_{t,h} = \sum_i probs_{t,i} \, v_{t,i,h}

    Note:
        Supports first-order autograd on Ascend PyNative. Training uses
        ``block_attention_residuals_backward`` and requires T >= 64 and
        2048 <= H <= 500000. Inference does not save statistics.
        Requires a compatible CANN component
        exporting ``aclnnBlockAttentionResiduals`` (``libopapi_transformer.so``);
        a Python wrapping wheel alone is insufficient. For a custom OPP, configure
        ``ASCEND_CUSTOM_OPP_PATH`` before starting Python. The shared MSAdapter
        bridge is prebuilt with MindSpore and loaded on first use.

    Args:
        partial_block (Tensor): Float16, bfloat16 or float32 tensor of shape
            :math:`(T, H)`, used as the last concatenated row.
        block_res (Tensor): Tensor of shape :math:`(T, N, H)` with the same dtype,
            the first ``N`` rows of the fusion.
        proj_weight (Tensor): Projection weight of shape :math:`(H)` or
            :math:`(1, H)`, same dtype.
        norm_weight (Tensor): RMS scale of shape :math:`(H)`, same dtype.

    Keyword Args:
        valid_block_num (int, optional): Reserved attribute; it must be ``-1``
            (use ``N``) or equal to ``N``. Default: ``-1``.
        norm_eps (float, optional): Positive RMS stability term. Default: ``1e-6``.

    Returns:
        Tensor, the :math:`(T, H)` weighted fusion with the input dtype.

    Raises:
        TypeError: If an argument cannot be converted to the required native type.
        RuntimeError: If a Tensor is undefined, dtypes or shapes violate the
            contract, ``valid_block_num``/``norm_eps`` are out of range, or the
            native operator is unavailable or rejects the call.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import msadapter as torch
        >>> from cann_ops_transformer import block_attention_residuals
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> partial = torch.ones((2, 64), dtype=torch.float32)
        >>> history = torch.ones((2, 4, 64), dtype=torch.float32)
        >>> proj = torch.ones((1, 64), dtype=torch.float32)
        >>> norm = torch.ones((64,), dtype=torch.float32)
        >>> print(block_attention_residuals(partial, history, proj, norm).shape)
        (2, 64)
    """
    inputs = (partial_block, block_res, proj_weight, norm_weight)
    if torch.is_grad_enabled() and any(getattr(t, "requires_grad", False) for t in inputs):
        return _BlockAttentionResiduals.apply(*inputs, valid_block_num, norm_eps)

    return load_extension().cann_ops_transformer.block_attention_residuals(
        partial_block, block_res, proj_weight, norm_weight, valid_block_num, norm_eps)


__all__ = ["block_attention_residuals"]
