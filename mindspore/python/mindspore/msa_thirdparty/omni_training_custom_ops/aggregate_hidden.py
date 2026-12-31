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
"""Omni causal hidden-state aggregation for MSAdapter."""

import msadapter as torch
from msadapter.library import Library, impl

_LIBRARY = Library("custom", "FRAGMENT")
_OP = _LIBRARY.define("npu_aggregate_hidden(Tensor input, Tensor weight, *, Tensor? mask=None) -> Tensor")


def _aggregate_hidden(x, weight, mask):
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().omni_training_custom_ops.npu_aggregate_hidden(x, weight, mask)


class _AggregateHidden(torch.autograd.Function):
    """Connect the causal convolution to its native first-order gradient."""

    @staticmethod
    def forward(ctx, x, weight, mask):
        """Retain the optional output mask for the gradient operator."""
        output = _aggregate_hidden(x, weight, mask)
        if mask is None:
            ctx.save_for_backward(output.detach(), x, weight)
        else:
            ctx.save_for_backward(output.detach(), x, weight, mask)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """The mask suppresses output gradients and has no gradient of its own."""
        output, x, weight, *masks = ctx.saved_tensors
        grad = torch.zeros_like(output) if grad_output is None else grad_output.contiguous()
        dx, dw = torch.ops.custom.npu_aggregate_hidden_grad(grad, x, weight, mask=masks[0] if masks else None)
        return dx, dw, None


@impl(_LIBRARY, _OP, "Meta")
def _aggregate_hidden_meta(input, weight, *, mask=None):  # pylint: disable=redefined-builtin
    """Infer the first three dimensions without loading the Ascend extension."""
    del weight, mask
    return torch.empty(tuple(input.shape[:3]), dtype=input.dtype, device="meta")


@impl(_LIBRARY, _OP, "PrivateUse1")
def npu_aggregate_hidden(input, weight, *, mask=None):  # pylint: disable=redefined-builtin
    r"""Apply a causal three-token convolution independently to each hidden channel.

    The sequence has two leading zeros. A false mask entry sets its output token to zero.
    An omitted mask is equivalent to an all-true mask.

    .. math::

        y_{s,b,h} = m_{b,s} \sum_{k=0}^2 x_{s+k-2,b,h} w_{k,h}.

    Args:
        input (Tensor): Float16 or bfloat16 hidden states of shape :math:`(S, B, H)`.
            The inclusive ranges for S, B and H are 1 to 32768, 1 to 8 and 384 to 24576.
        weight (Tensor): Filter of shape :math:`(3, H)` with the dtype of `input`.
            Row two multiplies the current token.

    Keyword Args:
        mask (Union[Tensor, None], optional): Boolean output mask of shape :math:`(B, S)`.
            Default: ``None``.

    Returns:
        Tensor, with the same dtype and shape as `input`.

    Raises:
        TypeError: If `mask` is passed positionally.
        ImportError: If the installed MindSpore package lacks the Ascend third-party extension.
        RuntimeError: If the Omni operator is unavailable or rejects the tensor shapes or dtypes.

    Note:
        Ascend A2 and A3 require the Omni Ops training OPP with ``aclnnAiInfraAggregateHidden``.
        PyNative supports first-order gradients of `input` and `weight` through
        ``torch.ops.custom.npu_aggregate_hidden_grad``.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> from mindspore import msadapter as torch
        >>> import omni_training_custom_ops
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> x = torch.ones((32, 2, 384), dtype=torch.float16, device="npu")
        >>> w = torch.ones((3, 384), dtype=x.dtype, device="npu")
        >>> y = torch.ops.custom.npu_aggregate_hidden(x, w)
        >>> print(tuple(y.shape))
        (32, 2, 384)

    .. versionadded:: 3.0.0beta
    """
    if torch.is_grad_enabled() and (input.requires_grad or weight.requires_grad):
        return _AggregateHidden.apply(input, weight, mask)
    return _aggregate_hidden(input, weight, mask)
