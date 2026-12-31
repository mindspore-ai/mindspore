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
"""Ascend dispatcher binding for the Omni hidden-state aggregation gradient."""

from msadapter.library import Library, impl

_LIBRARY = Library("custom", "FRAGMENT")
_OP = _LIBRARY.define(
    "npu_aggregate_hidden_grad(Tensor grad_output, Tensor input, Tensor weight, *, Tensor? mask=None) "
    "-> (Tensor, Tensor)"
)


@impl(_LIBRARY, _OP, "PrivateUse1")
def npu_aggregate_hidden_grad(grad_output, input, weight, *, mask=None):  # pylint: disable=redefined-builtin
    r"""Compute input and filter gradients of a causal, channel-wise convolution over three tokens.

    Let :math:`g_{s,b}` be `grad_output` after zeroing masked positions. Out-of-range
    sequence indices contribute zero. Products act independently on each hidden channel.

    .. math::

        dx_{s,b} = \sum_{k=0}^2 g_{s+2-k,b} w_k,\qquad
        dw_k = \sum_{s,b} g_{s+2-k,b} x_{s,b}.

    Args:
        grad_output (Tensor): Output gradient with the shape and dtype of `input`.
        input (Tensor): Float16 or bfloat16 hidden states of shape :math:`(S, B, H)`.
            The inclusive ranges for S, B and H are 1 to 32768, 1 to 8 and 384 to 24576.
        weight (Tensor): Filter of shape :math:`(3, H)` with the dtype of `input`.

    Keyword Args:
        mask (Union[Tensor, None], optional): Boolean tensor of shape :math:`(B, S)`.
            False positions suppress the corresponding output gradients. Default: ``None``.

    Returns:
        A tuple of two tensors:

        1. Input gradient of the same shape and dtype as `input`.
        2. Filter gradient of the same shape and dtype as `weight`.

    Raises:
        TypeError: If `mask` is passed positionally.
        ImportError: If the installed MindSpore package lacks the Ascend third-party extension.
        RuntimeError: If the Omni operator is unavailable or rejects the tensor shapes or dtypes.

    Note:
        This is an explicit first-order gradient in PyNative mode. It requires the Omni Ops
        training OPP with ``aclnnAiInfraAggregateHiddenGrad`` on Ascend A2 or A3.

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
        >>> dx, dw = torch.ops.custom.npu_aggregate_hidden_grad(torch.ones_like(x), x, w)
        >>> print(tuple(dx.shape), tuple(dw.shape))
        (32, 2, 384) (3, 384)

    .. versionadded:: 3.0.0beta
    """
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().omni_training_custom_ops.npu_aggregate_hidden_grad(grad_output, input, weight, mask)
