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
"""Register the Omni manifold-constrained hyper-connection post operation."""

import msadapter as torch
from msadapter.library import Library, impl

_LIBRARY = Library("custom", "FRAGMENT")
_OP = _LIBRARY.define(
    "npu_ai_infra_manifold_constrained_hyper_connection_post("
    "Tensor x, Tensor h_res, Tensor h_out, Tensor h_post) -> Tensor"
)


@impl(_LIBRARY, _OP, "PrivateUse1")
def npu_ai_infra_manifold_constrained_hyper_connection_post(x, h_res, h_out, h_post):
    r"""Combine the mHC residual streams and the output of the attention or feed-forward layer.

    For each token, the residual weights mix the input streams before the post weights
    distribute the layer output to the next layer.

    .. math::

        Y_{i,d} = \sum_j H^{res}_{j,i} X_{j,d} + H^{post}_i H^{out}_d

    Args:
        x (Tensor): Residual streams of type float16 or bfloat16, with shape
            :math:`(T, n, D)` or :math:`(B, S, n, D)`.
        h_res (Tensor): Doubly stochastic float32 matrices, with shape
            :math:`(T, n, n)` or :math:`(B, S, n, n)`.
        h_out (Tensor): Layer output of the same dtype as `x`, with shape
            :math:`(T, D)` or :math:`(B, S, D)`.
        h_post (Tensor): Post weights of type float32, with shape :math:`(T, n)` or :math:`(B, S, n)`.

    Returns:
        Tensor, the next layer's input with the same shape and dtype as `x`.

    Raises:
        TypeError: If a required tensor is missing or is ``None``.
        ImportError: If the MindSpore third-party extension is unavailable.
        RuntimeError: If the native operator is unavailable or rejects the inputs.

    Note:
        Import ``omni_training_custom_ops`` to register the operator in ``torch.ops.custom``.
        Ascend PyNative execution requires the Omni Ops training OPP for A2 or A3.
        The token count :math:`T` or :math:`B S` must be between 1 and 2097152,
        :math:`n` must be 4, 6 or 8, and :math:`384 \le D \le 24576`.
        This entry performs the forward operation only. The gradient is a separate explicit operation.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import msadapter as torch
        >>> import omni_training_custom_ops
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> x = torch.ones((2, 4, 384), dtype=torch.float16, device="npu")
        >>> h_res = torch.full((2, 4, 4), 0.25, dtype=torch.float32, device="npu")
        >>> h_out = torch.ones((2, 384), dtype=torch.float16, device="npu")
        >>> h_post = torch.ones((2, 4), dtype=torch.float32, device="npu")
        >>> y = torch.ops.custom.npu_ai_infra_manifold_constrained_hyper_connection_post(x, h_res, h_out, h_post)
        >>> print(tuple(y.shape))
        (2, 4, 384)

    .. versionadded:: 3.0.0beta
    """
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().omni_training_custom_ops.npu_ai_infra_manifold_constrained_hyper_connection_post(
        x, h_res, h_out, h_post
    )


@impl(_LIBRARY, _OP, "Meta")
def _mhc_post_meta(x, h_res, h_out, h_post):
    """Infer the post projection without loading native operators."""
    del h_res, h_out, h_post
    return torch.empty(tuple(x.shape), dtype=x.dtype, device="meta")
