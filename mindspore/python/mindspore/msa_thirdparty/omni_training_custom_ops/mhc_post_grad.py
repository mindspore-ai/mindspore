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
"""Register the explicit first-order gradient of the Omni mHC post operation."""

import msadapter as torch
from msadapter.library import Library, impl

_LIBRARY = Library("custom", "FRAGMENT")
_OP = _LIBRARY.define(
    "npu_ai_infra_mhc_post_grad(Tensor grad_output, Tensor x, Tensor h_res, Tensor h_out, Tensor h_post) "
    "-> (Tensor, Tensor, Tensor, Tensor)"
)


@impl(_LIBRARY, _OP, "PrivateUse1")
def npu_ai_infra_mhc_post_grad(grad_output, x, h_res, h_out, h_post):
    r"""Compute the four input gradients of the manifold-constrained hyper-connection post operation.

    For each token, let :math:`G` denote `grad_output`. The gradients follow the input order
    of the forward operation.

    .. math::

        \nabla_X = H^{res} G, \quad \nabla_{H^{res}} = X G^T, \quad
        \nabla_{H^{out}} = G^T H^{post}, \quad \nabla_{H^{post}} = G H^{out}

    Args:
        grad_output (Tensor): Gradient of the next layer's input, with the same shape and dtype as `x`.
        x (Tensor): Residual streams of type float16 or bfloat16, with shape
            :math:`(T, n, D)` or :math:`(B, S, n, D)`.
        h_res (Tensor): Doubly stochastic float32 matrices, with shape
            :math:`(T, n, n)` or :math:`(B, S, n, n)`.
        h_out (Tensor): Layer output of the same dtype as `x`, with shape
            :math:`(T, D)` or :math:`(B, S, D)`.
        h_post (Tensor): Post weights of type float32, with shape :math:`(T, n)` or :math:`(B, S, n)`.

    Returns:
        Tuple of four tensors, each with the shape and dtype of the corresponding input.

        1. Gradient of `x`.
        2. Gradient of `h_res`.
        3. Gradient of `h_out`.
        4. Gradient of `h_post`.

    Raises:
        TypeError: If a required tensor is missing or is ``None``.
        ImportError: If the MindSpore third-party extension is unavailable.
        RuntimeError: If the native operator is unavailable or rejects the inputs.

    Note:
        Import ``omni_training_custom_ops`` to register the operator in ``torch.ops.custom``.
        Ascend PyNative execution requires the Omni Ops training OPP for A2 or A3.
        The token count :math:`T` or :math:`B S` must be between 1 and 524288,
        :math:`n` must be 4, 6 or 8, and :math:`384 \le D \le 24576`.
        This explicit gradient operator does not register higher-order gradients.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import msadapter as torch
        >>> import omni_training_custom_ops
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> x = torch.ones((2, 4, 384), dtype=torch.float16, device="npu")
        >>> grad_output = torch.ones_like(x)
        >>> h_res = torch.full((2, 4, 4), 0.25, dtype=torch.float32, device="npu")
        >>> h_out = torch.ones((2, 384), dtype=torch.float16, device="npu")
        >>> h_post = torch.ones((2, 4), dtype=torch.float32, device="npu")
        >>> grads = torch.ops.custom.npu_ai_infra_mhc_post_grad(grad_output, x, h_res, h_out, h_post)
        >>> print([tuple(g.shape) for g in grads])
        [(2, 4, 384), (2, 4, 4), (2, 384), (2, 4)]

    .. versionadded:: 3.0.0beta
    """
    from mindspore.msa_thirdparty._extension import load_extension

    return tuple(load_extension().omni_training_custom_ops.npu_ai_infra_mhc_post_grad(
        grad_output, x, h_res, h_out, h_post
    ))


@impl(_LIBRARY, _OP, "Meta")
def _mhc_post_grad_meta(grad_output, x, h_res, h_out, h_post):
    """Follow the upstream allocation contract, deriving all shapes from x."""
    del grad_output
    shape = tuple(x.shape)
    leading, heads, width = shape[:-2], shape[-2], shape[-1]
    return (
        torch.empty(shape, dtype=x.dtype, device="meta"),
        torch.empty(leading + (heads, heads), dtype=h_res.dtype, device="meta"),
        torch.empty(leading + (width,), dtype=h_out.dtype, device="meta"),
        torch.empty(leading + (heads,), dtype=h_post.dtype, device="meta"),
    )
