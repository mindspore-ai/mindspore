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
"""Omni mHC pre gradients for the MSAdapter dispatcher."""

from msadapter import library

_LIB = library.Library("custom", "FRAGMENT")
_OP = _LIB.define(
    "npu_manifold_constrained_hyper_connection_pre_grad(Tensor x, Tensor phi, Tensor alpha, Tensor h_in_grad, "
    "Tensor h_post_grad, Tensor h_comb_before_grad, Tensor inv_rms, Tensor mm_res, Tensor h_pre, Tensor h_post, *, "
    "Tensor? gamma=None, float hc_eps=1e-6, Tensor? grad_x_post=None) -> (Tensor, Tensor, Tensor, Tensor, Tensor)"
)


@library.impl(_LIB, _OP, "PrivateUse1")
def npu_manifold_constrained_hyper_connection_pre_grad(
    x, phi, alpha, h_in_grad, h_post_grad, h_comb_before_grad, inv_rms, mm_res, h_pre, h_post, *,
    gamma=None, hc_eps=1e-6, grad_x_post=None
):
    r"""Compute the gradients of the Omni manifold-constrained hyper-connection input stage.

    Use the intermediate results saved with ``out_flag=1``. The prefix :math:`P` is :math:`(T,)` or
    :math:`(B,S)`. There are :math:`N` residual streams and :math:`K=N^2+2N` projection rows.

    .. versionadded:: 3.0.0beta

    Note:
        Install the Omni training OPP for Ascend A2 or A3 before starting Python.
        Omni 1.5 supports 4, 6 or 8 streams and 1 to 65536 tokens (:math:`T` or :math:`B S`).
        The width :math:`D` ranges from 512 to 16384 and must be divisible by 64.
        The dimensions must also satisfy :math:`ND < 65536`.

    Args:
        x (Tensor): Forward input of shape :math:`(P,N,D)`, float16 or bfloat16.
        phi (Tensor): Float32 projection matrix of shape :math:`(K,ND)`.
        alpha (Tensor): Float32 projection scales of shape :math:`(3,)`.
        h_in_grad (Tensor): Gradient of the layer input of shape :math:`(P,D)`, with the dtype of `x`.
        h_post_grad (Tensor): Float32 gradient of the output gates of shape :math:`(P,N)`.
        h_comb_before_grad (Tensor): Float32 gradient of the logits before Sinkhorn of shape :math:`(P,N,N)`.
        inv_rms (Tensor): Saved float32 reciprocal RMS of shape :math:`P`.
        mm_res (Tensor): Saved float32 projection of shape :math:`(P,K)`.
        h_pre (Tensor): Saved float32 input gates of shape :math:`(P,N)`.
        h_post (Tensor): Saved float32 output gates of shape :math:`(P,N)`.

    Keyword Args:
        gamma (Tensor, optional): Float32 normalization weights of shape :math:`(N,D)`. Default: ``None``.
        hc_eps (float, optional): Offset used for the input gates. Default: ``1e-6``.
        grad_x_post (Tensor, optional): Residual gradient matching `x`. Only the V2 device API adds it.
            Default: ``None``.

    Returns:
        A tuple of five tensors in this order:

        1. Input gradient matching `x`.
        2. Float32 projection gradient matching `phi`.
        3. Float32 scale gradient matching `alpha`.
        4. Float32 bias gradient of shape :math:`(K,)`.
        5. Float32 normalization gradient of shape :math:`(N,D)`. Use this value only when `gamma` is supplied.

    Raises:
        TypeError: If a tensor argument has no device or a keyword-only argument is passed by position.
        RuntimeError: If a required tensor is empty or the installed Omni operator rejects the inputs.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import msadapter as torch
        >>> import omni_training_custom_ops
        >>> def zeros(*shape, dtype=torch.float32):
        ...     return torch.zeros(shape, device="npu", dtype=dtype)
        >>> x = zeros(1024, 4, 2560, dtype=torch.bfloat16)
        >>> grads = torch.ops.custom.npu_manifold_constrained_hyper_connection_pre_grad(
        ...     x, zeros(24, 10240), zeros(3), zeros(1024, 2560, dtype=x.dtype), zeros(1024, 4),
        ...     zeros(1024, 4, 4), zeros(1024) + 1000, zeros(1024, 24), zeros(1024, 4) + 0.500001,
        ...     zeros(1024, 4) + 1, gamma=zeros(4, 2560))
        >>> print(tuple(grads[0].shape))
        (1024, 4, 2560)
    """
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().omni_training_custom_ops.npu_manifold_constrained_hyper_connection_pre_grad(
        x, phi, alpha, h_in_grad, h_post_grad, h_comb_before_grad, inv_rms, mm_res, h_pre, h_post,
        gamma, hc_eps, grad_x_post
    )
