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
"""Omni mHC pre registration, Meta outputs and first-order gradients."""

import msadapter as torch
from msadapter import library

_LIB = library.Library("custom", "FRAGMENT")
_OP = _LIB.define(
    "npu_manifold_constrained_hyper_connection_pre(Tensor x, Tensor phi, Tensor alpha, Tensor bias, *, Tensor? "
    "gamma=None, int out_flag=0, float norm_eps=1e-6, float hc_eps=1e-6) -> (Tensor, Tensor, Tensor, Tensor, "
    "Tensor, Tensor)"
)


@library.impl(_LIB, _OP, "Meta")
def _mhc_pre_meta(x, phi, alpha, bias, *, gamma=None, out_flag=0, norm_eps=1e-6, hc_eps=1e-6):
    """Match the upstream Meta-only empty auxiliary outputs in inference mode."""
    del alpha, bias, gamma, norm_eps, hc_eps
    *prefix, n, d = x.shape

    def empty(shape, dtype=torch.float32):
        return torch.empty(tuple(shape), dtype=dtype, device="meta")

    return (
        empty((*prefix, d), x.dtype),
        empty((*prefix, n)),
        empty((*prefix, n, n)),
        empty(prefix if out_flag else (0,)),
        empty((*prefix, phi.shape[0]) if out_flag else (0,)),
        empty((*prefix, n) if out_flag else (0,)),
    )


class _MhcPre(torch.autograd.Function):
    """Connect the first three differentiable results to the Omni backward operator."""

    @staticmethod
    def forward(ctx, x, phi, alpha, bias, gamma, out_flag, norm_eps, hc_eps):
        """Keep the projection and gates required by the device backward call."""
        from mindspore.msa_thirdparty._extension import load_extension

        outputs = load_extension().omni_training_custom_ops.npu_manifold_constrained_hyper_connection_pre(
            x, phi, alpha, bias, gamma, out_flag, norm_eps, hc_eps
        )
        _, h_post, _, inv_rms, mm_res, h_pre = outputs
        ctx.hc_eps = hc_eps
        saved = (x, phi, alpha, inv_rms, mm_res, h_pre, h_post)
        ctx.save_for_backward(*(saved if gamma is None else (*saved, gamma)))
        return outputs

    @staticmethod
    def backward(ctx, dh_in, dh_post, dh_comb, *_aux_grads):
        """The three auxiliary output gradients do not enter the upstream derivative."""
        x, phi, alpha, inv_rms, mm_res, h_pre, h_post, *weights = ctx.saved_tensors
        gamma = weights[0] if weights else None
        *prefix, n, d = x.shape
        if dh_in is None:
            dh_in = torch.zeros((*prefix, d), dtype=x.dtype, device=x.device)
        if dh_post is None:
            dh_post = torch.zeros_like(h_post)
        if dh_comb is None:
            dh_comb = torch.zeros((*prefix, n, n), dtype=h_post.dtype, device=x.device)
        dx, dphi, dalpha, dbias, dgamma = torch.ops.custom.npu_manifold_constrained_hyper_connection_pre_grad(
            x, phi, alpha, dh_in.contiguous(), dh_post.contiguous(), dh_comb.contiguous(),
            inv_rms, mm_res, h_pre, h_post, gamma=gamma, hc_eps=ctx.hc_eps
        )
        return dx, dphi, dalpha, dbias, dgamma if gamma is not None else None, None, None, None


@library.impl(_LIB, _OP, "PrivateUse1")
def npu_manifold_constrained_hyper_connection_pre(
    x, phi, alpha, bias, *, gamma=None, out_flag=0, norm_eps=1e-6, hc_eps=1e-6
):
    r"""Combine residual streams into a layer input and compute the mHC gates and residual logits.

    The leading shape :math:`P` is :math:`(T,)` or :math:`(B,S)`. Let :math:`N` be the number of
    streams and :math:`K=N^2+2N`. The projection is normalized by the root mean square of `x`.
    Its first :math:`N` channels form the input gates after scaling, bias and sigmoid.

    .. math::

        h_{in}[p,d] = \sum_{i=1}^N h_{pre}[p,i] x[p,i,d]

    .. versionadded:: 3.0.0beta

    Note:
        Install the Omni training OPP for Ascend A2 or A3 before starting Python.
        Omni 1.5 supports 4, 6 or 8 streams and requires :math:`ND < 65536`.
        For the forward pass, the token count (:math:`T` or :math:`B S`) ranges from 1 to 512k.
        The width :math:`D` ranges from 16 to 16384 and must be divisible by 16.
        For backpropagation, install the pre gradient operator and use 1 to 65536 tokens with
        :math:`D` from 512 to 16384, divisible by 64.

    Args:
        x (Tensor): Residual streams of shape :math:`(P,N,D)`, float16 or bfloat16.
        phi (Tensor): Float32 projection matrix of shape :math:`(K,ND)`.
        alpha (Tensor): Float32 scales for the three projection groups, of shape :math:`(3,)`.
        bias (Tensor): Float32 projection bias of shape :math:`(K,)`.

    Keyword Args:
        gamma (Tensor, optional): Float32 normalization weights of shape :math:`(N,D)`. Default: ``None``.
        out_flag (int, optional): Set to 1 for training to save the auxiliary results. Default: ``0``.
        norm_eps (float, optional): Offset inside the RMS calculation. Default: ``1e-6``.
        hc_eps (float, optional): Offset added to the input gates after sigmoid. Default: ``1e-6``.

    Returns:
        A tuple of six tensors in this order:

        1. Layer input of shape :math:`(P,D)` with the dtype of `x`.
        2. Float32 output gates of shape :math:`(P,N)`.
        3. Float32 residual logits before Sinkhorn of shape :math:`(P,N,N)`.
        4. Float32 reciprocal RMS of shape :math:`P`.
        5. Float32 projection before normalization of shape :math:`(P,K)`.
        6. Float32 input gates of shape :math:`(P,N)`.

        Use the last three values only when `out_flag` is 1. In inference mode their Meta shapes are
        :math:`(0,)`, while the Ascend kernel receives full-size buffers.

    Raises:
        TypeError: If a tensor argument has no device or a keyword-only argument is passed by position.
        RuntimeError: If a required tensor is empty or the installed Omni operator rejects the inputs.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import msadapter as torch
        >>> import omni_training_custom_ops
        >>> x = torch.zeros((1024, 4, 2560), device="npu", dtype=torch.bfloat16)
        >>> phi = torch.zeros((24, 10240), device="npu", dtype=torch.float32)
        >>> alpha = torch.ones((3,), device="npu", dtype=torch.float32)
        >>> bias = torch.zeros((24,), device="npu", dtype=torch.float32)
        >>> results = torch.ops.custom.npu_manifold_constrained_hyper_connection_pre(x, phi, alpha, bias, out_flag=1)
        >>> print(tuple(results[0].shape))
        (1024, 2560)
    """
    return _MhcPre.apply(x, phi, alpha, bias, gamma, out_flag, norm_eps, hc_eps)
