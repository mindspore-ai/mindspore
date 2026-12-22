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
"""MindSpore bridge for the CANN Transformer MHC pre-Sinkhorn operator."""

from mindspore import msadapter as torch


def _extension():
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().cann_ops_transformer


# Reverse mode uses forward(ctx, ...) and backward. Overriding setup_context would change the calling convention.
class _MhcPreSinkhorn(torch.autograd.Function):  # pylint: disable=abstract-method
    """Keep the five training intermediates private to the autograd context."""

    @staticmethod
    def forward(ctx, x, phi, alpha, bias, hc_mult, num_iters, hc_eps, norm_eps):
        """Request the row and column normalization history only for training."""
        hidden, post, residual, *state = _extension().mhc_pre_sinkhorn(
            x, phi, alpha, bias, hc_mult, num_iters, hc_eps, norm_eps, True)
        ctx.save_for_backward(x, phi, alpha, bias, *state)
        ctx.hc_eps = hc_eps
        return hidden, post, residual

    @staticmethod
    def backward(ctx, grad_hidden, grad_post, grad_residual):
        """Supply zero gradients for outputs that did not contribute to the loss."""
        x, phi, alpha, bias, pre, projected, inv_rms, sums, norms = ctx.saved_tensors
        if grad_hidden is None:
            grad_hidden = x.new_zeros((*x.shape[:-2], x.shape[-1]))
        if grad_post is None:
            grad_post = torch.zeros_like(pre)
        if grad_residual is None:
            grad_residual = pre.new_zeros((*pre.shape[:-1], pre.shape[-1] ** 2))
        grads = _extension().mhc_pre_sinkhorn_backward(
            grad_hidden.contiguous(), grad_post.contiguous(), grad_residual.contiguous(),
            x, phi, alpha, bias, pre, projected, inv_rms, sums, norms, ctx.hc_eps)
        return (*grads, None, None, None, None)


def mhc_pre_sinkhorn(x, phi, alpha, bias, hc_mult, num_iters, hc_eps=1e-6, norm_eps=1e-6):
    r"""Run the fused MHC pre and Sinkhorn transform.

    Normalize ``x`` by its RMS scale, project it with ``phi`` into the
    pre/post/residual coefficient groups, then run ``num_iters`` Sinkhorn
    iterations over the residual matrix. Returns the Attention/MLP input
    ``hin``, the pre-Sinkhorn post matrix ``hPost`` and the doubly-stochastic
    residual matrix ``hRes``.

    Note:
        Ascend PyNative supports first-order differentiation. Training requires
        both ``aclnnMhcPreSinkhorn`` and ``aclnnMhcPreSinkhornBackward`` from the
        native CANN ops-transformer package. Inference does not retain the
        intermediate normalization tensors. Configure ``ASCEND_CUSTOM_OPP_PATH``
        before starting Python when using custom OPP packages.

    Args:
        x (Tensor): float16 or bfloat16 input. On Ascend910B/A2 it must be rank-4
            ``(B, S, N, C)``; ``N`` must equal `hc_mult` and the tail axis ``C``
            must be a multiple of 128 in ``[1, 100000]`` (the ACLNN parameter check
            rejects a non-aligned or out-of-range ``C``). Rank-3 ``(T, N, C)`` is
            accepted by the adapter's shape logic but is only executable on
            Ascend950/960DT, where it is rejected on A2 by the native provider.
        phi (Tensor): float32 projection weights, shape ``(N*N+2*N, N*C)``.
        alpha (Tensor): float32 scale factors, shape ``(3,)``.
        bias (Tensor): float32 bias, shape ``(N*N+2*N,)``.
        hc_mult (int): Number of residual streams. Currently only ``4`` is supported.
        num_iters (int): Sinkhorn iteration count. Currently only ``20`` is supported.

    Keyword Args:
        hc_eps (float, optional): Sinkhorn numerical epsilon. Default: ``1e-6``.
        norm_eps (float, optional): RMS normalization epsilon. Default: ``1e-6``.

    Returns:
        tuple[Tensor, Tensor, Tensor]: ``(hin, hPost, hRes)`` where ``hin`` follows
        `x`'s dtype with shape ``(B, S, C)``, and ``hPost``/``hRes`` are float32 with
        shapes ``(B, S, N)`` and ``(B, S, N*N)``.

    Raises:
        TypeError: If an argument cannot be converted to the required native type.
        RuntimeError: If an input Tensor is undefined or the native operator is
            unavailable or rejects the input.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import msadapter as torch
        >>> from cann_ops_transformer import mhc_pre_sinkhorn
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> b, s, n, c = 1, 2, 4, 4096
        >>> x = torch.zeros((b, s, n, c), dtype=torch.bfloat16)
        >>> phi = torch.zeros((n * n + 2 * n, n * c), dtype=torch.float32)
        >>> alpha = torch.ones((3,), dtype=torch.float32)
        >>> bias = torch.zeros((n * n + 2 * n,), dtype=torch.float32)
        >>> hin, h_post, h_res = mhc_pre_sinkhorn(x, phi, alpha, bias, n, 20)
        >>> print(hin.shape, h_post.shape, h_res.shape)
        (1, 2, 4096) (1, 2, 4) (1, 2, 16)
    """
    inputs = (x, phi, alpha, bias)
    if torch.is_grad_enabled() and any(t.requires_grad for t in inputs):
        return _MhcPreSinkhorn.apply(*inputs, hc_mult, num_iters, hc_eps, norm_eps)
    return _extension().mhc_pre_sinkhorn(*inputs, hc_mult, num_iters, hc_eps, norm_eps)


__all__ = ["mhc_pre_sinkhorn"]
