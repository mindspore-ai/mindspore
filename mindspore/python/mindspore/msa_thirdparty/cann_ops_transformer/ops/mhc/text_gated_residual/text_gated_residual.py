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
"""MindSpore bridge for the native CANN TextGatedResidual operator."""

import math

from mindspore import msadapter as torch
from mindspore.msadapter.autograd.function import once_differentiable

DEFAULT_CHANNELS = 4
DEFAULT_EPS = 1e-6
INPUT_RANK = 3
MAIN_DTYPES = ("float16", "bfloat16")
ACCUMULATOR_DTYPE = "float32"
FLOAT32_MAX = 3.4028234663852886e38


def _dtype_name(tensor):
    # ``str(ms.float16)`` is "Float16" while ``repr`` is "mindspore.float16";
    # the lower-case spelling is the stable one used by the contract checks.
    return repr(tensor.dtype).rsplit(".", maxsplit=1)[-1]


def _check_rank(tensor, name, expected):
    if tensor.dim() != expected:
        raise ValueError(f"{name} must be a {expected}D tensor, but got {tensor.dim()}D")


def _check_main_dtype(tensor, name, reference=None):
    dtype = _dtype_name(tensor)
    if dtype not in MAIN_DTYPES:
        raise TypeError(f"{name} dtype must be float16 or bfloat16, but got {tensor.dtype}")
    if reference is not None and tensor.dtype != reference.dtype:
        raise TypeError(f"{name} dtype must be same as x dtype, but got {tensor.dtype} and {reference.dtype}")


def _check_accumulator_dtype(tensor, name):
    if _dtype_name(tensor) != ACCUMULATOR_DTYPE:
        raise TypeError(f"{name} dtype must be float32, but got {tensor.dtype}")


def _check_inputs(x, w_down, w_up, w_gate, channels, gamma, eps):
    """Validate the portable upstream contract; leave SoC limits to CANN.

    The native provider gates C/H/R and the backward workspace upper bound on
    the target SoC. Duplicating one chip's limits here would reject legal calls
    on other SoCs before the shared bridge is reached.
    """
    _check_rank(x, "x", INPUT_RANK)
    _check_main_dtype(x, "x")
    if isinstance(channels, bool) or not isinstance(channels, int) or channels <= 0:
        raise ValueError(f"channels must be a positive int, but got {channels}")
    dim = x.shape[-1]
    if dim % channels != 0:
        raise ValueError(f"x.shape[-1] must be divisible by channels={channels}, but got {dim}")
    if (isinstance(eps, bool) or not isinstance(eps, (int, float)) or
            not math.isfinite(eps) or eps < 0 or eps > FLOAT32_MAX):
        raise ValueError(f"eps must be a finite non-negative float32-representable number, but got {eps}")

    for name, tensor in (("w_down", w_down), ("w_up", w_up)):
        _check_rank(tensor, name, 2)
        _check_main_dtype(tensor, name, x)
    rank = w_down.shape[0]
    if tuple(w_down.shape) != (rank, dim):
        raise ValueError(f"w_down must have shape [{rank}, {dim}], but got {tuple(w_down.shape)}")
    if tuple(w_up.shape) != (dim, rank):
        raise ValueError(f"w_up must have shape [{dim}, {rank}], but got {tuple(w_up.shape)}")
    if w_gate is not None:
        _check_rank(w_gate, "w_gate", 2)
        _check_main_dtype(w_gate, "w_gate", x)
        if tuple(w_gate.shape) != (channels, dim):
            raise ValueError(f"w_gate must have shape [{channels}, {dim}], but got {tuple(w_gate.shape)}")
    if gamma is not None:
        _check_rank(gamma, "gamma", 1)
        _check_accumulator_dtype(gamma, "gamma")
        if gamma.shape[0] != dim:
            raise ValueError(f"gamma must have shape [{dim}], but got {tuple(gamma.shape)}")


def _needs_backward(inputs):
    return torch.is_grad_enabled() and any(
        tensor is not None and tensor.requires_grad for tensor in inputs
    )


def _extension():
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().cann_ops_transformer


# Reverse mode uses forward(ctx, ...) and backward. Overriding setup_context would change the calling convention.
class _TextGatedResidualFunction(torch.autograd.Function):  # pylint: disable=abstract-method
    """Connect the native TextGatedResidual forward to its first-order backward."""

    @staticmethod
    def forward(ctx, x, w_down, w_up, w_gate, gamma, channels, eps):
        """Run the native forward with backward caches and save them for the gradient stage."""
        use_combine = w_gate is not None
        mixed, inject, inv_rms, down_pre_act, up_pre_act = _extension().text_gated_residual(
            x, w_down, w_up, w_gate, channels, gamma, eps, True
        )
        if not use_combine:
            inject = None
        ctx.channels = channels
        # MindSpore's _Function defines set_materialize_grads(), which forwards
        # to a write-only C++ materialize_grads property (the C++ getter is
        # nullptr). Keep the direct assignment as a fallback for builds where
        # only the property is exposed.
        if hasattr(ctx, "set_materialize_grads"):
            ctx.set_materialize_grads(False)
        else:
            ctx.materialize_grads = False
        ctx.save_for_backward(x, w_down, w_up, w_gate, gamma, inv_rms, down_pre_act, inject, up_pre_act)
        return mixed, inject

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_mixed, grad_inject):
        """Return one gradient per tensor input in the public argument order."""
        x, w_down, w_up, w_gate, gamma, inv_rms, down_pre_act, inject, up_pre_act = ctx.saved_tensors
        if grad_mixed is None:
            grad_mixed = x.new_zeros((*x.shape[:-1], x.shape[-1] // ctx.channels))
        if w_gate is not None and grad_inject is None:
            grad_inject = torch.zeros_like(inject)
        # ACLNN expects contiguous grad buffers; backward grads of strided
        # outputs can arrive as non-contiguous views.
        grads = _extension().text_gated_residual_backward(
            grad_mixed.contiguous(),
            None if grad_inject is None else grad_inject.contiguous(),
            x, w_down, w_up, w_gate, gamma, inv_rms, inject,
            down_pre_act, up_pre_act, ctx.channels
        )
        inputs = (x, w_down, w_up, w_gate, gamma)
        grads = tuple(
            g if g is not None and t is not None and needed else None
            for g, t, needed in zip(grads, inputs, ctx.needs_input_grad[:len(inputs)])
        )
        return (*grads, None, None)


def text_gated_residual(
    x,
    w_down,
    w_up,
    w_gate=None,
    channels=DEFAULT_CHANNELS,
    gamma=None,
    eps=DEFAULT_EPS,
):
    r"""Run the fused CANN TextGatedResidual mapping on Ascend.

    The input ``x`` of shape :math:`(B, S, D)` is split into ``C`` channel
    groups of hidden size :math:`H = D / C`. Each group is RMS-normalized with
    ``1 + gamma`` as the scale, projected through a low-rank down/up path with
    SiLU and sigmoid gates, and mixed across the channels. When ``w_gate`` is
    provided, a second sigmoid projection is returned for residual injection.

    .. math::

        xNorm_c &= (1 + \gamma) \cdot x_c \cdot \mathrm{invRms}_c \\
        a &= \mathrm{SiLU}\left(\frac{xNorm \cdot w_{down}^{T}}{C}\right) \\
        gate &= \sigma\left(a \cdot w_{up}^{T}\right) \\
        mixed &= \frac{1}{C}\sum_{c=0}^{C-1} gate_c \cdot xNorm_c \\
        inject &= 2\,\sigma\left(\frac{xNorm \cdot w_{gate}^{T}}{C}\right)

    Args:
        x (Tensor): FP16/BF16 input of shape :math:`(B, S, D)`.
        w_down (Tensor): FP16/BF16 down-projection weight of shape
            :math:`(R, D)`, with the same dtype as ``x``.
        w_up (Tensor): FP16/BF16 up-projection weight of shape
            :math:`(D, R)`, with the same dtype as ``x``.
        w_gate (Union[Tensor, None], optional): FP16/BF16 injection weight of
            shape :math:`(C, D)`, with the same dtype as ``x``. Default: ``None``.
        channels (int, optional): Channel count ``C``, dividing ``D``.
            Default: ``4``.
        gamma (Union[Tensor, None], optional): FP32 raw RMSNorm weight of
            shape :math:`(D,)`, applied as ``1 + gamma``. Default: ``None``.
        eps (float, optional): Finite non-negative RMS stability term that is
            representable as a float32 (``bool`` is not accepted). Default: ``1e-6``.

    Returns:
        Union[Tensor, Tuple[Tensor, Tensor]]: ``mixed`` of shape
        :math:`(B, S, H)` when ``w_gate`` is ``None``; otherwise a tuple
        ``(mixed, inject)`` where ``inject`` has shape :math:`(B, S, C)`.
        Both outputs have the same dtype as ``x``.

    Raises:
        TypeError: If a dtype is outside the documented set or a tensor dtype
            differs from ``x`` / ``float32`` as required.
        ValueError: If a rank, shape, ``channels`` or ``eps`` violates the
            portable operator contract.
        RuntimeError: If the shared bridge or the installed CANN operator is
            unavailable, or the native operator rejects chip-specific constraints.

    Note:
        Ascend PyNative supports first-order gradients for all five tensor
        inputs via ``aclnnTextGatedResidualGrad``; higher-order gradients are
        not supported. The forward saves ``inv_rms`` (FP32), ``down_pre_act``
        and ``up_pre_act`` internally, and the backward returns gradients only
        for inputs that require them. With gradients disabled or all inputs
        frozen, only the forward kernel runs.
        SoC-dependent C/H/R and backward workspace limits are enforced by the
        installed CANN ``ops-transformer`` package; a Python wrapping wheel
        alone does not supply the kernel device libraries. The shared
        MSAdapter bridge is prebuilt with MindSpore and loaded on first use.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import msadapter as torch
        >>> from cann_ops_transformer import text_gated_residual
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> x = torch.randn((2, 8, 1024), dtype=torch.float16)
        >>> w_down = torch.randn((128, 1024), dtype=torch.float16)
        >>> w_up = torch.randn((1024, 128), dtype=torch.float16)
        >>> w_gate = torch.randn((4, 1024), dtype=torch.float16)
        >>> mixed, inject = text_gated_residual(x, w_down, w_up, w_gate, channels=4)
        >>> print(tuple(mixed.shape), tuple(inject.shape))
        (2, 8, 256) (2, 8, 4)
    """
    _check_inputs(x, w_down, w_up, w_gate, channels, gamma, eps)
    needs_backward = _needs_backward((x, w_down, w_up, w_gate, gamma))
    if needs_backward:
        mixed, inject = _TextGatedResidualFunction.apply(x, w_down, w_up, w_gate, gamma, channels, eps)
    else:
        mixed, inject, _, _, _ = _extension().text_gated_residual(
            x, w_down, w_up, w_gate, channels, gamma, eps, False
        )
    return mixed if w_gate is None else (mixed, inject)


__all__ = ["text_gated_residual"]
