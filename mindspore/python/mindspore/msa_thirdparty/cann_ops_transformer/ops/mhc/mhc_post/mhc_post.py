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
"""MindSpore bridge for the native CANN MhcPost operator."""

from mindspore import msadapter as torch

MAIN_DTYPES = ("float16", "bfloat16")
ACCUMULATOR_DTYPE = "float32"


def _dtype_name(tensor):
    # ``str(ms.float16)`` is "Float16" while ``repr`` is "mindspore.float16";
    # the lower-case spelling is the stable one used by the contract checks.
    return repr(tensor.dtype).rsplit(".", maxsplit=1)[-1]


def _check_rank(tensor, name, ranks):
    if tensor.dim() not in ranks:
        raise ValueError(f"{name} must be a 3D (TND) or 4D (BSND) tensor, but got {tensor.dim()}D")


def _check_main_dtype(tensor, name, reference=None):
    dtype = _dtype_name(tensor)
    if dtype not in MAIN_DTYPES:
        raise TypeError(f"{name} dtype must be float16 or bfloat16, but got {tensor.dtype}")
    if reference is not None and tensor.dtype != reference.dtype:
        raise TypeError(f"{name} dtype must be same as x dtype, but got {tensor.dtype} and {reference.dtype}")


def _check_accumulator_dtype(tensor, name):
    if _dtype_name(tensor) != ACCUMULATOR_DTYPE:
        raise TypeError(f"{name} dtype must be float32, but got {tensor.dtype}")


def _check_inputs(x, h_res, h_out, h_post):
    """Validate common tensor relationships; leave SoC limits to CANN.

    The native provider selects A2/A3 versus A5 constraints. In particular,
    missing h_res, N != 4 and unaligned D are valid A5 calls. Duplicating the
    A2 checks here would reject them before the existing optional-input bridge.
    """
    _check_rank(x, "x", (3, 4))
    _check_main_dtype(x, "x")
    _check_main_dtype(h_out, "h_out", x)
    _check_accumulator_dtype(h_post, "h_post")
    n = x.shape[-2]
    dim = x.shape[-1]
    if h_res is not None:
        _check_rank(h_res, "h_res", (x.dim(),))
        _check_accumulator_dtype(h_res, "h_res")
        expected_h_res = tuple(x.shape[:-1]) + (n,)
        if tuple(h_res.shape) != expected_h_res:
            raise ValueError(f"h_res must have shape {expected_h_res}, but got {tuple(h_res.shape)}")
    expected_h_out = tuple(x.shape[:-2]) + (dim,)
    if tuple(h_out.shape) != expected_h_out:
        raise ValueError(f"h_out must have shape {expected_h_out}, but got {tuple(h_out.shape)}")
    expected_h_post = tuple(x.shape[:-1])
    if tuple(h_post.shape) != expected_h_post:
        raise ValueError(f"h_post must have shape {expected_h_post}, but got {tuple(h_post.shape)}")


def _extension():
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().cann_ops_transformer


# Reverse mode uses forward(ctx, ...) and backward. Overriding setup_context would change the calling convention.
class _MhcPost(torch.autograd.Function):  # pylint: disable=abstract-method
    """Connect the native Post mapping to its first-order gradient operator."""

    @staticmethod
    def forward(ctx, x, h_res, h_out, h_post):
        """Save only tensors, including frozen inputs needed by other gradients."""
        if h_res is None:
            ctx.save_for_backward(x, h_out, h_post)
        else:
            ctx.save_for_backward(x, h_out, h_post, h_res)
        return _extension().mhc_post(x, h_res, h_out, h_post)

    @staticmethod
    def backward(ctx, grad_output):
        """Return a gradient for each tensor input in the public argument order."""
        x, h_out, h_post, *residual = ctx.saved_tensors
        h_res = residual[0] if residual else None
        dx, d_res, d_out, d_post = _extension().mhc_post_backward(
            grad_output.contiguous(), x, h_res, h_out, h_post)
        return dx, d_res if h_res is not None else None, d_out, d_post


def mhc_post(x, h_res, h_out, h_post):
    r"""Run the MHC (Manifold-Constrained Hyper-Connection) Post mapping on Ascend.

    The operator first applies the residual mapping through ``h_res`` and the
    post mapping of the previous layer output ``h_out`` through ``h_post``, then
    adds the residual connection:

    .. math::

        x_{l+1}[i, :] = H_{t}^{post}[i] \cdot h_{l}^{out}[:]
                        + \sum_{j=0}^{n-1} H_{l}^{res}[j, i] \cdot x_{l}[j, :]

    Args:
        x (Tensor): FP16/BF16 current-layer input, shaped :math:`(T, n, D)` or
            :math:`(B, S, n, D)`. ``n`` is ``4`` and ``D`` must satisfy ``0 < D < 100000``
            and be 128-aligned on Ascend A2/A3.
        h_res (Union[Tensor, None]): FP32 residual connection matrix, shaped
            :math:`(T, n, n)` or :math:`(B, S, n, n)`. Required on Ascend A2/A3.
        h_out (Tensor): FP16/BF16 previous-layer output, shaped :math:`(T, D)`
            or :math:`(B, S, D)`. Its dtype must equal ``x``'s dtype.
        h_post (Tensor): FP32 post mapping matrix, shaped :math:`(T, n)` or
            :math:`(B, S, n)`.

    Returns:
        Tensor, with the same dtype and shape as ``x``.

    Raises:
        TypeError: If a dtype is outside the documented set or a main input
            dtype differs from ``x``.
        ValueError: If a rank or shape violates the operator contract.
        RuntimeError: If the shared bridge or the installed CANN operator is
            unavailable, or the native operator rejects chip-specific constraints.

    Note:
        Ascend PyNative supports first-order gradients via ``mhc_post_backward``.
        With gradients disabled or all inputs frozen, only the forward kernel runs.
        ``h_res`` may be ``None`` only on Ascend 950 (the provider gates that on
        ``DAV_3510``); on Ascend A2/A3 a missing ``h_res`` is rejected instead of
        silently degrading to a direct residual connection.
        The operator ships with the CANN ``ops-transformer`` package; a Python
        wrapping wheel alone does not supply the kernel device libraries.
        The shared MSAdapter bridge is prebuilt with MindSpore and loaded on
        first use; it is not a complete MindSpore wheel build.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import msadapter as torch
        >>> from cann_ops_transformer import mhc_post
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> x = torch.zeros((2, 4, 128), dtype=torch.float32).astype(torch.float16)
        >>> h_res = torch.zeros((2, 4, 4), dtype=torch.float32)
        >>> h_out = torch.zeros((2, 128), dtype=torch.float32).astype(torch.float16)
        >>> h_post = torch.zeros((2, 4), dtype=torch.float32)
        >>> y = mhc_post(x, h_res, h_out, h_post)
        >>> print(tuple(y.shape))
        (2, 4, 128)
    """
    inputs = (x, h_res, h_out, h_post)
    _check_inputs(*inputs)
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in inputs):
        return _MhcPost.apply(*inputs)
    return _extension().mhc_post(*inputs)


__all__ = ["mhc_post"]
