"""Omni mHC Sinkhorn normalization on Ascend."""
import msadapter as torch
from msadapter.library import Library, impl


_LIB = Library("custom", "FRAGMENT")
_LIB.define("npu_sinkhorn(Tensor x, *, int out_flag=0, float eps = 1e-6, int num_iters=20) -> (Tensor, Tensor, Tensor)")


@impl(_LIB, "npu_sinkhorn", "Meta")
def _sinkhorn_meta(x, *, out_flag=0, eps=1e-6, num_iters=20):
    del eps
    shape = tuple(x.shape)
    if len(shape) not in (3, 4) or shape[-2] != shape[-1] or shape[-1] <= 0 or num_iters <= 0:
        raise RuntimeError("npu_sinkhorn expects [T, N, N] or [B, S, N, N] and positive N and num_iters")
    prefix, n = shape[:-2], shape[-1]
    norm = (2 * num_iters, n, n, *prefix) if out_flag else (0,)
    sums = (2 * num_iters, n, *prefix) if out_flag else (0,)
    return tuple(torch.empty(size, dtype=x.dtype, device="meta") for size in (shape, norm, sums))


@impl(_LIB, "npu_sinkhorn", "PrivateUse1")
def npu_sinkhorn(x, *, out_flag=0, eps=1e-6, num_iters=20):
    """
    Apply Sinkhorn normalization to mHC mixing matrices in PyNative mode.

    Import ``omni_training_custom_ops`` to register the operator. The Ascend environment
    must provide the Omni training OPP for the target device. Use the explicit
    ``npu_sinkhorn_grad`` operator with the saved tensors for the backward pass.

    Args:
        x (Tensor): Nonempty float32 matrices with shape ``(T, N, N)`` or ``(B, S, N, N)``.
            The supported matrix sizes are 4, 6 and 8.

    Keyword Args:
        out_flag (int, optional): Set to 1 to save both caches. Default: ``0``.
        eps (float, optional): Positive normalization stabilizer. Default: ``1e-6``.
        num_iters (int, optional): Iteration count from 1 to 100. Default: ``20``.

    Returns:
        A tuple of three float32 tensors. The first has the same shape as `x`. With
        ``out_flag=1``, the other two have shapes ``(2*num_iters, N, N, *P)`` and
        ``(2*num_iters, N, *P)``, where P is the leading shape of `x`.
        With ``out_flag=0``, both have shape ``(0,)``.

    Raises:
        RuntimeError: If the device input is empty or is not a batch of square matrices,
            or if the device rejects the attributes. Only 0 and 1 are valid for `out_flag`.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import msadapter as torch
        >>> import omni_training_custom_ops
        >>> x = torch.randn(1024, 4, 4, dtype=torch.float32, device="npu")
        >>> y, norm, sums = torch.ops.custom.npu_sinkhorn(x, out_flag=1)
        >>> print(tuple(norm.shape))
        (40, 4, 4, 1024)

    .. versionadded:: 3.0.0beta
    """
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().omni_training_custom_ops.npu_sinkhorn(x, out_flag, eps, num_iters)
