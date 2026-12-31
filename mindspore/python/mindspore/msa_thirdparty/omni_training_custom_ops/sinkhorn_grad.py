"""Omni mHC Sinkhorn backward operator."""
import msadapter as torch
from msadapter.library import Library, impl


_LIB = Library("custom", "FRAGMENT")
_LIB.define("npu_sinkhorn_grad(Tensor grad_output, Tensor norm_out, Tensor sum_out) -> (Tensor)")


@impl(_LIB, "npu_sinkhorn_grad", "Meta")
def _sinkhorn_grad_meta(grad_output, norm_out, sum_out):
    del norm_out, sum_out
    return torch.empty(tuple(grad_output.shape), dtype=grad_output.dtype, device="meta")


@impl(_LIB, "npu_sinkhorn_grad", "PrivateUse1")
def npu_sinkhorn_grad(grad_output, norm_out, sum_out):
    """
    Compute the explicit gradient of mHC Sinkhorn normalization in PyNative mode.

    Import ``omni_training_custom_ops`` with the Omni training OPP available on Ascend.
    Supply the two iteration-major caches from the same forward pass with ``out_flag=1``.

    Args:
        grad_output (Tensor): Incoming float32 gradient of shape ``(*P, N, N)``,
            where P is ``(T,)`` or ``(B, S)``.
        norm_out (Tensor): Saved float32 matrices of shape ``(2*num_iters, N, N, *P)``
            for 1 to 100 iterations.
        sum_out (Tensor): Saved float32 sums of shape ``(2*num_iters, N, *P)``.

    Returns:
        Tensor, the input gradient with the same shape and dtype as `grad_output`.

    Raises:
        RuntimeError: If the device rejects incompatible cache dimensions.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import msadapter as torch
        >>> import omni_training_custom_ops
        >>> dy = torch.randn(1024, 4, 4, device="npu", dtype=torch.float32)
        >>> norm = torch.full((40, 4, 4, 1024), 0.25, device="npu", dtype=torch.float32)
        >>> sums = torch.ones((40, 4, 1024), device="npu", dtype=torch.float32)
        >>> dx = torch.ops.custom.npu_sinkhorn_grad(dy, norm, sums)
        >>> print(tuple(dx.shape))
        (1024, 4, 4)

    .. versionadded:: 3.0.0beta
    """
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().omni_training_custom_ops.npu_sinkhorn_grad(grad_output, norm_out, sum_out)
