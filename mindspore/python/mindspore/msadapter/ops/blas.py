"""blas op"""
# Public BLAS signatures must accept the PyTorch keyword "input".
# pylint: disable=redefined-builtin
import msadapter

import mindspore
from mindspore import ops
from ..configs import use_pyboost, on_orange_pi, use_mint_pynative
from ._inner import call_ms_func
from ._promotion import promote_tensors

# addbmm
has_addbmm = hasattr(mindspore.mint, 'addbmm')
def addbmm(input, batch1, batch2, *, beta=1, alpha=1, out=None):
    if use_pyboost() and has_addbmm:
        return call_ms_func(mindspore.mint.addbmm, input, batch1, batch2, beta=beta, alpha=alpha, out=out)
    return call_ms_func(ops.addbmm, input, batch1, batch2, beta=beta, alpha=alpha, out=out)

# addmm
has_addmm = hasattr(mindspore.mint, 'addmm')
def addmm(input, mat1, mat2, *, beta=1, alpha=1):
    if use_pyboost() and has_addmm:
        return mindspore.mint.addmm(input, mat1, mat2, beta=beta, alpha=alpha)
    return ops.addmm(input, mat1, mat2, beta=beta, alpha=alpha)

# addmv


# addr


# baddbmm
has_baddbmm = hasattr(mindspore.mint, 'baddbmm')
def baddbmm(input, batch1, batch2, *, beta=1, alpha=1, out=None):
    if use_pyboost() and has_baddbmm:
        return call_ms_func(mindspore.mint.baddbmm, input, batch1, batch2, beta=beta, alpha=alpha, out=out)
    return call_ms_func(ops.baddbmm, input, batch1, batch2, beta=beta, alpha=alpha, out=out)

# bmm
has_bmm = hasattr(mindspore.mint, 'bmm')
def bmm(input, other, *, out=None):
    if on_orange_pi():
        input = input.to(mindspore.float16)
        other = input.to(mindspore.float16)
    if use_pyboost() and has_bmm:
        return call_ms_func(mindspore.mint.bmm, input, other, out=out)
    return call_ms_func(ops.bmm, input, other, out=out)

# chain_matmul


# cholesky

# cholesky_inverse

# cholesky_solve

# dot
has_dot = hasattr(mindspore.mint, 'dot')
def dot(input, other):
    if use_pyboost() and has_dot:
        return mindspore.mint.dot(input, other)
    return (input * other).sum()

# geqrf

# ger

# inner

# inverse

# det

# logdet

# slogdet

# lu

# lu_solve


# lu_unpack

# matmul
has_matmul = hasattr(mindspore.mint, 'matmul')


def _same_ascend_device(left, right, out):
    """Compare native device strings without constructing adapter devices or re-reading aliases."""
    # pylint: disable=protected-access
    device = out._ms_device
    return (device.startswith("Ascend:") and (left is out or left._ms_device == device)
            and (right is out or right is left or right._ms_device == device))


def _can_write_matmul_out(left, right, out):
    """Select plain, non-differentiable BF16 matrices; PyBoost checks storage overlap."""
    tensors = (left, right, out)
    if not all(t.__class__ is mindspore.Tensor for t in tensors):
        return False
    if mindspore.get_context("mode") != mindspore.PYNATIVE_MODE or any(msadapter.AUTO_CAST_ENABLED.values()):
        return False
    if any(t.dtype != mindspore.bfloat16 or t.requires_grad for t in tensors):
        return False
    a, b = left.shape, right.shape
    if (len(a) not in (2, 3) or len(a) != len(b) or a[:-2] != b[:-2] or a[-1] != b[-2]
            or min(a + b) <= 0 or out.shape != a[:-1] + b[-1:]):
        return False
    if not all(t.is_contiguous() for t in tensors):
        return False

    # Native device reads wait for the backend, so check them last.
    return _same_ascend_device(left, right, out)


def matmul(input, other, *, out=None):
    """Multiply matrices, reusing compatible preallocated Ascend outputs."""
    if on_orange_pi():
        input = input.to(mindspore.float16)
        other = other.to(mindspore.float16)
    input, other = promote_tensors(input, other)
    if (use_pyboost() or use_mint_pynative()) and has_matmul:
        if out is not None and _can_write_matmul_out(input, other, out):
            ops.auto_generate.inplace_matmul_op(out, input, other)
            return out
        return call_ms_func(mindspore.mint.matmul, input, other, out=out)
    return call_ms_func(ops.matmul, input, other, out=out)

# matrix_power

# matrix_exp

# mm
has_mm = hasattr(mindspore.mint, 'mm')
def mm(input, other):
    return matmul(input, other)

# mv


# orgqr

# ormqr

# outer
has_outer = hasattr(mindspore.mint, 'outer')
def outer(input, vec2, *, out=None):
    if use_pyboost() and has_outer:
        return call_ms_func(mindspore.mint.outer, input, vec2, out=out)
    return call_ms_func(ops.outer, input, vec2, out=out)

# pinverse


# qr

# svd

# svd_lowrank

# pca_lowrank


# lobpcg


# trapz


# trapezoid


# cumulative_trapezoid


# triangular_solve


# vdot

__all__ = [
    'addbmm',
    'addmm',
    # addmv
    # addr
    'baddbmm',
    'bmm',
    # chain_matmul
    # cholesky
    # cholesky_inverse
    # cholesky_solve
    'dot',
    # geqrf
    # ger
    # inner
    # inverse
    # det
    # logdet
    # slogdet
    # lu
    # lu_solve
    # lu_unpack
    'matmul',
    # matrix_power
    # matrix_exp
    'mm',
    # mv
    # orgqr
    # ormqr
    'outer',
    # pinverse
    # qr
    # svd
    # svd_lowrank
    # pca_lowrank
    # lobpcg
    # trapz
    # trapezoid
    # cumulative_trapezoid
    # triangular_solve
    # vdot
]
