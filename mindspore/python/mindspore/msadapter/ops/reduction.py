"""reduction op"""
import math
import numbers
from collections import namedtuple
import msadapter
import mindspore
from mindspore import ops
from mindspore.ops._primitive_cache import _get_cache_prim
from mindspore.common._grad_function import _Function
from ..configs import use_pyboost, DEVICE_TARGET, HAS_OP_PLUGIN

from ._inner import call_ms_func

_CummaxResult = namedtuple("_CummaxResult", ("values", "indices"))


def cummax(input, dim):
    """Return cumulative maxima and their indices along the requested dimension."""
    values, indices = mindspore.mint.cummax(input, dim)
    return _CummaxResult(values, indices.to(mindspore.int64))

# argmax
has_argmax = hasattr(mindspore.mint, 'argmax')
def argmax(input, dim=None, keepdim=False):
    if use_pyboost() and has_argmax:
        return mindspore.mint.argmax(input, dim, keepdim)
    return ops.argmax(input, dim, keepdim)

# argmin
has_argmin = hasattr(mindspore.mint, 'argmin')
def argmin(input, dim=None, keepdim=False):
    if use_pyboost() and has_argmin:
        return mindspore.mint.argmin(input, dim, keepdim)
    return ops.argmin(input, dim, keepdim)

# amax
has_amax = hasattr(mindspore.mint, 'amax')
def amax(input, dim=None, keepdim=False):
    """Reduce maxima over the requested dimensions, defaulting to all dimensions."""
    if dim is None:
        dim = tuple(range(input.ndim))
    if use_pyboost() and has_amax:
        return mindspore.mint.amax(input, dim, keepdim)
    return ops.amax(input, dim, keepdim)

# amin
has_amin = hasattr(mindspore.mint, 'amin')
def amin(input, dim=None, keepdim=False):
    """Reduce minima over the requested dimensions, defaulting to all dimensions."""
    if dim is None:
        dim = tuple(range(input.ndim))
    if use_pyboost() and has_amin:
        return mindspore.mint.amin(input, dim, keepdim)
    return ops.amin(input, dim, keepdim)

# aminmax
def aminmax(input, *, dim=None, keepdim=False):
    if dim is None:
        dim = ()
    return amin(input, dim, keepdim), amax(input, dim, keepdim)

# all
has_all = hasattr(mindspore.mint, 'all')
def all(input, dim=None, keepdim=False, *, dtype=None):
    if use_pyboost() and has_all:
        return mindspore.mint.all(input, dim, keepdim).to(input.dtype)
    return ops.all(input, dim, keepdim).to(input.dtype)

# any
has_any = hasattr(mindspore.mint, 'any')
def any(input, dim=None, keepdim=False, *, out=None):
    if use_pyboost() and has_any:
        if dim is None:
            return call_ms_func(mindspore.mint.any, input, out=out)
        return call_ms_func(mindspore.mint.any, input, dim, keepdim, out=out)
    return call_ms_func(ops.any, input, dim, out=out)

# max
has_max = hasattr(mindspore.mint, 'max')
def max(*args, **kwargs):
    return mindspore.mint.max(*args, **kwargs)

# min
has_min = hasattr(mindspore.mint, 'min')
def min(*args, **kwargs):
    return mindspore.mint.min(*args, **kwargs)

# dist


# logsumexp
has_logsumexp = hasattr(mindspore.mint, 'logsumexp')
def logsumexp(input, dim, keepdim=False):
    if use_pyboost() and has_logsumexp:
        return mindspore.mint.logsumexp(input, dim, keepdim)
    return ops.logsumexp(input, dim, keepdim)

# mean
has_mean = hasattr(mindspore.mint, 'mean')


def _mean(tensor, dim, keepdim, dtype):
    if use_pyboost() and has_mean:
        return mindspore.mint.mean(tensor, dim, keepdim, dtype=dtype)
    out = ops.mean(tensor, dim, keepdim)
    if dtype is not None:
        out = out.astype(dtype)
    return out


class _AscendMean(_Function):  # pylint: disable=abstract-method
    """Divide the sensitivity by the reduction size before expanding it."""

    @staticmethod
    def forward(ctx, tensor, dim, keepdim):
        """Save the broadcast shape and reduction size for the native mean result."""
        result = _mean(tensor, dim, keepdim, None)
        axes = (int(dim),) if isinstance(dim, numbers.Integral) else dim
        rank = tensor.ndim
        # Both None and an empty dimension sequence reduce all axes.
        reduced = {axis % rank for axis in axes} if axes else set(range(rank))
        ctx.input_shape = tuple(tensor.shape)
        ctx.grad_shape = tuple(1 if i in reduced else size for i, size in enumerate(ctx.input_shape))
        ctx.count = math.prod(ctx.input_shape[i] for i in reduced)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        """Scale the upstream gradient in FP32 and broadcast it to the input shape."""
        # Multiplying by a rounded reciprocal changes FP32 results for sizes such as 3584.
        # An explicit sensitivity can be lower precision even for a FP32 output.
        if grad_output.dtype in (mindspore.float16, mindspore.bfloat16):
            grad_output = grad_output.to(mindspore.float32)
        grad = grad_output / ctx.count
        return grad.reshape(ctx.grad_shape).expand(ctx.input_shape), None, None


def mean(input, dim=None, keepdim=False, *, dtype=None):
    """Return the mean over the requested dimensions."""
    if (input.dtype == mindspore.float32 and dtype in (None, mindspore.float32) and input.requires_grad
            and mindspore.get_context("mode") == mindspore.PYNATIVE_MODE and msadapter.is_grad_enabled()
            and input.device.type == "npu" and input.ndim and 0 not in input.shape):
        return _AscendMean.apply(input, dim, keepdim)
    return _mean(input, dim, keepdim, dtype)

# nanmean


# median
has_median = hasattr(mindspore.mint, 'median')
def median(input, dim=-1, keepdim=False):
    if use_pyboost() and has_median:
        return mindspore.mint.median(input, dim, keepdim)
    return ops.median(input, dim, keepdim)

# nanmedian
def nanmedian(input, dim=-1, keepdim=False):
    return ops.nanmedian(input, dim, keepdim)

# mode


# norm
has_norm = hasattr(mindspore.mint, 'norm')
def norm(input, p='fro', dim=None, keepdim=False, out=None, dtype=None):
    if use_pyboost() and has_norm:
        return call_ms_func(mindspore.mint.norm, input, p, dim, keepdim, out=out, dtype=dtype)
    return call_ms_func(ops.norm, input, p, dim, keepdim, out=out, dtype=dtype)

# nansum
has_nansum = hasattr(mindspore.mint, 'nansum')
def nansum(input, dim=None, keepdim=False, *, dtype=None):
    if use_pyboost() and has_nansum:
        return mindspore.mint.nansum(input, dim, keepdim, dtype=dtype)
    return ops.nansum(input, dim, keepdim, dtype=dtype)

# prod
has_prod = hasattr(mindspore.mint, 'prod')
def prod(input, dim=None, keepdim=False, *, dtype=None):
    if use_pyboost() and has_prod:
        return mindspore.mint.prod(input, dim, keepdim, dtype=dtype)
    return ops.prod(input, dim, keepdim).to(dtype)

# quantile
def quantile(input, q, dim=None, keepdim=False, *, interpolation='linear'):
    return ops.quantile(input, q, dim, keepdim)

# nanquantile
def nanquantile(input, q, dim=None, keepdim=False, *, interpolation='linear'):
    return ops.quantile(input, q, dim, keepdim)

# std
has_std = hasattr(mindspore.mint, 'std')
def std(input, dim=None, *, correction=1, keepdim=False):
    """Compute the standard deviation over the requested dimensions."""
    if use_pyboost() and has_std:
        return mindspore.mint.std(input, dim=dim, correction=correction, keepdim=keepdim)
    if DEVICE_TARGET == 'GPU':
        unbiased = bool(correction)
        if dim is None:
            dim = ()
        if isinstance(dim, int):
            dim = (dim,)
        _std = _get_cache_prim(ops.ReduceStd)(dim, unbiased, keepdim)
        _std.set_device('CPU')
        return _std(input)[0]
    return ops.std(input, dim, correction, keepdim)

# std_mean
has_std_mean = hasattr(mindspore.mint, 'std_mean')
def std_mean(input, dim=None, *, correction=1, keepdim=False):
    if use_pyboost and has_std_mean:
        return mindspore.mint.std_mean(input, dim=dim, correction=correction, keepdim=keepdim)
    return std(input, dim, correction=correction, keepdim=keepdim), \
        mean(input, dim, keepdim)

# sum
has_sum = hasattr(mindspore.mint, 'sum')
def sum(input, dim=None, keepdim=False, *, dtype=None):
    if use_pyboost() and has_sum:
        return mindspore.mint.sum(input, dim, keepdim, dtype=dtype)
    return ops.sum(input, dim, keepdim, dtype=dtype)

# unique
has_unique = hasattr(mindspore.mint, 'unique')
def unique(input, sorted=True, return_inverse=False, return_counts=False, dim=None):
    """Return unique elements and optionally their inverse indices and counts."""
    if has_unique and (HAS_OP_PLUGIN or mindspore.get_context('device_target') != 'CPU'):
        return mindspore.mint.unique(input, sorted, return_inverse, return_counts, dim)

    if dim is not None:
        raise NotImplementedError("unique with dim is not supported on CPU without ms_op_plugin.")

    out, inverse = ops.unique(input)
    # Match the sorted CPU result and remap its inverse indices together.
    out, order = ops.sort(out)
    inverse_order = ops.argsort(order)
    inverse = ops.gather(inverse_order, inverse, 0).astype(mindspore.int64)
    outs = (out,)
    if return_inverse:
        outs += (inverse,)
    if return_counts:
        counts = ops.unsorted_segment_sum(
            ops.ones_like(inverse).astype(mindspore.int64), inverse, out.shape[0])
        outs += (counts,)
    return outs if len(outs) > 1 else outs[0]

# unique_consecutive
has_unique_consecutive = hasattr(mindspore.mint, 'unique_consecutive')
def unique_consecutive(input, return_inverse=False, return_counts=False, dim=None):
    if use_pyboost() and has_unique_consecutive:
        return mindspore.mint.unique_consecutive(input, return_inverse, return_counts, dim)
    return ops.unique_consecutive(input, return_inverse, return_counts, dim)

# var
has_var = hasattr(mindspore.mint, 'var')
def var(input, dim=None, *, correction=1, keepdim=False):
    if use_pyboost and has_var:
        return mindspore.mint.var(input, dim=dim, correction=correction, keepdim=keepdim)
    return pow(std(input, dim, correction=correction, keepdim=keepdim), 2)

# var_mean
has_var_mean = hasattr(mindspore.mint, 'var_mean')
def var_mean(input, dim=None, *, correction=1, keepdim=False):
    if use_pyboost and has_var_mean:
        return mindspore.mint.var_mean(input, dim=dim, correction=correction, keepdim=keepdim)
    return pow(std(input, dim, correction=correction, keepdim=keepdim), 2), \
        mean(input, dim, keepdim)

# count_nonzero
has_count_nonzero = hasattr(mindspore.mint, 'count_nonzero')
def count_nonzero(input, dim=None):
    if use_pyboost() and has_count_nonzero:
        return mindspore.mint.count_nonzero(input, dim)
    if dim is None:
        dim = ()
    return ops.count_nonzero(input, dim)

__all__ = [
    'all', 'amax', 'amin', 'aminmax', 'any', 'argmax', 'argmin', 'count_nonzero', 'logsumexp', 'max', 'mean',
    'median', 'min', 'nanmedian', 'nanquantile', 'nansum', 'norm', 'prod', 'quantile', 'std', 'std_mean', 'sum',
    'unique', 'unique_consecutive', 'var', 'var_mean', 'cummax'
]
