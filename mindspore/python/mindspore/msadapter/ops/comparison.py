"""comparison op"""
from types import SimpleNamespace

import numpy as np
import msadapter
from msadapter._ops import OpOverload, _dispatch_mode, _mode_stack

import mindspore
from mindspore import ops
from mindspore.common._grad_function import _Function

from ..configs import use_pyboost, HAS_OP_PLUGIN
from ._inner import call_ms_func

# allclose
has_allclose = hasattr(mindspore.mint, 'allclose')
def allclose(input, other, rtol=1e-05, atol=1e-08, equal_nan=False):
    if use_pyboost() and has_allclose:
        return mindspore.mint.allclose(input, other, rtol=rtol, atol=atol, equal_nan=equal_nan)
    return np.allclose(input.numpy(), other.numpy(), rtol, atol, equal_nan)

# argsort
has_argsort = hasattr(mindspore.mint, 'argsort')
def argsort(input, dim=-1, descending=False, stable=False):
    if use_pyboost() and has_argsort:
        return mindspore.mint.argsort(input, dim=dim, descending=descending, stable=stable)
    return sort(input, dim=dim, descending=descending, stable=stable)[1]

# eq
has_eq = hasattr(mindspore.mint, 'eq')
def eq(input, other, *, out=None):
    if use_pyboost() and has_eq:
        return call_ms_func(mindspore.mint.eq, input, other, out=out)
    return call_ms_func(ops.eq, input, other, out=out)

# equal
has_equal = hasattr(mindspore.mint, 'equal')
def equal(input, other):
    """Return whether the tensors have the same shape and element values."""
    if input.shape != other.shape:
        return False
    if input.device.type == other.device.type == 'cpu':
        if has_equal and HAS_OP_PLUGIN:
            return mindspore.mint.equal(input, other)
        # The native CPU Equal kernel does not accept BF16. FP32 represents
        # every BF16 value exactly, including the original NaN semantics.
        with msadapter.device("cpu"):
            if input.dtype == mindspore.bfloat16:
                input = input.float()
            if other.dtype == mindspore.bfloat16:
                other = other.float()
            return bool(ops.eq(input, other).all().item())
    if has_equal and use_pyboost() and input.device.type == other.device.type == 'npu':
        return mindspore.mint.equal(input, other)
    return bool(eq(input, other).all().item())

# ge
def ge(input, other):
    return ops.ge(input, other)

# gt
has_gt = hasattr(mindspore.mint, 'gt')
def gt(input, other, *, out=None):
    if use_pyboost() and has_gt:
        return call_ms_func(mindspore.mint.gt, input, other, out=out)
    return call_ms_func(ops.gt, input, other, out=out)


# greater
has_greater = hasattr(mindspore.mint, 'greater')
def greater(input, other, *, out=None):
    return gt(input, other, out=out)

# isclose
has_isclose = hasattr(mindspore.mint, 'isclose')
def isclose(input, other, rtol=1e-05, atol=1e-08, equal_nan=False):
    if use_pyboost() and has_isclose:
        return mindspore.mint.isclose(input, other, rtol, atol, equal_nan)
    return mindspore.tensor(np.isclose(input.numpy(), other.numpy(), rtol, atol, equal_nan))

# isfinite
has_isfinite = hasattr(mindspore.mint, 'isfinite')
def isfinite(input):
    if use_pyboost() and has_isfinite:
        return mindspore.mint.isfinite(input)
    return ops.isfinite(input)

# isin
has_isin = hasattr(mindspore.mint, 'isin')
def isin(elements, test_elements, *, assume_unique=False, invert=False):
    """Return a boolean mask of membership in test_elements, optionally inverted."""
    if has_isin and HAS_OP_PLUGIN and mindspore.get_context('device_target') == 'CPU':
        return mindspore.mint.isin(elements, test_elements, assume_unique=assume_unique, invert=invert)
    input_shape = elements.shape
    elements = elements.ravel().expand_dims(-1)
    test_elements = test_elements.ravel()
    included = ops.equal(elements, test_elements)
    # F.reduce_sum only supports float
    res = ops.sum(included.int(), -1).astype(mindspore.bool_)
    res = ops.logical_not(res) if invert else res
    return res.reshape(input_shape)

# isinf
has_isinf = hasattr(mindspore.mint, 'isinf')
def isinf(input):
    if use_pyboost() and has_isinf:
        return mindspore.mint.isinf(input)
    if input.dtype in (mindspore.int32, mindspore.int64):
        input = input.to(mindspore.float32)
    return ops.isinf(input)

# isposinf

# isneginf

# isnan
has_isnan = hasattr(mindspore.mint, 'isnan')
def isnan(input):
    if use_pyboost() and has_isnan:
        return mindspore.mint.isnan(input)
    if input.dtype in (mindspore.int32, mindspore.int64):
        input = input.to(mindspore.float32)
    return ops.isnan(input)

# isreal

# kthvalue

# le
has_le = hasattr(mindspore.mint, 'le')
def le(input, other, *, out=None):
    if use_pyboost() and has_le:
        return call_ms_func(mindspore.mint.le, input, other, out=out)
    return call_ms_func(ops.le, input, other, out=out)

# less_equal
has_less_equal = hasattr(mindspore.mint, 'less_equal')
def less_equal(input, other, *, out=None):
    return le(input, other, out=out)

# lt
has_lt = hasattr(mindspore.mint, 'lt')
def lt(input, other, *, out=None):
    if use_pyboost() and has_lt:
        return call_ms_func(mindspore.mint.lt, input, other, out=out)
    return call_ms_func(ops.lt, input, other, out=out)

# less
has_less = hasattr(mindspore.mint, 'less')
def less(input, other, *, out=None):
    return lt(input, other, out=out)

# maximum
has_maximum = hasattr(mindspore.mint, 'maximum')
def maximum(input, other, *, out=None):
    if use_pyboost() and has_maximum:
        return call_ms_func(mindspore.mint.maximum, input, other, out=out)
    return call_ms_func(ops.maximum, input, other, out=out)

# minimum
has_minimum = hasattr(mindspore.mint, 'minimum')
def minimum(input, other, *, out=None):
    if use_pyboost() and has_minimum:
        return call_ms_func(mindspore.mint.minimum, input, other, out=out)
    return call_ms_func(ops.minimum, input, other, out=out)


# fmax
def fmax(input, other):
    return ops.fmax(input, other)

# fmin
def fmin(input, other):
    return ops.fmin(input, other)

# ne
has_ne = hasattr(mindspore.mint, 'ne')
def ne(input, other, *, out=None):
    if use_pyboost() and has_ne:
        return call_ms_func(mindspore.mint.ne, input, other, out=out)
    return call_ms_func(ops.ne, input, other, out=out)

# not_equal
has_not_equal = hasattr(mindspore.mint, 'not_equal')
def not_equal(input, other):
    return ne(input, other)

# sort
has_sort = hasattr(mindspore.mint, 'sort')
def sort(input, dim=-1, descending=False, *, stable=False):
    """Return sorted values and int64 indices with tuple and attribute access."""
    if use_pyboost() and has_sort and (HAS_OP_PLUGIN or input.device.type != "cpu"):
        values, indices = mindspore.mint.sort(input, dim=dim, descending=descending, stable=stable)
    else:
        values, indices = ops.sort(input, dim, descending)
    return _SortResult((values, indices.to(mindspore.int64)))

# topk
has_topk = hasattr(mindspore.mint, 'topk')


class _TopkResult(tuple):
    """Expose named fields without copying the backend tensors."""

    __slots__ = ()

    @property
    def values(self):
        """The selected values, also available at index zero."""
        return self[0]

    @property
    def indices(self):
        """The selected indices, also available at index one."""
        return self[1]


class _SortResult(_TopkResult):
    """Sort and topk both return a values/indices pair."""

    __slots__ = ()


def _topk_impl(input, k, dim=-1, largest=True, sorted=True):  # pylint: disable=redefined-builtin
    if use_pyboost() and has_topk:
        result = mindspore.mint.topk(input, k, dim, largest, sorted)
    else:
        result = ops.topk(input, k, dim, largest, sorted)
    return tuple(result)


class _TopkOp(OpOverload):
    """Use a single overload identity for policy lookup and redispatch."""

    # Both outputs are fresh tensors, so SAC can detach them without view aliasing.
    _schema = SimpleNamespace(returns=(SimpleNamespace(alias_info=None), SimpleNamespace(alias_info=None)))

    @property
    def default(self):
        """Return the default TopK overload."""
        return self

    def __call__(self, *args, **kwargs):
        return _dispatch_mode(self, args, kwargs)


_topk_op = _TopkOp("aten.topk.default", _topk_impl)


class _ModeTopk(_Function):  # pylint: disable=abstract-method
    """Keep TopK autograd above mode dispatch, including detached cache hits."""

    @staticmethod
    def forward(ctx, source, k, dim, largest, sorted_output):  # pylint: disable=arguments-differ
        values, indices = _topk_op(source, k, dim, largest, sorted_output)
        ctx.save_for_backward(indices)
        ctx.input_shape = source.shape
        ctx.dim = dim
        ctx.mark_non_differentiable(indices)
        return values, indices

    @staticmethod
    def backward(ctx, grad_values, grad_indices):  # pylint: disable=arguments-differ
        del grad_indices
        (indices,) = ctx.saved_tensors
        grad = grad_values
        if ctx.input_shape:
            grad = mindspore.mint.scatter(grad_values.new_zeros(ctx.input_shape), ctx.dim, indices, grad_values)
        return grad, None, None, None, None


def topk(input, k, dim=-1, largest=True, sorted=True):
    """Return the selected values and indices, respecting active modes."""
    op = _topk_impl
    if _mode_stack.get():
        op = _ModeTopk.apply if getattr(input, "requires_grad", False) and msadapter.is_grad_enabled() else _topk_op
    return _TopkResult(op(input, k, dim, largest, sorted))

# msort
def msort(input):
    return sort(input, dim=0)

__all__ = [
    'allclose',
    'argsort',
    'eq',
    'equal',
    'ge',
    'gt',
    'greater',
    'isclose',
    'isfinite',
    'isin',
    'isinf',
    # isposinf,
    # isneginf,
    'isnan',
    # isreal,
    # kthvalue,
    'le',
    'less_equal',
    'lt',
    'less',
    'maximum',
    'minimum',
    'fmax',
    'fmin',
    'ne',
    'not_equal',
    'sort',
    'topk',
    'msort',
]
