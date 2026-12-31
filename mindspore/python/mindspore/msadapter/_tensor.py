"""Tensor monkey patches for the Torch-compatible MSAdapter frontend."""

# Torch-compatible parameter names intentionally shadow module-level helpers, and
# the wrapper has to touch MindSpore Tensor internals.
# pylint: disable=protected-access,redefined-outer-name
import math
import operator
import warnings
from contextlib import nullcontext
from functools import wraps
from types import FunctionType, MethodType
from typing import Sequence, List
import numpy as np

import msadapter
import mindspore
import mindspore.ops.function.nn_func as nn_func
from mindspore._c_expression import typing
from mindspore._c_expression.typing import Type
from mindspore import Tensor, ops, mint
from mindspore._c_expression import pyboost_detach
from mindspore.common import _no_grad
from mindspore.common.hook_handle import _TensorHookHandle

try:
    from mindspore.common._stub_tensor import StubTensor
except ImportError:
    class StubTensor:
        """Fallback placeholder used when the runtime has no StubTensor."""

try:
    from mindspore._c_expression import TensorPy as Tensor_
except ImportError:
    from mindspore._c_expression import Tensor as Tensor_
from .configs import use_pyboost, MS271, MS28, HAS_OP_PLUGIN

from ._utils import _rebuild_tensor_v2
from ._C.size import Size
from .ops import (transpose, mean, repeat_interleave, unsqueeze, pow, clamp,
                  split, norm, softmax, ceil, cos, log, round,
                  sin, sqrt, square, sub, trunc, abs, exp, floor, gather,
                  matmul, mul, ne, absolute, amax, equal, nan_to_num, addcdiv,
                  addcmul, lerp, triu, as_strided, add as _add, unflatten as _unflatten,
                  unfold as _unfold, sort, topk)
from .ops.other import _diff_impl
from .ops._promotion import normalize_scalar, npu_scalar
from .ops._inner import get_item
from .ops.pointwise import real as _real, imag as _imag
from .types import device as adapter_device
from .overrides import DisableTorchFunction
from ._ms_dispatch_bridge import install_torch_subclass_bridges


MS_PT_DTYPE_MAP = {
    mindspore.float32: 'torch.cuda.FloatTensor',
    mindspore.bfloat16: 'torch.cuda.BFloat16Tensor',
    mindspore.float16: 'torch.cuda.HalfTensor',
}

DTYPE_ELEMENT_SIZE_MAP = {
    mindspore.float64: 8,
    mindspore.int64: 8,
    mindspore.int32: 4,
    mindspore.float32: 4,
    mindspore.int16: 2,
    mindspore.bfloat16: 2,
    mindspore.float16: 2,
    mindspore.bool_: 1,
    mindspore.int8: 1,
    mindspore.uint8: 1
}

PT_MS_DEVICE_TYPE_MAP = {
    'cuda': 'Ascend',
    'npu': 'Ascend',
    'Ascend': 'Ascend',
    'cpu': 'CPU',
    'meta': 'meta'
}

def register_to_tensor(func=None, *, func_name=None, func_names: List[str] = None):
    """Register a patched function on ``Tensor`` and ``StubTensor``."""

    def decorator(f):
        nonlocal func_name, func_names
        if func_name is not None and func_names is not None:
            raise RuntimeError("argument 'func_name' and 'func_names' are mutually exclusive!")
        if func_names and isinstance(func_names, list):
            for func_name in func_names:
                setattr(Tensor, func_name, f)
                setattr(StubTensor, func_name, f)
        else:
            if func_name is None:
                func_name = f.fget.__name__ if isinstance(f, property) else f.__name__
            setattr(Tensor, func_name, f)
            setattr(StubTensor, func_name, f)
        return f
    if func is None:
        return decorator
    return decorator(func)

@register_to_tensor
def _typed_storage(self):
    return TypedStorageProxy(self)

class TypedStorageProxy:
    def __init__(self, tensor):
        self.tensor = tensor
        self.dtyped_size = msadapter._utils._element_size(self.tensor.dtype)

    def _size(self):
        return self.tensor.untyped_storage().size() // self.dtyped_size

    def _resize_(self, new_size):
        return self.tensor.untyped_storage().resize_(new_size * self.dtyped_size)

@register_to_tensor
def unflatten(self, dim, size):
    return _unflatten(self, dim, size)

@register_to_tensor
def unfold(self, dimension, size, step):
    """Return sliding windows with PyTorch Tensor.unfold argument semantics."""
    return _unfold(self, dimension, size, step)

_ori_tensor_setitem = Tensor.__setitem__
_ori_tensor_getitem = Tensor.__getitem__


def _normalize_index(index):
    if isinstance(index, np.integer):
        return int(index)
    if isinstance(index, slice):
        return slice(_normalize_index(index.start), _normalize_index(index.stop), _normalize_index(index.step))
    if isinstance(index, tuple):
        return tuple(_normalize_index(item) for item in index)
    if isinstance(index, list):
        return [_normalize_index(item) for item in index]
    return index


def _is_prefix_mask(tensor, mask):
    """A boolean mask over leading dimensions selects whole rows of features."""
    return 0 < mask.ndim < tensor.ndim and mask.shape == tensor.shape[:mask.ndim]


@register_to_tensor(func_name="__getitem__")
def _getitem(self, index):
    if isinstance(index, mindspore.Tensor) and index.dtype == mindspore.bool_:
        if _is_prefix_mask(self, index):
            return mindspore.ops.gather_nd(self, mindspore.ops.nonzero(index))
        if HAS_OP_PLUGIN and hasattr(mindspore.mint, "masked_select"):
            return mindspore.mint.masked_select(self, index)
        return mindspore.ops.masked_select(self, index)
    return _ori_tensor_getitem(self, _normalize_index(index))


def _can_scatter_masked_values(tensor, mask, value):
    """Only use masked scatter for compatible tensors on the same NPU."""
    return (isinstance(mask, Tensor) and mask.dtype == mindspore.bool_
            and isinstance(value, Tensor) and value.dtype == tensor.dtype
            and tensor.device.type == "npu" and mask.device == tensor.device == value.device)


def _try_masked_assignment(tensor, index, value):
    """Keep exact-shape boolean writes on Ascend. Delegate broadcasting to native indexing."""
    mixed = isinstance(index, tuple) and len(index) == tensor.ndim and bool(index)
    mask = index[-1] if mixed else index
    if not _can_scatter_masked_values(tensor, mask, value):
        return False

    # A trailing boolean mask selects columns of a basic slice. Restrict the
    # prefix to basic indices. Booleans are integers but use advanced indexing.
    if mixed:
        if (mask.ndim != 1 or mask.shape[0] != tensor.shape[-1]
                or not all(isinstance(i, (int, slice)) and not isinstance(i, bool) for i in index[:-1])):
            return False
        view = _ori_tensor_getitem(tensor, index[:-1] + (slice(None),))
        if value.ndim != view.ndim or value.shape[:-1] != view.shape[:-1]:
            return False
        count = value.shape[-1]
    elif _is_prefix_mask(tensor, mask):
        if value.ndim == 0 or value.shape[1:] != tensor.shape[mask.ndim:]:
            return False
        view = tensor
        mask = mask.reshape(tuple(mask.shape) + (1,) * (view.ndim - mask.ndim))
        count = value.shape[0]
    else:
        return False

    # masked_scatter accepts extra source entries, whereas assignment must
    # check the selected extent. Only synchronize after the shape checks.
    if count != mask.sum().item():
        return False
    view.masked_scatter_(mask.expand_as(view), value)
    return True


@register_to_tensor(func_name="__setitem__")
def _setitem(self, index, value):
    """Handle empty indices and Ascend mask assignments before falling back to native indexing."""
    # PyTorch treats assignment through an empty integer/bool tensor index as
    # a no-op. MindSpore currently rejects it as an empty condition list.
    if isinstance(index, mindspore.Tensor):
        if index.numel() == 0:
            return None
        if index.dtype == mindspore.bool_ and isinstance(value, (bool, int, float)) and self.device.type == "npu":
            value = msadapter.tensor(value, dtype=self.dtype, device=self.device)
    if _try_masked_assignment(self, index, value):
        return None
    return _ori_tensor_setitem(self, _normalize_index(index), value)


@register_to_tensor(func_name="add")
def add_(self, other, *, alpha=1):
    return _add(self, other, alpha=alpha)


@register_to_tensor(func_name="__add__")
def _add_operator(self, other):
    return _add(self, normalize_scalar(other))


@register_to_tensor(func_name="__radd__")
def _radd_operator(self, other):
    return _add(self, normalize_scalar(other))


@register_to_tensor(func_name="matmul")
def matmul_(self, other):
    return matmul(self, other)


@register_to_tensor(func_name="__matmul__")
def _matmul_operator(self, other):
    return matmul(self, other)

@register_to_tensor
def transpose_(self, dim0, dim1):
    return self.assign_value(transpose(self, dim0, dim1))

@register_to_tensor
def triu_(self, diagonal=0):
    return self.copy_(triu(self, diagonal=diagonal))

@register_to_tensor
def resize_(self, *sizes, memory_format=None):
    return self.copy_(self.resize(sizes))


# Capture the native method before the adapter registers masked_scatter_ below.
if hasattr(Tensor, "masked_scatter_"):
    _ori_masked_scatter = Tensor.masked_scatter
    _ori_inplace_masked_scatter = Tensor.masked_scatter_

    @register_to_tensor
    def masked_scatter(self, mask, source):
        """Scatter into a new tensor and retain both gradient paths on Ascend."""
        if self.device.type != "npu" or not self.requires_grad or not msadapter.is_grad_enabled():
            return _ori_masked_scatter(self, mask, source)

        # Native MaskedScatter backward builds a CPU zero tensor. The in-place
        # kernel uses a scalar fill, so both gradients stay on Ascend.
        shape = msadapter.broadcast_shapes(self.shape, mask.shape)
        result = self if shape == self.shape else self.expand(shape)
        return _ori_inplace_masked_scatter(result.clone(), mask, source)


@register_to_tensor
def masked_scatter_(self, mask, tensor):
    return self.copy_(self.masked_scatter(mask, tensor))

Tensor.as_strided = as_strided
StubTensor.as_strided = as_strided


@register_to_tensor
def nan_to_num_(self, nan=0.0, posinf=None, neginf=None):
    return self.copy_(nan_to_num(self, nan, posinf, neginf))


@register_to_tensor
def lerp_(self, end, weight):
    return self.copy_(lerp(self, end, weight))


@register_to_tensor
def addcdiv_(self, tensor1, tensor2, *, value=1):
    return self.copy_(addcdiv(self, tensor1, tensor2, value=value))


@register_to_tensor
def addcmul_(self, tensor1, tensor2, *, value=1):
    return self.copy_(addcmul(self, tensor1, tensor2, value=value))


@register_to_tensor
def abs_(self):
    return self.copy_(abs(self))


@register_to_tensor(func_name='bool')
def _bool(self):
    return self.to(mindspore.bool_).detach()

@register_to_tensor
def register_hook(self, hook):
    """Register a backward hook on the tensor."""
    def check_hook_fn(hook_fn):
        if not (isinstance(hook_fn, (FunctionType, MethodType)) or callable(hook_fn)):
            raise TypeError(f"When using 'hook_type(hook_fn)', the type of 'hook_fn' must be python "
                            f"function or callable object, but got {type(hook_fn)}.")
        if hasattr(hook_fn, "__code__") and hook_fn.__code__.co_name == "staging_specialize":
            raise TypeError(f"Decorating hook function {hook_fn.__name__} with '@jit' is not supported.")
    check_hook_fn(hook)
    handle = _TensorHookHandle(self)
    handle.id = Tensor_.register_hook(self, hook)
    return handle

@register_to_tensor
def __truediv__(self, other, *, rounding_mode=None, out=None):
    from msadapter.ops.pointwise import div
    return div(self, other, rounding_mode=rounding_mode, out=out)

@register_to_tensor
def __rtruediv__(self, other, *, rounding_mode=None, out=None):
    if use_pyboost() and hasattr(mindspore.mint, 'reciprocal'):
        return mindspore.mint.reciprocal(self) * other
    return mindspore.ops.reciprocal(self) * other

Tensor.__rdiv__ = __rtruediv__

@register_to_tensor
@property
def imag(self):
    return _imag(self)

@register_to_tensor
@property
def real(self):
    return _real(self)

@register_to_tensor
@property
def volatile(self):
    warnings.warn("volatile was removed(Variable.volatile is always False)", UserWarning)
    return False

@register_to_tensor
@property
def is_nested(self):
    if not hasattr(self, '_is_nested'):
        self._is_nested = False
    return self._is_nested

@register_to_tensor
@property
def is_quantized(self):
    if not hasattr(self, '_is_quantized'):
        self._is_quantized = False
    return self._is_quantized

@register_to_tensor
@property
def is_mps(self):
    if not hasattr(self, '_is_mps'):
        self._is_mps = False
    return self._is_mps

@register_to_tensor
@property
def requires_grad(self):
    return self._requires_grad

@register_to_tensor
@requires_grad.setter
def requires_grad(self, value=True):
    if not isinstance(value, bool):
        raise TypeError("The argument `requires_grad` must be bool type")
    if self._requires_grad == value:
        return
    self._requires_grad = value

@register_to_tensor
@property
def grad(self):
    """Return the gradient accumulated on this tensor."""
    if not self.is_leaf and self.requires_grad:
        warnings.warn(
            "The .grad attribute of a Tensor that is not a leaf Tensor is being accessed. "
            "Its .grad attribute won't be populated during autograd.backward(). "
            "If you indeed want the .grad field to be populated for a non-leaf Tensor, "
            "use .retain_grad() on the non-leaf Tensor."
        )
    return self._grad

@register_to_tensor
@grad.setter
def grad(self, value):
    """Set the gradient of this tensor."""
    self._grad = value

@register_to_tensor
def retain_grad(self):
    return self._retain_grad()

@register_to_tensor
@property
def is_leaf(self):
    return self._is_leaf

@register_to_tensor
def requires_grad_(self, requires_grad=True):
    """Set whether gradients are required for this tensor."""
    if not hasattr(self, "requires_grad"):
        raise AttributeError("Input must have 'requires_grad' attribute.")
    if requires_grad == self.requires_grad:
        return self
    if not self.is_leaf:
        raise RuntimeError("you can only change requires_grad flags of leaf variables. "
                           "If you want to use a computed variable in a subgraph that doesn't require differentiation "
                           "use var_no_grad = var.detach().")
    self.requires_grad = requires_grad
    return self

@register_to_tensor
@property
def retains_grad(self):
    return self._retains_grad

@register_to_tensor
@property
def grad_fn(self):
    if self._grad_node and self._grad_node.is_leaf():
        return None
    return self._grad_node

@register_to_tensor
@property
def output_nr(self):
    return self._output_index

@register_to_tensor
def backward(self, gradient=None, retain_graph=None, create_graph=False, inputs=None):
    msadapter.autograd.backward(self, gradient, retain_graph, create_graph, inputs=inputs)

@register_to_tensor
def is_floating_point(self):
    return isinstance(self.dtype, (typing.Float, typing.BFloat))

@register_to_tensor(func_name='squeeze')
def squeeze_(self, dim=None):
    if dim is None:
        dim = ()
    tensor = mindspore.mint.squeeze(self, dim)
    tensor._base = self
    return tensor

@register_to_tensor
def new(self, data=None):
    if data is None:
        return Tensor([], dtype=self.dtype)
    return Tensor(data, dtype=self.dtype)

Tensor.new = new
StubTensor.new = new

_native_fill_ = Tensor.fill_


@register_to_tensor()
def fill_(self, data):
    """Fill the destination in place, keeping CPU scalars at their original precision."""
    if data is None:
        raise ValueError("fill_(): data cannot be None.")
    if self.device.type == "cpu":
        if not HAS_OP_PLUGIN:
            self.copy_(mindspore.Tensor(np.full(self.shape, data), dtype=self.dtype, device="CPU"))
            return self
        if self.dtype == mindspore.float64 and isinstance(data, float):
            # The native Python scalar overload converts a float through FP32.
            data = mindspore.Tensor(np.asarray(data, dtype=np.float64), device="CPU")
    return _native_fill_(self, data)


_native_copy_ = Tensor.copy_


@register_to_tensor()
def copy_(self, src, non_blocking=False):
    """Keep native autograd checks and the original Python object for meta copies."""
    if isinstance(src, Tensor) and src.device.type == "cpu" and self.device.type == "npu":
        # Pack strided host data before the transfer. A strided destination needs a device-local source.
        if not src.is_contiguous():
            src = src.contiguous()
        if not self.is_contiguous():
            src = src.to(self.device, non_blocking=non_blocking)
    result = _native_copy_(self, src, non_blocking=non_blocking)
    return self if self.is_meta else result


def _binary_on_input_device(method):
    """Keep Python scalar operands on the operand device for legacy binary ops."""
    @wraps(method)
    def binary(self, other):
        if isinstance(other, (bool, int, float)) and self.device.type == "npu":
            other = npu_scalar(other, self)
        return method(self, other)
    return binary


for _binary in ('__ge__', '__gt__', '__le__', '__lt__', '__floordiv__', '__mod__'):
    register_to_tensor(func_name=_binary)(_binary_on_input_device(getattr(Tensor, _binary)))


def _preserve_inplace_identity(method):
    """Dispatch subclass mutations before running native in-place operations."""
    @wraps(method)
    def inplace(self, *args, **kwargs):
        if msadapter.overrides.has_torch_function((self,)):
            return msadapter.overrides.handle_torch_function(
                inplace, (self,), self, *args, **kwargs)
        method(self, *args, **kwargs)
        return self
    return inplace


for _inplace_name in ('uniform_', 'normal_', 'fill_'):
    register_to_tensor(func_name=_inplace_name)(
        _preserve_inplace_identity(getattr(Tensor, _inplace_name)))


def is_shared(*arg, **kwarg):
    return False

@register_to_tensor(func_name='type')
def type_(self, dtype=None):
    if dtype is None:
        return MS_PT_DTYPE_MAP[self.dtype]
    return self.to(dtype)

@register_to_tensor
@property
def shape(self):
    return Size(self._shape, False)


@register_to_tensor
def numel(self):
    return math.prod(self.shape)

@register_to_tensor
def nelement(self):
    return math.prod(self.shape)

@register_to_tensor(func_names=["cuda", "npu"])
def move_to_cuda(self, non_blocking=False):
    return Tensor(self.move_to("Ascend", not non_blocking), requires_grad=self.requires_grad)

@register_to_tensor(func_name="cpu")
def move_to_cpu(self, non_blocking=False):
    return self.contiguous().move_to("CPU")

@register_to_tensor
def size(self, dim=None):
    if dim is None:
        return self.shape
    if not isinstance(dim, int):
        raise TypeError(f'`dim` must be int but got {type(dim)}')
    if dim < 0:
        dim += self.ndim
    return self._shape[dim]

@register_to_tensor
def dim(self):
    return self.ndim

def _clone_with_dispatch(value, func, fallback):
    """Dispatch clone to tensor subclasses or use the caller's fallback."""
    if type(value) in (Tensor, StubTensor):
        return fallback(value)
    from msadapter.overrides import has_torch_function, handle_torch_function
    if has_torch_function((value,)):
        return handle_torch_function(func, (value,), value)
    return fallback(value)


@register_to_tensor
def clone(self):
    return _clone_with_dispatch(self, clone, _clone_tensor)


def _clone_tensor(self):
    if not HAS_OP_PLUGIN and self.device.type == 'cpu':
        return self.copy()
    return mindspore.mint.clone(self)

@register_to_tensor
def log_softmax(self, dim=-1, dtype=None):
    if use_pyboost():
        return mindspore.mint.nn.functional.log_softmax(self, dim=dim, dtype=dtype)
    out = ops.log_softmax(self, dim)
    if dtype is not None:
        out = out.to(dtype)
    return out

@register_to_tensor
def narrow(self, dim, start, length):
    """Return a narrowed view of the tensor along a dimension."""
    if not isinstance(start, int):
        start = start.item()
    if not isinstance(length, int):
        length = length.item()
    if use_pyboost() and hasattr(mindspore.mint, 'narrow'):
        tensor = mindspore.mint.narrow(self, dim, start, length)
    else:
        tensor = ops.narrow(self, dim, start, length)
    tensor._base = self
    return tensor

@register_to_tensor
def diff(self, n=1, dim=-1, prepend=None, append=None):
    """Compute the n-th discrete difference along a dimension."""
    return _diff_impl(self, n, dim, prepend, append)

@register_to_tensor
def __deepcopy__(self, memo):
    if not self.is_leaf:
        raise RuntimeError(
            "Only Tensors created explicitly by the user (graph leaves) support the deepcopy protocol at the moment."
            "If you were attempting to deepcopy a module, this may be because of a torch.nn.utils.weight_norm usage, "
            "see https://github.com/pytorch/pytorch/pull/103001.")
    new_tensor = self.clone().detach()
    new_tensor.requires_grad = self.requires_grad
    memo[id(self)] = new_tensor
    return new_tensor

@register_to_tensor
def __rmul__(self, other):
    if isinstance(other, (str, list)):
        return other * self._item()
    return self.__mul__(other)

@register_to_tensor
def __mul__(self, other):
    return mul(self, other)

@register_to_tensor
def __iter__(self):
    for i in range(len(self)):
        yield self[i]

if not hasattr(Tensor, 'div_'):
    @register_to_tensor(func_name="div_")
    def mock_div_(self, value, *, rounding_mode=None):
        out = self.div(value, rounding_mode=rounding_mode)
        self.assign_value(out)

@register_to_tensor
def __reduce_ex__(self, protocol):
    tensor = self
    if not self.is_contiguous():
        tensor = self.contiguous()

    if isinstance(tensor, StubTensor):
        data = Tensor_(tensor.stub_sync())
    else:
        data = Tensor_(tensor)
    storage_offset = 0
    size = data._shape
    stride = data.stride()
    requires_grad = False
    args = (data, storage_offset, size, stride, requires_grad, None, None)
    return (
        _rebuild_from_type_v2, (_rebuild_tensor_v2, type(tensor), args, None))

def _rebuild_from_type_v2(func, new_type, args, state):
    ret = func(*args)
    return ret

@register_to_tensor
def detach(self):
    return pyboost_detach(self)

@register_to_tensor
def detach_(self):
    return mindspore.ops.auto_generate.inplace_stop_gradient(self)

@register_to_tensor
@property
def T(self):
    if self.ndim == 2:
        return transpose(self, 0, 1)
    rank_list = list(range(self.ndim - 1, -1, -1))
    return self.permute(rank_list)

@register_to_tensor
def __pow__(self, exponent):
    return pow(self, exponent)

@register_to_tensor(func_name='float')
def _float(self):
    if self.dtype == mindspore.float32:
        return self
    return self.to(mindspore.float32)

@register_to_tensor(func_name='norm')
def norm_(self, p='fro', dim=None, keepdim=False, dtype=None):
    return norm(self, p=p, dim=dim, keepdim=keepdim, dtype=dtype)

@register_to_tensor(func_name='record_stream')
def _record_stream(tensor, ctx_stream):
    return -1

@register_to_tensor
def data_ptr(self):
    return self._data_ptr()

@register_to_tensor
def __imul__(self, other):
    self.mul_(other)
    return self

@register_to_tensor
def element_size(self,):
    return DTYPE_ELEMENT_SIZE_MAP[self.dtype]

if not hasattr(Tensor, 'exponential_'):
    @register_to_tensor(func_name='exponential_')
    def _exponential(self, lambd=1.0, *, generator=None):
        if generator is not None:
            raise ValueError("`generator` can not be supported.")
        output = np.random.exponential(scale=lambd, size=self.shape)
        self.copy_(mindspore.Tensor(output).to(self.dtype))

@register_to_tensor(func_name='is_shared')
def is_shared_(self,):
    return False

def _device_to_ms(device):
    """Map a Torch device description to a MindSpore device type."""
    if isinstance(device, str):
        torch_device_type = msadapter.device(device).type
        return PT_MS_DEVICE_TYPE_MAP[torch_device_type]
    if isinstance(device, msadapter.device):
        if device.type == 'cuda':
            return 'Ascend'
        return PT_MS_DEVICE_TYPE_MAP[device.type]
    raise TypeError(f"Argument 'device' must be str or torch.device, not {type(device).__name__}")

Tensor._ms_device = Tensor.device

@register_to_tensor
@property
def device(self):
    msadapter_device = adapter_device(self._ms_device)
    if msadapter_device.type == 'Ascend':
        msadapter_device.type = 'npu'
    if msadapter_device.type == 'CPU':
        msadapter_device.type = 'cpu'
    return msadapter_device

if MS271:
    _ms_to = mindspore.Tensor.to

    class _ToDevice(mindspore._Function):
        """Restore source placement for transfers without a device-aware gradient edge."""

        @staticmethod
        def forward(ctx, source, output):
            """Save the source placement for backward."""
            ctx.source_device = source._ms_device
            ctx.source_dtype = source.dtype
            # Returning an input directly would mark the conversion as a custom view.
            return output.detach()

        @staticmethod
        def backward(ctx, grad_output):
            """Convert the incoming gradient back to the source device and dtype."""
            return _ms_to(grad_output, device=ctx.source_device, dtype=ctx.source_dtype), None

    def _needs_cpu_copy_backward(source, result, args, kwargs):
        """Check whether a CPU autograd node needs its gradient copied back from Ascend."""
        has_target = (kwargs.get("device") is not None or "other" in kwargs
                      or (args and isinstance(args[0], (str, Tensor))))
        if not has_target or result is source or not source.requires_grad or not msadapter.is_grad_enabled():
            return False
        return (source.device.type == "cpu" and result.device.type == "npu"
                and (result.is_floating_point() or result.is_complex()))

    @register_to_tensor(func_name="to")
    def _to_with_device(self, *args, **kwargs):
        """Move the tensor to a device using Torch device naming."""
        if len(args) > 0:
            arg0 = args[0]
            if isinstance(arg0, (int, str, msadapter.device)):
                args = (_device_to_ms(arg0), ) + args[1:]

        device = kwargs.get("device", None)
        if device is not None:
            kwargs['device'] = _device_to_ms(device)

        result = _ms_to(self, *args, **kwargs)
        if not result.is_meta:
            # MoveTo currently forwards dout unchanged. A CPU autograd node must receive
            # its gradient on CPU even when its output was consumed on Ascend.
            if _needs_cpu_copy_backward(self, result, args, kwargs):
                return _ToDevice.apply(self, result.detach())
            return result
        if self.is_meta and result.dtype == self.dtype:
            copy_index = 3 if args and (args[0] is None or isinstance(args[0], str)) else 2
            if not kwargs.get("copy", args[copy_index] if len(args) > copy_index else False):
                return self
        if result is not self and self.requires_grad and msadapter.is_grad_enabled():
            if (result.is_floating_point() or result.is_complex()) and result.grad_fn is None:
                return _ToDevice.apply(self, result)
        return result
else:
    @register_to_tensor(func_name="to")
    def to_(self, *args, **kwargs):
        """Move the tensor in place using Torch device and dtype semantics."""
        dtype_to = None
        if len(args) > 0:
            if isinstance(args[0], Type):
                dtype_to = args[0]
            elif isinstance(args[0], Tensor):
                dtype_to = args[0].dtype
            elif len(args) > 1 and isinstance(args[1], Type):
                dtype_to = args[1]

        if dtype_to is None:
            dtype_to = kwargs.get("dtype", None)
        if dtype_to is None:
            other = kwargs.get("other", None)
            dtype_to = other.dtype if other is not None else None
        if dtype_to is not None:
            return mindspore.ops.cast(self, dtype_to)
        return self

@register_to_tensor
def get_device(self):
    return mindspore.get_current_device().device_id

class ReturnTypes:
    """Container for the values and indices returned by max and min."""

    def __init__(self, inputs):
        self.values = inputs[0]
        self.indices = inputs[1]

    def __iter__(self):
        yield self.values
        yield self.indices

    def __getitem__(self, index):
        if index == 0:
            return self.values
        if index == 1:
            return self.indices
        raise IndexError("index out of range")


@register_to_tensor(func_name='max')
def max_(self, *args, **kwargs):
    res = mindspore.mint.max(self, *args, **kwargs)
    if isinstance(res, tuple):
        return ReturnTypes(res)
    return res

@register_to_tensor(func_name='is_conj')
def is_conj_(self):
    warnings.warn(
        "MindSpore's conj() and is_conj() is different from PyTorch internally, "
        "current conj() and is_conj() are not supported")
    return False

@register_to_tensor()
def new_ones(self, *size, dtype=None, device=None, requires_grad=False, layout=None, pin_memory=False):
    if dtype is None:
        dtype = self.dtype
    if device is None:
        device = self.device
    if isinstance(size[0], (tuple, list)):
        size = size[0]
    return msadapter.ones(size, dtype=dtype, device=device, requires_grad=requires_grad)

@register_to_tensor()
def new_zeros(self, *size, dtype=None, device=None, requires_grad=False, layout=msadapter.strided, pin_memory=False):
    if dtype is None:
        dtype = self.dtype
    if device is None:
        device = self.device
    if isinstance(size[0], (tuple, list)):
        size = size[0]
    return msadapter.zeros(size, dtype=dtype, device=device, requires_grad=requires_grad)


ori_new_full = Tensor.new_full

@register_to_tensor
def new_full(self, size, fill_value, *, dtype=None, device=None, requires_grad=False,
             layout=msadapter.strided, pin_memory=False):
    """Create a tensor of the given shape filled with fill_value."""
    if requires_grad is not None and not isinstance(requires_grad, bool):
        raise TypeError(f"new_full(): argument 'requires_grad' must be bool, not {type(requires_grad).__name__}")
    if device is None and not HAS_OP_PLUGIN and self.device.type == "cpu":
        device = "cpu"
    if device is not None:
        dtype = self.dtype if dtype is None else dtype
        with msadapter.device(device) as target:
            if not HAS_OP_PLUGIN and target.type.lower() == "cpu":
                result = mindspore.ops.full(size, normalize_scalar(fill_value), dtype=dtype)
            else:
                result = msadapter.full(size, fill_value, dtype=dtype, device=device)
    else:
        # Native NewFull inherits dtype without waiting for the source tensor in Python.
        # Suppress its autograd edge only when recording is enabled.
        with _no_grad() if msadapter.is_grad_enabled() else nullcontext():
            result = ori_new_full(self, size, fill_value, dtype=dtype)
    if requires_grad:
        if not (result.is_floating_point() or result.is_complex()):
            raise RuntimeError("Only Tensors of floating point and complex dtype can require gradients")
        result.requires_grad_(True)
    return result

_native_layout = Tensor.layout.fget
_adapter_layouts = {
    mindspore.strided: msadapter.strided,
    mindspore.sparse_coo: msadapter.sparse_coo,
    mindspore.sparse_csr: msadapter.sparse_csr,
}


@register_to_tensor
@property
def layout(self):
    """Translate the native layout without replacing sparse component accessors."""
    return _adapter_layouts[_native_layout(self)]


@register_to_tensor
def relu_(self):
    return nn_func.relu_(self)

@register_to_tensor
def relu(self):
    return nn_func.relu(self)


@register_to_tensor
def split_with_sizes(self, sizes, dim=0):
    return split(self, sizes, dim)

@register_to_tensor
@property
def is_npu(self):
    warnings.warn("MSAdapter does not support Tensor.is_npu currently, Tensor.is_npu will return True.")
    return True

@register_to_tensor(func_name="repeat")
def _repeat(self, *sizes):
    if len(sizes) == 1 and isinstance(sizes[0], Sequence):
        sizes = sizes[0]
    sizes = tuple(s if isinstance(s, int) else s.item() for s in sizes)
    return mint.tile(self, tuple(sizes))

@register_to_tensor
def view_as(self, other: Tensor):
    return self.view(other.shape)

@register_to_tensor(func_name='expand')
def _expand(self, *size):
    if len(size) == 1:
        size = size[0]
    return mint.broadcast_to(self, size)

@register_to_tensor(func_name='tile')
def _tile(self, *dims):
    if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
        repeats = dims[0]
    else:
        repeats = dims
    return mindspore.mint.tile(self, repeats)

@register_to_tensor
def expand(self, *sizes):
    if len(sizes) == 1 and isinstance(sizes[0], Sequence):
        sizes = sizes[0]
    sizes = tuple(get_item(t) for t in sizes)
    return self.broadcast_to(sizes)

@register_to_tensor(func_name='split')
def split_(self, split_size, dim=0):
    return split(self, split_size, dim)

Tensor._ms_reshape = Tensor.reshape
@register_to_tensor(func_name='reshape')
def _reshape(self, *args, **kwargs):
    tensor = self._ms_reshape(*args, **kwargs)
    if tensor.is_contiguous():
        tensor._base = self
    return tensor

def tensor_init_wrapper(init_func):
    def wrapper(self, *args, **kwargs):
        has_requires_grad = 'requires_grad' in kwargs
        requires_grad = kwargs.pop('requires_grad', False)
        init_func(self, *args, **kwargs)
        if has_requires_grad and self._subclass_constructed:
            self._init_subclass_grad(requires_grad)
        elif not self._subclass_constructed:
            self._requires_grad = requires_grad
    return wrapper

def tensor_attr_del_wrapper(func):
    """Build a wrapper for ``Tensor.__delattr__`` that validates deletions."""

    def wrapper(self, name):
        if name == 'grad':
            self.grad = None
            return
        if name == 'data':
            raise RuntimeError("Deleting tensor data is not allowed. Delete tensor instead!")
        if name == 'requires_grad':
            raise RuntimeError("requires_grad must be a bool")
        if name == '_grad_fn':
            raise RuntimeError("Deletion of _grad_fn not allowed. Detach tensor instead!")
        if name == '_backward_hooks':
            raise RuntimeError("Deletion of _backwards_hooks not allowed!")
        func(self, name)
    return wrapper

@register_to_tensor
def tril_(self):
    return self.copy_(self.tril())

@register_to_tensor
def __del__(self):
    if hasattr(self, "shm"):
        self.shm.close()
        self.shm.unlink()

@register_to_tensor
def bitwise_not_(self):
    return self.copy_(self.bitwise_not())

@register_to_tensor
def clamp_(self, min=None, max=None, *, out=None):
    return self.copy_(clamp(self, min, max, out=out))


@register_to_tensor
def clamp_max(self, max):
    """Return a tensor capped at the given upper bound."""
    return clamp(self, max=max)


@register_to_tensor
def clamp_max_(self, max):
    """Apply the upper bound in place and return the original tensor."""
    self.clamp_(max=max)
    return self


@register_to_tensor
def clamp_min_(self, min):
    """Apply the lower bound in place and return the original tensor."""
    self.clamp_(min=min)
    return self


@register_to_tensor
def round_(self, *, decimals=0):
    return self.copy_(round(self, decimals=decimals))


_original_is_contiguous = Tensor.is_contiguous

@register_to_tensor
def is_contiguous(self, **kwargs):
    return _original_is_contiguous(self)

ori_new_empty = Tensor.new_empty
_SIZE_NOT_GIVEN = object()


def _new_empty_size(dims, size):
    """Normalize PyTorch's positional IntArrayRef and keyword size forms."""
    if size is not _SIZE_NOT_GIVEN:
        if dims:
            raise TypeError("new_empty() got multiple values for argument 'size'")
        if not isinstance(size, (list, tuple)):
            raise TypeError("new_empty(): argument 'size' must be a tuple of ints")
    elif not dims:
        raise TypeError("new_empty() missing required argument 'size'")
    elif isinstance(dims[0], (tuple, list)):
        if len(dims) != 1:
            raise TypeError("new_empty() cannot combine a size sequence with additional dimensions")
        size = dims[0]
    else:
        if isinstance(dims[0], bool):
            raise TypeError("new_empty(): size must be a tuple of ints")
        size = tuple(int(dim) if isinstance(dim, bool) else dim for dim in dims)
    if any(isinstance(dim, bool) for dim in size):
        raise TypeError("new_empty(): size must be a tuple of ints")
    try:
        shape = tuple(operator.index(dim) for dim in size)
    except (ValueError, TypeError) as exc:
        raise TypeError("new_empty(): size must be a tuple of ints") from exc
    if any(dim < 0 for dim in shape):
        raise RuntimeError(f"Trying to create tensor with negative dimension in {shape}")
    return shape


@register_to_tensor
def new_empty(self, *dims, size=_SIZE_NOT_GIVEN, dtype=None, device=None, requires_grad=False):
    """Allocate from a shape sequence or separate positional dimensions."""
    size = _new_empty_size(dims, size)
    if not MS28:
        size = list(size)
    if not isinstance(requires_grad, bool):
        raise TypeError("new_empty(): requires_grad must be bool")
    if device is None:
        device = self.device
    # Use the composite empty op so new_empty inherits the source device and
    # routes explicit device placements (including meta) consistently. Keep the
    # indexed device in scope so allocations target the requested card.
    with msadapter.device(device) if device is not None else nullcontext():
        result = msadapter.empty(
            size, dtype=dtype if dtype is not None else self.dtype, device=device
        )
    if requires_grad:
        if not (result.is_floating_point() or result.is_complex()):
            raise RuntimeError("Only Tensors of floating point and complex dtype can require gradients")
        result.requires_grad_(True)
    return result

@register_to_tensor
def new_tensor(self, data, *, dtype=None, device=None, requires_grad=False):
    """Create an independent leaf, inheriting unspecified dtype and device."""
    if not isinstance(requires_grad, bool):
        raise TypeError("new_tensor(): requires_grad must be bool")
    if isinstance(data, mindspore.Tensor):
        data = data.detach().clone()
    result = msadapter.tensor(data, dtype=self.dtype if dtype is None else dtype,
                              device=self.device if device is None else device)
    if requires_grad:
        if not (result.is_floating_point() or result.is_complex()):
            raise RuntimeError("Only Tensors of floating point and complex dtype can require gradients")
        result.requires_grad_(True)
    return result

@register_to_tensor
@property
def is_cpu(self):
    return super(Tensor, self).device == 'CPU'

@register_to_tensor
@property
def is_cuda(self):
    return super(Tensor, self).device != 'CPU'

__TENSOR_PATCH_DICT__ = {
    "sort": sort,
    "topk": topk,
    "__init__": tensor_init_wrapper(Tensor.__init__),
    "__delattr__": tensor_attr_del_wrapper(Tensor.__delattr__),
    "_base": None, "mean": mean, "clamp": clamp,
    "repeat_interleave": repeat_interleave, "unsqueeze": unsqueeze,
    "softmax": softmax, "amax": amax, "ceil": ceil, "cos": cos, "log": log, "round": round,
    "sin": sin, "sqrt": sqrt, "square": square, "sub": sub, "trunc": trunc, "abs": abs,
    "exp": exp, "floor": floor, "gather": gather, "matmul": matmul, "mul": mul, "ne": ne,
    "absolute": absolute, "equal": equal,
}

for func_name, func in __TENSOR_PATCH_DICT__.items():
    setattr(Tensor, func_name, func)
    setattr(StubTensor, func_name, func)

StubTensor.__hash__ = Tensor.__hash__


def _convert_torch_function_result(result, cls):
    """Wrap Tensor results of the default hook back into the delegating subclass."""
    if isinstance(result, Tensor) and not isinstance(result, cls):
        return Tensor._make_subclass(cls, result)
    if isinstance(result, (tuple, list)):
        return type(result)(_convert_torch_function_result(item, cls) for item in result)
    return result


def _tensor_torch_function(cls, func, types, args=(), kwargs=None):
    """Default ``Tensor.__torch_function__`` implementation.

    Mirrors PyTorch's base implementation: Tensor subclasses that do not override
    the protocol inherit this function, and adapter API guards treat it as the
    default (non-overridden) implementation. Calling the original operator runs
    with dispatch disabled so implementations may safely delegate without
    re-entering the subclass hook. Applicable Tensor outputs are converted back
    into ``cls`` so a subclass delegating through ``super()`` keeps its type.
    """
    kwargs = kwargs or {}
    if not all(issubclass(t, Tensor) for t in types):
        return NotImplemented
    with DisableTorchFunction():
        result = func(*args, **kwargs)
    return _convert_torch_function_result(result, cls)


Tensor.__torch_function__ = classmethod(_tensor_torch_function)
StubTensor.__torch_function__ = classmethod(_tensor_torch_function)

_ORIGINAL_MAKE_SUBCLASS = Tensor._make_subclass
_UNSET_REQUIRE_GRAD = object()


def _make_subclass_with_torch_protocol_bridges(cls, data, require_grad=_UNSET_REQUIRE_GRAD):
    """Create a Tensor subclass and install protocol bridges when needed."""
    install_torch_subclass_bridges(cls)
    if require_grad is _UNSET_REQUIRE_GRAD:
        return _ORIGINAL_MAKE_SUBCLASS(cls, data)
    return _ORIGINAL_MAKE_SUBCLASS(cls, data, require_grad)


Tensor._make_subclass = staticmethod(_make_subclass_with_torch_protocol_bridges)
