"""creation ops"""
import builtins
from contextlib import nullcontext
import msadapter
import numpy as np
from ml_dtypes import bfloat16 as np_bfloat16
import mindspore
try:
    from mindspore._c_expression import Tensor as CTensor # pylint: disable=no-name-in-module, import-error
except ImportError:
    from mindspore._c_expression import TensorPy as CTensor # pylint: disable=no-name-in-module, import-error
from mindspore import ops
from mindspore.ops._primitive_cache import _get_cache_prim
from ..configs import use_pyboost, on_orange_pi, MS26, HAS_OP_PLUGIN, use_mint_pynative
from .._bind import get_default_dtype
from ._promotion import normalize_scalar
from ._inner import get_item, standardize_device


_TypeDict = {
    mindspore.float16: np.float16,
    mindspore.float32: np.float32,
    mindspore.float64: np.float64,
    mindspore.bfloat16: np_bfloat16,
    mindspore.int8: np.int8,
    mindspore.int16: np.int16,
    mindspore.int32: np.int32,
    mindspore.int64: np.int64,
    mindspore.uint8: np.uint8,
    mindspore.bool_: np.bool_,
    mindspore.complex64: np.complex64,
    mindspore.complex128: np.complex128,
}

py2dtype = {
    bool: mindspore.bool_,
    int: mindspore.int64,
    float: mindspore.float64
}


def sparse_coo_tensor(indices, values, size=None, *, dtype=None, device=None, pin_memory=False,
                      requires_grad=False, check_invariants=None, is_coalesced=None):
    """Construct a native CPU COO tensor, including gradients with dense trailing dimensions."""
    if requires_grad or pin_memory:
        raise NotImplementedError("Sparse autograd and pinned COO storage are not supported")
    return mindspore.sparse_coo_tensor(
        indices, values, size, dtype=dtype, device=standardize_device(device),
        check_invariants=False if check_invariants is None else check_invariants,
        is_coalesced=is_coalesced,
    )


def as_strided(input, size, stride, storage_offset=None):
    """Return a native storage-sharing view with the requested geometry.

    ``None`` preserves the input storage offset; an explicit offset is absolute.
    Native validation and autograd semantics are retained. In-place writes to
    overlapping views are undefined, as with the upstream interface.
    """
    return mindspore.mint.as_strided(input, size, stride, storage_offset)

# from_numpy
def from_numpy(ndarray):
    return mindspore.Tensor(ndarray)


# zeros
_zeros = ops.Zeros()
has_zeros = hasattr(mindspore.mint, 'zeros')
_creation_current_device = getattr(mindspore, 'get_current_device', None)

def _creation_target_is_cpu():
    # Query the live device, not an import-time snapshot. Older MS versions
    # retain the context API fallback.
    if _creation_current_device is not None:
        return _creation_current_device().device_target == 'CPU'
    return mindspore.get_context('device_target') == 'CPU'


def _use_mint_creation():
    if use_mint_pynative():
        return not _creation_target_is_cpu() or HAS_OP_PLUGIN
    return (HAS_OP_PLUGIN or use_pyboost()) and (HAS_OP_PLUGIN or not _creation_target_is_cpu())


def _normalize_device(device):
    return standardize_device(device) if device is not None else None


def zeros(*size, dtype=None, device=None, requires_grad=False, **kwargs):
    """Return a tensor of the requested size filled with zeros."""
    keyword_size = kwargs.pop('size', None)
    if keyword_size is not None:
        if size:
            raise TypeError('zeros() received both positional size and keyword size')
        size = (keyword_size,)
    if not size:
        raise TypeError("zeros() missing required argument 'size'")
    if dtype is None:
        dtype = get_default_dtype()
    if isinstance(dtype, type):
        dtype = py2dtype[dtype]
    if isinstance(size[0], (tuple, list, mindspore.Tensor)):
        size = size[0]
    with msadapter.device(device) if device is not None else nullcontext():
        normalized_device = _normalize_device(device)
        if normalized_device == 'meta' and isinstance(size, (tuple, list)) and any(dim < 0 for dim in size):
            raise ValueError(f"zeros() expected non-negative dimensions, got {size}")
        if normalized_device == 'CPU' and not _creation_target_is_cpu():
            # Keep explicit CPU placement when the global target is not CPU.
            tensor = mindspore.Tensor(np.zeros(size), dtype=dtype, device='CPU')
        elif (use_mint_pynative() or use_pyboost()) and has_zeros:
            tensor = mindspore.mint.zeros(size, dtype=dtype, device=normalized_device)
        else:
            tensor = _zeros(tuple(size), dtype, normalized_device)
    tensor.requires_grad = requires_grad
    return tensor


# zeros_like
has_zeros_like = hasattr(mindspore.mint, 'zeros_like')
def zeros_like(input, *, dtype=None, layout=None, device=None, requires_grad=None, memory_format=None):
    """
    Returns a tensor filled with zeros with the same shape and type as the input tensor.

    Args:
        input (Tensor): The input tensor.
        dtype (optional): The desired data type of returned tensor. If None, defaults to input's dtype.
        device (optional): The device on which the tensor is to be allocated. Default: None.
        requires_grad (bool, optional): If autograd should record operations on the returned tensor. Default: None.

    Returns:
        Tensor: A tensor of zeros with the same shape as input.
    """
    # Sharded optimizers need the input subclass to preserve the global layout of their moments.
    if msadapter.overrides.has_torch_function((input,)):
        return msadapter.overrides.handle_torch_function(
            zeros_like, (input,), input, dtype=dtype, layout=layout, device=device,
            requires_grad=requires_grad, memory_format=memory_format)
    if dtype is None:
        dtype = input.dtype
    device = _normalize_device(device)
    use_mint = has_zeros_like and (_use_mint_creation() or device is not None or
                                   (isinstance(input, mindspore.Tensor) and input.is_meta))
    if use_mint:
        tensor = mindspore.mint.zeros_like(input, dtype=dtype, device=device)
    else:
        tensor = ops.zeros_like(input, dtype=dtype)
    if requires_grad:
        tensor.requires_grad = requires_grad
    return tensor


# ones
_ones = ops.Ones()
has_ones = hasattr(mindspore.mint, 'ones')


def ones(*size, dtype=None, device=None, requires_grad=False, **kwargs):
    """Return a tensor of the requested size filled with ones."""
    keyword_size = kwargs.pop("size", None)
    if kwargs:
        unexpected = next(iter(kwargs))
        raise TypeError(f"ones() got an unexpected keyword argument '{unexpected}'")
    if keyword_size is not None:
        if size:
            raise TypeError("ones() received both positional size and keyword size")
        size = (keyword_size,)
    if not size:
        raise TypeError("ones() missing required argument 'size'")
    if isinstance(size[0], (tuple, list)):
        size = size[0]
    if dtype is None:
        dtype = get_default_dtype()
    if dtype == bool:
        dtype = mindspore.bool_
    with msadapter.device(device) if device is not None else nullcontext():
        normalized_device = _normalize_device(device)
        if (use_mint_pynative() or use_pyboost()) and has_ones:
            tensor = mindspore.mint.ones(size, dtype=dtype, device=normalized_device)
        else:
            tensor = _ones(size, dtype, normalized_device)
    tensor.requires_grad = requires_grad
    return tensor


# ones_like
has_ones_like = hasattr(mindspore.mint, 'ones_like')
def ones_like(input, *, dtype=None, layout=None, device=None, requires_grad=None, memory_format=None):
    """
    Returns a tensor filled with ones with the same shape and type as the input tensor.

    Args:
        input (Tensor): The input tensor.
        dtype (optional): The desired data type of returned tensor. If None, defaults to input's dtype.
        device (optional): The device on which the tensor is to be allocated. Default: None.
        requires_grad (bool, optional): If autograd should record operations on the returned tensor. Default: None.

    Returns:
        Tensor: A tensor of ones with the same shape as input.
    """
    if dtype is None:
        dtype = input.dtype
    device = _normalize_device(device)
    use_mint = has_ones_like and (_use_mint_creation() or device is not None or
                                  (isinstance(input, mindspore.Tensor) and input.is_meta))
    # Backward seeds CPU outputs even while Ascend is the active device.
    # OnesLikeExt needs the optional CPU plugin for those inputs.
    if use_mint and (HAS_OP_PLUGIN or device is not None or input.device.type != "cpu"):
        tensor = mindspore.mint.ones_like(input, dtype=dtype, device=device)
    else:
        tensor = ops.ones_like(input, dtype=dtype)
    if requires_grad:
        tensor.requires_grad = requires_grad
    return tensor

# arange
has_arange = hasattr(mindspore.mint, 'arange')


def arange(start=0, end=None, step=1, *, out=None, dtype=None, layout=msadapter.strided,
           device=None, requires_grad=False):
    """Return evenly spaced values up to, but not including, the end point."""
    if on_orange_pi() and dtype in (None, mindspore.int64):
        dtype = mindspore.int32
    start = get_item(start)
    end = get_item(end)
    step = get_item(step)
    # Select the device before dispatch so CPU fallback and indexed/meta
    # allocations follow the requested device without a post-allocation copy.
    with msadapter.device(device) if device is not None else nullcontext():
        if _use_mint_creation() and has_arange:
            tensor = mindspore.mint.arange(start, end, step, dtype=dtype)
        elif device is not None and standardize_device(device) == 'meta' and has_arange:
            # The legacy ops.arange path converts scalars via ScalarToTensor and relies on
            # value-dependent Range inference, which cannot infer a static meta shape.
            tensor = mindspore.mint.arange(start, end, step, dtype=dtype)
        else:
            tensor = ops.arange(start, end, step, dtype=dtype)
    tensor.requires_grad = requires_grad
    return tensor

# range
def range(start=0, end=None, step=1, *, out=None, dtype=None, layout=msadapter.strided,
          device=None, requires_grad=False):
    """Return a 1-D tensor of numbers from `start` to `end` (inclusive) with step size `step`."""
    if end is None:
        start, end = 0, start
    if device is not None and standardize_device(device) == 'meta':
        out = mindspore.mint.arange(start, end + 1, step, dtype=dtype, device='meta')
    else:
        out = ops.range(start, end + 1, step)
        if dtype is not None:
            out = out.to(dtype)
    out.requires_grad = requires_grad
    return out

# linspace
has_linspace = hasattr(mindspore.mint, 'linspace')


def linspace(start, end, steps, *, out=None, dtype=None, layout=msadapter.strided, device=None, requires_grad=False):
    """Return the requested number of evenly spaced values from start to end."""
    if dtype is None:
        dtype = mindspore.float32
    with msadapter.device(device) if device is not None else nullcontext():
        normalized_device = _normalize_device(device)
        if has_linspace and (use_pyboost() or normalized_device is not None):
            steps = steps.item() if isinstance(steps, mindspore.Tensor) else steps
            tensor = mindspore.mint.linspace(start, end, steps, dtype=dtype, device=normalized_device)
        else:
            tensor = ops.linspace(start, end, steps).to(dtype)
    tensor.requires_grad = requires_grad
    return tensor

# logspace
def logspace(start, end, steps, base=10.0, *, out=None, dtype=None, layout=msadapter.strided,
             device=None, requires_grad=False):
    """Return a 1-D tensor of `steps` points evenly spaced on a log scale."""
    if device is not None and standardize_device(device) == 'meta':
        steps = steps.item() if isinstance(steps, mindspore.Tensor) else steps
        tensor = mindspore.Tensor(shape=(int(steps),),
                                  dtype=dtype if dtype is not None else mindspore.float32,
                                  device='meta')
    else:
        tensor = ops.logspace(start, end, steps, base, dtype=dtype)
    tensor.requires_grad = requires_grad
    return tensor

# eye
has_eye = hasattr(mindspore.mint, 'eye')
def eye(n, m=None, *, out=None, dtype=None, layout=msadapter.strided, device=None, requires_grad=False):
    """Return a 2-D tensor with ones on the diagonal and zeros elsewhere."""
    device = _normalize_device(device)
    if has_eye and (use_pyboost() or device is not None):
        tensor = mindspore.mint.eye(n, m, dtype, device=device)
    else:
        tensor = ops.eye(n, m, dtype)
    tensor.requires_grad = requires_grad
    return tensor

# empty
has_empty = hasattr(mindspore.mint, 'empty') and MS26


def empty(*size, dtype=None, device=None, requires_grad=False, pin_memory=False, **kwargs):
    """Return an uninitialized tensor of the requested size."""
    size = kwargs.get('size', size)
    device = standardize_device(device)
    if isinstance(size[0], (tuple, list)):
        size = size[0]

    if not size:
        pass
    else:
        if isinstance(size[0], mindspore.Tensor):
            if len(size) == 1:
                size = size[0].asnumpy().tolist()
            else:
                size = [sz.item() for sz in size]

    if isinstance(size, (tuple, list)) and len(size) > 0:
        size = tuple(data.item() if isinstance(data, mindspore.Tensor) else data for data in size)
    if dtype is None:
        dtype = get_default_dtype()
    # To avoid the problem in irecv and recv of using empty.

    if has_empty:
        out = mindspore.mint.empty(size, dtype=dtype, device=device, pin_memory=pin_memory)
    elif device == 'meta':
        out = mindspore.Tensor(shape=size, dtype=dtype, device='meta')
    else:
        out = CTensor(dtype, size)
        out = mindspore.Tensor(out)
    out.requires_grad = requires_grad
    return out

# empty_like
has_empty_like = hasattr(mindspore.mint, 'empty_like')
def empty_like(input, *, dtype=None, layout=None, device=None, requires_grad=None,
               memory_format=None, pin_memory=False):
    """Allocate matching metadata/storage, honoring an overloaded Tensor factory."""
    if msadapter.overrides.has_torch_function((input,)):
        return msadapter.overrides.handle_torch_function(
            empty_like, (input,), input, dtype=dtype, layout=layout, device=device,
            requires_grad=requires_grad, memory_format=memory_format, pin_memory=pin_memory)
    if device is None:
        device = input.device
    device = standardize_device(device)
    tensor = mindspore.mint.empty_like(input, dtype=dtype, device=device, pin_memory=pin_memory)
    if requires_grad:
        tensor.requires_grad = requires_grad
    return tensor

# empty_strided

# full
has_full = hasattr(mindspore.mint, 'full')


def full(size, fill_value, *, out=None, dtype=None, layout=msadapter.strided, device=None, requires_grad=False):
    """Return a tensor of the requested size filled with fill_value."""
    fill_value = normalize_scalar(fill_value)
    if isinstance(size, (list, tuple)):
        size = tuple(int(item) if isinstance(item, np.integer) else item for item in size)
    if dtype is None:
        if isinstance(fill_value, (bool, np.bool_)):
            dtype = mindspore.bool_
        elif isinstance(fill_value, (int, np.integer)):
            dtype = mindspore.int64
        elif isinstance(fill_value, (builtins.complex, np.complexfloating)):
            dtype = mindspore.complex128 if get_default_dtype() == mindspore.float64 else mindspore.complex64
        else:
            dtype = get_default_dtype()
    target = standardize_device(device)
    if target == 'meta' or (target == 'Ascend' and has_full):
        tensor = mindspore.mint.full(size, fill_value, dtype=dtype, device=target)
    elif has_full and (_use_mint_creation() or target is not None):
        tensor = mindspore.mint.full(size, fill_value, dtype=dtype, device=target)
    else:
        tensor = ops.full(size, fill_value, dtype=dtype)
    tensor.requires_grad = requires_grad
    return tensor

# full_like
has_full_like = hasattr(mindspore.mint, 'full_like')


def full_like(input, fill_value, *, dtype=None, layout=msadapter.strided, device=None, requires_grad=None,
              memory_format=msadapter.preserve_format):
    """Return a tensor with the input shape filled with fill_value."""
    device = _normalize_device(device)
    use_mint = has_full_like and (_use_mint_creation() or device is not None or
                                  (isinstance(input, mindspore.Tensor) and input.is_meta))
    if use_mint:
        tensor = mindspore.mint.full_like(input, fill_value, dtype=dtype, device=device)
    else:
        if dtype is None:
            dtype = input.dtype
        tensor = full(input.shape, fill_value, dtype=dtype)
    if requires_grad:
        tensor.requires_grad = requires_grad
    return tensor


# quantize_per_tensor


# quantize_per_channel


# dequantize


# complex
def complex(real, imag):
    _complex = _get_cache_prim(ops.Complex)()
    return _complex(real, imag)

# polar
has_polar = hasattr(mindspore.mint, 'polar')
def polar(abs, angle):
    if use_pyboost() and has_polar:
        if abs.dtype == mindspore.float64 or angle.dtype == mindspore.float64:
            return mindspore.mint.polar(abs.to(mindspore.float32), angle.to(mindspore.float32)).to(mindspore.float64)
        return mindspore.mint.polar(abs, angle)
    return ops.polar(abs, angle)

# heaviside
def heaviside(input, values):
    return ops.heaviside(input, values)


class _CPUBufferTensor(mindspore.Tensor):
    """Keep checkpoint views on the host when the active device is an accelerator.

    Native view operations follow the current device and can otherwise move the
    entire buffer before slicing. Only wrap the views needed by the CPU reader.
    """

    def view(self, *args, **kwargs):
        with mindspore.DeviceCtx("CPU", 0):
            return mindspore.Tensor._make_subclass(_CPUBufferTensor, super().view(*args, **kwargs)) # pylint: disable=protected-access

    def reshape(self, *args, **kwargs):
        with mindspore.DeviceCtx("CPU", 0):
            return mindspore.Tensor._make_subclass(_CPUBufferTensor, super().reshape(*args, **kwargs)) # pylint: disable=protected-access

    def __getitem__(self, key):
        with mindspore.DeviceCtx("CPU", 0):
            return super().__getitem__(key)


def asarray(obj, *, dtype=None, device=None, copy=None, requires_grad=False):
    """Create a CPU uint8 tensor from a contiguous byte buffer.

    Writable buffers are shared by default. Read-only buffers need a private
    copy because MindSpore tensors may write through their backing address.
    """
    if dtype != mindspore.uint8 or device not in (None, "cpu"):
        raise NotImplementedError("asarray only supports dtype=uint8 on CPU")
    if requires_grad is not False:
        raise ValueError("asarray only supports requires_grad=False for uint8")
    if copy is not None and not isinstance(copy, bool):
        raise TypeError("copy must be a bool or None")
    if not isinstance(obj, (bytes, bytearray, memoryview)):
        raise TypeError("asarray expects bytes, bytearray or memoryview")
    # Own a separate export even if the caller releases its original view.
    buffer = memoryview(obj)
    if not buffer.c_contiguous or buffer.itemsize != 1 or buffer.ndim != 1:
        raise ValueError("asarray expects a contiguous one-dimensional byte buffer")
    if buffer.readonly and copy is False:
        raise ValueError("asarray cannot share a read-only buffer with copy=False")
    if not buffer.nbytes:
        tensor = empty(0, dtype=dtype, device="cpu")
    else:
        if copy or buffer.readonly:
            buffer = bytearray(buffer)
        tensor = frombuffer(buffer, dtype=dtype)
    if _creation_target_is_cpu():
        return tensor
    return mindspore.Tensor._make_subclass(_CPUBufferTensor, tensor) # pylint: disable=protected-access


def frombuffer(buffer, *, dtype=None, count=-1, offset=0, requires_grad=False):
    tensor = mindspore.frombuffer(buffer, dtype=dtype, count=count, offset=offset)
    tensor.requires_grad = requires_grad
    return tensor


__all__ = ['arange', 'asarray', 'as_strided', 'complex', 'empty', 'empty_like',
           'eye', 'from_numpy', 'full', 'full_like', 'frombuffer',
           'heaviside', 'linspace', 'logspace', 'ones', 'ones_like',
           'polar', 'range', 'sparse_coo_tensor', 'zeros', 'zeros_like'
           ]
