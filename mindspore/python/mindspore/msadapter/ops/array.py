"""array op"""

# View-like operators intentionally propagate the Torch-style ``_base`` attribute.
# pylint: disable=protected-access
import numbers
import warnings
from collections.abc import Iterable
import numpy as np
from msadapter.configs import MS27
import mindspore
from mindspore import ops
from mindspore.ops._primitive_cache import _get_cache_prim
from mindspore.ops.operations._grad_ops import StridedSliceGrad

from .._C import is_grad_enabled
from ..configs import use_pyboost, on_orange_pi, HAS_OP_PLUGIN, use_native_view, use_mint_pynative
from ..overrides import (
    get_dispatch_flags,
    handle_torch_dispatch,
    handle_torch_function,
)
from .other import broadcast_tensors
from ._inner import get_item
from ._inner import call_ms_func, _copy_out
from ._promotion import npu_scalar, promote_dtype, promote_tensors

# adjoint

# argwhere
def argwhere(input):
    if use_pyboost():
        return mindspore.mint.nonzero(input)
    return ops.argwhere(input)

# cat
has_cat = hasattr(mindspore.mint, 'cat')
def cat(tensors, dim=0, *, out=None):
    tensors = tuple(tensors)
    tensors = promote_tensors(*tensors)
    if (HAS_OP_PLUGIN or use_pyboost() or use_mint_pynative()) and has_cat:
        return call_ms_func(mindspore.mint.cat, tensors, dim, out=out)
    return call_ms_func(ops.cat, tensors, dim, out=out)

# concat
has_concat = hasattr(mindspore.mint, 'concat')
def concat(tensors, dim=0, *, out=None):
    return cat(tensors, dim, out=out)

# concatenate
def concatenate(tensors, dim=None, out=None, *, axis=None):
    if dim is not None and axis is not None:
        raise TypeError("concatenate() received both 'dim' and 'axis'")
    if dim is None:
        dim = 0 if axis is None else axis
    return cat(tensors, dim, out=out)

# conj
def conj(input):
    return ops.conj(input)

# chunk
has_chunk = hasattr(mindspore.mint, 'chunk')
def chunk(input, chunks, dim=0):
    """Split input along dim into up to chunks pieces, preserving subclass dispatch."""
    if use_pyboost() and has_chunk:
        return mindspore.mint.chunk(input, chunks, dim)
    # Keep the operation intact for subclasses before ops.chunk decomposes it.
    args = (input, chunks, dim)
    has_function, has_dispatch = get_dispatch_flags(args)
    if has_function:
        return handle_torch_function(chunk, args, *args)
    if has_dispatch:
        return handle_torch_dispatch(chunk, args, *args)
    return ops.chunk(input, chunks, dim)

# dsplit


# column_stack


# dstack


# gather
has_gather = hasattr(mindspore.mint, 'gather')
def gather(input, dim, index, *, sparse_grad=False, out=None):
    if use_pyboost() and has_gather:
        return mindspore.mint.gather(input, dim, index)
    index = ops.where(index < input.shape[dim], index, index - input.shape[dim])
    return ops.gather_elements(input, dim, index)

def gather_nd(input, indices):
    return ops.gather_nd(input, indices)

def tf_gather(input, indices, axis, batch_dims=0):
    return ops.gather(input, indices, axis, batch_dims)

# hsplit


# hstack
def hstack(tensors):
    if ((use_mint_pynative() or
            (HAS_OP_PLUGIN and mindspore.get_context('device_target') == 'CPU')) and
            hasattr(mindspore.mint, 'hstack')):
        return mindspore.mint.hstack(tuple(tensors))
    return ops.hstack(tensors)


# index_fill
def index_fill(input, dim, index, value):
    return ops.index_fill(input, dim, index, value)

# index_add
def index_add(input, dim, index, source, *, alpha=1):
    if use_pyboost():
        if MS27:
            return mindspore.mint.index_add(input, dim, index, source, alpha=alpha)
        return mindspore.ops.auto_generate.gen_ops_prim.index_add_ext_op(input, index, source, dim, alpha)
    return ops.index_add(input, index, source, dim)

def inplace_index_add(input, dim, index, source):
    _inplace = _get_cache_prim(ops.InplaceIndexAdd)(dim)
    return _inplace(input, index, source)

# index_copy


# index_reduce


# index_select
has_index_select = hasattr(mindspore.mint, 'index_select')
def index_select(input, dim, index, *, out=None):
    if use_pyboost() and has_index_select:
        return call_ms_func(mindspore.mint.index_select, input, dim, index, out=out)
    return call_ms_func(ops.index_select, input, dim, index, out=out)

# masked_select
has_masked_select = hasattr(mindspore.mint, 'masked_select')
def masked_select(input, mask, *, out=None):
    if (use_pyboost() or use_mint_pynative()) and has_masked_select:
        return call_ms_func(mindspore.mint.masked_select, input, mask, out=out)
    return call_ms_func(ops.masked_select, input, mask, out=out)

# movedim


# moveaxis


# narrow
has_narrow = hasattr(mindspore.mint, 'narrow')
def narrow(input, dim, start, length):
    if use_native_view() and has_narrow:
        tensor = mindspore.mint.narrow(input, dim, start, length)
    else:
        tensor = ops.narrow(input, dim, start, length)
    tensor._base = input
    return tensor
# narrow_copy


# nonzero
has_nonzero = hasattr(mindspore.mint, 'nonzero')
def nonzero(input, *, as_tuple=False):
    """Return the indices of non-zero elements."""
    if isinstance(input, mindspore.Tensor) and input.device.type == 'cpu' and not HAS_OP_PLUGIN:
        if as_tuple and input.ndim == 0:
            input = input.reshape((1,))
        out = _get_cache_prim(ops.NonZero)()(input)
        if as_tuple:
            return tuple(out[:, axis] for axis in range(max(1, input.ndim)))
        return out
    if use_mint_pynative() and has_nonzero:
        if as_tuple and input.ndim == 0:
            input = input.reshape((1,))
        if as_tuple and mindspore.get_context('device_target') == 'CPU' and not HAS_OP_PLUGIN:
            indices = mindspore.mint.nonzero(input, as_tuple=False)
            return tuple(indices[:, axis] for axis in range(input.ndim))
        return mindspore.mint.nonzero(input, as_tuple=as_tuple)
    if as_tuple and input.ndim == 0:
        input = input.reshape((1,))
    if as_tuple and not HAS_OP_PLUGIN:
        if use_pyboost() and has_nonzero:
            out = mindspore.mint.nonzero(input, as_tuple=False)
        else:
            out = _get_cache_prim(ops.NonZero)()(input)
        return tuple(out[:, axis] for axis in range(max(1, input.ndim)))
    if use_pyboost() and has_nonzero:
        return mindspore.mint.nonzero(input, as_tuple=as_tuple)
    if as_tuple:
        return ops.nonzero(input, as_tuple=True)
    return _get_cache_prim(ops.NonZero)()(input)

# permute
has_permute = hasattr(mindspore.mint, 'permute')
def permute(input, *dims):
    if isinstance(dims[0], Iterable):
        dims = dims[0]
    if use_native_view() and has_permute:
        tensor = mindspore.mint.permute(input, dims)
    else:
        tensor =ops.permute(input, dims)
    tensor._base = input
    return tensor

# reshape
has_reshape = hasattr(mindspore.mint, 'reshape')
def reshape(input, shape):
    if use_pyboost() and has_reshape:
        tensor = mindspore.mint.reshape(input, shape)
    else:
        tensor = ops.reshape(input, shape)
    if tensor.is_contiguous():
        tensor._base = input
    return tensor

# row_stack

# select
has_select = hasattr(mindspore.mint, 'select')
def select(input, dim, index):
    if use_pyboost() and has_select:
        return mindspore.mint.select(input, dim, index)
    slices = ()
    for _ in range(dim):
        slices += (slice(None, None, None),)
    slices += (index,)
    return input[slices]

# scatter
has_scatter = hasattr(mindspore.mint, 'scatter')
def scatter(input, dim, index, src):
    if use_pyboost() and has_scatter:
        return mindspore.mint.scatter(input, dim, index, src)
    if not isinstance(src, mindspore.Tensor):
        src = ops.full(index.shape, src, dtype=input.dtype)
    return ops.tensor_scatter_elements(input, index, src, dim)

def tf_scatter_nd_update(input, indices, updates):
    return ops.scatter_nd_update(input, indices, updates)

def tf_scatter_nd(indices, updates, shape):
    return ops.scatter_nd(indices, updates, shape)

# diagonal_scatter


# select_scatter


# slice_scatter


# scatter_add
has_scatter_add = hasattr(mindspore.mint, 'scatter_add')
def scatter_add(input, dim, index, src):
    if use_pyboost() and has_scatter_add:
        return mindspore.mint.scatter_add(input, dim, index, src)
    return ops.tensor_scatter_elements(input, index, src, dim, 'add')

# scatter_reduce


# scatter_nd_update
def scatter_nd_update(input, indices, update):
    return ops.scatter_nd_update(input, indices, update)


def scatter_update(input, indices, updates):
    return ops.scatter_update(input, indices, updates)

# split
has_split = hasattr(mindspore.mint, 'split')
def split(tensor, split_size_or_sections, dim=0):
    """Split a tensor into multiple chunks along a dimension."""
    # FIXME: mint.split accuracy issue
    if use_pyboost() and has_split:
        # The pyboost SplitTensor/SplitWithSize path is dispatched by MindSpore
        # core __fallback__ / __ms_dispatch__.
        return mindspore.mint.split(tensor, split_size_or_sections, dim)
    args = (tensor, split_size_or_sections, dim)
    has_function, has_dispatch = get_dispatch_flags(args)
    if has_function:
        return handle_torch_function(split, args, *args)
    if has_dispatch:
        return handle_torch_dispatch(split, args, *args)
    return ops.split(tensor, split_size_or_sections, dim)

# squeeze
has_squeeze = hasattr(mindspore.mint, 'squeeze')
def squeeze(input, dim=None):
    if use_pyboost() and has_squeeze:
        tensor = mindspore.mint.squeeze(input, dim)
    else:
        tensor = ops.squeeze(input, dim)
    tensor._base = input
    return tensor

# stack
has_stack = hasattr(mindspore.mint, 'stack')
def _stack_out(out, value):
    """Respect PyTorch's output casting rules before resizing or writing out."""
    if ((value.is_complex() and not out.is_complex()) or
            (value.is_floating_point() and not (out.is_floating_point() or out.is_complex())) or
            (out.dtype == mindspore.bool_ and value.dtype != mindspore.bool_)):
        raise TypeError(f"stack(): input types can't be cast to the desired output type {out.dtype}")
    if out.dtype != value.dtype:
        value = value.to(dtype=out.dtype, device=out.device.type)
    if out.shape != value.shape:
        if out.numel():
            warnings.warn("An output with one or more elements was resized to match the stack result.", stacklevel=3)
        out.data = out.new_empty(value.shape, device=out.device.type)
    return _copy_out(out, value)


def _stack_cpu(tensors, dim, out):
    """Stack host tensors without switching the process-wide Ascend context."""
    if not tensors:
        raise RuntimeError("stack expects a non-empty TensorList")
    if not isinstance(dim, numbers.Integral) or isinstance(dim, bool):
        raise TypeError("stack(): argument 'dim' must be int")
    rank = tensors[0].ndim + 1
    if not -rank <= dim < rank:
        raise IndexError(f"Dimension out of range (expected to be in range of [{-rank}, {rank - 1}], but got {dim})")
    if any(tensor.shape != tensors[0].shape for tensor in tensors[1:]):
        raise RuntimeError("stack expects each tensor to be equal size")
    if out is not None and not out.is_cpu:
        raise RuntimeError("stack expects all tensors to be on the same device")
    if out is not None and is_grad_enabled() and any(t.requires_grad for t in (*tensors, out)):
        raise RuntimeError("stack(): functions with out=... arguments don't support automatic differentiation")
    common_dtype = tensors[0].dtype
    for tensor in tensors[1:]:
        common_dtype = promote_dtype(common_dtype, tensor.dtype)
    promoted = tuple(
        tensor if tensor.dtype == common_dtype else
        tensor.to(dtype=common_dtype, device=tensor.device.type)
        for tensor in tensors
    )
    # Never retarget the shared primitive cached by ops.stack.
    stack_prim = ops.Stack(axis=int(dim % rank)).set_device("CPU")
    result = stack_prim(promoted)
    return result if out is None else _stack_out(out, result)


def stack(tensors, dim=0, *, out=None):
    if (HAS_OP_PLUGIN or use_pyboost()) and has_stack:
        # StackExt has no CPU kernel without the plugin. DataLoader inputs can
        # still be on the host when the current execution device is Ascend.
        if (not HAS_OP_PLUGIN and isinstance(tensors, (list, tuple)) and
                not any(get_dispatch_flags((tensors, out))) and
                all(isinstance(t, mindspore.Tensor) and t.is_cpu for t in tensors)):
            return _stack_cpu(tensors, dim, out)
        return call_ms_func(mindspore.mint.stack, tensors, dim, out=out)
    return call_ms_func(ops.stack, tensors, dim, out=out)

# swapaxes
has_swapaxes = hasattr(mindspore.mint, 'swapaxes')
def swapaxes(input, dim0, dim1):
    return transpose(input, dim0, dim1)

# swapdims
def swapdims(input, dim0, dim1):
    return transpose(input, dim0, dim1)

# take
def take(input, index):
    input = input.view(-1)
    index_shape = index.shape
    index = index.view(-1)
    if on_orange_pi():
        return tf_gather(input, index, 0).view(index_shape)
    return gather(input, 0, index).view(index_shape)

# take_along_dim


# tensor_split
def tensor_split(input, indices_or_sections, dim=0):
    if isinstance(indices_or_sections, mindspore.Tensor):
        indices_or_sections = indices_or_sections.tolist()
    elif isinstance(indices_or_sections, Iterable):
        indices_or_sections = tuple(get_item(t) for t in indices_or_sections)
    return ops.tensor_split(input, indices_or_sections, dim)

# tile
has_tile = hasattr(mindspore.mint, 'tile')
def tile(input, dims):
    if use_pyboost() and has_tile:
        return mindspore.mint.tile(input, dims)
    return ops.tile(input, dims)

# transpose
has_transpose = hasattr(mindspore.mint, 'transpose')
def transpose(input, dim0, dim1):
    """Swap two dimensions of a tensor."""
    if use_native_view() and has_transpose:
        tensor = mindspore.mint.transpose(input, dim0, dim1)
        tensor._base = input
        return tensor
    ranks = list(range(input.ndim))
    rank0 = ranks[dim0]
    rank1 = ranks[dim1]
    ranks[dim0] = rank1
    ranks[dim1] = rank0
    tensor = permute(input, tuple(ranks))
    tensor._base = input
    return tensor

def t(input):
    assert input.ndim <= 2, 'Expects input to be <= 2-D tensor and transposes dimensions 0 and 1.'
    if input.ndim == 1:
        input._base = input
        return input
    tensor = transpose(input, 0, 1)
    tensor._base = input
    return tensor

# unbind
has_unbind = hasattr(mindspore.mint, 'unbind')
def unbind(input, dim=0):
    if (has_unbind and (use_pyboost() or use_mint_pynative()) and
            (mindspore.get_context('device_target') != 'CPU' or HAS_OP_PLUGIN)):
        return mindspore.mint.unbind(input, dim)
    return ops.unbind(input, dim)

# unravel_index

# unsqueeze
has_unsqueeze = hasattr(mindspore.mint, 'unsqueeze')
def unsqueeze(input, dim=None):
    if use_native_view() and has_unsqueeze:
        tensor = mindspore.mint.unsqueeze(input, dim)
    else:
        tensor = ops.expand_dims(input, dim)
    tensor._base = input
    return tensor

# vsplit

# vstack
def vstack(input):
    if (HAS_OP_PLUGIN and mindspore.get_context('device_target') == 'CPU' and
            hasattr(mindspore.mint, 'vstack')):
        return mindspore.mint.vstack(tuple(input))
    return ops.vstack(input)

_SLICE_ERROR = (
    'only integers, slices (`:`), ellipsis (`...`), '
    'newaxis (`None`) and integer or boolean arrays are valid indices'
)

# where
def where(condition, *args, out=None):
    """Select elements from two tensors according to a condition."""
    if len(args) == 0:
        return nonzero(condition, as_tuple=True)
    assert len(args) == 2
    input, other = args
    if condition.device.type == "npu":
        if isinstance(input, numbers.Real):
            input = npu_scalar(input, other)
        if isinstance(other, numbers.Real):
            other = npu_scalar(other, input)
    output = mindspore.mint.where(condition, input, other)
    if out is not None:
        if out.dtype != output.dtype:
            raise RuntimeError(f"Expected out dtype {output.dtype}, but got {out.dtype}")
        return _copy_out(out, output)
    return output

def _as_index(idx, need_scalar=True):
    """Helper function to parse idx as an index.
    """
    if isinstance(idx, numbers.Integral):
        return idx, True

    idx = mindspore.Tensor(idx)
    if need_scalar and idx.ndim not in (None, 0):
        raise IndexError(_SLICE_ERROR + ', got {!r}'.format(idx))

    if idx.ndim == 0:
        return idx.item(), True
    return idx, False


def cumprod(x, axis=0, exclusive=False, reverse=False):
    """Return the cumulative product along an axis."""
    x = np.array(x)
    if reverse:
        x = np.flip(x, axis=axis)

    if exclusive:
        shifted_x = np.ones_like(x)
        if axis == 0:
            shifted_x[1:] = x[:-1]
        else:
            shifted_x[:, 1:] = x[:, :-1]
        result = np.cumprod(shifted_x, axis=axis)
    else:
        result = np.cumprod(x, axis=axis)

    if reverse:
        result = np.flip(result, axis=axis)

    return result

def moveaxis(a, source, destination):
    """Raises ValueError if source, destination not in (-ndim(a), ndim(a))."""
    if not source and not destination:
        return a

    if isinstance(source, int):
        source = (source,)
    if isinstance(destination, int):
        destination = (destination,)
    if len(source) != len(destination):
        raise ValueError('The lengths of source and destination must equal')

    a_rank = a.ndim

    def _correct_axis(axis, rank):
        if axis < 0:
            return axis + rank
        return axis

    source = tuple(_correct_axis(axis, a_rank) for axis in source)
    destination = tuple(_correct_axis(axis, a_rank) for axis in destination)

    if a.ndim is not None:
        perm = [i for i in range(a_rank) if i not in source]
        for dest, src in sorted(zip(destination, source)):
            assert dest <= len(perm)
            perm.insert(dest, src)
    else:
        r = ops.range(0, a_rank, 1)

        def _remove_indices(a, b):
            """Remove indices (`b`) from `a`."""
            items = ops.unstack(
                ops.sort(ops.stack(b))
            )

            i = 0
            result = []

            for item in items:
                result.append(a[i:item])
                i = item + 1

            result.append(a[i:])

            return ops.concat(result, 0)

        minus_sources = _remove_indices(r, source)
        minus_dest = _remove_indices(r, destination)

        perm = ops.scatter_nd(
            ops.expand_dims(minus_dest, 1), minus_sources, [a_rank]
        )
        perm = ops.tensor_scatter_update(
            perm, ops.expand_dims(destination, 1), source
        )
    a = ops.transpose(a, tuple(perm))

    return a

def _slice_helper(tensor, slice_spec, do_update=False, updates=None):
    """Helper function for __getitem__ and _with_index_update_helper.
    """
    begin, end, strides = [], [], []
    new_axis_mask, shrink_axis_mask = 0, 0
    begin_mask, end_mask = 0, 0
    ellipsis_mask = 0
    advanced_indices = []
    shrink_indices = []
    for index, s in enumerate(slice_spec):
        if isinstance(s, slice):
            if s.start is not None:
                begin.append(s.start)
            else:
                begin.append(0)
                begin_mask |= (1 << index)
            if s.stop is not None:
                end.append(s.stop)
            else:
                end.append(0)
                end_mask |= (1 << index)
            if s.step is not None:
                strides.append(s.step)
            else:
                strides.append(1)
        elif s is Ellipsis:
            begin.append(0)
            end.append(0)
            strides.append(1)
            ellipsis_mask |= (1 << index)
        elif s is None:
            # begin.append(0)
            # end.append(0)
            # strides.append(1)
            new_axis_mask |= (1 << index)
        else:
            s, is_scalar = _as_index(s, False)
            if is_scalar:
                begin.append(s)
                end.append(s + 1)
                strides.append(1)
                shrink_axis_mask |= (1 << index)
                shrink_indices.append(index)
            else:
                begin.append(0)
                end.append(0)
                strides.append(1)
                begin_mask |= (1 << index)
                end_mask |= (1 << index)
                advanced_indices.append((index, s, ellipsis_mask != 0))

    if do_update and not advanced_indices:
        return strided_slice_update(
            tensor,
            begin,
            end,
            strides,
            updates,
            begin_mask=begin_mask,
            end_mask=end_mask,
            shrink_axis_mask=shrink_axis_mask,
            new_axis_mask=new_axis_mask,
            ellipsis_mask=ellipsis_mask,
        )
    original_tensor = tensor
    tensor = ops.strided_slice(
        tensor,
        begin,
        end,
        strides,
        begin_mask=begin_mask,
        end_mask=end_mask,
        shrink_axis_mask=shrink_axis_mask,
        new_axis_mask=new_axis_mask,
        ellipsis_mask=ellipsis_mask,
    )

    if not advanced_indices:
        return tensor

    advanced_indices_map = {}
    for index, data, had_ellipsis in advanced_indices:
        if had_ellipsis:
            num_shrink = len([x for x in shrink_indices if x > index])
            dim = index - len(slice_spec) + num_shrink
        else:
            num_shrink = len([x for x in shrink_indices if x < index])
            dim = index - num_shrink
        advanced_indices_map[dim] = data
    dims = sorted(advanced_indices_map.keys())
    dims_contiguous = True
    if len(dims) > 1:
        if dims[0] < 0 <= dims[-1]:  # not all same sign
            dims_contiguous = False
        else:
            for i in range(len(dims) - 1):
                if dims[i] + 1 != dims[i + 1]:
                    dims_contiguous = False
                    break
    indices = [advanced_indices_map[x] for x in dims]
    indices = broadcast_tensors(*indices)
    stacked_indices = ops.stack(indices, axis=-1)
    # Skip the contiguous-dims optimization for update because there is no
    # tf.*scatter* op that supports the `axis` argument.
    if not dims_contiguous or updates is not None:
        if range(len(dims)) != dims:
            tensor = moveaxis(tensor, dims, range(len(dims)))
        tensor_shape_prefix = mindspore.Tensor(tensor.shape[: len(dims)])
        stacked_indices = where(
            stacked_indices < 0,
            stacked_indices + tensor_shape_prefix,
            stacked_indices,
        )
        if updates is None:
            return ops.gather_nd(tensor, stacked_indices)
        # We only need to move-axis `updates` in the contiguous case becausce
        # only in this case the result dimensions of advanced indexing are in
        # the middle of `updates`. In the non-contiguous case, those dimensions
        # are always at the front.
        if dims_contiguous:
            batch_size = stacked_indices.ndim - 1
            batch_start = dims[0]
            if batch_start < 0:
                batch_start += len(dims) - batch_size

            def range_(start, length):
                return range(start, start + length)

            updates = moveaxis(
                updates, range_(batch_start, batch_size), range(batch_size)
            )
        tensor = ops.tensor_scatter_update(tensor, stacked_indices, updates)
        if range(len(dims)) != dims:
            tensor = moveaxis(tensor, range(len(dims)), dims)
        return strided_slice_update(
            original_tensor,
            begin,
            end,
            strides,
            tensor,
            begin_mask=begin_mask,
            end_mask=end_mask,
            shrink_axis_mask=shrink_axis_mask,
            new_axis_mask=new_axis_mask,
            ellipsis_mask=ellipsis_mask,
        )

    # Note that gather_nd does not support gathering from inside the array.
    # To avoid shuffling data back and forth, we transform the indices and
    # do a gather instead.
    rank = tensor.ndim
    dims = [(x + rank if x < 0 else x) for x in dims]
    shape_tensor = tensor.shape
    dim_sizes = np.take_along_axis(np.array(shape_tensor), np.array(dims), axis=0)
    if len(dims) == 1:
        stacked_indices = indices[0]
    stacked_indices = ops.cast(stacked_indices, mindspore.int32)
    stacked_indices = where(
        stacked_indices < 0, stacked_indices + mindspore.Tensor(dim_sizes), stacked_indices
    )
    axis = dims[0]
    if len(dims) > 1:
        index_scaling = cumprod(dim_sizes, reverse=True, exclusive=True)

        def _tensordot(a, b):
            # TODO(b/168657656): This function should be replaced by
            # tensordot(axis=1) once MatMul has int32 XLA kernel.
            b = ops.broadcast_to(b, a.shape)
            return ops.sum(a * b, dim=-1)

        stacked_indices = _tensordot(stacked_indices, mindspore.Tensor(index_scaling))
        flat_shape = shape_tensor[:axis] + (-1,) + shape_tensor[axis + len(dims) :]
        tensor = ops.reshape(tensor, flat_shape)

    return ops.gather(tensor, stacked_indices, axis=axis)

def _as_spec_tuple(slice_spec):
    """Convert slice_spec to tuple."""
    if isinstance(slice_spec, (list, tuple)):
        is_index = True
        for s in slice_spec:
            if s is None or s is Ellipsis or isinstance(s, (list, tuple, slice)):
                is_index = False
                break
        if not is_index:
            return tuple(slice_spec)
    return (slice_spec,)

def getitem(self, slice_spec):
    """Apply Torch-style indexing to a tensor."""
    if (
        isinstance(slice_spec, bool)
        or (
            isinstance(slice_spec, mindspore.Tensor)
            and slice_spec.dtype == mindspore.bool_
        )
    ):
        return ops.boolean_mask(tensor=self, mask=slice_spec)

    if not isinstance(slice_spec, tuple):
        slice_spec = _as_spec_tuple(slice_spec)

    result_t = _slice_helper(self, slice_spec)
    return result_t

def setitem(a, slice_spec, updates):
    """Implementation of ndarray._with_index_*."""
    if (
        isinstance(slice_spec, bool)
        or (
            isinstance(slice_spec, mindspore.Tensor)
            and slice_spec.dtype == mindspore.bool_
        )
    ):
        slice_spec = nonzero(slice_spec)

    if not isinstance(slice_spec, tuple):
        slice_spec = _as_spec_tuple(slice_spec)

    a_dtype = a.dtype
    result_t = _slice_helper(a, slice_spec, True, updates)
    return result_t.astype(a_dtype)

def tensor_scatter_add(input, indeices, updates):
    return ops.tensor_scatter_add(input, indeices, updates)

def tensor_scatter_max(input, indeices, updates):
    return ops.tensor_scatter_max(input, indeices, updates)

def tensor_scatter_min(input, indeices, updates):
    return ops.tensor_scatter_min(input, indeices, updates)

def strided_slice_update(input, begin, end, strides, update, begin_mask=0, end_mask=0,
                         ellipsis_mask=0, new_axis_mask=0, shrink_axis_mask=0):
    strided_slice_grad = _get_cache_prim(StridedSliceGrad)(
        begin_mask, end_mask, ellipsis_mask, new_axis_mask, shrink_axis_mask)
    updated_tensor = strided_slice_grad(update, input.shape, begin, end, strides)
    return ops.assign(input, where(updated_tensor != 0, updated_tensor, input))

__all__ = [
    # adjoint,
    'argwhere',
    'cat',
    'concat',
    'concatenate',
    'conj',
    'chunk',
    # dsplit,
    # column_stack
    # dstack
    'gather',
    'gather_nd',
    'tf_gather',
    # hsplit
    'hstack',
    'index_fill',
    'index_add',
    'inplace_index_add',
    # index_copy
    # index_reduce
    'index_select',
    'masked_select',
    # movedim
    # moveaxis
    'narrow',
    # narrow_copy
    'nonzero',
    'permute',
    'reshape',
    # 'view',
    # row_stack
    'select',
    'scatter',
    'tf_scatter_nd_update',
    'tf_scatter_nd',
    # diagonal_scatter
    # select_scatter
    # slice_scatter
    'scatter_add',
    # scatter_reduce
    'scatter_nd_update',
    'scatter_update',
    'split',
    'squeeze',
    'stack',
    'swapaxes',
    'swapdims',
    'take',
    # take_along_dim
    'tensor_split',
    'tile',
    'transpose',
    't',
    'unbind',
    # unravel_index
    'unsqueeze',
    # vsplit
    'vstack',
    'where',
    'getitem',
    'setitem',
    'tensor_scatter_add',
    'tensor_scatter_max',
    'tensor_scatter_min',
    'strided_slice_update'
]
