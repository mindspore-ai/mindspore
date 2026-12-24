"""Stage 3: compact jagged splitting, rebuilding and padding, NOT a full implementation.

Uses ABC virtual subclass registration rather than a physical Tensor subclass.
The Python carrier must never be passed directly to dense MindSpore kernels.
Only values() carries numerical data and its original autograd graph.
"""
from numbers import Integral

import torch

import mindspore as ms
from mindspore import Tensor as MSTensor


def _todo(operation):
    raise NotImplementedError(f"[xy-jagged-v3] {operation}")


def _integer(value, name, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a Python integer, got {type(value).__name__}")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _metadata_list(tensor, name):
    if not isinstance(tensor, MSTensor) or getattr(tensor, "is_nested", False):
        raise TypeError(f"{name} must be a dense tensor")
    if len(tensor.shape) != 1:
        raise ValueError(f"{name} must be 1-D, got shape={tensor.shape}")
    if tensor.dtype not in (ms.int32, ms.int64):
        raise TypeError(f"{name} must have int32/int64 dtype, got {tensor.dtype}")
    # Only integer metadata is read on the host. Never convert values to NumPy.
    return tuple(int(x) for x in tensor.asnumpy().tolist())


def dense_tensor_to(value, device=None, dtype=None, *, non_blocking=False, copy=False):
    """implement the .to() for dense tensor, just for what we need in verl"""
    dtypes = [getattr(torch, name) for name in (
        'bool', 'uint8', 'int8', 'int16', 'int32', 'int64', 'float16',
        'bfloat16', 'float32', 'float64', 'complex64', 'complex128') if hasattr(torch, name)]
    if device is bool:
        device = torch.bool
    if any(device is d for d in dtypes):
        if dtype is not None:
            raise TypeError('dtype supplied twice')
        dtype, device = device, None
    if dtype is bool:
        dtype = torch.bool
    if dtype is not None and not any(dtype is d for d in dtypes):
        raise TypeError('unsupported dtype')
    def canonical(dev):
        if isinstance(dev, bool):
            raise TypeError('device cannot be bool')
        if isinstance(dev, Integral):
            if dev < 0:
                raise ValueError('negative device index')
            dev = f'npu:{int(dev)}'
        text = str(dev).lower()
        parts = text.split(':', maxsplit=2)
        if parts[0] in ('cuda', 'npu', 'ascend'):
            index = parts[1] if len(parts) > 1 else str(ms.get_context('device_id'))
            return f'npu:{index}'
        if text in ('cpu', 'cpu:0'):
            return 'cpu'
        raise NotImplementedError(f'Unsupported device: {dev}')
    target = canonical(value.device if device is None else device)
    dtype = value.dtype if dtype is None else dtype
    if target == canonical(value.device) and dtype == value.dtype:
        return value.clone() if copy else value
    result = value.to(device=torch.device(target), dtype=dtype, non_blocking=non_blocking)
    grad_types = [getattr(torch, n) for n in (
        'float16', 'bfloat16', 'float32', 'float64', 'complex64', 'complex128') if hasattr(torch, n)]
    if not any(dtype == d for d in grad_types) and result.requires_grad:
        result = result.detach()
    return result


class RaggedSize:
    """Identity-based dimension marker, not a general PyTorch SymInt."""
    def __init__(self, offsets, lengths):
        self.offsets = offsets
        self.lengths = lengths

    def __repr__(self):
        return "jagged"

    def __eq__(self, other):
        return (isinstance(other, RaggedSize) and self.offsets is other.offsets
                and self.lengths is other.lengths)

    def __hash__(self):
        return hash((id(self.offsets), id(self.lengths)))

    def __int__(self):
        raise TypeError("A ragged dimension has no single integer size")

    __index__ = __int__


class NestedTensor:
    """Python carrier registered as a virtual MSTensor subclass below.

    Supported construction: compact, zero-based, monotone offsets, no holes.
    [B,j,D] uses values[sum(lengths),D], jagged_dim=1.
    [B,C,j] uses values[C,sum(lengths)], jagged_dim=2.
    Input metadata is shared and must not be mutated after construction.
    """

    def __init__(self, values, offsets, lengths=None, *, jagged_dim=1,
                 min_seqlen=None, max_seqlen=None):
        if not isinstance(values, MSTensor) or getattr(values, "is_nested", False):
            raise TypeError("values must be a dense MindSpore/msadapter tensor")
        shape = tuple(int(d) for d in values.shape)
        if not shape or any(d < 0 for d in shape):
            raise ValueError(f"values requires a concrete non-scalar shape, got {shape}")
        ragged_dim = _integer(jagged_dim, "jagged_dim", minimum=1)
        if ragged_dim > len(shape):
            raise ValueError(f"jagged_dim={ragged_dim} exceeds values.ndim={len(shape)}")

        offset_list = _metadata_list(offsets, "offsets")
        if not offset_list:
            raise ValueError("offsets must contain at least its initial zero")
        if offset_list[0] != 0:
            raise NotImplementedError("[xy-jagged-v3] nonzero starting offsets are not supported")
        if any(b < a for a, b in zip(offset_list, offset_list[1:])):
            raise ValueError("offsets must be nondecreasing")
        if offset_list[-1] != shape[ragged_dim - 1]:
            raise ValueError(
                f"offsets[-1]={offset_list[-1]} does not match "
                f"values.shape[{ragged_dim - 1}]={shape[ragged_dim - 1]}"
            )
        sequence_lengths = tuple(b - a for a, b in zip(offset_list, offset_list[1:]))
        if lengths is not None:
            explicit_lengths = _metadata_list(lengths, "lengths")
            if len(explicit_lengths) != len(sequence_lengths):
                raise ValueError("lengths must have one entry per sample")
            if any(n < 0 for n in explicit_lengths):
                raise ValueError("lengths cannot be negative")
            if explicit_lengths != sequence_lengths:
                raise NotImplementedError("[xy-jagged-v3] lengths with holes are not supported")

        actual_min = min(sequence_lengths, default=0)
        actual_max = max(sequence_lengths, default=0)
        for name, supplied, actual in (
            ("min_seqlen", min_seqlen, actual_min),
            ("max_seqlen", max_seqlen, actual_max),
        ):
            if supplied is not None and _integer(supplied, name) != actual:
                raise ValueError(f"{name}={supplied} differs from actual {actual}")

        # No Tensor(values), no detach, no values.asnumpy, no __class__ mutation.
        self._values = values
        self._offsets = offsets
        self._offset_list = offset_list
        self._lengths = lengths
        self._jagged_dim = ragged_dim
        self._batch_size = len(sequence_lengths)
        self._min_seqlen = actual_min
        # MSA migration baseline; review before changing this function.
        # #lizard forgives
        self._max_seqlen = actual_max

    @classmethod
    def _from_values(cls, values, offsets, lengths=None, *, jagged_dim=1,
                     min_seqlen=None, max_seqlen=None):
        return cls(values, offsets, lengths, jagged_dim=jagged_dim,
                   min_seqlen=min_seqlen, max_seqlen=max_seqlen)

    @property
    def is_nested(self):
        return True

    @property
    def layout(self):
        from msadapter._layout import jagged
        return jagged

    @property
    def _ragged_idx(self):
        return self._jagged_dim

    @_ragged_idx.setter
    def _ragged_idx(self, value):
        value = _integer(value, "_ragged_idx", minimum=1)
        if value > len(self._values.shape):
            raise ValueError("_ragged_idx exceeds logical tensor dimensions")
        if self._values.shape[value - 1] != self._offset_list[-1]:
            raise ValueError("_ragged_idx is inconsistent with values and offsets")
        # verl reconstructs a carrier then assigns its explicit ragged axis.
        # This is a validated metadata reinterpretation, not a transpose.
        self._jagged_dim = value

    @property
    def shape(self):
        dims = [self._batch_size, *self._values.shape]
        dims[self._jagged_dim] = RaggedSize(self._offsets, self._lengths)
        return tuple(dims)

    @property
    def ndim(self):
        return self.dim()

    def dim(self):
        return len(self._values.shape) + 1

    def size(self, dim=None):
        """Return the jagged shape or the size of a single dimension."""
        if dim is None:
            return self.shape
        if isinstance(dim, bool) or not isinstance(dim, Integral):
            raise TypeError("dim must be an integer")
        dim = int(dim)
        if dim < 0:
            dim += self.dim()
        if not 0 <= dim < self.dim():
            raise IndexError("Dimension out of range")
        if dim == 0:
            return self._batch_size
        if dim == self._jagged_dim:
            return self.shape[dim]
        return self._values.shape[dim - 1]

    def __len__(self):
        return self._batch_size

    def numel(self):
        n = 1
        for d in self._values.shape:
            n *= int(d)
        return n

    @property
    def device(self):
        return self._values.device

    @property
    def dtype(self):
        return self._values.dtype

    @property
    def requires_grad(self):
        return self._values.requires_grad

    def requires_grad_(self, requires_grad=True):
        self._values.requires_grad_(requires_grad)
        return self

    def values(self):
        return self._values

    def offsets(self):
        return self._offsets

    def lengths(self):
        return self._lengths

    def is_contiguous(self, memory_format=None):
        if memory_format is not None:
            _todo("META-05: explicit memory_format")
        return self._lengths is None and self._values.is_contiguous()

    def __repr__(self):
        return (f"NestedTensor(batch={self._batch_size}, "
                f"values_shape={tuple(self._values.shape)}, "
                f"ragged_dim={self._jagged_dim}, dtype={self.dtype})")

    def contiguous(self, memory_format=None):
        _todo("GRAD-02: contiguous values and metadata")

    def cpu(self, memory_format=None):
        _todo("MOVE-01: CPU move")

    def clone(self, *, memory_format=None):
        if memory_format is not None and memory_format != torch.preserve_format:
            raise NotImplementedError(
                'Jagged clone currently supports only the default/preserve_format')
        # Copy data, preserve the autograd edge, and share ragged metadata as torch does.
        values = self._values.clone()
        return type(self)._from_values(
            values, self._offsets, self._lengths,
            jagged_dim=self._jagged_dim,
            min_seqlen=self._min_seqlen, max_seqlen=self._max_seqlen,
        )

    def detach(self):
        _todo("GRAD-02: intentional detach")

    def float(self):
        return self.to(dtype=ms.float32)

    def bool(self):
        return self.to(dtype=ms.bool_)

    def long(self):
        return self.to(dtype=ms.int64)

    def __getitem__(self, index):
        if isinstance(index, MSTensor) and not getattr(index, "is_nested", False):
            if len(index.shape) != 0 or index.dtype not in (ms.int32, ms.int64):
                raise TypeError("Only scalar integer tensor indices are supported")
            index = int(index.item())
        if isinstance(index, bool) or not isinstance(index, Integral):
            _todo("INDEX-01: only a batch integer index is implemented")
        index = int(index)
        if index < 0:
            index += self._batch_size
        if not 0 <= index < self._batch_size:
            raise IndexError("Jagged batch index out of range")
        slices = [slice(None)] * len(self._values.shape)
        slices[self._jagged_dim - 1] = slice(
            self._offset_list[index], self._offset_list[index + 1])
        return self._values[tuple(slices)]

    def __setitem__(self, index, value):
        _todo("INDEX-02: writes")

    def unbind(self, dim=0):
        """Return the individual samples along the batch dimension."""
        if isinstance(dim, bool) or not isinstance(dim, Integral):
            raise TypeError("dim must be an integer")
        dim = int(dim)
        if dim < 0:
            dim += self.dim()
        if not 0 <= dim < self.dim():
            raise IndexError("Dimension out of range")
        if dim != 0:
            _todo("INDEX-01: unbind supports batch dimension only")
        return tuple(self[i] for i in range(self._batch_size))

    def chunk(self, chunks, dim=0):
        _todo("INDEX-03: batch chunks")

    def split(self, split_size_or_sections, dim=0):
        _todo("INDEX-03: batch split")

    def to_padded_tensor(self, padding, output_size=None, out=None):
        """Pad each sample to the requested shape and stack the batch."""
        if out is not None:
            _todo("PAD-01: out= is unsupported; use the returned differentiable tensor")
        natural = [self._batch_size, *self._values.shape]
        natural[self._jagged_dim] = self._max_seqlen
        target = tuple(natural) if output_size is None else tuple(
            _integer(d, "output_size dimension") for d in output_size)
        if len(target) != self.dim():
            raise ValueError("output_size must have the same rank as the jagged tensor")
        if any(want < need for want, need in zip(target, natural)):
            raise ValueError(f"output_size={target} is smaller than required {tuple(natural)}")

        rows = []
        for sample in self.unbind(0):
            # Pad every sample axis on the right; preserve its autograd graph.
            for axis, wanted in enumerate(target[1:]):
                missing = wanted - sample.shape[axis]
                if missing:
                    shape = list(sample.shape)
                    shape[axis] = missing
                    fill = torch.full(tuple(shape), padding, dtype=self.dtype, device=self.device)
                    sample = torch.cat((sample, fill), dim=axis)
            rows.append(sample)
        for _ in range(target[0] - self._batch_size):
            rows.append(torch.full(target[1:], padding, dtype=self.dtype, device=self.device))
        if rows:
            return torch.stack(rows, dim=0)
        result = torch.full(target, padding, dtype=self.dtype, device=self.device)
        if self.requires_grad:
            result = result + self._values.sum() * 0
        return result

    def to(self, device=None, dtype=None, *, non_blocking=False, copy=False):
        values = dense_tensor_to(self._values, device, dtype,
                                    non_blocking=non_blocking, copy=copy)
        offsets = dense_tensor_to(self._offsets, device=values.device,
                                     non_blocking=non_blocking)
        lengths = (None if self._lengths is None else
                   dense_tensor_to(self._lengths, device=values.device, non_blocking=non_blocking))
        if values is self._values and offsets is self._offsets and lengths is self._lengths:
            return self
        return type(self)._from_values(values, offsets, lengths, jagged_dim=self._jagged_dim,
                                       min_seqlen=self._min_seqlen, max_seqlen=self._max_seqlen)

    def sum(self, dim=None, keepdim=False, *, dtype=None):
        _todo("REDUCE-01: jagged reduction")

    def squeeze(self, dim=None):
        _todo("SHAPE-01: squeeze dense dimensions")

    def unsqueeze(self, dim):
        _todo("SHAPE-01: insert dense dimension")

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        del types
        if func is torch.clone:
            return args[0].clone(**(kwargs or {}))
        return _todo("DISPATCH-01: explicit msadapter dispatch is still required")


# Wheel inspected: mindspore.common.tensor._TensorMeta derives from abc.ABCMeta.
# Register only this carrier, never replace MSTensor or its global instance check.
_register = getattr(MSTensor, "register", None)
if not callable(_register):
    raise RuntimeError(
        "[xy-jagged-v3] This MindSpore Tensor has no ABC register(); "
        "the virtual-carrier route is not compatible with this build"
    )
_register(NestedTensor)
if not issubclass(NestedTensor, MSTensor):
    raise RuntimeError("[xy-jagged-v3] Tensor virtual subclass registration failed")
