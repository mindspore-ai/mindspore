"""Torch-compatible dtype and scalar normalization helpers."""

import numpy as np
import mindspore
from mindspore import ops
from .._bind import get_default_dtype


_SIGNED_BITS = {
    mindspore.int8: 8,
    mindspore.int16: 16,
    mindspore.int32: 32,
    mindspore.int64: 64,
}
_SIGNED_BY_BITS = {bits: dtype for dtype, bits in _SIGNED_BITS.items()}
_FLOAT_BITS = {
    mindspore.float16: 16,
    mindspore.bfloat16: 16,
    mindspore.float32: 32,
    mindspore.float64: 64,
}
_COMPLEX_BITS = {
    mindspore.complex64: 32,
    mindspore.complex128: 64,
}


def normalize_scalar(value):
    """Convert NumPy scalars to the weak Python scalars accepted by Torch APIs."""
    return value.item() if isinstance(value, np.generic) else value


def npu_scalar(value, reference):
    """Materialize a weak Python scalar without turning it into a CPU operand."""
    value = normalize_scalar(value)
    dtype = getattr(reference, "dtype", None)
    if dtype not in _FLOAT_BITS and dtype not in _COMPLEX_BITS:
        if isinstance(value, float):
            dtype = get_default_dtype()
        elif dtype is None or dtype == mindspore.bool_:
            dtype = mindspore.bool_ if isinstance(value, bool) else mindspore.int64
    return mindspore.mint.full((), value, dtype=dtype, device="Ascend")


def _promote_integral(dtype1, dtype2):
    """Return the common dtype for two integral or boolean operands."""
    if dtype1 == mindspore.bool_:
        return dtype2
    if dtype2 == mindspore.bool_:
        return dtype1
    if dtype1 == mindspore.uint8 and dtype2 == mindspore.uint8:
        return mindspore.uint8
    if dtype1 == mindspore.uint8 or dtype2 == mindspore.uint8:
        signed = dtype2 if dtype1 == mindspore.uint8 else dtype1
        signed_bits = _SIGNED_BITS[signed]
        return _SIGNED_BY_BITS[16 if signed_bits == 8 else signed_bits]
    return _SIGNED_BY_BITS[max(_SIGNED_BITS[dtype1], _SIGNED_BITS[dtype2])]


def promote_dtype(dtype1, dtype2):
    """Return the common dtype used by Torch for the supported dense dtypes."""
    if dtype1 == dtype2:
        return dtype1

    if dtype1 in _COMPLEX_BITS or dtype2 in _COMPLEX_BITS:
        complex_bits = max(_COMPLEX_BITS.get(dtype1, 0), _COMPLEX_BITS.get(dtype2, 0))
        float_bits = max(_FLOAT_BITS.get(dtype1, 0), _FLOAT_BITS.get(dtype2, 0))
        component_bits = max(complex_bits, float_bits)
        return mindspore.complex128 if component_bits > 32 else mindspore.complex64

    if dtype1 in _FLOAT_BITS or dtype2 in _FLOAT_BITS:
        if {dtype1, dtype2} == {mindspore.float16, mindspore.bfloat16}:
            return mindspore.float32
        float_dtype = dtype1 if dtype1 in _FLOAT_BITS else dtype2
        if dtype1 in _FLOAT_BITS and dtype2 in _FLOAT_BITS:
            if mindspore.float64 in (dtype1, dtype2):
                return mindspore.float64
            if mindspore.float32 in (dtype1, dtype2):
                return mindspore.float32
        return float_dtype

    return _promote_integral(dtype1, dtype2)


def promote_tensors(*tensors):
    """Cast tensors to a common Torch-compatible dtype before plugin dispatch."""
    if not tensors:
        return tensors
    dtype = tensors[0].dtype
    for tensor in tensors[1:]:
        dtype = promote_dtype(dtype, tensor.dtype)
    return tuple(tensor if tensor.dtype == dtype else ops.cast(tensor, dtype) for tensor in tensors)
