# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Shared Torch-compatible dense dtype promotion helpers."""

from mindspore.common import dtype as mstype


_SIGNED_BITS = {
    mstype.int8: 8,
    mstype.int16: 16,
    mstype.int32: 32,
    mstype.int64: 64,
}
_SIGNED_BY_BITS = {bits: dtype for dtype, bits in _SIGNED_BITS.items()}
_UNSIGNED_BITS = {
    mstype.uint8: 8,
    mstype.uint16: 16,
    mstype.uint32: 32,
    mstype.uint64: 64,
}
_UNSIGNED_BY_BITS = {bits: dtype for dtype, bits in _UNSIGNED_BITS.items()}
_FLOAT_BITS = {
    mstype.float16: 16,
    mstype.bfloat16: 16,
    mstype.float32: 32,
    mstype.float64: 64,
}
_FLOAT_TYPES = tuple(_FLOAT_BITS)
_FLOAT8_TYPES = tuple(dtype for dtype in mstype.float_type if dtype not in _FLOAT_TYPES)
_COMPLEX_BITS = {
    mstype.complex64: 32,
    mstype.complex128: 64,
}
_WIDE_UNSIGNED = (mstype.uint16, mstype.uint32, mstype.uint64)


def _promote_integral(dtype1, dtype2):
    """Return the promoted dtype of two integral dtypes."""
    if dtype1 in _WIDE_UNSIGNED or dtype2 in _WIDE_UNSIGNED:
        raise RuntimeError("Promotion for uint16, uint32, uint64 types is not supported, "
                           f"attempted to promote {dtype1} and {dtype2}")
    if dtype1 == mstype.bool_:
        return dtype2
    if dtype2 == mstype.bool_:
        return dtype1
    if dtype1 == mstype.uint8 and dtype2 == mstype.uint8:
        return mstype.uint8
    if dtype1 in _UNSIGNED_BITS or dtype2 in _UNSIGNED_BITS:
        unsigned, signed = ((dtype1, dtype2) if dtype1 in _UNSIGNED_BITS else (dtype2, dtype1))
        if signed not in _SIGNED_BITS:
            raise RuntimeError(f"Unsupported dtype promotion between {dtype1} and {dtype2}")
        signed_bits = _SIGNED_BITS[signed]
        if _UNSIGNED_BITS[unsigned] < signed_bits:
            return signed
        return _SIGNED_BY_BITS[min(_UNSIGNED_BITS[unsigned] * 2, 64)]
    if dtype1 not in _SIGNED_BITS or dtype2 not in _SIGNED_BITS:
        raise RuntimeError(f"Unsupported dtype promotion between {dtype1} and {dtype2}")
    return _SIGNED_BY_BITS[max(_SIGNED_BITS[dtype1], _SIGNED_BITS[dtype2])]


def promote_dtype(dtype1, dtype2):
    """Return the common dtype selected by Torch type promotion.

    Supports the dense MindSpore dtypes (bool, integral, floating-point,
    Float8 and complex types) with the same promotion and error rules as Torch.
    """
    if dtype1 == dtype2:
        return dtype1

    if dtype1 in _FLOAT8_TYPES or dtype2 in _FLOAT8_TYPES:
        raise RuntimeError("Promotion for Float8 Types is not supported, "
                           f"attempted to promote {dtype1} and {dtype2}")

    if dtype1 in _COMPLEX_BITS or dtype2 in _COMPLEX_BITS:
        if dtype1 in _WIDE_UNSIGNED or dtype2 in _WIDE_UNSIGNED:
            raise RuntimeError("Promotion for uint16, uint32, uint64 types is not supported, "
                               f"attempted to promote {dtype1} and {dtype2}")
        complex_bits = max(_COMPLEX_BITS.get(dtype1, 0), _COMPLEX_BITS.get(dtype2, 0))
        float_bits = max(_FLOAT_BITS.get(dtype1, 0), _FLOAT_BITS.get(dtype2, 0))
        component_bits = max(complex_bits, float_bits)
        return mstype.complex128 if component_bits > 32 else mstype.complex64

    if dtype1 in _FLOAT_BITS or dtype2 in _FLOAT_BITS:
        if {dtype1, dtype2} == {mstype.float16, mstype.bfloat16}:
            return mstype.float32
        if mstype.float64 in (dtype1, dtype2):
            return mstype.float64
        if mstype.float32 in (dtype1, dtype2):
            return mstype.float32
        if dtype1 in _FLOAT_BITS and dtype2 in _FLOAT_BITS:
            return dtype1
        return dtype1 if dtype1 in _FLOAT_BITS else dtype2

    return _promote_integral(dtype1, dtype2)


def _cast_category(dtype):
    """Return the ordered Torch casting category of a dense dtype."""
    if dtype == mstype.bool_:
        return 0
    if dtype in mstype.int_type or dtype in mstype.uint_type:
        return 1
    if dtype in mstype.float_type:
        return 2
    if dtype in mstype.complex_type:
        return 3
    raise TypeError(f"Unsupported dtype for can_cast: {dtype}")


def can_cast(from_dtype, to_dtype):
    """Return whether ``to_dtype`` can safely receive values from ``from_dtype``.

    Matches ``torch.can_cast(..., casting='safe')`` for dense dtypes.
    """
    return _cast_category(to_dtype) >= _cast_category(from_dtype)


def promote_tensors(*tensors):
    """Cast tensors to a common Torch-compatible dtype."""
    if not tensors:
        return tensors
    dtype = tensors[0].dtype
    for tensor in tensors[1:]:
        dtype = promote_dtype(dtype, tensor.dtype)
    if all(tensor.dtype == dtype for tensor in tensors):
        return tuple(tensors)
    # Imported lazily to avoid a circular import during mindspore package setup.
    from mindspore import ops
    return tuple(tensor if tensor.dtype == dtype else ops.cast(tensor, dtype) for tensor in tensors)


__all__ = ["can_cast", "promote_dtype", "promote_tensors"]
