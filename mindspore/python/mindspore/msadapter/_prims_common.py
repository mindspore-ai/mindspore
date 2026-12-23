"""Compatibility helpers used by PyTorch operators and distributed modules."""

from collections.abc import Sequence
from typing import Tuple

import msadapter

ShapeType = Sequence


def _validate_shape(shape: ShapeType) -> None:
    """Validate dimensions accepted by ``make_contiguous_strides_for``."""
    if not isinstance(shape, Sequence):
        raise AssertionError(f"shape must be a Sequence, got {type(shape)}")
    for dim in shape:
        if isinstance(dim, (int, msadapter.SymInt)):
            if isinstance(dim, int):
                msadapter._check_is_size(dim)  # pylint: disable=protected-access
        elif dim < 0:
            raise AssertionError(f"length must be non-negative, got {dim}")


def _sym_max(value, minimum):
    """Return the maximum while preserving symbolic dimension arithmetic."""
    if isinstance(value, int):
        return max(value, minimum)
    sym_max = getattr(msadapter, "sym_max", None)
    if sym_max is None:
        raise NotImplementedError(
            "symbolic dimensions require msadapter.sym_max support"
        )
    return sym_max(value, minimum)


def make_contiguous_strides_for(shape: ShapeType, row_major: bool = True) -> Tuple:
    """Return the strides of a contiguous tensor with the requested layout.

    With ``row_major=False``, the final two dimensions use column-major matrix
    strides while any leading batch dimensions retain row-major strides.
    """
    _validate_shape(shape)
    if not shape:
        return ()

    strides = []
    multiplier = 1
    for dim in reversed(shape):
        strides.append(multiplier)
        multiplier *= _sym_max(dim, 1)

    result = tuple(reversed(strides))
    if row_major or len(shape) < 2:
        return result
    return result[:-2] + (1, _sym_max(shape[-2], 1))


__all__ = ["ShapeType", "make_contiguous_strides_for"]
