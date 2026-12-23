"""Torch-compatible scalar normalization helpers backed by shared promotion."""

import numpy as np

from mindspore.common.type_promotion import promote_dtype, promote_tensors


def normalize_scalar(value):
    """Convert NumPy scalars to the weak Python scalars accepted by Torch APIs."""
    return value.item() if isinstance(value, np.generic) else value


__all__ = ["normalize_scalar", "promote_dtype", "promote_tensors"]
