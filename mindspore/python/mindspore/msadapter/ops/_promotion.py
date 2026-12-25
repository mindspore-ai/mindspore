"""Torch-compatible scalar normalization helpers backed by shared promotion."""

import numpy as np

from mindspore.common.type_promotion import promote_dtype, promote_tensors


def normalize_scalar(value):
    """Convert NumPy scalars to the weak Python scalars accepted by Torch APIs."""
    return value.item() if isinstance(value, np.generic) else value


def promote_types(type1, type2):
    """Return the common dtype of two torch dtypes without allocating tensors."""
    from msadapter import dtype, float8_e4m3fnuz, float8_e5m2fnuz

    for position, (name, value) in enumerate((("type1", type1), ("type2", type2)), 1):
        if not isinstance(value, dtype) and value is not float8_e4m3fnuz and value is not float8_e5m2fnuz:
            raise TypeError(
                f"promote_types(): argument '{name}' (position {position}) must be torch.dtype, "
                f"not {type(value).__name__}"
            )
    if type1 == type2:
        return type1
    if (type1 is float8_e4m3fnuz or type1 is float8_e5m2fnuz or
            type2 is float8_e4m3fnuz or type2 is float8_e5m2fnuz):
        raise RuntimeError(
            f"Promotion for Float8 Types is not supported, attempted to promote {type1} and {type2}"
        )
    return promote_dtype(type1, type2)


__all__ = ["normalize_scalar", "promote_dtype", "promote_tensors", "promote_types"]
