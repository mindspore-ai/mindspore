"""Linear algebra functions backed by MindSpore."""
# The public keyword matches the torch.linalg API.
# pylint: disable=redefined-builtin
from typing import Optional, Tuple, Union

from mindspore import Tensor, ops, mint
from mindspore.common import dtype as mstype
from ..ops._inner import call_ms_func
from ..configs import use_pyboost

__all__ = ['norm', 'vector_norm']


def norm(A: Tensor, ord: Optional[Union[int, float, str]] = None,
         dim: Optional[Union[int, Tuple[int, ...]]] = None, keepdim: bool = False, *,
         out: Optional[Tensor] = None, dtype: Optional[mstype.Type] = None) -> Tensor:
    """Compute a vector or matrix norm.

    Args:
        A: Input tensor.
        ord: Norm order; None selects the default Euclidean norm.
        dim: Vector dimension or pair of matrix dimensions.
        keepdim: Whether to retain reduced dimensions.
        out: Optional destination tensor, returned unchanged in identity.
        dtype: Optional computation and output dtype.

    Returns:
        The norm tensor, or the supplied out tensor.
    """
    native_linalg = getattr(mint, "linalg", None)
    function = getattr(native_linalg, "norm", ops.norm) if use_pyboost() else ops.norm
    result = call_ms_func(function, A, ord, dim, keepdim, dtype=dtype, out=out)
    return result if out is None else out


def vector_norm(x: Tensor, ord: Union[int, float] = 2,
                dim: Optional[Union[int, Tuple[int, ...]]] = None, keepdim: bool = False, *,
                out: Optional[Tensor] = None, dtype: Optional[mstype.Type] = None) -> Tensor:
    """Compute a vector norm over one or more dimensions.

    Args:
        x: Input tensor.
        ord: Vector norm order.
        dim: Dimensions to reduce; None reduces the flattened tensor.
        keepdim: Whether to retain reduced dimensions.
        out: Optional destination tensor, returned unchanged in identity.
        dtype: Optional computation and output dtype.

    Returns:
        The norm tensor, or the supplied out tensor.
    """
    native_linalg = getattr(mint, "linalg", None)
    function = getattr(native_linalg, "vector_norm", ops.vector_norm) if use_pyboost() else ops.vector_norm
    result = call_ms_func(function, x, ord, dim, keepdim, dtype=dtype, out=out)
    return result if out is None else out
