# Copyright 2020-2026 Huawei Technologies Co., Ltd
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
"""Native COO/CSR factories returning the ordinary MindSpore Tensor type."""
from enum import Enum
import numpy as np
from mindspore.common import dtype as mstype
# Tensor imports these factories only inside methods after its class is initialized.
from mindspore.common.tensor import Tensor  # pylint: disable=cyclic-import
from mindspore.ops import auto_generate as gen
from mindspore import context
from mindspore._c_expression import _sparse_tensor_metadata


class TensorLayout(Enum):
    """Logical Tensor layout, independent of device storage formats."""
    strided = 0
    sparse_coo = 1
    sparse_csr = 2

    def __repr__(self):
        return "mindspore." + self.name


strided = TensorLayout.strided
sparse_coo = TensorLayout.sparse_coo
sparse_csr = TensorLayout.sparse_csr


def _check_mode():
    if context.get_context("mode") != context.PYNATIVE_MODE:
        raise RuntimeError("Unified sparse Tensors currently require PyNative mode.")


def _component(value, dtype=None, device=None):
    if not isinstance(value, Tensor):
        return Tensor(value, dtype=dtype, device=device or "CPU")
    if value.is_sparse or value.is_sparse_csr:
        raise TypeError("Sparse components must be strided Tensors.")
    if dtype is not None and value.dtype != dtype:
        value = value.to(dtype)
    if device is not None:
        value = value.to(device=device)
    return value


def sparse_coo_tensor(indices, values, size=None, *, dtype=None, device=None,
                      is_coalesced=None, check_invariants=False):
    r"""
    Create a COO tensor with optional dense trailing dimensions.

    The result has type :class:`mindspore.Tensor` and layout ``mindspore.sparse_coo``.
    For each stored entry ``k``, ``indices[:, k]`` selects a sparse coordinate and
    ``values[k]`` supplies its scalar or dense block. Duplicate coordinates sum
    logically; :meth:`Tensor.coalesce` sorts and merges their stored entries.

    .. note::
        Only CPU PyNative execution is supported. Sparse computation requires a
        compatible ``mindspore_op_plugin`` exposing sparse bridge V1. The factory
        shares compatible input storage; dtype/device conversion can create copies.
        ``values()`` is differentiable, while ``_values()`` is detached. Both share
        storage. Differentiable inplace updates through component views, higher-order
        gradients, JIT, and implicit densification are not supported. Non-scalar sparse
        outputs require an explicit gradient sensitivity; reducing to a scalar loss
        is also supported. Differentiable ``copy_`` cannot change the logical shape.

    .. versionadded:: 3.0

    Args:
        indices (Union[Tensor, list, numpy.ndarray]): Coordinates with shape
            :math:`(sparse\_dim, nnz)`, converted to int64.
        values (Union[Tensor, list, numpy.ndarray]): Stored scalars or blocks with
            shape :math:`(nnz, *dense\_shape)`. Its dtype is preserved unless
            `dtype` is specified. Floating-point values support first-order gradients.
        size (Union[tuple[int], list[int], None], optional): Logical shape, equal to
            ``sparse_shape + dense_shape``. If ``None``, sparse sizes are inferred
            from the largest coordinate in each row. Default: ``None``.

    Keyword Args:
        dtype (Union[mindspore.dtype, None], optional): Values dtype. Default: ``None``.
        device (Union[str, None], optional): Component device. Only CPU is supported.
            Tensor inputs retain their device when ``None``. Default: ``None``.
        is_coalesced (Union[bool, None], optional): Declare sorted, unique coordinates.
            If ``None``, only tensors with fewer than two entries are marked coalesced.
            Default: ``None``.
        check_invariants (bool, optional): Check coordinate bounds and, when declared,
            sorted uniqueness. Metadata is always checked. With ``False``, callers
            must supply valid coordinates. Default: ``False``.

    Returns:
        Tensor, with logical shape `size`, the values dtype, and COO layout.

    Raises:
        TypeError: If components use sparse storage or flags have an invalid type.
        ValueError: If component ranks, sizes, or devices are inconsistent.
        RuntimeError: If the execution mode or backend is unsupported, or checked
            coordinate invariants fail.

    Supported Platforms:
        ``CPU``

    Examples:
        >>> import mindspore as ms
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("CPU")
        >>> x = ms.sparse_coo_tensor([[0, 1]], [[1., 2.], [3., 4.]], (3, 2))
        >>> print(x.shape, x._nnz(), x.dense_dim())
        (3, 2) 2 1
    """
    _check_mode()
    indices = _component(indices, mstype.int64, device)
    values = _component(values, dtype, device)
    if indices.ndim != 2 or values.ndim < 1:
        raise ValueError("COO requires rank-2 indices and values with at least one dimension.")
    if size is None:
        coordinates = indices.asnumpy()
        sparse_shape = tuple(int(row.max()) + 1 if row.size else 0 for row in coordinates)
        size = sparse_shape + tuple(values.shape[1:])
    coalesced = values.shape[0] < 2 if is_coalesced is None else is_coalesced
    if not isinstance(coalesced, bool) or not isinstance(check_invariants, bool):
        raise TypeError("is_coalesced and check_invariants must be bool.")
    result = gen.sparse_tensor_make_coo(indices, values, tuple(size), coalesced, check_invariants)
    # Resolve this constructor's result to publish shared component-version state.
    # This does not wait for unrelated work or the global backward queue.
    _sparse_tensor_metadata(result)
    return result


def sparse_csr_tensor(crow_indices, col_indices, values, size=None, *, dtype=None,
                      device=None, check_invariants=False):
    r"""
    Create a two-dimensional scalar-valued CSR tensor.

    Row ``r`` uses entries in ``[crow_indices[r], crow_indices[r + 1])``.
    For each entry ``k``, ``col_indices[k]`` selects its column and ``values[k]``
    gives its value. The result is an ordinary :class:`mindspore.Tensor` with
    ``layout == mindspore.sparse_csr`` and ``is_sparse_csr == True``;
    ``is_sparse`` is ``False`` because that property denotes COO only.

    .. note::
        Only CPU PyNative execution is supported. Sparse computation requires
        sparse bridge V1 in ``mindspore_op_plugin``. Batched CSR and dense value
        blocks are not supported. Compatible components share storage. Row and
        column indices are nondifferentiable; floating-point values support
        first-order gradients. Differentiable component inplace updates and
        higher-order gradients are not supported. Non-scalar sparse outputs require
        an explicit gradient sensitivity or reduction to a scalar loss. Differentiable
        ``copy_`` cannot change the logical shape.

    .. versionadded:: 3.0

    Args:
        crow_indices (Union[Tensor, list, numpy.ndarray]): Row pointers of shape
            :math:`(rows + 1,)`, with dtype int32 or int64.
        col_indices (Union[Tensor, list, numpy.ndarray]): Column indices of shape
            :math:`(nnz,)`, with the same dtype as `crow_indices`.
        values (Union[Tensor, list, numpy.ndarray]): Values of shape :math:`(nnz,)`.
        size (Union[tuple[int], list[int], None], optional): Logical ``(rows, columns)``.
            If ``None``, infer rows from the row-pointer length and columns from
            the largest column index. Default: ``None``.

    Keyword Args:
        dtype (Union[mindspore.dtype, None], optional): Values dtype. Default: ``None``.
        device (Union[str, None], optional): Component device. Only CPU is supported.
            Tensor inputs retain their device when ``None``. Default: ``None``.
        check_invariants (bool, optional): Check row-pointer endpoints and ordering,
            and column bounds/order. Metadata is always checked. With ``False``,
            callers must supply valid indices. Default: ``False``.

    Returns:
        Tensor, with logical shape `size`, the values dtype, and CSR layout.

    Raises:
        TypeError: If a component uses sparse storage.
        ValueError: If component shapes, index dtypes, or devices are inconsistent.
        RuntimeError: If the execution mode or backend is unsupported, or checked
            index invariants fail.

    Supported Platforms:
        ``CPU``

    Examples:
        >>> import mindspore as ms
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("CPU")
        >>> x = ms.sparse_csr_tensor([0, 1, 2], [1, 0], [2., 3.], (2, 2))
        >>> print(x.shape, x.is_sparse_csr, x.is_sparse)
        (2, 2) True False
    """
    _check_mode()
    crow = _component(crow_indices, device=device)
    col = _component(col_indices, device=device)
    values = _component(values, dtype, device)
    if size is None:
        columns = col.asnumpy()
        size = (crow.shape[0] - 1, int(columns.max()) + 1 if columns.size else 0)
    result = gen.sparse_tensor_make_csr(crow, col, values, tuple(size), check_invariants)
    _sparse_tensor_metadata(result)
    return result


class _SparseSize(int):
    """Keep MindSpore's numeric size property while allowing sparse.size(dim)."""
    def __new__(cls, shape):
        result = super().__new__(cls, int(np.prod(shape, dtype=np.int64)))
        result.shape = tuple(shape)
        return result

    def __call__(self, dim=None):
        return self.shape if dim is None else self.shape[dim]
