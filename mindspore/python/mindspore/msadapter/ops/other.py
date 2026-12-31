"""other op"""
import copy
import numbers
import msadapter
import numpy as np
import mindspore
from mindspore import ops, mint
from mindspore.common.initializer import initializer
from mindspore.common.type_promotion import can_cast
from mindspore.ops._primitive_cache import _get_cache_prim

from ..configs import use_pyboost, on_orange_pi, HAS_OP_PLUGIN, use_native_view, use_mint_pynative
from .reduction import any
from .comparison import eq
from ._inner import call_ms_func, _copy_out

# atleast_2d


# atleast_3d


# bincount
has_bincount = hasattr(mindspore.mint, 'bincount')
def bincount(input, weights=None, minlength=0):
    if use_pyboost() and has_bincount:
        return mindspore.mint.bincount(input, weights, minlength)
    return ops.bincount(input, weights, minlength)

# block_diag


# broadcast_tensors
def broadcast_tensors(*tensors):
    target_shape = broadcast_shapes(*[t.shape for t in tensors])

    broadcasted_tensors = [t.broadcast_to(target_shape) for t in tensors]

    return broadcasted_tensors

def manual_expand(tensor, shape):
    """Expand a tensor to ``shape`` with NumPy-style broadcast semantics."""
    assert len(shape) >= tensor.dim(), "Target shape must have equal or more dimensions than the tensor."

    for _ in range(len(shape) - tensor.dim()):
        tensor = tensor.unsqueeze(0)

    repeats = []
    for tensor_dim, target_dim in zip(tensor.shape, shape):
        if target_dim == -1:
            repeats.append(1)
        else:
            repeats.append(target_dim // tensor_dim if tensor_dim == 1 else 1)

    return tensor.tile(tuple(repeats))

# broadcast_to
has_broadcast_to = hasattr(mindspore.mint, 'broadcast_to')
def broadcast_to(input, shape):
    if on_orange_pi() and not use_pyboost():
        # return input.expand(mindspore.tensor(shape))
        return manual_expand(input, shape)
    if use_native_view() and has_broadcast_to:
        return mindspore.mint.broadcast_to(input, shape)
    return ops.broadcast_to(input, shape)

# broadcast_shapes
def broadcast_shapes(*shapes):
    """Compute the broadcast shape of the given shapes."""
    reversed_shapes = [list(reversed(shape)) for shape in shapes]

    max_dim = max(len(shape) for shape in reversed_shapes)

    result_shape = [1] * max_dim

    for i in range(max_dim):
        current_dim_size = 1
        for shape in reversed_shapes:
            if i < len(shape):
                if shape[i] == 1:
                    continue
                if current_dim_size == 1:
                    current_dim_size = shape[i]
                elif current_dim_size != shape[i]:
                    raise ValueError(f"Shapes {shapes} are not broadcastable.")
        result_shape[i] = current_dim_size

    return tuple(reversed(result_shape))


# bucketize
def bucketize(input, boundaries, *, out_int32=False, right=False, out=None):
    """Return the indices of the buckets to which each value belongs."""
    if hasattr(mint, 'bucketize') and (HAS_OP_PLUGIN or use_mint_pynative()):
        native_cpu = mindspore.get_context('device_target') == 'CPU' and not HAS_OP_PLUGIN
        result = mint.bucketize(input, boundaries, out_int32=out_int32 and not native_cpu, right=right)
        if out_int32 and native_cpu:
            result = result.astype(mindspore.int32)
        if out is not None:
            out.copy_(result)
            return out
        return result
    # Native SearchSorted in the target CPU package mis-sizes int32 output.
    result = searchsorted(boundaries, input, out_int32=False, right=right)
    if out_int32:
        result = result.astype(mindspore.int32)
    if out is not None:
        out.copy_(result)
        return out
    return result

# cartesian_prod
def cartesian_prod(*tensor):
    return ops.cartesian_prod(*tensor)

# dropout
def dropout(input, p, train):
    if not train or p == 0:
        return input
    if use_pyboost():
        return mint.nn.functional.dropout(input, p, train)
    return ops.dropout(input, p, train)

# cdist
has_cdist = hasattr(mindspore.mint, 'cdist')
def cdist(x1, x2, p=2.0, compute_mode='use_mm_for_euclid_dist_if_necessary'):
    if use_pyboost() and has_cdist:
        return mindspore.mint.cdist(x1, x2, p, compute_mode)
    return ops.cdist(x1, x2, float(p))

# clone
has_clone = hasattr(mindspore.mint, 'clone')
def clone(input):
    return msadapter._tensor._clone_with_dispatch(input, clone, _clone_input)  # pylint: disable=protected-access


def _clone_input(input):
    if use_pyboost() and has_clone:
        return mindspore.mint.clone(input)
    if input.requires_grad:
        return input.copy()
    return copy.deepcopy(input)

# combinations


# corrcoef


# cov


# cross

# cummax

# cummin

# cumprod
def cumprod(x, dim, dtype=None, out=None):
    if use_pyboost():
        return call_ms_func(mint.cumprod, x, dim, dtype=dtype, out=out)
    return call_ms_func(ops.cumprod, x, dim, dtype=dtype, out=out)

# cumsum
has_cumsum = hasattr(mindspore.mint, 'cumsum')
def cumsum(input, dim, dtype=None, out=None):
    if use_pyboost() and has_cumsum and not on_orange_pi(): # since cann8.0 community remove aclnn cumsum
        output = mindspore.mint.cumsum(input, dim, dtype)
    else:
        if input.dtype == mindspore.bool_:
            input = input.to(mindspore.int32)
        output = ops.cumsum(input, dim, dtype)
    if out is not None:
        return _copy_out(out, output)
    return output

# diag
has_diag = hasattr(mindspore.mint, 'diag')
def diag(input, diagonal=0):
    if use_pyboost() and has_diag:
        return mindspore.mint.diag(input, diagonal)
    return ops.diag(input)

# diag_embed


# diagflat


# diagonal

# diff
def _diff_requires_grad(tensor):
    """Return whether ``tensor`` tracks gradients."""
    if not isinstance(tensor, mindspore.Tensor):
        return False
    try:
        return bool(tensor.requires_grad)
    except AttributeError:
        return False


def _diff_is_zero_order(n):
    """Return whether the requested difference order is zero."""
    if isinstance(n, (bool, np.bool_)):
        return False
    try:
        return int(n) == 0
    except (TypeError, ValueError):
        return False


def _diff_out_copy(out, result, zero_order):
    """Validate and copy ``result`` into ``out`` with Torch semantics."""
    if zero_order:
        if out.dtype != result.dtype:
            raise RuntimeError(f"expected scalar_type {result.dtype} but found {out.dtype}")
    elif not can_cast(result.dtype, out.dtype):
        raise RuntimeError(
            f"result type {result.dtype} can't be cast to the desired output type {out.dtype}")

    if out.shape != result.shape:
        if _diff_requires_grad(out):
            raise RuntimeError("cannot resize variables that require grad")
        # Torch's out variants resize a mismatched output before copying.
        out.data = out.new_empty(result.shape)

    if zero_order and msadapter.is_grad_enabled() and _diff_requires_grad(out) \
            and getattr(out, "is_leaf", False):
        raise RuntimeError("a leaf Variable that requires grad is being used in an in-place operation.")

    copied = out.copy_(result)
    if copied is not None:
        # Wait for the in-place op's autograd metadata so ``out`` exposes it.
        _ = _diff_requires_grad(copied)
    return out


def _diff_impl(input, n=1, dim=-1, prepend=None, append=None, out=None):
    """Compute ``diff`` and handle the module-level ``out`` argument."""
    if not isinstance(input, mindspore.Tensor):
        raise TypeError(
            f"diff(): argument 'input' (position 1) must be Tensor, not {type(input).__name__}")
    if out is not None and not isinstance(out, mindspore.Tensor):
        raise TypeError(f"diff(): argument 'out' must be Tensor, not {type(out).__name__}")

    zero_order = _diff_is_zero_order(n) if out is not None else False
    if out is not None and not zero_order and msadapter.is_grad_enabled() \
            and (_diff_requires_grad(input) or _diff_requires_grad(prepend)
                 or _diff_requires_grad(append) or _diff_requires_grad(out)):
        # Validate arguments before reporting the autograd restriction and avoid
        # building a graph for an output that cannot be returned.
        with msadapter.no_grad():
            mint.diff(input, n=n, dim=dim, prepend=prepend, append=append)
        raise RuntimeError(
            "diff(): functions with out=... arguments don't support automatic differentiation, "
            "but one of the arguments requires grad.")

    result = mint.diff(input, n=n, dim=dim, prepend=prepend, append=append)
    if out is None:
        return result
    return _diff_out_copy(out, result, zero_order)


def diff(input, n=1, dim=-1, prepend=None, append=None, *, out=None):
    """Compute the n-th forward difference along ``dim``.

    Torch-compatible implementation of ``torch.diff``. ``__torch_function__``
    subclasses are dispatched by the MindSpore core bridge as the underlying
    core operations execute. The module-level API supports ``out`` like Torch,
    while ``Tensor.diff`` keeps Torch's method signature without ``out``.
    """
    return _diff_impl(input, n, dim, prepend, append, out=out)

# einsum



def einsum_label_to_index(label):
    """
    Args:
        label (str): The label representing a dimension in an Einstein sum.
            It should be a single character from the alphabet (upper or lower case) or '.'.

    Returns:
        NoneType: This function returns None.

    Raises:
        None.
    """
    if label == '.':
        return 52
    NUM_OF_LETTERS = ord('z') - ord('a') + 1
    return (ord(label) - ord('A')) if (label.isupper()) else (NUM_OF_LETTERS + (ord(label) - ord('a')))


def maybe_wrap_dim(dim: int, dim_post_expr: int, wrap_scalar: bool = True):
    r"""
    This function takes three parameters: dim, dim_post_expr, and wrap_scalar.

    Args:
        - dim (int): Represents the dimension to be wrapped.
        - dim_post_expr (int): Represents the value used to wrap the dimension.
        - wrap_scalar (bool, optional): Specifies whether a scalar value should be wrapped. Default is True.

    Returns:
        None: This function does not return a value directly.

    Raises:
        AssertionError: Raised if the value of dim_post_expr is less than or equal to 0 and wrap_scalar is False.
        AssertionError: Raised if the value of dim is less than the minimum or greater than the maximum allowed range.
        AssertionError: Raised if the value of dim is negative and cannot be wrapped due to invalid dim_post_expr.

    """
    if dim_post_expr <= 0:
        assert wrap_scalar
        dim_post_expr = 1
    min = -dim_post_expr
    max = dim_post_expr - 1
    assert not (dim < min or dim > max)
    if dim < 0:
        dim += dim_post_expr
    return dim


def dim_list_to_bitset(opt_dims, ndims):
    r"""
    Converts a list of optional dimensions to a bitset representation.

    Args:
        opt_dims (List[int]): The list of optional dimensions to be converted to a bitset representation.
        ndims (int): The total number of dimensions.

    Returns:
        List[bool]: A list representing the bitset, where True indicates the presence of the
        dimension and False indicates its absence.

    Raises:
        None
    """
    if opt_dims:
        seen = [False] * (max(opt_dims)+1)
        for dim in opt_dims:
            dim = maybe_wrap_dim(dim, ndims)
            seen[dim] = True
    else:
        seen = [True for _ in range(ndims)]
    return seen


def sumproduct_pair(left_, right_, sum_dims_, keep_dim_):
    """
    Calculate the sum-product pair of two arrays along specified dimensions.

    Args:
        left_ (array): The left input array.
        right_ (array): The right input array.
        sum_dims_ (list): A list of dimensions along which to calculate the sum-product pair.
        keep_dim_ (bool): A flag indicating whether to keep the dimensions in the result.

    Returns:
        None. The function performs the sum-product pair calculation and returns None.

    Raises:
        AssertionError: If the number of dimensions of the input arrays do not match,
                       or if non-broadcast dimensions do not match.
    """
    assert left_.ndim == right_.ndim, "number of dimensions must match"
    if len(sum_dims_) == 0:
        return ops.mul(left_, right_)

    dim = left_.ndim
    sum_dims = dim_list_to_bitset(sum_dims_, dim)

    lro, lo, ro = [], [], []
    lro_size, lo_size, ro_size, sum_size = 1, 1, 1, 1
    left = left_
    right = right_

    for i in range(dim):
        sl = left.shape[i] > 1
        sr = right.shape[i] > 1
        if sum_dims[i]:
            if sl and sr:
                assert left.shape[i] == right.shape[i], "non-broadcast dimensions must match"
                sum_size *= left.shape[i]
            elif sl:
                left = ops.sum(left, i, keepdim=True)
            elif sr:
                right = ops.sum(right, i, keepdim=True)
        elif sl and sr:
            assert left.shape[i] == right.shape[i], "non-broadcast dimensions must match"
            lro.append(i)
            lro_size *= left.shape[i]
        elif sl:
            lo.append(i)
            lo_size *= left.shape[i]
        else:
            ro.append(i)
            ro_size *= right.shape[i]

    out_size = []
    for d in lro:
        out_size.append(left.shape[d])
    for d in lo:
        out_size.append(left.shape[d])
    for d in sum_dims_:
        out_size.append(1)
    for d in ro:
        out_size.append(right.shape[d])

    lpermutation = lro.copy()
    lpermutation += lo
    lpermutation += sum_dims_
    lpermutation += ro

    rpermutation = lro.copy()
    rpermutation += sum_dims_
    rpermutation += ro
    rpermutation += lo

    opermutation = [-1]*(len(lro)+len(lo)+len(sum_dims_)+len(ro))
    i = 0
    for it in lro:
        opermutation[it] = i
        i += 1
    for it in lo:
        opermutation[it] = i
        i += 1
    for it in sum_dims_:
        opermutation[it] = i
        i += 1
    for it in ro:
        opermutation[it] = i
        i += 1

    left = ops.transpose(left, tuple(lpermutation)).reshape(
        lro_size, lo_size, sum_size)
    right = ops.transpose(right, tuple(rpermutation)).view(
        lro_size, sum_size, ro_size)

    result = ops.bmm(left, right)
    result = result.view(*out_size).transpose(*opermutation)

    if not keep_dim_:
        sizes = list(result.shape)
        for i in range(dim-1, 0, -1):
            if sum_dims[i]:
                sizes.pop(i)
        result = result.view(*sizes)

    return result

ELLIPSIS = 52

has_einsum = hasattr(mindspore.mint, 'einsum')
def einsum(equation, *operands):
    """
    Args:
        equation (str): A string representing the Einstein summation equation to be computed.
            The equation should follow the Einstein summation convention with subscripts in [a-zA-Z],
            commas separating operands, and '->' indicating the output structure.
            It must include at least one operand. An ellipsis '...' can be used to represent multiple dimensions.

    Returns:
        None: This function does not return a value.

    Raises:
        AssertionError: If the function is called without providing at least one operand.
        AssertionError: If an invalid subscript is given in the equation string.
        AssertionError: If the number of subscripts in the equation does not match the number of
            dimensions for an operand.
        AssertionError: If fewer operands are provided than specified in the equation.
        AssertionError: If more operands are provided than specified in the equation.
        RuntimeError: If operands do not broadcast with remapped shapes [original->remapped].
    """
    if use_pyboost() and has_einsum:
        return mindspore.mint.einsum(equation, *operands)
    assert operands, "einsum(): must provide at least one operand"
    if isinstance(operands[0], tuple):
        operands = operands[0]

    arrow_pos = equation.find("->")
    num_ops = len(operands)
    op_labels = [[] for _ in range(num_ops)]
    lhs = equation[0: arrow_pos]

    curr_op = 0
    found_ell = False
    ell_skip = 0
    for i, label in enumerate(lhs):
        if label == ' ':
            continue
        if label == '.':
            if ell_skip != 0:
                ell_skip -= 1
                continue
            assert not found_ell, f"einsum(): found {curr_op} for operand for which an ellipsis " \
                                  f"was already found"
            assert i + 2 < len(lhs) and lhs[i + 1] == '.', \
                f"einsum(): found {curr_op} for operand that is not part of any ellipsis"
            ell_skip = 2
            op_labels[curr_op].append(ELLIPSIS)
            found_ell = True
        elif label == ',':
            curr_op += 1
            assert curr_op < num_ops, "einsum(): fewer operands were provided than specified in the equation"
            found_ell = False
        else:
            assert str.isalpha(label), \
                f"einsum(): invalid subscript given at index {i} in the equation string, " \
                f"subscripts must be in [a-zA-Z]"
            op_labels[curr_op].append(einsum_label_to_index(label))

    assert curr_op == num_ops - 1, "einsum(): more operands were provided than specified in the equation"
    # Labels must be within [a-zA-Z].
    TOTAL_LABELS = 52
    label_count = [0] * TOTAL_LABELS
    # The maximum number of dimensions covered by any ellipsis, needed when
    # unsqueezing missing dimensions from operands to permute and broadcast
    ell_num_dim = 0

    # Compute label frequency and number of dimensions covered by ellipsis
    # We do this after parsing labels to make it more readable and simpler
    # to compute the number of dimensions covered by ellipsis.
    for i, operand in enumerate(operands):
        labels = op_labels[i]
        ndims = operand.ndim
        nlabels = len(labels)
        has_ellipsis = False

        for label in labels:
            if label == ELLIPSIS:
                nlabels -= 1
                has_ellipsis = True
                ell_num_dim = max(ell_num_dim, ndims - nlabels)
            else:
                label_count[label] += 1
        if has_ellipsis:
            assert nlabels <= ndims, f"einsum(): the number of subscripts in the equation ({nlabels}" \
                                     f") is more than the number of dimensions ({ndims}) for operand {i}"
        else:
            assert nlabels == ndims, f"einsum(): the number of subscripts in the equation ({nlabels}" \
                                     f") does not match the number of dimensions (" \
                                     f"{ndims}) for operand {i} and no ellipsis was given"

    # We want to align the dimensions of every input tensor to have
    # shape out_dims + sum_dims. For this, we create a mapping of label
    # to index into the permuted shape.
    label_perm_index = [-1] * TOTAL_LABELS
    # Current index in the permuted shape
    perm_index = 0
    # Start index of ellipsis dimensions in the permuted shape
    ell_index = 0
    found_ell = False

    if arrow_pos == -1:
    # Implicit output is ellipsis (...) + labels seen only once
        perm_index = ell_num_dim
        found_ell = True
        for label, _label_count in enumerate(label_count):
            if _label_count == 1:
                label_perm_index[label] = perm_index
                perm_index += 1
    else:
        rhs = equation[arrow_pos + 2:]
        ell_skip = 0
        for i, label in enumerate(rhs):
            if label == ' ':
                continue
            if label == '.':
                if ell_skip != 0:
                    ell_skip -= 1
                    continue
                assert not found_ell, "einsum(): found \'.\' for output but an ellipsis (...) " \
                                      "was already found"
                assert i + 2 < len(rhs) and rhs[i + 1] == '.', \
                    "einsum(): found \'.\' for output that is not part of any ellipsis (...)"
                ell_skip = 2
                ell_index = perm_index
                perm_index += ell_num_dim
                found_ell = True
            else:
                assert str.isalpha(label), f"einsum(): invalid subscript given at index {len(lhs) + 2 + i} " \
                                           f"in the equation string, subscripts must be in [a-zA-Z]"

                index = einsum_label_to_index(label)
                label_perm_index[index] = perm_index
                perm_index += 1

    out_size = perm_index
    if not found_ell:
        ell_index = perm_index
        perm_index += ell_num_dim

    for label in range(TOTAL_LABELS):
        if label_count[label] > 0 and label_perm_index[label] == -1:
            label_perm_index[label] = perm_index
            perm_index += 1

    # Here we unsqueeze missing dimensions to make all operands have the same
    # number of dimensions. We take diagonals for repeated labels within the
    # same operand. Finally we permute the operands to align dimensions as
    # per the perm_out_index we computed above.
    permuted_operands = []
    for i, operand in enumerate(operands):
        perm_shape = [-1] * perm_index
        label_dim = [-1] * TOTAL_LABELS
        operand = operands[i]
        labels = op_labels[i]
        original_sizes = operand.shape

        j = 0
        for label in labels:
            if label == ELLIPSIS:
                # Add missing dimensions covered by the ellipsis
                num_missing_dim = ell_num_dim - \
                    (len(original_sizes) - len(labels) + 1)
                for k in range(num_missing_dim):
                    operand = ops.unsqueeze(operand, j)
                for k in range(ell_num_dim):
                    perm_shape[ell_index + k] = j
                    j += 1
            elif label_dim[label] != -1:
                dim = label_dim[label]
                operand = ops.diagonal(operand, offset=0, dim1=dim, dim2=j)
                operand = ops.moveaxis(operand, -1, dim)
            else:
                label_dim[label] = j
                perm_shape[label_perm_index[label]] = j
                j += 1

        # Add dimensions for missing labels
        for idx, index in enumerate(perm_shape):
            if index == -1:
                operand = ops.unsqueeze(operand, -1)
                perm_shape[idx] = j
                j += 1

        operand = ops.transpose(operand, tuple(perm_shape))
        permuted_operands.append(operand)

    # Check if operands broadcast and keep track of last operand with
    # dimension size != 1 for optimizing reductions
    dim_last_op = [0] * perm_index
    has_zero_size_dim = False
    for dim in range(perm_index):
        broadcast_size = permuted_operands[0].shape[dim]
        for i in range(1, len(operands)):
            dim_size = permuted_operands[i].shape[dim]
            if broadcast_size != dim_size and broadcast_size != 1 and dim_size != 1:
                raise RuntimeError("einsum(): operands do not broadcast with remapped shapes [original->remapped]")
            if dim_size != 1:
                broadcast_size = dim_size
                dim_last_op[dim] = i
        has_zero_size_dim = has_zero_size_dim or (broadcast_size == 0)

    # Compute result
    result = permuted_operands[0]
    if has_zero_size_dim:
        out_shape = [-1] * out_size
        for i in range(out_size):
            out_shape[i] = permuted_operands[dim_last_op[i]].shape[i]
        return ops.zeros(out_shape)

    # Sum out or squeeze dimensions that are size 1 for all later operands
    dim = out_size
    for i in range(dim, perm_index):
        if dim_last_op[i] == 0:
            if result.shape[dim] == 1:
                result = ops.squeeze(result, dim)
                dim -= 1
            else:
                result = ops.sum(result, dim)
                dim -= 1
        dim += 1

    for i in range(1, num_ops):
        operand = permuted_operands[i]
        sum_dims = []

        # Sum out or squeeze dimensions that are size 1 for all later operands
        dim = out_size
        for j in range(dim, perm_index):
            if dim_last_op[j] < i:
                operand = ops.squeeze(operand, dim)
                dim -= 1
            elif dim_last_op[j] == i:
                if result.shape[dim] == 1:
                    operand = ops.sum(operand, dim)
                    result = ops.squeeze(result, dim)
                    dim -= 1
                else:
                    sum_dims.append(dim)
            dim += 1
        if len(sum_dims) == 0:
            result = result.mul(operand)
        elif len(sum_dims) == len(result.shape):
            result = result.flatten().dot(operand.flatten())
        else:
            result = sumproduct_pair(
                result, operand, sum_dims, False)
    return result


# flatten
has_flatten = hasattr(mindspore.mint, 'flatten')
def flatten(input, start_dim=0, end_dim=-1):
    if use_native_view() and has_flatten:
        return mindspore.mint.flatten(input, start_dim, end_dim)
    if end_dim < 0:
        end_dim = input.ndim + end_dim
    new_shape = input.shape[:start_dim] + (-1,) + input.shape[end_dim + 1:]
    return ops.reshape(input, new_shape)

# flip
has_flip = hasattr(mindspore.mint, 'flip')
def flip(input, dims):
    if use_pyboost() and has_flip:
        return mindspore.mint.flip(input, dims)
    return ops.flip(input, dims)

# fliplr


# flipud


# kron


# rot90


# gcd


# histc
has_histc = hasattr(mindspore.mint, 'histc')
def histc(input, bins, min, max, *, out=None):
    if use_pyboost() and has_histc:
        return call_ms_func(mindspore.mint.histc, input, bins=bins, min=min, max=max, out=out)
    return call_ms_func(ops.histc, input, bins=bins, min=min, max=max, out=out)


# histogram


# histogramdd


# meshgrid
has_meshgrid = hasattr(mindspore.mint, 'meshgrid')
def meshgrid(*tensors, indexing=None):
    if use_native_view() and has_meshgrid:
        return mindspore.mint.meshgrid(*tensors, indexing=indexing)
    if isinstance(tensors[0], (list, tuple)):
        tensors = tensors[0]
    if len(tensors) == 1:
        return tensors
    if indexing is None:
        indexing = 'ij'
    return ops.meshgrid(*tensors, indexing=indexing)

# lcm


# logcumsumexp

# ravel


# renorm


# repeat_interleave
has_repeat_interleave = hasattr(mindspore.mint, 'repeat_interleave')


def _repeat_interleave_validate(input_tensor, repeats, dim, output_size):
    if not isinstance(input_tensor, mindspore.Tensor):
        raise TypeError(
            f"repeat_interleave(): argument 'input' must be Tensor, not {type(input_tensor).__name__}")
    ndim = input_tensor.ndim
    if dim is not None:
        if isinstance(dim, bool) or not isinstance(dim, numbers.Integral):
            raise TypeError(f"repeat_interleave(): argument 'dim' must be int or None, not {type(dim).__name__}")
        dim = int(dim)
        if ndim == 0:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [-1, 0], but got {dim + 1})")
        if dim < -ndim or dim >= ndim:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], but got {dim})")
        if dim < 0:
            dim += ndim
    count = input_tensor.numel() if dim is None else int(input_tensor.shape[dim])
    if isinstance(repeats, mindspore.Tensor):
        if repeats.dtype == mindspore.bool_:
            raise NotImplementedError("\"repeat_interleave_cpu\" not implemented for 'Bool'")
        if repeats.is_floating_point() or repeats.is_complex():
            raise TypeError(
                f"repeat_interleave(): argument 'repeats' must be int or integer Tensor, "
                f"not {repeats.dtype}")
        if repeats.ndim == 0:
            repeat_scalar = int(repeats.item())
            if repeat_scalar < 0:
                raise RuntimeError("repeats can not be negative")
            expected_size = count * repeat_scalar
        elif repeats.ndim == 1:
            repeat_values = [int(value) for value in repeats.reshape(-1).tolist()]
            if min(repeat_values, default=0) < 0:
                raise RuntimeError("repeats can not be negative")
            if len(repeat_values) != count:
                dim_label = 0 if dim is None else dim
                raise RuntimeError(
                    "repeats must have the same size as input along dim, but got "
                    f"repeats.size(0) = {len(repeat_values)} and input.size({dim_label}) = {count}")
            expected_size = sum(repeat_values)
        else:
            raise RuntimeError("repeats must be a 0-D or 1-D tensor")
    elif isinstance(repeats, numbers.Integral):
        repeat_scalar = int(repeats)
        if repeat_scalar < 0:
            raise RuntimeError("Repeats must be non-negative")
        expected_size = count * repeat_scalar
    else:
        raise TypeError(
            f"repeat_interleave(): argument 'repeats' must be int or Tensor, not {type(repeats).__name__}")
    if output_size is not None:
        if isinstance(output_size, bool) or not isinstance(output_size, numbers.Integral):
            raise TypeError(
                f"repeat_interleave(): argument 'output_size' must be int, not {type(output_size).__name__}")
        if int(output_size) != expected_size:
            raise RuntimeError(
                f"repeat_interleave: Invalid output_size, expected {expected_size} but got {output_size}")
    return dim, int(output_size) if output_size is not None else None


def _repeat_interleave_fallback(input_tensor, repeats, dim, output_size):
    del output_size
    if dim is None:
        input_tensor = input_tensor.reshape(-1)
        dim = 0
    dim_size = int(input_tensor.shape[dim])
    if isinstance(repeats, mindspore.Tensor):
        if repeats.ndim == 0:
            repeat_values = [int(repeats.item())] * dim_size
        else:
            repeat_values = [int(value) for value in repeats.reshape(-1).tolist()]
    else:
        repeat_values = [int(repeats)] * dim_size
    indices = []
    for index, repeat in enumerate(repeat_values):
        indices.extend([index] * repeat)
    index_tensor = mindspore.Tensor(indices, dtype=mindspore.int64)
    if hasattr(mindspore.mint, 'index_select'):
        return mindspore.mint.index_select(input_tensor, dim, index_tensor)
    return ops.index_select(input_tensor, dim, index_tensor)


def repeat_interleave(input, repeats, dim=None, *, output_size=None):
    """Repeat elements of a tensor, matching PyTorch's positional/keyword API."""
    dim, checked_output_size = _repeat_interleave_validate(input, repeats, dim, output_size)
    if has_repeat_interleave:
        if checked_output_size is None:
            return mindspore.mint.repeat_interleave(input, repeats, dim=dim)
        return mindspore.mint.repeat_interleave(input, repeats, dim=dim, output_size=checked_output_size)
    return _repeat_interleave_fallback(input, repeats, dim, checked_output_size)

# roll
DEVICE_TARGET = mindspore.get_context('device_target')
has_roll = hasattr(mindspore.mint, 'roll')
def roll(input, shifts, dims=None):
    """Roll the elements of a tensor along the given dimensions."""
    if mindspore.get_context('device_target') == 'CPU' and not HAS_OP_PLUGIN:
        original_shape = input.shape
        if dims is None:
            input = ops.reshape(input, (-1,))
            dims = (0,)
        elif isinstance(dims, int):
            dims = (dims,)
        if isinstance(shifts, int):
            shifts = (shifts,)
        if len(shifts) != len(dims):
            raise RuntimeError('shifts and dimensions must align')
        for shift, dim in zip(shifts, dims):
            if dim < -input.ndim or dim >= input.ndim:
                raise IndexError('Dimension out of range')
            dim = dim % input.ndim
            length = input.shape[dim]
            if length == 0:
                continue
            indices = mindspore.Tensor([(i - shift) % length for i in range(length)], mindspore.int64)
            input = ops.gather(input, indices, dim)
        return ops.reshape(input, original_shape)
    if (use_pyboost() or use_mint_pynative()) and has_roll:
        return mindspore.mint.roll(input, shifts, dims)
    return ops.roll(input, shifts, dims)

# searchsorted
has_searchsorted = hasattr(mindspore.mint, 'searchsorted')
def searchsorted(sorted_sequence, values, *, out_int32=False, right=False, side=None, out=None, sorter=None):
    if use_pyboost() and has_searchsorted:
        return call_ms_func(mindspore.mint.searchsorted, sorted_sequence, values,
                            out_int32=out_int32, right=right, side=side, out=out, sorter=sorter)
    return call_ms_func(ops.searchsorted, sorted_sequence, values, out_int32=out_int32, right=right, out=out)

# tensordot

# trace

# tril
has_tril = hasattr(mindspore.mint, 'tril')
def tril(input, diagonal=0, *, out=None):
    if use_pyboost() and has_tril:
        return call_ms_func(mindspore.mint.tril, input, diagonal, out=out)
    return call_ms_func(ops.tril, input, diagonal, out=out)

# tril_indices

# triu
has_triu = hasattr(mindspore.mint, 'triu')
def triu(input, diagonal=0, *, out=None):
    if use_pyboost() and has_triu:
        return call_ms_func(mindspore.mint.triu, input, diagonal, out=out)
    return call_ms_func(ops.triu, input, diagonal, out=out)

# triu_indices

# unflatten
def unflatten(input, dim, sizes):
    return ops.auto_generate.unflatten(input, dim, sizes)

# vander


def is_complex(input):
    '''
    Return a boolean tensor indicating which elements are complex.

    Args:
        input (Tensor): The input tensor.

    Returns:
        Bool

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    '''
    if not isinstance(input, (msadapter.Tensor)):
        raise TypeError("The input must be Tensor!")
    return input.dtype in mindspore.common.dtype.complex_type

# view_as_real
def view_as_real(input):
    if input.dtype == msadapter.complex64:
        out_dtype = msadapter.float32
    else:
        out_dtype = msadapter.float64
    out = msadapter.empty(input.shape + (2,), dtype=out_dtype)
    out.set_device_address(input._data_ptr(), out.shape, out.dtype)  # pylint: disable=protected-access
    return out


# view_as_complex
def view_as_complex(tensor: msadapter.Tensor) -> msadapter.Tensor:
    """
    Mimics msadapter.view_as_complex for msadapter.

    Args:
        tensor (msadapter.Tensor): A float tensor with shape (..., 2)

    Returns:
        msadapter.Tensor: A complex tensor with shape (...)
    """
    if tensor.shape[-1] != 2:
        raise ValueError("The last dimension must be 2 to form complex numbers")

    if tensor.dtype not in [msadapter.float32, msadapter.float64]:
        raise TypeError("Only float32 or float64 tensors can be viewed as complex")

    real = tensor[..., 0]
    imag = tensor[..., 1]
    return msadapter.complex(real, imag)

# resolve_conj


# resolve_neg

def masked_fill(input, mask, value):
    masked_fill_ = _get_cache_prim(ops.MaskedFill)()
    return masked_fill_(input, mask, mindspore.tensor(value, dtype=input.dtype))

class _Finfo:
    def __init__(self, bits, min, max, eps, tiny, smallest_normal, resolution, dtype):
        self.bits = bits
        self.min = min
        self.max = max
        self.eps = eps
        self.tiny = tiny
        self.smallest_normal = smallest_normal
        self.resolution = resolution
        self.dtype = dtype

finfo_dtype = {
    mindspore.bfloat16: _Finfo(bits=16, resolution=0.01, min=-3.38953e+38, max=3.38953e+38,
                               eps=0.0078125, smallest_normal=1.17549e-38,
                               tiny=1.17549e-38, dtype="bfloat16"),
    mindspore.float16: np.finfo(np.float16),
    mindspore.float32: np.finfo(np.float32),
    mindspore.float64: np.finfo(np.float64),
}

def finfo(dtype):
    return finfo_dtype[dtype]

def iinfo(dtype):
    return np.iinfo(msadapter._utils.dtype_to_nptype(dtype))  # pylint: disable=protected-access

def contains(self, key):
    r"""
    Args:
        self (object): The object instance on which the method is called.
        key (object): The key to be checked for containment in the object.

    Returns:
        None: This function returns None, indicating whether the key is contained in the object.

    Raises:
        None
    """
    eq_res = eq(self, key)
    res = any(eq_res)
    return bool(res)

def initialize(self, init_method):
    r"""
    Initializes the object with the given initialization method.

    Args:
        self (object): The instance of the class.
        init_method (str): The method used for initialization.
            This parameter determines how the data is initialized.
            Valid values for `init_method` are:
                - "random": Initializes the data with random values.
                - "zeros": Initializes the data with zeros.
                - "ones": Initializes the data with ones.
            Default value is "random".

    Returns:
        None. This function does not return any value.

    Raises:
        None.

    Note:
        This function sets the data of the object using the specified `init_method` and the
        object's shape and data type.
    """
    with msadapter.no_grad():
        value = initializer(init_method, self.shape, self.dtype)
        if value.has_init:
            value = value.init_data()
        self.copy_(value)

_stop_gradient = ops.StopGradient()
def stop_gradient(input):
    return _stop_gradient(input)


def _get_unfold_indices(input_shape, dimension, size, step):
    if dimension < 0:
        dimension += len(input_shape)
    indices = []
    for i in range(0, input_shape[dimension] - size + 1, step):
        indices.append(list(range(i, i + size)))

    return indices, dimension

# Save the original method before msadapter._tensor registers its wrapper.
_mindspore_tensor_unfold = getattr(mindspore.Tensor, 'unfold', None)
_has_tensor_unfold_overload = hasattr(ops.auto_generate, 'tensor_unfold')

def unfold(input, dimension, size, step):
    """Extract sliding local blocks from a batched tensor along ``dimension``."""
    if (_has_tensor_unfold_overload and _mindspore_tensor_unfold is not None
            and HAS_OP_PLUGIN
            and mindspore.get_context('device_target') == 'CPU'
            and mindspore.get_context('mode') == mindspore.PYNATIVE_MODE):
        return _mindspore_tensor_unfold(  # pylint: disable=not-callable
            input, dimension=dimension, size=size, step=step)
    _indices, _dimension = _get_unfold_indices(input.shape, dimension, size, step)
    indices = mindspore.Tensor(_indices).astype(mindspore.int32)
    output = ops.gather(input, indices, axis=_dimension)
    output = ops.moveaxis(output, _dimension + 1, -1)

    return output


__all__ = ['bincount', 'broadcast_shapes', 'broadcast_tensors', 'broadcast_to', 'bucketize',
           'cdist', 'clone', 'contains', 'cumsum',
           'diag', 'diff', 'dim_list_to_bitset', 'einsum', 'einsum_label_to_index', 'flatten', 'flip', 'initialize',
           'manual_expand', 'masked_fill', 'maybe_wrap_dim', 'meshgrid', 'repeat_interleave', 'roll', 'searchsorted',
           'stop_gradient', 'sumproduct_pair', 'tril', 'triu', 'unflatten', 'unfold', "histc", 'finfo', 'iinfo',
           'view_as_real', 'cartesian_prod', 'dropout', 'cumprod']
