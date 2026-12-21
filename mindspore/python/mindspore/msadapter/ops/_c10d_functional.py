"""Functional collective operations exposed through the ``torch.ops`` proxy."""

from collections.abc import Sequence
from typing import Optional

import msadapter
import msadapter.distributed.distributed_c10d as c10d
from msadapter.distributed.c10d.process_group import register_work, wait_tensor as _wait_tensor


def _validate_tensor(tensor, argument_name: str) -> None:
    """Validate a tensor argument before allocating outputs or launching work."""
    if not isinstance(tensor, msadapter.Tensor):
        raise TypeError(f"{argument_name} must be a Tensor, but got {type(tensor).__name__}")


def _validate_tensor_list(tensors, argument_name: str) -> list:
    """Return a validated tensor sequence as a list."""
    if not isinstance(tensors, (list, tuple)):
        raise TypeError(f"{argument_name} must be a list or tuple of Tensors")
    for index, tensor in enumerate(tensors):
        _validate_tensor(tensor, f"{argument_name}[{index}]")
    return list(tensors)


def _resolve_group(group_name: str, group_size: Optional[int] = None):
    """Resolve a registered group and verify any schema-provided group size."""
    if not isinstance(group_name, str):
        raise TypeError(f"group_name must be str, but got {type(group_name).__name__}")
    resolve_process_group = getattr(c10d, "_resolve_process_group", None)
    if resolve_process_group is not None:
        try:
            group = resolve_process_group(group_name)
        except RuntimeError:
            group = None
    else:
        group = None
    if group is None:
        group = next(
            (
                candidate
                for candidate, name in c10d._world.pg_names.items()  # pylint: disable=protected-access
                if name == group_name
            ),
            None,
        )
        if group is None:
            raise RuntimeError(
                f"Could not resolve the process group registered under the name {group_name}"
            )
    actual_size = group.size()
    if isinstance(actual_size, bool) or not isinstance(actual_size, int) or actual_size <= 0:
        raise ValueError(f"process group {group_name} must have a positive integer size")
    if group_size is not None:
        if isinstance(group_size, bool) or not isinstance(group_size, int):
            raise TypeError("group_size must be an integer")
        if group_size <= 0:
            raise ValueError("group_size must be greater than zero")
        if group_size != actual_size:
            raise ValueError(
                f"group_size {group_size} does not match process group size {actual_size}"
            )
    return group, actual_size


def _register_output_work(output, work):
    """Associate asynchronous work with the output storage for wait_tensor."""
    if work is not None:
        register_work(output, work)
    return output


def _normalize_reduce_op(reduce_op: str) -> str:
    """Normalize the public spelling of supported reduction operations."""
    if not isinstance(reduce_op, str):
        raise TypeError(f"reduce_op must be str, but got {type(reduce_op).__name__}")
    normalized = reduce_op.lower()
    if normalized == "product":
        normalized = "prod"
    if normalized not in ("sum", "avg", "prod", "min", "max"):
        raise ValueError(f"Unsupported reduction operation: {reduce_op}")
    return normalized


def _output_tensor(input_tensor, shape):
    """Allocate an output matching the input tensor's dtype and device."""
    return msadapter.empty(shape, dtype=input_tensor.dtype, device=input_tensor.device)


def broadcast(input_tensor, src: int, group_name: str):
    """Return a broadcast result without mutating the input tensor."""
    _validate_tensor(input_tensor, "input")
    if isinstance(src, bool) or not isinstance(src, int):
        raise TypeError("src must be an integer")
    group, _ = _resolve_group(group_name)
    output = input_tensor.clone()
    work = c10d.broadcast(output, src=src, group=group, async_op=True)
    return _register_output_work(output, work)


def all_reduce(input_tensor, reduce_op: str, group_name: str):
    """Return an asynchronous reduction result without mutating the input."""
    _validate_tensor(input_tensor, "input")
    group, _ = _resolve_group(group_name)
    normalized_op = _normalize_reduce_op(reduce_op)
    output = input_tensor.clone()
    work = c10d.all_reduce(output, op=normalized_op, group=group, async_op=True)
    return _register_output_work(output, work)


def all_reduce_coalesced(inputs, reduce_op: str, group_name: str):
    """Run reductions for a sequence of tensors in input order."""
    tensors = _validate_tensor_list(inputs, "inputs")
    group, _ = _resolve_group(group_name)
    normalized_op = _normalize_reduce_op(reduce_op)
    outputs = []
    for tensor in tensors:
        output = tensor.clone()
        work = c10d.all_reduce(output, op=normalized_op, group=group, async_op=True)
        outputs.append(_register_output_work(output, work))
    return outputs


def all_gather_into_tensor(input_tensor, group_size: int, group_name: str):
    """Gather equal-shaped inputs into a tensor concatenated along dimension zero."""
    _validate_tensor(input_tensor, "input")
    group, actual_size = _resolve_group(group_name, group_size)
    if input_tensor.ndim == 0:
        output_shape = (actual_size,)
    else:
        output_shape = (input_tensor.shape[0] * actual_size, *input_tensor.shape[1:])
    output = _output_tensor(input_tensor, output_shape)
    work = c10d.all_gather_into_tensor(
        output, input_tensor, group=group, async_op=True
    )
    return _register_output_work(output, work)


def all_gather_into_tensor_coalesced(inputs, group_size: int, group_name: str):
    """Gather each tensor in a sequence, preserving order and tensor metadata."""
    tensors = _validate_tensor_list(inputs, "inputs")
    group, actual_size = _resolve_group(group_name, group_size)
    outputs = []
    for tensor in tensors:
        if tensor.ndim == 0:
            output_shape = (actual_size,)
        else:
            output_shape = (tensor.shape[0] * actual_size, *tensor.shape[1:])
        output = _output_tensor(tensor, output_shape)
        work = c10d.all_gather_into_tensor(
            output, tensor, group=group, async_op=True
        )
        outputs.append(_register_output_work(output, work))
    return outputs


def reduce_scatter_tensor(input_tensor, reduce_op: str, group_size: int, group_name: str):
    """Reduce and scatter a dimension-zero concatenated input tensor."""
    _validate_tensor(input_tensor, "input")
    group, actual_size = _resolve_group(group_name, group_size)
    if input_tensor.ndim == 0:
        raise ValueError("reduce_scatter_tensor expects an input with at least one dimension")
    if input_tensor.shape[0] % actual_size:
        raise ValueError(
            f"input dimension zero ({input_tensor.shape[0]}) must be divisible by "
            f"group size ({actual_size})"
        )
    output_shape = (input_tensor.shape[0] // actual_size, *input_tensor.shape[1:])
    output = _output_tensor(input_tensor, output_shape)
    normalized_op = _normalize_reduce_op(reduce_op)
    work = c10d.reduce_scatter_tensor(
        output, input_tensor, op=normalized_op, group=group, async_op=True
    )
    return _register_output_work(output, work)


def reduce_scatter_tensor_coalesced(inputs, reduce_op: str, group_size: int, group_name: str):
    """Reduce and scatter each concatenated tensor, preserving input order."""
    tensors = _validate_tensor_list(inputs, "inputs")
    group, actual_size = _resolve_group(group_name, group_size)
    normalized_op = _normalize_reduce_op(reduce_op)
    outputs = []
    for tensor in tensors:
        _validate_tensor(tensor, "input")
        if tensor.ndim == 0:
            raise ValueError("reduce_scatter_tensor expects an input with at least one dimension")
        if tensor.shape[0] % actual_size:
            raise ValueError(
                f"input dimension zero ({tensor.shape[0]}) must be divisible by "
                f"group size ({actual_size})"
            )
        output_shape = (tensor.shape[0] // actual_size, *tensor.shape[1:])
        output = _output_tensor(tensor, output_shape)
        work = c10d.reduce_scatter_tensor(
            output, tensor, op=normalized_op, group=group, async_op=True
        )
        outputs.append(_register_output_work(output, work))
    return outputs


def _normalize_split_sizes(split_sizes, group_size: int, name: str):
    """Validate all-to-all split sizes and return a normalized list."""
    if split_sizes is None or split_sizes == []:
        return None
    if not isinstance(split_sizes, Sequence) or isinstance(split_sizes, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of nonnegative integers or None")
    normalized = list(split_sizes)
    if len(normalized) != group_size:
        raise ValueError(f"{name} must contain {group_size} elements")
    for value in normalized:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} values must be integers")
        if value < 0:
            raise ValueError(f"{name} values must be nonnegative")
    return normalized


def all_to_all_single(
    input_tensor,
    output_split_sizes=None,
    input_split_sizes=None,
    group_name: str = "",
):
    """Exchange variable-sized slices along dimension zero."""
    _validate_tensor(input_tensor, "input")
    group, group_size = _resolve_group(group_name)
    output_splits = _normalize_split_sizes(output_split_sizes, group_size, "output_split_sizes")
    input_splits = _normalize_split_sizes(input_split_sizes, group_size, "input_split_sizes")
    if (output_splits is None) != (input_splits is None):
        raise ValueError("output_split_sizes and input_split_sizes must both be specified or both be None")
    if input_tensor.ndim == 0:
        raise ValueError("all_to_all_single expects an input with at least one dimension")
    if input_splits is None:
        if input_tensor.shape[0] % group_size:
            raise ValueError(
                f"input dimension zero ({input_tensor.shape[0]}) must be divisible by "
                f"group size ({group_size}) when split sizes are omitted"
            )
        input_splits = [input_tensor.shape[0] // group_size] * group_size
        output_splits = input_splits
    if sum(input_splits) != input_tensor.shape[0]:
        raise ValueError("input_split_sizes must sum to the input size along dimension zero")
    output_shape = (sum(output_splits), *input_tensor.shape[1:])
    output = _output_tensor(input_tensor, output_shape)
    work = c10d.all_to_all_single(
        output,
        input_tensor,
        output_split_sizes=output_splits,
        input_split_sizes=input_splits,
        group=group,
        async_op=True,
    )
    return _register_output_work(output, work)


def wait_tensor(tensor):
    """Wait for all registered collective work associated with tensor storage."""
    _validate_tensor(tensor, "tensor")
    return _wait_tensor(tensor)


class _FunctionalOpPacket:
    """Expose a callable packet and its default overload for FX-compatible targets."""

    def __init__(self, name, implementation):
        self._name = name
        self._implementation = implementation
        self.__name__ = name

    @property
    def default(self):
        """Return the default overload used as the stable FX target."""
        return self

    def __call__(self, *args, **kwargs):
        return self._implementation(*args, **kwargs)

    def __repr__(self):
        return f"_c10d_functional.{self._name}.default"

    __str__ = __repr__


_FUNCTIONS = {
    "broadcast": broadcast,
    "all_reduce": all_reduce,
    "all_reduce_coalesced": all_reduce_coalesced,
    "all_gather_into_tensor": all_gather_into_tensor,
    "all_gather_into_tensor_coalesced": all_gather_into_tensor_coalesced,
    "reduce_scatter_tensor": reduce_scatter_tensor,
    "reduce_scatter_tensor_coalesced": reduce_scatter_tensor_coalesced,
    "all_to_all_single": all_to_all_single,
    "wait_tensor": wait_tensor,
}

for _function_name, _function in _FUNCTIONS.items():
    globals()[_function_name] = _FunctionalOpPacket(_function_name, _function)

__all__ = list(_FUNCTIONS)
