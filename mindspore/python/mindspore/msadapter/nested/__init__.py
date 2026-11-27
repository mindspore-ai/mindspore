"""Current verl subset: compact jagged construction and differentiable rebuild."""
from numbers import Integral
import msadapter as torch
from ._internal.nested_tensor import NestedTensor, _todo, _metadata_list, dense_tensor_to

__all__ = ["NestedTensor", "nested_tensor_from_jagged", "as_nested_tensor",
           "nested_tensor", "to_padded_tensor", "dense_tensor_to"]


def _check_layout(layout):
    if layout != torch.jagged:
        raise NotImplementedError("Only explicit layout=torch.jagged is supported")


def nested_tensor_from_jagged(values, offsets=None, lengths=None, jagged_dim=None,
                             min_seqlen=None, max_seqlen=None):
    if offsets is None:
        _todo("BUILD-01: offsets is required in this subset")
    if jagged_dim is None:
        # Compatibility with verl nested_tensor_from_tensor_list(): it concatenates
        # along ragged_idx-1 but passes no jagged_dim, then assigns _ragged_idx.
        # Prefer the standard default axis. If impossible, accept only ONE
        # matching axis; never guess among multiple alternatives.
        numbers = _metadata_list(offsets, "offsets")
        if not numbers:
            raise ValueError("offsets cannot be empty")
        total = numbers[-1]
        matches = [i + 1 for i, d in enumerate(values.shape) if d == total]
        if 1 in matches:
            jagged_dim = 1
        elif len(matches) == 1:
            jagged_dim = matches[0]
        else:
            raise ValueError("Cannot infer a unique jagged_dim; pass it explicitly")
    return NestedTensor._from_values(values, offsets, lengths,
        jagged_dim=jagged_dim, min_seqlen=min_seqlen, max_seqlen=max_seqlen)


def as_nested_tensor(ts, dtype=None, device=None, layout=None):
    _check_layout(layout)
    if isinstance(ts, NestedTensor):
        if dtype is None and device is None:
            return ts
        _todo("MOVE-01: conversion of an existing jagged tensor")
    if not isinstance(ts, (list, tuple)) or not ts:
        raise ValueError("as_nested_tensor currently requires a non-empty list/tuple")
    tensors = []
    for tensor in ts:
        if not isinstance(tensor, torch.Tensor) or getattr(tensor, "is_nested", False):
            raise TypeError("Each sample must be a dense tensor")
        kwargs = {}
        if dtype is not None:
            kwargs["dtype"] = dtype
        if device is not None:
            kwargs["device"] = device
        tensors.append(tensor.to(**kwargs) if kwargs else tensor)
    first = tensors[0]
    rank = len(first.shape)
    if rank < 1 or any(len(t.shape) != rank for t in tensors):
        raise ValueError("Samples must have equal positive rank")
    if any(t.dtype != first.dtype or t.device != first.device for t in tensors):
        raise ValueError("Samples must have the same dtype and device")
    varying = [d for d in range(rank) if len({int(t.shape[d]) for t in tensors}) > 1]
    if len(varying) > 1:
        raise ValueError("Only one ragged axis is supported")
    axis = varying[0] if varying else 0
    offsets = [0]
    for t in tensors:
        offsets.append(offsets[-1] + int(t.shape[axis]))
    values = torch.cat(tensors, dim=axis)
    offsets = torch.tensor(offsets, dtype=torch.int64, device=values.device)
    return NestedTensor._from_values(values, offsets, jagged_dim=axis + 1)


def nested_tensor(tensor_list, *, dtype=None, layout=None, device=None,
                  requires_grad=False, pin_memory=False):
    if pin_memory:
        _todo("BUILD-03: pinned memory")
    if not isinstance(requires_grad, bool):
        raise TypeError("requires_grad must be bool")
    nt = as_nested_tensor(tensor_list, dtype=dtype, device=device, layout=layout)
    # Leaf construction differs from as_nested_tensor's graph-preserving path.
    values = nt.values().detach().clone()
    values.requires_grad_(requires_grad)
    return NestedTensor._from_values(values, nt.offsets(), jagged_dim=nt._ragged_idx)


def to_padded_tensor(input, padding, output_size=None, out=None):
    if not isinstance(input, NestedTensor):
        raise TypeError("Expected msadapter NestedTensor")
    return input.to_padded_tensor(padding, output_size=output_size, out=out)
