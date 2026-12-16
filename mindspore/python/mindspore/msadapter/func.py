"""Functional calls and gradient transforms for MSAdapter."""

from functools import wraps
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union
import msadapter
from msadapter.utils._pytree import tree_flatten, tree_map, tree_unflatten
from msadapter import Tensor


def functional_call(
    module: "msadapter.nn.Module",
    parameter_and_buffer_dicts: Union[Dict[str, Tensor], Sequence[Dict[str, Tensor]]],
    args: Union[Any, Tuple],
    kwargs: Optional[Dict[str, Any]] = None,
    *,
    tie_weights: bool = True,
    strict: bool = False
):
    return module(*args, **kwargs)


def _grad_positions(argnums, count):
    positions = (argnums,) if isinstance(argnums, int) else argnums
    if not isinstance(positions, tuple) or not positions or not all(isinstance(p, int) for p in positions):
        raise RuntimeError("argnums must be an int or a non-empty tuple of ints")
    if any(p < -count or p >= count for p in positions):
        raise RuntimeError(f"argnums {argnums} out of range for {count} positional inputs")
    positions = tuple(p % count for p in positions)
    if len(set(positions)) != len(positions):
        raise RuntimeError("argnums elements must be unique")
    return positions


def _grad_input(tensor, track_graph):
    if not isinstance(tensor, Tensor):
        raise RuntimeError("grad_and_value expects Tensor leaves in differentiated arguments")
    if not track_graph or not tensor.requires_grad:
        return tensor.detach().requires_grad_()
    # Separate argument positions even if the caller supplies the same tensor twice.
    return tensor.reshape(tensor.shape)


def _differentiate(loss, selected):
    if not isinstance(loss, Tensor) or loss.ndim != 0:
        raise RuntimeError("grad_and_value expects a scalar Tensor output")
    leaves, spec = tree_flatten(selected)
    if loss.requires_grad and leaves:
        grads = msadapter.autograd.grad(loss, leaves, create_graph=True, allow_unused=True)
    else:
        grads = (None,) * len(leaves)
    return tree_unflatten([msadapter.zeros_like(x) if g is None else g for g, x in zip(grads, leaves)], spec)


def grad_and_value(
    func: Callable,
    argnums: Union[int, Tuple[int, ...]] = 0,
    has_aux: bool = False,
) -> Callable:
    """Return a transform computing input gradients and the scalar value, optionally with auxiliary data."""
    @wraps(func)
    def wrapped(*args, **kwargs):
        positions = _grad_positions(argnums, len(args))
        inputs = list(args)
        # An enclosing custom forward suppresses recording, but the transform still needs local gradients.
        track_graph = msadapter.is_grad_enabled()
        with msadapter.enable_grad():
            for pos in positions:
                inputs[pos] = tree_map(lambda x: _grad_input(x, track_graph), args[pos])
            selected = tuple(inputs[pos] for pos in positions)
            value = func(*inputs, **kwargs)
            if has_aux and (not isinstance(value, tuple) or len(value) != 2):
                raise RuntimeError("grad_and_value expects (output, aux) when has_aux=True")
            loss = value[0] if has_aux else value
            grads = _differentiate(loss, selected)
        result = (grads[0] if isinstance(argnums, int) else grads), value
        if not track_graph:
            return tree_map(lambda item: item.detach() if isinstance(item, Tensor) else item, result)
        return result

    return wrapped
