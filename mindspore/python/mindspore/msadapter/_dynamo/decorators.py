"""Import-parity helpers for ``torch._dynamo``; MSAdapter does not compile graphs."""

from dataclasses import dataclass
from typing import Any, Callable, Optional, Union

# Mirror PyTorch's ``_dynamo`` metadata attribute names and public argument names.
# pylint: disable=protected-access,redefined-builtin


@dataclass(frozen=True)
class _DimRange:
    """Range metadata recorded by ``mark_dynamic`` for one tensor dimension."""

    dim: int
    min: Optional[int]
    max: Optional[int]


def _mark_dynamic_inner_tensors(t, index, min_value=None, max_value=None) -> None:
    """Mirror a dimension mark onto same-rank inner tensors of wrapper subclasses."""
    import msadapter
    from msadapter.utils._python_dispatch import is_traceable_wrapper_subclass

    if not is_traceable_wrapper_subclass(t):
        return
    attrs, _ = t.__tensor_flatten__()
    for attr in attrs:
        inner = getattr(t, attr)
        if isinstance(inner, msadapter.Tensor):
            if inner.dim() == t.dim():
                mark_dynamic(inner, index, min=min_value, max=max_value)
        else:
            raise AssertionError(f"expected Tensor or OpaqueBase, got {type(inner)}")


def forbid_in_graph(fn):
    """Mark a callable as forbidden inside TorchDynamo tracing."""
    if isinstance(fn, (list, tuple)):
        return [forbid_in_graph(x) for x in fn]
    if not callable(fn):
        raise AssertionError("forbid_in_graph applies only to callables")
    fn._dynamo_forbidden = True
    return fn


@forbid_in_graph
def mark_dynamic(
    t: Any,
    index: Union[int, list, tuple],
    *,
    hint_override: Optional[int] = None,
    min: Optional[int] = None,
    max: Optional[int] = None,
    specialize_on: Optional[list] = None,
) -> None:
    """Record PyTorch-compatible dynamic-dimension metadata on ``t``.

    MSAdapter does not implement TorchDynamo compilation, so the metadata is
    recorded for downstream inspection and shape-marker compatibility only.
    """
    _mark_dynamic_inner_tensors(t, index, min, max)
    if isinstance(index, int):
        if not hasattr(t, "_dynamo_dynamic_indices"):
            t._dynamo_dynamic_indices = set()
            t._dynamo_dynamic_range = set()
            t._dynamo_hint_overrides = {}
        if not hasattr(t, "_specialize_on"):
            t._specialize_on = {}
        if hint_override:
            t._dynamo_hint_overrides[index] = hint_override
        t._dynamo_dynamic_indices.add(index)
        t._dynamo_dynamic_range.add(_DimRange(dim=index, min=min, max=max))
        t._has_dynamo_dim_marking = True
        if isinstance(t._specialize_on, dict):
            t._specialize_on[index] = specialize_on if specialize_on is not None else []
        return

    if not isinstance(index, (list, tuple)):
        raise AssertionError(f"Expected index to be int, list, or tuple, got {type(index)}")
    for dim in index:
        mark_dynamic(t, dim, min=min, max=max, specialize_on=specialize_on)


def mark_static_address(t: Any, guard: bool = True) -> None:  # pylint: disable=unused-argument
    """
    Marks an input tensor whose data_ptr will not change across multiple calls
    to a dynamo-compiled function. This indicates to cudagraphs that an extra allocation
    is not needed for this input. The data_ptr will be guarded if guard=True. Note:
    Tensors marked in this way will be kept alive until `msadapter._dynamo.reset()` is called.
    """

def assume_constant_result(fn):  # type: ignore[no-untyped-def]
    fn._dynamo_marked_constant = True  # type: ignore[attr-defined]
    return fn

def allow_in_graph(fn):
    """
    Customize which functions TorchDynamo will include in the generated
    graph. Similar to `msadapter.fx.wrap()`.
    ::

        msadapter._dynamo.allow_in_graph(my_custom_function)

        @msadapter._dynamo.optimize(...)
        def fn(a):
            x = msadapter.add(x, 1)
            x = my_custom_function(x)
            x = msadapter.add(x, 1)
            return x

        fn(...)

    Will capture a single graph containing `my_custom_function()`.
    """
    if isinstance(fn, (list, tuple)):
        return [allow_in_graph(x) for x in fn]
    assert callable(fn), "allow_in_graph expects a callable"
    return fn

def disallow_in_graph(fn: Callable[..., Any]) -> Any:
    """
    Customize which functions TorchDynamo will exclude in the generated
    graph and force a graph break on.
    ::

        msadapter._dynamo.disallow_in_graph(torch.sub)


        @msadapter._dynamo.optimize(...)
        def fn(a):
            x = msadapter.add(x, 1)
            x = msadapter.sub(x, 1)
            x = msadapter.add(x, 1)
            return x


        fn(...)

    Will break the graph on `msadapter.sub`, and give two graphs each with a
    single `msadapter.add()` op.
    """
    return _disallow_in_graph_helper(throw_if_not_allowed=True)(fn)

def _disallow_in_graph_helper(throw_if_not_allowed: bool) -> Callable[..., Any]:  # pylint: disable=unused-argument
    def inner(fn: Any) -> Any:
        if isinstance(fn, (list, tuple)):
            return [disallow_in_graph(x) for x in fn]
        assert callable(fn), "disallow_in_graph expects a callable"
        return fn

    return inner

@_disallow_in_graph_helper(throw_if_not_allowed=False)
def graph_break(msg: str = "") -> None:  # pylint: disable=unused-argument
    """Force a graph break (no-op stub)."""
