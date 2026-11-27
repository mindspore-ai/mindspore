from typing import Any, Callable, Optional, overload, TYPE_CHECKING, TypeVar, Union


def mark_static_address(t: Any, guard: bool = True) -> None:
    """
    Marks an input tensor whose data_ptr will not change across multiple calls
    to a dynamo-compiled function. This indicates to cudagraphs that an extra allocation
    is not needed for this input. The data_ptr will be guarded if guard=True. Note:
    Tensors marked in this way will be kept alive until `msadapter._dynamo.reset()` is called.
    """

    pass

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

def _disallow_in_graph_helper(throw_if_not_allowed: bool) -> Callable[..., Any]:
    def inner(fn: Any) -> Any:
        if isinstance(fn, (list, tuple)):
            return [disallow_in_graph(x) for x in fn]
        assert callable(fn), "disallow_in_graph expects a callable"
        return fn

    return inner

@_disallow_in_graph_helper(throw_if_not_allowed=False)
def graph_break(msg: str = "") -> None:
    """Force a graph break (no-op stub)."""
    pass
