"""Torch-compatible subclass dispatch helpers for the MSAdapter frontend."""

import contextlib
import threading
import msadapter


# Torch-compatible dispatch state. MindSpore Tensor subclasses may use either the
# Torch protocols (``__torch_function__``/``__torch_dispatch__``) or the native
# ``__ms_dispatch__`` protocol; these flags let implementations run an operator
# without re-entering the adapter-level dispatch bridge.
_DISPATCH_STATE = threading.local()

# Cache the inherited implementation per protocol. The base implementation is
# assigned when the Tensor class is prepared, so a lazily filled cache avoids a
# repeated ``getattr`` per operand on hot adapter entrypoints.
_BASE_IMPL_CACHE = {}


def _torch_function_disabled():
    """Return whether Torch function dispatch is disabled."""
    return getattr(_DISPATCH_STATE, "torch_function_disabled", False)


def _torch_function_subclass_disabled():
    """Return whether subclass function dispatch is disabled."""
    return getattr(_DISPATCH_STATE, "torch_function_subclass_disabled", False)


def _torch_dispatch_disabled():
    """Return whether the Torch dispatch bridge is disabled."""
    return getattr(_DISPATCH_STATE, "torch_dispatch_disabled", False)


class _DisableDispatchContext:
    """Thread-local context that temporarily disables one dispatch mechanism.

    The previous state is kept on a per-thread stack so that one context instance
    can be nested or reused without corrupting the enabled/disabled flag.
    """

    _state_name = ""

    def __enter__(self):
        stack_name = f"{self._state_name}_stack"
        stack = getattr(_DISPATCH_STATE, stack_name, None)
        if stack is None:
            stack = []
            setattr(_DISPATCH_STATE, stack_name, stack)
        stack.append(getattr(_DISPATCH_STATE, self._state_name, False))
        setattr(_DISPATCH_STATE, self._state_name, True)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        stack_name = f"{self._state_name}_stack"
        stack = getattr(_DISPATCH_STATE, stack_name, None)
        setattr(_DISPATCH_STATE, self._state_name, stack.pop() if stack else False)
        return False


class DisableTorchFunction(_DisableDispatchContext):
    """Disable ``__torch_function__`` dispatch, like ``torch._C.DisableTorchFunction``."""

    _state_name = "torch_function_disabled"


class DisableTorchFunctionSubclass(_DisableDispatchContext):
    """Disable subclass ``__torch_function__`` dispatch at MSAdapter entrypoints.

    Mirrors ``torch._C.DisableTorchFunctionSubclass``. The two disable mechanisms
    are independent: this context does not affect the ``__torch_dispatch__``
    bridge, so a subclass may suppress its own function hook and still let the
    operator reach ``__torch_dispatch__``.
    """

    _state_name = "torch_function_subclass_disabled"


class DisableTorchDispatch(_DisableDispatchContext):
    """Disable the ``__torch_dispatch__`` bridge at MSAdapter API entrypoints."""

    _state_name = "torch_dispatch_disabled"


def _torch_function_impl(tp):
    """Return the underlying ``__torch_function__`` implementation for a type.

    Class methods are resolved through ``__func__`` so that identity comparisons
    are stable: accessing a ``classmethod`` through different classes produces a
    fresh bound-method object each time and would otherwise look overridden.
    """
    impl = getattr(tp, "__torch_function__", None)
    return getattr(impl, "__func__", impl)


def _torch_dispatch_impl(tp):
    """Return the underlying ``__torch_dispatch__`` implementation for a type."""
    impl = getattr(tp, "__torch_dispatch__", None)
    return getattr(impl, "__func__", impl)


def _base_impl(protocol):
    """Return the cached inherited implementation of ``protocol`` on Tensor."""
    tensor_type = msadapter.Tensor
    cached = _BASE_IMPL_CACHE.get(protocol)
    if cached is not None and cached[0] is tensor_type:
        return cached[1]
    get_impl = _torch_function_impl if protocol == "__torch_function__" else _torch_dispatch_impl
    impl = get_impl(tensor_type)
    if impl is not None:
        _BASE_IMPL_CACHE[protocol] = (tensor_type, impl)
    return impl


def _iter_leaf_args(value):
    """Yield the nested leaves of a container argument."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _iter_leaf_args(key)
            yield from _iter_leaf_args(item)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            yield from _iter_leaf_args(item)
        return
    yield value


def _iter_overridable_args(value):
    """Yield objects with a custom ``__torch_function__`` implementation."""
    if _torch_function_disabled() or _torch_function_subclass_disabled():
        return
    base_impl = _base_impl("__torch_function__")
    for obj in _iter_leaf_args(value):
        impl = _torch_function_impl(type(obj))
        if impl is not None and impl is not base_impl:
            yield obj


def has_torch_function(objs):
    """Return whether any argument overrides ``__torch_function__``."""
    if _torch_function_disabled() or _torch_function_subclass_disabled():
        return False
    base_impl = _base_impl("__torch_function__")
    for obj in _iter_leaf_args(objs):
        impl = _torch_function_impl(type(obj))
        if impl is not None and impl is not base_impl:
            return True
    return False


def _order_overloaded_args(overloaded_args):
    """Sort participating types so a strict subclass handles the operation first."""
    ordered_args = []
    for arg in overloaded_args:
        arg_type = type(arg)
        insert_at = len(ordered_args)
        for index, earlier_arg in enumerate(ordered_args):
            if issubclass(arg_type, type(earlier_arg)):
                insert_at = index
                break
        ordered_args.insert(insert_at, arg)
    return ordered_args


def _get_overloaded_args(relevant_args):
    """Collect unique overloaded objects, respecting subclass precedence."""
    overloaded_args = []
    seen_types = set()
    for arg in _iter_overridable_args(relevant_args):
        arg_type = type(arg)
        if arg_type not in seen_types:
            seen_types.add(arg_type)
            overloaded_args.append(arg)
    return _order_overloaded_args(overloaded_args)


def handle_torch_function(func, relevant_args, *args, **kwargs):
    """Invoke overloaded ``__torch_function__`` implementations.

    ``relevant_args`` selects the participating tensor subclasses. ``args`` and
    ``kwargs`` are the arguments forwarded to the selected implementation, as
    in ``torch.overrides.handle_torch_function``.
    """
    if _torch_function_disabled() or _torch_function_subclass_disabled():
        return func(*args, **kwargs)

    overloaded_args = _get_overloaded_args(relevant_args)
    if not overloaded_args:
        return func(*args, **kwargs)

    overloaded_types = tuple(type(arg) for arg in overloaded_args)
    for overloaded_arg in overloaded_args:
        result = type(overloaded_arg).__torch_function__(func, overloaded_types, args, kwargs)
        if result is not NotImplemented:
            return result

    types = ", ".join(str(arg_type) for arg_type in overloaded_types)
    raise TypeError(
        f"no implementation found for '{func}' on types that implement __torch_function__: {types}"
    )


def has_torch_dispatch(objs):
    """Return whether any nested argument defines a custom ``__torch_dispatch__``."""
    if _torch_dispatch_disabled():
        return False
    base_impl = _base_impl("__torch_dispatch__")
    for obj in _iter_leaf_args(objs):
        impl = _torch_dispatch_impl(type(obj))
        if impl is not None and impl is not base_impl:
            return True
    return False


def get_dispatch_flags(objs):
    """Return ``(has_torch_function, has_torch_dispatch)`` in a single traversal.

    Adapter entrypoints use this to avoid scanning the arguments twice. The two
    protocols are reported independently, matching PyTorch where disabling
    ``__torch_function__`` does not disable ``__torch_dispatch__``. The inherited
    implementations are looked up once per call.
    """
    function_disabled = _torch_function_disabled() or _torch_function_subclass_disabled()
    dispatch_disabled = _torch_dispatch_disabled()
    if function_disabled and dispatch_disabled:
        return False, False

    base_function = None if function_disabled else _base_impl("__torch_function__")
    base_dispatch = None if dispatch_disabled else _base_impl("__torch_dispatch__")
    has_function = False
    has_dispatch = False
    for obj in _iter_leaf_args(objs):
        obj_type = type(obj)
        if not has_function and not function_disabled:
            impl = _torch_function_impl(obj_type)
            if impl is not None and impl is not base_function:
                has_function = True
        if not has_dispatch and not dispatch_disabled:
            impl = _torch_dispatch_impl(obj_type)
            if impl is not None and impl is not base_dispatch:
                has_dispatch = True
        if has_function and has_dispatch:
            break
    return has_function, has_dispatch


def handle_torch_dispatch(func, relevant_args, *args, **kwargs):
    """Invoke custom ``__torch_dispatch__`` hooks at an MSAdapter API boundary.

    MSAdapter operators execute in MindSpore rather than PyTorch's dispatcher,
    so Python API entrypoints must explicitly bridge this callback.
    """
    if _torch_dispatch_disabled():
        return func(*args, **kwargs)

    base_impl = _base_impl("__torch_dispatch__")
    overloaded_args = []
    seen_types = set()
    for arg in _iter_leaf_args(relevant_args):
        arg_type = type(arg)
        torch_dispatch = _torch_dispatch_impl(arg_type)
        if (torch_dispatch is not None and torch_dispatch is not base_impl
                and arg_type not in seen_types):
            seen_types.add(arg_type)
            overloaded_args.append(arg)

    if not overloaded_args:
        return func(*args, **kwargs)

    overloaded_args = _order_overloaded_args(overloaded_args)
    overloaded_types = tuple(type(arg) for arg in overloaded_args)
    for overloaded_arg in overloaded_args:
        result = type(overloaded_arg).__torch_dispatch__(func, overloaded_types, args, kwargs)
        if result is not NotImplemented:
            return result

    types = ", ".join(str(arg_type) for arg_type in overloaded_types)
    raise TypeError(
        f"no implementation found for '{func}' on types that implement __torch_dispatch__: {types}"
    )


def is_tensor_like(inp):
    """Return whether an object is tensor-like for the adapter API."""
    return isinstance(inp, msadapter.Tensor) or hasattr(type(inp), "__torch_function__")


@contextlib.contextmanager
def enable_reentrant_dispatch():
    """Keep reentrant dispatch enabled inside the block."""
    try:
        yield
    finally:
        pass
