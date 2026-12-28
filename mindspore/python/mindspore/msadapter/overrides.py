"""Torch-compatible subclass dispatch helpers for the MSAdapter frontend."""

import contextlib
from contextvars import ContextVar
import threading
import warnings
import msadapter


# Torch-compatible dispatch state. MindSpore Tensor subclasses may use either the
# Torch protocols (``__torch_function__``/``__torch_dispatch__``) or the native
# ``__ms_dispatch__`` protocol; these flags let implementations run an operator
# without re-entering the adapter-level dispatch bridge.
_DISPATCH_STATE = threading.local()
_torch_function_mode_stack = ContextVar("msadapter_torch_function_modes", default=())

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


def _protocol_disabled(protocol):
    """Return whether the selected Torch protocol is currently disabled."""
    if protocol == "__torch_function__":
        return _torch_function_disabled() or _torch_function_subclass_disabled()
    return _torch_dispatch_disabled()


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


def _get_current_function_mode():
    """Return the innermost active TorchFunctionMode, if any."""
    modes = _torch_function_mode_stack.get()
    return modes[-1] if modes else None


def _get_current_function_mode_stack():
    """Return active TorchFunctionMode objects from outermost to innermost."""
    return list(_torch_function_mode_stack.get())


def _is_torch_function_mode_enabled():
    """Return whether a TorchFunctionMode is active in this context."""
    return _get_current_function_mode() is not None


def _len_torch_function_stack():
    """Return the number of active TorchFunctionMode objects."""
    return len(_torch_function_mode_stack.get())


def _push_mode(mode):
    """Push a TorchFunctionMode onto the active stack."""
    _torch_function_mode_stack.set(_torch_function_mode_stack.get() + (mode,))


def _pop_mode():
    """Pop and return the innermost TorchFunctionMode."""
    modes = _torch_function_mode_stack.get()
    if not modes:
        raise RuntimeError("trying to pop from empty mode stack")
    _torch_function_mode_stack.set(modes[:-1])
    return modes[-1]


@contextlib.contextmanager
def _pop_mode_temporarily():
    """Pop the current mode for the duration of the context and restore it."""
    old = _pop_mode()
    try:
        yield old
    finally:
        _push_mode(old)


class TorchFunctionMode:
    """Override the meaning of ``__torch_function__``-aware calls in a dynamic scope.

    MSAdapter has no C-level PyTorch dispatcher; modes participate at the
    Python API entrypoints that already route through ``handle_torch_function``.
    Nested modes are context-local and compose from innermost to outermost.
    """

    inner: "TorchFunctionMode"

    def __init__(self) -> None:
        pass

    def __torch_function__(self, func, types, args=(), kwargs=None):
        raise NotImplementedError

    def __enter__(self):
        _push_mode(self)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        _pop_mode()

    @classmethod
    def push(cls, *args, **kwargs):
        warnings.warn(
            "`Mode.push()` is no longer necessary and can be replaced with just `with Mode()`",
            stacklevel=2,
        )
        return cls(*args, **kwargs)


class BaseTorchFunctionMode(TorchFunctionMode):
    """Pass-through mode forwarding intercepted calls to the default implementation."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        return func(*args, **kwargs)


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


def _protocol_impl(tp, protocol):
    """Return the unbound hook implementation for ``protocol`` on a type."""
    if protocol == "__torch_function__":
        return _torch_function_impl(tp)
    return _torch_dispatch_impl(tp)


def _base_impl(protocol):
    """Return the cached inherited implementation of ``protocol`` on Tensor."""
    tensor_type = msadapter.Tensor
    cached = _BASE_IMPL_CACHE.get(protocol)
    if cached is not None and cached[0] is tensor_type:
        return cached[1]
    impl = _protocol_impl(tensor_type, protocol)
    if impl is not None:
        _BASE_IMPL_CACHE[protocol] = (tensor_type, impl)
    return impl


def _is_protocol_override(tp, protocol, base_impl=None):
    """Return whether ``tp`` overrides the selected protocol hook."""
    if base_impl is None:
        base_impl = _base_impl(protocol)
    impl = _protocol_impl(tp, protocol)
    return impl is not None and impl is not base_impl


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


def _iter_protocol_args(value, protocol):
    """Yield arguments that override the selected Torch protocol hook."""
    if _protocol_disabled(protocol):
        return
    base_impl = _base_impl(protocol)
    for obj in _iter_leaf_args(value):
        if _is_protocol_override(type(obj), protocol, base_impl):
            yield obj


def _has_protocol_override(objs, protocol):
    """Return whether any argument overrides the selected protocol hook."""
    if _protocol_disabled(protocol):
        return False
    base_impl = _base_impl(protocol)
    for obj in _iter_leaf_args(objs):
        if _is_protocol_override(type(obj), protocol, base_impl):
            return True
    return False


def has_torch_function(objs):
    """Return whether any argument overrides ``__torch_function__``."""
    return _has_protocol_override(objs, "__torch_function__")


def has_torch_dispatch(objs):
    """Return whether any argument overrides ``__torch_dispatch__``."""
    return _has_protocol_override(objs, "__torch_dispatch__")


def _order_types_by_subclass(types):
    """Order types so a strict subclass handles the operation first."""
    ordered = []
    for tp in types:
        if tp in ordered:
            continue
        insert_at = len(ordered)
        for index, earlier in enumerate(ordered):
            if issubclass(tp, earlier):
                insert_at = index
                break
        ordered.insert(insert_at, tp)
    return ordered


def _order_overloaded_args(overloaded_args):
    """Sort participating objects so a strict subclass handles the operation first."""
    args_by_type = {}
    for arg in overloaded_args:
        args_by_type.setdefault(type(arg), arg)
    ordered_types = _order_types_by_subclass(list(args_by_type))
    return [args_by_type[arg_type] for arg_type in ordered_types]


def _get_overloaded_args(relevant_args, protocol):
    """Collect unique overloaded objects, respecting subclass precedence."""
    overloaded_args = []
    seen_types = set()
    for arg in _iter_protocol_args(relevant_args, protocol):
        arg_type = type(arg)
        if arg_type not in seen_types:
            seen_types.add(arg_type)
            overloaded_args.append(arg)
    return _order_overloaded_args(overloaded_args)


def _handle_torch_protocol(protocol, func, relevant_args, *args, **kwargs):
    """Invoke matching Torch protocol hooks with subclass precedence."""
    if _protocol_disabled(protocol):
        return func(*args, **kwargs)

    overloaded_args = _get_overloaded_args(relevant_args, protocol)
    if not overloaded_args:
        return func(*args, **kwargs)

    overloaded_types = tuple(type(arg) for arg in overloaded_args)
    for overloaded_arg in overloaded_args:
        hook = getattr(type(overloaded_arg), protocol)
        result = hook(func, overloaded_types, args, kwargs)
        if result is not NotImplemented:
            return result

    types = ", ".join(str(arg_type) for arg_type in overloaded_types)
    raise TypeError(
        f"no implementation found for '{func}' on types that implement {protocol}: {types}"
    )


def handle_torch_function(func, relevant_args, *args, **kwargs):
    """Invoke overloaded ``__torch_function__`` implementations.

    ``relevant_args`` selects the participating tensor subclasses. ``args`` and
    ``kwargs`` are the arguments forwarded to the selected implementation, as
    in ``torch.overrides.handle_torch_function``.
    """
    return _handle_torch_protocol("__torch_function__", func, relevant_args, *args, **kwargs)


def get_dispatch_flags(objs):
    """Return ``(has_function, has_dispatch)`` flags in a single traversal.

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
            if _is_protocol_override(obj_type, "__torch_function__", base_function):
                has_function = True
        if not has_dispatch and not dispatch_disabled:
            if _is_protocol_override(obj_type, "__torch_dispatch__", base_dispatch):
                has_dispatch = True
        if has_function and has_dispatch:
            break
    return has_function, has_dispatch


def handle_torch_dispatch(func, relevant_args, *args, **kwargs):
    """Invoke custom ``__torch_dispatch__`` hooks at an MSAdapter API boundary.

    MSAdapter operators execute in MindSpore rather than PyTorch's dispatcher,
    so Python API entrypoints must explicitly bridge this callback.
    """
    return _handle_torch_protocol("__torch_dispatch__", func, relevant_args, *args, **kwargs)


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
