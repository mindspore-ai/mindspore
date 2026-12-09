"""Eager-only implementations of the ``torch._check`` compatibility entries.

The upstream Torch definitions live in ``torch.fx.experimental.symbolic_shapes``
and support symbolic shapes and FX guards.  MsAdapter has no graph mode here,
so only concrete Python values are accepted; symbolic and Tensor conditions are
rejected instead of being silently guarded.
"""


def _check(cond, message=None):
    """Raise when a concrete Python bool condition is false.

    Args:
        cond (bool): Concrete condition to check.
        message (Union[str, Callable], optional): Error message or a callable
            returning one. Defaults to ``None``.

    Raises:
        TypeError: If ``cond`` is not a Python bool.
        RuntimeError: If ``cond`` is ``False``.
    """
    if isinstance(cond, bool):
        if not cond:
            if callable(message):
                message = message()
            raise RuntimeError(message if message is not None else "Expected cond to be True")
        return
    raise TypeError(f"_check() expects a Python bool, but got {type(cond).__name__}")


def _check_is_size(i, message=None):
    """Check that a value is a concrete non-negative Python integer size.

    Args:
        i (int): Size to check.
        message (Union[str, Callable], optional): Error message or a callable
            returning one. Defaults to ``None``, which reports the offending
            value as ``Expected {i} to be >= 0``.

    Raises:
        TypeError: If ``i`` is not a Python int.
        RuntimeError: If ``i`` is negative.
    """
    if isinstance(i, bool) or not isinstance(i, int):
        raise TypeError(f"_check_is_size() expects a Python int, but got {type(i).__name__}")
    if message is None:
        message = f"Expected {i} to be >= 0"
    _check(i >= 0, message)
