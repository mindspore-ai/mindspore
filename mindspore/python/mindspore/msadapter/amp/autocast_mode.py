# mypy: allow-untyped-defs
"""Autocast context manager and decorators for custom autograd functions."""

import functools
from typing import Any, Optional

import msadapter

from mindspore._c_expression.amp import pop_amp_strategy, push_amp_strategy, AmpLevel
from mindspore.common.dtype import TensorType as _dtype
from mindspore.train.amp import AMP_AUTO_BLACK_LIST, AMP_AUTO_WHITE_LIST, AMP_PRIM_ARG_TABLE

__all__ = [
    "autocast_decorator",
    "autocast",
    "is_autocast_available",
    "custom_fwd",
    "custom_bwd",
]


def is_autocast_available(device_type: str) -> bool:
    r"""
    Return a bool indicating if autocast is available on :attr:`device_type`.

    Args:
        device_type(str):  Device type to use. Possible values are: 'cuda', 'cpu', 'xpu' and so on.
            The type is the same as the `type` attribute of a :class:`msadapter.device`.
            Thus, you may obtain the device type of a tensor using `Tensor.device.type`.
    """
    return True


def autocast_decorator(autocast_instance, func):
    @functools.wraps(func)
    def decorate_autocast(*args, **kwargs):
        with autocast_instance:
            return func(*args, **kwargs)

    return decorate_autocast


class autocast:
    """Apply device-specific autocast settings and restore them on exit."""

    def __init__(
        self,
        device_type: str,
        dtype: Optional[_dtype] = None,
        enabled: bool = True,
        cache_enabled: Optional[bool] = None,
    ):
        if not isinstance(device_type, str):
            raise ValueError(
                f"Expected `device_type` of type `str`, got: `{type(device_type)}`"
            )
        self.device_type = device_type
        self.dtype = dtype if dtype is not None else msadapter.get_autocast_dtype(self.device_type)
        self.amp_level = AmpLevel.AmpAuto if enabled else AmpLevel.AmpO0

        self.enabled = enabled
        self.cache_enabled = True if cache_enabled is None else cache_enabled

    def __enter__(self):
        self.prev_fastdtype = msadapter.get_autocast_dtype(self.device_type)
        self.prev_enabled = msadapter.is_autocast_enabled(self.device_type)
        self.pre_cache_enabled = msadapter.is_autocast_cache_enabled()

        msadapter.set_autocast_dtype(self.device_type, self.dtype)
        msadapter.set_autocast_enabled(self.device_type, self.enabled)
        msadapter.set_autocast_cache_enabled(self.cache_enabled)

        white_list = [(prim.__name__, AMP_PRIM_ARG_TABLE[prim]) for prim in AMP_AUTO_WHITE_LIST]
        black_list = [(prim.__name__, AMP_PRIM_ARG_TABLE[prim]) for prim in AMP_AUTO_BLACK_LIST]
        if self.device_type != "cpu":
            push_amp_strategy(self.amp_level, self.dtype, white_list, black_list)

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any):  # type: ignore[override]
        if self.device_type != "cpu":
            pop_amp_strategy()
        msadapter.set_autocast_dtype(self.device_type, self.prev_fastdtype)
        msadapter.set_autocast_enabled(self.device_type, self.prev_enabled)
        msadapter.set_autocast_cache_enabled(self.pre_cache_enabled)
        return False

    def __call__(self, func):
        return autocast_decorator(self, func)


def custom_fwd(
    fwd=None,
    *,
    device_type: str,
    cast_inputs: Optional[_dtype] = None,
):
    """
    Create a helper decorator for ``forward`` methods of custom autograd functions.

    Autograd functions are subclasses of :class:`msadapter.autograd.Function`.
    See the :ref:`example page<amp-custom-examples>` for more detail.

    Args:
        device_type(str):  Device type to use. 'cuda', 'cpu', 'xpu' and so on.
            The type is the same as the `type` attribute of a :class:`msadapter.device`.
            Thus, you may obtain the device type of a tensor using `Tensor.device.type`.
        cast_inputs (:class:`msadapter.dtype` or None, optional, default=None):  If not ``None``,
            when ``forward`` runs in an autocast-enabled region, casts incoming
            floating-point Tensors to the target dtype (non-floating-point Tensors are not affected),
            then executes ``forward`` with autocast disabled.
            If ``None``, ``forward``'s internal ops execute with the current autocast state.

    .. note::
        If the decorated ``forward`` is called outside an autocast-enabled region,
        :func:`custom_fwd<custom_fwd>` is a no-op and ``cast_inputs`` has no effect.
    """
    if fwd is None:
        return functools.partial(
            custom_fwd, device_type=device_type, cast_inputs=cast_inputs
        )

    @functools.wraps(fwd)
    def decorate_fwd(*args, **kwargs):
        # The paired decorators share the forward autocast state on the autograd context.
        ctx = args[0]
        ctx._dtype = msadapter.get_autocast_dtype(device_type)  # pylint: disable=protected-access
        enabled = msadapter.is_autocast_enabled(device_type)
        ctx._fwd_used_autocast = cast_inputs is None and enabled  # pylint: disable=protected-access
        if cast_inputs is None or not enabled:
            return fwd(*args, **kwargs)
        with autocast(device_type=device_type, enabled=False):
            return fwd(
                *_cast(args, device_type, cast_inputs),
                **_cast(kwargs, device_type, cast_inputs),
            )

    return decorate_fwd


# Autograd ensures incoming gradients are the same type as forward outputs.  Allowing a separate
# cast_inputs argument on custom_bwd is unnecessary and could cause errors if it doesn't match
# cast_inputs supplied to custom_fwd.
def custom_bwd(bwd=None, *, device_type: str):
    """Create a helper decorator for backward methods of custom autograd functions.

    Autograd functions are subclasses of :class:`msadapter.autograd.Function`.
    Use ``@custom_bwd(device_type="npu")`` with ``@custom_fwd(device_type="npu")``
    to run ``backward`` with the same autocast state as ``forward``.
    See the :ref:`example page<amp-custom-examples>` for more detail.

    Args:
        device_type(str):  Device type to use. 'cuda', 'cpu', 'xpu' and so on.
            The type is the same as the `type` attribute of a :class:`msadapter.device`.
            Thus, you may obtain the device type of a tensor using `Tensor.device.type`.
    """

    if bwd is None:
        return functools.partial(custom_bwd, device_type=device_type)

    @functools.wraps(bwd)
    def decorate_bwd(*args, **kwargs):
        ctx = args[0]
        with autocast(
            device_type=device_type,
            enabled=ctx._fwd_used_autocast,  # pylint: disable=protected-access
            dtype=ctx._dtype,  # pylint: disable=protected-access
        ):
            return bwd(*args, **kwargs)

    return decorate_bwd
