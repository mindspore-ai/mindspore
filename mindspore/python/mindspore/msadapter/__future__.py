"""Conversion switches mirroring ``torch.__future__``.

Both switches are process-global and are only recorded. ``nn.Module._apply`` already
writes converted data through ``param.data``, which keeps the parameter object and its
tensor subclass alive, so the ``swap`` guarantee needs no extra work. ``overwrite`` is
not implemented: rebinding parameters would drop that subclass state.

The four functions mirror ``torch/__future__.py``; the upstream BSD-3-Clause license is
kept in ``msadapter/LICENSE``.
"""

_overwrite_module_params_on_conversion = False
_swap_module_params_on_conversion = False


def set_overwrite_module_params_on_conversion(value):
    """
    Records whether conversion should replace parameter objects. Not acted upon.

    Args:
        value (bool): Whether parameter objects should be replaced.
    """
    global _overwrite_module_params_on_conversion
    _overwrite_module_params_on_conversion = value


def get_overwrite_module_params_on_conversion():
    """Returns the recorded overwrite switch. Defaults to ``False``."""
    return _overwrite_module_params_on_conversion


def set_swap_module_params_on_conversion(value):
    """
    Records whether conversion must keep parameter objects alive. ``Module._apply``
    already does so by writing through ``param.data``.

    Args:
        value (bool): Whether parameter objects must be kept.
    """
    global _swap_module_params_on_conversion
    _swap_module_params_on_conversion = value


def get_swap_module_params_on_conversion():
    """Returns the recorded swap switch. Defaults to ``False``."""
    return _swap_module_params_on_conversion
