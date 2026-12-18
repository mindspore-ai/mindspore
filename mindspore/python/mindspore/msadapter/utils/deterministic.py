"""Torch-compatible ``torch.utils.deterministic`` module (N17).

``torch.utils.deterministic.fill_uninitialized_memory`` is a process-wide
switch with torch semantics: when deterministic algorithms are enabled,
empty-like factories fill uninitialized memory with NaN (floating point and
complex), ``True`` (bool) or the maximum representable value (integers), and
setting the switch to ``False`` skips that fill.

MindSpore owns the switch and the fill implementation on the empty pyboost
path (``DeviceManagerConf``). This module exposes the same read/write attribute
through the MsAdapter frontend, so code such as HyperParallel's
``init_empty_weights`` can save, disable and restore it.
"""

import sys
import types

_DEFAULT_FILL_UNINITIALIZED_MEMORY = True

try:
    # Available in every build that registers the device manager configuration.
    from mindspore._c_expression import DeviceManagerConf as _DeviceManagerConf
except ImportError:  # pragma: no cover - depends on the build target
    _DeviceManagerConf = None

_fallback_fill_uninitialized_memory = _DEFAULT_FILL_UNINITIALIZED_MEMORY


def _as_switch(value):
    """Convert a torch-style module switch with Python truthiness.

    torch's switch is a process-wide boolean read by the C++ factory; it does
    not run an ``isinstance(value, bool)`` check.  Converting here the same way
    ``PyObject_IsTrue`` (and therefore pybind's ``bool`` caster) does keeps
    assignments such as ``2`` or ``"x"`` working instead of raising TypeError.
    Objects with ambiguous truthiness still raise, exactly as they do in torch.
    """
    return bool(value)


def _conf():
    """Return the MindSpore configuration object, or ``None`` without one."""
    if _DeviceManagerConf is None:
        return None
    instance = _DeviceManagerConf.get_instance()
    if (instance is None or not hasattr(instance, "fill_uninitialized_memory")
            or not hasattr(instance, "set_fill_uninitialized_memory")):
        # The getter and setter are separate pybind methods; a partial binding
        # cannot honour the read/write contract, so use the process-local value.
        return None
    return instance


class _DeterministicModule(types.ModuleType):
    """Module type that forwards the switch to the MindSpore global config."""

    @property
    def fill_uninitialized_memory(self):
        """Whether empty-like factories fill uninitialized memory."""
        conf = _conf()
        if conf is None:
            return _fallback_fill_uninitialized_memory
        return bool(conf.fill_uninitialized_memory())

    @fill_uninitialized_memory.setter
    def fill_uninitialized_memory(self, value):
        """Set the process-wide switch, converting values with Python truthiness."""
        # pylint: disable=global-statement
        global _fallback_fill_uninitialized_memory
        enabled = _as_switch(value)
        conf = _conf()
        if conf is None:
            _fallback_fill_uninitialized_memory = enabled
            return
        conf.set_fill_uninitialized_memory(enabled)


# Keep the executing module object (and therefore its globals) while adding the
# property: replacing it in sys.modules would orphan the patched bindings.
sys.modules[__name__].__class__ = _DeterministicModule
