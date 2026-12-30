"""NPU configuration shared by the MSAdapter and Ascend frontends."""

import sys
import types

try:
    from mindspore._c_expression import AscendOpTuningConf as _AscendOpTuningConf
except ImportError:
    # CPU-only builds do not register the Ascend configuration.
    _AscendOpTuningConf = None

__all__ = ['set_option', 'set_compile_mode']


def set_option(option):
    pass


def set_compile_mode(jit_compile=False):
    pass


class _NpuConfig(types.ModuleType):
    """Forward torch.npu.config assignments without replacing the config module."""

    _allow_without_ascend = False

    @property
    def allow_internal_format(self):
        """Whether Ascend may allocate new tensors in internal formats."""
        if _AscendOpTuningConf is None:
            return self._allow_without_ascend
        return _AscendOpTuningConf.get_instance().allow_internal_format()

    @allow_internal_format.setter
    def allow_internal_format(self, value):
        """Update the process setting without changing any existing storage."""
        enabled = bool(value)
        if _AscendOpTuningConf is None:
            self._allow_without_ascend = enabled
            return
        _AscendOpTuningConf.get_instance().set_allow_internal_format(enabled)


sys.modules[__name__].__class__ = _NpuConfig
