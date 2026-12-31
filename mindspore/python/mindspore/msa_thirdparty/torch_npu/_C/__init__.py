"""Compatibility bindings for torch_npu."""

from msadapter.cuda import config as _config
from ._distributed_c10d import ProcessGroupHCCL


def _npu_getOption(name):
    """Return an encoded Ascend option, or None for an unknown option."""
    if not isinstance(name, (str, bytes)):
        raise RuntimeError("option_type must be a string")
    if name in ("ALLOW_INTERNAL_FORMAT", b"ALLOW_INTERNAL_FORMAT"):
        return b"enable" if _config.allow_internal_format else b"disable"
    return None
