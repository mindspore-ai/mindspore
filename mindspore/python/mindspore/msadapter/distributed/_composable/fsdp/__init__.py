"""Importable FSDP entry points without eager optional runtime initialization."""
from .fully_shard import fully_shard, _load_implementation

from ._fsdp_api import CPUOffloadPolicy, MixedPrecisionPolicy, OffloadPolicy

# Runtime classes and helpers are resolved by the module's __getattr__.
# pylint: disable=undefined-all-variable
__all__ = ["CPUOffloadPolicy", "MixedPrecisionPolicy", "OffloadPolicy", "FSDPModule",
           "fully_shard", "register_fsdp_forward_method"]
# pylint: enable=undefined-all-variable


def __getattr__(name):
    if name in ("FSDPModule", "register_fsdp_forward_method"):
        value = getattr(_load_implementation(), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
