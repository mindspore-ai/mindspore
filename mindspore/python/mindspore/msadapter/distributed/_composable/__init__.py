"""Composable APIs with optional implementations loaded on demand."""
from importlib import import_module

from .contract import _get_registry, contract

# These public exports are resolved by the module's __getattr__.
__all__ = ["checkpoint", "contract", "fully_shard", "replicate"]  # pylint: disable=undefined-all-variable


def __getattr__(name):
    # Optional distributed implementations must not load when a child package
    # is imported only for capability checks.
    modules = {"checkpoint": "checkpoint_activation",
               "fully_shard": "fully_shard", "replicate": "replicate"}
    if name not in modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{modules[name]}", __name__), name)
    globals()[name] = value
    return value
