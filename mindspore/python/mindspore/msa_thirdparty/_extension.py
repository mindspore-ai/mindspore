"""Load the shared, prebuilt MSAdapter third-party bindings on first use."""

from functools import lru_cache
from importlib import import_module


@lru_cache(maxsize=1)
def load_extension():
    """Initialize MindSpore before loading this package's native bindings."""
    import_module("mindspore")
    module_name = f"{__package__}._ms_ops"
    try:
        return import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        raise ImportError(
            "MSAdapter third-party operators require the prebuilt mindspore.msa_thirdparty._ms_ops "
            "extension from an Ascend MindSpore wheel. "
            "For source development, build the msa_thirdparty CMake target and install/package it "
            "with MindSpore before running operators."
        ) from exc
