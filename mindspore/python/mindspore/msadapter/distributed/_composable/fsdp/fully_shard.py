"""Lightweight compatibility module for optional composable FSDP."""
from functools import lru_cache
from importlib import import_module

import msadapter


@lru_cache(maxsize=1)
def _load_implementation():
    # Cache only successful imports; a missing capability may become available later.
    node = getattr(getattr(msadapter, "fx", None), "node", None)
    if not callable(getattr(node, "has_side_effect", None)):
        raise NotImplementedError(
            "MSAdapter composable FSDP requires FX side-effect registration support.")
    return import_module("._fully_shard_impl", __package__)


class _LazyFullyShard:
    """Defer optional FSDP execution without loading it during introspection."""

    __name__ = "fully_shard"

    def __call__(self, *args, **kwargs):
        return _load_implementation().fully_shard(*args, **kwargs)

    def state(self, *args, **kwargs):
        """Query the implementation's composable state on demand."""
        return _load_implementation().fully_shard.state(*args, **kwargs)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(_load_implementation().fully_shard, name)


fully_shard = _LazyFullyShard()


def __getattr__(name):
    if name in ("FSDPModule", "UnshardHandle", "register_fsdp_forward_method"):
        value = getattr(_load_implementation(), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
