"""Logging helpers used by distributed modules."""
from functools import lru_cache


@lru_cache(maxsize=None)
def warning_once(logger_obj, *args, **kwargs):
    """Emit a warning once for each distinct, hashable set of call arguments."""
    logger_obj.warning(*args, **kwargs)
