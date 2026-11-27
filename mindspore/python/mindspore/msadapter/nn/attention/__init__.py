from contextlib import contextmanager
from enum import IntEnum

from .bias import CausalBias, CausalVariant, causal_upper_left, causal_lower_right
from . import flex_attention


class SDPBackend(IntEnum):
    ERROR = 0
    MATH = 1
    FLASH_ATTENTION = 2
    EFFICIENT_ATTENTION = 3
    CUDNN_ATTENTION = 4


@contextmanager
def sdpa_kernel(backends, set_priority=False):
    if isinstance(backends, SDPBackend):
        backends = [backends]
    yield {}


__all__ = [
    'SDPBackend',
    'sdpa_kernel',
    'CausalBias',
    'CausalVariant',
    'causal_upper_left',
    'causal_lower_right',
    'flex_attention',
]
