"""Mutable tensor type registry used by foreach callers."""
from msadapter import Tensor

_foreach_supported_types = [Tensor]
