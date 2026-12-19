"""Import-parity mirror of ``torch._subclasses``: names only, nothing executable."""

from .fake_tensor import FakeTensor, FakeTensorMode
from .functional_tensor import FunctionalTensor

__all__ = ["FakeTensor", "FakeTensorMode", "FunctionalTensor"]
