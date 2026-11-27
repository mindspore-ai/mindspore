"""core ops like torch funcional api"""
from . import optim, array, blas, comparison, pointwise, creation, random, reduction, other, \
    tensor, spectral, _inner, comm_func
from .array import *
from .blas import *
from .comparison import *
from .pointwise import *
from .creation import *
from .random import *
from .reduction import *
from .other import *
from .tensor import *
from .spectral import *
from ._inner import *
from .comm_func import *


class _C:
    def __init__(self):
        pass


def load_library(lib_path):
    raise ImportError('not support import any ops for now.')


class _AtenOp:
    def __init__(self, name):
        self._name = name

    def __call__(self, *args, **kwargs):
        raise NotImplementedError(f"aten.{self._name} is not implemented in msadapter")

    @property
    def default(self):
        return self


class _AtenNamespace:
    def __getattr__(self, name):
        return _AtenOp(name)


aten = _AtenNamespace()


__all__ = []
__all__.extend(_inner.__all__)
__all__.extend(array.__all__)
__all__.extend(blas.__all__)
__all__.extend(comparison.__all__)
__all__.extend(creation.__all__)
__all__.extend(pointwise.__all__)
__all__.extend(random.__all__)
__all__.extend(reduction.__all__)
__all__.extend(spectral.__all__)
__all__.extend(tensor.__all__)
__all__.extend(other.__all__)


class vllm():
    def __init__(self):
        pass

    def dequant_mxfp4():
        pass

    def quant_dequant_mxfp4():
        pass
