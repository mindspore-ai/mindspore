"""core ops like torch funcional api"""
import importlib

from msadapter.ops import (optim, array, blas, comparison, pointwise, creation, random, reduction, other as _other_ops,
                           tensor as _tensor_ops, spectral, _inner, comm_func, prim)
from msadapter._ms_dispatch_bridge import _TO_COPY
from msadapter._ops import OpOverloadPacket
from mindspore.ops.auto_generate import sigmoid_grad_op
from .array import *
from .blas import *
from .comparison import *
from .comparison import _topk_op
from .pointwise import *
from .creation import *
from .random import *
from .reduction import *
from .other import *
from .tensor import *
from .spectral import *
from ._inner import *
from ._promotion import promote_types
from .comm_func import *


def __getattr__(name):
    """Load functional collective namespaces on demand to avoid import cycles."""
    if name == "_c10d_functional":
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class _C:
    def __init__(self):
        pass


def load_library(lib_path):
    raise ImportError('not support import any ops for now.')


class _AtenOp:
    """Stub for an aten operator entry in the msadapter aten namespace."""

    def __init__(self, name, impl=None):
        self._name = name
        self._impl = impl

    def __call__(self, *args, **kwargs):
        if self._impl is None:
            raise NotImplementedError(f"aten.{self._name} is not implemented in msadapter")
        return self._impl(*args, **kwargs)

    @property
    def default(self):
        return self


def _aten_sigmoid_backward(grad_output, output):
    """Compute aten.sigmoid_backward via the native SigmoidGrad op."""
    return sigmoid_grad_op(output, grad_output)


_ATEN_IMPLS = {
    "sigmoid_backward": _aten_sigmoid_backward,
}


class _AtenNamespace:
    topk = _topk_op
    _to_copy = OpOverloadPacket(_TO_COPY)

    def __getattr__(self, name):
        return _AtenOp(name, _ATEN_IMPLS.get(name))


aten = _AtenNamespace()


__all__ = ['promote_types']
__all__.extend(_inner.__all__)
__all__.extend(array.__all__)
__all__.extend(blas.__all__)
__all__.extend(comparison.__all__)
__all__.extend(creation.__all__)
__all__.extend(pointwise.__all__)
__all__.extend(random.__all__)
__all__.extend(reduction.__all__)
__all__.extend(spectral.__all__)
__all__.extend(_tensor_ops.__all__)
__all__.extend(_other_ops.__all__)


class vllm():
    """vllm namespace placeholder for aten compatibility."""
    def __init__(self):
        pass

    @staticmethod
    def dequant_mxfp4():
        pass

    @staticmethod
    def quant_dequant_mxfp4():
        pass
