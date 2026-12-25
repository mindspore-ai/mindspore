"""core ops like torch funcional api"""
from msadapter.ops import (optim, array, blas, comparison, pointwise, creation, random, reduction, other as _other_ops,
                           tensor as _tensor_ops, spectral, _inner, comm_func, prim)
from msadapter._ms_dispatch_bridge import _TO_COPY
from msadapter._ops import OpOverloadPacket
from mindspore.ops.auto_generate import sigmoid_grad_op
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
from ._promotion import promote_types
from .comm_func import *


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


# Dispatch handlers compare overloads by identity and use them as dictionary keys.
_ATEN_IMPLS = {
    "sigmoid_backward": _AtenOp("sigmoid_backward", _aten_sigmoid_backward),
    "_to_copy": OpOverloadPacket(_TO_COPY),
}


class _AtenNamespace:
    def __getattr__(self, name):
        op = _ATEN_IMPLS.get(name)
        return op if op is not None else _AtenOp(name)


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
