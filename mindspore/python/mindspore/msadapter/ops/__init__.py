"""core ops like torch funcional api"""
import importlib
from msadapter.library import _REGISTRY, _call
from msadapter._ops import OpOverload as _OpOverload
from msadapter.ops import optim, array, blas, comparison, pointwise, creation, random, reduction, other, \
    tensor, spectral, _inner, comm_func, prim

from mindspore.ops.auto_generate import sigmoid_grad_op, view as _native_view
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
    if name == "_c10d_functional":
        return importlib.import_module(f"{__name__}.{name}")
    if name.startswith("__"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # The wildcard import from .reduction shadows Python's built-in any().
    for namespace, _ in _REGISTRY:
        if namespace == name:
            return _CustomNamespace(name)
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


class _ViewOp(_OpOverload):
    """Keep a stable overload for dispatch handlers that look up views by identity."""

    __name__ = "view.default"

    @staticmethod
    def name():
        """Return the qualified ATen operator name."""
        return "aten::view"

    @property
    def default(self):
        """Return the default view overload."""
        return self


def _aten_view(source, size):
    """Run the native view op without routing Tensor.view through reshape."""
    return _native_view(source, tuple(size))


class _AtenNamespace:
    topk = _topk_op
    view = _ViewOp("aten.view.default", _aten_view)

    def __getattr__(self, name):
        return _AtenOp(name, _ATEN_IMPLS.get(name))


aten = _AtenNamespace()


class _CustomOperator:
    """Callable handle for one custom operator schema."""

    def __init__(self, namespace, name):
        self._namespace = namespace
        self._name = name

    def __call__(self, *args, **kwargs):
        return _call(self._namespace, self._name, args, kwargs)

    @property
    def default(self):
        return self


_CUSTOM_OPERATORS = {}


class _CustomNamespace:
    """Resolve registered operators by name."""

    def __init__(self, namespace):
        self._namespace = namespace

    def __getattr__(self, name):
        key = (self._namespace, name)
        if key not in _REGISTRY:
            raise AttributeError(f"Operator {self._namespace}::{name} is not registered")
        try:
            return _CUSTOM_OPERATORS[key]
        except KeyError:
            # FX identifies side-effectful operators by the identity of this handle.
            return _CUSTOM_OPERATORS.setdefault(key, _CustomOperator(*key))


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
__all__.extend(tensor.__all__)
__all__.extend(other.__all__)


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
