"""Torch-compatible ``_C`` namespace backed by MindSpore."""

from contextlib import nullcontext
from enum import Enum

import msadapter
from msadapter._C._vitals import read_vitals, set_vital, vitals_enabled  # pylint: disable=unused-import
from msadapter.overrides import (  # pylint: disable=unused-import
    DisableTorchDispatch as _DisableTorchDispatch,
    DisableTorchFunction,
    DisableTorchFunctionSubclass,
)
import mindspore
from mindspore.common.api import _pynative_executor

# === torch._C._FunctionBase name parity ===
# torch._C._FunctionBase is a type object registered on the C++ side, and PyTorch makes
# torch.autograd.Function inherit from it. Upper-layer libraries such as HP reference this
# name in function-signature annotations, which are evaluated when the def executes, so a
# missing name makes the upstream import fail outright. The MindSpore counterpart is the
# C-level FunctionBase (a PyTypeObject carrying Py_TPFLAGS_BASETYPE, with apply as
# METH_CLASS), so only the name is mapped here; torch's autograd semantics are
# intentionally not emulated.
from mindspore._c_expression import FunctionBase as _FunctionBase

# The raw native swap, for subclasses that keep their Python state in place.
from mindspore._c_expression import _swap_tensor_impl  # pylint: disable=unused-import


class DispatchKey(Enum):
    """Dispatch key used when detaching cached checkpoint outputs."""

    ADInplaceOrView = "ADInplaceOrView"  # pylint: disable=invalid-name


def _SetExcludeDispatchKeyGuard(key, excluded):  # pylint: disable=invalid-name
    """Native detach already shares the version counter; no key must be excluded."""
    if key is DispatchKey.ADInplaceOrView and excluded is False:
        return nullcontext()
    raise NotImplementedError("MSAdapter does not support excluding dispatch keys")


class _DeviceMeta(type):
    """Metaclass that forwards ``device`` construction to the canonical ``msadapter.device``."""

    def __call__(cls, *args, **kwargs):
        canonical_device = getattr(msadapter, "device", None)
        if canonical_device is not None and canonical_device is not cls:
            return canonical_device(*args, **kwargs)
        return super().__call__(*args, **kwargs)

    def __instancecheck__(cls, instance):
        canonical_device = getattr(msadapter, "device", None)
        if canonical_device is not None and canonical_device is not cls:
            return isinstance(instance, canonical_device)
        return super().__instancecheck__(instance)


class device(metaclass=_DeviceMeta):
    """Bootstrap shim for torch._C.device-style access.

    After msadapter finishes initialization, constructing ``msadapter._C.device``
    returns the canonical ``msadapter.device`` object to avoid logic drift between
    the two symbols.
    """

    def __init__(self, name, index=None):
        if isinstance(name, device):
            self.type = name.type
            self.index = name.index
            return
        if index is not None:
            self.type = name
            self.index = index
            return
        names = name.split(":")
        if len(names) == 1:
            self.type = names[0]
            self.index = None
        elif len(names) == 2:
            self.type = names[0]
            self.index = int(names[1])
        else:
            raise ValueError("Invalid device arguments: %s!" % str(name))

    def __eq__(self, other):
        return str(self) == str(other)

    def __hash__(self):
        return hash(str(self))

    def __str__(self):
        if self.index is not None:
            return f"{self.type}:{self.index}"
        return self.type

    def __repr__(self):
        return f"device(type='{self.type}', index={self.index})"


has_lapack = True
# PyTorch-compatible customer OpBuilder.cxx_args() implementations read
# torch._C._GLIBCXX_USE_CXX11_ABI to select the ABI compiler flag. Keep this
# compatibility metadata aligned with the ABI=1 build being added to MindSpore.
_GLIBCXX_USE_CXX11_ABI = 1


def _jit_set_profiling_executor(mode):
    pass

def _jit_set_profiling_mode(mode):
    pass

def _jit_override_can_fuse_on_cpu(mode):
    pass

def _jit_override_can_fuse_on_gpu(mode):
    pass

def _jit_set_texpr_fuser_enabled(mode):
    pass

def _debug_set_autodiff_subgraph_inlining(mode):
    pass

def _log_api_usage_once(*args, **kwargs):
    pass

def _jit_set_nvfuser_enabled(mode):
    pass

def _get_privateuse1_backend_name():
    return 'Ascend'

def _is_multithreading_enabled():
    return False

def _set_multithreading_enabled(mode):
    pass

def _accelerator_getAccelerator():
    return msadapter.device('cuda')

def _accelerator_setDeviceIndex(device_index):
    mindspore.set_device("Ascend", device_index)

def _accelerator_getStream():
    return mindspore.runtime.current_stream()

def _accelerator_setStream(stream):
    mindspore.runtime.set_cur_stream(stream)

def _accelerator_synchronizeDevice(device_index):
    mindspore.runtime.synchronize()

def _current_autograd_node():
    return None

def is_grad_enabled():
    return _pynative_executor.requires_grad()

def _current_graph_task_id():
    return _pynative_executor.get_current_autodiff_engine_id()

def _disabled_torch_function_impl(cls, func, types, args=(), kwargs=None):
    return NotImplemented
