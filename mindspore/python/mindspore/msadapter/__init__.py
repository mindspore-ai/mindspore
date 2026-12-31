# Copyright 2024-2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""core module"""
__version__ = "0.8.0"

import os
import sys
import builtins as _builtins
import importlib.abc
import importlib.machinery
import importlib.metadata
from enum import IntEnum
from typing import Optional, Union

def _running_with_deploy():
    return False

# Keep the legacy deployment hook available before importing Core.
# pylint: disable=wrong-import-position
import mindspore
from mindspore import _op_plugin
from mindspore import context
from mindspore._c_expression import MSContext # pylint: disable=no-name-in-module, import-error
# pylint: enable=wrong-import-position


def compiled_with_cxx11_abi():
    """Report whether the MindSpore runtime behind MSAdapter uses the libstdc++ C++11 ABI."""
    return mindspore.compiled_with_cxx11_abi()


class _MSAdapterNamespaceAlias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Share canonical MSA submodules with imports through MindSpore's namespace."""

    def __init__(self, module=None):
        self._module = module
        self._spec = module.__spec__ if module is not None else None

    def find_spec(self, fullname, path=None, target=None):
        del path, target
        if not fullname.startswith("mindspore.msadapter."):
            return None
        module = importlib.import_module(fullname[len("mindspore."):])
        return importlib.machinery.ModuleSpec(
            fullname, type(self)(module), is_package=hasattr(module, "__path__")
        )

    def create_module(self, spec):
        return self._module

    def exec_module(self, module):
        # Import machinery assigns the alias spec; retain the canonical loader.
        module.__spec__ = self._spec

    def module_repr(self, module):
        """Support the legacy Loader interface used before Python 3.12."""
        return f"<module {module.__name__!r}>"


def _setup_package_imports():
    """Expose the copied frontend without adding MindSpore itself to sys.path."""
    module = sys.modules[__name__]
    for name in ("msadapter", "mindspore.msadapter"):
        existing = sys.modules.get(name)
        if existing is not None and existing is not module:
            raise ImportError("Another MSAdapter is already imported; start a new Python process.")

    package_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    compatibility_path = os.path.join(package_root, "msa_thirdparty")
    # The wheel's top-level msadapter alias shares MindSpore's compatibility packages.
    if not os.path.isdir(compatibility_path):
        compatibility_path = os.path.join(os.path.dirname(os.path.realpath(mindspore.__file__)), "msa_thirdparty")
    torch_module = sys.modules.get("torch")
    if torch_module is not None:
        torch_file = getattr(torch_module, "__file__", None)
        compatibility_torch = os.path.join(compatibility_path, "torch", "__init__.py")
        if torch_file is None or os.path.realpath(torch_file) != os.path.realpath(compatibility_torch):
            raise RuntimeError("Import mindspore.msadapter before torch; start a new Python process.")

    sys.modules["msadapter"] = module
    sys.modules["mindspore.msadapter"] = module
    mindspore.msadapter = module
    # Existing absolute and relative imports must use one canonical namespace.
    module.__name__ = "msadapter"
    module.__package__ = "msadapter"
    if compatibility_path not in sys.path:
        sys.path.insert(0, compatibility_path)
    sys.meta_path.insert(0, _MSAdapterNamespaceAlias())


_setup_package_imports()
_op_plugin.initialize()

# MindSpore's runtime is already loaded when this namespace is imported.
# Enable native device dispatch before initializing any Adapter operators.
if os.environ.get('MS_DEV_DISABLE_AUTO_H2D') not in ('1', '2', '3'):
    os.environ['MS_DEV_DISABLE_AUTO_H2D'] = '1'
from mindspore._c_expression import _set_dispatch_mode  # pylint: disable=wrong-import-position
_set_dispatch_mode(int(os.environ['MS_DEV_DISABLE_AUTO_H2D']))

os.environ['RANK'] = os.getenv('RANK_ID', '0')
os.environ['WORLD_SIZE'] = os.getenv('MS_WORKER_NUM', '1')


class memory_format(IntEnum):
    preserve_format = 0
    contiguous_format = 1
    channels_last = 2
    channels_last_3d = 3


preserve_format = memory_format.preserve_format
legacy_contiguous_format = contiguous_format = memory_format.contiguous_format
channels_last = memory_format.channels_last
channels_last_3d = memory_format.channels_last_3d

# Canonical package registration and Torch proxy activation must precede these exports.
# pylint: disable=wrong-import-position,wrong-import-order
from mindspore.runtime import Stream
from mindspore.mint import _foreach_lerp as _mint_foreach_lerp, _foreach_lerp_ as _mint_foreach_lerp_
from mindspore.ops.function import nn_func
from mindspore.ops import auto_generate as gen
from mindspore._c_expression import run_backward
from mindspore._c_expression.typing import Type as dtype
from ._device import _device_target_and_index, _parse_device
from mindspore import Tensor, Generator as msGenerator
from mindspore.common.api import _pynative_executor
from msadapter.configs import MS28
_pynative_executor.set_grad_flag(True)
from .proxy import enable_torch_proxy
enable_torch_proxy()

import msadapter
from msadapter._dtypes import *
from msadapter._layout import *
from msadapter.linalg import *
from msadapter._C.size import Size
from msadapter import _tensor
from msadapter.types import Device, device
from msadapter import overrides

class Generator(msGenerator):
    """Torch-compatible generator initialized through the Core operator API."""

    def __init__(self, device='cpu'):  # pylint: disable=redefined-outer-name
        # Core resolves an omitted index from the execution context even before set_device().
        target, index = _parse_device(device)
        super().__init__(target if index is None else f"{target}:{index}")
        # Explicit torch generators start at c10::default_rng_seed_val, independently of manual_seed().
        self.manual_seed(67280421310721)


# torch.default_generator is the CPU default generator, so the RNG entry points below
# must be published before any submodule imports them.
from msadapter.random import default_generator, get_rng_state, initial_seed, manual_seed, seed, set_rng_state


dtype = Type
Event = None
_tensor_classes: set[type["msadapter.Tensor"]] = set()

from msadapter.ops import *
from msadapter.ops.tensor import create_tensor_on_device
from msadapter._C.typed_tensor import *
from msadapter._C import is_grad_enabled, read_vitals, set_vital, vitals_enabled
from msadapter.storage import UntypedStorage
from msadapter.serialization import load, save
from msadapter.amp import autocast, GradScaler
from msadapter import amp, random, serialization,  utils, jit
from msadapter import optim, ops, nn, distributions, cuda, distributed, multiprocessing, accelerator
from msadapter.autograd import no_grad, enable_grad, inference_mode, set_grad_enabled
from msadapter._bind import get_default_dtype, set_default_dtype, iinfo, finfo
from msadapter._checks import _check, _check_is_size
from msadapter import backends, _dynamo, _inductor, _jit_internal, profiler, version, fx
# torch imports torch.__future__ eagerly so "torch.__future__" always resolves; do the same.
from msadapter import __future__  # pylint: disable=unused-import
from msadapter import _ops
from msadapter.nn.functional import log_softmax, layer_norm
from msadapter import compiler
# pylint: enable=wrong-import-position,wrong-import-order
_disable_dynamo = _dynamo.disable


def _check_foreach_lerp_lengths(input, tensors1, weight):
    """Align foreach_lerp sequence length errors with PyTorch RuntimeError."""
    if not isinstance(input, (list, tuple)) or not isinstance(tensors1, (list, tuple)):
        return
    if len(input) != len(tensors1):
        raise RuntimeError(
            f"Tensor lists must have the same number of tensors, got {len(input)} and {len(tensors1)}")
    if isinstance(weight, (list, tuple)) and len(input) != len(weight):
        raise RuntimeError(
            f"Tensor lists must have the same number of tensors, got {len(input)} and {len(weight)}")


def _foreach_lerp(input, tensors1, weight):
    _check_foreach_lerp_lengths(input, tensors1, weight)
    return _mint_foreach_lerp(input, tensors1, weight)


def _foreach_lerp_(input, tensors1, weight):
    _check_foreach_lerp_lengths(input, tensors1, weight)
    return _mint_foreach_lerp_(input, tensors1, weight)


_foreach_lerp.__doc__ = _mint_foreach_lerp.__doc__
_foreach_lerp_.__doc__ = _mint_foreach_lerp_.__doc__

# Clipping must use the native batched reduction and scaling together.
if hasattr(mindspore.mint, "_foreach_norm"):
    _foreach_norm = getattr(mindspore.mint, "_foreach_norm")
if hasattr(mindspore.mint, "_foreach_mul_"):
    _foreach_mul_ = getattr(mindspore.mint, "_foreach_mul_")

long = int64
int = int32
float = float32
bool = bool_
cfloat = complex64
cdouble = complex128

npu = cuda
Ascend = cuda
cpu = cuda

AUTO_CAST_DTYE = {
    'cuda': msadapter.bfloat16,
    'cpu': msadapter.bfloat16,
    'npu': msadapter.float16,
    'Ascend': msadapter.float16
}

AUTO_CAST_ENABLED = {
    'cuda': False,
    'cpu': False,
    'npu': False,
    'Ascend': False
}

AUTO_CAST_CACHE_ENABLED = True


def get_default_device():
    """Return the device selected by the current PyNative device context."""
    current = mindspore.get_current_device()
    target = current.device_target.lower()
    if target == "ascend":
        return device("npu", current.device_id)
    return device(target)


def tensor(data, dtype=None, device=None, requires_grad=False, pin_memory=False):  # pylint: disable=redefined-outer-name
    """Create a tensor from data, optionally on the specified device."""
    if device is None:
        out = Tensor(data, dtype=dtype)
    else:
        target, index = _device_target_and_index(device)
        if target == "Ascend":
            # Device selection is shared by PyNative threads; do not enter this scope concurrently.
            with cuda.device(index):
                out = create_tensor_on_device(data, dtype, device).detach()
        else:
            out = create_tensor_on_device(data, dtype, device)
    out.requires_grad = requires_grad
    return out


def relu_(data: msadapter.Tensor):
    return nn_func.relu_(data)

def is_same_size(tensor1: Tensor, tensor2: Tensor) -> bool:
    return tensor1.size() == tensor2.size()

def is_inference(input):  # pylint: disable=redefined-builtin
    """Return whether ``input`` is an inference tensor."""
    return input.is_inference()

def sym_min(a, b):
    """Return the smaller of two values, delegating symbolic inputs when supported."""
    if hasattr(a, "__sym_min__"):
        return a.__sym_min__(b)
    if hasattr(b, "__sym_min__"):
        return b.__sym_min__(a)
    result = _builtins.min(a, b)
    return _builtins.float(result) if isinstance(a, _builtins.float) or isinstance(b, _builtins.float) else result

def sym_max(a, b):
    """Return the larger of two values, delegating symbolic inputs when supported."""
    if hasattr(a, "__sym_max__"):
        return a.__sym_max__(b)
    if hasattr(b, "__sym_max__"):
        return b.__sym_max__(a)
    result = _builtins.max(a, b)
    return _builtins.float(result) if isinstance(a, _builtins.float) or isinstance(b, _builtins.float) else result

def use_deterministic_algorithms(deterministic: bool, warn_only: bool=False):
    mindspore.set_deterministic(deterministic)

def is_deterministic_algorithms_warn_only_enabled():
    return False

def are_deterministic_algorithms_enabled():
    return (os.environ.get("TE_PARALLEL_COMPILER", 'false') == "1"
            and os.environ.get("HCCL_DETERMINISTIC", 'false') == "true")

def set_autocast_dtype(device_type, dtype):  # pylint: disable=redefined-outer-name
    # pylint: disable-next=consider-iterating-dictionary
    assert device_type in AUTO_CAST_DTYE.keys(), f'{device_type} is not in {AUTO_CAST_DTYE.keys()}'
    AUTO_CAST_DTYE[device_type] = dtype

def get_autocast_dtype(device_type):
    return AUTO_CAST_DTYE[device_type]

def is_autocast_enabled(device_type):
    return AUTO_CAST_ENABLED[device_type]

def set_autocast_enabled(device_type, enabled):
    # pylint: disable-next=consider-iterating-dictionary
    assert device_type in AUTO_CAST_ENABLED.keys(), f'{device_type} is not in {AUTO_CAST_ENABLED.keys()}'
    AUTO_CAST_ENABLED[device_type] = enabled

def is_autocast_cache_enabled():
    return AUTO_CAST_CACHE_ENABLED

def set_autocast_cache_enabled(enabled):
    AUTO_CAST_CACHE_ENABLED = enabled  # pylint: disable=unused-variable,redefined-outer-name

def compile(fn=None, *args, **kwargs):  # pylint: disable=keyword-arg-before-vararg
    def wrap_func(fn):
        return fn
    if fn is not None:
        return wrap_func(fn)
    return wrap_func

def inplace_apply_func(tensor_list, inv_scale):
    for idx, _ in enumerate(tensor_list):
        # pylint: disable-next=unnecessary-list-index-lookup
        tensor_list[idx].copy_(ops.mul(tensor_list[idx], inv_scale))

def _amp_foreach_non_finite_check_and_unscale_(main_grads, found_inf, inv_scale):
    """Accumulate overflow across gradients and dtype buckets on the same device."""
    overflow = found_inf != 0
    for grad in main_grads:
        overflow = ops.logical_or(overflow, ops.logical_not(ops.isfinite(grad).all()))
    found_inf.copy_(overflow.to(dtype=found_inf.dtype))
    inplace_apply_func(main_grads, inv_scale)


def _amp_update_scale_(scale, growth_tracker, found_inf, growth_factor, backoff_factor, growth_interval):
    """Back off after a skipped step, or grow after consecutive finite steps."""
    overflow = found_inf != 0
    next_tracker = growth_tracker + 1
    grow = next_tracker == growth_interval
    candidate = scale * growth_factor
    grown = ops.where(ops.logical_and(grow, ops.isfinite(candidate)), candidate, scale)
    scale.copy_(ops.where(overflow, scale * backoff_factor, grown))
    reset = ops.logical_or(overflow, grow)
    growth_tracker.copy_(ops.where(reset, ops.zeros_like(growth_tracker), next_tracker))
    return scale


def get_num_threads():
    return os.cpu_count()

def set_num_threads(thread_num):
    pass

def svd_lowrank():
    pass

def _register_device_module(device_type, module):
    r"""Register an external runtime module of the specific :attr:`device_type`
    supported by msadapter.
    After the :attr:`module` is registered correctly, the user can refer
    the external runtime module as part of torch with attribute msadapter.xxx.
    """
    # Make sure the device_type represent a supported device type for msadapter.
    # device_type = msadapter.device(device_type)
    m = sys.modules[__name__]
    if hasattr(m, device_type):
        raise RuntimeError(
            f"The runtime module of '{device_type}' has already been registered with '{getattr(m, device_type)}'")
    setattr(m, device_type, module)
    torch_module_name = '.'.join([__name__, device_type])
    sys.modules[torch_module_name] = module

def set_printoptions(precision):
    pass

def get_device(tensor: msadapter.Tensor = None):  # pylint: disable=redefined-outer-name
    return mindspore.get_current_device().device_id

def get_device_module(device: Optional[Union[Device, str]] = None):  # pylint: disable=redefined-outer-name
    """
    Returns the module associated with a given device(e.g., msadapter.device('cuda'), "mtia:0", "xpu", ...).
    If no device is given, return the module for the current accelerator or CPU if none is present.
    """
    if isinstance(device, msadapter.device):
        device_module_name = device.type
    elif isinstance(device, str):
        device_module_name = msadapter.device(device).type
    elif device is None:
        device_module_name = 'cuda'
    else:
        raise RuntimeError(f"Invalid value of device '{device}', expect msadapter.device, str, or None")
    if device_module_name != 'cuda':
        raise RuntimeError(
            f"Device '{device_module_name}' does not have a corresponding module "
            f"registered as 'msadapter.{device_module_name}'.")
    return cuda

def is_warn_always_enabled(*args, **kwargs):
    return False

def set_warn_always(*args, **kwargs):
    pass

def is_anomaly_enabled():
    return False

def is_anomaly_check_nan_enabled():
    return False

def set_anomaly_enabled(*args, **kwargs):
    pass


def _get_adamw_op():
    """Lazily create and cache the MindSpore AdamW primitive."""
    if not hasattr(_get_adamw_op, "op"):
        _get_adamw_op.op = gen.AdamW()
    return _get_adamw_op.op


def npu_apply_fused_adamw_v2(param: Tensor,
                             grad: Tensor,
                             exp_avg: Tensor,
                             exp_avg_sq: Tensor,
                             max_exp_avg_sq: Tensor,
                             state_step: Tensor,
                             lr: float = 1e-3,
                             beta1: float = 0.9,
                             beta2: float = 0.999,
                             weight_decay: float = 0.0,
                             eps: float = 1e-8,
                             amsgrad: bool = False,
                             maximize: bool = False,
                             ):
    """Apply the MindSpore AdamW operator to the supplied state tensors."""
    success = True
    state_step = state_step - 1
    if max_exp_avg_sq is None:
        max_exp_avg_sq = exp_avg_sq
    _get_adamw_op()(param, exp_avg, exp_avg_sq, max_exp_avg_sq, grad, state_step,
                    lr, beta1, beta2, weight_decay, eps, amsgrad, maximize)
    return success

def _softmax_backward_data(grad_output, output, dim, input_dtype):
    return grad_output

def _fused_adamw_(
    params=None,
    grads=None,
    exp_avgs=None,
    exp_avg_sqs=None,
    max_exp_avg_sqs=None,
    state_steps=None,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    weight_decay: float,
    eps: float,
    amsgrad: bool,
    maximize: bool,
    grad_scale=None,
    found_inf=None
):
    """Apply fused AdamW to each parameter and its corresponding states."""
    if _builtins.any(items is None for items in (params, grads, exp_avgs, exp_avg_sqs, state_steps)):
        raise ValueError(
            "_fused_adamw_ expects non-None sequences for params, grads, exp_avgs, exp_avg_sqs, and state_steps"
        )
    num_params = len(params)
    if _builtins.any(len(items) != num_params for items in (grads, exp_avgs, exp_avg_sqs, state_steps)):
        raise ValueError("the size of tensor list should be same.")
    if amsgrad and (max_exp_avg_sqs is None or len(max_exp_avg_sqs) != num_params):
        raise ValueError("amsgrad=True requires max_exp_avg_sqs to have the same length as params")
    if num_params == 0:
        return
    max_exp_avg_sq_iter = max_exp_avg_sqs if amsgrad else (None,) * num_params
    for param, grad, exp_avg, exp_avg_sq, max_exp_avg_sq, state_step in zip(
        params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sq_iter, state_steps
    ):
        if grad is None:
            continue
        npu_apply_fused_adamw_v2(
            param, grad, exp_avg, exp_avg_sq, max_exp_avg_sq, state_step,
            lr, beta1, beta2, weight_decay, eps, amsgrad, maximize,
        )


if not hasattr(cuda, 'CUDAGraph'):
    cuda.CUDAGraph = type('CUDAGraph', (), {})


# =========== Fix: 批量补齐transformers 新版所需的torch.library 符号 =======================
# transformers >= 4.49 在 intergations/moe.py 顶层直接调用多个torch.library.* 函数，
# msadapter.library 未实现这些符号导致导入失败。
# Megatron-LM 训练不走 transformers MoE/FP8 路径，此处全部注入 no-op 占位符。
import msadapter.library as _ms_library  # pylint: disable=wrong-import-position,wrong-import-order

_NOOP_LIBRARY_ATTRS = [
    'custom_op',
    'register_autograd',
    'register_fake',
    'register_kernel',
    'infer_schema',
    'impl_abstract',
]

def _make_noop_decorator(*args, **kwargs):
    """返回一个 no-op 装饰器，兼容 @torch.library.xxx(...) 和 torch.library.xxx(fn) 两种用法"""
    if len(args) == 1 and callable(args[0]) and not kwargs:
        # 无参装饰器形式： @torch.library.register_fake
        return args[0]
    # 有参装饰器形式： @torch.library.custom_op("ns:name", ...)
    def decorator(fn):
        return fn
    return decorator

for _attr in _NOOP_LIBRARY_ATTRS:
    if not hasattr(_ms_library, _attr):
        setattr(_ms_library, _attr, _make_noop_decorator)

# 确保 library 被视为package, 防止子模块导入报错
if not hasattr(_ms_library, '__path__'):
    _ms_library.__path__ = []
#=============================================================================================


# =================== Fix: 批量补齐 transformers 新版 FP8 相关缺失符号（临时过渡）============
import msadapter as _ms  # pylint: disable=wrong-import-position,wrong-import-order,reimported

# FP8 dtype 占位符（mindspore 不支持这些 dtype，仅作导入通过用）
_FP8_DTYPES = [
    'float8_e8m0fnu',
    'float8_e4m3fn',
    'float8_e5m2',
    'float8_e4m3fnuz',
    'float8_e5m2fnuz',
]

class _FakeFP8Dtype:
    """No-op FP8 dtype placeholder."""
    def __init__(self, name):
        self._name = name
    def __repr__(self):
        return f'torch.{self._name}'
    def __eq__(self, other):
        return isinstance(other, _FakeFP8Dtype) and self._name == other._name
    def __hash__(self):
        return hash(self._name)

for _dt in _FP8_DTYPES:
    if not hasattr(_ms, _dt):
        setattr(_ms, _dt, _FakeFP8Dtype(_dt))
#============================================================================================
