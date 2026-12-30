# Copyright 2026 Huawei Technologies Co., Ltd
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
"""Bridge MindSpore ``__fallback__``/``__ms_dispatch__`` to MSAdapter Torch protocols."""

import contextlib
import logging
import math
import threading

import msadapter
from .overrides import (
    _base_impl,
    _iter_leaf_args,
    _order_types_by_subclass,
    _protocol_disabled,
    _protocol_impl,
)

try:
    from mindspore._c_expression import _DisableMsDispatchMode
except ImportError:  # pragma: no cover - only used with older MindSpore builds
    _DisableMsDispatchMode = None

try:
    from mindspore._c_expression import NoFallbackGuard
except ImportError:  # pragma: no cover - only used with older MindSpore builds
    NoFallbackGuard = None

try:
    from mindspore._c_expression import OpCall as _OpCall
except ImportError:  # pragma: no cover - only used with older MindSpore builds
    _OpCall = None

try:
    from mindspore.ops import Primitive as _Primitive
except ImportError:  # pragma: no cover - MindSpore always provides Primitive
    _Primitive = None

_LOGGER = logging.getLogger(__name__)


# MSAdapter-visible Torch op name for each MindSpore op class/primitive name.
# The target names match the operators registered by HyperParallel
# (hyper_parallel/core/shard/ops/yaml/*.yaml). In-place MS names used by
# HyperParallel's bypass/partial-validation logic are kept unchanged.
_MS_OP_TO_TORCH = {
    # Elementwise / arithmetic
    "Add": "add",
    "AddExt": "add",
    "Adds": "add",
    "AddScalar": "add",
    "Sub": "sub",
    "SubExt": "sub",
    "SubScalar": "sub",
    "Mul": "mul",
    "Muls": "mul",
    "Div": "div",
    "Divs": "div",
    "RealDiv": "real_div",
    "FloorDiv": "floor_div",
    "FloorDivScalar": "floor_div",
    "FloorDivide": "floor_div",
    "Pow": "pow",
    "PowTensorScalar": "pow",
    "PowScalarTensor": "pow",
    "Remainder": "remainder",
    "RemainderTensorTensor": "remainder",
    "RemainderTensorScalar": "remainder",
    "RemainderScalarTensor": "remainder",
    "Neg": "neg",
    "Abs": "abs",
    "Square": "square",
    "Sqrt": "sqrt",
    "Rsqrt": "rsqrt",
    "Exp": "exp",
    "Log": "log",
    "Sin": "sin",
    "Cos": "cos",
    "Clamp": "clamp",
    "ClampScalar": "clamp",
    "ClampTensor": "clamp",
    "ClampMin": "clamp_min",
    "ReLU": "relu",
    "Gelu": "gelu",
    "GeLU": "gelu",
    "GeluExt": "gelu",
    "SiLU": "silu",
    "Sigmoid": "sigmoid",
    # In-place names are intentionally preserved for HyperParallel's bypass paths.
    "InplaceAddExt": "InplaceAddExt",
    "InplaceAddsExt": "InplaceAddExt",
    "InplaceSubExt": "InplaceSubExt",
    "InplaceSubScalar": "InplaceSubExt",
    "InplaceMul": "InplaceMul",
    "InplaceMuls": "InplaceMul",
    "InplaceDiv": "InplaceDiv",
    "InplaceDivs": "InplaceDiv",
    # Comparisons
    "Equal": "__eq__",
    "EqualExt": "__eq__",
    "NotEqual": "ne",
    "NotEqualExt": "not_equal",
    "Greater": "gt",
    "GreaterEqual": "ge",
    "Less": "lt",
    "LessEqual": "le",
    "LessScalar": "lt",
    "BitwiseAndTensor": "__and__",
    "BitwiseAndScalar": "__and__",
    "BitwiseOrTensor": "__or__",
    "BitwiseOrScalar": "__or__",
    "BitwiseNot": "__invert__",
    "LogicalXor": "logical_xor",
    "IsInf": "isinf",
    "Isin": "isin",
    "IsNan": "isnan",
    # Reductions / sorting
    "SumExt": "sum",
    "MeanExt": "mean",
    "MaxDim": "max",
    "Max": "max",
    "MinDim": "min",
    "Min": "min",
    "ProdExt": "prod",
    "ReduceAll": "all",
    "ArgSort": "argsort",
    "SortExt": "sort",
    "Sort": "sort",
    "TopkExt": "topk",
    "TopK": "topk",
    "Topk": "topk",
    "CumSum": "cumsum",
    "CumsumExt": "cumsum",
    "HistcExt": "histc",
    "Histc": "histc",
    "NonZeroExt": "nonzero",
    # Linear algebra
    "MatMulExt": "matmul",
    "BatchMatMulExt": "matmul",
    "Mm": "matmul",
    "Dense": "linear",
    "Linear": "linear",
    "Outer": "outer",
    # Shape / view / gather
    "Chunk": "chunk",
    "ChunkView": "chunk",
    "SplitTensor": "split",
    "SplitTensorView": "split",
    "Narrow": "narrow",
    "SplitWithSize": "split",
    "SplitWithSizeView": "split",
    "TensorSplit": "tensor_split",
    "Reshape": "reshape",
    "ReshapeExt": "reshape",
    "View": "view",
    "ViewAs": "view",
    "ViewDtype": "view",
    # MS ``Transpose`` is the axis-tuple permute op; ``TransposeExtView``
    # swaps two dimensions.
    "Transpose": "permute",
    "TransposeView": "transpose",
    "TransposeExtView": "transpose",
    "SwapAxes": "transpose",
    "ExpandDims": "unsqueeze",
    "ExpandDimsView": "unsqueeze",
    "Squeeze": "squeeze",
    "Flatten": "flatten",
    "FlattenExt": "flatten",
    "Unflatten": "unflatten",
    "BroadcastTo": "expand",
    "BroadcastToView": "expand",
    "ExpandAs": "expand_as",
    "Concat": "cat",
    "ConcatD": "cat",
    "Stack": "stack",
    "StackExt": "stack",
    "Vstack": "vstack",
    "Repeat": "repeat",
    "RepeatInterleaveInt": "repeat_interleave",
    "RepeatInterleaveTensor": "repeat_interleave",
    "Gather": "gather",
    "GatherD": "gather",
    "Scatter": "scatter",
    "ScatterValue": "scatter",
    "IndexSelect": "index_select",
    "MaskedFill": "masked_fill",
    "MaskedFillScalar": "masked_fill",
    "InplaceMaskedFillScalar": "masked_fill_",
    "InplaceMaskedFillTensor": "masked_fill_",
    "MaskedScatter": "masked_scatter",
    "InplaceMaskedScatter": "masked_scatter",
    "UnstackExtView": "unbind",
    "Unbind": "unbind",
    "GetItem": "__getitem__",
    "SetItem": "__setitem__",
    "SelectExtView": "__getitem__",
    "SliceExtView": "__getitem__",
    "ConstantPadND": "pad",
    "Pad": "pad",
    "PadV3": "pad",
    "Select": "where",
    "SelectV2": "where",
    # Creation / cast / nn
    "Cast": "cast",
    "CastExt": "cast",
    "ToDtype": "cast",
    "ToDevice": "cast",
    "ToOther": "cast",
    "Clone": "clone",
    "Contiguous": "contiguous",
    "EmptyLike": "empty_like",
    "ZerosLike": "zeros_like",
    "Dropout": "dropout",
    "DropoutExt": "dropout",
    "Embedding": "embedding",
    "LayerNorm": "layer_norm",
    "LayerNormExt": "layer_norm",
    "Softmax": "softmax",
    "SoftmaxExt": "softmax",
    "Conv3D": "conv3d",
    "Conv3DExt": "conv3d",
    "NpuRmsNorm": "npu_rms_norm",
    "NpuRotaryMul": "npu_rotary_mul",
    "RotaryPositionEmbedding": "npu_rotary_mul",
    "NpuFusionAttention": "npu_fusion_attention",
}

# Positional schemas used when a ``__torch_dispatch__`` hook forwards keyword
# overrides to MindSpore's positional-only OpFunc wrapper.  These are kept
# explicit because a pybind OpFunc does not expose a Python signature.  The
# defaults describe the Torch-facing call and ``_MISSING`` marks a required
# argument.  A keyword absent from this table is rejected instead of being
# appended in dictionary order.
_MISSING = object()
_TORCH_OP_SCHEMAS = {
    "add": (("input", "other", "alpha"), (_MISSING, _MISSING, 1)),
    "chunk": (("input", "chunks", "dim"), (_MISSING, _MISSING, 0)),
    "linear": (("input", "weight", "bias"), (_MISSING, _MISSING, None)),
    "mean": (("input", "dim", "keepdim", "dtype"), (_MISSING, None, False, None)),
    "prod": (("input", "dim", "keepdim", "dtype"), (_MISSING, None, False, None)),
    "sort": (("input", "dim", "descending", "stable"), (_MISSING, -1, False, False)),
    "sub": (("input", "other", "alpha"), (_MISSING, _MISSING, 1)),
    "sum": (("input", "dim", "keepdim", "dtype"), (_MISSING, None, False, None)),
    "topk": (("input", "k", "dim", "largest", "sorted"),
             (_MISSING, _MISSING, -1, True, True)),
    "unflatten": (("input", "dim", "sizes"), (_MISSING, _MISSING, _MISSING)),
    "npu_fusion_attention": (
        ("query", "key", "value", "head_num", "input_layout", "pse", "padding_mask", "atten_mask",
         "scale", "keep_prob", "pre_tockens", "next_tockens", "inner_precise", "prefix", "actual_seq_qlen",
         "actual_seq_kvlen", "sparse_mode", "gen_mask_parallel", "sync", "softmax_layout", "sink",
         "dropout_mask", "seed", "offset"),
        (_MISSING, _MISSING, _MISSING, _MISSING, _MISSING, None, None, None, 1.0, 1.0, 2147483647,
         2147483647, 0, None, None, None, 0, True, False, None, None, None, 0, 0)),
}

# Keep identity for public functions whose MSAdapter and generated OpFunc
# positional signatures are identical.  Functions with keyword-only Torch
# arguments, such as ``add(alpha=...)``, must use the proxy because the
# generated callback may pass that value positionally.
_TORCH_FUNCTION_IDENTITY_NAMES = frozenset(("linear", "unflatten"))

_BRIDGE_STATE = threading.local()


def get_torch_op_name(ms_op_name):
    """Return the HyperParallel/Torch registry name for a MindSpore op name."""
    if not ms_op_name:
        return None
    return _MS_OP_TO_TORCH.get(ms_op_name)


@contextlib.contextmanager
def _disable_ms_dispatch():
    """Temporarily disable MindSpore tensor-level ms_dispatch."""
    if _DisableMsDispatchMode is None:
        yield
        return
    with _DisableMsDispatchMode():
        yield


@contextlib.contextmanager
def _no_fallback():
    """Temporarily disable MindSpore ``__fallback__`` interception."""
    if NoFallbackGuard is None:
        yield
        return
    with NoFallbackGuard():
        yield


def _in_fallback_handler():
    """Return whether a ``__torch_function__`` hook is currently running."""
    return getattr(_BRIDGE_STATE, "fallback_handler_depth", 0) > 0


def _collect_types(args, kwargs, protocol="__torch_function__"):
    """Return participating types that override the selected Torch protocol."""
    base_impl = _base_impl(protocol)
    result = []
    values = tuple(args) + tuple((kwargs or {}).values())
    for value in values:
        for leaf in _iter_leaf_args(value):
            leaf_type = type(leaf)
            if leaf_type in result:
                continue
            impl = _protocol_impl(leaf_type, protocol)
            if impl is not None and impl is not base_impl:
                result.append(leaf_type)
    return tuple(result)


def _is_internal_module(module):
    """Return whether a class belongs to MindSpore/MSAdapter internals."""
    return module == "msadapter" or module.startswith("msadapter.") \
        or module == "mindspore" or module.startswith("mindspore.")


def _is_internal_torch_function(impl):
    """Avoid dispatching MSAdapter internal parameter hooks through the bridge."""
    module = getattr(impl, "__module__", "")
    return "msadapter" in module and module.split(".")[-2:] == ["nn", "parameter"]


def _unflatten_view_shape(shape, dim, sizes):
    """Infer against the selected dimension, even when a different axis is empty."""
    if not sizes:
        raise RuntimeError("unflatten: sizes must be non-empty")
    if not -len(shape) <= dim < len(shape):
        raise IndexError(f"unflatten: dimension {dim} out of range for a {len(shape)}-D tensor")
    dim %= len(shape)
    sizes = list(sizes)
    if min(sizes) < -1 or sizes.count(-1) > 1:
        raise RuntimeError(f"unflatten: invalid sizes {sizes}")
    length = shape[dim]
    if -1 in sizes:
        index = sizes.index(-1)
        sizes[index] = 1
        known = math.prod(sizes)
        if not known or length % known:
            raise RuntimeError(f"unflatten: cannot infer size for dimension {dim} of length {length}")
        sizes[index] = length // known
    elif math.prod(sizes) != length:
        raise RuntimeError(f"unflatten: sizes {sizes} do not match dimension {dim} of length {length}")
    return [*shape[:dim], *sizes, *shape[dim + 1:]]


class _TorchOpProxy:
    """Torch-style callable proxy for a MindSpore op callback.

    HyperParallel resolves distributed ops by name and invokes the callable with
    local tensors. ``__name__`` exposes the Torch op name while ``__call__``
    forwards to the original MindSpore callback.

    API overloads accept the forwarded keywords unchanged. Generated PyBoost
    callbacks and OpFuncs instead require positional arguments in schema order.
    """

    __slots__ = (
        "_op",
        "_schema_arg_count",
        "_outer_prefix",
        "_outer_is_list",
        "_original_args",
        "_fallback_mode",
        "_accepts_kwargs",
        "_torch_function",
        "__name__",
        "name",
    )

    def __init__(self, op, torch_name, schema_arg_count=None,
                 outer_prefix=None, original_args=(), fallback_mode=False,
                 outer_is_list=False, accepts_kwargs=False):
        self._op = op
        self._schema_arg_count = schema_arg_count
        self._outer_prefix = outer_prefix
        self._outer_is_list = outer_is_list
        self._original_args = tuple(original_args)
        self._fallback_mode = fallback_mode
        self._accepts_kwargs = accepts_kwargs
        self.__name__ = torch_name
        self.name = f"aten::{torch_name}"
        self._torch_function = _resolve_torch_callable(torch_name) or self

    def __call__(self, *args, **kwargs):
        if _args_contain_protocol_subclass(args, kwargs):
            return _dispatch_or_run_proxy(self, self.__name__, args, kwargs)
        return self.invoke_original_direct(args, kwargs)

    @property
    def torch_function(self):
        """Return the public callable exposed to ``__torch_function__`` hooks."""
        return self._torch_function

    def dispatch_call(self, args, kwargs):
        """Expose the view overload only at the lower-level Torch dispatch boundary."""
        # Only the shape overload shares this identity. ViewAs and ViewDtype
        # also map to "view", but have different signatures.
        if self.__name__ == "view" and getattr(self._op, "name", None) == "View":
            return msadapter.ops.aten.view.default, args, kwargs
        if self.__name__ != "unflatten":
            return self, args, kwargs
        tensor, dim, sizes = self._prepare_positional_args(args, kwargs)
        with _no_fallback(), _disable_ms_dispatch():
            shape = tensor.shape
        return msadapter.ops.aten.view.default, (tensor, _unflatten_view_shape(shape, dim, sizes)), {}

    def invoke_original_direct(self, args, kwargs):
        """Invoke the original MindSpore callback without re-entering bridges."""
        if self._fallback_mode:
            with _no_fallback(), _disable_ms_dispatch():
                if self._accepts_kwargs and self._outer_prefix is None:
                    return self._op(*args, **kwargs)
                call_args = self._prepare_positional_args(args, kwargs)
                if self._schema_arg_count is not None and len(call_args) < self._schema_arg_count \
                        and self._original_args:
                    call_args.extend(self._original_args[len(call_args):self._schema_arg_count])
                if self._outer_prefix is not None:
                    inputs = list(call_args) if self._outer_is_list else tuple(call_args)
                    return self._op(self._outer_prefix[0], self._outer_prefix[1], inputs)
                return self._op(*call_args)

        call_args = self._prepare_positional_args(args, kwargs)
        if self._schema_arg_count is not None and len(call_args) < self._schema_arg_count \
                and self._original_args:
            # Fill omitted trailing defaults from the original schema arguments.
            call_args.extend(self._original_args[len(call_args):self._schema_arg_count])
        with _disable_ms_dispatch():
            if self._outer_prefix is not None:
                # Primitive-path OpCall expects the (prim, name, inputs) wrapper format.
                return self._op(self._outer_prefix[0], self._outer_prefix[1], tuple(call_args))
            return self._op(*call_args)

    def _prepare_positional_args(self, args, kwargs):
        """Flatten forwarded keywords into the operator's positional schema."""
        call_args = list(args)
        if not kwargs:
            return call_args

        schema = _TORCH_OP_SCHEMAS.get(self.__name__)
        arg_names = schema[0] if schema is not None else None
        if arg_names is None:
            name = next(iter(kwargs))
            raise TypeError(
                f"{self.__name__} has no positional schema for keyword argument '{name}'"
            )

        indexed_kwargs = {}
        for name, value in kwargs.items():
            try:
                index = arg_names.index(name)
            except ValueError:
                raise TypeError(f"{self.__name__} got an unexpected keyword argument '{name}'") from None
            if index < len(call_args):
                raise TypeError(f"{self.__name__} got multiple values for argument '{name}'")
            indexed_kwargs[index] = value

        # Resolve all keyword positions before filling defaults. Processing the
        # kwargs in their insertion order can otherwise fill a later default
        # first and mistake an earlier keyword for a duplicate argument.
        if indexed_kwargs:
            last_index = max(indexed_kwargs)
            while len(call_args) <= last_index:
                index = len(call_args)
                if index in indexed_kwargs:
                    call_args.append(indexed_kwargs[index])
                    continue
                if index >= len(self._original_args):
                    defaults = schema[1] if schema is not None else None
                    if defaults is None or index >= len(defaults) or defaults[index] is _MISSING:
                        name = arg_names[index]
                        raise TypeError(f"missing positional value before argument '{name}'")
                    call_args.append(defaults[index])
                else:
                    call_args.append(self._original_args[index])
        return call_args

    def __repr__(self):
        return f"<Torch op proxy {self.name}>"


def _resolve_torch_callable(torch_name):
    """Resolve the public MSAdapter callable exposed at a Torch path.

    ``__torch_function__`` requires the actual callable object.  MSAdapter's
    Torch proxy exposes these same objects through ``torch`` imports, so this
    preserves identity for registered functions such as ``torch.nn.functional.linear``.
    The result is used only for the protocol callback.  The dispatch path keeps
    using ``_TorchOpProxy`` to invoke the original MindSpore OpFunc.
    """
    if torch_name not in _TORCH_FUNCTION_IDENTITY_NAMES:
        return None
    owners = [msadapter]
    nn = getattr(msadapter, "nn", None)
    if nn is not None:
        owners.extend((nn, getattr(nn, "functional", None)))
    owners.append(getattr(msadapter, "ops", None))
    for owner in owners:
        if owner is None:
            continue
        candidate = getattr(owner, torch_name, None)
        if callable(candidate) and getattr(candidate, "__name__", None) == torch_name:
            return candidate
    tensor_method = getattr(getattr(msadapter, "Tensor", None), torch_name, None)
    if callable(tensor_method) and getattr(tensor_method, "__name__", None) == torch_name:
        return tensor_method
    return None


def _call_with_dispatch_disabled(func, args, kwargs):
    """Run the original MindSpore op with ms_dispatch disabled to avoid recursion."""
    with _disable_ms_dispatch():
        if kwargs:
            return func(*args, **kwargs)
        return func(*args)


def _call_fallback_passthrough(func, args, kwargs, outer_prefix=None, outer_is_list=False,
                               disable_ms_dispatch=False):
    """Run the original MindSpore op with fallback disabled to avoid recursion."""
    with _no_fallback():
        if disable_ms_dispatch:
            with _disable_ms_dispatch():
                return _invoke_raw_op(func, args, kwargs, outer_prefix, outer_is_list)
        return _invoke_raw_op(func, args, kwargs, outer_prefix, outer_is_list)


def _invoke_raw_op(func, args, kwargs, outer_prefix=None, outer_is_list=False):
    """Call the original callback with positional/keyword or outer-wrapper args."""
    if outer_prefix is not None:
        inputs = list(args) if outer_is_list else tuple(args)
        return func(outer_prefix[0], outer_prefix[1], inputs)
    if kwargs:
        return func(*args, **kwargs)
    return func(*args)


def _contains_protocol_type(tp, base_function, base_dispatch):
    """Return whether ``tp`` overrides a Torch tensor protocol hook."""
    function_impl = _protocol_impl(tp, "__torch_function__")
    if function_impl is not None and function_impl is not base_function \
            and not _is_internal_torch_function(function_impl):
        return True
    dispatch_impl = _protocol_impl(tp, "__torch_dispatch__")
    return dispatch_impl is not None and dispatch_impl is not base_dispatch


def _args_contain_protocol_subclass(args, kwargs):
    """Return whether any argument still carries a Torch protocol subclass."""
    base_function = _base_impl("__torch_function__")
    base_dispatch = _base_impl("__torch_dispatch__")
    values = tuple(args) + tuple((kwargs or {}).values())
    for value in values:
        for leaf in _iter_leaf_args(value):
            if isinstance(leaf, msadapter.Tensor) and \
                    _contains_protocol_type(type(leaf), base_function, base_dispatch):
                return True
    return False


def _ordered_dispatch_types(types):
    """Order classes overriding ``__torch_dispatch__`` with subclasses first."""
    base_dispatch = _base_impl("__torch_dispatch__")
    ordered = []
    for tp in types:
        impl = _protocol_impl(tp, "__torch_dispatch__")
        if impl is None or impl is base_dispatch:
            continue
        if tp not in ordered:
            ordered.append(tp)
    return _order_types_by_subclass(ordered)


def _dispatch_or_run_proxy(proxy, op_name, args, kwargs):
    """Route remaining protocol subclasses to ``__torch_dispatch__`` or run raw.

    This path is only reached when a delegated hook forwards still-wrapped
    subclass arguments. PyTorch continues into ``__torch_dispatch__`` after the
    function hook disables/re-delegates; otherwise the operator executes on the
    subclass storage directly. Both executions disable ``__fallback__`` and
    ``__ms_dispatch__`` so no nested dispatch happens on a core worker thread.
    """
    types = _collect_types(args, kwargs, "__torch_dispatch__")
    dispatch_types = [] if _protocol_disabled("__torch_dispatch__") \
        else _ordered_dispatch_types(types)
    if dispatch_types:
        depth = getattr(_BRIDGE_STATE, "dispatch_handler_depth", 0)
        if depth == 0:
            _BRIDGE_STATE.dispatch_handler_depth = depth + 1
            try:
                func, args, kwargs = proxy.dispatch_call(args, kwargs)
                for tp in dispatch_types:
                    handler = getattr(tp, "__torch_dispatch__", None)
                    if handler is None:
                        continue
                    result = handler(func, types, args, kwargs)
                    if result is not NotImplemented:
                        return result
            finally:
                _BRIDGE_STATE.dispatch_handler_depth = depth
            type_names = ", ".join(str(tp) for tp in dispatch_types)
            raise TypeError(
                f"no implementation found for '{op_name}' on types that implement "
                f"__torch_dispatch__: {type_names}"
            )
    return proxy.invoke_original_direct(args, kwargs)


def _is_op_call(func):
    """Return whether ``func`` is the Primitive-path OpCall wrapper."""
    if _OpCall is not None and isinstance(func, _OpCall):
        return True
    return type(func).__name__ == "OpCall"


def _is_primitive_object(value):
    """Return whether ``value`` is a Python or pybind Primitive object."""
    if type(value).__name__.startswith("Primitive"):
        return True
    return _Primitive is not None and isinstance(value, _Primitive)


def _normalize_op_call_args(func, args):
    """Split Primitive-path OpCall arguments into (torch-level args, outer prefix).

    pyboost OpFunc receives the operator arguments directly, while the
    Primitive runner passes ``(prim, op_name, inputs)`` to the callback.
    """
    raw_args = tuple(args)
    if _is_op_call(func) and len(raw_args) == 3 \
            and _is_primitive_object(raw_args[0]) and isinstance(raw_args[1], str) \
            and isinstance(raw_args[2], (tuple, list)):
        return tuple(raw_args[2]), (raw_args[0], raw_args[1])
    return raw_args, None


def _normalize_fallback_args(args):
    """Normalize fallback arguments into (torch args, outer prefix, list flag).

    MindSpore fallback callbacks receive either the operator arguments
    directly or, on the legacy Primitive runner path, the
    ``(prim, op_name, inputs)`` wrapper tuple.
    """
    if args is None:
        raw_args = ()
    elif isinstance(args, (tuple, list)):
        raw_args = tuple(args)
    else:
        raw_args = (args,)
    if len(raw_args) == 3 and _is_primitive_object(raw_args[0]) \
            and isinstance(raw_args[1], str) and isinstance(raw_args[2], (tuple, list)):
        return tuple(raw_args[2]), (raw_args[0], raw_args[1]), isinstance(raw_args[2], list)
    return raw_args, None, False


def _ordered_overloaded_types(types, fallback_cls):
    """Order classes overriding ``__torch_function__`` with subclasses first."""
    base_impl = _base_impl("__torch_function__")
    ordered = []
    for tp in types:
        impl = _protocol_impl(tp, "__torch_function__")
        if impl is None or impl is base_impl or _is_internal_torch_function(impl):
            continue
        if tp not in ordered:
            ordered.append(tp)
    if fallback_cls is not None and fallback_cls not in ordered:
        impl = _protocol_impl(fallback_cls, "__torch_function__")
        if impl is not None and impl is not base_impl and not _is_internal_torch_function(impl):
            ordered.insert(0, fallback_cls)
    return _order_types_by_subclass(ordered)


def _invoke_torch_function(fallback_cls, proxy, types, args, kwargs):
    """Invoke matching ``__torch_function__`` hooks like ``torch.overrides``."""
    overloaded_types = _ordered_overloaded_types(types, fallback_cls)
    for tp in overloaded_types:
        handler = getattr(tp, "__torch_function__", None)
        if handler is None:
            continue
        depth = getattr(_BRIDGE_STATE, "fallback_handler_depth", 0)
        _BRIDGE_STATE.fallback_handler_depth = depth + 1
        try:
            result = handler(proxy.torch_function, types, args, kwargs)
        finally:
            _BRIDGE_STATE.fallback_handler_depth = depth
        if result is not NotImplemented:
            return result
    type_names = ", ".join(str(tp) for tp in overloaded_types) or str(fallback_cls)
    raise TypeError(
        f"no implementation found for '{proxy.name}' on types that implement "
        f"__torch_function__: {type_names}"
    )


def _ms_fallback_bridge(cls, func, args=(), kwargs=None):
    """Tensor-level ``__fallback__`` bridge for ``__torch_function__`` subclasses.

    MindSpore invokes this handler before the operator executes, so the
    Torch-protocol hook can delegate to local tensors and let MindSpore build
    the same local autograd graph as the original Torch/HyperParallel call.
    Classes that only implement ``__torch_dispatch__`` are handled later by
    ``__ms_dispatch__`` instead.
    """
    # HandleFallback supplies a kwargs dict (even when empty) for API overloads.
    # The positional PyBoost path supplies only its input list. Both use OpCall
    # with the same name, so preserve this distinction before normalizing args.
    accepts_kwargs = kwargs is not None
    kwargs = dict(kwargs) if kwargs else {}
    op_args, outer_prefix, outer_is_list = _normalize_fallback_args(args)
    torch_name = get_torch_op_name(getattr(func, "name", None))

    function_impl = _protocol_impl(cls, "__torch_function__")
    base_function_impl = _base_impl("__torch_function__")
    function_disabled = _protocol_disabled("__torch_function__")
    if torch_name is None:
        return _call_fallback_passthrough(
            func, op_args, kwargs, outer_prefix, outer_is_list, disable_ms_dispatch=True)
    proxy = _TorchOpProxy(
        func, torch_name, len(op_args), outer_prefix, op_args, fallback_mode=True,
        outer_is_list=outer_is_list, accepts_kwargs=accepts_kwargs)
    if function_impl is None or function_impl is base_function_impl \
            or function_disabled or _is_internal_torch_function(function_impl):
        return _dispatch_or_run_proxy(proxy, torch_name, op_args, kwargs)

    types = _collect_types(op_args, kwargs)
    return _invoke_torch_function(cls, proxy, types, op_args, kwargs)


def install_torch_subclass_bridges(cls):
    """Attach the protocol bridges only to user Tensor subclasses.

    Installing ``__ms_dispatch__`` on the base Tensor class would also expose it
    to unrelated Tensor subclasses such as native ``ms.Parameter`` instances,
    causing core to wrap them as dispatch shadows and break in-place updates.
    """
    if cls is None or _is_internal_module(getattr(cls, "__module__", "")):
        return
    function_impl = _protocol_impl(cls, "__torch_function__")
    base_function_impl = _base_impl("__torch_function__")
    function_override = function_impl is not None and function_impl is not base_function_impl \
        and not _is_internal_torch_function(function_impl)
    dispatch_impl = _protocol_impl(cls, "__torch_dispatch__")
    dispatch_override = dispatch_impl is not None and dispatch_impl is not _base_impl("__torch_dispatch__")
    if not (function_override or dispatch_override):
        return
    if getattr(cls, "__ms_dispatch__", None) is None:
        try:
            cls.__ms_dispatch__ = MS_DISPATCH_BRIDGE
        except (AttributeError, TypeError) as exc:
            _LOGGER.warning("Failed to install __ms_dispatch__ bridge on %s: %s", cls.__name__, exc)
    if NoFallbackGuard is None or not function_override \
            or getattr(cls, "__fallback__", None) is not None:
        return
    try:
        cls.__fallback__ = classmethod(_ms_fallback_bridge)
    except (AttributeError, TypeError) as exc:
        _LOGGER.warning("Failed to install __fallback__ bridge on %s: %s", cls.__name__, exc)


def _ms_dispatch_bridge(cls, func, args=(), kwargs=None):
    """Tensor-level ``__ms_dispatch__`` bridge for Torch-protocol subclasses.

    Invoked by the MindSpore runtime for pyboost/Primitive operations whose input
    tensor subclass carries ``has_ms_dispatch``. The bridge handles classes that
    override ``__torch_dispatch__`` (and, as a secondary path for calls whose
    tensor arguments only appear in keyword arguments, ``__torch_function__``);
    other subclasses execute the original operator directly.
    """
    kwargs = kwargs or {}
    raw_args = tuple(args)
    op_args, outer_prefix = _normalize_op_call_args(func, raw_args)
    torch_name = get_torch_op_name(getattr(func, "name", None))
    if torch_name is None:
        return _call_with_dispatch_disabled(func, raw_args, kwargs)

    function_impl = _protocol_impl(cls, "__torch_function__")
    base_function_impl = _base_impl("__torch_function__")
    function_disabled = _protocol_disabled("__torch_function__")
    if function_impl is not None and function_impl is not base_function_impl \
            and not function_disabled and not _is_internal_torch_function(function_impl) \
            and not _in_fallback_handler():
        proxy = _TorchOpProxy(
            func, torch_name, len(op_args), outer_prefix, op_args, fallback_mode=False)
        types = _collect_types(op_args, kwargs)
        overloaded_types = _ordered_overloaded_types(types, cls)
        for tp in overloaded_types:
            handler = getattr(tp, "__torch_function__", None)
            if handler is None:
                continue
            depth = getattr(_BRIDGE_STATE, "fallback_handler_depth", 0)
            _BRIDGE_STATE.fallback_handler_depth = depth + 1
            try:
                result = handler(proxy.torch_function, types, op_args, kwargs)
            finally:
                _BRIDGE_STATE.fallback_handler_depth = depth
            if result is not NotImplemented:
                return result
        type_names = ", ".join(str(tp) for tp in overloaded_types) or str(cls)
        raise TypeError(
            f"no implementation found for '{torch_name}' on types that implement "
            f"__torch_function__: {type_names}"
        )

    dispatch_impl = _protocol_impl(cls, "__torch_dispatch__")
    if dispatch_impl is not None and dispatch_impl is not _base_impl("__torch_dispatch__") \
            and not _protocol_disabled("__torch_dispatch__"):
        proxy = _TorchOpProxy(
            func, torch_name, len(op_args), outer_prefix, op_args, fallback_mode=False)
        return _dispatch_or_run_proxy(proxy, torch_name, op_args, kwargs)

    return _call_with_dispatch_disabled(func, raw_args, kwargs)


# Classmethod assigned to Tensor.__ms_dispatch__.
MS_DISPATCH_BRIDGE = classmethod(_ms_dispatch_bridge)
