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
"""Tests for the Tensor-level __fallback__/__ms_dispatch__ bridge to MSAdapter Torch protocols."""

import numpy as np
import pytest
from tests.mark_utils import arg_mark

import mindspore
from mindspore import mint, msadapter as msa
from mindspore.ops.auto_generate import gen_ops_prim
from msadapter import configs  # pylint: disable=wrong-import-order
from msadapter.ops import array as array_ops  # pylint: disable=wrong-import-order
from msadapter.nn.functional import _can_use_npu_fusion_attention  # pylint: disable=protected-access,wrong-import-order
from msadapter._ms_dispatch_bridge import (  # pylint: disable=wrong-import-order
    _TorchOpProxy,
    get_torch_op_name,
)

# The helpers and assertions intentionally reach into dispatcher internals.
# pylint: disable=protected-access


def _print_torch_func(protocol, func):
    """Print the received Torch-facing operator and its dispatch name."""
    func_name = getattr(func, "__name__", None)
    print(f"{protocol}: func={func!r}, __name__={func_name!r}, name={getattr(func, 'name', None)!r}")
    return func_name


def _assert_torch_function_name(func, name):
    """Check the public operator name matches the native Torch API name."""
    print(f"native Torch __torch_function__ name={name!r}; received func={func!r}")
    assert func.__name__ == name


def _assert_torch_dispatch_name(func, name, overload):
    """Compare native overload identity with the proxy's HyperParallel operator family."""
    native_name = f"{name}.{overload}"
    print(f"native Torch __torch_dispatch__ func={native_name!r}; received func={func!r}")
    assert native_name.startswith(f"{func.__name__}.")
    assert func.__name__ == name
    assert func.name == f"aten::{name}"


def _unwrap_subclass(value, cls):
    """Replace subclass instances with their local tensors."""
    if isinstance(value, cls):
        return value._local_tensor
    if isinstance(value, tuple):
        return tuple(_unwrap_subclass(item, cls) for item in value)
    if isinstance(value, list):
        return [_unwrap_subclass(item, cls) for item in value]
    return value


def _wrap_subclass(value, cls):
    """Wrap plain tensors back into the dispatch subclass."""
    if isinstance(value, msa.Tensor) and not isinstance(value, cls):
        wrapped = msa.Tensor._make_subclass(cls, value)
        wrapped._local_tensor = value
        return wrapped
    if isinstance(value, tuple):
        return tuple(_wrap_subclass(item, cls) for item in value)
    if isinstance(value, list):
        return [_wrap_subclass(item, cls) for item in value]
    return value


class _BridgeBase(msa.Tensor):
    """Common construction for bridge test subclasses."""

    def __new__(cls, local_tensor):
        tensor = msa.Tensor._make_subclass(cls, local_tensor)
        tensor._local_tensor = local_tensor
        return tensor

    def __init__(self, local_tensor):
        # The Tensor is created by Tensor._make_subclass in __new__.
        pass


class _TorchFunctionTensor(_BridgeBase):
    """HP-style subclass overriding __torch_function__."""

    calls = []

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        _print_torch_func("__torch_function__", func)
        cls.calls.append((func, types, args, kwargs or {}))
        local_args = _unwrap_subclass(args, cls)
        local_kwargs = {key: _unwrap_subclass(value, cls) for key, value in (kwargs or {}).items()}
        return _wrap_subclass(func(*local_args, **local_kwargs), cls)


class _AutogradTensor(_BridgeBase):
    """HP-style subclass with local autograd and delegated backward."""

    calls = []

    def __new__(cls, local_tensor):
        tensor = msa.Tensor._make_subclass(cls, local_tensor, bool(local_tensor.requires_grad))
        tensor._local_tensor = local_tensor
        return tensor

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):  # pylint: disable=unused-argument
        _print_torch_func("__torch_function__", func)
        cls.calls.append(func)
        local_args = _unwrap_subclass(args, cls)
        local_kwargs = {key: _unwrap_subclass(value, cls) for key, value in (kwargs or {}).items()}
        return _wrap_subclass(func(*local_args, **local_kwargs), cls)

    def backward(self, *args, **kwargs):
        """Delegate backward to the local tensor graph."""
        return self._local_tensor.backward(*args, **kwargs)


class _TorchDispatchTensor(_BridgeBase):
    """Subclass overriding __torch_dispatch__ only."""

    calls = []

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        _print_torch_func("__torch_dispatch__", func)
        cls.calls.append((func, types, args, kwargs or {}))
        local_args = _unwrap_subclass(args, cls)
        local_kwargs = {key: _unwrap_subclass(value, cls) for key, value in (kwargs or {}).items()}
        return _wrap_subclass(func(*local_args, **local_kwargs), cls)


class _PlainSubclass(_BridgeBase):
    """Subclass without any Torch protocol hook."""


class _SuperFunctionTensor(_BridgeBase):
    """Function-only subclass delegating through the default hook."""

    calls = []

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        cls.calls.append(_print_torch_func("__torch_function__", func))
        return super().__torch_function__(func, types, args, kwargs)


class _SuperDelegateTensor(_BridgeBase):
    """Both-hooks subclass whose function hook delegates to the default hook."""

    calls = []
    funcs = []

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        _print_torch_func("__torch_function__", func)
        cls.calls.append("function")
        cls.funcs.append(("function", func))
        return super().__torch_function__(func, types, args, kwargs)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):  # pylint: disable=unused-argument
        _print_torch_func("__torch_dispatch__", func)
        cls.calls.append("dispatch")
        cls.funcs.append(("dispatch", func))
        local_args = _unwrap_subclass(args, cls)
        local_kwargs = {key: _unwrap_subclass(value, cls) for key, value in (kwargs or {}).items()}
        return _wrap_subclass(func(*local_args, **local_kwargs), cls)


class _SortHPLikeTensor(_BridgeBase):
    """Subclass whose hook mimics HyperParallel moving options to kwargs."""

    calls = []

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):  # pylint: disable=unused-argument
        cls.calls.append(_print_torch_func("__torch_function__", func))
        kwargs = kwargs or {}
        input_tensor = args[0]
        dim = args[1] if len(args) > 1 else kwargs.get("dim", -1)
        descending = args[2] if len(args) > 2 else kwargs.get("descending", False)
        stable = args[3] if len(args) > 3 else kwargs.get("stable", False)
        local_x = _unwrap_subclass(input_tensor, cls)
        result = func(local_x, dim=dim, descending=descending, stable=stable)
        return _wrap_subclass(result, cls)


def test_base_tensor_exposes_ms_dispatch_bridge():
    """
    Feature: Tensor-level __ms_dispatch__ bridge registration.
    Description: Check bridge installation on protocol and plain subclasses.
    Expectation: Protocol subclasses get __ms_dispatch__; base Tensor and plain subclasses do not.
    """
    dispatched = _TorchDispatchTensor(msa.tensor([1.0]))
    plain = _PlainSubclass(msa.tensor([2.0]))

    assert callable(getattr(type(dispatched), "__ms_dispatch__"))
    assert getattr(msa.Tensor, "__ms_dispatch__", None) is None
    assert getattr(type(plain), "__ms_dispatch__", None) is None


def test_ms_op_name_mapping():
    """
    Feature: MindSpore op name to Torch/HyperParallel name mapping.
    Description: Query common MS op names and HyperParallel special names.
    Expectation: Mapped names match the HyperParallel registry keys.
    """
    assert get_torch_op_name("AddExt") == "add"
    assert get_torch_op_name("Dense") == "linear"
    assert get_torch_op_name("MatMulExt") == "matmul"
    assert get_torch_op_name("SplitTensor") == "split"
    assert get_torch_op_name("SumExt") == "sum"
    assert get_torch_op_name("NpuFusionAttention") == "npu_fusion_attention"
    assert get_torch_op_name("InplaceAddExt") == "InplaceAddExt"
    assert get_torch_op_name("AcosExt") is None


def test_ms_dispatch_proxy_places_keyword_at_schema_position():
    """
    Feature: Keyword forwarding through the positional MindSpore OpFunc wrapper.
    Description: Override only descending while preserving sort's earlier default dim.
    Expectation: The keyword replaces its schema slot without shifting later arguments.
    """
    original = ("input", 0, False, False)
    proxy = _TorchOpProxy(lambda *args: args, "sort", len(original), original_args=original)

    assert proxy("local_input", descending=True) == ("local_input", 0, True, False)
    assert proxy("local_input", descending=True, dim=0) == ("local_input", 0, True, False)
    assert proxy("local_input", dim=0, descending=True) == ("local_input", 0, True, False)

    fallback_proxy = _TorchOpProxy(lambda *args: args, "sort", len(original),
                                   original_args=original, fallback_mode=True)
    assert fallback_proxy("local_input", descending=True) == ("local_input", 0, True, False)


def test_ms_dispatch_proxy_binds_reduction_keywords_without_order_dependency():
    """Reduction keyword arguments are bound to their schema positions."""
    original = ("input", None, False, None)
    proxy = _TorchOpProxy(lambda *args: args, "sum", len(original), original_args=original)

    assert proxy("local_input", keepdim=True, dim=0) == ("local_input", 0, True, None)
    assert proxy("local_input", dim=0, keepdim=True) == ("local_input", 0, True, None)


def test_ms_dispatch_proxy_does_not_fill_required_arguments():
    """A required positional argument cannot be silently replaced by None."""
    proxy = _TorchOpProxy(lambda *args: args, "topk", original_args=())
    with pytest.raises(TypeError, match="missing positional value before argument 'input'"):
        proxy(k=1)


def test_ms_dispatch_proxy_rejects_unknown_keyword_schema():
    """Unregistered keyword forwarding fails instead of silently shifting values."""
    proxy = _TorchOpProxy(lambda *args: args, "unmapped_op", 1, original_args=("input",))
    with pytest.raises(TypeError, match="no positional schema"):
        proxy("local_input", option=True)

    proxy = _TorchOpProxy(lambda *args: args, "sum", 4,
                          original_args=("input", None, False, None))
    with pytest.raises(TypeError, match="unexpected keyword argument 'option'"):
        proxy("local_input", option=True)


def test_ms_dispatch_proxy_restores_topk_defaults_by_schema():
    """Top-k keyword forwarding keeps required arguments and trailing defaults."""
    original = ("input", 2, -1, True, True)
    proxy = _TorchOpProxy(lambda *args: args, "topk", len(original), original_args=original)

    assert proxy("local_input", sorted=False, k=2) == ("local_input", 2, -1, True, False)


def test_ms_dispatch_proxy_binds_fusion_attention_keywords_by_schema():
    """Fused attention options are placed at their generated OpFunc positions."""
    original = ("query", "key", "value", 2, "BNSD")
    proxy = _TorchOpProxy(lambda *args: args, "npu_fusion_attention", len(original),
                          original_args=original)

    call_args = proxy("local_query", "local_key", "local_value", head_num=2,
                      input_layout="BNSD", sparse_mode=3)
    assert call_args[:5] == ("local_query", "local_key", "local_value", 2, "BNSD")
    assert call_args[16] == 3


def test_torch_function_subclass_dispatches_via_fallback():
    """
    Feature: Core __fallback__ routes to a __torch_function__ subclass.
    Description: Add two subclasses that override __torch_function__ through msa.add.
    Expectation: The hook receives the Torch name "add" and the output keeps the subclass.
    """
    _TorchFunctionTensor.calls.clear()
    x = _TorchFunctionTensor(msa.tensor([1.0, 2.0]))
    y = _TorchFunctionTensor(msa.tensor([3.0, 4.0]))

    output = msa.add(x, y)

    assert isinstance(output, _TorchFunctionTensor)
    np.testing.assert_allclose(output._local_tensor.asnumpy(), [4.0, 6.0])
    assert len(_TorchFunctionTensor.calls) == 1
    func, types, _, _ = _TorchFunctionTensor.calls[0]
    _assert_torch_function_name(func, "add")
    assert types == (_TorchFunctionTensor,)


def test_torch_function_subclass_installs_fallback_bridge():
    """
    Feature: Fallback bridge injection for Torch function subclasses.
    Description: Create a subclass overriding __torch_function__ via _make_subclass.
    Expectation: The subclass exposes __fallback__ while a plain subclass does not.
    """
    x = _TorchFunctionTensor(msa.tensor([1.0]))
    plain = _PlainSubclass(msa.tensor([2.0]))

    assert callable(getattr(type(x), "__fallback__"))
    assert getattr(type(plain), "__fallback__", None) is None


def test_torch_function_fallback_preserves_kwargs():
    """
    Feature: Fallback proxy keyword forwarding.
    Description: Call msa.add with alpha through a subclass overriding __torch_function__.
    Expectation: The hook receives alpha and the local op applies it without flattening.
    """
    _TorchFunctionTensor.calls.clear()
    x = _TorchFunctionTensor(msa.tensor([1.0, 2.0]))
    y = _TorchFunctionTensor(msa.tensor([3.0, 4.0]))

    output = msa.add(x, y, alpha=2)

    assert isinstance(output, _TorchFunctionTensor)
    np.testing.assert_allclose(output._local_tensor.asnumpy(), [7.0, 10.0])
    func, _, _, kwargs = _TorchFunctionTensor.calls[0]
    _assert_torch_function_name(func, "add")
    assert kwargs.get("alpha") == 2


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("operation, sign", [(msa.add, 1), (mint.sub, -1)])
@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("alpha", [0, -2, 0.5])
def test_add_sub_fallback_alpha_backward(operation, sign, scalar, alpha):
    """
    Feature: Keyword-only alpha on the tensor and scalar add/sub overloads.
    Description: Forward the scale through a subclass hook and differentiate the local result.
    Expectation: The result is x +/- alpha * y and gradients use the same signed scale.
    """
    left = msa.tensor([2., 4.], requires_grad=True)
    right = 3. if scalar else msa.tensor([6., -8.], requires_grad=True)
    other = right if scalar else _TorchFunctionTensor(right)
    result = operation(_TorchFunctionTensor(left), other, alpha=alpha)
    assert isinstance(result, _TorchFunctionTensor)
    scale = sign * alpha
    expected = np.array([2., 4.]) + scale * (3. if scalar else np.array([6., -8.]))
    np.testing.assert_array_equal(result._local_tensor.asnumpy(), expected)
    result._local_tensor.sum().backward()
    np.testing.assert_array_equal(left.grad.asnumpy(), [1., 1.])
    if not scalar:
        np.testing.assert_array_equal(right.grad.asnumpy(), [scale, scale])


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("operation, scalar, expected", [
    (gen_ops_prim.add_ext_op, False, [-10., -12.]),
    (gen_ops_prim.sub_ext_op, False, [14., 20.]),
    (gen_ops_prim.add_scalar_op, True, [-4., -2.]),
    (gen_ops_prim.sub_scalar_op, True, [8., 10.]),
])
def test_add_sub_pyboost_fallback_keeps_positional_alpha(operation, scalar, expected):
    """
    Feature: Generated PyBoost callbacks consume only positional arguments.
    Description: Call the real generated primitive with a non-default alpha on a subclass.
    Expectation: The unwrapped callback receives all three inputs, including the scale.
    """
    x = _TorchFunctionTensor(msa.tensor([2., 4.]))
    y = 3. if scalar else _TorchFunctionTensor(msa.tensor([6., 8.]))
    result = operation(x, y, -2)
    assert isinstance(result, _TorchFunctionTensor)
    np.testing.assert_array_equal(result._local_tensor.asnumpy(), expected)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("source", ["default", "keyword", "positional"])
def test_add_fallback_hook_overrides_alpha(source):
    """Forward a hook's replacement alpha using the original callback's calling convention."""
    class OverrideAlpha(_BridgeBase):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            assert types == (cls,)
            assert (kwargs or {}) == ({"alpha": 3} if source == "keyword" else {})
            return func(*_unwrap_subclass(args[:2], cls), alpha=-2)

    x = OverrideAlpha(msa.tensor([2., 4.]))
    y = OverrideAlpha(msa.tensor([6., 8.]))
    if source == "positional":
        result = gen_ops_prim.add_ext_op(x, y, 3)
    elif source == "keyword":
        result = mint.add(x, y, alpha=3)
    else:
        result = mint.add(x, y)
    np.testing.assert_array_equal(result.asnumpy(), [-10., -12.])


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="onecard")
def test_add_proxy_keeps_positional_dispatch_and_primitive_inputs():
    """Generated dispatch and wrapped Primitive calls still use positional schema arguments."""
    def op(*args):
        return args

    op.name = "AddExt"
    dispatch = _TorchOpProxy(op, "add", 3, original_args=("x", "y", 1))
    assert dispatch("x", "y", alpha=-2) == ("x", "y", -2)
    primitive = _TorchOpProxy(op, "add", 3, original_args=("x", "y", 1),
                              outer_prefix=("prim", "AddExt"), outer_is_list=True, fallback_mode=True)
    assert primitive("x", "y", alpha=0) == ("prim", "AddExt", ["x", "y", 0])


def test_torch_function_fallback_backward_builds_local_graph():
    """
    Feature: Local autograd graph under the fallback path.
    Description: Run mul and sum through __fallback__ on a subclass with a local leaf.
    Expectation: Backward delegates to the local tensor and produces the expected local grad.
    """
    local_x = msa.tensor([2.0, 3.0], requires_grad=True)
    _AutogradTensor.calls.clear()
    x = _AutogradTensor(local_x)

    squared = msa.mul(x, x)
    loss = msa.sum(squared)

    assert isinstance(squared, _AutogradTensor)
    assert isinstance(loss, _AutogradTensor)
    assert loss._local_tensor.requires_grad
    assert loss._local_tensor.grad_fn is not None

    loss.backward()

    assert [func.__name__ for func in _AutogradTensor.calls] == ["mul", "sum"]
    assert local_x.grad is not None
    assert not isinstance(local_x.grad, _AutogradTensor)
    np.testing.assert_allclose(local_x.grad.asnumpy(), [4.0, 6.0])


def test_torch_dispatch_subclass_dispatches_via_ms_dispatch():
    """
    Feature: Core __ms_dispatch__ routes to a __torch_dispatch__ subclass.
    Description: Add two subclasses that override __torch_dispatch__ through mint.add.
    Expectation: The hook receives the Torch name "add" and the output keeps the subclass.
    """
    _TorchDispatchTensor.calls.clear()
    x = _TorchDispatchTensor(msa.tensor([1.0, 2.0]))
    y = _TorchDispatchTensor(msa.tensor([3.0, 4.0]))

    output = mint.add(x, y)

    assert isinstance(output, _TorchDispatchTensor)
    np.testing.assert_allclose(output._local_tensor.asnumpy(), [4.0, 6.0])
    assert len(_TorchDispatchTensor.calls) == 1
    func, types, _, _ = _TorchDispatchTensor.calls[0]
    _assert_torch_dispatch_name(func, "add", "Tensor")
    assert types == (_TorchDispatchTensor,)


def test_plain_subclass_passes_through_bridge():
    """
    Feature: Identity check in the bridge.
    Description: Add two subclasses that do not override any Torch protocol hook.
    Expectation: The operator executes directly and returns a plain tensor.
    """
    x = _PlainSubclass(msa.tensor([1.0, 2.0]))
    y = _PlainSubclass(msa.tensor([3.0, 4.0]))

    output = msa.add(x, y)

    assert not isinstance(output, _PlainSubclass)
    np.testing.assert_allclose(output.asnumpy(), [4.0, 6.0])


@arg_mark(plat_marks=["cpu_linux", "platform_ascend910b"], level_mark="level0", card_mark="onecard")
def test_chunk_proxy_keyword_order():
    """Forward named chunk arguments in schema order and require the chunk count."""
    assert get_torch_op_name("Chunk") == get_torch_op_name("ChunkView") == "chunk"
    proxy = _TorchOpProxy(lambda *args: args, "chunk", 3)
    assert proxy("x", dim=-1, chunks=2) == ("x", 2, -1)
    with pytest.raises(TypeError, match="chunks"):
        proxy("x", dim=1)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("chunks, sizes", [(2, (2, 2)), (3, (2, 2)), (5, (1, 1, 1, 1))])
@pytest.mark.parametrize("entry", ["method", "function"])
def test_chunk_multi_output_keeps_subclass(chunks, sizes, entry):
    """
    Feature: Tensor.chunk dispatch on an HP-style tensor subclass.
    Description: Split the last dimension and give each returned chunk a distinct gradient.
    Expectation: Every output keeps the subclass and contributes to the correct input slice.
    """
    local = msa.tensor([[1., 2., 3., 4.]], requires_grad=True)
    x = _TorchFunctionTensor(local)
    _TorchFunctionTensor.calls.clear()
    outputs = x.chunk(chunks, dim=-1) if entry == "method" else msa.chunk(x, chunks=chunks, dim=-1)
    assert _TorchFunctionTensor.calls
    _assert_torch_function_name(_TorchFunctionTensor.calls[0][0], "chunk")
    assert isinstance(outputs, tuple) and len(outputs) == len(sizes)
    terms = []
    offset = 0
    for i, (part, width) in enumerate(zip(outputs, sizes)):
        assert isinstance(part, _TorchFunctionTensor)
        expected = np.arange(offset + 1, offset + width + 1).reshape(1, width)
        np.testing.assert_array_equal(part._local_tensor.asnumpy(), expected)
        terms.append(part._local_tensor.sum() * (i + 1))
        offset += width
    sum(terms).backward()
    np.testing.assert_array_equal(local.grad.asnumpy(), np.repeat(np.arange(1, len(sizes) + 1), sizes)[None, :])


@arg_mark(plat_marks=["cpu_linux", "platform_ascend910b"], level_mark="level0", card_mark="onecard")
def test_chunk_non_pyboost_keeps_subclass(monkeypatch):
    """Keep torch.chunk visible to subclass hooks when the view primitive is unavailable."""
    monkeypatch.setattr(array_ops, "use_pyboost", lambda: False)
    x = _TorchFunctionTensor(msa.tensor([[1., 2., 3., 4.]]))
    _TorchFunctionTensor.calls.clear()
    outputs = msa.chunk(x, 2, dim=-1)
    assert _TorchFunctionTensor.calls[0][0] is msa.chunk
    assert len(outputs) == 2
    for part, expected in zip(outputs, ([[1., 2.]], [[3., 4.]])):
        assert isinstance(part, _TorchFunctionTensor)
        np.testing.assert_array_equal(part._local_tensor.asnumpy(), expected)


def test_max_multi_output_keeps_subclass():
    """
    Feature: Multi-output operator through the bridge.
    Description: Reduce a subclass tensor with dimension through msa.max.
    Expectation: Every output element is wrapped back into the subclass.
    """
    _TorchFunctionTensor.calls.clear()
    x = _TorchFunctionTensor(msa.tensor([[1.0, 3.0], [4.0, 2.0]]))

    values, indices = msa.max(x, dim=1)

    assert isinstance(values, _TorchFunctionTensor)
    assert isinstance(indices, _TorchFunctionTensor)
    np.testing.assert_allclose(values._local_tensor.asnumpy(), [3.0, 4.0])
    np.testing.assert_array_equal(indices._local_tensor.asnumpy(), [1, 0])
    func = _TorchFunctionTensor.calls[0][0]
    _assert_torch_function_name(func, "max")


@pytest.fixture(name="unflatten_device")
def _unflatten_device():
    """Select the test backend explicitly since msa.tensor defaults to CPU."""
    return "npu" if mindspore.get_current_device().device_target == "Ascend" else "cpu"


@arg_mark(plat_marks=["cpu_linux", "platform_ascend910b"], level_mark="level0", card_mark="onecard")
def test_unflatten_proxy_keyword_order():
    """
    Feature: Unflatten proxy keyword binding.
    Description: Forward sizes before dim and repeat with the required dim omitted.
    Expectation: Arguments follow schema order and the missing dim raises TypeError.
    """
    assert get_torch_op_name("Unflatten") == "unflatten"
    proxy = _TorchOpProxy(lambda *args: args, "unflatten", 3)
    assert proxy("x", sizes=(2, -1), dim=-1) == ("x", -1, (2, -1))
    with pytest.raises(TypeError, match="dim"):
        proxy("x", sizes=(2, 2))


@arg_mark(plat_marks=["cpu_linux", "platform_ascend910b"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("entry", ["method", "method_keywords", "function"])
def test_unflatten_preserves_subclass_and_gradient(entry, unflatten_device):
    """
    Feature: Unflatten dispatch to a tensor subclass.
    Description: Expand a local shard through the method and function with distinct output weights.
    Expectation: The hook sees the exact public callable once and preserves element order and gradients.
    """
    values = np.arange(8, dtype=np.float32).reshape(2, 4)
    local = msa.tensor(values, device=unflatten_device, requires_grad=True)
    x = _TorchFunctionTensor(local)
    _TorchFunctionTensor.calls.clear()
    if entry == "method":
        output = x.unflatten(1, (2, 2))
    elif entry == "method_keywords":
        output = x.unflatten(dim=-1, sizes=(2, -1))
    else:
        output = msa.unflatten(input=x, sizes=[2, -1], dim=-1)

    assert len(_TorchFunctionTensor.calls) == 1
    expected = msa.unflatten if entry == "function" else msa.Tensor.unflatten
    assert _TorchFunctionTensor.calls[0][0] is expected
    assert isinstance(output, _TorchFunctionTensor)
    result = output._local_tensor
    assert result.device.type == unflatten_device and result.dtype == local.dtype
    np.testing.assert_array_equal(result.asnumpy(), values.reshape(2, 2, 2))
    weights = np.arange(1, 9, dtype=np.float32).reshape(2, 2, 2)
    (result * msa.tensor(weights, device=unflatten_device)).sum().backward()
    assert local.grad is not None and local.grad.device == local.device
    np.testing.assert_array_equal(local.grad.asnumpy(), weights.reshape(2, 4))


@arg_mark(plat_marks=["cpu_linux", "platform_ascend910b"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("entry", ["method", "function"])
def test_unflatten_torch_dispatch_subclass(entry, unflatten_device):
    """
    Feature: Unflatten decomposition for a dispatch-only subclass.
    Description: Split the last axis using a negative dim and an inferred length.
    Expectation: The view overload exposes its Torch names, gets the full shape and preserves storage and gradients.
    """
    values = np.arange(8, dtype=np.float32).reshape(2, 4)
    local = msa.tensor(values, device=unflatten_device, requires_grad=True)
    x = _TorchDispatchTensor(local)
    _TorchDispatchTensor.calls.clear()
    if entry == "method":
        output = x.unflatten(dim=-1, sizes=(2, -1))
    else:
        output = msa.unflatten(input=x, sizes=[2, -1], dim=-1)

    assert len(_TorchDispatchTensor.calls) == 1
    func, _, args, kwargs = _TorchDispatchTensor.calls[0]
    assert func is msa.ops.aten.view.default
    assert func.__name__ == "view.default"
    assert func.name() == "aten::view"
    assert len(args) == 2 and args[0] is x and args[1] == [2, 2, 2] and not kwargs
    assert isinstance(output, _TorchDispatchTensor)
    result = output._local_tensor
    assert result.data_ptr() == local.data_ptr()
    np.testing.assert_array_equal(result.asnumpy(), values.reshape(2, 2, 2))
    weights = np.arange(1, 9, dtype=np.float32).reshape(2, 2, 2)
    (result * msa.tensor(weights, device=unflatten_device)).sum().backward()
    np.testing.assert_array_equal(local.grad.asnumpy(), weights.reshape(2, 4))


@arg_mark(plat_marks=["cpu_linux", "platform_ascend910b"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("entry", ["method", "function"])
def test_unflatten_delegates_to_view(entry, unflatten_device):
    """
    Feature: Delegation between Torch subclass protocols.
    Description: Delegate unflatten through super() on a non-contiguous tensor.
    Expectation: The function hook sees unflatten and the dispatch hook sees view exactly once.
    """
    values = np.arange(8, dtype=np.float32).reshape(4, 2)
    local = msa.tensor(values, device=unflatten_device).transpose(0, 1)
    x = _SuperDelegateTensor(local)
    _SuperDelegateTensor.calls.clear()
    _SuperDelegateTensor.funcs.clear()
    if entry == "method":
        output = x.unflatten(1, (2, 2))
    else:
        output = msa.unflatten(x, 1, (2, 2))

    assert _SuperDelegateTensor.calls == ["function", "dispatch"]
    expected = msa.unflatten if entry == "function" else msa.Tensor.unflatten
    assert _SuperDelegateTensor.funcs[0][1] is expected
    assert _SuperDelegateTensor.funcs[1][1] is msa.ops.aten.view.default
    assert output._local_tensor.data_ptr() == local.data_ptr()
    np.testing.assert_array_equal(output._local_tensor.asnumpy(), values.T.reshape(2, 2, 2))


@arg_mark(plat_marks=["cpu_linux", "platform_ascend910b"], level_mark="level0", card_mark="onecard")
def test_unflatten_dispatch_empty_and_invalid_sizes(unflatten_device):
    """
    Feature: Dimension-specific validation before unflatten dispatch.
    Description: Infer sizes with an empty outer axis and reject invalid shapes and dimensions.
    Expectation: Only valid shapes reach the view hook, even if the tensor has no elements.
    """
    x = _TorchDispatchTensor(msa.tensor(np.empty((0, 4), np.float32), device=unflatten_device))
    _TorchDispatchTensor.calls.clear()
    assert x.unflatten(1, (2, -1))._local_tensor.shape == (0, 2, 2)
    assert x.unflatten(0, (0, 2))._local_tensor.shape == (0, 2, 4)
    assert [call[2][1] for call in _TorchDispatchTensor.calls] == [[0, 2, 2], [0, 2, 4]]
    for dim, sizes in [(-3, ()), (1, ()), (1, (-2, 2)), (1, (2, 3)), (1, (-1, -1)), (1, (3, -1)), (0, (0, -1))]:
        with pytest.raises(RuntimeError):
            x.unflatten(dim, sizes)
    with pytest.raises(IndexError):
        x.unflatten(-3, (2, 2))
    assert len(_TorchDispatchTensor.calls) == 2


@arg_mark(plat_marks=["cpu_linux", "platform_ascend910b"], level_mark="level0", card_mark="onecard")
def test_unflatten_dispatch_disabled(unflatten_device):
    """
    Feature: Disabling Torch dispatch around unflatten.
    Description: Expand a dimension with dispatch disabled, then repeat outside the guard.
    Expectation: The native path works under the guard and the view hook is restored afterwards.
    """
    x = _TorchDispatchTensor(msa.tensor([[1., 2., 3., 4.]], device=unflatten_device))
    _TorchDispatchTensor.calls.clear()
    with msa.overrides.DisableTorchDispatch():
        result = x.unflatten(1, (2, 2))
    assert not _TorchDispatchTensor.calls
    np.testing.assert_array_equal(result.asnumpy(), [[[1., 2.], [3., 4.]]])
    x.unflatten(1, (2, 2))
    assert len(_TorchDispatchTensor.calls) == 1
    assert _TorchDispatchTensor.calls[0][0] is msa.ops.aten.view.default


@arg_mark(plat_marks=["cpu_linux", "platform_ascend910b"], level_mark="level0", card_mark="onecard")
def test_unflatten_view_overload_identity(unflatten_device):
    """
    Feature: Stable view overload for Torch dispatch handlers.
    Description: Invoke the overload used by unflatten directly on a subclass and a plain tensor.
    Expectation: The same callable reaches the hook once and shares storage when run locally.
    """
    view = msa.ops.aten.view.default
    local = msa.tensor([[1., 2., 3., 4.]], device=unflatten_device)
    x = _TorchDispatchTensor(local)
    _TorchDispatchTensor.calls.clear()
    output = view(x, [2, 2])
    assert len(_TorchDispatchTensor.calls) == 1
    assert _TorchDispatchTensor.calls[0][0] is view
    assert output._local_tensor.data_ptr() == local.data_ptr()
    np.testing.assert_array_equal(output._local_tensor.asnumpy(), view(local, [2, 2]).asnumpy())


@arg_mark(plat_marks=["cpu_linux", "platform_ascend910b"], level_mark="level0", card_mark="onecard")
def test_unflatten_size_alias_and_view(unflatten_device):
    """
    Feature: Tensor.unflatten size compatibility and view semantics.
    Description: Use both size spellings, mutate the source and try duplicate and missing sizes.
    Expectation: Both views reflect the write and invalid calls raise TypeError.
    """
    x = msa.tensor([[1., 2., 3., 4.]], device=unflatten_device)
    legacy = x.unflatten(dim=1, size=(2, 2))
    standard = x.unflatten(dim=1, sizes=(2, 2))
    x.fill_(7.)
    expected = np.full((1, 2, 2), 7., dtype=np.float32)
    np.testing.assert_array_equal(legacy.asnumpy(), expected)
    np.testing.assert_array_equal(standard.asnumpy(), expected)
    with pytest.raises(TypeError, match="multiple values"):
        x.unflatten(1, (2, 2), size=(2, 2))
    with pytest.raises(TypeError, match="sizes"):
        x.unflatten(1)


def test_sort_kwargs_are_preserved_by_fallback():
    """
    Feature: Fallback proxy forwards keyword options to the original op.
    Description: Call mint.sort with dim and descending on a subclass whose hook
                 restates the options as keyword arguments.
    Expectation: The wrapped op receives the options and returns subclass outputs.
    """
    _SortHPLikeTensor.calls.clear()
    x = _SortHPLikeTensor(msa.tensor([2.0, 1.0, 3.0]))

    values, indices = mint.sort(x, dim=0, descending=True)

    assert isinstance(values, _SortHPLikeTensor)
    assert isinstance(indices, _SortHPLikeTensor)
    np.testing.assert_allclose(values._local_tensor.asnumpy(), [3.0, 2.0, 1.0])
    np.testing.assert_array_equal(indices._local_tensor.asnumpy(), [2, 0, 1])
    assert _SortHPLikeTensor.calls == ["sort"]


def test_fallback_super_delegation_continues_into_dispatch():
    """
    Feature: Fallback super() delegation with both Torch protocol hooks.
    Description: Call msa.add on a subclass whose function hook delegates via super().
    Expectation: The default hook wraps the call and __torch_dispatch__ handles it.
    """
    _SuperDelegateTensor.calls.clear()
    _SuperDelegateTensor.funcs.clear()
    x = _SuperDelegateTensor(msa.tensor([1.0, 2.0]))
    y = _SuperDelegateTensor(msa.tensor([3.0, 4.0]))

    output = msa.add(x, y)

    assert _SuperDelegateTensor.calls == ["function", "dispatch"]
    assert [(protocol, func.__name__) for protocol, func in _SuperDelegateTensor.funcs] == [
        ("function", "add"), ("dispatch", "add")]
    _assert_torch_function_name(_SuperDelegateTensor.funcs[0][1], "add")
    _assert_torch_dispatch_name(_SuperDelegateTensor.funcs[1][1], "add", "Tensor")
    assert isinstance(output, _SuperDelegateTensor)
    np.testing.assert_allclose(output._local_tensor.asnumpy(), [4.0, 6.0])


def test_fallback_super_delegation_without_dispatch_hook():
    """
    Feature: Fallback super() delegation for a function-only subclass.
    Description: Call msa.add on a subclass delegating to the default function hook.
    Expectation: The op executes on the subclass storage and the result stays wrapped.
    """
    _SuperFunctionTensor.calls.clear()
    x = _SuperFunctionTensor(msa.tensor([1.0, 2.0]))
    y = _SuperFunctionTensor(msa.tensor([3.0, 4.0]))

    output = msa.add(x, y)

    assert _SuperFunctionTensor.calls == ["add"]
    assert isinstance(output, _SuperFunctionTensor)
    np.testing.assert_allclose(output.asnumpy(), [4.0, 6.0])


def test_sdpa_uses_mapped_npu_fusion_attention_on_ascend950(monkeypatch):
    """
    Feature: Ascend 950 scaled-dot-product attention uses the Core-dispatchable fused op.
    Description: Simulate the A5 SoC and adapter-visible NPU tensor with a fused-op stub.
    Expectation: NpuFusionAttention receives Torch-compatible arguments and its output is returned.
    """
    class _NpuDevice:
        """Minimal NPU device marker for the routing test."""

        type = "npu"

    class _NpuTensor:
        """Tensor-like input used to inspect the fused attention call."""

        device = _NpuDevice()
        shape = (1, 2, 3, 4)
        dtype = msa.float32

        @property
        def ndim(self):
            return len(self.shape)

        def size(self, dim):
            return self.shape[dim]

    calls = []
    expected_output = object()

    def fake_npu_fusion_attention(*args, **kwargs):
        calls.append((args, kwargs))
        return (expected_output,)

    monkeypatch.setattr(mint.npu, "npu_fusion_attention", fake_npu_fusion_attention)
    monkeypatch.setattr(configs, "soc_version", lambda: "ascend950")
    monkeypatch.setattr(mindspore, "get_context", lambda attr: mindspore.PYNATIVE_MODE)
    assert configs.soc_version() == "ascend950"
    query, key, value = _NpuTensor(), _NpuTensor(), _NpuTensor()

    result = msa.nn.functional.scaled_dot_product_attention(
        query, key, value, dropout_p=0.25, scale=0.5)

    assert result is expected_output
    args, kwargs = calls[0]
    assert args == (query, key, value)
    assert kwargs["head_num"] == 2
    assert kwargs["input_layout"] == "BNSD"
    assert kwargs["scale"] == 0.5
    assert kwargs["keep_prob"] == 0.75
    assert kwargs["sparse_mode"] == 0


def test_sdpa_causal_npu_fusion_uses_adapter_mask(monkeypatch):
    """The fused causal route creates and passes a real triangular mask."""
    calls = []
    expected_output = object()

    def fake_npu_fusion_attention(*args, **kwargs):
        calls.append((args, kwargs))
        assert kwargs["sparse_mode"] == 3
        mask = kwargs["atten_mask"]
        assert mask.shape == (2048, 2048)
        assert mask.dtype == mindspore.dtype.bool
        mask_np = mask.asnumpy()
        assert not mask_np[0, 0]
        assert mask_np[0, 1]
        assert not mask_np[1, 0]
        return (expected_output,)

    monkeypatch.setattr(msa.nn.functional, "_can_use_npu_fusion_attention", lambda *args: True)
    monkeypatch.setattr(mint.npu, "npu_fusion_attention", fake_npu_fusion_attention)
    query = msa.tensor(np.ones((1, 2, 3, 4), dtype=np.float16))
    key = msa.tensor(np.ones((1, 2, 3, 4), dtype=np.float16))
    value = msa.tensor(np.ones((1, 2, 3, 4), dtype=np.float16))

    result = msa.nn.functional.scaled_dot_product_attention(query, key, value, is_causal=True)

    assert result is expected_output
    assert calls[0][0][0] is query
    assert calls[0][0][1] is key
    assert calls[0][0][2] is value


def test_sdpa_causal_composite_path_executes_adapter_mask():
    """The non-fused causal route creates a mask and matches causal attention values."""
    query = msa.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    key = msa.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    value = msa.tensor([[[2.0, 3.0], [5.0, 7.0]]])

    output = msa.nn.functional.scaled_dot_product_attention(query, key, value, is_causal=True)

    expected = np.array([[[2.0, 3.0], [4.009285, 5.679047]]], dtype=np.float32)
    np.testing.assert_allclose(output.asnumpy(), expected, rtol=1e-5, atol=1e-5)


def test_sdpa_causal_composite_path_supports_non_square_sequences():
    """The adapter mask follows query and key lengths on the composite route."""
    query = msa.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    key = msa.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
    value = msa.tensor([[[2.0, 3.0], [5.0, 7.0], [11.0, 13.0]]])

    output = msa.nn.functional.scaled_dot_product_attention(query, key, value, is_causal=True)

    assert output.shape == query.shape
    assert np.isfinite(output.asnumpy()).all()


def test_npu_fusion_attention_is_limited_to_sdpa_compatible_inputs(monkeypatch):
    """
    Feature: Preserve SDPA semantics outside the fused NPU operator contract.
    Description: Check additive masks, non-square causal shapes, rank-3 inputs and p=1.
    Expectation: Those cases use the composite implementation.
    """
    class _NpuDevice:
        """Minimal NPU device marker for the predicate test."""

        type = "npu"

    class _NpuTensor:
        """Tensor-like input used to check fused attention eligibility."""

        device = _NpuDevice()
        dtype = msa.float32

        def __init__(self, shape):
            self.shape = shape
            self.ndim = len(shape)

    monkeypatch.setattr(mindspore, "get_context", lambda attr: mindspore.PYNATIVE_MODE)
    query = _NpuTensor((1, 2, 3, 4))
    key = _NpuTensor((1, 2, 3, 4))
    value = _NpuTensor((1, 2, 3, 4))
    assert _can_use_npu_fusion_attention(query, key, value, None, 0.25, False, 3, 3)

    float_mask = type("FloatMask", (), {"dtype": msa.float32})()
    assert not _can_use_npu_fusion_attention(query, key, value, float_mask, 0.25, False, 3, 3)
    bool_mask = type("BoolMask", (), {"dtype": msa.bool, "shape": (1, 1, 3, 3)})()
    assert _can_use_npu_fusion_attention(query, key, value, bool_mask, 0.25, False, 3, 3)
    unsupported_mask = type("UnsupportedMask", (), {"dtype": msa.bool, "shape": (1, 3, 3)})()
    assert not _can_use_npu_fusion_attention(query, key, value, unsupported_mask, 0.25, False, 3, 3)
    assert not _can_use_npu_fusion_attention(query, key, value, None, 0.25, True, 3, 4)
    assert not _can_use_npu_fusion_attention(query, key, value, None, 1.0, False, 3, 3)

    query_fp64 = _NpuTensor((1, 2, 3, 4))
    query_fp64.dtype = msa.float64
    assert not _can_use_npu_fusion_attention(query_fp64, query_fp64, query_fp64, None, 0.0, False, 3, 3)

    query_3d = _NpuTensor((2, 3, 4))
    key_3d = _NpuTensor((2, 3, 4))
    value_3d = _NpuTensor((2, 3, 4))
    assert not _can_use_npu_fusion_attention(query_3d, key_3d, value_3d, None, 0.0, False, 3, 3)

    monkeypatch.setattr(mindspore, "get_context", lambda attr: mindspore.GRAPH_MODE)
    assert not _can_use_npu_fusion_attention(query, key, value, None, 0.0, False, 3, 3)


def test_sdpa_composite_zeroes_fully_masked_rows_and_gradients():
    """
    Feature: Composite SDPA matches PyTorch safe-softmax semantics for fully masked rows.
    Description: Check boolean and additive all-masked masks through the composite path.
    Expectation: Outputs and input gradients are finite zeros.
    """
    masks = (
        msa.tensor(np.zeros((2, 2), dtype=np.bool_)),
        msa.tensor(np.full((2, 2), -np.inf, dtype=np.float32)),
    )
    for attn_mask in masks:
        query = msa.tensor(np.ones((1, 2, 2), dtype=np.float32), requires_grad=True)
        key = msa.tensor(np.ones((1, 2, 2), dtype=np.float32), requires_grad=True)
        value = msa.tensor(np.arange(4, dtype=np.float32).reshape(1, 2, 2), requires_grad=True)

        output = msa.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask)

        np.testing.assert_array_equal(output.asnumpy(), np.zeros((1, 2, 2), dtype=np.float32))
        output.sum().backward()
        for tensor in (query, key, value):
            assert tensor.grad is not None
            grad = tensor.grad.asnumpy()
            assert np.isfinite(grad).all()
            np.testing.assert_array_equal(grad, np.zeros_like(grad))


def test_unmapped_ms_op_passes_through():
    """
    Feature: Unmapped MindSpore op handling.
    Description: Call an op outside the HyperParallel coverage (mint.acos) on a subclass.
    Expectation: The op runs directly, returns a plain tensor, and no hook is called.
    """
    _TorchFunctionTensor.calls.clear()
    x = _TorchFunctionTensor(msa.tensor([1.0, 0.0]))

    output = mint.acos(x)

    assert not isinstance(output, _TorchFunctionTensor)
    np.testing.assert_allclose(output.asnumpy(), np.arccos([1.0, 0.0]), rtol=1e-5, atol=1e-6)
    assert not _TorchFunctionTensor.calls


def test_disabled_torch_function_skips_bridge_dispatch():
    """
    Feature: Torch function disable context and the core bridge.
    Description: Call mint.add on a subclass inside DisableTorchFunctionSubclass.
    Expectation: The hook is skipped and the operator executes directly.
    """
    _TorchFunctionTensor.calls.clear()
    x = _TorchFunctionTensor(msa.tensor([1.0, 2.0]))
    y = _TorchFunctionTensor(msa.tensor([3.0, 4.0]))

    with msa.overrides.DisableTorchFunctionSubclass():
        output = mint.add(x, y)

    assert not isinstance(output, _TorchFunctionTensor)
    np.testing.assert_allclose(output.asnumpy(), [4.0, 6.0])
    assert not _TorchFunctionTensor.calls
