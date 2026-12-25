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
"""Tests for the Torch subclass protocol foundation exposed by MSAdapter."""

import numpy as np
import pytest

from mindspore import msadapter as msa

# The helpers and assertions intentionally reach into dispatcher internals.
# pylint: disable=protected-access


def _unwrap(value, cls):
    """Replace dispatch subclass instances with their local tensors."""
    if isinstance(value, cls):
        return value._local_tensor
    if isinstance(value, tuple):
        return tuple(_unwrap(item, cls) for item in value)
    if isinstance(value, list):
        return [_unwrap(item, cls) for item in value]
    return value


def _wrap(value, cls):
    """Wrap plain tensors back into the dispatch subclass."""
    if isinstance(value, msa.Tensor) and not isinstance(value, cls):
        wrapped = msa.Tensor._make_subclass(cls, value)
        wrapped._local_tensor = value
        return wrapped
    if isinstance(value, tuple):
        return tuple(_wrap(item, cls) for item in value)
    if isinstance(value, list):
        return [_wrap(item, cls) for item in value]
    return value


def _delegate_local(cls, func, args, kwargs):
    """Run ``func`` on unwrapped arguments and wrap the result back into ``cls``."""
    local_args = _unwrap(args, cls)
    local_kwargs = {key: _unwrap(value, cls) for key, value in (kwargs or {}).items()}
    return _wrap(func(*local_args, **local_kwargs), cls)


class _SubclassBase(msa.Tensor):
    """Common construction for the test subclasses."""

    def __new__(cls, local_tensor):
        tensor = msa.Tensor._make_subclass(cls, local_tensor)
        tensor._local_tensor = local_tensor
        return tensor

    def __init__(self, local_tensor):
        # The Tensor is created by Tensor._make_subclass in __new__.
        pass


class DTensor(_SubclassBase):
    """Native MindSpore dispatch subclass that forwards operators through __ms_dispatch__."""

    @classmethod
    def __ms_dispatch__(cls, func, args=(), kwargs=None):
        return _delegate_local(cls, func, args, kwargs)


class TorchFunctionTensor(_SubclassBase):
    """Subclass overriding the Torch ``__torch_function__`` protocol."""

    calls = []

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        cls.calls.append((func, types, args, kwargs or {}))
        return _delegate_local(cls, func, args, kwargs)


class TorchDispatchTensor(_SubclassBase):
    """Subclass overriding the Torch ``__torch_dispatch__`` protocol."""

    calls = []

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        cls.calls.append(func)
        return _delegate_local(cls, func, args, kwargs)


class BothHooksTensor(_SubclassBase):
    """Subclass overriding both Torch protocols, matching DTensor-style wrappers."""

    calls = []

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        cls.calls.append("function")
        return _delegate_local(cls, func, args, kwargs)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        cls.calls.append("dispatch")
        return _delegate_local(cls, func, args, kwargs)


class NotImplementedTensor(_SubclassBase):
    """Subclass whose protocol implementation always declines the operation."""

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):  # pylint: disable=unused-argument
        return NotImplemented


class SuperDelegateTensor(_SubclassBase):
    """Subclass delegating to the default hook through ``super()``."""

    calls = []

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        cls.calls.append(func.__name__)
        return super().__torch_function__(func, types, args, kwargs)


class SuperDelegateBothTensor(_SubclassBase):
    """Both hooks; the function hook delegates to the default implementation."""

    calls = []

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        cls.calls.append("function")
        return super().__torch_function__(func, types, args, kwargs)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        cls.calls.append("dispatch")
        return _delegate_local(cls, func, args, kwargs)


class ScalarFunction(msa.autograd.Function):
    """Custom Function whose output is a dispatch subclass scalar."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return DTensor(x.sum())

    @staticmethod
    def backward(ctx, grad_output):
        assert isinstance(grad_output, DTensor), type(grad_output)
        (saved_x,) = ctx.saved_tensors
        return grad_output * msa.ones_like(saved_x)


def test_base_tensor_torch_function_executes_operator():
    """
    Feature: Default ``Tensor.__torch_function__`` implementation.
    Description: Call the base hook with a plain Tensor and an identity operator.
    Expectation: The operator runs and returns the same tensor.
    """
    x = msa.tensor([1.0, 2.0])
    result = msa.Tensor.__torch_function__(lambda tensor: tensor, (msa.Tensor,), (x,))
    assert result is x


def test_base_tensor_torch_function_declines_non_tensor_types():
    """
    Feature: Default ``Tensor.__torch_function__`` type validation.
    Description: Call the base hook with a non-Tensor type in the types tuple.
    Expectation: The hook returns NotImplemented.
    """
    assert msa.Tensor.__torch_function__(lambda: None, (int,), ()) is NotImplemented


def test_inherited_torch_function_is_not_an_override():
    """
    Feature: Override detection for the default hook.
    Description: Check a plain Tensor and a native dispatch subclass inheriting the default hook.
    Expectation: ``has_torch_function`` returns False for both.
    """
    assert not msa.overrides.has_torch_function((msa.tensor([1.0]),))
    assert not msa.overrides.has_torch_function((DTensor(msa.tensor(1.0)),))


def test_overridden_torch_function_is_detected_and_dispatched():
    """
    Feature: Detection and dispatch of an overridden ``__torch_function__``.
    Description: Call ``handle_torch_function`` with a subclass that overrides the protocol.
    Expectation: The hook receives the call and the result is wrapped back into the subclass.
    """
    TorchFunctionTensor.calls.clear()
    overridden = TorchFunctionTensor(msa.tensor([1.0]))

    assert msa.overrides.has_torch_function((overridden,))
    result = msa.overrides.handle_torch_function(lambda value: value, (overridden,), overridden)

    assert isinstance(result, TorchFunctionTensor)
    assert result._local_tensor is overridden._local_tensor
    _, types, args, kwargs = TorchFunctionTensor.calls[-1]
    assert types == (TorchFunctionTensor,)
    assert args == (overridden,)
    assert kwargs == {}


def test_handle_torch_function_raises_for_declined_implementations():
    """
    Feature: NotImplemented fallback in ``handle_torch_function``.
    Description: Call the helper with a subclass whose hook returns NotImplemented.
    Expectation: A TypeError reporting that no implementation was found is raised.
    """
    declined = NotImplementedTensor(msa.tensor(1.0))
    with pytest.raises(TypeError, match="no implementation found"):
        msa.overrides.handle_torch_function(lambda: None, (declined,))


def test_dispatch_subclass_is_tensor_like():
    """
    Feature: ``is_tensor_like`` for native dispatch subclasses.
    Description: Check a plain Tensor and a subclass using the native ``__ms_dispatch__`` protocol.
    Expectation: Both values are reported as tensor-like.
    """
    local = msa.tensor([1.0, 2.0])
    dtensor = DTensor(local)

    assert msa.overrides.is_tensor_like(local)
    assert msa.overrides.is_tensor_like(dtensor)


def test_dispatch_grad_accepts_single_tensor_output():
    """
    Feature: ``autograd.grad`` accepts a single dispatch Tensor as outputs.
    Description: Pass a 0-D dispatch subclass loss directly instead of a one-element tuple.
    Expectation: The gradient is computed without iterating the 0-D tensor.
    """
    x = msa.tensor([2.0, 3.0], requires_grad=True)
    loss = ScalarFunction.apply(x)
    sens = DTensor(msa.tensor(1.0))

    (grad,) = msa.autograd.grad(loss, (x,), grad_outputs=(sens,))

    np.testing.assert_allclose(grad.asnumpy(), np.ones(2, dtype=np.float32))


def test_dispatch_grad_accepts_single_tensor_inputs_and_grad_outputs():
    """
    Feature: ``autograd.grad`` accepts single Tensor inputs and grad_outputs.
    Description: Pass one Tensor as inputs and one dispatch Tensor as grad_outputs.
    Expectation: The gradient is computed and matches the expected values.
    """
    x = msa.tensor([2.0, 3.0], requires_grad=True)
    loss = ScalarFunction.apply(x)
    sens = DTensor(msa.tensor(1.0))

    (grad,) = msa.autograd.grad((loss,), x, grad_outputs=sens)

    np.testing.assert_allclose(grad.asnumpy(), np.ones(2, dtype=np.float32))


def test_disable_torch_function_contexts_suppress_override_detection():
    """
    Feature: Torch-compatible disable contexts.
    Description: Detect an overridden hook inside DisableTorchFunction and DisableTorchFunctionSubclass.
    Expectation: Detection is suppressed inside each context and restored on exit.
    """
    overridden = TorchFunctionTensor(msa.tensor([1.0]))
    assert msa.overrides.has_torch_function((overridden,))

    with msa.overrides.DisableTorchFunction():
        assert not msa.overrides.has_torch_function((overridden,))
    assert msa.overrides.has_torch_function((overridden,))

    with msa.overrides.DisableTorchFunctionSubclass():
        assert not msa.overrides.has_torch_function((overridden,))
    assert msa.overrides.has_torch_function((overridden,))


def test_disable_context_supports_instance_reuse_and_nesting():
    """
    Feature: Disable context reuse and nesting.
    Description: Reuse one ``DisableTorchFunction`` instance in nested with blocks.
    Expectation: Override detection is suppressed inside and restored after the outer exit.
    """
    overridden = TorchFunctionTensor(msa.tensor([1.0]))
    context = msa.overrides.DisableTorchFunction()

    assert msa.overrides.has_torch_function((overridden,))
    with context:
        assert not msa.overrides.has_torch_function((overridden,))
        with context:
            assert not msa.overrides.has_torch_function((overridden,))
        assert not msa.overrides.has_torch_function((overridden,))
    assert msa.overrides.has_torch_function((overridden,))


def test_torch_dispatch_detection_and_disable():
    """
    Feature: ``__torch_dispatch__`` detection and disable contexts.
    Description: Check a plain Tensor, a dispatch subclass, and the disable contexts.
    Expectation: Detection matches the subclass; only DisableTorchDispatch suppresses it.
    """
    dispatched = TorchDispatchTensor(msa.tensor(1.0))

    assert msa.overrides.get_dispatch_flags((dispatched,))[1]
    assert msa.overrides.has_torch_dispatch((dispatched,))
    assert not msa.overrides.get_dispatch_flags((msa.tensor(1.0),))[1]
    assert not msa.overrides.has_torch_dispatch((msa.tensor(1.0),))
    with msa.overrides.DisableTorchDispatch():
        assert not msa.overrides.get_dispatch_flags((dispatched,))[1]
        assert not msa.overrides.has_torch_dispatch((dispatched,))
    assert msa.overrides.get_dispatch_flags((dispatched,))[1]
    # Function-disable contexts are independent and must not suppress dispatch.
    with msa.overrides.DisableTorchFunctionSubclass():
        assert msa.overrides.get_dispatch_flags((dispatched,))[1]
    with msa.overrides.DisableTorchFunction():
        assert msa.overrides.get_dispatch_flags((dispatched,))[1]


def test_get_dispatch_flags_reports_both_protocols():
    """
    Feature: Single-scan dispatch flags used by adapter entrypoints.
    Description: Query plain, function-only, dispatch-only and both-hooks subclasses.
    Expectation: The two protocols are reported independently for each disable context.
    """
    both = BothHooksTensor(msa.tensor(1.0))
    assert msa.overrides.get_dispatch_flags((msa.tensor([1.0]),)) == (False, False)
    assert msa.overrides.get_dispatch_flags((TorchFunctionTensor(msa.tensor(1.0)),)) == (True, False)
    assert msa.overrides.get_dispatch_flags((TorchDispatchTensor(msa.tensor(1.0)),)) == (False, True)
    assert msa.overrides.get_dispatch_flags((both,)) == (True, True)
    with msa.overrides.DisableTorchFunctionSubclass():
        assert msa.overrides.get_dispatch_flags((both,)) == (False, True)
    with msa.overrides.DisableTorchFunction():
        assert msa.overrides.get_dispatch_flags((both,)) == (False, True)
    with msa.overrides.DisableTorchDispatch():
        assert msa.overrides.get_dispatch_flags((both,)) == (True, False)


class _DispatchBaseTensor(_SubclassBase):
    """Base dispatch subclass used to verify subclass precedence."""

    calls = []

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):  # pylint: disable=unused-argument
        cls.calls.append(cls.__name__)
        return cls.__name__


class _DispatchDerivedTensor(_DispatchBaseTensor):
    """Derived dispatch subclass; must handle the call before its base."""


def test_torch_dispatch_prefers_the_most_derived_type():
    """
    Feature: ``__torch_dispatch__`` subclass precedence.
    Description: Pass a base and a derived dispatch subclass in one call.
    Expectation: The derived class handles the operation first.
    """
    _DispatchBaseTensor.calls.clear()
    base = _DispatchBaseTensor(msa.tensor(1.0))
    derived = _DispatchDerivedTensor(msa.tensor(1.0))

    result = msa.overrides.handle_torch_dispatch(lambda: None, (base, derived))

    assert result == "_DispatchDerivedTensor"
    assert _DispatchBaseTensor.calls == ["_DispatchDerivedTensor"]


def test_torch_disable_contexts_are_exposed_through_c():
    """
    Feature: Disable contexts exposed through ``msadapter._C``.
    Description: Check the aliases and instantiate each context.
    Expectation: Aliases match the overrides implementation and the contexts are usable.
    """
    assert msa._C.DisableTorchFunction is msa.overrides.DisableTorchFunction
    assert msa._C.DisableTorchFunctionSubclass is msa.overrides.DisableTorchFunctionSubclass
    assert msa._C._DisableTorchDispatch is msa.overrides.DisableTorchDispatch
    with msa._C.DisableTorchFunctionSubclass():
        pass
    with msa._C._DisableTorchDispatch():
        pass


def test_entrypoints_dispatch_with_real_unwrap_delegation():
    """
    Feature: Adapter entrypoints dispatch to hooks that unwrap and re-wrap.
    Description: Call ``linear`` and ``split`` on a subclass whose hook delegates on local tensors.
    Expectation: Results are subclass instances with correct values and no recursion.
    """
    TorchFunctionTensor.calls.clear()
    x = TorchFunctionTensor(msa.tensor([[1.0, 2.0]]))
    weight = msa.tensor([[3.0, 4.0]])

    output = msa.nn.functional.linear(x, weight)
    chunks = x.split([1, 1], dim=-1)

    assert isinstance(output, TorchFunctionTensor)
    np.testing.assert_allclose(output._local_tensor.asnumpy(), [[11.0]])
    assert all(isinstance(chunk, TorchFunctionTensor) for chunk in chunks)
    np.testing.assert_allclose(chunks[0]._local_tensor.asnumpy(), [[1.0]])
    np.testing.assert_allclose(chunks[1]._local_tensor.asnumpy(), [[2.0]])
    assert [func.__name__ for func, _, _, _ in TorchFunctionTensor.calls] == ["linear", "split"]


def test_diff_call_forms_match_reference():
    """
    Feature: ``diff`` call argument forms.
    Description: Call ``msa.diff`` and ``Tensor.diff`` with default, positional and keyword args.
    Expectation: All forms produce the same values, including scalar tensor n/dim arguments.
    """
    x = msa.tensor([1, 3, 2], dtype=msa.int64)
    expected = np.array([2, -1])

    np.testing.assert_array_equal(msa.diff(x).asnumpy(), expected)
    np.testing.assert_array_equal(msa.diff(x, 1, -1).asnumpy(), expected)
    np.testing.assert_array_equal(msa.diff(x, n=1, dim=-1).asnumpy(), expected)
    np.testing.assert_array_equal(x.diff().asnumpy(), expected)
    np.testing.assert_array_equal(x.diff(1, -1).asnumpy(), expected)
    np.testing.assert_array_equal(x.diff(n=1, dim=-1).asnumpy(), expected)

    result = msa.diff(x, n=msa.tensor(2, dtype=msa.int64), dim=msa.tensor(0, dtype=msa.int64))
    np.testing.assert_array_equal(result.asnumpy(), [-3])


def test_diff_dispatches_subclass_through_core_bridge():
    """
    Feature: ``diff`` subclass dispatch via the core protocol bridge.
    Description: Call module-level ``diff`` and ``Tensor.diff`` on a ``__torch_function__`` subclass.
    Expectation: The underlying core operations dispatch to the hook and outputs keep the subclass.
    """
    TorchFunctionTensor.calls.clear()
    x = TorchFunctionTensor(msa.tensor([1, 3, 2], dtype=msa.int64))

    result = msa.diff(x)
    assert isinstance(result, TorchFunctionTensor)
    np.testing.assert_array_equal(result._local_tensor.asnumpy(), [2, -1])
    assert TorchFunctionTensor.calls
    assert all(func is not msa.diff and func is not msa.Tensor.diff
               for func, _, _, _ in TorchFunctionTensor.calls)

    TorchFunctionTensor.calls.clear()
    result = x.diff(n=1, dim=-1)
    assert isinstance(result, TorchFunctionTensor)
    np.testing.assert_array_equal(result._local_tensor.asnumpy(), [2, -1])
    assert TorchFunctionTensor.calls
    assert all(func is not msa.diff and func is not msa.Tensor.diff
               for func, _, _, _ in TorchFunctionTensor.calls)


def test_register_hook_dispatches_to_local_tensor():
    """
    Feature: Tensor.register_hook delegates to __torch_function__.
    Description: Register through a wrapper whose gradient node is independent of its local tensor.
    Expectation: The hook transforms the local gradient until its handle is removed.
    """
    local = msa.tensor([1.0], requires_grad=True)
    # Dispatch must precede the gradient check so the local tensor decides.
    wrapper = msa.Tensor._make_subclass(TorchFunctionTensor, local, False)
    wrapper._local_tensor = local
    TorchFunctionTensor.calls.clear()
    seed = msa.tensor([3.0])

    handle = wrapper.register_hook(lambda grad: grad * 2)
    try:
        local.backward(seed)
        np.testing.assert_array_equal(local.grad.asnumpy(), [6.0])
        assert [call[0] for call in TorchFunctionTensor.calls] == [msa.Tensor.register_hook]
    finally:
        handle.remove()
        TorchFunctionTensor.calls.clear()

    local.grad = None
    local.backward(seed)
    np.testing.assert_array_equal(local.grad.asnumpy(), [3.0])


@pytest.mark.parametrize("subclass", [False, True])
def test_register_hook_rejects_disabled_leaf(subclass):
    """
    Feature: Tensor.register_hook checks the current gradient flag.
    Description: Register on a fresh leaf and again after enabling and disabling gradients.
    Expectation: Both registrations fail and a hook installed while enabled survives freezing.
    """
    x = msa.tensor([1.0])
    if subclass:
        x = msa.Tensor._make_subclass(_SubclassBase, x, False)
    error = "cannot register a hook on a tensor that doesn't require gradient"
    with pytest.raises(RuntimeError, match=error):
        x.register_hook(lambda grad: grad * 3)
    assert not x.requires_grad

    x.requires_grad_(True)
    handle = x.register_hook(lambda grad: grad * 2)
    try:
        x.requires_grad_(False)
        with pytest.raises(RuntimeError, match=error):
            x.register_hook(lambda grad: grad * 3)
        assert not x.requires_grad
        x.requires_grad_(True)
        x.backward(msa.tensor([1.0]))
        np.testing.assert_array_equal(x.grad.asnumpy(), [2.0])
    finally:
        handle.remove()


def test_disable_subclass_context_keeps_dispatch_bridge():
    """
    Feature: Independence of the two disable mechanisms.
    Description: Call ``linear`` on a both-hooks subclass inside DisableTorchFunctionSubclass.
    Expectation: __torch_function__ is skipped while __torch_dispatch__ still handles the op.
    """
    BothHooksTensor.calls.clear()
    x = BothHooksTensor(msa.tensor([[1.0, 2.0]]))
    weight = msa.tensor([[3.0, 4.0]])

    with msa.overrides.DisableTorchFunctionSubclass():
        output = msa.nn.functional.linear(x, weight)

    assert BothHooksTensor.calls == ["dispatch"]
    assert isinstance(output, BothHooksTensor)
    np.testing.assert_allclose(output.asnumpy(), [[11.0]])


def test_default_hook_wraps_results_for_super_delegation():
    """
    Feature: Default hook result conversion for ``super()`` delegation.
    Description: A subclass delegates to Tensor.__torch_function__ through super()
                 while forwarding still-wrapped arguments to linear and split.
    Expectation: The default hook converts Tensor results back into the subclass.
    """
    SuperDelegateTensor.calls.clear()
    x = SuperDelegateTensor(msa.tensor([[1.0, 2.0]]))
    weight = msa.tensor([[3.0, 4.0]])

    output = msa.nn.functional.linear(x, weight)
    chunks = x.split([1, 1], dim=-1)

    assert isinstance(output, SuperDelegateTensor)
    np.testing.assert_allclose(output.asnumpy(), [[11.0]])
    assert all(isinstance(chunk, SuperDelegateTensor) for chunk in chunks)
    np.testing.assert_allclose(chunks[0].asnumpy(), [[1.0]])
    np.testing.assert_allclose(chunks[1].asnumpy(), [[2.0]])
    assert SuperDelegateTensor.calls == ["linear", "split"]


def test_super_delegation_continues_into_dispatch():
    """
    Feature: Separate disable semantics for function and dispatch hooks.
    Description: A both-hooks subclass delegates to the default function hook, which
                 disables only function dispatch while forwarding wrapped arguments.
    Expectation: The operator still reaches __torch_dispatch__ and keeps the subclass.
    """
    SuperDelegateBothTensor.calls.clear()
    x = SuperDelegateBothTensor(msa.tensor([[1.0, 2.0]]))
    weight = msa.tensor([[3.0, 4.0]])

    output = msa.nn.functional.linear(x, weight)

    assert SuperDelegateBothTensor.calls == ["function", "dispatch"]
    assert isinstance(output, SuperDelegateBothTensor)
    np.testing.assert_allclose(output.asnumpy(), [[11.0]])


def test_delete_tensor_grad_clears_without_error():
    """
    Feature: Deleting ``Tensor.grad`` through the MSAdapter attribute wrapper.
    Description: Set a gradient value, delete it with ``del``, then read the attribute.
    Expectation: Deletion completes without AttributeError and ``grad`` is None.
    """
    x = msa.tensor([1.0, 2.0])
    x.grad = msa.tensor([0.5, 0.5])

    del x.grad

    assert x.grad is None
