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
"""Tensor subclass construction and Parameter wrapping contracts (A09/B01/B02)."""

# These regressions intentionally inspect private construction APIs and exact subclass identity.
# pylint: disable=protected-access,unidiomatic-typecheck
import gc
import weakref

import numpy as np
import pytest

from mindspore import msadapter as msa
from mindspore._c_expression import _DisableMsDispatchMode
from mindspore.common.api import _pynative_executor
from mindspore.graph._parse.parser import convert_to_ms_tensor
from mindspore.ops import GradOperation


class LayoutTensor(msa.Tensor):
    """Small native subclass with layout metadata and subclass-preserving detach."""

    def __new__(cls, data, require_grad=True):
        result = msa.Tensor._make_subclass(cls, data, require_grad=require_grad)
        result._layout = ("shard", 0)
        return result

    @property
    def layout(self):
        return self._layout

    def detach(self):
        result = msa.Tensor._make_subclass(type(self), self, False)
        result._layout = self.layout
        return result


@pytest.mark.parametrize("source_requires_grad", [False, True])
@pytest.mark.parametrize("requested_requires_grad", [False, True])
def test_subclass_explicit_leaf_flags(source_requires_grad, requested_requires_grad):
    """
    Feature: Explicit Tensor subclass leaf construction.
    Description: Construct a subclass with each combination of source and requested gradient flags.
    Expectation: The leaf has independent gradient state without changing the source.
    """
    source = msa.tensor([2.0, 3.0], requires_grad=source_requires_grad)
    result = LayoutTensor(source, requested_requires_grad)
    assert result.is_leaf
    assert result.requires_grad == requested_requires_grad
    assert source.requires_grad == source_requires_grad
    result.requires_grad_(not requested_requires_grad)
    assert source.requires_grad == source_requires_grad


def test_subclass_nonleaf_storage_and_gradient():
    """
    Feature: Subclass leaf isolation and storage aliasing.
    Description: Wrap a nonleaf and backpropagate through the new leaf.
    Expectation: Storage is initially shared, while gradients stop at the new leaf.
    """
    source = msa.tensor([2.0, 3.0], requires_grad=True)
    nonleaf = source * 3
    result = LayoutTensor(nonleaf)
    assert result.data_ptr() == nonleaf.data_ptr()
    (result * 2).sum().backward()
    np.testing.assert_array_equal(result.grad.asnumpy(), [2.0, 2.0])
    assert source.grad is None
    assert nonleaf.requires_grad and not nonleaf.is_leaf


def test_subclass_two_argument_compatibility():
    """
    Feature: Native two-argument dispatch wrapper compatibility.
    Description: Wrap a nonleaf using the historical two-argument overload.
    Expectation: Its autograd history is shared and reaches the original input.
    """
    source = msa.tensor([2.0, 3.0], requires_grad=True)
    nonleaf = source * 3
    result = msa.Tensor._make_subclass(LayoutTensor, nonleaf)
    assert not result.is_leaf
    (result * 2).sum().backward()
    np.testing.assert_array_equal(source.grad.asnumpy(), [6.0, 6.0])


def test_inherited_initializer_retains_native_state():
    """
    Feature: Native subclass initialization protocol.
    Description: Instantiate a two-argument subclass inheriting Adapter Tensor.__init__.
    Expectation: The already initialized wrapper and its source keep their gradient flags.
    """
    class InheritedInit(msa.Tensor):
        def __new__(cls, data):
            return msa.Tensor._make_subclass(cls, data)

    source = msa.tensor([2.0], requires_grad=True)
    result = InheritedInit(source)
    assert source.requires_grad and result.requires_grad
    ordinary = msa.Tensor(source.detach())
    assert not ordinary.requires_grad


def test_explicit_subclass_does_not_inherit_parameter_info():
    """
    Feature: Subclass parameter metadata isolation.
    Description: Construct a frozen subclass from a trainable Parameter.
    Expectation: The source parameter stays trainable and the subclass does not inherit its ParamInfo.
    """
    source = msa.nn.Parameter(msa.tensor([2.0]))
    original_info = source.param_info
    result = LayoutTensor(source, False)
    assert result.param_info is None
    assert source.param_info is original_info
    assert source.requires_grad and not result.requires_grad


@pytest.mark.parametrize("args, kwargs", [
    ((object, None), {}),
    ((42, None), {}),
    ((LayoutTensor, 1), {}),
    ((LayoutTensor,), {}),
])
def test_subclass_invalid_arguments(args, kwargs):
    """
    Feature: Safe native subclass argument validation.
    Description: Pass a non-Tensor class, a non-Tensor input or missing arguments.
    Expectation: TypeError is raised before allocating an incompatible Python object.
    """
    with pytest.raises(TypeError):
        msa.Tensor._make_subclass(*args, **kwargs)


@pytest.mark.parametrize("flag", [None, 0, 1, "True"])
def test_subclass_requires_boolean(flag):
    """
    Feature: Strict subclass requires-grad contract.
    Description: Pass non-boolean values as the explicit third argument.
    Expectation: TypeError is raised without modifying the input gradient flag.
    """
    source = msa.tensor([2.0], requires_grad=True)
    with pytest.raises(TypeError, match="bool"):
        msa.Tensor._make_subclass(LayoutTensor, source, flag)
    assert source.requires_grad


def test_native_bridge_preserves_nonleaf():
    """
    Feature: Python Tensor conversion at native boundaries.
    Description: Convert an existing nonleaf Python Tensor through the parser callback.
    Expectation: Conversion returns the same object and retains the gradient edge.
    """
    source = msa.tensor([2.0, 3.0], requires_grad=True)
    nonleaf = source * 3
    converted = convert_to_ms_tensor(nonleaf)
    assert converted is nonleaf
    converted.sum().backward()
    np.testing.assert_array_equal(source.grad.asnumpy(), [3.0, 3.0])


@pytest.mark.parametrize("requires_grad", [False, True])
def test_parameter_retains_subclass_and_registration(requires_grad):
    """
    Feature: Custom Tensor Parameter wrapping.
    Description: Wrap and register a layout-carrying subclass with either gradient flag.
    Expectation: Type and layout survive, metadata is independent and Module discovers the parameter.
    """
    source = LayoutTensor(msa.tensor([2.0, 3.0]))
    parameter = msa.nn.Parameter(source, requires_grad=requires_grad)
    assert type(parameter) is LayoutTensor
    assert isinstance(parameter, msa.nn.Parameter)
    assert not isinstance(source, msa.nn.Parameter)
    assert parameter.meta is False
    assert parameter.layout == source.layout
    assert parameter.data_ptr() == source.data_ptr()
    assert parameter.is_leaf and parameter.requires_grad == requires_grad
    assert source.requires_grad
    module = msa.nn.Module()
    module.register_parameter("weight", parameter)
    assert dict(module.named_parameters())["weight"] is parameter
    second = msa.nn.Parameter(parameter, requires_grad=not requires_grad)
    assert type(second) is LayoutTensor
    assert second.param_info is not parameter.param_info
    assert parameter.requires_grad == requires_grad
    if requires_grad:
        for _ in range(2):
            (parameter * 2).sum().backward()
        np.testing.assert_array_equal(parameter.grad.asnumpy(), [4.0, 4.0])
        assert source.grad is None


def test_subclass_parameter_default_weight_gradient():
    """
    Feature: Automatic weight collection for custom Tensor parameters.
    Description: Differentiate without supplying an explicit weight list.
    Expectation: The detached subclass is collected as a parameter leaf.
    """
    parameter = msa.nn.Parameter(LayoutTensor(msa.tensor([2.0, 3.0])))

    def net(x):
        return (parameter * x).sum()

    x = msa.tensor([5.0, 7.0], requires_grad=True)
    old_grad_flag = _pynative_executor.grad_flag()
    try:
        gradients = GradOperation(get_by_list=True)(net)(x)
    finally:
        _pynative_executor.set_grad_flag(old_grad_flag)
    assert len(gradients) == 1
    np.testing.assert_array_equal(gradients[0].asnumpy(), [5.0, 7.0])


def test_requires_grad_method_dispatch():
    """
    Feature: Tensor subclass overrides of requires_grad_.
    Description: Intercept an integer tensor's calls before the default dtype check.
    Expectation: Only valid arguments reach the hook, with their original calling convention.
    """
    class OverrideTensor(msa.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            assert func is msa.Tensor.requires_grad_
            assert types == (cls,) and args[0] is tensor
            return args[1:], kwargs

    tensor = msa.Tensor._make_subclass(OverrideTensor, msa.tensor([1], dtype=msa.int32), False)
    assert tensor.requires_grad_() == ((), {})
    assert tensor.requires_grad_(True) == ((True,), {})
    assert tensor.requires_grad_(requires_grad=False) == ((), {"requires_grad": False})
    for flag in (1, None):
        with pytest.raises(TypeError, match="bool"):
            tensor.requires_grad_(flag)
    assert not tensor.requires_grad


def test_requires_grad_method_nonleaf():
    """
    Feature: Gradient requests on a nonleaf Tensor.
    Description: Repeat the enabled flag, then attempt to disable it.
    Expectation: Only disabling fails and the original gradient edge survives.
    """
    source = msa.tensor([2.0], requires_grad=True)
    result = source * 3
    assert result.requires_grad_(True) is result
    with pytest.raises(RuntimeError, match="leaf"):
        result.requires_grad_(False)
    result.sum().backward()
    np.testing.assert_array_equal(source.grad.asnumpy(), [3.0])


def test_requires_grad_method_dtype():
    """
    Feature: Gradient requests on integer Tensor leaves.
    Description: Explicitly freeze an integer leaf, then request gradients.
    Expectation: Only enabling gradients fails and the flag remains false.
    """
    tensor = msa.tensor([1], dtype=msa.int32)
    assert tensor.requires_grad_(False) is tensor
    with pytest.raises(RuntimeError, match="floating point"):
        tensor.requires_grad_()
    assert not tensor.requires_grad


def test_parameter_rejects_invalid_detach():
    """
    Feature: Parameter custom detach contract.
    Description: A custom subclass returns itself or loses its type during detach.
    Expectation: Parameter wrapping fails explicitly without changing the source gradient flag.
    """
    class IdentityDetach(LayoutTensor):
        def detach(self):
            return self

    class TypeLosingDetach(LayoutTensor):
        def detach(self):
            return msa.tensor([2.0])

    for cls in (IdentityDetach, TypeLosingDetach):
        source = cls(msa.tensor([2.0]))
        with pytest.raises(RuntimeError, match="same subclass"):
            msa.nn.Parameter(source, requires_grad=False)
        assert source.requires_grad
        assert not isinstance(source, msa.nn.Parameter)


def test_parameter_plain_empty_and_repeated():
    """
    Feature: Ordinary Parameter construction compatibility.
    Description: Wrap ordinary Tensor/Parameter inputs and construct empty or uninitialized parameters.
    Expectation: New leaves own their gradient flags without resetting the original input.
    """
    source = msa.tensor([2.0], requires_grad=True)
    first = msa.nn.Parameter(source, requires_grad=False)
    second = msa.nn.Parameter(first, requires_grad=True)
    assert source.requires_grad and not first.requires_grad and second.requires_grad
    assert first.is_leaf and second.is_leaf
    assert first.param_info is not second.param_info
    assert msa.nn.Parameter().numel() == 0
    assert msa.nn.UninitializedParameter().numel() == 0


def test_subclass_wrapper_is_released():
    """
    Feature: Subclass Python/native lifetime.
    Description: Drop the last reference to a native-created custom subclass.
    Expectation: The wrapper is collected without a Python-to-native ownership cycle.
    """
    result = LayoutTensor(msa.tensor([2.0]))
    reference = weakref.ref(result)
    del result
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize("requires_grad", [False, True])
@pytest.mark.parametrize("source_kind", ["tensor", "parameter", "nonleaf"])
def test_inherited_initializer_honors_explicit_gradient(requires_grad, source_kind):
    """
    Feature: Explicit gradient flags on inherited Tensor initialization.
    Description: Forward requires_grad from the subclass's __new__ to _make_subclass.
    Expectation: The new leaf honors the flag without changing source metadata or history.
    """
    class InheritedInit(msa.Tensor):
        def __new__(cls, data, *, requires_grad):
            return msa.Tensor._make_subclass(cls, data, requires_grad)

    base = msa.tensor([2.0], requires_grad=True)
    if source_kind == "nonleaf":
        source = base * 3
    elif source_kind == "parameter":
        source = msa.nn.Parameter(base, requires_grad=not requires_grad)
    else:
        source = msa.tensor([2.0], requires_grad=not requires_grad)
    original_grad = source.requires_grad
    original_leaf = source.is_leaf
    original_info = source.param_info
    result = InheritedInit(source, requires_grad=requires_grad)
    assert result.requires_grad == requires_grad
    assert result.is_leaf and result.param_info is None
    assert result.data_ptr() == source.data_ptr()
    assert source.requires_grad == original_grad
    assert source.is_leaf == original_leaf
    assert source.param_info is original_info
    result.requires_grad_(not requires_grad)
    assert source.requires_grad == original_grad
    if source_kind == "nonleaf":
        source.sum().backward()
        np.testing.assert_array_equal(base.grad.asnumpy(), [3.0])


def test_native_bridge_preserves_nonleaf_subclass():
    """
    Feature: Subclass conversion at native boundaries.
    Description: Convert a historical subclass wrapper sharing a nonleaf's autograd history.
    Expectation: The object and subclass survive and backward reaches the source.
    """
    source = msa.tensor([2.0], requires_grad=True)
    wrapped = msa.Tensor._make_subclass(LayoutTensor, source * 3)
    converted = convert_to_ms_tensor(wrapped)
    assert converted is wrapped
    converted.sum().backward()
    np.testing.assert_array_equal(source.grad.asnumpy(), [3.0])


@pytest.mark.parametrize("requires_grad", [False, True])
def test_explicit_dispatch_subclass_lifetime(requires_grad):
    """
    Feature: Explicit subclass leaves with ms_dispatch metadata.
    Description: Construct a dispatch subclass with an explicit flag and drop the wrapper.
    Expectation: Source state is unchanged and dispatch metadata does not retain the wrapper.
    """
    class DispatchTensor(msa.Tensor):
        def __new__(cls, data, *, requires_grad):
            return msa.Tensor._make_subclass(cls, data, requires_grad)

        @classmethod
        def __ms_dispatch__(cls, func, args=(), kwargs=None):
            raise AssertionError("Construction must not dispatch operators")

    source = msa.tensor([2.0], requires_grad=not requires_grad)
    result = DispatchTensor(source, requires_grad=requires_grad)
    assert result.requires_grad == requires_grad and result.is_leaf
    assert source.requires_grad == (not requires_grad)
    reference = weakref.ref(result)
    del result
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize("requires_grad", [False, True])
@pytest.mark.parametrize("keyword_data", [False, True])
def test_parameter_subclass_wrapping_skips_second_initialization(requires_grad, keyword_data):
    """
    Feature: Rewrapping a real Parameter subclass.
    Description: Wrap a Parameter subclass whose initializer requires layout, twice with different gradient flags.
    Expectation: Each detach initializes once; layout, independent metadata and source gradient flags survive.
    """
    initializations = []

    class LayoutParameter(msa.nn.Parameter):
        """Parameter subclass with a required layout constructor argument."""

        def __new__(cls, data, layout):
            return msa.Tensor._make_subclass(cls, data, False)

        def __init__(self, data, layout):
            initializations.append(layout)
            self._layout = layout

        @property
        def layout(self):
            return self._layout

        def detach(self):
            return LayoutParameter(self, self.layout)

    layout = ("shard", 0)
    source = LayoutParameter(msa.tensor([2.0]), layout)
    source.requires_grad_(True)
    if keyword_data:
        result = msa.nn.Parameter(data=source, requires_grad=requires_grad)
    else:
        result = msa.nn.Parameter(source, requires_grad)
    repeated = msa.nn.Parameter(result, requires_grad=not requires_grad)
    assert initializations == [layout, layout, layout]
    assert type(result) is LayoutParameter and type(repeated) is LayoutParameter
    assert result is not source and repeated is not result
    assert result.layout == repeated.layout == source.layout == layout
    assert result.param_info is not repeated.param_info
    assert result.is_leaf and repeated.is_leaf
    assert result.requires_grad == requires_grad
    assert repeated.requires_grad == (not requires_grad)
    assert source.requires_grad
    assert result.data_ptr() == repeated.data_ptr() == source.data_ptr()
    module = msa.nn.Module()
    module.register_parameter("weight", repeated)
    assert dict(module.named_parameters())["weight"] is repeated


def test_explicit_dispatch_leaf_backward_and_release():
    """
    Feature: Explicit native subclass leaves with dispatch user data.
    Description: Construct with three arguments, dispatch real operations, backpropagate, and drop local references.
    Expectation: Only the new leaf receives gradients and its wrapper is released while the source stays alive.
    """
    dispatched_ops = []

    class DispatchLeaf(msa.Tensor):
        """Forward native callbacks without unwrapping to the source Tensor."""

        @classmethod
        def __ms_dispatch__(cls, func, args=(), kwargs=None):
            assert not kwargs
            dispatched_ops.append(func.name)
            # Passing the same subclass arguments back to the operator would re-enter this callback.
            with _DisableMsDispatchMode():
                return func(*args)

    source = msa.tensor([2.0, 3.0], requires_grad=True)
    nonleaf = source * 3

    def run_backward():
        leaf = msa.Tensor._make_subclass(DispatchLeaf, nonleaf, True)
        reference = weakref.ref(leaf)
        assert leaf.is_leaf and leaf.requires_grad
        assert leaf.data_ptr() == nonleaf.data_ptr()
        loss = (leaf * 2).sum()
        loss.backward()
        assert dispatched_ops
        np.testing.assert_array_equal(leaf.grad.asnumpy(), [2.0, 2.0])
        assert source.grad is None
        assert source.requires_grad and not nonleaf.is_leaf
        # All local graph, gradient and wrapper references leave scope together.
        return reference

    reference = run_backward()
    gc.collect()
    assert reference() is None
    assert source.grad is None


def test_dispatch_subclass_data_preserves_layout():
    """
    Feature: Tensor.data on a Python dispatch subclass.
    Description: Read data from a layout-carrying leaf without retaining the original wrapper.
    Expectation: The result shares storage, preserves the layout and has independent gradient state.
    """
    class Shard(LayoutTensor):
        """Layout-aware tensor with a native dispatch hook."""

        @classmethod
        def __ms_dispatch__(cls, func, args=(), kwargs=None):
            assert not kwargs
            return func(*args)

    source = msa.tensor([1.0, 2.0])
    leaf = Shard(source)
    data = leaf.data
    assert type(data) is Shard and data is not leaf
    assert data.layout == leaf.layout
    assert data.data_ptr() == source.data_ptr()
    assert not data.requires_grad and leaf.requires_grad
    reference = weakref.ref(leaf)
    del leaf
    gc.collect()
    assert reference() is None
