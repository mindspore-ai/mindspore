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
"""Tensor.to exposes actual copies once through the Torch dispatch protocol."""

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa
from mindspore.utils.ms_dispatch import MsDispatchMode

# These subclasses intentionally exercise the public subclass construction API.
# pylint: disable=protected-access


def _input(values=(2., 3.), dtype=msa.float32):
    return msa.tensor(values, dtype=dtype, device="cpu")


def _dispatch_tensor(local, action=None, requires_grad=False):
    """Wrap a local tensor and record each call to its dispatch handler."""
    calls = []

    class DispatchTensor(msa.Tensor):
        """Keep the local tensor available for ordinary protocol delegation."""

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            options = dict(kwargs or {})
            calls.append((func, args, options))
            if action is not None:
                return action(func, args, options)
            return func(args[0]._local_tensor, **options)

    tensor = msa.Tensor._make_subclass(DispatchTensor, local, requires_grad)
    tensor._local_tensor = local
    return tensor, calls


def _assert_call(calls, source, options):
    assert len(calls) == 1
    func, args, kwargs = calls[0]
    assert func is msa.ops.aten._to_copy.default
    assert len(args) == 1 and args[0] is source
    assert kwargs == options


def _assert_values(tensor, values):
    # Consuming the result also makes callback assertions valid in asynchronous mode.
    np.testing.assert_array_equal(ms.Tensor.asnumpy(tensor), values)


def test_cpu_reuses_transposed_cpu_storage():
    """
    Feature: Tensor.cpu on CPU views
    Description: Call cpu(non_blocking=True) on a transposed view and backpropagate its sum.
    Expectation: The result keeps the view pointer and strides, and the source receives unit gradients.
    """
    source = _input([[1., 2., 3.], [4., 5., 6.]]).requires_grad_()
    view = source.transpose(0, 1)
    result = view.cpu(non_blocking=True)
    assert result.device.type == "cpu"
    assert result.stride() == view.stride()
    assert result.data_ptr() == view.data_ptr()
    result.sum().backward()
    _assert_values(source.grad, np.ones((2, 3), np.float32))


@pytest.mark.parametrize("dtype", [msa.float32, msa.float64])
@pytest.mark.parametrize("copy", [False, True])
def test_to_dtype_dispatches_only_real_copies(dtype, copy):
    """
    Feature: Tensor.to dtype dispatch
    Description: Vary the target dtype and copy flag for a Tensor subclass.
    Expectation: Only a dtype change or a forced copy allocates new storage and dispatches once.
    """
    local = _input()
    source, calls = _dispatch_tensor(local)
    source_ptr = local.data_ptr()
    result = source.to(dtype, copy=copy)
    _assert_values(result, [2., 3.])
    assert result.dtype == dtype
    if copy or dtype != msa.float32:
        _assert_call(calls, source, {"dtype": dtype})
        assert result.data_ptr() != source_ptr
    else:
        assert not calls
        assert result.data_ptr() == source_ptr
    _assert_values(local, [2., 3.])
    assert local.dtype == msa.float32 and local.data_ptr() == source_ptr


@pytest.mark.parametrize("device", [None, "cpu"])
def test_to_copy_device_options(device):
    """
    Feature: Tensor.to device options
    Description: Force a copy with the CPU device specified or omitted.
    Expectation: The handler receives the resolved dtype, layout and device and returns a new allocation.
    """
    local = _input()
    source, calls = _dispatch_tensor(local)
    result = source.to(copy=True) if device is None else source.to(device, copy=True)
    _assert_values(result, [2., 3.])
    _assert_call(calls, source, {
        "dtype": msa.float32, "layout": msa.strided, "device": msa.device("cpu")})
    assert result.data_ptr() != local.data_ptr()


def test_to_dispatch_can_reject_conversion():
    """
    Feature: Tensor.to rejection by a subclass
    Description: Raise an exception from the conversion handler.
    Expectation: The caller sees the original exception after one dispatch and the input stays unchanged.
    """
    def reject(func, args, kwargs):
        raise RuntimeError("conversion rejected by the subclass")

    local = _input()
    source, calls = _dispatch_tensor(local, reject)
    with pytest.raises(RuntimeError, match="conversion rejected by the subclass"):
        _assert_values(source.to(msa.float64, copy=True), [2., 3.])
    _assert_call(calls, source, {"dtype": msa.float64})
    _assert_values(local, [2., 3.])


@pytest.mark.parametrize("replace_options", [False, True])
def test_to_dispatch_delegates_actual_source_and_options(replace_options):
    """
    Feature: Tensor.to delegation
    Description: Delegate the copy to a replacement tensor and optionally change the requested dtype.
    Expectation: A fresh allocation holds the replacement values in the delegated dtype.
    """
    target_dtype = msa.float32 if replace_options else msa.float64
    replacement = _input((7., 11.), target_dtype)

    def forward(func, args, kwargs):
        options = dict(kwargs)
        if replace_options:
            options["dtype"] = msa.float32
        return func(replacement, **options)

    local = _input()
    source, calls = _dispatch_tensor(local, forward)
    result = source.to(msa.float64, copy=False)
    _assert_values(result, [7., 11.])
    _assert_call(calls, source, {"dtype": msa.float64})
    assert result.dtype == target_dtype
    assert result.data_ptr() not in (local.data_ptr(), replacement.data_ptr())
    _assert_values(local, [2., 3.])
    _assert_values(replacement, [7., 11.])


def test_to_dispatch_follows_delegated_subclass():
    """
    Feature: Chained Tensor.to dispatch
    Description: Delegate a conversion from one subclass to a second subclass.
    Expectation: Each handler runs once and the result contains the second input in the requested dtype.
    """
    second, second_calls = _dispatch_tensor(_input((7., 11.)))
    first, first_calls = _dispatch_tensor(_input(), lambda func, args, kwargs: func(second, **kwargs))

    result = first.to(msa.float64)
    _assert_values(result, [7., 11.])
    assert result.dtype == msa.float64
    _assert_call(first_calls, first, {"dtype": msa.float64})
    _assert_call(second_calls, second, {"dtype": msa.float64})


def test_to_other_dispatch_can_return_its_own_result():
    """
    Feature: Tensor.to with a tensor argument
    Description: Return a sentinel from the handler for a non-blocking conversion.
    Expectation: The handler gets the requested device and dtype and the result shares the sentinel storage.
    """
    sentinel = _input((-1.,))
    local = _input()
    other = _input((5., 6., 7.), msa.float64)
    source, calls = _dispatch_tensor(local, lambda func, args, kwargs: sentinel)
    result = source.to(other, non_blocking=True)
    _assert_values(result, [-1.])
    _assert_call(calls, source, {
        "dtype": msa.float64, "device": msa.device("cpu"), "non_blocking": True})
    assert result.data_ptr() == sentinel.data_ptr()
    _assert_values(local, [2., 3.])
    _assert_values(other, [5., 6., 7.])


def test_to_other_matching_options_reuses_storage():
    """
    Feature: Tensor.to storage reuse
    Description: Pass another tensor with the same dtype and device but a different shape.
    Expectation: The original storage is reused without dispatching a copy.
    """
    local = _input()
    source, calls = _dispatch_tensor(local)
    result = source.to(_input((9.,)), copy=False)
    _assert_values(result, [2., 3.])
    assert result.data_ptr() == local.data_ptr()
    assert not calls


def test_to_dispatch_mode_continues_to_subclass():
    """
    Feature: Tensor.to dispatch order
    Description: Force a subclass conversion inside a forwarding MindSpore dispatch mode.
    Expectation: The mode observes ToCopy once before the subclass sees the default overload.
    """
    events = []

    class Observer(MsDispatchMode):
        def __ms_dispatch__(self, func, args=(), kwargs=None):
            events.append(("mode", func.name))
            return func(*args, **(kwargs or {}))

    def forward(func, args, kwargs):
        events.append(("subclass", func))
        return func(args[0]._local_tensor, **kwargs)

    source, calls = _dispatch_tensor(_input(), forward)
    with Observer():
        result = source.to(msa.float64, copy=True)
        _assert_values(result, [2., 3.])
    _assert_call(calls, source, {"dtype": msa.float64})
    assert events == [("mode", "ToCopy"), ("subclass", msa.ops.aten._to_copy.default)]


@pytest.mark.parametrize("use_default", [False, True])
def test_to_copy_operator_is_stable_and_callable(use_default):
    """
    Feature: ATen copy overload identity
    Description: Call the packet and its default overload with and without a target dtype.
    Expectation: Repeated lookups preserve identity and every call returns an independent copy.
    """
    packet = msa.ops.aten._to_copy
    assert isinstance(packet, msa._ops.OpOverloadPacket)
    assert packet is msa.ops.aten._to_copy
    assert isinstance(packet.default, msa._ops.OpOverload)
    assert packet.default is msa.ops.aten._to_copy.default
    assert packet.default.name() == "aten::_to_copy"
    op = packet.default if use_default else packet
    local = _input()
    for options in ({}, {"dtype": msa.float64}):
        result = op(local, **options)
        _assert_values(result, [2., 3.])
        assert result.dtype == options.get("dtype", msa.float32)
        assert result.data_ptr() != local.data_ptr()


def test_to_dispatch_not_implemented_does_not_copy():
    """
    Feature: Declined Tensor.to dispatch
    Description: Return NotImplemented from the only available handler.
    Expectation: The conversion raises TypeError after one dispatch.
    """
    source, calls = _dispatch_tensor(_input(), lambda func, args, kwargs: NotImplemented)
    with pytest.raises(TypeError, match="NotImplemented|implementation|dispatch"):
        _assert_values(source.to(msa.float64, copy=True), [2., 3.])
    _assert_call(calls, source, {"dtype": msa.float64})


def test_to_dispatch_rejects_missing_result_before_recording_grad():
    """
    Feature: Tensor.to result validation
    Description: Return None from the handler for an input that requires gradients.
    Expectation: The conversion rejects the missing tensor with TypeError.
    """
    source, calls = _dispatch_tensor(_input(), lambda func, args, kwargs: None, requires_grad=True)
    with pytest.raises(TypeError, match="ToCopy dispatch must return a Tensor"):
        _assert_values(source.to(msa.float64), [2., 3.])
    _assert_call(calls, source, {"dtype": msa.float64})


def test_to_dispatch_can_be_disabled():
    """
    Feature: Tensor.to dispatch guard
    Description: Force a dtype conversion inside the adapter dispatch guard.
    Expectation: The result has new storage and the requested dtype without invoking the handler.
    """
    local = _input()
    source, calls = _dispatch_tensor(local)
    with msa._C._DisableTorchDispatch():
        result = source.to(msa.float64, copy=True)
        _assert_values(result, [2., 3.])
    assert result.dtype == msa.float64
    assert result.data_ptr() != local.data_ptr()
    assert not calls


def test_to_dispatch_subclass_can_disable_and_forward():
    """
    Feature: Tensor.to delegation under a dispatch guard
    Description: Forward the original input from a handler with dispatch temporarily disabled.
    Expectation: The conversion completes with a single handler call.
    """
    def forward(func, args, kwargs):
        with msa._C._DisableTorchDispatch():
            return func(*args, **kwargs)

    source, calls = _dispatch_tensor(_input(), forward)
    result = source.to(msa.float64)
    _assert_values(result, [2., 3.])
    assert result.dtype == msa.float64
    _assert_call(calls, source, {"dtype": msa.float64})


@pytest.mark.parametrize("delegate", ["local", "replacement", "return_leaf"])
def test_to_dispatch_backward_targets_original_subclass(delegate):
    """
    Feature: Tensor.to backward through subclass dispatch
    Description: Delegate to local or replacement data, or return a leaf directly, then backpropagate.
    Expectation: Only the original subclass receives the gradient in its input dtype.
    """
    local = _input()
    replacement = msa.tensor([7., 11.], dtype=msa.float32, device="cpu", requires_grad=True)
    leaf = _input((7., 11.), msa.float64)

    def forward(func, args, kwargs):
        if func is msa.ops.aten._to_copy.default:
            if delegate == "return_leaf":
                return leaf
            actual_source = local if delegate == "local" else replacement
            return func(actual_source, **kwargs)
        with msa._C._DisableTorchDispatch():
            return func(*args, **kwargs)

    source, calls = _dispatch_tensor(local, forward, requires_grad=True)
    result = source.to(msa.float64, copy=True)
    _assert_values(result, [2., 3.] if delegate == "local" else [7., 11.])
    _assert_call(calls, source, {"dtype": msa.float64})
    assert result.dtype == msa.float64 and tuple(result.shape) == (2,)
    assert result.requires_grad and not result.is_leaf

    result.backward(_input((1.5, -2.), msa.float64))
    assert source.grad is not None
    assert source.grad.dtype == msa.float32 and tuple(source.grad.shape) == (2,)
    _assert_values(source.grad, [1.5, -2.])
    assert local.grad is None and replacement.grad is None
    _assert_values(local, [2., 3.])
    _assert_values(replacement, [7., 11.])
    assert source.requires_grad and source.is_leaf
    assert not local.requires_grad and replacement.requires_grad


def test_to_integer_does_not_record_grad():
    """
    Feature: Tensor.to conversion to integer
    Description: Convert a floating-point tensor that requires gradients to int64.
    Expectation: The integer result has no gradient function and does not require gradients.
    """
    source = msa.tensor([1., 2.], dtype=msa.float32, device="cpu", requires_grad=True)
    result = source.to(msa.int64)
    assert result.dtype == msa.int64
    assert not result.requires_grad
    assert result.grad_fn is None
