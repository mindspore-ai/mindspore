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
"""Regression coverage for the native Tensor subclass constructor."""

import numpy as np
import pytest

import mindspore as ms
from mindspore import Parameter, Tensor, mint
from mindspore._c_expression import _DisableMsDispatchMode, run_backward
from mindspore.graph.api import _pynative_executor
from mindspore.ops.auto_generate import inplace_copy
from tests.mark_utils import arg_mark


class SubTensor(Tensor):
    """A Tensor subclass with the native autograd properties."""


@pytest.fixture(autouse=True)
def pynative_mode():
    """Run each constructor test in PyNative mode."""
    mode = ms.get_context("mode")
    ms.set_context(mode=ms.PYNATIVE_MODE)
    try:
        yield
    finally:
        ms.set_context(mode=mode)


@pytest.fixture
def grad_recording():
    """Record autograd history for operations outside value_and_grad."""
    enable_grad = _pynative_executor.enable_grad()
    grad_flag = _pynative_executor.grad_flag()
    _pynative_executor.set_enable_grad(True)
    _pynative_executor.set_grad_flag(True)
    try:
        yield
    finally:
        _pynative_executor.set_grad_flag(grad_flag)
        _pynative_executor.set_enable_grad(enable_grad)


def _tensor(values, dtype=ms.float32):
    tensor = Tensor(values, dtype, device="CPU")
    if ms.get_context("device_target") == "Ascend":
        return tensor.move_to("Ascend")
    return tensor


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("source_grad", [False, True])
@pytest.mark.parametrize("requested_grad", [False, True])
@pytest.mark.parametrize("by_keyword", [False, True])
def test_make_subclass_explicit_grad(source_grad, requested_grad, by_keyword):
    """
    Feature: Tensor._make_subclass
    Description: Construct a Tensor subclass with an explicit gradient flag.
    Expectation: The result is an independent leaf whose flag matches the request.
    """
    data = _tensor([3.0])
    data.requires_grad_(source_grad)
    # Check native Tensor properties directly.
    # pylint: disable=protected-access
    if by_keyword:
        result = Tensor._make_subclass(SubTensor, data, require_grad=requested_grad)
    else:
        result = Tensor._make_subclass(SubTensor, data, requested_grad)

    assert type(result) is SubTensor  # pylint: disable=unidiomatic-typecheck
    assert data._requires_grad is source_grad
    assert result._requires_grad is requested_grad
    assert result._is_leaf is True
    assert result.device == data.device
    assert result.data_ptr() == data.data_ptr()
    result.requires_grad_(not requested_grad)
    assert data._requires_grad is source_grad


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("requested_grad", [False, True])
def test_make_subclass_meta_shell(requested_grad):
    """
    Feature: Tensor._make_subclass
    Description: Construct a subclass from a storage-less meta shell.
    Expectation: The shell stays unchanged and the result takes the explicit flag.
    """
    with ms.DeviceCtx("meta"):
        shell = mint.empty((4, 3), dtype=ms.float32)
    # pylint: disable=protected-access
    result = Tensor._make_subclass(SubTensor, shell, requested_grad)

    assert shell._requires_grad is False
    assert result._requires_grad is requested_grad
    assert result._is_leaf is True
    assert result.device == "meta"
    assert result.shape == (4, 3)
    assert result.stride() == shell.stride()
    assert result.data_ptr() == 0


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_make_subclass_explicit_grad_registers_dispatch():
    """
    Feature: Tensor._make_subclass
    Description: Construct a subclass that overrides MindSpore dispatch.
    Expectation: A PyNative operation on the explicitly constructed wrapper invokes the handler.
    """
    data = _tensor([1.0])
    operations = []

    class DispatchTensor(Tensor):
        """A subclass that routes operations to the local Tensor."""

        @classmethod
        def __ms_dispatch__(cls, func, args=(), kwargs=None):
            operations.append(func.name)
            with _DisableMsDispatchMode():
                return func(data, *args[1:], **(kwargs or {}))

    # pylint: disable=protected-access
    result = Tensor._make_subclass(DispatchTensor, data, True)
    value = mint.sin(result)
    np.testing.assert_allclose(value.asnumpy(), np.sin([1.0]), rtol=1e-6)
    assert operations == ["Sin"]
    assert result._requires_grad is True
    assert data._requires_grad is False


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.usefixtures("grad_recording")
@pytest.mark.parametrize("requested_grad", [False, True])
def test_make_subclass_detaches_nonleaf(requested_grad):
    """
    Feature: Tensor._make_subclass
    Description: Wrap a Tensor with an existing connection to an upstream leaf.
    Expectation: The source graph remains intact and the result builds its own history.
    """
    source = _tensor([3.0])
    source.requires_grad_(True)
    data = mint.mul(source, 2.0)
    # pylint: disable=protected-access
    original_node = data._grad_node.name()
    result = Tensor._make_subclass(SubTensor, data, requested_grad)

    assert data._requires_grad is True
    assert data._is_leaf is False
    assert data._grad_node.name() == original_node
    assert result._is_leaf is True
    assert result._requires_grad is requested_grad
    if not requested_grad:
        assert result._grad_node is None
        # Native register_hook enables gradients on a fresh input leaf.
        handle = result.register_hook(lambda grad: grad)
        handle.remove()
        assert result._requires_grad is True
    loss = result.sum()
    run_backward((loss,), None, None, False, None, allow_unreachable=True, accumulate_grad=True)
    assert source._grad is None
    np.testing.assert_array_equal(result._grad.asnumpy(), [1.0])
    loss = data.sum()
    run_backward((loss,), None, None, False, None, allow_unreachable=True, accumulate_grad=True)
    np.testing.assert_array_equal(source._grad.asnumpy(), [2.0])


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.usefixtures("grad_recording")
def test_make_subclass_from_pending_nonleaf():
    """
    Feature: Tensor._make_subclass
    Description: Pass a PyNative operation result directly to the constructor with require_grad=True.
    Expectation: Backward populates the new leaf independently and the source graph still works.
    """
    source = _tensor([3.0])
    source.requires_grad_(True)
    # pylint: disable=protected-access
    data = mint.mul(source, 2.0)
    result = Tensor._make_subclass(SubTensor, data, require_grad=True)

    assert result._is_leaf is True
    assert result._requires_grad is True
    assert data._is_leaf is False

    run_backward((result.sum(),), None, None, False, None, allow_unreachable=True, accumulate_grad=True)
    assert source._grad is None
    np.testing.assert_array_equal(result._grad.asnumpy(), [1.0])

    run_backward((data.sum(),), None, None, False, None, allow_unreachable=True, accumulate_grad=True)
    np.testing.assert_array_equal(source._grad.asnumpy(), [2.0])
    np.testing.assert_array_equal(result._grad.asnumpy(), [1.0])


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.usefixtures("grad_recording")
def test_make_subclass_does_not_inherit_parameter_grad_or_hooks():
    """
    Feature: Tensor._make_subclass
    Description: Wrap a Parameter that already has a gradient and a backward hook.
    Expectation: The result has its own gradient and leaves the Parameter's state intact.
    """
    data = Parameter(_tensor([3.0]), name="source")
    # pylint: disable=protected-access
    data._grad = _tensor([9.0])
    calls = []
    handle = data.register_hook(calls.append)
    try:
        result = Tensor._make_subclass(SubTensor, data, require_grad=True)
        assert result._grad is None
        assert result._is_leaf is True
        assert result._requires_grad is True
        loss = result.sum()
        run_backward((loss,), None, None, False, None, allow_unreachable=True, accumulate_grad=True)
        assert not calls
        np.testing.assert_array_equal(result._grad.asnumpy(), [1.0])
        np.testing.assert_array_equal(data._grad.asnumpy(), [9.0])
        result.requires_grad_(False)
        assert data.requires_grad is True
        assert data._requires_grad is True
    finally:
        handle.remove()


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_make_subclass_preserves_view_storage():
    """
    Feature: Tensor._make_subclass
    Description: Wrap a strided view and update its continuous base.
    Expectation: View metadata, storage and version counters stay shared.
    """
    base = _tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    data = base[:, 1:]
    # pylint: disable=protected-access
    result = Tensor._make_subclass(SubTensor, data, False)
    assert result.data_ptr() == data.data_ptr()
    assert result.stride() == data.stride()
    assert result.storage_offset() == data.storage_offset() == 1

    version = base._version
    inplace_copy(base, _tensor([[10.0, 11.0, 12.0], [13.0, 14.0, 15.0]]))
    np.testing.assert_array_equal(result.asnumpy(), [[11.0, 12.0], [14.0, 15.0]])
    assert result._version == data._version == base._version == version + 1


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("value", [None, 0, 1])
def test_make_subclass_rejects_non_bool_grad(value):
    """
    Feature: Tensor._make_subclass
    Description: Pass a non-boolean value for the explicit flag.
    Expectation: The constructor raises TypeError.
    """
    with pytest.raises(TypeError):
        Tensor._make_subclass(SubTensor, _tensor([3.0]), require_grad=value)  # pylint: disable=protected-access


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("dtype", [ms.int64, ms.bool_])
def test_make_subclass_rejects_grad_for_non_differentiable_dtype(dtype):
    """
    Feature: Tensor._make_subclass
    Description: Request gradients on an integer or boolean Tensor.
    Expectation: True raises RuntimeError and False still allows construction.
    """
    data = _tensor([True], dtype)
    # pylint: disable=protected-access
    with pytest.raises(RuntimeError):
        Tensor._make_subclass(SubTensor, data, True)
    result = Tensor._make_subclass(SubTensor, data, False)
    assert result.dtype == dtype
    assert result._requires_grad is False


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_make_subclass_rejects_invalid_arguments():
    """
    Feature: Tensor._make_subclass
    Description: Pass an invalid class, data, arity or keyword to the native binding.
    Expectation: Invalid calls raise TypeError before allocating a wrapper.
    """
    data = _tensor([3.0])
    # pylint: disable=protected-access
    with pytest.raises(TypeError):
        Tensor._make_subclass(object, data, False)
    with pytest.raises(TypeError):
        Tensor._make_subclass(SubTensor, 3.0, False)
    with pytest.raises(TypeError):
        Tensor._make_subclass(SubTensor, data, False, True)
    with pytest.raises(TypeError):
        Tensor._make_subclass(SubTensor, data, False, require_grad=True)
    with pytest.raises(TypeError):
        Tensor._make_subclass(SubTensor, data, requires_grad=True)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_make_subclass_omitted_grad_preserves_shared_state():
    """
    Feature: Tensor._make_subclass
    Description: Construct with the existing two-argument call during the first stage.
    Expectation: The source and wrapper continue to share their gradient state.
    """
    data = _tensor([3.0])
    # pylint: disable=protected-access
    result = Tensor._make_subclass(SubTensor, data)
    assert result._requires_grad is False
    result.requires_grad_(True)
    assert data._requires_grad is True
