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
"""Regression tests for Adapter Tensor construction and gradient ownership."""

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa
from mindspore.common._stub_tensor import StubTensor
from tests.mark_utils import arg_mark

# These tests verify the gradient state written by the native constructors.
# pylint: disable=protected-access


@pytest.fixture(autouse=True)
def pynative_mode():
    """Run each constructor case with the eager runtime."""
    mode = ms.get_context("mode")
    ms.set_context(mode=ms.PYNATIVE_MODE)
    try:
        yield
    finally:
        ms.set_context(mode=mode)


def _input(values):
    source = msa.Tensor(values, dtype=msa.float32, device="CPU")
    if ms.get_current_device().device_target == "Ascend":
        return source.to(device="npu")
    return source


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("fixed_grad", [False, True])
def test_adapter_subclass_keeps_native_gradient(fixed_grad):
    """
    Feature: Adapter Tensor subclass construction
    Description: Return a Tensor with native gradient state from a subclass __new__.
    Expectation: Inherited init preserves a True leaf, including a subclass that ignores an explicit False.
    """
    class Wrapped(msa.Tensor):
        """A wrapper that honors the gradient flag in its constructor."""

        def __new__(cls, data, requires_grad=True):
            result = msa.Tensor._make_subclass(cls, data, requires_grad)
            assert result._requires_grad == requires_grad
            return result

    class FixedTrue(msa.Tensor):
        """A wrapper whose output always requires gradients."""

        def __new__(cls, data, **_kwargs):
            result = msa.Tensor._make_subclass(cls, data, True)
            assert result._requires_grad
            return result

    source = _input([2.0, 3.0])
    wrapped = FixedTrue(source, requires_grad=False) if fixed_grad else Wrapped(source)
    assert wrapped.requires_grad and wrapped._requires_grad and wrapped.is_leaf
    assert wrapped.data_ptr() == source.data_ptr()
    assert not source._requires_grad and source.grad is None
    (wrapped * _input([2.0, -3.0])).sum().backward()
    np.testing.assert_array_equal(wrapped.grad.asnumpy(), [2.0, -3.0])
    assert source.grad is None


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_adapter_tensor_factory_detaches_and_copies():
    """
    Feature: Adapter tensor factory
    Description: Construct from an existing producer result and backward from the new Tensor.
    Expectation: The source graph stays intact and the copied storage has its own leaf gradient.
    """
    source = _input([2.0, 3.0]).requires_grad_()
    input_tensor = source * 2.0
    copied = msa.tensor(input_tensor)
    trained = msa.tensor(input_tensor, requires_grad=True)
    assert not copied.requires_grad and copied.is_leaf
    assert trained.requires_grad and trained.is_leaf
    assert copied.device == input_tensor.device == trained.device
    assert len({copied.data_ptr(), trained.data_ptr(), input_tensor.data_ptr()}) == 3
    np.testing.assert_array_equal(copied.asnumpy(), [4.0, 6.0])
    (trained * 4.0).sum().backward()
    assert source.grad is None
    np.testing.assert_array_equal(trained.grad.asnumpy(), [4.0, 4.0])
    input_tensor.sum().backward()
    np.testing.assert_array_equal(source.grad.asnumpy(), [2.0, 2.0])


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_adapter_tensor_factory_passes_options():
    """
    Feature: Adapter tensor factory options
    Description: Pass keyword-only dtype, device and pin options through the Adapter's factory.
    Expectation: Honor floating defaults and device objects while deferring invalid options to the native factory.
    """
    previous_dtype = msa.get_default_dtype()
    try:
        msa.set_default_dtype(msa.float64)
        assert msa.tensor([1.5]).dtype == msa.float64
        assert msa.tensor([1]).dtype == msa.int64
        assert msa.tensor(_input([1.5])).dtype == msa.float32
        cpu = msa.tensor([1.5], device=msa.device("cpu:0"))
        assert cpu.device.type == "cpu"
        meta = msa.tensor([1.5], device=msa.device("meta:0"), dtype=msa.float16, requires_grad=True)
        assert meta.device.type == "meta" and meta.dtype == msa.float16 and meta._requires_grad
        assert cpu.to(msa.device("meta")).device.type == "meta"
    finally:
        msa.set_default_dtype(previous_dtype)
    with pytest.raises(TypeError):
        msa.tensor([1.5], msa.float32)
    with pytest.raises(RuntimeError, match="NumPy"):
        msa.tensor(np.array([1.5]), pin_memory=True)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_variable_shares_data_and_isolates_autograd():
    """
    Feature: Adapter legacy Variable
    Description: Create a Variable from a nonleaf Tensor with default and explicit integer gradient flags.
    Expectation: The Variables share the source storage while keeping independent leaf gradients.
    """
    source = _input([2.0, 3.0]).requires_grad_()
    data = source * 2.0
    frozen = msa.autograd.Variable(data)
    trained = msa.autograd.Variable(data, requires_grad=np.int64(1))
    assert not frozen.requires_grad and frozen.is_leaf
    assert trained.requires_grad and trained.is_leaf
    assert data.requires_grad and not data.is_leaf
    assert trained.data_ptr() == frozen.data_ptr() == data.data_ptr()
    (trained * 3.0).sum().backward()
    assert source.grad is None
    np.testing.assert_array_equal(trained.grad.asnumpy(), [3.0, 3.0])
    data.sum().backward()
    np.testing.assert_array_equal(source.grad.asnumpy(), [2.0, 2.0])


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_variable_checks_data_and_flag():
    """
    Feature: Adapter legacy Variable arguments
    Description: Use None data, a false integer flag, and invalid gradient or data inputs.
    Expectation: Empty data constructs an empty leaf and unsupported values raise argument errors.
    """
    empty = msa.autograd.Variable(None, requires_grad=0)
    assert empty.shape == (0,) and not empty.requires_grad
    with pytest.raises(TypeError, match="requires_grad"):
        msa.autograd.Variable(None, requires_grad=None)
    with pytest.raises(OverflowError, match="requires_grad"):
        msa.autograd.Variable(None, requires_grad=256)
    with pytest.raises(TypeError, match="Tensor"):
        msa.autograd.Variable([1.0])


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_parameter_and_legacy_tensor_after_init_patch_removal():
    """
    Feature: Adapter Parameter and legacy Tensor init
    Description: Construct a legacy alias and a Parameter after removing Adapter's Tensor init override.
    Expectation: Preserve the alias source flag and the Parameter's independent autograd and shared storage.
    """
    source = _input([2.0, 3.0]).requires_grad_()
    alias = msa.Tensor(source)
    assert source._requires_grad and alias._requires_grad
    assert alias.data_ptr() == source.data_ptr()
    parameter = msa.nn.Parameter(source)
    assert parameter.is_leaf and parameter._requires_grad
    assert parameter.data_ptr() == source.data_ptr()
    (parameter * 2.0).sum().backward()
    np.testing.assert_array_equal(parameter.grad.asnumpy(), [2.0, 2.0])
    assert source.grad is None
    np.testing.assert_array_equal(source.cpu().asnumpy(), [2.0, 3.0])
    with pytest.raises(TypeError):
        msa.Tensor([1.0], requires_grad=True)
    stub = StubTensor()
    assert isinstance(stub, StubTensor) and not hasattr(stub, "_requires_grad")


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_adapter_factory_defaults_and_identity():
    """
    Feature: Adapter data factory defaults
    Description: Use a CPU parameter inside a Meta factory scope and explicitly override placement.
    Expectation: as_tensor respects the scope. new_tensor defaults to the receiver and copies the input.
    """
    ref = msa.nn.Parameter(msa.tensor([1., 2.], device="cpu"))
    with msa.device("meta"):
        assert msa.as_tensor(ref).is_meta
        assert msa.as_tensor(ref, device="cpu", dtype=ref.dtype) is ref
        result = ref.new_tensor(ref)
        assert result.device == ref.device and result.dtype == ref.dtype
        assert result.data_ptr() != ref.data_ptr() and not result.requires_grad
        assert ref.new_tensor([0, 4], device="meta").is_meta
    index = ref.new_tensor([0, 4], dtype=msa.int32)
    assert index.dtype == msa.int32 and index.device == ref.device
    np.testing.assert_array_equal(index.asnumpy(), [0, 4])
    with pytest.raises(TypeError):
        msa.as_tensor(ref, msa.float32)
    with pytest.raises(TypeError):
        msa.as_tensor(ref, requires_grad=False)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("factory", ["from_numpy", "as_tensor"])
def test_adapter_numpy_view_storage(factory):
    """
    Feature: Adapter NumPy sharing
    Description: Import a slice with an offset and a gap between elements, then write in both directions.
    Expectation: Writes update only the original slice. The view keeps its storage alive.
    """
    base = np.arange(16, dtype=np.float32).reshape(4, 4)
    array = base[1:, 1::2]
    result = getattr(msa, factory)(array)
    assert result.data_ptr() == array.ctypes.data and tuple(result.stride()) == (4, 2)
    array[0, 0] = 40
    np.testing.assert_array_equal(result.asnumpy(), array)
    result.copy_(msa.tensor([[1., 2.], [3., 4.], [5., 6.]], device="cpu"))
    np.testing.assert_array_equal(result.asnumpy(), [[1., 2.], [3., 4.], [5., 6.]])
    np.testing.assert_array_equal(base, [[0, 1, 2, 3], [4, 1, 6, 2], [8, 3, 10, 4], [12, 5, 14, 6]])
    del array, base
    np.testing.assert_array_equal(result.asnumpy(), [[1., 2.], [3., 4.], [5., 6.]])
    with pytest.raises(ValueError, match="strides"):
        getattr(msa, factory)(np.arange(5)[::-1])
