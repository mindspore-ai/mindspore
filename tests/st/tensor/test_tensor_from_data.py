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
"""Regression coverage for the native Tensor data factory."""

import os

import numpy as np
import pytest

import mindspore as ms
from mindspore import Parameter, Tensor, mint
from mindspore._c_expression import _DisableMsDispatchMode, _as_tensor, _tensor_ctor, run_backward
from mindspore.common.initializer import TruncatedNormal, initializer
from mindspore.graph.api import _pynative_executor
from mindspore.ops.auto_generate import inplace_copy
from mindspore.utils.ms_dispatch import MsDispatchMode
from tests.mark_utils import arg_mark

# These tests check the native autograd and dispatch properties.
# pylint: disable=protected-access


@pytest.fixture(autouse=True)
def pynative_mode():
    """Run the factory against the eager Tensor runtime."""
    mode = ms.get_context("mode")
    ms.set_context(mode=ms.PYNATIVE_MODE)
    try:
        yield
    finally:
        ms.set_context(mode=mode)


@pytest.fixture
def grad_recording():
    """Record operations before and after the factory call."""
    enable_grad = _pynative_executor.enable_grad()
    grad_flag = _pynative_executor.grad_flag()
    _pynative_executor.set_enable_grad(True)
    _pynative_executor.set_grad_flag(True)
    try:
        yield
    finally:
        _pynative_executor.set_grad_flag(grad_flag)
        _pynative_executor.set_enable_grad(enable_grad)


def _input(values):
    tensor = Tensor(values, dtype=ms.float32, device="CPU")
    if ms.get_current_device().device_target == "Ascend":
        return tensor.to(device="Ascend")
    return tensor


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.usefixtures("grad_recording")
def test_tensor_from_pending_nonleaf():
    """
    Feature: Native Tensor data factory
    Description: Copy a pending, differentiable producer result to a new gradient-tracking leaf.
    Expectation: Backward reaches the new leaf and the original graph independently.
    """
    source = _input([2.0, 3.0])
    source.requires_grad_(True)
    data = mint.mul(source, 2.0)
    result = _tensor_ctor(data, requires_grad=True)

    assert result.dtype == data.dtype and result.device == data.device
    assert result._is_leaf and result._requires_grad
    assert data._requires_grad and not data._is_leaf
    assert result.data_ptr() != data.data_ptr()
    np.testing.assert_array_equal(result.asnumpy(), [4.0, 6.0])

    run_backward((mint.sum(result * 3.0),), None, None, False, None, allow_unreachable=True, accumulate_grad=True)
    assert source._grad is None
    np.testing.assert_array_equal(result._grad.asnumpy(), [3.0, 3.0])
    run_backward((mint.sum(data),), None, None, False, None, allow_unreachable=True, accumulate_grad=True)
    np.testing.assert_array_equal(source._grad.asnumpy(), [2.0, 2.0])
    np.testing.assert_array_equal(result._grad.asnumpy(), [3.0, 3.0])


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("from_tensor", [False, True])
def test_tensor_from_data_native_hook(from_tensor):
    """
    Feature: Native Tensor data factory
    Description: Register a hook on a fresh leaf created from numbers or an existing tensor.
    Expectation: Native hook registration enables gradients only on the new leaf.
    """
    data = _input([1.0]) if from_tensor else [1.0]
    result = _tensor_ctor(data, requires_grad=False)
    assert not result._requires_grad and result._grad_node is None
    handle = result.register_hook(lambda grad: grad)
    handle.remove()
    assert result._requires_grad and result._is_leaf
    if from_tensor:
        assert not data._requires_grad


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_tensor_from_data_orders_pending_inplace_copy():
    """
    Feature: Native Tensor data factory
    Description: Copy a Tensor immediately after an in-place update through a storage alias.
    Expectation: Read the updated values and start an independent version counter at zero.
    """
    class Alias(Tensor):
        """A plain subclass sharing the original storage and version."""

    source = _input([1.0, 2.0])
    alias = Tensor._make_subclass(Alias, source, False)
    inplace_copy(alias, _input([5.0, 6.0]))
    result = _tensor_ctor(source)
    np.testing.assert_array_equal(result.asnumpy(), [5.0, 6.0])
    assert result._version == 0
    source_version = source._version
    inplace_copy(result, _input([7.0, 8.0]))
    np.testing.assert_array_equal(result.asnumpy(), [7.0, 8.0])
    np.testing.assert_array_equal(source.asnumpy(), [5.0, 6.0])
    assert result._version == 1 and source._version == source_version


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.usefixtures("grad_recording")
def test_tensor_from_data_chained_copy():
    """
    Feature: Native Tensor data factory
    Description: Pass a pending producer through two copies to a differentiable consumer without reading metadata.
    Expectation: Backward reaches only the final leaf, which starts at version zero.
    """
    source = _input([2.0, -3.0])
    source.requires_grad_(True)
    first = _tensor_ctor(mint.mul(source, 2.0))
    leaf = _tensor_ctor(first, dtype=ms.float32, requires_grad=True)
    loss = mint.sum(mint.mul(leaf, 3.0))
    run_backward((loss,), None, None, False, None, allow_unreachable=True, accumulate_grad=True)
    assert leaf._version == 0 and leaf._is_leaf and leaf._requires_grad
    assert not first._requires_grad and source._grad is None
    np.testing.assert_array_equal(leaf.asnumpy(), [4.0, -6.0])
    np.testing.assert_array_equal(leaf._grad.asnumpy(), [3.0, 3.0])


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_tensor_from_data_precedes_source_replacement():
    """
    Feature: Native Tensor data factory
    Description: Replace the source storage immediately after requesting a copy.
    Expectation: The copy reads the original storage and the source sees the replacement.
    """
    source = Tensor([1.0, 2.0], device="CPU")
    other = Tensor([3.0, 4.0], device="CPU")
    result = _tensor_ctor(source)
    source.data = other
    np.testing.assert_array_equal(result.asnumpy(), [1.0, 2.0])
    np.testing.assert_array_equal(source.asnumpy(), [3.0, 4.0])


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("origin", ["from_numpy", "transpose", "to_alias", "frombuffer", "asnumpy"])
def test_tensor_from_data_reads_shared_numpy_storage(origin):
    """
    Feature: Native Tensor data factory
    Description: Mutate a NumPy array immediately after copying a Tensor sharing its storage.
    Expectation: Only the shared source sees the NumPy write.
    """
    array = np.arange(6, dtype=np.float32)
    if origin == "frombuffer":
        source = ms.frombuffer(array, dtype=ms.float32)
    elif origin == "asnumpy":
        source = Tensor(array, device="CPU")
        array = source.asnumpy()
    else:
        source = ms.from_numpy(array.reshape(2, 3))
        if origin == "transpose":
            source = source.transpose(1, 0)
        elif origin == "to_alias":
            source = source.to(device="CPU", copy=False)
        array = array.reshape(2, 3)
    expected = (array.T if origin == "transpose" else array).copy()
    result = _tensor_ctor(source)
    array[:] = -1
    np.testing.assert_array_equal(result.asnumpy(), expected)
    np.testing.assert_array_equal(source.asnumpy(), np.full_like(expected, -1))


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("device", [None, "meta"])
def test_tensor_from_data_precedes_source_reshape(device):
    """
    Feature: Native Tensor data factory
    Description: Change the source shape immediately after requesting a copy.
    Expectation: The copy retains the original shape and the source reflects the new one.
    """
    source = _input([1.0, 2.0, 3.0, 4.0])
    result = _tensor_ctor(source, device=device)
    source.shape = [2, 2]
    assert source.shape == (2, 2) and result.shape == (4,)
    if device is None:
        np.testing.assert_array_equal(result.asnumpy(), [1.0, 2.0, 3.0, 4.0])


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("view", ["transpose", "gapped", "small_contiguous"])
def test_tensor_from_view(view):
    """
    Feature: Native Tensor data factory
    Description: Copy a logical view backed by a larger allocation and optionally change dtype.
    Expectation: Copy the logical elements, leave the input layout intact, and use Tensor.to's copy layout.
    """
    values = np.arange(24, dtype=np.float32)
    backing = _input(values)
    source = _input(np.zeros_like(values))
    if view == "transpose":
        shape, stride, offset, expected_stride = (4, 3), (1, 4), 0, (1, 4)
        expected = values[:12].reshape(3, 4).T
    elif view == "gapped":
        shape, stride, offset, expected_stride = (3, 3), (2, 6), 6, (1, 3)
        expected = values.reshape(4, 6)[1:, ::2].T
    else:
        shape, stride, offset, expected_stride = (3, 4), (4, 1), 0, (4, 1)
        expected = values[:12].reshape(3, 4)
    source.set_(backing, offset, shape, stride)
    source.requires_grad_(True)
    meta = _tensor_ctor(source, device="meta")
    assert meta.is_meta and meta.dtype == source.dtype and not meta._requires_grad
    assert (meta.shape, tuple(meta.stride()), meta.storage_offset()) == (shape, expected_stride, 0)
    if ms.get_current_device().device_target == "CPU" and "MS_OP_PLUGIN_PATH" not in os.environ:
        expected_stride = (shape[1], 1)
    source_ptr = source.data_ptr()

    for dtype in (ms.float32, ms.float16):
        result = _tensor_ctor(source, dtype=dtype)
        assert result._is_leaf and not result._requires_grad
        assert result.dtype == dtype and result.device == source.device
        assert result.data_ptr() != source_ptr
        assert (result.shape, tuple(result.stride()), result.storage_offset()) == (shape, expected_stride, 0)
        np.testing.assert_array_equal(result.asnumpy(), expected)

    assert source.data_ptr() == source_ptr and source._requires_grad
    assert (source.shape, tuple(source.stride()), source.storage_offset()) == (shape, stride, offset)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_tensor_from_parameter_has_independent_state():
    """
    Feature: Native Tensor data factory
    Description: Copy a native Tensor subclass with a stored gradient and user data.
    Expectation: Construct a plain Tensor and preserve the original Parameter state.
    """
    source = Parameter(_input([1.0, 2.0]), name="source")
    source._grad = _input([3.0, 4.0])
    source._set_user_data("factory_test", "source")
    result = _tensor_ctor(source, requires_grad=True)
    assert type(result) is Tensor  # pylint: disable=unidiomatic-typecheck
    assert result._get_user_data("factory_test") is None
    assert result._is_leaf and result._requires_grad and result._grad is None
    assert source._get_user_data("factory_test") == "source"
    np.testing.assert_array_equal(source._grad.asnumpy(), [3.0, 4.0])
    np.testing.assert_array_equal(result.asnumpy(), [1.0, 2.0])
    assert result.data_ptr() != source.data_ptr()


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_tensor_from_data_in_dispatch_mode():
    """
    Feature: Native Tensor data factory
    Description: Construct from a list and a Tensor while a dispatch mode is active.
    Expectation: Both results are independent leaves with the requested gradient state.
    """
    source = _input([1.0, 2.0])
    with MsDispatchMode():
        from_list = _tensor_ctor([3.0, 4.0])
        copied = _tensor_ctor(source, requires_grad=True)
    np.testing.assert_array_equal(from_list.asnumpy(), [3.0, 4.0])
    np.testing.assert_array_equal(copied.asnumpy(), [1.0, 2.0])
    assert from_list._is_leaf and not from_list._requires_grad
    assert copied._is_leaf and copied._requires_grad and not source._requires_grad
    assert copied.data_ptr() != source.data_ptr()


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("factory", ["tensor", "new_tensor"])
def test_tensor_factory_dispatch_replaces_copy_source(factory):
    """
    Feature: Tensor factory dispatch
    Description: An active mode replaces an ordinary Tensor input during the copy.
    Expectation: The mode sees one ToCopy and the factory returns an independent leaf with the replacement values.
    """
    source = _input([1.0, 2.0])
    replacement = _input([7.0, 9.0])
    events = []

    class ReplaceCopySource(MsDispatchMode):
        def __ms_dispatch__(self, func, args, kwargs=None):
            events.append(func.name)
            if func.name == "ToCopy":
                args = (replacement, *args[1:])
            return func(*args, **(kwargs or {}))

    construct = _tensor_ctor if factory == "tensor" else source.new_tensor
    with ReplaceCopySource():
        result = construct(source, requires_grad=True)
    assert events.count("ToCopy") == 1
    assert "InplaceCopy" not in events
    assert result._is_leaf and result._requires_grad
    assert result.data_ptr() != replacement.data_ptr()
    np.testing.assert_array_equal(result.asnumpy(), [7.0, 9.0])
    np.testing.assert_array_equal(source.asnumpy(), [1.0, 2.0])


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("protocol, from_mode", [
    ("__ms_dispatch__", False), ("__ms_dispatch__", True), ("__fallback__", False),
])
def test_tensor_from_data_with_subclass_protocol(protocol, from_mode):
    """
    Feature: Native Tensor data factory
    Description: Copy a Tensor subclass with a dispatch or fallback hook.
    Expectation: Preserve the source and return an independent leaf without its gradient state.
    """
    if from_mode:
        # The previous dispatch may have stored its own Python result on the backing Tensor.
        x = _input([0.5, 1.0])
        with MsDispatchMode():
            backing = x + x
    else:
        backing = _input([1.0, 2.0])
    dispatched_ids = []

    def forward(cls, func, args=(), kwargs=None):
        dispatched_ids.extend(map(id, args))
        inputs = [backing if isinstance(arg, cls) else arg for arg in args]
        return func(*inputs, **(kwargs or {}))

    subclass = type("ForwardingTensor", (Tensor,), {protocol: classmethod(forward)})
    source = Tensor._make_subclass(subclass, backing, True)
    result = _tensor_ctor(source)
    if protocol == "__ms_dispatch__":
        assert id(source) in dispatched_ids
        dispatched_ids.clear()
        with _DisableMsDispatchMode():
            copied = _tensor_ctor(source)
        assert not dispatched_ids
        np.testing.assert_array_equal(copied.asnumpy(), [1.0, 2.0])
        assert copied.data_ptr() != source.data_ptr()
    np.testing.assert_array_equal(result.asnumpy(), [1.0, 2.0])
    assert result.data_ptr() != source.data_ptr()
    assert result._is_leaf and not result._requires_grad and source._requires_grad


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("value, dtype", [
    (True, ms.bool_), (1, ms.int64), (1.5, ms.float32), (1 + 2j, ms.complex64), ([], ms.float32),
    ([1, np.float32(0.5)], ms.float32), (np.float64(1.5), ms.float64), (np.int16(4), ms.int16),
])
def test_tensor_from_numeric_data(value, dtype):
    """
    Feature: Native Tensor data factory
    Description: Construct from numeric Python data and typed NumPy scalar data.
    Expectation: Infer the Torch default dtype and preserve the input's shape and values.
    """
    result = _tensor_ctor(value)
    assert result.device == "CPU" and result.dtype == dtype
    assert result._is_leaf and not result._requires_grad
    assert result.shape == np.asarray(value).shape
    np.testing.assert_array_equal(result.asnumpy(), value)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_tensor_from_data_python_integer_bounds():
    """
    Feature: Native Tensor data factory
    Description: Check Python integers before a signed or unsigned conversion, including nested sequences.
    Expectation: Preserve boundary values and reject overflow without changing existing array or Tensor casts.
    """
    np.testing.assert_array_equal(_tensor_ctor([-(1 << 63), (1 << 63) - 1]).asnumpy(),
                                  [-(1 << 63), (1 << 63) - 1])
    for data in (1 << 63, -(1 << 63) - 1, [[0, 1 << 63]]):
        with pytest.raises(ValueError, match="Overflow"):
            _tensor_ctor(data)
    np.testing.assert_array_equal(_tensor_ctor([[-128, 127]], dtype=ms.int8).asnumpy(), [[-128, 127]])
    np.testing.assert_array_equal(_tensor_ctor([-255, -1, 255], dtype=ms.uint8).asnumpy(), [1, 255, 255])
    for dtype, data in ((ms.int8, -129), (ms.int8, [256]), (ms.uint8, -256), (ms.uint8, [[255, 256]])):
        with pytest.raises(RuntimeError, match="overflow"):
            _tensor_ctor(data, dtype=dtype)

    signed = _tensor_ctor([(1 << 63) - 1, 0.0], dtype=ms.int64)
    unsigned = _tensor_ctor([0, (1 << 64) - 1], dtype=ms.uint64)
    assert signed.asnumpy().tolist() == [(1 << 63) - 1, 0]
    assert unsigned.asnumpy().tolist() == [0, (1 << 64) - 1]
    for value in (-1, 1 << 64):
        with pytest.raises(OverflowError):
            _tensor_ctor(value, dtype=ms.uint64)
    assert _tensor_ctor([1 << 63, 1.5]).dtype == ms.float32
    assert _tensor_ctor([256], dtype=ms.int8, device="meta").is_meta
    array = np.array([256], dtype=np.int64)
    for data in (array, Tensor(array, device="CPU")):
        np.testing.assert_array_equal(_tensor_ctor(data, dtype=ms.int8).asnumpy(), [0])


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_tensor_factory_default_dtype_hint():
    """
    Feature: Native Tensor data factory
    Description: Supply a default floating dtype for Python scalars and sequences.
    Expectation: Keep typed inputs and explicit dtype requests independent of the default.
    """
    source = Tensor([2.0], dtype=ms.float32, device="CPU")
    assert _tensor_ctor([3.0], default_dtype=ms.float64).dtype == ms.float64
    assert _tensor_ctor(2j, default_dtype=ms.float64).dtype == ms.complex128
    assert _tensor_ctor(3, default_dtype=ms.float64).dtype == ms.int64
    assert _tensor_ctor(np.float32(3), default_dtype=ms.float64).dtype == ms.float32
    assert _tensor_ctor(3.0, dtype=ms.float32, default_dtype=ms.float64).dtype == ms.float32
    assert _tensor_ctor(source, default_dtype=ms.float64).dtype == ms.float32


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("row_step", [1, 2])
def test_tensor_from_numpy_owns_data(row_step):
    """
    Feature: Native Tensor data factory
    Description: Construct from a noncontiguous NumPy slice with and without a dtype override.
    Expectation: Read the slice values and keep no alias to the NumPy array.
    """
    array = np.arange(24, dtype=np.float64).reshape(4, 6)[::row_step, ::2]
    original = array.copy()
    same = _tensor_ctor(array)
    cast = _tensor_ctor(array, dtype=ms.float32, requires_grad=True)
    array[:] = -1

    assert same.dtype == ms.float64 and not same._requires_grad
    assert cast.dtype == ms.float32 and cast._is_leaf and cast._requires_grad
    np.testing.assert_array_equal(same.asnumpy(), original)
    np.testing.assert_array_equal(cast.asnumpy(), original)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_tensor_from_meta_and_empty():
    """
    Feature: Native Tensor data factory
    Description: Copy storage-less meta data and zero-element real Tensor data.
    Expectation: Return independent objects, preserving the meta strides and the empty shape.
    """
    with ms.DeviceCtx("meta"):
        source = mint.empty((3, 4), dtype=ms.float32).transpose(1, 0)
    result = _tensor_ctor(source, dtype=ms.float16, requires_grad=True)
    assert result is not source and result.device == "meta" and result.dtype == ms.float16
    assert result.shape == source.shape and tuple(result.stride()) == tuple(source.stride()) == (1, 4)
    assert result._is_leaf and result._requires_grad and not source._requires_grad
    assert result.data_ptr() == 0
    with pytest.raises(RuntimeError, match="meta device"):
        _tensor_ctor(source, device="CPU")
    meta = _tensor_ctor([[1.0, 2.0]], device="meta", pin_memory=True)
    assert meta.device == "meta" and meta.shape == (1, 2) and not meta.is_pinned()
    empty = _input(np.empty((0, 3), dtype=np.float32))
    copied = _tensor_ctor(empty, requires_grad=True)
    assert copied is not empty and copied.shape == (0, 3) and copied._requires_grad
    assert not empty._requires_grad
    empty.set_(_input([0.0]), 0, (0, 3), (100, 7))
    empty_meta = _tensor_ctor(empty, device="meta")
    assert empty_meta.is_meta and empty_meta.shape == (0, 3) and tuple(empty_meta.stride()) == (100, 7)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_tensor_from_gapped_meta_view():
    """
    Feature: Native Tensor data factory
    Description: Copy a Meta view with a nonzero offset and gaps between elements.
    Expectation: Preserve the axis order in dense storage and leave the input layout unchanged.
    """
    backing = Tensor(np.arange(24, dtype=np.float32), device="meta")
    source = Tensor([0.0], device="meta")
    source.set_(backing, 6, (3, 3), (2, 6))
    result = _tensor_ctor(source, device="meta", dtype=ms.float16)
    assert result.is_meta and result.dtype == ms.float16 and result.shape == (3, 3)
    assert (tuple(result.stride()), result.storage_offset()) == ((1, 3), 0)
    assert (tuple(source.stride()), source.storage_offset()) == ((2, 6), 6)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("device", [None, "meta"])
def test_tensor_from_uninitialized_input(device):
    """
    Feature: Native Tensor data factory
    Description: Copy an uninitialized Tensor, including when the target is explicitly Meta.
    Expectation: Reject the input without materializing its data.
    """
    source = initializer(TruncatedNormal(), (2, 3), ms.float32)
    with pytest.raises(RuntimeError, match="uninitialized"):
        _tensor_ctor(source, device=device)
    assert source.init is not None


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_tensor_from_data_rejects_invalid_options():
    """
    Feature: Native Tensor data factory
    Description: Reject invalid flags, nonnumeric inputs and unsupported pinning of existing storage.
    Expectation: Report an error before writing gradient or storage metadata on the input.
    """
    source = _input([1.0])
    with pytest.raises(TypeError):
        _tensor_ctor(source, ms.float32)
    with pytest.raises(TypeError, match="requires_grad"):
        _tensor_ctor(source, requires_grad=1)
    with pytest.raises(TypeError, match="pin_memory"):
        _tensor_ctor(source, pin_memory=None)
    with pytest.raises(RuntimeError, match="requires_grad"):
        _tensor_ctor(source, dtype=ms.int32, requires_grad=True)
    with pytest.raises(TypeError, match="dtype"):
        _tensor_ctor(source, dtype=ms.string)
    dynamic = Tensor(shape=(None, 3), dtype=ms.float32, device="meta")
    with pytest.raises(ValueError, match="concrete input shape"):
        _tensor_ctor(dynamic)
    with pytest.raises(ValueError):
        _tensor_ctor(source, device="cpu\x00ignored")
    with pytest.raises(TypeError, match="numeric"):
        _tensor_ctor(["1"], dtype=ms.int32)
    with pytest.raises(ValueError, match="native byte order"):
        _tensor_ctor(np.arange(6, dtype=np.dtype(np.int32).newbyteorder("S"))[::2])
    with pytest.raises(RuntimeError, match="Tensor"):
        _tensor_ctor(source, pin_memory=True)
    with pytest.raises(RuntimeError, match="NumPy"):
        _tensor_ctor(np.array([1.0]), pin_memory=True)
    assert not source._requires_grad
    np.testing.assert_array_equal(source.asnumpy(), [1.0])


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_tensor_from_data_numeric_transfer_in_dispatch_mode():
    """
    Feature: Native Tensor data factory
    Description: Transfer numeric input to Ascend under a dispatch mode.
    Expectation: The mode sees the copy and the result is an independent gradient-tracking leaf.
    """
    events = []

    class RecordCopy(MsDispatchMode):
        def __ms_dispatch__(self, func, args, kwargs=None):
            events.append(func.name)
            return func(*args, **(kwargs or {}))

    with RecordCopy():
        result = _tensor_ctor([1.0, 2.0], device="Ascend", requires_grad=True)
    assert events.count("ToCopy") == 1
    assert "InplaceCopy" not in events
    assert result.device.startswith("Ascend") and result._is_leaf and result._requires_grad
    np.testing.assert_array_equal(result.asnumpy(), [1.0, 2.0])


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_tensor_from_data_explicit_ascend_device_and_pin():
    """
    Feature: Native Tensor data factory
    Description: Transfer new data to the active card, copy it back and construct pinned host data.
    Expectation: Preserve the copied values and allocate pinned CPU storage.
    """
    active = ms.get_current_device().device_id
    shared = np.array([3.0, 4.0], dtype=np.float32)
    transferred = _tensor_ctor(ms.from_numpy(shared), device=f"npu:{active}")
    shared[:] = -1
    np.testing.assert_array_equal(transferred.asnumpy(), [3.0, 4.0])
    array = np.array([1.0, 2.0], dtype=np.float32)
    copied_array = _tensor_ctor(array, device=f"npu:{active}")
    array[:] = -1
    np.testing.assert_array_equal(copied_array.asnumpy(), [1.0, 2.0])
    result = _tensor_ctor([[1.0, 2.0]], device=f"npu:{active}", requires_grad=True)
    host = _tensor_ctor(result, device="cpu", dtype=ms.float16)
    assert result.device.startswith("Ascend") and result._requires_grad
    assert host.device == "CPU" and host.dtype == ms.float16 and not host._requires_grad
    np.testing.assert_array_equal(host.asnumpy(), [[1.0, 2.0]])
    source = Tensor([2.0, -3.0], ms.float32, device="CPU")
    source.requires_grad_(True)
    ptr, version = source.data_ptr(), source._version
    copied = _tensor_ctor(source, device=f"Ascend:{active}", dtype=ms.float16, requires_grad=True)
    assert copied.device == result.device and copied.dtype == ms.float16
    assert copied._requires_grad and copied._is_leaf and copied._version == 0
    np.testing.assert_array_equal(copied.asnumpy(), [2.0, -3.0])
    assert source.device == "CPU" and source.dtype == ms.float32 and source._requires_grad
    assert source.data_ptr() == ptr and source._version == version
    np.testing.assert_array_equal(source.asnumpy(), [2.0, -3.0])
    pinned = _tensor_ctor([3.0, 4.0], device="cpu", pin_memory=True)
    assert pinned.device == "CPU" and pinned.is_pinned()
    np.testing.assert_array_equal(pinned.asnumpy(), [3.0, 4.0])


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.usefixtures("grad_recording")
def test_data_factory_graph_ownership():
    """
    Feature: Native data factory gradient ownership
    Description: Wrap or copy a pending non-leaf, then backpropagate through a dtype conversion.
    Expectation: Only as_tensor retains the source graph. new_tensor creates a fresh leaf.
    """
    source = _input([1.0, 2.0])
    source.requires_grad_(True)
    data = mint.mul(source, 2.0)
    assert _as_tensor(data) is data
    assert _as_tensor(data, dtype=data.dtype, device=data.device) is data
    leaf = source.new_tensor(data, requires_grad=True)
    assert leaf.data_ptr() != data.data_ptr() and leaf._is_leaf and leaf._requires_grad
    assert not source.new_tensor(data)._requires_grad
    converted = _as_tensor(data, dtype=ms.float16)
    assert converted.dtype == ms.float16 and not converted._is_leaf
    run_backward((mint.sum(converted),), None, None, False, None, allow_unreachable=True, accumulate_grad=True)
    np.testing.assert_array_equal(source._grad.asnumpy(), [2.0, 2.0])
    assert leaf._grad is None


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_new_tensor_uses_receiver_defaults():
    """
    Feature: Native new_tensor placement
    Description: Use a reference with a different dtype and placement from the supplied data.
    Expectation: Each explicit option overrides only its corresponding receiver default.
    """
    ref = _input([1.0])
    data = _tensor_ctor([1, 2], device="CPU")
    result = ref.new_tensor(data)
    assert result.device == ref.device and result.dtype == ref.dtype
    np.testing.assert_array_equal(result.asnumpy(), [1., 2.])
    index = ref.new_tensor([0, 4], dtype=ms.int32)
    assert index.device == ref.device and index.dtype == ms.int32
    np.testing.assert_array_equal(index.asnumpy(), [0, 4])
    assert ref.new_tensor(data, device="meta").is_meta
    with pytest.raises(TypeError):
        ref.new_tensor(data, ms.float32)
    with pytest.raises(TypeError):
        ref.new_tensor(data, requires_grad=1)
    with pytest.raises(RuntimeError, match="floating point"):
        ref.new_tensor(data, dtype=ms.int32, requires_grad=True)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_numpy_factory_view_and_snapshot():
    """
    Feature: Strided NumPy inputs
    Description: Keep a view, change dtype and request an independent copy before an external write.
    Expectation: Only the shared view sees the external mutation and dense transposes keep their strides.
    """
    array = np.arange(12, dtype=np.float32).reshape(3, 4).T
    expected = array.copy()
    shared = _as_tensor(array)
    snapshot = _tensor_ctor(array)
    converted = _as_tensor(shared, dtype=ms.float64)
    converted_array = _as_tensor(array, dtype=ms.float64)
    array[:] = -1
    assert shared.data_ptr() == array.ctypes.data
    np.testing.assert_array_equal(shared.asnumpy(), array)
    for result in (snapshot, converted, converted_array):
        assert result.data_ptr() != array.ctypes.data and tuple(result.stride()) == (1, 4)
        np.testing.assert_array_equal(result.asnumpy(), expected)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_numpy_import_layout_contracts():
    """
    Feature: Native NumPy import
    Description: Import a NumPy view through the public wrapper and the data factory.
    Expectation: Both paths preserve strides on empty and singleton axes and avoid copying C-contiguous data.
    """
    base = np.arange(12, dtype=np.float32).reshape(3, 4)
    for array in (base, base.T, base[:, 1::2], base[:, None, :], base[:, :0], np.zeros((0, 4), dtype=np.float32)):
        expected_strides = tuple(s // array.itemsize for s in array.strides)
        for factory in (ms.from_numpy, _as_tensor):
            shared = factory(array)
            assert shared.data_ptr() == array.ctypes.data
            assert tuple(shared.stride()) == expected_strides
            result = shared.asnumpy()
            np.testing.assert_array_equal(result, array)
            if array.size and array.flags.c_contiguous:
                assert np.shares_memory(result, array)
    with pytest.raises(ValueError, match="strides"):
        ms.from_numpy(base[::-1])
    with pytest.warns(UserWarning, match="not writable"):
        broadcast = _as_tensor(np.broadcast_to(base[:1], (3, 4)))
    assert tuple(broadcast.stride()) == (0, 1)
    np.testing.assert_array_equal(broadcast.asnumpy(), np.broadcast_to(base[:1], (3, 4)))
    with pytest.raises(ValueError, match="strides"):
        _as_tensor(np.ndarray((2,), dtype=np.float32, buffer=base, strides=(3,)))


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_numpy_view_storage_span():
    """
    Feature: NumPy view storage bounds
    Description: Import an empty slice and reject overflowing spans before any element access.
    Expectation: Empty views retain their strides. Neither element counts nor byte sizes can wrap.
    """
    base = np.arange(12, dtype=np.float32).reshape(3, 4)
    empty = ms.from_numpy(base[:, :0])
    assert empty.shape == (3, 0) and tuple(empty.stride()) == (4, 1)

    # Only the view metadata is used. No memory is allocated for the oversized strides.
    max_stride = np.iinfo(np.intp).max
    with pytest.raises(RuntimeError, match="Storage size calculation overflowed"):
        ms.from_numpy(np.lib.stride_tricks.as_strided(base.view(np.uint8), shape=(3,), strides=(max_stride,)))
    with pytest.raises(ValueError, match="storage size"):
        ms.from_numpy(np.lib.stride_tricks.as_strided(base, shape=(3,), strides=(max_stride // 2 + 1,)))
