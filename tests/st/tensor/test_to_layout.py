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
"""Regression tests for the native Tensor.to layout and copy contract."""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, mint
from mindspore.ops._utils.arg_handler import str_to_enum
from mindspore.utils.ms_dispatch import MsDispatchMode
from tests.mark_utils import arg_mark


def _on_current_device(values, dtype=ms.float32):
    tensor = Tensor(values, dtype=dtype, device="CPU")
    if ms.get_current_device().device_target == "Ascend":
        return tensor.to(device="Ascend")
    return tensor


def _geometry(tensor):
    return tensor.shape, tuple(tensor.stride()), tensor.storage_offset()


def _convert(tensor, overload, dtype, copy, non_blocking=False):
    if overload == "device":
        return tensor.to(device=tensor.device, dtype=dtype, copy=copy, non_blocking=non_blocking)
    if overload == "other":
        # The other's contiguous shape and stride are unrelated to the desired layout.
        other = _on_current_device(np.zeros((2, 4), dtype=np.float32), dtype)
        return tensor.to(other, copy=copy, non_blocking=non_blocking)
    return tensor.to(dtype, copy=copy, non_blocking=non_blocking)


def _run_strict_ascend(script, *, use_cpu_plugin):
    env = dict(os.environ, MS_DEV_DISABLE_AUTO_H2D="1", DEVICE_TARGET="Ascend")
    env.setdefault("DEVICE_ID", str(ms.get_context("device_id")))
    if not use_cpu_plugin:
        env.pop("MS_OP_PLUGIN_PATH", None)
    subprocess.run([sys.executable, "-c", textwrap.dedent(script)], env=env, check=True)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("overload", ["device", "dtype", "other"])
@pytest.mark.parametrize("gapped", [False, True])
def test_tensor_to_view_layout_by_backend(overload, gapped):
    """
    Feature: Tensor.to
    Description: Convert a plain eager Tensor backed by a dense transpose or offset view.
    Expectation: Share the source view on a no-op and use fresh storage for each real conversion.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    base_values = np.arange(24, dtype=np.float32)
    backing = _on_current_device(base_values)
    source = _on_current_device(np.zeros_like(base_values))
    if gapped:
        shape, stride, offset, target_stride = (3, 3), (2, 6), 6, (1, 3)
        expected = base_values.reshape(4, 6)[1:, ::2].T
    else:
        shape, stride, offset, target_stride = (4, 3), (1, 4), 0, (1, 4)
        expected = base_values[:12].reshape(3, 4).T
    source.set_(backing, offset, shape, stride)

    original_ptr = source.data_ptr()
    alias = _convert(source, overload, ms.float32, False)
    assert alias.device == source.device and alias.dtype == source.dtype
    assert alias.data_ptr() == original_ptr
    assert _geometry(alias) == (shape, stride, offset)
    assert _geometry(source) == (shape, stride, offset)

    preserve = ms.get_current_device().device_target == "Ascend" or "MS_OP_PLUGIN_PATH" in os.environ
    if not preserve:
        target_stride = (shape[1], 1)
    for dtype, copy, non_blocking in [(ms.float32, True, True), (ms.float16, False, False),
                                      (ms.float16, True, False), (ms.int32, False, False)]:
        result = _convert(source, overload, dtype, copy, non_blocking)
        assert result.data_ptr() != original_ptr
        assert result.device == source.device and result.dtype == dtype
        assert _geometry(result) == (shape, target_stride, 0)
        np.testing.assert_array_equal(result.asnumpy(), expected)
        assert source.data_ptr() == original_ptr
        assert _geometry(source) == (shape, stride, offset)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("overload", ["device", "dtype", "other"])
@pytest.mark.parametrize("copy", [False, True])
def test_tensor_to_converts_dtype_in_one_step(overload, copy):
    """
    Feature: Tensor.to
    Description: Convert a contiguous leaf on the same device with either copy flag.
    Expectation: A single conversion consumes the source directly and gradients retain its dtype.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    source = _on_current_device(values)

    def convert(x):
        result = _convert(x, overload, ms.float16, copy)
        node = result._grad_node  # pylint: disable=protected-access
        # A Cast followed by InplaceCopy would leave an intermediate non-leaf edge.
        parents = [parent for parent, _ in node.next_functions if parent is not None]
        assert len(parents) == 1 and parents[0].is_leaf()
        return result

    result, grad = ms.value_and_grad(convert)(source)
    assert result.dtype == ms.float16 and result.data_ptr() != source.data_ptr()
    assert grad.dtype == source.dtype and grad.device == source.device
    np.testing.assert_array_equal(result.asnumpy(), values.astype(np.float16))
    np.testing.assert_array_equal(grad.asnumpy(), np.ones_like(values))


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_tensor_to_large_empty_view():
    """
    Feature: Tensor.to
    Description: Copy an empty view whose nonzero dimension alone would overflow the byte count.
    Expectation: Empty storage needs zero bytes and the original strides are retained.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    source = _on_current_device(np.zeros(1, dtype=np.float32))
    backing = _on_current_device(np.zeros(1, dtype=np.float32))
    width = 1 << 61
    source.set_(backing, 0, (0, width), (width, 1))
    result = source.to(ms.float32, copy=True)
    assert _geometry(result) == ((0, width), (width, 1), 0)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_tensor_to_cross_device_with_strict_dispatch():
    """
    Feature: Tensor.to
    Description: Transfer a CPU tensor to Ascend with strict Tensor device dispatch enabled.
    Expectation: Keep the source on CPU and preserve the values on the configured Ascend device.
    """
    script = """
        import numpy as np
        import mindspore as ms
        from tests.device_utils import set_device

        set_device()
        ms.set_context(mode=ms.PYNATIVE_MODE)
        source = ms.Tensor([2.0, -3.0], ms.float32, device="CPU")
        device_tensor = source.to("Ascend")
        assert source.device == "CPU"
        assert device_tensor.device == f"Ascend:{ms.get_context('device_id')}"
        np.testing.assert_array_equal(device_tensor.asnumpy(), [2.0, -3.0])
    """
    _run_strict_ascend(script, use_cpu_plugin=False)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("use_cpu_plugin", [False, True])
def test_tensor_to_h2d_matches_cpu_conversion(use_cpu_plugin):
    """
    Feature: Tensor.to
    Description: Transfer a contiguous CPU view at a nonzero offset, including NaNs with distinct payloads.
    Expectation: Allocate independent outputs, match the CPU conversion bit for bit and leave the source intact.
    """
    if use_cpu_plugin and not os.environ.get("MS_OP_PLUGIN_PATH"):
        pytest.skip("requires the CPU InplaceCopy plugin")
    script = """
        import numpy as np
        import mindspore as ms
        from tests.device_utils import set_device

        set_device()
        ms.set_context(mode=ms.PYNATIVE_MODE)
        half = np.array([0x3c00, 0x7e35, 0xfe45, 0x8000], np.uint16).view(np.float16)
        single = np.array([0x3f800000, 0x7fc12345, 0xffc54321, 0x80000000], np.uint32).view(np.float32)
        for values, dtype, bits in [(half, ms.float32, np.uint32), (single, ms.float16, np.uint16)]:
            compact = ms.Tensor(values.copy(), device="CPU")
            expected = ms.ops.cast(compact, dtype).asnumpy().view(bits)
            padded = np.pad(values, (1, 1), constant_values=-5)
            backing = ms.Tensor(padded.copy(), device="CPU")
            source = ms.Tensor(np.zeros_like(values), device="CPU")
            source.set_(backing, 1, values.shape, (1,))
            assert source.is_contiguous() and source.storage_offset() == 1
            first = source.to("Ascend", dtype=dtype, non_blocking=True)
            second = source.to("Ascend", dtype=dtype, non_blocking=True)
            assert first.data_ptr() != second.data_ptr()
            for converted in (first, second):
                assert converted.device == f"Ascend:{ms.get_context('device_id')}"
                assert converted.dtype == dtype
                np.testing.assert_array_equal(converted.asnumpy().view(bits), expected)
            np.testing.assert_array_equal(backing.asnumpy().view(np.uint8), padded.view(np.uint8))
    """
    _run_strict_ascend(script, use_cpu_plugin=use_cpu_plugin)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.skipif(not os.environ.get("MS_OP_PLUGIN_PATH"), reason="requires the CPU InplaceCopy plugin")
def test_tensor_to_preserves_cross_device_view_layout_with_cpu_plugin():
    """
    Feature: Tensor.to with the CPU copy plugin in PyNative.
    Description: Transfer dense and gapped views in both directions on a non-default stream.
    Expectation: Copies preserve the logical layout and independent storage, including dtype conversion.
    """
    script = """
        import numpy as np
        import mindspore as ms
        from tests.device_utils import set_device

        set_device()
        ms.set_context(mode=ms.PYNATIVE_MODE)

        def tensor_on(values, device, dtype):
            tensor = ms.Tensor(values, dtype, device="CPU")
            return tensor if device == "CPU" else tensor.to(device="Ascend")

        values = np.arange(24, dtype=np.float32)
        views = [((4, 3), (1, 4), 0, (1, 4), values[:12].reshape(3, 4).T),
                 ((3, 3), (2, 6), 6, (1, 3), values.reshape(4, 6)[1:, ::2].T)]
        stream = ms.runtime.Stream()
        with ms.runtime.StreamCtx(stream):
            for source_device, target_device in [("CPU", "Ascend"), ("Ascend", "CPU")]:
                other = tensor_on([0.0], target_device, ms.float32)
                for shape, stride, offset, result_stride, expected in views:
                    backing = tensor_on(values, source_device, ms.float32)
                    source = tensor_on(values, source_device, ms.float32)
                    source.set_(backing, offset, shape, stride)
                    source_ptr = source.data_ptr()
                    converted = source.to(device=target_device, dtype=ms.float16, non_blocking=True)
                    copied = source.to(other, copy=True)
                    for result, dtype in [(converted, ms.float16), (copied, ms.float32)]:
                        assert result.device == other.device and result.dtype == dtype
                        assert result.shape == shape and tuple(result.stride()) == result_stride
                        assert result.storage_offset() == 0 and result.data_ptr() != source_ptr
                        np.testing.assert_array_equal(result.asnumpy(), expected)
                    assert source.data_ptr() == source_ptr and source.device.startswith(source_device)
                    assert tuple(source.stride()) == stride and source.storage_offset() == offset
                    np.testing.assert_array_equal(source.asnumpy(), expected)

            src = tensor_on([2.0, -3.0], "Ascend", ms.float32)

            def transfer(value):
                return value.to("CPU", dtype=ms.float16)

            sensitivity = tensor_on([1.5, -2.0], "CPU", ms.float16)
            grad = ms.ops.GradOperation(sens_param=True)(transfer)(src, sensitivity)
            assert grad.dtype == ms.float32
            np.testing.assert_array_equal(grad.asnumpy(), [1.5, -2.0])
    """
    _run_strict_ascend(script, use_cpu_plugin=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("overload", ["device", "dtype", "other"])
@pytest.mark.parametrize("dtype", [ms.float32, ms.float16])
def test_tensor_to_copies_contiguous_cpu_view_with_larger_storage(overload, dtype):
    """
    Feature: Tensor.to
    Description: Copy a zero-offset contiguous CPU view backed by a larger allocation.
    Expectation: Copy only the logical elements into independent storage for each overload.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = np.arange(40, dtype=np.float32)
    backing = Tensor(values, dtype=dtype, device="CPU")
    source = Tensor(np.zeros_like(values), dtype=dtype, device="CPU")
    source.set_(backing, 0, (3, 4), (4, 1))
    source_ptr = source.data_ptr()
    assert source_ptr == backing.data_ptr()

    result = _convert(source, overload, dtype, copy=True)
    assert _geometry(result) == ((3, 4), (4, 1), 0)
    assert result.dtype == dtype and result.data_ptr() != source_ptr
    np.testing.assert_array_equal(result.asnumpy(), values[:12].reshape(3, 4))


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("dtype", [ms.float32, ms.float16])
def test_tensor_to_copy_preserves_gradient(dtype):
    """
    Feature: Tensor.to
    Description: Copy or cast a gapped view with a nonuniform output gradient.
    Expectation: Gradients reach the base in its original shape and dtype.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    source = _on_current_device(np.arange(24, dtype=np.float32).reshape(4, 6))
    weights_np = np.arange(1, 10, dtype=np.float32).reshape(3, 3)
    weights = _on_current_device(weights_np)

    def loss(base):
        view = base[1:, ::2].transpose(1, 0)
        result = view.to(dtype, copy=True)
        return mint.sum(result.to(ms.float32) * weights)

    _, grad = ms.value_and_grad(loss)(source)
    expected = np.zeros((4, 6), dtype=np.float32)
    expected[1:, ::2] = weights_np.T
    assert grad.dtype == ms.float32
    np.testing.assert_array_equal(grad.asnumpy(), expected)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("shape,stride,offset,target_stride", [
    ((4, 3), (1, 4), 0, (1, 4)),
    ((3, 3), (2, 6), 6, (1, 3)),
    ((0, 3), (100, 7), 0, (100, 7)),
])
def test_tensor_to_copies_meta_view_layout(shape, stride, offset, target_stride):
    """
    Feature: Tensor.to
    Description: Convert a transpose, a gapped offset view or an empty view to Meta.
    Expectation: All overloads copy the layout into dense storage with zero offset.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    backing = _on_current_device(np.arange(24, dtype=np.float32))
    source = _on_current_device([0.0])
    source.set_(backing, offset, shape, stride)
    other = mint.empty((1,), dtype=ms.float16, device="meta")
    meta = mint.empty((1,), dtype=ms.float32, device="meta")
    meta.set_(mint.empty((24,), dtype=ms.float32, device="meta"), offset, shape, stride)

    for result in (source.to(device="meta", dtype=ms.float16), source.to(other), meta.to(ms.float16)):
        assert result.is_meta and result.dtype == ms.float16
        assert _geometry(result) == (shape, target_stride, 0)
    copied = meta.to("meta", copy=True)
    assert copied.is_meta and copied.dtype == ms.float32
    assert _geometry(copied) == (shape, target_stride, 0)
    assert _geometry(source) == _geometry(meta) == (shape, stride, offset)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_tensor_to_reuses_meta_view():
    """
    Feature: Tensor.to
    Description: Convert a Meta view without changing its device or dtype.
    Expectation: All three overloads retain the view's strides and share its gradient state.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    backing = mint.empty((12,), dtype=ms.float32, device="meta")
    source = mint.empty((12,), dtype=ms.float32, device="meta")
    source.set_(backing, 0, (4, 3), (1, 4))
    aliases = (source.to(ms.float32), source.to(backing), source.to("meta"))
    source._requires_grad = True  # pylint: disable=protected-access
    for alias in aliases:
        assert alias.is_meta and alias.dtype == ms.float32
        assert _geometry(alias) == ((4, 3), (1, 4), 0)
        assert alias._requires_grad  # pylint: disable=protected-access


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("shape", [(), (0, 3), (1, 3, 1)])
def test_tensor_to_copy_handles_boundary_shapes(shape):
    """
    Feature: Tensor.to
    Description: Request an independent copy of scalar, zero-sized and singleton tensors.
    Expectation: Preserve shape, stride and value, and keep native state independent for the copy.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    array = np.ones(shape, dtype=np.float32)
    source = _on_current_device(array)
    alias = source.to()
    result = source.to(ms.float32, copy=True)
    assert alias.dtype == result.dtype == source.dtype and alias.device == result.device == source.device
    assert _geometry(alias) == _geometry(source)
    assert _geometry(result) == (shape, tuple(source.stride()), 0)
    if array.size:
        assert alias.data_ptr() == source.data_ptr() and result.data_ptr() != source.data_ptr()
    source._requires_grad = True  # pylint: disable=protected-access
    assert alias._requires_grad and not result._requires_grad  # pylint: disable=protected-access
    np.testing.assert_array_equal(result.asnumpy(), array)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("dtype", [ms.float32, ms.float16])
def test_tensor_to_empty_view_stride_by_backend(dtype):
    """
    Feature: Tensor.to
    Description: Copy or cast a zero-element view with noncanonical strides.
    Expectation: Preserve the empty layout on Ascend and the CPU plugin path.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    source = _on_current_device(np.zeros(1, dtype=np.float32))
    backing = _on_current_device(np.zeros(1, dtype=np.float32))
    source.set_(backing, 0, (0, 3), (100, 7))
    assert tuple(source.stride()) == (100, 7)

    result = source.to(dtype, copy=True)
    preserve = ms.get_current_device().device_target == "Ascend" or "MS_OP_PLUGIN_PATH" in os.environ
    expected_stride = (100, 7) if preserve else (3, 1)
    assert result.dtype == dtype
    assert _geometry(result) == ((0, 3), expected_stride, 0)
    source._requires_grad = True  # pylint: disable=protected-access
    assert not result._requires_grad  # pylint: disable=protected-access


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_tensor_to_copies_expanded_view():
    """
    Feature: Tensor.to
    Description: Copy a view that repeats input values through a zero stride.
    Expectation: Produce a dense copy, without changing the source stride.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = np.arange(3, dtype=np.float32)
    backing = _on_current_device(values)
    source = _on_current_device(np.zeros_like(values))
    source.set_(backing, 0, (2, 3), (0, 1))
    result = source.to(copy=True)
    assert result.data_ptr() != source.data_ptr()
    assert _geometry(result) == ((2, 3), (3, 1), 0)
    assert tuple(source.stride()) == (0, 1)
    np.testing.assert_array_equal(result.asnumpy(), np.broadcast_to(values, (2, 3)))


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_tensor_to_reuses_pending_native_tensor():
    """
    Feature: Tensor.to
    Description: Pass pending input and option tensors to a no-op to(other) inside a gradient calculation.
    Expectation: Share the source view and preserve its gradient path.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    source = _on_current_device(np.arange(12, dtype=np.float32).reshape(3, 4))
    weights_np = np.arange(1, 13, dtype=np.float32).reshape(4, 3)
    weights = _on_current_device(weights_np)

    def loss(base):
        view = base.transpose(1, 0)
        alias = view.to(base + base)
        assert alias.data_ptr() == view.data_ptr()
        assert _geometry(alias) == _geometry(view)
        return mint.sum(alias * weights)

    _, grad = ms.value_and_grad(loss)(source)
    np.testing.assert_array_equal(grad.asnumpy(), weights_np.T)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_device_enum_parses_indexed_ascend_names():
    """
    Feature: Shared device enum conversion.
    Description: Parse indexed device names without creating a device tensor.
    Expectation: Indexed Ascend names resolve to the device type regardless of the configured card.
    """
    for name in ("Ascend", "npu"):
        for index in (0, 1):
            assert str_to_enum("Empty", "device", f"{name}:{index}") == str_to_enum("Empty", "device", name)
    for spec in ("npu:", "npu:-1", "npu:+1", "Ascend: 0", "Ascend:0x1", "npu:4294967296"):
        with pytest.raises(ValueError, match="Invalid device ordinal"):
            str_to_enum("Empty", "device", spec)
    for spec in ("CPU:0", "meta:0", "ascend:0", "NPU:0"):
        with pytest.raises(ValueError, match="Failed to convert"):
            str_to_enum("Empty", "device", spec)
    assert str_to_enum("Div", "rounding_mode", "floor") == str_to_enum("Div", "rounding_mode", "FLOOR")


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_device_enum_only_diagnoses_eager_requests(tmp_path):
    """
    Feature: Device ordinal diagnostics.
    Description: Parse indexed Ascend names in a CPU graph and in PyNative before Ascend initialization.
    Expectation: Both resolve the device type. Only the eager request logs a mismatch with the configured card.
    """
    # Logging is configured at import time and jit needs a source file.
    script = tmp_path / "device_enum.py"
    script.write_text(textwrap.dedent("""
        import mindspore as ms
        from mindspore._c_expression import DeviceContextManager
        from mindspore.ops._utils.arg_handler import str_to_enum

        ms.set_device("CPU")
        ms.set_context(mode=ms.GRAPH_MODE)

        @ms.jit
        def graph_enum(x):
            return x + str_to_enum("Empty", "device", "Ascend:1")

        result = graph_enum(ms.Tensor([0], ms.int64))
        ms.set_context(mode=ms.PYNATIVE_MODE)
        assert result.asnumpy()[0] == str_to_enum("Empty", "device", "Ascend")
        assert str_to_enum("Empty", "device", "npu:1") == str_to_enum("Empty", "device", "npu")
        context = DeviceContextManager.get_instance().get_device_context("Ascend")
        assert context is None or not context.initialized()
    """), encoding="utf-8")
    env = dict(os.environ, DEVICE_ID="0", GLOG_v="1", GLOG_logtostderr="1")
    env.pop("MS_SUBMODULE_LOG_v", None)
    run = subprocess.run([sys.executable, str(script)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, check=False)
    assert run.returncode == 0, run.stdout
    assert "Requested device Ascend:1" not in run.stdout
    assert run.stdout.count("Requested device npu:1 differs from the configured device Ascend:0") == 1


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_tensor_to_rejects_embedded_null_in_device():
    """
    Feature: Tensor.to
    Description: Pass a device string with an embedded null after a valid prefix.
    Expectation: Reject the full string instead of accepting its prefix.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    source = _on_current_device(np.arange(3, dtype=np.float32))
    for spec in ("cpu\x00ignored", f"npu:{ms.get_context('device_id')}\x00ignored"):
        with pytest.raises(ValueError):
            source.to(spec)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_tensor_to_reuses_storage_on_current_ascend_device():
    """
    Feature: Tensor.to
    Description: Request the current Ascend device explicitly.
    Expectation: Reuse the input storage when the device and dtype are unchanged.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    source = _on_current_device(np.arange(3, dtype=np.float32))
    active = ms.get_current_device().device_id
    alias = source.to(f"Ascend:{active}")
    assert alias.device == source.device and alias.data_ptr() == source.data_ptr()


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_tensor_to_preserves_dispatch_and_trace():
    """
    Feature: Tensor.to
    Description: Convert inside a dispatch guard and inside a compiled function.
    Expectation: Dispatch handles real copies, a no-op reuses its view and graph capture computes the expected value.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    source = _on_current_device(values)
    view = source.transpose(1, 0)
    copies = []

    class RecordDispatch(MsDispatchMode):
        def __ms_dispatch__(self, func, args=(), kwargs=None):
            if func.name == "InplaceCopy":
                copies.append((args[0].dtype, args[1].dtype))
            return func(*args, **(kwargs or {}))

    with RecordDispatch():
        wrapped = view.to(ms.float32)
        converted = view.to(ms.float16)
        copied = view.to(ms.float32, copy=True)
    assert wrapped.dtype == view.dtype and wrapped.data_ptr() == view.data_ptr()
    assert _geometry(wrapped) == _geometry(view)
    assert copies == [(ms.float16, ms.float32), (ms.float32, ms.float32)]
    preserve = ms.get_current_device().device_target == "Ascend" or "MS_OP_PLUGIN_PATH" in os.environ
    for result, dtype in [(converted, ms.float16), (copied, ms.float32)]:
        assert result.device == view.device and result.dtype == dtype and result.data_ptr() != view.data_ptr()
        assert _geometry(result) == ((4, 3), (1, 4) if preserve else (3, 1), 0)
        np.testing.assert_array_equal(result.asnumpy(), values.T)

    class SubTensor(Tensor):
        """Use a subclass as the other argument."""

    other = Tensor._make_subclass(SubTensor, source)  # pylint: disable=protected-access
    result = source.to(other)
    assert result.device == other.device and result.dtype == other.dtype
    assert result.data_ptr() == source.data_ptr()

    @ms.jit(backend="ms_backend")
    def add_one(tensor):
        return tensor.to(ms.float32) + 1

    np.testing.assert_array_equal(add_one(source).asnumpy(), values + 1)
