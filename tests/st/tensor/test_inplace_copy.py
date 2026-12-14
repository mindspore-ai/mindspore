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
"""Regression tests for in-place copies between CPU and Ascend tensors and views."""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import mindspore as ms
from tests.mark_utils import arg_mark


def _run_strict_ascend(script, *, use_cpu_plugin):
    env = dict(os.environ, MS_DEV_DISABLE_AUTO_H2D="1", DEVICE_TARGET="Ascend")
    env.setdefault("DEVICE_ID", str(ms.get_context("device_id")))
    if not use_cpu_plugin:
        env.pop("MS_OP_PLUGIN_PATH", None)
    subprocess.run([sys.executable, "-c", textwrap.dedent(script)], env=env, check=True)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_inplace_copy_cross_device_with_strict_dispatch():
    """
    Feature: Explicit host-device copy in PyNative.
    Description: Transfer between CPU and Ascend with strict Tensor device dispatch enabled.
    Expectation: Copy into the original destination and reject invalid broadcasts and mixed-device arithmetic.
    """
    script = """
        import numpy as np
        import pytest
        import mindspore as ms
        from tests.device_utils import set_device

        set_device()
        ms.set_context(mode=ms.PYNATIVE_MODE)
        source = ms.Tensor([2.0, -3.0], ms.float32, device="CPU")
        device_tensor = source.to(device="Ascend")
        assert source.device == "CPU"
        assert device_tensor.device == f"Ascend:{ms.get_context('device_id')}"
        np.testing.assert_array_equal(device_tensor.asnumpy(), [2.0, -3.0])

        destination = ms.Tensor([0.0, 0.0], ms.float32, device="CPU")
        destination.copy_(device_tensor)
        assert destination.device == "CPU"
        np.testing.assert_array_equal(destination.asnumpy(), [2.0, -3.0])

        for src, dst in [(source, ms.Tensor([0.0, 0.0], ms.float16, device="CPU").to(device="Ascend")),
                         (device_tensor, ms.Tensor([0.0, 0.0], ms.float16, device="CPU"))]:
            src_device, dst_device = src.device, dst.device
            src_ptr, dst_ptr = src.data_ptr(), dst.data_ptr()
            result = dst.copy_(src)
            assert src.device == src_device and src.data_ptr() == src_ptr
            assert dst.device == result.device == dst_device and dst.data_ptr() == result.data_ptr() == dst_ptr
            assert src.dtype == ms.float32 and dst.dtype == result.dtype == ms.float16
            np.testing.assert_array_equal(dst.asnumpy(), [2.0, -3.0])
            np.testing.assert_array_equal(src.asnumpy(), [2.0, -3.0])

        host_dst = ms.Tensor([1.0, 2.0, 3.0], ms.float32, device="CPU")
        device_dst = host_dst.to(device="Ascend")
        for src, dst in [(device_tensor, device_dst), (source, device_dst), (device_tensor, host_dst)]:
            with pytest.raises(RuntimeError, match="For 'InplaceCopy', cannot broadcast source shape"):
                dst.copy_(src).asnumpy()
            np.testing.assert_array_equal(dst.asnumpy(), [1.0, 2.0, 3.0])

        with pytest.raises(RuntimeError, match="multiple device types"):
            (source + device_tensor).asnumpy()
    """
    _run_strict_ascend(script, use_cpu_plugin=False)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("use_cpu_plugin", [False, True])
def test_inplace_copy_d2h_preserves_cpu_view_backing(use_cpu_plugin):
    """
    Feature: Mixed-dtype Ascend to CPU copy.
    Description: Copy two elements into a contiguous CPU view of a larger allocation.
    Expectation: Write only the view with either CPU implementation.
    """
    if use_cpu_plugin and not os.environ.get("MS_OP_PLUGIN_PATH"):
        pytest.skip("requires the CPU InplaceCopy plugin")
    script = """
        import numpy as np
        import mindspore as ms
        from tests.device_utils import set_device

        set_device()
        ms.set_context(mode=ms.PYNATIVE_MODE)
        backing_values = np.arange(8, dtype=np.float32)
        backing = ms.Tensor(backing_values, device="CPU").to(device="Ascend")
        view = ms.Tensor([0.0, 0.0], ms.float32, device="CPU").to(device="Ascend")
        view.set_(backing, 0, (2,), (1,))
        target_values = np.full(7, -7, dtype=np.float16)
        target_backing = ms.Tensor(target_values.copy(), device="CPU")
        mixed_view_target = ms.Tensor([0.0, 0.0], ms.float16, device="CPU")
        mixed_view_target.set_(target_backing, 0, (2,), (1,))
        src_ptr, dst_ptr = view.data_ptr(), mixed_view_target.data_ptr()

        result = mixed_view_target.copy_(view)
        assert result.device == "CPU" and result.data_ptr() == dst_ptr and result.dtype == ms.float16
        target_values[:2] = backing_values[:2]

        assert view.device == backing.device and view.data_ptr() == backing.data_ptr() == src_ptr
        assert mixed_view_target.device == "CPU"
        assert mixed_view_target.data_ptr() == target_backing.data_ptr() == dst_ptr
        assert view.dtype == ms.float32 and mixed_view_target.dtype == ms.float16
        for tensor in (view, mixed_view_target):
            assert (tensor.shape, tuple(tensor.stride()), tensor.storage_offset()) == ((2,), (1,), 0)
        np.testing.assert_array_equal(backing.asnumpy(), backing_values)
        np.testing.assert_array_equal(mixed_view_target.asnumpy(), target_values[:2])
        np.testing.assert_array_equal(target_backing.asnumpy(), target_values)
    """
    _run_strict_ascend(script, use_cpu_plugin=use_cpu_plugin)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("use_cpu_plugin", [False, True])
def test_inplace_copy_h2d_matches_cpu_conversion(use_cpu_plugin):
    """
    Feature: Mixed-dtype host-to-device copies.
    Description: Transfer a contiguous CPU view at a nonzero offset, including NaNs with distinct payloads.
    Expectation: The copied values match the CPU conversion bit for bit and the source stays intact.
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
            target = ms.mint.empty(values.shape, dtype=dtype, device="Ascend")
            copied = target.copy_(source)
            assert copied.data_ptr() == target.data_ptr()
            assert copied.device == target.device and copied.dtype == dtype
            np.testing.assert_array_equal(copied.asnumpy().view(bits), expected)
            np.testing.assert_array_equal(backing.asnumpy().view(np.uint8), padded.view(np.uint8))
    """
    _run_strict_ascend(script, use_cpu_plugin=use_cpu_plugin)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("source_on_ascend", [False, True])
def test_inplace_copy_cross_device_views_without_cpu_plugin(source_on_ascend):
    """
    Feature: Explicit host-device copy in PyNative.
    Description: Copy between a contiguous CPU tensor and a non-contiguous Ascend view of the same dtype.
    Expectation: Copy the logical view elements and preserve both backing allocations.
    """
    script = f"""
        import numpy as np
        import mindspore as ms
        from mindspore.ops.auto_generate import inplace_copy
        from tests.device_utils import set_device

        set_device()
        ms.set_context(mode=ms.PYNATIVE_MODE)

        shape, stride, offset = (3, 3), (2, 6), 6
        indices = offset + 2 * np.arange(3)[:, None] + 6 * np.arange(3)[None, :]
        backing_values = np.arange(40, dtype=np.float32) + 10
        cpu_values = np.arange(9, dtype=np.float32).reshape(shape) - 5
        backing = ms.Tensor(backing_values, device="CPU").to(device="Ascend")
        view = ms.Tensor(np.zeros_like(backing_values), device="CPU").to(device="Ascend")
        view.set_(backing, offset, shape, stride)
        cpu = ms.Tensor(cpu_values, device="CPU")
        assert view.device == f"Ascend:{{ms.get_context('device_id')}}" and cpu.device == "CPU"
        assert not view.is_contiguous() and cpu.is_contiguous()

        if {source_on_ascend}:
            source, target = view, cpu
            expected = backing_values[indices]
        else:
            source, target = cpu, view
            expected = cpu_values.copy()
        source_device, target_device = source.device, target.device
        source_ptr, target_ptr = source.data_ptr(), target.data_ptr()
        backing_ptr = backing.data_ptr()
        expected_backing = backing_values.copy()
        if not {source_on_ascend}:
            expected_backing[indices] = expected

        result = inplace_copy(target, source, False)
        assert source.device == source_device and target.device == result.device == target_device
        assert source.data_ptr() == source_ptr and target.data_ptr() == target_ptr == result.data_ptr()
        assert backing.data_ptr() == backing_ptr
        assert (view.shape, tuple(view.stride()), view.storage_offset()) == (shape, stride, offset)
        assert (cpu.shape, tuple(cpu.stride()), cpu.storage_offset()) == (shape, (3, 1), 0)
        assert source.dtype == target.dtype == result.dtype == ms.float32
        np.testing.assert_array_equal(result.asnumpy(), expected)
        np.testing.assert_array_equal(target.asnumpy(), expected)
        np.testing.assert_array_equal(source.asnumpy(), expected)

        np.testing.assert_array_equal(backing.asnumpy(), expected_backing)
    """
    _run_strict_ascend(script, use_cpu_plugin=False)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("use_cpu_plugin", [False, True])
def test_inplace_copy_cross_device_view_offsets(use_cpu_plugin):
    """
    Feature: Cross-device InplaceCopy with storage offsets.
    Description: Queue copies of dense and gapped views in both directions on a non-default stream.
    Expectation: Only logical destination elements change, including when the views have identical strides.
    """
    if use_cpu_plugin and not os.environ.get("MS_OP_PLUGIN_PATH"):
        pytest.skip("requires the CPU InplaceCopy plugin")
    script = """
        import numpy as np
        import mindspore as ms
        from tests.device_utils import set_device

        set_device()
        ms.set_context(mode=ms.PYNATIVE_MODE)

        def make_view(values, device, offset, shape, stride):
            backing = ms.Tensor(values.copy(), device="CPU")
            if device == "Ascend":
                backing = backing.to(device=device)
            view = ms.mint.empty(shape, dtype=ms.float32, device=device)
            view.set_(backing, offset, shape, stride)
            indices = offset + np.arange(shape[0])[:, None] * stride[0] + np.arange(shape[1])[None, :] * stride[1]
            return backing, view, indices

        cases = [
            ((2, 3), (3, 1), (3, 1)),  # Contiguous subranges at different offsets.
            ((2, 3), (1, 2), (1, 2)),  # Matching dense transposes.
            ((2, 3), (7, 2), (7, 2)),  # Equal strides with holes.
            ((2, 3), (7, 2), (3, 1)),  # Pack at the source and transfer directly to the destination.
            ((2, 3), (1, 2), (3, 1)),  # Dense tensors with different physical orders.
            ((1, 3), (6, 2), (3, 1)),  # Pack a row, then broadcast on the destination.
        ]
        checks = []
        stream = ms.runtime.Stream()
        with ms.runtime.StreamCtx(stream):
            for src_device, dst_device in [("CPU", "Ascend"), ("Ascend", "CPU")]:
                for non_blocking in (False, True):
                    for shape, src_stride, dst_stride in cases:
                        values = np.arange(32, dtype=np.float32) + len(checks)
                        expected = np.full(32, -1, dtype=np.float32)
                        src_base, src, reads = make_view(values, src_device, 3, shape, src_stride)
                        dst_base, dst, writes = make_view(expected, dst_device, 5, (2, 3), dst_stride)
                        expected[writes] = values[reads]
                        dst.copy_(src, non_blocking=non_blocking)
                        checks.extend([(src_base, values), (dst_base, expected)])
            stream.synchronize()
        for backing, expected in checks:
            np.testing.assert_array_equal(backing.asnumpy(), expected)
    """
    _run_strict_ascend(script, use_cpu_plugin=use_cpu_plugin)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_inplace_copy_transfers_cpu_operator_output_without_readback():
    """
    Feature: Explicit host-device copy in PyNative.
    Description: Copy a CPU operator output to Ascend immediately after the operator returns.
    Expectation: Read the CPU result after its producer completes, without a prior host readback.
    """
    script = """
        import numpy as np
        import mindspore as ms
        from tests.device_utils import set_device

        set_device()
        ms.set_context(mode=ms.PYNATIVE_MODE)

        values = np.arange(131072, dtype=np.float32)
        lhs = ms.Tensor(values, device="CPU")
        rhs = ms.Tensor(np.full_like(values, 3.25), device="CPU")
        target = ms.Tensor(np.zeros_like(values), device="CPU").to(device="Ascend")
        target_ptr = target.data_ptr()

        source = ms.mint.add(lhs, rhs)
        result = target.copy_(source)

        assert source.device == "CPU"
        assert result.device == target.device == f"Ascend:{ms.get_context('device_id')}"
        assert result.data_ptr() == target.data_ptr() == target_ptr
        np.testing.assert_array_equal(result.asnumpy(), values + 3.25)
    """
    _run_strict_ascend(script, use_cpu_plugin=False)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
@pytest.mark.parametrize("use_cpu_plugin", [False, True])
def test_inplace_copy_cross_device_views(use_cpu_plugin):
    """
    Feature: Explicit host-device copy in PyNative.
    Description: Copy mixed-dtype views in both directions on a non-default stream.
    Expectation: Each copy updates the destination backing storage and preserves the source and view layouts.
    """
    if use_cpu_plugin and not os.environ.get("MS_OP_PLUGIN_PATH"):
        pytest.skip("requires the CPU InplaceCopy plugin")
    script = """
        import numpy as np
        import mindspore as ms
        from tests.device_utils import set_device

        set_device()
        ms.set_context(mode=ms.PYNATIVE_MODE)

        def tensor_on(values, device, dtype):
            tensor = ms.Tensor(values, dtype, device="CPU")
            return tensor if device == "CPU" else tensor.to(device="Ascend")

        stream = ms.runtime.Stream()
        with ms.runtime.StreamCtx(stream):
            for source_device, target_device in [("CPU", "Ascend"), ("Ascend", "CPU")]:
                src_values = np.arange(40, dtype=np.float32) + 10
                dst_values = np.full(31, -71, dtype=np.float16)
                src_backing = tensor_on(src_values, source_device, ms.float32)
                dst_backing = tensor_on(dst_values, target_device, ms.float16)
                source = tensor_on(np.zeros_like(src_values), source_device, ms.float32)
                target = tensor_on(np.zeros_like(dst_values), target_device, ms.float16)
                source.set_(src_backing, 6, (3, 3), (2, 6))
                target.set_(dst_backing, 5, (3, 3), (6, 2))
                src_indices = 6 + 2 * np.arange(3)[:, None] + 6 * np.arange(3)[None, :]
                dst_indices = 5 + 6 * np.arange(3)[:, None] + 2 * np.arange(3)[None, :]
                expected = src_values[src_indices].astype(np.float16)
                expected_backing = dst_values.copy()
                expected_backing[dst_indices] = expected
                src_ptr, dst_ptr = source.data_ptr(), target.data_ptr()

                result = target.copy_(source, non_blocking=True)

                assert source.data_ptr() == src_ptr and source.device.startswith(source_device)
                assert target.data_ptr() == result.data_ptr() == dst_ptr and target.device.startswith(target_device)
                assert tuple(source.stride()) == (2, 6) and source.storage_offset() == 6
                assert tuple(target.stride()) == (6, 2) and target.storage_offset() == 5
                np.testing.assert_array_equal(src_backing.asnumpy(), src_values)
                np.testing.assert_array_equal(target.asnumpy(), expected)
                np.testing.assert_array_equal(dst_backing.asnumpy(), expected_backing)

            src = tensor_on([2.0, -3.0], "Ascend", ms.float32)
            dst = tensor_on([0.0, 0.0], "CPU", ms.float16)
            dst_ptr = dst.data_ptr()
            dst.copy_(src, non_blocking=True)
            assert dst.device == "CPU" and dst.data_ptr() == dst_ptr
            np.testing.assert_array_equal(dst.asnumpy(), [2.0, -3.0])
    """
    _run_strict_ascend(script, use_cpu_plugin=use_cpu_plugin)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("use_cpu_plugin", [False, True])
def test_cpu_inplace_copy_preserves_view_backing(use_cpu_plugin):
    """
    Feature: In-place copy between CPU tensor views.
    Description: Copy CPU views with different offsets, storage sizes, strides and dtypes.
    Expectation: Write the selected destination elements and preserve both storage layouts and the source.
    """
    if use_cpu_plugin and not os.environ.get("MS_OP_PLUGIN_PATH"):
        pytest.skip("requires the CPU InplaceCopy plugin")
    env = dict(os.environ, MS_DEV_DISABLE_AUTO_H2D="1", DEVICE_TARGET="CPU")
    if not use_cpu_plugin:
        env.pop("MS_OP_PLUGIN_PATH", None)
    script = """
        from itertools import product
        import numpy as np
        import mindspore as ms

        ms.set_device("CPU")
        ms.set_context(mode=ms.PYNATIVE_MODE)

        # Each layout specifies the stride, storage offset and backing size for a 3x3 view.
        compact = ((3, 1), 0, 9)
        layouts = [compact, ((3, 1), 0, 40), ((3, 1), 5, 40), ((2, 6), 6, 40)]
        dtypes = [np.float16, np.float32]

        def make_view(values, stride, offset):
            backing = ms.Tensor(values.copy(), device="CPU")
            view = ms.Tensor(np.zeros_like(values), device="CPU")
            view.set_(backing, offset, (3, 3), stride)
            indices = offset + stride[0] * np.arange(3)[:, None] + stride[1] * np.arange(3)[None, :]
            return view, backing, indices

        def metadata(tensor):
            return (tensor.data_ptr(), tensor.device, tensor.dtype, tensor.shape,
                    tuple(tensor.stride()), tensor.storage_offset())

        for (src_stride, src_offset, src_size), (dst_stride, dst_offset, dst_size), src_dtype, dst_dtype in product(
                layouts, layouts, dtypes, dtypes):
            src_values = np.arange(src_size, dtype=src_dtype) + 10
            dst_values = -np.arange(dst_size, dtype=dst_dtype) - 25
            source, src_backing, src_indices = make_view(src_values, src_stride, src_offset)
            target, dst_backing, dst_indices = make_view(dst_values, dst_stride, dst_offset)
            source_metadata, target_metadata = metadata(source), metadata(target)
            expected = src_values[src_indices].astype(dst_dtype)
            expected_backing = dst_values.copy()
            expected_backing[dst_indices] = expected

            result = target.copy_(source)

            assert metadata(source) == source_metadata
            assert metadata(target) == metadata(result) == target_metadata
            np.testing.assert_array_equal(src_backing.asnumpy(), src_values)
            np.testing.assert_array_equal(dst_backing.asnumpy(), expected_backing)
            np.testing.assert_array_equal(target.asnumpy(), expected)

        for (stride, offset, size), src_dtype in product(layouts, dtypes):
            values = np.full(size, -1, dtype=np.float32)
            target, backing, indices = make_view(values, stride, offset)
            row = np.arange(3, dtype=src_dtype).reshape(1, 3)
            target.copy_(ms.Tensor(row, device="CPU"))
            values[indices] = row
            np.testing.assert_array_equal(backing.asnumpy(), values)
    """
    subprocess.run([sys.executable, "-c", textwrap.dedent(script)], env=env, check=True)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_inplace_copy_cross_device_formats():
    """
    Feature: InplaceCopy between CPU and Ascend without the CPU plugin.
    Description: Copy an NCHW tensor in both directions and try to copy a blocked FRACTAL_NZ tensor.
    Expectation: Logical values survive NCHW transfers and blocked storage is never copied as a flat array.
    """
    script = """
        import numpy as np
        import pytest
        import mindspore as ms
        from tests.device_utils import set_device

        set_device()
        ms.set_context(mode=ms.PYNATIVE_MODE)
        nchw, fractal_nz = 0, 29
        shape = (1, 16, 4, 4)
        values = np.arange(256, dtype=np.float16).reshape(shape)
        device = ms.ops.auto_generate.format_cast(ms.mint.zeros(shape, dtype=ms.float16), nchw)
        device.copy_(ms.Tensor(values.copy(), device="CPU"))
        host = ms.Tensor(np.zeros_like(values), device="CPU")
        host.copy_(device)
        np.testing.assert_array_equal(host.asnumpy(), values)
        np.testing.assert_array_equal(device.asnumpy(), values)

        blocked = ms.ops.auto_generate.format_cast(ms.mint.zeros((32, 32), dtype=ms.float16), fractal_nz)
        host = ms.Tensor(np.zeros((32, 32), dtype=np.float16), device="CPU")
        for dst, src in [(blocked, host), (host, blocked)]:
            with pytest.raises(RuntimeError, match="requires Default, ND, NCHW or NCDHW"):
                dst.copy_(src).asnumpy()
    """
    _run_strict_ascend(script, use_cpu_plugin=False)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_inplace_copy_complex_to_bool(dtype):
    """
    Feature: Convert complex values to bool on CPU.
    Description: Copy a matrix and its transpose, including purely imaginary values.
    Expectation: Either a nonzero real or imaginary component makes the result true.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = np.array([[1j, 0j], [1 + 0j, -2j]], dtype=dtype)
    src = ms.Tensor(values, device="CPU")
    expected = np.array([[True, False], [True, True]])
    for source, result in ((src, expected), (src.t(), expected.T)):
        dst = ms.Tensor(np.zeros((2, 2), dtype=bool), device="CPU")
        dst.copy_(source)
        np.testing.assert_array_equal(dst.asnumpy(), result)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=128)
def test_inplace_copy_empty_destination_broadcast():
    """
    Feature: Validate broadcasting for an empty copy.
    Description: Copy into a fixed (0, 3) destination with valid and invalid source shapes.
    Expectation: An empty destination accepts broadcastable inputs and rejects incompatible shapes.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    device = ms.get_current_device().device_target
    dst = ms.mint.empty((0, 3), dtype=ms.float32, device=device)
    for shape in ((), (3,), (1, 3), (0, 3)):
        src = ms.mint.empty(shape, dtype=ms.float32, device=device)
        assert dst.copy_(src).asnumpy().shape == (0, 3)

    for shape in ((2, 2), (1, 0, 3)):
        src = ms.mint.empty(shape, dtype=ms.float32, device=device)
        with pytest.raises(RuntimeError, match="broadcast|must match"):
            dst.copy_(src).asnumpy()
        assert dst.shape == (0, 3)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_inplace_copy_strided_broadcast_chunks():
    """
    Feature: Native CPU copy into a strided view.
    Description: Broadcast a gapped source across the middle axis and convert it while writing a transposed view.
    Expectation: Parallel chunks preserve both offsets and leave gaps in the destination untouched.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    rows, columns, depth = 129, 257, 3
    values = np.arange(rows * depth * 2 + 1, dtype=np.float32)
    src_backing = ms.Tensor(values.copy(), device="CPU")
    src = ms.Tensor([0.0], ms.float32, device="CPU")
    src.set_(src_backing, 1, (rows, 1, depth), (2 * depth, 1, 2))
    expected = np.full(rows * columns * depth * 2 + 7, -1, dtype=np.float16)
    dst_backing = ms.Tensor(expected.copy(), device="CPU")
    dst = ms.Tensor([0.0], ms.float16, device="CPU")
    dst.set_(dst_backing, 3, (rows, columns, depth), (2 * depth, 2 * rows * depth, 2))

    dst.copy_(src)

    expected[3:-4:2].reshape(columns, rows, depth)[:] = values[1::2].reshape(rows, depth)
    np.testing.assert_array_equal(dst_backing.asnumpy(), expected)
    np.testing.assert_array_equal(src_backing.asnumpy(), values)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_inplace_copy_shared_cpu_storage():
    """
    Feature: CPU copies between views of one storage.
    Description: Compare disjoint, identical and partially overlapping views of the same storage.
    Expectation: Only the disjoint copy changes the underlying array.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = np.arange(32, dtype=np.float32)
    backing = ms.Tensor(values.copy(), device="CPU")
    src = ms.Tensor([0.0], ms.float32, device="CPU")
    dst = ms.Tensor([0.0], ms.float32, device="CPU")
    src.set_(backing, 0, (4, 4), (8, 2))
    dst.set_(backing, 1, (4, 4), (8, 2))
    dst.copy_(src)
    values[1::2] = values[::2]
    np.testing.assert_array_equal(backing.asnumpy(), values)

    # Two handles to the same expanded view constitute a self-copy, even with stride zero.
    src.set_(backing, 1, (4, 4), (0, 1))
    dst.set_(backing, 1, (4, 4), (0, 1))
    dst.copy_(src)
    np.testing.assert_array_equal(backing.asnumpy(), values)

    src.set_(backing, 0, (4, 4), (1, 4))
    dst.set_(backing, 0, (4, 4), (4, 1))
    with pytest.raises(RuntimeError, match="single memory location"):
        dst.copy_(src).asnumpy()
    np.testing.assert_array_equal(backing.asnumpy(), values)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_inplace_copy_invalid_cpu_views():
    """
    Feature: Validate CPU copy destinations before writing.
    Description: Try incompatible shapes, an out-of-bounds last element and a repeated destination.
    Expectation: Each invalid operation leaves the original storage unchanged.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = np.arange(5, dtype=np.float32)
    backing = ms.Tensor(values.copy(), device="CPU")
    dst = ms.Tensor([0.0], ms.float32, device="CPU")
    dst.set_(backing, 0, (3,), (2,))
    with pytest.raises(RuntimeError, match="broadcast|must match"):
        dst.copy_(ms.Tensor([8.0, 9.0], ms.float32, device="CPU")).asnumpy()
    np.testing.assert_array_equal(backing.asnumpy(), values)

    with pytest.raises(RuntimeError, match="out of bounds"):
        dst.set_(backing, 1, (3,), (2,)).asnumpy()
    np.testing.assert_array_equal(backing.asnumpy(), values)

    dst.set_(backing, 0, (3,), (0,))
    with pytest.raises(RuntimeError, match="same memory address|single memory location"):
        dst.copy_(ms.Tensor([6.0, 7.0, 8.0], ms.float32, device="CPU")).asnumpy()
    np.testing.assert_array_equal(backing.asnumpy(), values)
