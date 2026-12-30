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
"""Check the native stream handle exposed to TorchNPU callers."""
import ctypes
import os

import pytest

import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_top_level_event_on_npu_stream():
    """
    Feature: Top-level MSAdapter events.
    Description: Record an event on a non-default stream and wait on it from the current stream.
    Expectation: The native runtime accepts the event and reports completion after synchronization.
    """
    ms.set_device("Ascend", int(os.environ.get("DEVICE_ID", "0")))
    stream = msa.npu.Stream()
    event = msa.Event()
    assert isinstance(event, ms.runtime.Event)
    event.record(stream)
    msa.npu.current_stream().wait_event(event)
    event.synchronize()
    assert event.query()


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_npu_stream_handle():
    """
    Feature: MSAdapter NPU stream handles.
    Description: Keep both stream objects across normal and exceptional context exits.
    Expectation: Each read-only handle follows its own stream and the previous stream is restored.
    """
    ms.set_device("Ascend", int(os.environ.get("DEVICE_ID", "0")))
    original = msa.npu.current_stream()
    other = msa.npu.Stream()
    original_ptr = original.stream_ptr()
    other_ptr = other.stream_ptr()
    assert original_ptr != 0
    assert other_ptr != 0
    assert original_ptr != other_ptr
    assert isinstance(original.npu_stream, int)
    assert original.npu_stream == original_ptr
    with pytest.raises(AttributeError):
        original.npu_stream = other_ptr

    with msa.npu.stream(other):
        assert msa.npu.current_stream().npu_stream == other_ptr
        assert original.npu_stream == original_ptr
    assert msa.npu.current_stream().npu_stream == original_ptr
    assert other.npu_stream == other_ptr

    with pytest.raises(RuntimeError, match="exit stream"):
        with msa.npu.stream(other):
            assert msa.npu.current_stream().npu_stream == other_ptr
            raise RuntimeError("exit stream")
    assert msa.npu.current_stream().npu_stream == original_ptr


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_npu_stream_null_handle(monkeypatch):
    """
    Feature: MSAdapter NPU stream handles.
    Description: Simulate a failed native stream lookup without destroying a live stream.
    Expectation: Accessing npu_stream raises instead of exposing a null handle.
    """
    ms.set_device("Ascend", int(os.environ.get("DEVICE_ID", "0")))
    stream = msa.npu.Stream()
    monkeypatch.setattr(stream, "stream_ptr", lambda: 0)
    with pytest.raises(RuntimeError, match="null handle"):
        _ = stream.npu_stream


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("use_default", [True, False])
def test_npu_stream_external_launch_order(use_default):
    """
    Feature: MSAdapter NPU stream handles.
    Description: Enqueue a native write after PyNative writes on the same stream.
    Expectation: The native write runs last on both default and non-default streams.
    """
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device_id)
    stream = ms.runtime.default_stream() if use_default else msa.npu.Stream()
    memset_async = ctypes.CDLL("libascendcl.so").aclrtMemsetAsync
    memset_async.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p]
    memset_async.restype = ctypes.c_int
    with msa.npu.stream(stream):
        size = 4096
        tensor = msa.ones((size,), dtype=msa.uint8, device=f"npu:{device_id}")
        # Resolve the address before queuing writes, since data_ptr() itself waits for dispatch.
        address = tensor.data_ptr()
        for _ in range(64):
            tensor.fill_(3)
        ret = memset_async(address, size, 0, size, stream.npu_stream)
        assert ret == 0
        stream.synchronize()
        assert not tensor.cpu().numpy().any()
