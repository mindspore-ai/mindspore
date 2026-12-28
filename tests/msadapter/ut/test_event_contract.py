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
"""Contract tests for ``torch.Event`` / ``torch.cuda.Event`` bridging."""

# Import order intentionally installs the MSAdapter Torch proxy first.
# pylint: disable=wrong-import-order

import pytest

import mindspore
from mindspore import msadapter as msa
from msadapter import accelerator
from torch import Event as TorchEvent

import torch_npu  # pylint: disable=wrong-import-order


def test_torch_event_imports_and_inheritance():
    """
    Feature: Public Event names and runtime compatibility.
    Description: Resolve generic, CUDA and NPU Event names through the Torch proxy.
    Expectation: Generic Event is exported and events also satisfy the runtime Event type.
    """
    assert TorchEvent is msa.Event
    assert msa.cuda.Event is msa.npu.Event
    assert torch_npu.npu.Event is msa.cuda.Event
    event = TorchEvent(device="cpu")
    assert isinstance(event, mindspore.runtime.Event)
    if accelerator.current_accelerator() is not None:
        assert isinstance(msa.cuda.Event(), mindspore.runtime.Event)


def test_cpu_and_meta_event_constructor_semantics():
    """
    Feature: CPU/meta Event properties and no-op operations.
    Description: Construct CPU and meta events with timing and interprocess flags.
    Expectation: Device metadata, repr, no-op waits, and unsupported record errors match PyTorch.
    """
    cpu_event = TorchEvent(device="cpu", enable_timing=True, blocking=True, interprocess=True)
    assert str(cpu_event.device) == "cpu"
    assert cpu_event.event_id == 0
    assert repr(cpu_event) == (
        "torch.Event device_type=cpu, device_index=-1, event_flag=1, event_id=0")
    assert cpu_event.wait() is None
    assert cpu_event.synchronize() is None
    assert cpu_event.query() is True
    with pytest.raises(RuntimeError, match="cpu backend doesn't support events"):
        cpu_event.record()

    meta_event = TorchEvent(device="meta")
    assert str(meta_event.device) == "meta"
    assert meta_event.wait() is None
    assert meta_event.synchronize() is None
    assert meta_event.query() is True
    with pytest.raises(RuntimeError, match="meta backend doesn't support events"):
        meta_event.record()

    cpu_index_event = TorchEvent(device="cpu:3")
    assert str(cpu_index_event.device) == "cpu"
    torch_device_event = TorchEvent(device=msa.device("cpu"))
    assert str(torch_device_event.device) == "cpu"


def test_default_event_device_follows_current_accelerator():
    """
    Feature: Default Event device selection.
    Description: Construct Event without a device and compare with current accelerator discovery.
    Expectation: The default device type is the current accelerator or CPU.
    """
    current = accelerator.current_accelerator()
    expected_type = current.type if current is not None else "cpu"
    event = TorchEvent()
    assert event.device.type == expected_type
    assert event.wait() is None
    assert event.synchronize() is None
    assert event.query() is True


def test_event_constructor_argument_validation():
    """
    Feature: Event argument validation.
    Description: Pass invalid device and boolean flag types and values.
    Expectation: PyTorch-compatible TypeError/RuntimeError are raised.
    """
    for name in ("enable_timing", "blocking", "interprocess"):
        with pytest.raises(TypeError, match=f"argument '{name}' must be bool, not int"):
            TorchEvent(device="cpu", **{name: 1})
    with pytest.raises(TypeError, match="must be torch.device, not float"):
        TorchEvent(device=1.5)
    with pytest.raises(TypeError, match="must be torch.device, not bool"):
        TorchEvent(device=True)
    with pytest.raises(RuntimeError, match="Device index must not be negative"):
        TorchEvent(device=-1)
    with pytest.raises(RuntimeError):
        TorchEvent(device="bogus")


def test_event_elapsed_time_checks():
    """
    Feature: Timing validation order for ``elapsed_time``.
    Description: Compare timing flag and recorded-state errors between CPU events.
    Expectation: PyTorch's ValueError messages are preserved before backend execution.
    """
    plain = TorchEvent(device="cpu")
    timed = TorchEvent(device="cpu", enable_timing=True)
    with pytest.raises(RuntimeError, match="expected other to be a torch.Event object"):
        plain.elapsed_time(object())
    with pytest.raises(ValueError, match="Both events must be created with argument 'enable_timing=True'."):
        plain.elapsed_time(timed)
    with pytest.raises(ValueError, match="Both events must be created with argument 'enable_timing=True'."):
        timed.elapsed_time(plain)
    with pytest.raises(ValueError, match="Both events must be recorded before calculating elapsed time."):
        timed.elapsed_time(TorchEvent(device="cpu", enable_timing=True))


def test_event_ipc_handles_are_rejected():
    """
    Feature: Unsupported IPC handle surface.
    Description: Call ipc_handle and from_ipc_handle on generic and CUDA events.
    Expectation: Explicit NotImplementedError instead of AttributeError or silent fallback.
    """
    with pytest.raises(NotImplementedError, match="ipc is not supported"):
        TorchEvent(device="cpu").ipc_handle()
    with pytest.raises(NotImplementedError, match="ipc is not supported"):
        TorchEvent.from_ipc_handle("cpu", b"handle")
    if accelerator.current_accelerator() is None:
        return
    event = msa.cuda.Event(external=True)
    assert event.event_id == 0
    assert event.cuda_event == 0 and event.npu_event == 0
    assert event._as_parameter_ == 0  # pylint: disable=protected-access
    with pytest.raises(NotImplementedError, match="recorded_time"):
        event.recorded_time()
    with pytest.raises(NotImplementedError, match="NPU event IPC"):
        event.ipc_handle()
    with pytest.raises(NotImplementedError, match="NPU event IPC"):
        msa.cuda.Event.from_ipc_handle("npu", b"handle")
    with pytest.raises(NotImplementedError, match="NPU event IPC"):
        msa.cuda.Event.from_ipc_handle("npu", handle=b"handle")
    with pytest.raises(TypeError, match="missing required argument"):
        msa.cuda.Event.from_ipc_handle("npu")


def test_npu_event_device_and_cpu_stream_mismatch():
    """
    Feature: NPU Event constructor and stream/device validation on CPU context.
    Description: Construct CUDA/NPU events and attempt recording on a CPU stream.
    Expectation: .device is None until recorded and mismatched streams are rejected clearly.
    """
    if accelerator.current_accelerator() is None:
        pytest.skip("MindSpore package has no Ascend accelerator support")
    event = msa.cuda.Event(enable_timing=True)
    assert event.device is None
    assert repr(event) == "<msadapter.cuda.Event uninitialized>"
    assert event.wait() is None
    assert event.query() is True
    assert event.synchronize() is None
    with pytest.raises(RuntimeError, match="expected stream to be a torch.Stream or torch.cuda.Stream object"):
        event.record(stream=1)
    with pytest.raises(RuntimeError, match="expected stream to be a torch.Stream or torch.cuda.Stream object"):
        event.wait(stream=1)
    with msa.device("cpu"):
        cpu_stream = mindspore.runtime.Stream()
    with pytest.raises(RuntimeError, match="Event device type NPU does not match recording stream's device type CPU."):
        event.record(cpu_stream)
    with pytest.raises(RuntimeError, match="Event device type NPU does not match"):
        TorchEvent(device="npu").record(cpu_stream)


def test_npu_event_record_wait_query_and_elapsed_time():
    """
    Feature: End-to-end NPU event recording and timing.
    Description: Record two timing events on Ascend streams, wait, query and measure elapsed time.
    Expectation: Real MindSpore runtime event operations succeed and report a non-negative float.
    """
    if accelerator.current_accelerator(check_available=True) is None:
        pytest.skip("No Ascend device is available for runtime event execution")
    with msa.device("Ascend:0"):
        stream = mindspore.runtime.Stream()
        stream2 = mindspore.runtime.Stream()
        start = msa.Event(device="npu", enable_timing=True)
        end = msa.Event(device="npu", enable_timing=True)
        start.record(stream)
        assert start.device.type == "npu"
        assert start.device.index == stream.device_id
        assert start.event_id != 0
        stream2.wait_event(start)
        end.record(stream)
        stream.wait_event(end)
        end.synchronize()
        assert start.query() is True
        assert end.query() is True
        assert end.event_id != 0 and end.event_id not in (0, start.event_id)
        elapsed = start.elapsed_time(end)
        assert isinstance(elapsed, float)
        assert elapsed >= 0.0

        cuda_event = msa.cuda.Event(enable_timing=True)
        cuda_event.record(stream)
        assert cuda_event.event_id != 0
        assert cuda_event.cuda_event == cuda_event.event_id
        assert cuda_event.npu_event == cuda_event.event_id
        stream.wait_event(cuda_event)
        cuda_event.synchronize()
        assert cuda_event.query() is True
        with pytest.raises(RuntimeError, match="expected other to be a torch.Event object"):
            start.elapsed_time(cuda_event)
        with pytest.raises(RuntimeError, match="expected other to be a torch.cuda.Event object"):
            cuda_event.elapsed_time(start)
        if mindspore.device_context.ascend.device_count() > 1:
            with msa.device("Ascend:1"):
                other_stream = mindspore.runtime.Stream()
                with pytest.raises(RuntimeError, match="does not match recording stream's device"):
                    cuda_event.record(other_stream)
