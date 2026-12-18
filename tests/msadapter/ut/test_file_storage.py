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
"""CPU file mappings and the safetensors PyTorch reader contract."""

import gc
import weakref

import numpy as np
import pytest
from ml_dtypes import bfloat16

import mindspore as ms
from mindspore import msadapter as msa
import torch


@pytest.fixture(autouse=True)
def cpu_context():
    """Run buffer operations on CPU unless a test explicitly overrides the device."""
    with ms.DeviceCtx("CPU", 0):
        yield


def test_file_mapping_lifetime_and_private_writes(tmp_path):
    """
    Feature: Private file-backed storage.
    Description: Drop the reader's storage and release its byte slice before writing a tensor view.
    Expectation: Aliases see the write, the file stays unchanged and the last tensor releases the mapping.
    """
    path = tmp_path / "weights"
    path.write_bytes(b"abcdef")
    assert torch.UntypedStorage is msa.UntypedStorage
    assert torch.asarray is msa.asarray
    storage = torch.UntypedStorage.from_file(path, shared=False, nbytes=5)
    assert storage.untyped() is storage
    assert bytes(storage[:]) == b"abcde"
    data = storage[1:5]
    owner = weakref.ref(data.obj)
    tensor = torch.asarray(data, dtype=torch.uint8, device="cpu", copy=False).reshape(2, 2)
    alias = torch.asarray(storage[2:4], dtype=torch.uint8)
    data.release()
    del storage
    gc.collect()
    assert owner() is not None
    assert alias.data_ptr() == tensor.data_ptr() + 1
    tensor.fill_(42)
    assert alias.asnumpy().tolist() == [42, 42]
    assert path.read_bytes() == b"abcdef"
    del tensor, alias
    gc.collect()
    assert owner() is None


def test_file_mapping_arguments(tmp_path):
    """
    Feature: File mapping validation.
    Description: Request empty, oversized, invalid and shared mappings.
    Expectation: Zero bytes never map the entire file and unsupported requests fail explicitly.
    """
    path = tmp_path / "weights"
    from_file = msa.UntypedStorage.from_file
    with pytest.raises(FileNotFoundError):
        from_file(path, nbytes=1)
    for content in (b"", b"abc"):
        path.write_bytes(content)
        assert from_file(path, nbytes=0)[:].nbytes == 0
        with pytest.raises(ValueError, match="file of size"):
            from_file(path, nbytes=len(content) + 1)
    with pytest.raises(ValueError, match="non-negative"):
        from_file(path, nbytes=-1)
    with pytest.raises(TypeError, match="integer"):
        from_file(path, nbytes=1.5)
    with pytest.raises(TypeError, match="bool"):
        from_file(path, shared=0)
    with pytest.raises(NotImplementedError, match="shared=False"):
        from_file(path, shared=True, nbytes=1)


def test_asarray_byte_buffers():
    """
    Feature: Byte buffer conversion.
    Description: Request writable, read-only, empty and unsupported buffer conversions.
    Expectation: Copy semantics are explicit and unsupported options cannot silently change the result.
    """
    source = bytearray(b"abc")
    copied = msa.asarray(source, dtype=msa.uint8, device=msa.device("cpu"), copy=True)
    source[0] = 0
    assert copied.asnumpy().tolist() == [97, 98, 99]
    readonly = msa.asarray(b"abc", dtype=msa.uint8)
    readonly[0] = 5
    assert readonly.asnumpy().tolist() == [5, 98, 99]
    with ms.DeviceCtx("meta", 0):
        empty = msa.asarray(b"", dtype=msa.uint8, device="cpu")
        assert msa.asarray(b"abc", dtype=msa.uint8, device="cpu").device.type == "cpu"
    assert empty.shape == (0,) and empty.dtype == ms.uint8 and empty.device.type == "cpu"
    with pytest.raises(ValueError, match="read-only"):
        msa.asarray(b"abc", dtype=msa.uint8, copy=False)
    with pytest.raises(ValueError, match="contiguous"):
        msa.asarray(memoryview(source)[::2], dtype=msa.uint8)
    with pytest.raises(TypeError, match="expects"):
        msa.asarray([1], dtype=msa.uint8)
    with pytest.raises(TypeError, match="copy"):
        msa.asarray(source, dtype=msa.uint8, copy=1)
    with pytest.raises(ValueError, match="requires_grad"):
        msa.asarray(source, dtype=msa.uint8, requires_grad=True)
    with pytest.raises(NotImplementedError, match="uint8"):
        msa.asarray(source, dtype=msa.float16)
    with pytest.raises(NotImplementedError, match="CPU"):
        msa.asarray(source, dtype=msa.uint8, device="npu")


def test_cpu_buffer_views_ignore_default_device():
    """
    Feature: Checkpoint placement under a non-CPU device context.
    Description: Reinterpret, reshape and slice a CPU buffer while another device is active.
    Expectation: Only the requested CPU storage is used and the outer device is unchanged.
    """
    source = np.arange(12, dtype=np.float32).reshape(3, 4)
    with ms.DeviceCtx("meta", 0):
        raw = msa.asarray(memoryview(source).cast("B"), dtype=msa.uint8)
        full = raw.view(dtype=msa.float32).reshape([3, 4])
        part = full[1:, 1:3]
        assert full.device.type == part.device.type == "cpu"
        assert full.data_ptr() == source.ctypes.data
        assert ms.get_current_device() == ("meta", 0)
    np.testing.assert_array_equal(part.asnumpy(), source[1:, 1:3])


def test_safetensors_cpu_reader(tmp_path):
    """
    Feature: Default safetensors CPU mmap reader through the torch proxy.
    Description: Read full tensors, a multidimensional slice, a scalar and an empty tensor.
    Expectation: Shapes, dtypes and values survive reader close, and writes leave the checkpoint intact.
    """
    safetensors = pytest.importorskip("safetensors", minversion="0.8.0")
    from safetensors.numpy import save_file

    path = tmp_path / "model.safetensors"
    data = {"weight": np.arange(12, dtype=np.float32).reshape(3, 4),
            "bias": np.arange(6, dtype=bfloat16).reshape(2, 3),
            "step": np.array(7, dtype=np.int64), "empty": np.empty((2, 0, 3), dtype=np.float16)}
    save_file(data, path)
    original = path.read_bytes()
    with safetensors.safe_open(path, framework="pt", device="cpu") as reader:
        weight = reader.get_slice("weight")[1:, 1:3]
        step = reader.get_tensor("step")
        tensors = reader.get_tensors()
    del reader
    gc.collect()
    assert step.shape == () and step.item() == 7
    np.testing.assert_array_equal(weight.asnumpy(), data["weight"][1:, 1:3])
    for key, dtype in (("weight", ms.float32), ("bias", ms.bfloat16), ("step", ms.int64), ("empty", ms.float16)):
        tensor = tensors[key]
        assert isinstance(tensor, ms.Tensor) and tensor.device.type == "cpu"
        assert tensor.dtype == dtype and tensor.shape == data[key].shape
        np.testing.assert_array_equal(tensor.asnumpy(), data[key])
    tensors["weight"].fill_(99)
    assert tensors["weight"][0, 0].item() == 99
    assert path.read_bytes() == original
    path = tmp_path / "invalid.safetensors"
    path.write_bytes(b"invalid")
    with pytest.raises(safetensors.SafetensorError):
        safetensors.safe_open(path, framework="pt", device="cpu")
