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
"""Check the pickle metadata and ZIP checkpoints exchanged with native PyTorch."""

import copy
import io
import os
import pickle
import pickletools
import subprocess
import sys
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


def _checkpoint_pickle(stream):
    """Read the pickle record independently of the MSAdapter unpickler."""
    with zipfile.ZipFile(stream) as archive:
        return archive.read("archive/data.pkl")


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("shape, numel", [((), 1), ((2, 0, 3), 0), ((2, 3), 6)])
def test_size_round_trip(shape, numel):
    """
    Feature: Shape metadata shared by pickle and checkpoint files.
    Description: Copy a Size and restore it through both ordinary pickle and the ZIP reader.
    Expectation: Scalar, empty and regular shapes retain their Size type and element count.
    """
    size = msa.Size(shape)
    metadata = pickle.dumps(size, protocol=2)
    assert b"ctorch\nSize\n" in metadata
    stream = io.BytesIO()
    msa.save({"size": size}, stream)
    stream.seek(0)
    for restored in (copy.deepcopy(size), pickle.loads(metadata), msa.load(stream)["size"]):
        assert isinstance(restored, msa.Size)
        assert tuple(restored) == shape
        assert restored.numel() == numel


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("dtype, storage", [
    (msa.float16, "HalfStorage"),
    (msa.float32, "FloatStorage"),
    (msa.bfloat16, "BFloat16Storage"),
    (msa.int64, "LongStorage"),
    (msa.int32, "IntStorage"),
    (msa.uint8, "ByteStorage"),
    (msa.bool, "BoolStorage"),
])
def test_tensor_pickle_globals(dtype, storage):
    """
    Feature: Native tensor reconstruction and storage symbols.
    Description: Inspect the default protocol-2 pickle without using either framework's loader.
    Expectation: A plain tensor references the native v2 function, storage class and hook dictionary only.
    """
    stream = io.BytesIO()
    msa.save(msa.tensor([0, 1], dtype=dtype, device="cpu"), stream)
    data = _checkpoint_pickle(stream)
    assert data.startswith(b"\x80\x02")
    references = {arg for op, arg, _ in pickletools.genops(data) if op.name == "GLOBAL"}
    assert references == {"torch._utils _rebuild_tensor_v2", f"torch {storage}", "collections OrderedDict"}


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("module, protocol", [
    pytest.param(pickle, 3, id="other-protocol"),
    pytest.param(SimpleNamespace(Pickler=pickle.Pickler), 2, id="custom-pickle-module"),
])
def test_non_default_pickle_settings(module, protocol):
    """
    Feature: Compatibility with existing serialization options.
    Description: Change just the protocol or just the pickle module.
    Expectation: Both the original tensor reducer and the string storage tag remain in use.
    """
    stream = io.BytesIO()
    value = msa.tensor([-1, 257], dtype=msa.int32, device="cpu")
    msa.save(value, stream, pickle_module=module, pickle_protocol=protocol)
    records = [(op.name, arg) for op, arg, _ in pickletools.genops(_checkpoint_pickle(stream))]
    assert ("GLOBAL", "msadapter._tensor _rebuild_from_type_v2") in records
    assert ("BINUNICODE", "IntStorage") in records
    stream.seek(0)
    restored = msa.load(stream)
    assert restored.dtype == msa.int32
    np.testing.assert_array_equal(restored.asnumpy(), [-1, 257])


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("view_kind, expected", [
    ("transpose", [[0.0, 3.0], [1.0, 4.0], [2.0, 5.0]]),
    ("slice", [[1.0, 2.0], [4.0, 5.0]]),
    ("as_strided", [[0.0, 2.0, 4.0], [1.0, 3.0, 5.0]]),
])
def test_save_non_contiguous_tensor(view_kind, expected):
    """
    Feature: Native tensor reconstruction for views.
    Description: Save transpose, slice and as_strided views through the default checkpoint writer.
    Expectation: Non-contiguous tensors are copied by the existing reducer and keep their values.
    """
    base = msa.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], dtype=msa.float32, device="cpu")
    if view_kind == "transpose":
        view = base.transpose(0, 1)
    elif view_kind == "slice":
        view = base[:, 1:3]
    else:
        view = msa.as_strided(base, (2, 3), (1, 2))
    assert not view.is_contiguous()
    stream = io.BytesIO()
    msa.save(view, stream)
    assert b"msadapter" not in _checkpoint_pickle(stream)
    stream.seek(0)
    restored = msa.load(stream)
    assert restored.shape == view.shape
    np.testing.assert_array_equal(restored.asnumpy(), expected)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_storage_symbols_are_scoped_to_save():
    """
    Feature: Serialization-only storage symbols.
    Description: Check the torch namespace before and after writing a checkpoint.
    Expectation: Storage symbols are exposed only while the pickle stream is written.
    """
    torch_module = sys.modules.get("torch")
    for storage_name in ("FloatStorage", "ByteStorage"):
        assert not hasattr(msa, storage_name)
        assert torch_module is None or not hasattr(torch_module, storage_name)
    stream = io.BytesIO()
    msa.save(msa.tensor([0, 1], dtype=msa.float32, device="cpu"), stream)
    for storage_name in ("FloatStorage", "ByteStorage"):
        assert not hasattr(msa, storage_name)
        assert torch_module is None or not hasattr(torch_module, storage_name)


_NATIVE_ROUND_TRIP = """
import pickle
import sys
from pathlib import Path

import torch

assert "msadapter" not in sys.modules, torch
size = pickle.loads(Path("msa.metadata").read_bytes())["size"]
assert isinstance(size, torch.Size) and size == (2, 3)
for weights_only in (True, False):
    state = torch.load("msa.pt", map_location="cpu", weights_only=weights_only)
    assert isinstance(state["size"], torch.Size) and state["size"] == size
    weight = state["weight"]
    assert weight.requires_grad and weight.dtype == torch.float32
    assert torch.equal(weight, torch.arange(6, dtype=torch.float32).reshape(2, 3))
    assert state["rng"].dtype == torch.uint8 and state["rng"].tolist() == [0, 127, 255]
    assert state["step"].dtype == torch.int64 and state["step"].shape == () and state["step"].item() == 7

state["step"] += 1
torch.save(state, "native.pt")
Path("native.metadata").write_bytes(pickle.dumps({"size": weight.size()}))
assert "msadapter" not in sys.modules and "mindspore" not in sys.modules
"""


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_native_pytorch_checkpoint_round_trip(tmp_path):
    """
    Feature: Bidirectional checkpoint exchange with an unmodified PyTorch installation.
    Description: Read MSAdapter files in both native load modes, advance the step and save them back.
    Expectation: Native PyTorch needs no adapter imports and MSAdapter restores the native files with mmap.
    """
    weight = msa.tensor([[0., 1., 2.], [3., 4., 5.]], dtype=msa.float32, device="cpu", requires_grad=True)
    state = {
        "weight": weight,
        "size": weight.size(),
        "rng": msa.tensor([0, 127, 255], dtype=msa.uint8, device="cpu"),
        "step": msa.tensor(7, dtype=msa.int64, device="cpu"),
    }
    (tmp_path / "msa.metadata").write_bytes(pickle.dumps({"size": weight.size()}))
    msa.save(state, tmp_path / "msa.pt")

    # Isolated mode excludes the parent's PYTHONPATH and its torch compatibility package.
    result = subprocess.run(
        [sys.executable, "-I", "-c", _NATIVE_ROUND_TRIP], cwd=tmp_path,
        env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
        capture_output=True, text=True, check=False, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    metadata = pickle.loads((tmp_path / "native.metadata").read_bytes())
    restored = msa.load(tmp_path / "native.pt", mmap=True)
    for size in (metadata["size"], restored["size"]):
        assert isinstance(size, msa.Size) and tuple(size) == (2, 3)
    for key in ("weight", "rng"):
        assert restored[key].dtype == state[key].dtype
        np.testing.assert_array_equal(restored[key].asnumpy(), state[key].asnumpy())
    assert restored["weight"].requires_grad
    assert restored["step"].dtype == msa.int64 and restored["step"].shape == ()
    assert restored["step"].asnumpy().item() == 8
