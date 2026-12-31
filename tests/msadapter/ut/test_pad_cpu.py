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
"""CPU routing tests for PyTorch-compatible ``torch.nn.functional.pad``."""

# Import order intentionally installs the MSAdapter Torch proxy first.
# pylint: disable=wrong-import-order

import pytest

import mindspore as ms
from mindspore import msadapter as msa
from msadapter.nn import functional as msa_functional
import torch


@pytest.fixture(autouse=True)
def _cpu_device_context():
    with ms.DeviceCtx("CPU", 0):
        yield


@pytest.mark.parametrize("dtype", [msa.int64, msa.float32, msa.bool_])
@pytest.mark.parametrize("use_pyboost_flag", [False, True])
def test_pad_cpu_values_and_constant_mode(monkeypatch, dtype, use_pyboost_flag):
    """
    Feature: F.pad CPU tensor routing under pyboost-enabled config.
    Description: Pad CPU tensors while use_pyboost is forced on, including GLM MTP int labels.
    Expectation: Uses the CPU-safe ops.pad path instead of the missing ConstantPadND kernel.
    """
    monkeypatch.setattr(msa_functional, "use_pyboost", lambda: use_pyboost_flag)
    monkeypatch.setattr(msa_functional, "HAS_OP_PLUGIN", False)
    tensor = msa.tensor([[1, 2], [3, 4]], dtype=dtype)
    padded = torch.nn.functional.pad(tensor, (0, 1), value=-100)
    assert padded.device.type == "cpu"
    assert padded.dtype == dtype
    assert tuple(padded.shape) == (2, 3)
    if dtype == msa.bool_:
        assert padded.tolist() == [[True, True, True], [True, True, True]]
    else:
        assert padded.tolist() == [[1, 2, -100], [3, 4, -100]]
    bool_padded = torch.nn.functional.pad(msa.tensor([[True, False]], dtype=msa.bool_), (0, 1), value=False)
    assert bool_padded.tolist() == [[True, False, False]]
    float_padded = torch.nn.functional.pad(msa.tensor([[1.5]], dtype=msa.float32), (0, 2), value=0.5)
    assert float_padded.tolist() == [[1.5, 0.5, 0.5]]


def test_pad_cpu_reflect_mode(monkeypatch):
    """
    Feature: F.pad reflect mode on CPU tensors.
    Description: Disable pyboost and pad with reflect mode.
    Expectation: Matches PyTorch reflect padding values.
    """
    monkeypatch.setattr(msa_functional, "use_pyboost", lambda: True)
    monkeypatch.setattr(msa_functional, "HAS_OP_PLUGIN", False)
    tensor = msa.tensor([[1, 2, 3]])
    padded = torch.nn.functional.pad(tensor, (2, 1), mode="reflect")
    assert padded.device.type == "cpu"
    assert padded.tolist() == [[3, 2, 1, 2, 3, 2]]
