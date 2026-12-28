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
"""CPU routing tests for PyTorch-compatible ``torch.nonzero``."""

# Import order intentionally installs the MSAdapter Torch proxy first.
# pylint: disable=wrong-import-order

import mindspore as ms
from mindspore import msadapter as msa
from msadapter.ops import array as msa_array
import torch


def test_nonzero_cpu_as_tuple_matches_pytorch(monkeypatch):

    """
    Feature: nonzero CPU tensor routing.
    Description: Compute nonzero indices of CPU tensors while the runtime targets Ascend.
    Expectation: Uses the CPU-safe NonZero path and matches PyTorch as_tuple/row outputs.
    """
    monkeypatch.setattr(msa_array, "HAS_OP_PLUGIN", False)
    tensor = msa.tensor([[1, 0, 2], [0, 0, 3]], dtype=msa.int64)
    rows, cols = torch.nonzero(tensor, as_tuple=True)
    assert rows.device.type == "cpu" and cols.device.type == "cpu"
    assert rows.tolist() == [0, 0, 1]
    assert cols.tolist() == [0, 2, 2]
    rows2, cols2 = msa.nonzero(tensor, as_tuple=True)
    assert rows2.tolist() == rows.tolist()
    assert cols2.tolist() == cols.tolist()
    result = torch.nonzero(tensor)
    assert result.dtype == msa.int64
    assert result.tolist() == [[0, 0], [0, 2], [1, 2]]
    bool_tensor = msa.tensor([[True, False], [False, True]], dtype=msa.bool_)
    assert [idx.tolist() for idx in torch.nonzero(bool_tensor, as_tuple=True)] == [[0, 1], [0, 1]]
    scalar = msa.tensor(1, dtype=msa.int64)
    scalar_rows = torch.nonzero(scalar, as_tuple=True)
    assert len(scalar_rows) == 1
    assert scalar_rows[0].tolist() == [0]
