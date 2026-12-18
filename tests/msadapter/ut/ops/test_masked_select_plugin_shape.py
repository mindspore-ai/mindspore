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
"""CPU plugin shape regression for boolean indexing through a dispatch mode."""

import numpy as np
import pytest

from mindspore import DeviceCtx, msadapter as msa
from mindspore.msadapter import configs
from mindspore.utils.ms_dispatch import MsDispatchMode
from tests.mark_utils import arg_mark


class _ObserveMaskedSelect(MsDispatchMode):
    """Forward the operation without reading its output inside the callback."""

    def __init__(self):
        super().__init__()
        self.seen = False

    def __ms_dispatch__(self, func, args, kwargs=None):
        if func.name == "MaskedSelect":
            self.seen = True
        return func(*args, **(kwargs or {}))


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
@pytest.mark.skipif(not configs.HAS_OP_PLUGIN, reason="Requires the CPU operator plugin")
@pytest.mark.parametrize("size, positions", [(4, []), (4096, [1, 4095]), (4, [0, 1, 2, 3])])
def test_masked_select_shape_before_readback(size, positions):
    """
    Feature: CPU plugin output shapes in PyNative dispatch.
    Description: Index a CPU tensor with a boolean mask and immediately inspect the result.
    Expectation: The first length and index bounds reflect only selected elements.
    """
    indices = msa.from_numpy(np.arange(size, dtype=np.int64))
    mask = np.zeros(size, dtype=np.bool_)
    mask[positions] = True
    mask_tensor = msa.from_numpy(mask)
    with DeviceCtx("CPU"), _ObserveMaskedSelect() as mode:
        selected = indices[mask_tensor]
        assert mode.seen
        assert len(selected) == len(positions)
        assert tuple(selected.shape) == (len(positions),)
        assert selected.numel() == len(positions)
        with pytest.raises(IndexError):
            _ = selected[len(positions)]
        assert [int(index.item()) for index in selected] == positions
