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
"""Tests for meta-device tensor creation operators."""

import mindspore as ms
from mindspore import Tensor, mint, ops

from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend', 'platform_cpu'], level_mark='level1', card_mark='onecard')
def test_meta_creation_ops_device_dispatch():
    """Creation operators should route explicit meta requests through native op dispatch."""
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    real_eye = mint.eye(2, dtype=ms.int32)
    assert not real_eye.is_meta
    assert real_eye.asnumpy().tolist() == [[1, 0], [0, 1]]

    outputs = [
        ops.auto_generate.ones((2, 3), ms.float32, device='meta'),
        ops.auto_generate.zeros((2, 3), ms.int32, device='meta'),
        mint.full((2, 3), 2.0, dtype=ms.float32, device='meta'),
        mint.arange(0, 5, 2, dtype=ms.int32, device='meta'),
        mint.linspace(0, 1, 5, dtype=ms.float32, device='meta'),
        mint.eye(3, dtype=ms.float32, device='meta'),
        mint.randperm(5, device='meta'),
    ]

    expected = [
        ((2, 3), ms.float32),
        ((2, 3), ms.int32),
        ((2, 3), ms.float32),
        ((3,), ms.int32),
        ((5,), ms.float32),
        ((3, 3), ms.float32),
        ((5,), ms.int64),
    ]
    for output, (shape, dtype) in zip(outputs, expected):
        assert output.is_meta
        assert output.shape == shape
        assert output.dtype == dtype
        assert output.data_ptr() == 0


@arg_mark(plat_marks=['platform_ascend', 'platform_cpu'], level_mark='level1', card_mark='onecard')
def test_meta_like_creation_ops_device_dispatch():
    """Like-creation operators should preserve and honor meta-device placement."""
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    input_tensor = Tensor([[1, 2, 3], [4, 5, 6]], dtype=ms.int32)
    meta_input = Tensor(shape=(2, 3), dtype=ms.int32, device='meta')

    outputs = [
        mint.zeros_like(input_tensor, device='meta'),
        mint.ones_like(input_tensor, device='meta'),
        mint.full_like(input_tensor, 7.0, dtype=ms.float32, device='meta'),
        mint.zeros_like(meta_input),
        mint.ones_like(meta_input),
        mint.full_like(meta_input, 7.0),
    ]
    expected_dtypes = [ms.int32, ms.int32, ms.float32, ms.int32, ms.int32, ms.int32]
    for output, dtype in zip(outputs, expected_dtypes):
        assert output.is_meta
        assert output.shape == (2, 3)
        assert output.dtype == dtype
        assert output.data_ptr() == 0
