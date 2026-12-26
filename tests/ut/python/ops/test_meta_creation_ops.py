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

import pytest
import mindspore as ms
from mindspore import Tensor, mint, ops
from mindspore._c_expression import op_enum, typing
from mindspore.graph._parse.builtin_operations import RandpermExt
from mindspore.ops.operations.manually_defined.ops_def import infer_value_for_Arange


@pytest.mark.platform_ascend
@pytest.mark.cpu_linux
@pytest.mark.level1
@pytest.mark.onecard
def test_meta_creation_ops_device_dispatch():
    """Creation operators should route explicit meta requests through native op dispatch."""
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    real_eye = mint.eye(2, dtype=ms.int32)
    assert not real_eye.is_meta
    assert real_eye.asnumpy().tolist() == [[1, 0], [0, 1]]

    outputs = [
        ops.auto_generate.ones((2, 3), device='meta'),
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


@pytest.mark.platform_ascend
@pytest.mark.cpu_linux
@pytest.mark.level1
@pytest.mark.onecard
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


@pytest.mark.platform_ascend
@pytest.mark.cpu_linux
@pytest.mark.level1
@pytest.mark.onecard
def test_meta_arange_fractional_step_dtype_rules():
    """Integer output dtypes should validate truncated steps and infer PyTorch-compatible shapes."""
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    assert mint.arange(0, 5, 1.5, dtype=ms.int64, device='meta').shape == (5,)
    assert mint.arange(0, 5, 2.5, dtype=ms.int64, device='meta').shape == (3,)
    assert mint.arange(0, 5, 1.5, dtype=ms.int32, device='meta').shape == (4,)
    assert mint.arange(5, 0, -1.5, dtype=ms.int64, device='meta').shape == (5,)
    assert mint.arange(5, 0, -1.5, dtype=ms.int32, device='meta').shape == (4,)

    for start, end, step, dtype in (
        (0, 5, 0.5, ms.int64),
        (0, 5, 0.5, ms.int32),
        (5, 0, -0.5, ms.int64),
    ):
        with pytest.raises(ValueError, match="step"):
            _ = mint.arange(start, end, step, dtype=dtype, device='meta').shape


@pytest.mark.platform_ascend
@pytest.mark.cpu_linux
@pytest.mark.level1
@pytest.mark.onecard
def test_arange_infer_value_pytorch_alignment():
    """Value inference should match PyTorch integer arange conversion and reject graph-mode meta."""
    int64 = typing.type_to_type_id(ms.int64)
    int32 = typing.type_to_type_id(ms.int32)
    meta_device = op_enum.str_to_enum("Arange", "device", "meta")

    assert infer_value_for_Arange(0.0, 5.0, 1.5, int64).asnumpy().tolist() == [0, 1, 2, 3, 4]
    assert infer_value_for_Arange(0.0, 5.0, 2.5, int64).asnumpy().tolist() == [0, 2, 4]
    assert infer_value_for_Arange(5.0, 0.0, -1.5, int64).asnumpy().tolist() == [5, 4, 3, 2, 1]
    assert infer_value_for_Arange(0.0, 5.0, 1.5, int32).asnumpy().tolist() == [0, 1, 2, 3]
    assert infer_value_for_Arange(5.0, 0.0, -1.5, int32).asnumpy().tolist() == [5, 4, 3, 2]

    with pytest.raises(ValueError, match="step"):
        infer_value_for_Arange(0.0, 5.0, 0.5, int64)
    with pytest.raises(ValueError, match="step"):
        infer_value_for_Arange(0.0, 5.0, 0.5, int32)
    with pytest.raises(RuntimeError, match="meta"):
        infer_value_for_Arange(0, 5, 2, int32, device=meta_device)


@pytest.mark.platform_ascend
@pytest.mark.cpu_linux
@pytest.mark.level1
@pytest.mark.onecard
def test_meta_arange_graph_mode_rejected():
    """Graph mode should reject explicit meta-device Arange instead of folding real memory."""
    ms.context.set_context(mode=ms.GRAPH_MODE)
    try:
        @ms.jit
        def create_meta_arange():
            """Create a meta arange tensor inside graph mode."""
            return mint.arange(0, 5, 2, dtype=ms.int32, device='meta')

        with pytest.raises(RuntimeError, match="meta"):
            create_meta_arange()
    finally:
        ms.context.set_context(mode=ms.PYNATIVE_MODE)


@pytest.mark.platform_ascend
@pytest.mark.cpu_linux
@pytest.mark.level1
@pytest.mark.onecard
def test_randperm_vm_fallback_uses_generator_state():
    """The VM RandpermExt fallback should consume and replay the supplied generator state."""
    cpu_device = op_enum.str_to_enum("RandpermExt", "device", "cpu")
    meta_device = op_enum.str_to_enum("RandpermExt", "device", "meta")
    int64 = typing.type_to_type_id(ms.int64)
    generator = ms.Generator("CPU")
    generator.manual_seed(1234)
    state = generator.get_state()

    first = RandpermExt(16, generator=generator, dtype=int64, device=cpu_device)
    second = RandpermExt(16, generator=generator, dtype=int64, device=cpu_device)
    assert first.shape == (16,) and first.dtype == ms.int64
    assert first.asnumpy().tolist() != second.asnumpy().tolist()

    generator.set_state(state)
    replay = RandpermExt(16, generator=generator, dtype=int64, device=cpu_device)
    assert replay.asnumpy().tolist() == first.asnumpy().tolist()

    generator.set_state(state)
    meta_output = RandpermExt(16, generator=generator, dtype=int64, device=meta_device)
    assert meta_output.is_meta and meta_output.data_ptr() == 0
    after_meta = RandpermExt(16, generator=generator, dtype=int64, device=cpu_device)
    assert after_meta.asnumpy().tolist() == first.asnumpy().tolist()
