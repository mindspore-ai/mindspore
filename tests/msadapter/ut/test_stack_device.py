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
"""Exercise host tensor stacking with the Ascend dispatch preference enabled."""
from unittest.mock import patch

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa
from msadapter.ops import array
from msadapter.utils.data import default_collate
from tests.mark_utils import arg_mark


@pytest.fixture(name="host_stack")
def enable_host_stack():
    """Exercise the same branch on CPU-only workers without requiring a plugin."""
    with patch.object(array, "HAS_OP_PLUGIN", False), patch.object(array, "use_pyboost", return_value=True):
        yield


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
@pytest.mark.usefixtures("host_stack")
class TestHostStack:
    """An active accelerator must not select StackExt for CPU batches."""

    def test_collate(self):
        """
        Feature: Default collation.
        Description: Collate one CPU token sequence inside an accelerator-capable process.
        Expectation: Host placement, token values and the active context are preserved.
        """
        before = ms.get_current_device()
        tokens = msa.tensor([0, 1, 2, 3], dtype=msa.int64, device="cpu")
        batch = default_collate([{"input_ids": tokens}])["input_ids"]
        assert batch.is_cpu and batch.dtype == msa.int64
        np.testing.assert_array_equal(batch.asnumpy(), [[0, 1, 2, 3]])
        assert ms.get_current_device() == before

    @pytest.mark.parametrize("shape, axis", [((), -1), ((0,), 0), ((2, 0), -2), ((2, 3), -3), ((2, 3), 2)])
    def test_axes_and_shapes(self, shape, axis):
        """
        Feature: Stack dimension insertion.
        Description: Stack scalars and empty or nonempty tensors on boundary axes.
        Expectation: Values and dimensions match NumPy stack.
        """
        values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        tensors = tuple(msa.tensor(x, device="cpu") for x in (values, -values))
        actual = msa.stack(tensors, dim=axis)
        np.testing.assert_array_equal(actual.asnumpy(), np.stack((values, -values), axis=axis))
        assert actual.is_cpu

    def test_out_and_extremes(self):
        """
        Feature: Stack output buffers.
        Description: Use a nonempty out buffer and signed integer limits.
        Expectation: The returned buffer is the caller's tensor with exact values.
        """
        values = np.array([-(2 ** 63), 0, 2 ** 63 - 1], dtype=np.int64)
        x = msa.tensor(values, device="cpu")
        out = msa.tensor(np.zeros((3, 2), np.int64), device="cpu")
        assert msa.stack([x, x], dim=1, out=out) is out
        np.testing.assert_array_equal(out.asnumpy(), np.stack([values, values], axis=1))
        assert out.is_cpu

    def test_output_cast_and_resize(self):
        """
        Feature: Stack output dtype and shape.
        Description: Reuse empty and nonempty outputs and attempt unsafe output casts.
        Expectation: Resize with a warning only for nonempty outputs and reject unsafe casts.
        """
        x = msa.tensor([3, 4], dtype=msa.int64, device="cpu")
        empty = msa.tensor([], dtype=msa.int32, device="cpu")
        assert msa.stack([x], out=empty) is empty
        np.testing.assert_array_equal(empty.asnumpy(), [[3, 4]])
        assert empty.dtype == msa.int32
        assert empty.is_cpu
        out = msa.tensor([0], dtype=msa.int64, device="cpu")
        with pytest.warns(UserWarning, match="resized"):
            assert msa.stack([x], out=out) is out
        np.testing.assert_array_equal(out.asnumpy(), [[3, 4]])
        assert out.is_cpu
        with pytest.raises(TypeError, match="cast"):
            msa.stack([x], out=msa.tensor([[True, True]], device="cpu"))
        with pytest.raises(TypeError, match="cast"):
            msa.stack([msa.tensor([1.5, 2.5], device="cpu")], out=out)
        np.testing.assert_array_equal(out.asnumpy(), [[3, 4]])

    def test_promotion(self):
        """
        Feature: Common dtype.
        Description: Stack integer and floating inputs with small and large magnitudes.
        Expectation: Use the promoted dtype without changing either source.
        """
        x = msa.tensor([2, -1], dtype=msa.int32, device="cpu")
        y = msa.tensor([1.e-20, -1.e20], dtype=msa.float32, device="cpu")
        result = msa.stack([x, y])
        assert result.dtype == msa.float32 and x.dtype == msa.int32
        assert result.is_cpu
        np.testing.assert_array_equal(result.asnumpy(), np.array([[2, -1], [1.e-20, -1.e20]], np.float32))

    def test_gradient(self):
        """
        Feature: Differentiable stacking.
        Description: Stack the same leaf twice with distinct upstream gradients.
        Expectation: Both contributions accumulate and out is rejected under autograd.
        """
        x = msa.tensor([1., 2.], device="cpu", requires_grad=True)
        gradient = msa.tensor([[1., 2.], [3., 4.]], device="cpu")
        msa.stack([x, x]).backward(gradient)
        np.testing.assert_array_equal(x.grad.asnumpy(), [4., 6.])
        with pytest.raises(RuntimeError, match="automatic differentiation"):
            msa.stack([x], out=msa.tensor([[0., 0.]], device="cpu"))

    def test_invalid_arguments(self):
        """
        Feature: Invalid host input.
        Description: Supply empty input, mismatched shapes and invalid dimensions.
        Expectation: Fail before invoking a device kernel.
        """
        x = msa.tensor([1, 2], device="cpu")
        with pytest.raises(RuntimeError, match="non-empty"):
            msa.stack([])
        with pytest.raises(RuntimeError, match="equal size"):
            msa.stack([x, msa.tensor([0], device="cpu")])
        for axis in (-3, 2):
            with pytest.raises(IndexError, match="out of range"):
                msa.stack([x], dim=axis)
        with pytest.raises(TypeError):
            msa.stack([x], dim=0.5)

    def test_subclass(self):
        """
        Feature: Tensor protocol dispatch.
        Description: Record the existing operator choice for a subclass with a custom protocol.
        Expectation: The host path leaves protocol handling to the existing wrapper.
        """
        x = msa.tensor([1], device="cpu")
        with patch.object(array, "get_dispatch_flags", return_value=(True, False)), \
                patch.object(array, "call_ms_func") as call:
            msa.stack([x])
        call.assert_called_once_with(ms.mint.stack, [x], 0, out=None)

    def test_plugin(self):
        """
        Feature: Plugin-enabled dispatch.
        Description: Simulate the CPU plugin and record the operator selected.
        Expectation: Existing mint dispatch remains available.
        """
        x = msa.tensor([1], device="cpu")
        with patch.object(array, "HAS_OP_PLUGIN", True), patch.object(array, "call_ms_func") as call:
            msa.stack([x], dim=1)
        call.assert_called_once_with(ms.mint.stack, [x], 1, out=None)
