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
"""MSAdapter tensor indexing, creation, ordering and reduction contracts."""
import pytest

from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_mask_keeps_feature_dimensions():
    """
    Feature: Leading boolean masks.
    Description: Select rows from a 3-D tensor with a 2-D mask, including an all-false mask.
    Expectation: Only masked dimensions collapse, and gradients reach the selected rows.
    """
    x = msa.tensor([[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]], requires_grad=True)
    mask = msa.tensor([[False, True], [True, False]])
    selected = x[mask]
    assert selected.tolist() == [[3., 4.], [5., 6.]]
    assert tuple(x[mask & ~mask].shape) == (0, 2)
    assert x[x > 6].tolist() == [7., 8.]
    selected.sum().backward()
    assert x.grad.tolist() == [[[0., 0.], [1., 1.]], [[1., 1.], [0., 0.]]]


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_new_tensor_leaf_and_factory_options():
    """
    Feature: Tensor.new_tensor.
    Description: Copy a differentiable input, then override dtype and device for list data.
    Expectation: The copy has independent storage and gradients. Invalid gradient options are rejected.
    """
    x = msa.tensor([1., 2.], requires_grad=True)
    y = x.new_tensor(x, requires_grad=True)
    assert y.is_leaf and y.requires_grad and y.grad_fn is None
    assert (y.dtype, y.device) == (x.dtype, x.device)
    y.sum().backward()
    assert y.grad.tolist() == [1., 1.] and x.grad is None
    with msa.no_grad():
        y.fill_(0.)
    assert x.tolist() == [1., 2.]
    ids = x.new_tensor([3, 5], dtype=msa.int32, device="cpu")
    assert ids.dtype == msa.int32 and ids.device.type == "cpu"
    assert ids.tolist() == [3, 5] and not ids.requires_grad
    with pytest.raises(RuntimeError, match="gradients"):
        x.new_tensor([1], dtype=msa.int64, requires_grad=True)
    with pytest.raises(TypeError, match="requires_grad"):
        x.new_tensor([1.], requires_grad=1)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_sort_and_cummax_named_results():
    """
    Feature: Sorting and cumulative maxima.
    Description: Use the sort function and method with positional arguments and cummax with a negative dimension.
    Expectation: Named fields refer to the unpacked tensors and use int64 indices on the input device.
    """
    x = msa.tensor([[3, 1, 4, 2]], dtype=msa.int32)
    for result, expected, positions in (
            (msa.sort(x, -1), [[1, 2, 3, 4]], [[1, 3, 0, 2]]),
            (x.sort(1, True), [[4, 3, 2, 1]], [[2, 0, 3, 1]]),
            (msa.cummax(x, -1), [[3, 3, 4, 4]], [[0, 0, 2, 2]])):
        values, indices = result
        assert result.values is values and result.indices is indices
        assert values.device == indices.device == x.device
        assert values.dtype == x.dtype and indices.dtype == msa.int64
        assert values.tolist() == expected and indices.tolist() == positions


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_extrema_and_inplace_clamp():
    """
    Feature: Optional reduction axes and clamp methods.
    Description: Reduce all or specific axes, then apply out-of-place and in-place bounds.
    Expectation: The requested dimensions and original tensor identity are preserved.
    """
    x = msa.tensor([[-3., 2.], [1., 5.]])
    assert x.amax().item() == 5. and msa.amin(x).item() == -3.
    assert msa.amin(x, keepdim=True).tolist() == [[-3.]]
    assert msa.amax(x, dim=0).tolist() == [1., 5.]
    assert x.clamp_max(3.).tolist() == [[-3., 2.], [1., 3.]]
    assert x.tolist() == [[-3., 2.], [1., 5.]]
    assert x.clamp_max_(3.) is x
    assert x.clamp_min_(0.) is x
    assert x.tolist() == [[0., 2.], [1., 3.]]
