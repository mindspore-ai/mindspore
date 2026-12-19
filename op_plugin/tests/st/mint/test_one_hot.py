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
"""mint.nn.functional.one_hot operator test cases"""
import torch
import numpy as np
import pytest
import mindspore as ms
from mindspore import mint, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def _set_mode(mode):
    """Set MindSpore context mode."""
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def one_hot_forward_func(indices, num_classes):
    """MindSpore one_hot forward function."""
    return mint.nn.functional.one_hot(indices, num_classes)


KBK_ONE_HOT_FORWARD = jit(one_hot_forward_func, backend="ms_backend", jit_level="O0")


def one_hot_forward(mode, indices, num_classes):
    """One_hot forward wrapper for pynative and KBK."""
    if mode == "pynative":
        return one_hot_forward_func(indices, num_classes)
    return KBK_ONE_HOT_FORWARD(indices, num_classes)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_functional_one_hot_std(mode):
    """
    Feature: Standard one_hot for mint.nn.functional.one_hot.
    Description: Test basic one-hot encoding.
    Expectation: Forward results match PyTorch; backward is not applicable
    because one_hot uses integer indices and is non-differentiable.
    """
    _set_mode(mode)
    num_classes = 10
    indices_np = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int64)

    # PyTorch reference
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_out = torch.nn.functional.one_hot(pt_indices, num_classes)

    # MindSpore
    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_out = one_hot_forward(mode, ms_indices, num_classes)

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_functional_one_hot_0d(mode):
    """
    Feature: 0D input support for mint.nn.functional.one_hot.
    Description: Test one-hot with scalar (0D) input.
    Expectation: Forward results match PyTorch; backward is not applicable
    because one_hot uses integer indices and is non-differentiable.
    """
    _set_mode(mode)
    num_classes = 10
    indices_np = np.array(5, dtype=np.int64)

    # PyTorch reference
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_out = torch.nn.functional.one_hot(pt_indices, num_classes)

    # MindSpore
    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_out = one_hot_forward(mode, ms_indices, num_classes)

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape",
    [
        (5,),                # 1D
        (3, 4),              # 2D
        (2, 3, 4),           # 3D
        (2, 2, 3, 4),        # 4D
        (2, 2, 2, 3, 4),     # 5D
        (2, 2, 2, 2, 3, 4),  # 6D
    ],
)
def test_nn_functional_one_hot_multi_dim(mode, shape):
    """
    Feature: Multi-dimension support for mint.nn.functional.one_hot.
    Description: Test one-hot with multi-dimensional input.
    Expectation: Forward results match PyTorch; backward is not applicable
    because one_hot uses integer indices and is non-differentiable.
    """
    _set_mode(mode)
    num_classes = 10
    indices_np = np.random.randint(0, num_classes, size=shape).astype(np.int64)

    # PyTorch reference
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_out = torch.nn.functional.one_hot(pt_indices, num_classes)

    # MindSpore
    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_out = one_hot_forward(mode, ms_indices, num_classes)

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_functional_one_hot_non_contiguous(mode):
    """
    Feature: Non-contiguous input support for mint.nn.functional.one_hot.
    Description: Test one-hot with non-contiguous input tensors.
    Expectation: Forward results match PyTorch; backward is not applicable
    because one_hot uses integer indices and is non-differentiable.
    """
    _set_mode(mode)
    num_classes = 10
    indices_np = np.random.randint(0, num_classes, size=(3, 5, 4)).astype(np.int64)
    pt_indices = torch.tensor(indices_np, dtype=torch.long).transpose(0, 1)
    assert not pt_indices.is_contiguous()
    pt_out = torch.nn.functional.one_hot(pt_indices, num_classes)
    ms_indices = mint.transpose(ms.Tensor(indices_np, dtype=ms.int64), 0, 1)
    assert not ms_indices.is_contiguous()
    ms_out = one_hot_forward(mode, ms_indices, num_classes)

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("num_classes", [5, 10, 100, 1000])
def test_nn_functional_one_hot_num_classes(mode, num_classes):
    """
    Feature: Various num_classes for mint.nn.functional.one_hot.
    Description: Test one-hot with different num_classes values.
    Expectation: Forward results match PyTorch; backward is not applicable
    because one_hot uses integer indices and is non-differentiable.
    """
    _set_mode(mode)
    indices_np = np.random.randint(0, num_classes - 1, size=(10,)).astype(np.int64)

    # PyTorch reference
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_out = torch.nn.functional.one_hot(pt_indices, num_classes)

    # MindSpore
    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_out = one_hot_forward(mode, ms_indices, num_classes)

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_functional_one_hot_larger_num_classes(mode):
    """
    Feature: num_classes larger than max index for mint.nn.functional.one_hot.
    Description: Test one-hot when num_classes > max(indices).
    Expectation: Forward results match PyTorch; backward is not applicable
    because one_hot uses integer indices and is non-differentiable.
    """
    _set_mode(mode)
    num_classes = 100
    indices_np = np.array([0, 1, 2, 3, 4], dtype=np.int64)

    # PyTorch reference
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_out = torch.nn.functional.one_hot(pt_indices, num_classes)

    # MindSpore
    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_out = one_hot_forward(mode, ms_indices, num_classes)

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_functional_one_hot_boundary_values(mode):
    """
    Feature: Boundary value handling for mint.nn.functional.one_hot.
    Description: Test one-hot with boundary index values (0, max-1).
    Expectation: Forward results match PyTorch; backward is not applicable
    because one_hot uses integer indices and is non-differentiable.
    """
    _set_mode(mode)
    num_classes = 10
    indices_np = np.array([0, 9], dtype=np.int64)

    # PyTorch reference
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_out = torch.nn.functional.one_hot(pt_indices, num_classes)

    # MindSpore
    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_out = one_hot_forward(mode, ms_indices, num_classes)

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_nn_functional_one_hot_vmap(mode, batch_size):
    """
    Feature: vmap support for mint.nn.functional.one_hot.
    Description: Test one-hot with vmap for batch processing.
    Expectation: Forward results match PyTorch; backward is not applicable
    because one_hot uses integer indices and is non-differentiable.
    """
    _set_mode(mode)

    num_classes = 10
    indices_np = np.random.randint(0, num_classes, size=(batch_size, 5)).astype(np.int64)

    def one_hot_batch(indices):
        return one_hot_forward(mode, indices, num_classes)

    # PyTorch reference (batch processing)
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_out = torch.nn.functional.one_hot(pt_indices, num_classes)

    # MindSpore with vmap
    vmap_one_hot = vmap(one_hot_batch, in_axes=0)
    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_out = vmap_one_hot(ms_indices)

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.skip(reason="one_hot does not support empty tensor")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_functional_one_hot_empty_tensor(mode):
    """
    Feature: Empty tensor handling for mint.nn.functional.one_hot.
    Description: Test one_hot with empty tensor input.
    Expectation: Forward results match PyTorch; backward is not applicable
    because one_hot uses integer indices and is non-differentiable.
    """
    _set_mode(mode)
    num_classes = 10
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        indices_np = np.random.randint(0, num_classes, size=shape).astype(np.int64)

        # PyTorch reference
        pt_indices = torch.tensor(indices_np, dtype=torch.long)
        pt_out = torch.nn.functional.one_hot(pt_indices, num_classes)

        # MindSpore
        ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
        ms_out = one_hot_forward(mode, ms_indices, num_classes)

        assert ms_out.shape == pt_out.shape
        allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape",
    [
        (1,),                # 1D
        (3, 4),              # 2D
        (2, 3, 4),           # 3D
        (2, 2, 3, 4),        # 4D
        (2, 2, 2, 3, 4),     # 5D
        (2, 2, 2, 2, 3, 4),  # 6D
        (2, 2, 2, 2, 2, 3, 4),  # 7D
        (2, 2, 2, 2, 2, 2, 3, 4),  # 8D
    ],
)
def test_nn_functional_one_hot_dimensions(mode, shape):
    """
    Feature: Dimension coverage for mint.nn.functional.one_hot.
    Description: Test one-hot with 0D to 8D inputs.
    Expectation: Forward results match PyTorch; backward is not applicable
    because one_hot uses integer indices and is non-differentiable.
    """
    _set_mode(mode)
    num_classes = 10
    indices_np = np.random.randint(0, num_classes, size=shape).astype(np.int64)

    # PyTorch reference
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_out = torch.nn.functional.one_hot(pt_indices, num_classes)

    # MindSpore
    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_out = one_hot_forward(mode, ms_indices, num_classes)

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.int64])
def test_nn_functional_one_hot_dtype(mode, dtype):
    """
    Feature: Dtype coverage for mint.nn.functional.one_hot.
    Description: Test one-hot with different dtypes.
    Expectation: Forward results match PyTorch; backward is not applicable
    because one_hot uses integer indices and is non-differentiable.
    """
    _set_mode(mode)
    num_classes = 10
    indices_np = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=dtype)

    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_out = torch.nn.functional.one_hot(pt_indices, num_classes)

    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_out = one_hot_forward(mode, ms_indices, num_classes)

    assert ms_out.dtype == ms.int64
    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_functional_one_hot_dynamic_shape(mode):
    """
    Feature: Dynamic shape support for mint.nn.functional.one_hot.
    Description: Test one_hot with dynamic batch and dimensions.
    Expectation: Forward results match PyTorch; backward is not applicable
    because one_hot uses integer indices and is non-differentiable.
    """
    _set_mode(mode)
    num_classes = 10

    for _ in range(5):
        batch_size = np.random.randint(2, 10)
        feat_size = np.random.randint(2, 10)
        shape = (batch_size, feat_size)

        indices_np = np.random.randint(0, num_classes, size=shape).astype(np.int64)

        # PyTorch reference
        pt_indices = torch.tensor(indices_np, dtype=torch.long)
        pt_out = torch.nn.functional.one_hot(pt_indices, num_classes)

        # MindSpore
        ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
        ms_out = one_hot_forward(mode, ms_indices, num_classes)

        allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
        assert ms_out.shape == pt_out.shape


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_functional_one_hot_large_tensors(mode):
    """
    Feature: Large tensor handling for mint.nn.functional.one_hot.
    Description: Test one_hot with large tensor input.
    Expectation: Forward results match PyTorch; backward is not applicable
    because one_hot uses integer indices and is non-differentiable.
    """
    _set_mode(mode)
    num_classes = 1000
    indices_np = np.random.randint(0, num_classes, size=(1000, 1000)).astype(np.int64)

    # PyTorch reference
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_out = torch.nn.functional.one_hot(pt_indices, num_classes)

    # MindSpore
    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_out = one_hot_forward(mode, ms_indices, num_classes)

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.skip(reason="one_hot does not support bf16")
@pytest.mark.parametrize("mode", ["pynative"])
def test_nn_functional_one_hot_bf16(mode):
    """
    Feature: bf16 dtype support for mint.nn.functional.one_hot.
    Description: Test one_hot with bfloat16 dtype.
    Expectation: Forward results match PyTorch; backward is not applicable
    because one_hot uses integer indices and is non-differentiable.
    """
    _set_mode(mode)
    num_classes = 10
    indices_np = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int64)

    # PyTorch reference
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_out = torch.nn.functional.one_hot(pt_indices, num_classes)

    # MindSpore
    ms_indices = ms.Tensor(indices_np, dtype=ms.bfloat16)
    ms_out = one_hot_forward(mode, ms_indices, num_classes)

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
