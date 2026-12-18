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
""" randint op test case """
import pytest
import mindspore as ms
from mindspore import mint
from tests.utils.mark_utils import arg_mark
from tests.utils.test_utils import run_with_cell
import torch

def compare_with_pytorch_shape(low, high, size, dtype=None):
    """Compare output shape with PyTorch."""
    ms_output = mint.randint(low, high, size, dtype=dtype)
    torch_output = torch.randint(low, high, size, dtype=torch.int64
                                 if dtype is None else getattr(torch, str(dtype).rsplit('.', maxsplit=1)[-1].lower()))
    assert ms_output.shape == torch_output.shape
    return True

@run_with_cell
def randint_func(low, high, size, generator=None, dtype=None):
    """Helper function."""
    return mint.randint(low, high, size, generator=generator, dtype=dtype)

@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_randint(mode):
    """
    Feature: standard forward, backward features.
    Description: test function randint.
    Expectation: expect correct result.
    """
    low = 0
    high = 10
    size = (2, 3)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # input with default value
    output = randint_func(low, high, size)
    assert output.dtype == ms.int64, "Unexpected output dtype"
    assert output.shape == size, "Unexpected output shape"
    assert (output >= low).all(), "Values less than low"
    assert (output < high).all(), "Values greater than or equal to high"

    # Compare shape with PyTorch
    compare_with_pytorch_shape(low, high, size)

    gen = ms.Generator()
    dtype = ms.int32
    output = randint_func(low, high, size, dtype=dtype, generator=gen)
    assert output.dtype == dtype, "Unexpected output dtype"
    assert output.shape == size, "Unexpected output shape"
    assert (output >= low).all(), "Values less than low"
    assert (output < high).all(), "Values greater than or equal to high"

    # Compare shape with PyTorch
    compare_with_pytorch_shape(low, high, size, dtype=dtype)

@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_randint_randomness(mode):
    """
    Feature: Randomness
    Description: test randomness of function randint.
    Expectation: expect correct result.
    """
    low = 0
    high = 100
    size = (4, 4) # Larger shape to minimize chance of random collision

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # default generator
    output1 = randint_func(low, high, size)
    output2 = randint_func(low, high, size)
    assert (output1 != output2).any(), "Same outputs from consecutive calls"

    ms.manual_seed(123456)
    output3 = randint_func(low, high, size)
    ms.manual_seed(123456)
    state = ms.get_rng_state()
    output4 = randint_func(low, high, size)
    assert (output3 == output4).all(), "Different outputs from consecutive calls with same seed of default generator"

    ms.set_rng_state(state)
    output5 = randint_func(low, high, size)
    assert (output4 == output5).all(), "Different outputs from consecutive calls with same state of default generator"

    # generator as input
    gen = ms.Generator()
    output1 = randint_func(low, high, size, generator=gen)
    output2 = randint_func(low, high, size, generator=gen)
    assert (output1 != output2).any(), "Same outputs from consecutive calls"

    gen.manual_seed(123456)
    output3 = randint_func(low, high, size, generator=gen)
    gen.manual_seed(123456)
    state = gen.get_state()
    output4 = randint_func(low, high, size, generator=gen)
    assert (output3 == output4).all(), "Different outputs from consecutive calls with same seed of default generator"

    gen.set_state(state)
    output5 = randint_func(low, high, size, generator=gen)
    assert (output4 == output5).all(), "Different outputs from consecutive calls with same state of default generator"


@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_randint_shape_consistency_with_pytorch(mode):
    """
    Feature: Shape consistency
    Description: test that mint.randint produces the same shape as PyTorch's torch.randint.
    Expectation: expect same shape result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test various sizes
    test_cases = [
        (0, 10, ()),
        (0, 10, (2,)),
        (0, 10, (2, 3)),
        (0, 10, (2, 3, 4)),
        (0, 10, (1, 1, 1)),
        (5, 15, (3, 2)),
    ]

    for low, high, size in test_cases:
        # Compare shape with PyTorch
        compare_with_pytorch_shape(low, high, size)

        # Also test with different dtypes
        compare_with_pytorch_shape(low, high, size, dtype=ms.int32)
        compare_with_pytorch_shape(low, high, size, dtype=ms.int64)
