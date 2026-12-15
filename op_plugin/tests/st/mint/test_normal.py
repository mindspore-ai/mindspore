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
""" normal op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, Tensor
from tests.utils.mark_utils import arg_mark
from tests.utils.test_utils import run_with_cell

@run_with_cell
def normal_func(mean, std, size=None, generator=None):
    """Helper function to handle different overloads of mint.normal."""
    if size is not None:
        return mint.normal(mean, std, size, generator=generator)
    return mint.normal(mean, std, generator=generator)

@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_normal_standard(mode):
    """
    Feature: standard forward features for various overloads.
    Description: test function normal with different input types.
    Expectation: expect correct shape and dtype.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3)
    mean_np = np.zeros(shape, dtype=np.float32)
    std_np = np.ones(shape, dtype=np.float32)

    # Case 1: Tensor, Tensor
    mean_t = Tensor(mean_np)
    std_t = Tensor(std_np)
    output = normal_func(mean_t, std_t)
    assert output.shape == shape
    assert output.dtype == ms.float32

    # Case 2: Float, Tensor
    mean_f = 0.0
    output = normal_func(mean_f, std_t)
    assert output.shape == shape
    assert output.dtype == ms.float32

    # Case 3: Tensor, Float
    std_f = 1.0
    output = normal_func(mean_t, std_f)
    assert output.shape == shape
    assert output.dtype == ms.float32

    # Case 4: Float, Float, Size
    output = normal_func(mean_f, std_f, size=shape)
    assert output.shape == shape
    assert output.dtype == ms.float32

    # Test with Generator passed
    gen = ms.Generator()
    output = normal_func(mean_f, std_f, size=shape, generator=gen)
    assert output.shape == shape


@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_normal_randomness(mode):
    """
    Feature: Randomness
    Description: test randomness of function normal (using float-float-size overload as representative).
    Expectation: expect correct random behavior (seed, state control).
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Use float-float-size overload for simplicity in randomness testing
    mean = 0.0
    std = 1.0
    size = (2, 3)

    # 1. Default generator
    # 1.1 Consistency check without seed (should be different)
    output1 = normal_func(mean, std, size=size)
    output2 = normal_func(mean, std, size=size)
    assert (output1 != output2).any(), "Same outputs from consecutive calls without seed"

    # 1.2 manual_seed check
    ms.manual_seed(123456)
    output3 = normal_func(mean, std, size=size)
    ms.manual_seed(123456)
    # Get state before second call
    state = ms.get_rng_state()
    output4 = normal_func(mean, std, size=size)
    assert (output3 == output4).all(), "Different outputs from consecutive calls with same seed of default generator"

    # 1.3 set_rng_state check
    ms.set_rng_state(state)
    output5 = normal_func(mean, std, size=size)
    assert (output4 == output5).all(), "Different outputs from consecutive calls with same state of default generator"

    # 2. Generator as input
    gen = ms.Generator()

    # 2.1 Consistency check without seed
    output1 = normal_func(mean, std, size=size, generator=gen)
    output2 = normal_func(mean, std, size=size, generator=gen)
    assert (output1 != output2).any(), "Same outputs from consecutive calls with generator"

    # 2.2 manual_seed check
    gen.manual_seed(123456)
    output3 = normal_func(mean, std, size=size, generator=gen)
    gen.manual_seed(123456)
    state = gen.get_state()
    output4 = normal_func(mean, std, size=size, generator=gen)
    assert (output3 == output4).all(), "Different outputs from consecutive calls with same seed of custom generator"

    # 2.3 set_state check
    gen.set_state(state)
    output5 = normal_func(mean, std, size=size, generator=gen)
    assert (output4 == output5).all(), "Different outputs from consecutive calls with same state of custom generator"
