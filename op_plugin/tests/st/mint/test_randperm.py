# Copyright 2025 Huawei Technologies Co., Ltd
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
""" randperm op test case """
import pytest
import mindspore as ms
from mindspore import mint
from tests.utils.mark_utils import arg_mark
from tests.utils.test_utils import run_with_cell

default_dtype = ms.int64

@run_with_cell
def randperm_func(n, dtype=default_dtype, generator=None):
    """Helper function."""
    return mint.randperm(n, dtype=dtype, generator=generator)

@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_randperm(mode):
    """
    Feature: standard forward, backward features.
    Description: test function randperm.
    Expectation: expect correct result.
    """
    n = 10
    shape = (n,)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    output = randperm_func(n) # input with default value
    assert output.dtype == default_dtype, "Wrong output dtype"
    assert output.shape == shape, "Wrong output shape"

    gen = ms.Generator()
    dtype = ms.float64
    output = randperm_func(n, dtype=dtype, generator=gen)
    assert output.dtype == dtype, "Wrong output dtype"
    assert output.shape == shape, "Wrong output shape"

@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_randperm_randomness(mode):
    """
    Feature: Randomness
    Description: test randomness of function randperm.
    Expectation: expect correct result.
    """
    n = 15

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # default generator
    output1 = randperm_func(n)
    output2 = randperm_func(n)
    assert (output1 != output2).any(), "Same outputs from consecutive calls"
    ms.manual_seed(123456)
    output3 = randperm_func(n)
    ms.manual_seed(123456)
    state = ms.get_rng_state()
    output4 = randperm_func(n)
    assert (output3 == output4).all(), "Different outputs from consecutive calls with same seed of default generator"
    ms.set_rng_state(state)
    output5 = randperm_func(n)
    assert (output4 == output5).all(), "Different outputs from consecutive calls with same state of default generator"

    # generator as input
    gen = ms.Generator()
    output1 = randperm_func(n, generator=gen)
    output2 = randperm_func(n, generator=gen)
    assert (output1 != output2).any(), "Same outputs from consecutive calls"
    gen.manual_seed(123456)
    output3 = randperm_func(n, generator=gen)
    gen.manual_seed(123456)
    state = gen.get_state()
    output4 = randperm_func(n, generator=gen)
    assert (output3 == output4).all(), "Different outputs from consecutive calls with same seed of default generator"
    gen.set_state(state)
    output5 = randperm_func(n, generator=gen)
    assert (output4 == output5).all(), "Different outputs from consecutive calls with same state of default generator"
