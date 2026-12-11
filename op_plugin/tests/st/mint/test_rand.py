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
""" rand op test case """
import pytest
import mindspore as ms
from mindspore import mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.test_utils import run_with_cell

@run_with_cell
def rand_forward_func(size, dtype=None, generator=None):
    """Helper forward function."""
    return mint.rand(size, dtype=dtype, generator=generator)

@run_with_cell
def rand_backward_func(size, dtype=None, generator=None):
    """Helper backward function."""
    return ms.grad(rand_forward_func)(size, dtype=dtype, generator=generator)

def run_forward_backward(mode, size, dtype=None, generator=None):
    """Run forward and backward with pynative or kbk(jit)."""
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    if mode == "pynative":
        out = rand_forward_func(size, dtype=dtype, generator=generator)
        grad = rand_backward_func(size, dtype=dtype, generator=generator)
    else:
        out = (jit(rand_forward_func, backend="ms_backend", jit_level="O0"))(size, dtype=dtype, generator=generator)
        grad = (jit(rand_backward_func, backend="ms_backend", jit_level="O0"))(size, dtype=dtype, generator=generator)
    return out, grad

@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("size", [
    (),
    (1,),
    (2, 3),
    (2, 3, 4),
    (2, 2, 3, 4),
    (2, 2, 2, 3, 4),
    (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4),
    (2, 1, 2, 1, 2, 2, 3, 4)
])
def test_rand_dimension_coverage(mode, size):
    """
    Feature: Dimension coverage 0D-8D.
    Description: test function rand with 0D-8D shapes, forward and backward.
    Expectation: expect correct result.
    """
    output, _ = run_forward_backward(mode, size)
    assert output.dtype == ms.float32
    assert output.shape == size
    assert (output >= 0).all()
    assert (output < 1).all()

@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [ms.float16, ms.float32, ms.float64])
def test_rand_dtype_coverage(mode, dtype):
    """
    Feature: Multi-type dtype coverage.
    Description: test function rand with different dtypes.
    Expectation: expect correct result.
    """
    size = (3, 3)
    output, _ = run_forward_backward(mode, size, dtype=dtype)
    assert output.dtype == dtype
    assert output.shape == size
    assert (output >= 0).all()
    assert (output < 1).all()

@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_rand_randomness(mode):
    """
    Feature: Randomness
    Description: test randomness of function rand.
    Expectation: expect correct result.
    """
    size = (4, 5)

    output1, _ = run_forward_backward(mode, size)
    output2, _ = run_forward_backward(mode, size)
    assert (output1 != output2).any()

    ms.manual_seed(123456)
    output3, _ = run_forward_backward(mode, size)

    ms.manual_seed(123456)
    state = ms.get_rng_state()
    output4, _ = run_forward_backward(mode, size)
    assert (output3 == output4).all()

    ms.set_rng_state(state)
    output5, _ = run_forward_backward(mode, size)
    assert (output4 == output5).all()

    gen = ms.Generator()
    output1, _ = run_forward_backward(mode, size, generator=gen)
    output2, _ = run_forward_backward(mode, size, generator=gen)
    assert (output1 != output2).any()

    gen.manual_seed(123456)
    output3, _ = run_forward_backward(mode, size, generator=gen)

    gen.manual_seed(123456)
    state = gen.get_state()
    output4, _ = run_forward_backward(mode, size, generator=gen)
    assert (output3 == output4).all()

    gen.set_state(state)
    output5, _ = run_forward_backward(mode, size, generator=gen)
    assert (output4 == output5).all()
