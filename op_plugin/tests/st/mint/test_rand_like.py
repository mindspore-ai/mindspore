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
""" rand_like_ext op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint
from tests.utils.mark_utils import arg_mark
from tests.utils.test_utils import run_with_cell

def generate_random_input(shape, dtype):
    """Generate random input data."""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    if dtype == np.bool_:
        return np.random.choice([True, False], shape)
    return np.random.uniform(-1, 1, shape).astype(dtype)

@run_with_cell
def rand_like_ext_forward_func(input_tensor, dtype=None):
    """MindSpore forward function for rand_like_ext."""
    return mint.rand_like(input_tensor, dtype=dtype)

@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [
    (1,), (2, 3), (2, 3, 4)
])
def test_rand_like_ext_basic(mode, shape):
    """
    Feature: Basic shape and dtype check.
    Description: test rand_like_ext with basic shapes.
    Expectation: output shape matches input.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    input_np = generate_random_input(shape, dtype)
    input_tensor = ms.Tensor(input_np)

    # Test default dtype
    output = rand_like_ext_forward_func(input_tensor)
    assert output.shape == shape
    assert output.dtype == ms.float32

    # Test explicit dtype
    target_dtype = ms.float16
    output_f16 = rand_like_ext_forward_func(input_tensor, dtype=target_dtype)
    assert output_f16.shape == shape
    assert output_f16.dtype == target_dtype

@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_rand_like_ext_randomness(mode):
    """
    Feature: Randomness check for rand_like_ext.
    Description: test manual_seed and state reproducibility.
    Expectation: outputs match when seed/state is fixed.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (4, 5)
    input_tensor = ms.Tensor(np.zeros(shape), ms.float32)

    # 1. Test consecutive calls differ (Default generator)
    output1 = rand_like_ext_forward_func(input_tensor)
    output2 = rand_like_ext_forward_func(input_tensor)
    assert (output1.asnumpy() != output2.asnumpy()).any(), \
        "Consecutive calls without seed should differ"

    # 2. Test manual_seed reproducibility
    seed = 123456
    ms.manual_seed(seed)
    output3 = rand_like_ext_forward_func(input_tensor)

    ms.manual_seed(seed)
    output4 = rand_like_ext_forward_func(input_tensor)

    assert (output3.asnumpy() == output4.asnumpy()).all(), \
        "Outputs should be identical with the same manual_seed"

    # 3. Test get_rng_state/set_rng_state reproducibility
    state = ms.get_rng_state()
    output5 = rand_like_ext_forward_func(input_tensor)

    ms.set_rng_state(state)
    output6 = rand_like_ext_forward_func(input_tensor)

    assert (output5.asnumpy() == output6.asnumpy()).all(), \
        "Outputs should be identical after restoring rng state"
