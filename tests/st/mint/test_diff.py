# Copyright 2024 Huawei Technologies Co., Ltd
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
"""Tests for mint.diff."""
import pytest
from tests.st.ops.test_tools.ops_binary_cases import ops_binary_cases, OpsBinaryCase
from tests.mark_utils import arg_mark
from tests.st.ops.test_tools.test_op import TEST_OP
from tests.st.utils import test_utils
import numpy as np
import mindspore as ms
from mindspore import Tensor, mint
from mindspore.ops.function.math_func import _diff_promote_dtype

def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)

@test_utils.run_with_cell
def diff_forward_func(input_x, n=1, dim=-1, prepend=None, append=None):
    return mint.diff(input_x, n, dim, prepend, append)

@test_utils.run_with_cell
def diff_backward_func(input_x, n=1, dim=-1, prepend=None, append=None):
    return ms.grad(diff_forward_func, (0))(input_x, n, dim, prepend, append)

@test_utils.run_with_cell
def diff_forward_dyn_func(input_x, n=1, dim=-1, prepend=None, append=None):
    return mint.diff(input_x, n, dim, prepend, append)

@ops_binary_cases(OpsBinaryCase(input_info=[((4, 6, 7, 8), np.float32)],
                                output_info=[((4, 6, 7, 7), np.float32), ((4, 6, 7, 8), np.float32)],
                                extra_info='SD5B'))
def mint_diff_binary_case1(input_binary_data=None, output_binary_data=None):
    output = diff_forward_func(Tensor(input_binary_data[0]))
    assert np.allclose(output.asnumpy(), output_binary_data[0], 1e-04, 1e-04)
    output = diff_backward_func(Tensor(input_binary_data[0]))
    assert np.allclose(output.asnumpy(), output_binary_data[1], 1e-04, 1e-04)

@ops_binary_cases(OpsBinaryCase(input_info=[((5, 3, 6, 8, 9), np.float32), ((5, 3, 2, 8, 9), np.float32)],
                                output_info=[((5, 3, 5, 8, 9), np.float32), ((5, 3, 6, 8, 9), np.float32)],
                                extra_info='SD5B'))
def mint_diff_binary_case2(input_binary_data=None, output_binary_data=None):
    output = diff_forward_func(Tensor(input_binary_data[0]), n=3, dim=2, prepend=Tensor(input_binary_data[1]))
    assert np.allclose(output.asnumpy(), output_binary_data[0], 1e-04, 1e-04)
    output = diff_backward_func(Tensor(input_binary_data[0]), n=3, dim=2, prepend=Tensor(input_binary_data[1]))
    assert np.allclose(output.asnumpy(), output_binary_data[1], 1e-04, 1e-04)


@pytest.mark.parametrize('context_mode', [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
def test_ops_diff_binary_cases(context_mode):
    """
    Feature: Ops
    Description: test op rotated_iou pynative
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=context_mode)

    mint_diff_binary_case1()
    mint_diff_binary_case2()

@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1',
          card_mark='onecard', mem_peak=4.0)
def test_ops_normalize_dynamic_shape():
    """
    Feature: Ops
    Description: test op diff dynamic shape
    Expectation: expect correct result.
    """
    input_x = generate_random_input((4, 3, 5), np.float32)
    input_x1 = generate_random_input((4, 3, 6), np.float32)
    input_x2 = generate_random_input((4, 3, 7), np.float32)

    input_y = generate_random_input((2, 3, 4, 5), np.float32)
    input_y1 = generate_random_input((2, 3, 2, 5), np.float32)
    input_y2 = generate_random_input((2, 3, 6, 5), np.float32)
    TEST_OP(diff_forward_dyn_func, [[Tensor(input_x), 2, -1, Tensor(input_x1), Tensor(input_x2)],
                                    [Tensor(input_y), 3, 2, Tensor(input_y1), Tensor(input_y2)]],
            disable_mode=['GRAPH_MODE_GE'], disable_case=['EmptyTensor', 'ScalarTensor'])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1',
          card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('context_mode', [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
def test_diff_torch_aligned_semantics(context_mode):
    """
    Feature: mint.diff Torch-aligned semantics.
    Description: Verify n == 0, empty/over-length inputs, bool xor, dtype promotion and errors.
    Expectation: Results and exception types match torch.diff.
    """
    ms.context.set_context(mode=context_mode)
    x = Tensor([1, 3, 2])

    # n == 0 returns a copy of the input instead of the input itself.
    n0 = mint.diff(x, n=0)
    assert np.array_equal(n0.asnumpy(), x.asnumpy())

    # n beyond the dimension length and empty inputs produce empty results.
    assert mint.diff(x, n=5).shape == (0,)
    assert mint.diff(Tensor([], ms.int64)).shape == (0,)

    # bool inputs use logical xor.
    assert np.array_equal(mint.diff(Tensor([True, False, True])).asnumpy(), [True, True])

    # prepend/append participate in Torch dtype promotion.
    promoted = mint.diff(Tensor([1, 2]), prepend=Tensor([0.5], ms.float32))
    assert promoted.dtype == ms.float32
    assert np.allclose(promoted.asnumpy(), [0.5, 1.0])

    with pytest.raises(RuntimeError):
        mint.diff(x, n=-1)
    with pytest.raises(IndexError):
        mint.diff(x, dim=5)
    assert np.array_equal(mint.diff(x, n=0, dim=5).asnumpy(), x.asnumpy())
    with pytest.raises(IndexError):
        mint.diff(Tensor([[1, 2], [3, 4]]), n=0, dim=5, prepend=Tensor([[0, 0]]))
    with pytest.raises(RuntimeError):
        mint.diff(Tensor([[1, 2], [3, 4]]), prepend=Tensor([0]))
    assert np.array_equal(mint.diff(x, n=Tensor(2), dim=Tensor(0)).asnumpy(), [-3])
    with pytest.raises(TypeError):
        mint.diff(x, n=True)
    with pytest.raises(TypeError):
        mint.diff(x, 1, True)
    with pytest.raises(TypeError):
        mint.diff(x, n=Tensor(True))


def test_diff_torch_dtype_promotion_edges():
    """
    Feature: mint.diff Torch-aligned dtype promotion edges.
    Description: Verify mixed precision, unsigned, wide unsigned and Float8 rules.
    Expectation: Promotion results and unsupported combinations match PyTorch.
    """
    assert _diff_promote_dtype(ms.float16, ms.bfloat16) == ms.float32
    assert _diff_promote_dtype(ms.int32, ms.float16) == ms.float16
    assert _diff_promote_dtype(ms.uint8, ms.int8) == ms.int16
    assert _diff_promote_dtype(ms.uint8, ms.int32) == ms.int32
    assert _diff_promote_dtype(ms.uint16, ms.float32) == ms.float32
    assert _diff_promote_dtype(ms.float8_e4m3fn, ms.float8_e4m3fn) == ms.float8_e4m3fn
    with pytest.raises(RuntimeError):
        _diff_promote_dtype(ms.uint16, ms.int16)
    with pytest.raises(RuntimeError):
        _diff_promote_dtype(ms.bool_, ms.uint16)
    with pytest.raises(RuntimeError):
        _diff_promote_dtype(ms.float8_e4m3fn, ms.float16)
