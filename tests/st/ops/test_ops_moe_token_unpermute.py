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
"""Test MoE token unpermutation and its gradients for mixed precision and dynamic shapes."""

import pytest
import numpy as np
from tests.st.utils import test_utils
from tests.st.ops.test_tools.test_op import TEST_OP
from tests.mark_utils import arg_mark

import mindspore as ms
from mindspore import Tensor, context
from mindspore import ops, mint
from mindspore.ops.auto_generate import inner_moe_token_unpermute


@test_utils.run_with_cell
def unpermuted_forward_func(permuted_tokens, sorted_indices, probs, padded_mode=False, restore_shape=None):
    return ops.moe_token_unpermute(permuted_tokens, sorted_indices, probs, padded_mode, restore_shape)


@test_utils.run_with_cell
def unpermuted_backward_func(permuted_tokens, sorted_indices, probs, padded_mode=False, restore_shape=None):
    return ms.grad(unpermuted_forward_func, (0, 2))(
        permuted_tokens, sorted_indices, probs, padded_mode, restore_shape
    )

def set_mode(mode):
    """
    set mode
    """
    if mode == "KBK":
        context.set_context(mode=context.GRAPH_MODE, jit_config={"jit_level": "O0"})
    else:
        context.set_context(mode=context.PYNATIVE_MODE)


@arg_mark(plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="onecard", mem_peak=4.01
)
@pytest.mark.parametrize("mode", ["KBK", "PYBOOST"])
def test_moe_token_unpermute_empty(mode):
    """
    Feature: moe_token_unpermute
    Description: test ops.moe_token_unpermute for empty tensor
    Expectation: expect correct result.
    """
    set_mode(mode)

    permuted_tokens = Tensor(np.random.randn(9, 20), dtype=ms.bfloat16)
    permuted_tokens = ops.slice(permuted_tokens, (0, 0), (0, 20))
    sorted_indices = Tensor(np.random.randn(18,), dtype=ms.int32)
    sorted_indices = ops.slice(sorted_indices, (0,), (0,))
    out = unpermuted_forward_func(permuted_tokens, sorted_indices, None)
    out_grad = ms.grad(unpermuted_forward_func, (0,))(permuted_tokens, sorted_indices, None, False, None)
    assert out.shape == (0, 20)
    assert out_grad.shape == (0, 20)


@arg_mark(plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="onecard", mem_peak=20.01
)
@pytest.mark.parametrize("mode", ["KBK", "PYBOOST"])
def test_moe_token_unpermute(mode):
    """
    Feature: moe_token_unpermute
    Description: test ops.moe_token_unpermute
    Expectation: expect correct result.
    """
    set_mode(mode)

    permuted_tokens = Tensor([
        [1, 1, 1], [0, 0, 0], [0, 0, 0], [3, 3, 3], [2, 2, 2], [1, 1, 1], [2, 2, 2], [3, 3, 3]
    ], dtype=ms.bfloat16)
    sorted_indices = Tensor([0, 6, 7, 5, 3, 1, 2, 4], dtype=ms.int32)
    probs = Tensor([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]], dtype=ms.bfloat16)

    out = unpermuted_forward_func(permuted_tokens, sorted_indices, probs)
    dx, dprob = unpermuted_backward_func(permuted_tokens, sorted_indices, probs)

    expect_out = np.array([[1.5, 1.5, 1.5], [2.0, 2.0, 2.0], [1.5, 1.5, 1.5], [1.0, 1.0, 1.0]]).astype(np.float32)
    expect_dx = (np.ones((8, 3)) * 0.5).astype(np.float32)
    expect_dprob = np.array([[3.0, 6.0], [9.0, 3.0], [9.0, 0.], [0., 6.0]]).astype(np.float32)

    np.testing.assert_allclose(out.float().asnumpy(), expect_out, rtol=0.004, atol=0.004)
    np.testing.assert_allclose(dx.float().asnumpy(), expect_dx, rtol=0.004, atol=0.004)
    np.testing.assert_allclose(dprob.float().asnumpy(), expect_dprob, rtol=0.004, atol=0.004)


class InnerUnpermuteWithGrad(ms.nn.Cell):
    """Differentiate the inner op without the public wrapper casting tokens to the probability dtype."""

    def construct(self, tokens, indices, probs):
        """Return the unpermuted tokens and gradients of both floating-point inputs."""
        return ms.value_and_grad(inner_moe_token_unpermute, (0, 2))(tokens, indices, probs, False, None)


@arg_mark(plat_marks=["platform_ascend910b", "platform_ascend950"], level_mark="level1", card_mark="onecard",
          mem_peak=20.01)
@pytest.mark.parametrize("mode", ["KBK", "PYBOOST"])
def test_moe_token_unpermute_mixed_precision(mode):
    """
    Feature: moe_token_unpermute
    Description: Unpermute BF16 tokens with FP32 probabilities and non-identity routing.
    Expectation: Each gradient matches its input dtype and routing order.
    """
    set_mode(mode)
    values = np.repeat([[1.], [2.], [3.], [4.]], 128, axis=1)
    values[1, 0] = 3.  # The row sum 257 cannot be represented exactly in BF16.
    tokens = Tensor(values, ms.bfloat16)
    indices = Tensor([2, 0, 3, 1], ms.int32)
    probs = Tensor([[0.25, 0.75], [0.625, 0.375]], ms.float32)

    out, (dx, dprob) = InnerUnpermuteWithGrad()(tokens, indices, probs)

    assert out.dtype == dx.dtype == tokens.dtype
    assert dprob.dtype == probs.dtype
    expected = np.repeat([[1.5], [3.25]], 128, axis=1)
    expected[1, 0] = 3.625
    np.testing.assert_array_equal(out.float().asnumpy(), expected)
    np.testing.assert_array_equal(dx.float().asnumpy(), np.repeat([[0.75], [0.375], [0.25], [0.625]], 128, axis=1))
    np.testing.assert_array_equal(dprob.asnumpy(), [[384., 128.], [512., 257.]])


@arg_mark(plat_marks=["platform_ascend910b", "platform_ascend950"], level_mark="level1", card_mark="onecard",
          mem_peak=20.01)
@pytest.mark.parametrize("probs_dtype", [ms.bfloat16, ms.float32])
def test_moe_token_unpermute_grad_after_empty(probs_dtype):
    """
    Feature: moe_token_unpermute
    Description: Reuse one dynamic KBK graph across empty and non-empty batches.
    Expectation: Both gradients are computed again when tokens return.
    """
    set_mode("KBK")
    net = InnerUnpermuteWithGrad()
    net.set_inputs(Tensor(shape=[None, 128], dtype=ms.bfloat16), Tensor(shape=[None], dtype=ms.int32),
                   Tensor(shape=[None, 2], dtype=probs_dtype))
    for step, count in enumerate((2, 0, 3, 2), start=1):
        tokens = Tensor(np.full((2 * count, 128), step, np.float32), ms.bfloat16)
        indices = Tensor(np.arange(2 * count, dtype=np.int32))
        weights = np.tile([step / 4, 1 - step / 4], (count, 1))
        probs = Tensor(weights, probs_dtype)
        out, (dx, dprob) = net(tokens, indices, probs)

        assert out.shape == (count, 128) and out.dtype == tokens.dtype
        assert dx.shape == tokens.shape and dx.dtype == tokens.dtype
        assert dprob.shape == probs.shape and dprob.dtype == probs.dtype
        if count:
            np.testing.assert_array_equal(out.float().asnumpy(), step)
            np.testing.assert_array_equal(dx.float().asnumpy(), np.repeat(weights.reshape(-1, 1), 128, axis=1))
            np.testing.assert_array_equal(dprob.float().asnumpy(), 128 * step)


@arg_mark(plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="onecard",
    mem_peak=20.01
)
def test_unpermute_dynamic():
    """
    Feature: Ops
    Description: test op moe_token_unpermute dynamic shape
    Expectation: expect correct result.
    """
    num_tokens = 6
    hidden_size = 50
    topk = 2
    num_experts = 4
    permuted_token = Tensor(np.random.randn(num_tokens * topk, hidden_size), dtype=ms.bfloat16)
    indices = Tensor(np.random.randint(0, num_experts, (num_tokens, topk))).to(ms.int32)
    indices = mint.argsort(indices.view(-1)).to(dtype=ms.int32)
    probs = (mint.ones((num_tokens, topk)) / topk).to(ms.bfloat16)
    input_case1 = [permuted_token, indices, probs, False, None]

    # test case 2
    num_tokens = 2
    hidden_size = 20
    topk = 3
    num_experts = 6
    permuted_token = Tensor(np.random.randn(num_tokens * topk, hidden_size), dtype=ms.bfloat16)
    indices = Tensor(np.random.randint(0, num_experts, (num_tokens, topk))).to(ms.int32)
    indices = mint.argsort(indices.view(-1)).to(dtype=ms.int32)
    probs = (mint.ones((num_tokens, topk)) / topk).to(ms.bfloat16)
    input_case2 = [permuted_token, indices, probs, False, None]
    TEST_OP(
        unpermuted_forward_func,
        [input_case1, input_case2],
        disable_mode=["GRAPH_MODE_GE"],
        disable_case=['EmptyTensor', 'ScalarTensor'],
        case_config={'disable_input_check': True,
                     'deterministic_use_origin_inputs': True}
    )
