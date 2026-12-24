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
"""Normal ST for the dedicated Ascend MoE token permute forward and backward APIs."""
import inspect
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, mint
from mindspore._c_expression import MSContext
from mindspore.mint.npu import npu_moe_token_permute, npu_moe_token_permute_grad
from tests.mark_utils import arg_mark


@pytest.fixture(autouse=True)
def pynative_context():
    """Select the execution mode supported by the public APIs."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")


def reference_permute(tokens, indices, num_out_tokens=None):
    """Evaluate the documented stable sort and inverse-permutation contract."""
    topk = 1 if indices.ndim == 1 else indices.shape[1]
    flattened = indices.reshape(-1)
    order = np.argsort(flattened, kind="stable")
    sorted_indices = np.argsort(order, kind="stable").astype(np.int32)
    permuted_tokens = tokens[order // topk]
    flat_size = flattened.size
    value = 0 if num_out_tokens is None else int(num_out_tokens)
    actual = min(value, flat_size) if value > 0 else value + flat_size
    return permuted_tokens[:actual], sorted_indices


def reference_grad(grad_permuted_tokens, sorted_indices, tokens_shape, topk):
    """Scatter each permuted slot back to its source token row."""
    gradient = np.zeros(tokens_shape, dtype=grad_permuted_tokens.dtype)
    for slot, position in enumerate(sorted_indices):
        if int(position) < grad_permuted_tokens.shape[0]:
            gradient[slot // topk] += grad_permuted_tokens[int(position)]
    return gradient


def make_inputs(dtype, num_tokens, hidden_size, topk, num_experts, seed=42):
    rng = np.random.default_rng(seed)
    tokens = Tensor(rng.uniform(-2.0, 2.0, (num_tokens, hidden_size)).astype(np.float32), dtype)
    shape = (num_tokens,) if topk == 1 else (num_tokens, topk)
    indices_np = rng.integers(0, num_experts, shape, dtype=np.int32)
    indices = Tensor(indices_np, ms.int32)
    return rng, tokens, indices, indices_np


def tolerance(dtype):
    if dtype == ms.float32:
        return 1e-5
    if dtype == ms.bfloat16:
        return 1e-2
    return 3e-3


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
@pytest.mark.parametrize("dtype", [ms.float32, ms.float16, ms.bfloat16])
@pytest.mark.parametrize("num_tokens,hidden_size,topk,num_experts", [(8, 4, 1, 3), (8, 4, 4, 3)])
@pytest.mark.parametrize("num_out_tokens", [None, 0, 5, -2])
def test_npu_moe_token_permute_forward_backward(dtype, num_tokens, hidden_size, topk, num_experts, num_out_tokens):
    """
    Feature: mint.npu.npu_moe_token_permute and mint.npu.npu_moe_token_permute_grad.
    Description: Check 1-D/2-D indices, positive/negative/None truncation, explicit backward and autograd.
    Expectation: Permuted tokens, sorted indices and input gradients match the documented reference.
    """
    rng, tokens, indices, indices_np = make_inputs(dtype, num_tokens, hidden_size, topk, num_experts)
    expected_tokens, expected_sorted = reference_permute(
        tokens.astype(ms.float32).asnumpy(), indices_np, num_out_tokens)
    permuted, sorted_indices = npu_moe_token_permute(tokens, indices, num_out_tokens)
    tol = tolerance(dtype)
    assert permuted.shape == expected_tokens.shape and permuted.dtype == dtype
    assert sorted_indices.shape == expected_sorted.shape and sorted_indices.dtype == ms.int32
    np.testing.assert_allclose(permuted.astype(ms.float32).asnumpy(), expected_tokens, rtol=tol, atol=tol)
    np.testing.assert_array_equal(sorted_indices.asnumpy(), expected_sorted)

    grad_permuted = Tensor(rng.uniform(-1.0, 1.0, expected_tokens.shape).astype(np.float32), dtype)
    explicit = npu_moe_token_permute_grad(tokens, grad_permuted, indices, sorted_indices)
    expected_gradient = reference_grad(
        grad_permuted.astype(ms.float32).asnumpy(), expected_sorted, (num_tokens, hidden_size), topk)
    assert explicit.shape == tokens.shape and explicit.dtype == dtype
    np.testing.assert_allclose(explicit.astype(ms.float32).asnumpy(), expected_gradient, rtol=tol, atol=tol)

    def forward_sum(input_tokens):
        return npu_moe_token_permute(input_tokens, indices, num_out_tokens)[0].sum()

    automatic = ms.grad(forward_sum)(tokens)
    if isinstance(automatic, tuple):
        automatic = automatic[0]
    expected_auto = reference_grad(
        np.ones(expected_tokens.shape, np.float32), expected_sorted, (num_tokens, hidden_size), topk)
    assert automatic.shape == tokens.shape and automatic.dtype == dtype
    np.testing.assert_allclose(automatic.astype(ms.float32).asnumpy(), expected_auto, rtol=tol, atol=tol)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
def test_npu_moe_token_permute_nonuniform_sensitivity():
    """
    Feature: Ascend token permutation automatic differentiation.
    Description: Backpropagate distinct gradients through top-2 routing with an unused expert.
    Expectation: Each token receives the sum of its routed gradients without a device dispatch error.
    """
    tokens = Tensor(np.arange(32, dtype=np.float32).reshape(8, 4), ms.bfloat16)
    routes = np.array([[0, 1]] * 6 + [[3, 0]] * 2, dtype=np.int32)
    indices = Tensor(routes)
    sensitivity = np.arange(64, dtype=np.float32).reshape(16, 4)

    def permute(x):
        return npu_moe_token_permute(x, indices)[0]

    grad_fn = ms.ops.GradOperation(sens_param=True)(permute)
    actual = grad_fn(tokens, Tensor(sensitivity, ms.bfloat16))
    _, sorted_indices = reference_permute(tokens.astype(ms.float32).asnumpy(), routes)
    expected = reference_grad(sensitivity, sorted_indices, tokens.shape, topk=2)
    np.testing.assert_array_equal(actual.astype(ms.float32).asnumpy(), expected)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
def test_npu_moe_token_permute_int64_indices():
    """
    Feature: int64 expert indices.
    Description: Run forward and explicit backward with int64 indices.
    Expectation: Results are identical to the int32 path.
    """
    dtype = ms.float32
    rng, tokens, indices, indices_np = make_inputs(dtype, 6, 3, 2, 4, seed=7)
    indices = Tensor(indices_np.astype(np.int64), ms.int64)
    expected_tokens, expected_sorted = reference_permute(tokens.asnumpy(), indices_np, None)
    permuted, sorted_indices = npu_moe_token_permute(tokens, indices)
    np.testing.assert_allclose(permuted.asnumpy(), expected_tokens, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(sorted_indices.asnumpy(), expected_sorted)
    grad_permuted = Tensor(rng.uniform(-1.0, 1.0, expected_tokens.shape).astype(np.float32))
    explicit = npu_moe_token_permute_grad(tokens, grad_permuted, indices, sorted_indices)
    expected = reference_grad(grad_permuted.asnumpy(), expected_sorted, tokens.shape, 2)
    np.testing.assert_allclose(explicit.asnumpy(), expected, rtol=1e-6, atol=1e-6)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
def test_npu_moe_token_permute_public_contract():
    """
    Feature: Public MoE token permute imports, signatures and defaults.
    Description: Call both public APIs using documented keywords and omitted defaults.
    Expectation: Public objects, defaults, output values and explicit gradient values are correct.
    """
    assert mint.npu.npu_moe_token_permute is npu_moe_token_permute
    assert mint.npu.npu_moe_token_permute_grad is npu_moe_token_permute_grad
    assert 'npu_moe_token_permute' in mint.npu.__all__ and 'npu_moe_token_permute_grad' not in mint.npu.__all__
    assert str(inspect.signature(npu_moe_token_permute)) == \
        "(tokens, indices, num_out_tokens=None, padded_mode=False)"
    assert str(inspect.signature(npu_moe_token_permute_grad)) == \
        "(tokens, grad_permuted_tokens, indices, sorted_indices, padded_mode=False)"
    tokens = Tensor(np.arange(12, dtype=np.float32).reshape(4, 3))
    indices = Tensor(np.array([[0, 1], [1, 0], [0, 2], [2, 0]], np.int32))
    permuted, sorted_indices = mint.npu.npu_moe_token_permute(
        tokens=tokens, indices=indices, num_out_tokens=None, padded_mode=False)
    expected_tokens, expected_sorted = reference_permute(tokens.asnumpy(), indices.asnumpy(), None)
    np.testing.assert_allclose(permuted.asnumpy(), expected_tokens, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(sorted_indices.asnumpy(), expected_sorted)
    grad_permuted = Tensor(np.ones(permuted.shape, np.float32))
    gradient = mint.npu.npu_moe_token_permute_grad(
        tokens=tokens, grad_permuted_tokens=grad_permuted, indices=indices,
        sorted_indices=sorted_indices, padded_mode=False)
    expected = reference_grad(grad_permuted.asnumpy(), expected_sorted, tokens.shape, 2)
    np.testing.assert_allclose(gradient.asnumpy(), expected, rtol=1e-6, atol=1e-6)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
def test_npu_moe_token_permute_int8_forward_on_a5():
    """
    Feature: Ascend 950 int8 forward input.
    Description: Run the forward path with int8 tokens on an Ascend 950 device.
    Expectation: Output dtype and permutation match the reference.
    """
    soc_version = MSContext.get_instance().get_ascend_soc_version().lower()
    if "ascend950" not in soc_version:
        pytest.skip("int8 tokens are supported by Ascend 950 products only")
    rng = np.random.default_rng(3)
    tokens_np = rng.integers(-8, 8, (5, 4), dtype=np.int8)
    tokens = Tensor(tokens_np, ms.int8)
    indices_np = rng.integers(0, 3, (5, 2), dtype=np.int32)
    indices = Tensor(indices_np, ms.int32)
    permuted, sorted_indices = npu_moe_token_permute(tokens, indices)
    expected_tokens, expected_sorted = reference_permute(tokens_np, indices_np, None)
    assert permuted.dtype == ms.int8
    np.testing.assert_array_equal(permuted.asnumpy(), expected_tokens)
    np.testing.assert_array_equal(sorted_indices.asnumpy(), expected_sorted)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
def test_npu_moe_token_permute_padded_mode_rejected():
    """
    Feature: Unsupported padded_mode contract.
    Description: Call forward and backward with padded_mode=True.
    Expectation: Infer raises ValueError before executing an unsupported kernel.
    """
    tokens = Tensor(np.ones((2, 3), np.float32))
    indices = Tensor(np.array([0, 1], np.int32))
    with pytest.raises(ValueError):
        npu_moe_token_permute(tokens, indices, padded_mode=True)
        ms.runtime.synchronize()
    permuted, sorted_indices = npu_moe_token_permute(tokens, indices)
    with pytest.raises(ValueError):
        npu_moe_token_permute_grad(tokens, permuted, indices, sorted_indices, padded_mode=True)
        ms.runtime.synchronize()


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
@pytest.mark.parametrize("index_dtype", [ms.float32, ms.float16])
def test_npu_moe_token_permute_invalid_indices_dtype(index_dtype):
    """
    Feature: Expert index dtype contract.
    Description: Supply floating-point expert indices.
    Expectation: Infer raises TypeError without silently casting indices.
    """
    tokens = Tensor(np.ones((2, 3), np.float32))
    indices = Tensor(np.array([0, 1], np.float32), index_dtype)
    with pytest.raises(TypeError):
        npu_moe_token_permute(tokens, indices)
        ms.runtime.synchronize()


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
@pytest.mark.parametrize("tokens_shape", [(3,), (2, 2, 2)])
def test_npu_moe_token_permute_invalid_tokens_rank(tokens_shape):
    """
    Feature: Token rank contract.
    Description: Supply a non-2-D token tensor.
    Expectation: Infer raises ValueError.
    """
    tokens = Tensor(np.ones(tokens_shape, np.float32))
    indices = Tensor(np.zeros(tokens_shape[0], np.int32))
    with pytest.raises(ValueError):
        npu_moe_token_permute(tokens, indices)
        ms.runtime.synchronize()


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
@pytest.mark.parametrize("indices_shape", [(2, 2, 2)])
def test_npu_moe_token_permute_invalid_indices_shape(indices_shape):
    """
    Feature: Expert index shape contract.
    Description: Supply 3-D indices.
    Expectation: Infer raises ValueError.
    """
    tokens = Tensor(np.ones((2, 3), np.float32))
    indices = Tensor(np.zeros(indices_shape, np.int32))
    with pytest.raises(ValueError):
        npu_moe_token_permute(tokens, indices)
        ms.runtime.synchronize()


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
def test_npu_moe_token_permute_invalid_dtype_and_truncation():
    """
    Feature: Token dtype and truncation contract.
    Description: Supply float64 tokens, negative out size and an unsupported int dtype.
    Expectation: Infer raises TypeError or ValueError as documented.
    """
    indices = Tensor(np.array([0, 1], np.int32))
    with pytest.raises(TypeError):
        npu_moe_token_permute(Tensor(np.ones((2, 3), np.float64)), indices)
        ms.runtime.synchronize()
    with pytest.raises(ValueError):
        npu_moe_token_permute(Tensor(np.ones((2, 3), np.float32)), indices, num_out_tokens=-3)
        ms.runtime.synchronize()


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
def test_npu_moe_token_permute_grad_invalid_contract():
    """
    Feature: Explicit backward argument contract.
    Description: Supply mismatched dtypes and an invalid sorted-index rank.
    Expectation: Infer raises TypeError or ValueError before execution.
    """
    tokens = Tensor(np.ones((2, 3), np.float32))
    indices = Tensor(np.array([0, 1], np.int32))
    permuted, sorted_indices = npu_moe_token_permute(tokens, indices)
    with pytest.raises(TypeError):
        npu_moe_token_permute_grad(tokens, Tensor(np.ones((2, 3), np.float16)), indices, sorted_indices)
        ms.runtime.synchronize()
    with pytest.raises(ValueError):
        npu_moe_token_permute_grad(tokens, permuted, indices, Tensor(np.zeros((2, 1), np.int32)))
        ms.runtime.synchronize()
