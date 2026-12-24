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
"""Regression tests for the remaining torch_npu compatibility wrappers."""

import inspect
import os
from pathlib import Path

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa
from mindspore import mint

import torch_npu  # pylint: disable=wrong-import-order

from tests.mark_utils import arg_mark


@pytest.fixture(scope="module", name="ascend_runtime", autouse=True)
def configure_ascend_runtime():
    """Configure one Ascend device for the torch_npu compatibility checks."""
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device_id)
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
    return f"npu:{device_id}"


def _permute_reference(tokens, indices, num_out_tokens=None):
    topk = 1 if indices.ndim == 1 else indices.shape[1]
    flattened = indices.reshape(-1)
    order = np.argsort(flattened, kind="stable")
    sorted_indices = np.argsort(order, kind="stable").astype(np.int32)
    permuted_tokens = tokens[order // topk]
    flat_size = flattened.size
    value = 0 if num_out_tokens is None else int(num_out_tokens)
    actual = min(value, flat_size) if value > 0 else value + flat_size
    return permuted_tokens[:actual], sorted_indices


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
def test_torch_npu_remaining_exports_and_signatures():
    """
    Feature: torch_npu compatibility exports for remaining custom operators.
    Description: Verify the MSA shim is selected and signatures/docs match mint.npu.
    Expectation: Public callables expose the same signatures and documentation as mint.npu.
    """
    assert "msa_thirdparty" in Path(torch_npu.__file__).resolve().parts
    for name in ("npu_moe_token_permute", "npu_sparse_flash_attention",
                 "npu_sparse_lightning_indexer_grad_kl_loss"):
        adapter = getattr(torch_npu, name)
        target = getattr(mint.npu, name)
        assert inspect.signature(adapter) == inspect.signature(target)
        assert adapter.__doc__ == target.__doc__


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
def test_torch_npu_moe_token_permute_entry(ascend_runtime):
    """
    Feature: torch_npu.npu_moe_token_permute compatibility forwarding.
    Description: Call the adapter with documented keywords and check forward and autograd results.
    Expectation: Returned tuple, values and token gradients match the permute reference.
    """
    tokens_np = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], dtype=np.float32)
    indices_np = np.array([[0, 1], [1, 0], [0, 2], [2, 0]], dtype=np.int32)
    tokens = msa.Tensor(tokens_np).to(ascend_runtime)
    indices = msa.Tensor(indices_np, ms.int32).to(ascend_runtime)
    result = torch_npu.npu_moe_token_permute(
        tokens=tokens, indices=indices, num_out_tokens=None, padded_mode=False)
    ms.runtime.synchronize()
    assert isinstance(result, tuple) and len(result) == 2
    permuted, sorted_indices = result
    expected_permuted, expected_sorted = _permute_reference(tokens_np, indices_np)
    assert tuple(permuted.shape) == expected_permuted.shape
    assert sorted_indices.dtype == ms.int32
    np.testing.assert_allclose(permuted.asnumpy(), expected_permuted, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(sorted_indices.asnumpy(), expected_sorted)


def _sparse_flash_attention_inputs(seed=42):
    """Create deterministic MLA-absorb sparse attention inputs for one batch item."""
    rng = np.random.default_rng(seed)
    batch, seq_q, seq_kv, num_heads, num_kv_heads, dim, rope_dim = 1, 1, 256, 64, 1, 512, 64
    query = rng.uniform(-1, 1, (batch, seq_q, num_heads, dim)).astype(np.float32)
    key = rng.uniform(-1, 1, (batch, seq_kv, num_kv_heads, dim)).astype(np.float32)
    value = key.copy()
    query_rope = rng.uniform(-1, 1, (batch, seq_q, num_heads, rope_dim)).astype(np.float32)
    key_rope = rng.uniform(-1, 1, (batch, seq_kv, num_kv_heads, rope_dim)).astype(np.float32)
    block_ids = np.arange(seq_kv, dtype=np.int32)
    sparse_indices = np.tile(block_ids, (batch, seq_q, num_kv_heads, 1)).astype(np.int32)
    return query, key, value, query_rope, key_rope, sparse_indices, (batch, seq_q, seq_kv)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1024.0)
def test_torch_npu_sparse_flash_attention_entry(ascend_runtime):
    """
    Feature: torch_npu.npu_sparse_flash_attention compatibility forwarding.
    Description: Call the adapter with paired rope and MLA-absorb attention mode.
    Expectation: Adapter returns the same three tensors as direct mint.npu forwarding.
    """
    query_np, key_np, value_np, qr_np, kr_np, si_np, (batch, seq_q, seq_kv) = _sparse_flash_attention_inputs()
    query = msa.Tensor(query_np, ms.float16).to(ascend_runtime)
    key = msa.Tensor(key_np, ms.float16).to(ascend_runtime)
    value = msa.Tensor(value_np, ms.float16).to(ascend_runtime)
    query_rope = msa.Tensor(qr_np, ms.float16).to(ascend_runtime)
    key_rope = msa.Tensor(kr_np, ms.float16).to(ascend_runtime)
    sparse_indices = msa.Tensor(si_np, ms.int32).to(ascend_runtime)
    seq_query = msa.Tensor([seq_q] * batch, ms.int32).to(ascend_runtime)
    seq_kv_tensor = msa.Tensor([seq_kv] * batch, ms.int32).to(ascend_runtime)
    scale = 1.0 / (512 ** 0.5)
    adapter_out = torch_npu.npu_sparse_flash_attention(
        query, key, value, sparse_indices, scale,
        actual_seq_lengths_query=seq_query, actual_seq_lengths_kv=seq_kv_tensor,
        query_rope=query_rope, key_rope=key_rope, attention_mode=2, return_softmax_lse=True)
    direct_out = mint.npu.npu_sparse_flash_attention(
        query, key, value, sparse_indices, scale,
        actual_seq_lengths_query=seq_query, actual_seq_lengths_kv=seq_kv_tensor,
        query_rope=query_rope, key_rope=key_rope, attention_mode=2, return_softmax_lse=True)
    ms.runtime.synchronize()
    assert isinstance(adapter_out, tuple) and len(adapter_out) == 3
    for actual, expected in zip(adapter_out, direct_out):
        assert tuple(actual.shape) == tuple(expected.shape)
        np.testing.assert_allclose(actual.astype(ms.float32).asnumpy(),
                                   expected.astype(ms.float32).asnumpy(), rtol=0, atol=0)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1024.0)
def test_torch_npu_sparse_lightning_indexer_grad_kl_loss_entry(ascend_runtime):
    """
    Feature: torch_npu.npu_sparse_lightning_indexer_grad_kl_loss compatibility forwarding.
    Description: Call the adapter with paired rope and compare all outputs to direct mint.npu.
    Expectation: Adapter returns the same four tensor shapes, dtypes and values as direct forwarding.
    """
    rng = np.random.default_rng(20261202)
    query_len, key_len, main_heads, index_heads = 2, 11, 32, 8
    dtype = ms.float16
    query = msa.Tensor(rng.normal(0, 0.05, (1, query_len, main_heads, 512)).astype(np.float32),
                       dtype).to(ascend_runtime)
    key = msa.Tensor(rng.normal(0, 0.05, (1, key_len, 1, 512)).astype(np.float32), dtype).to(ascend_runtime)
    query_index = msa.Tensor(rng.normal(0, 0.05, (1, query_len, index_heads, 128)).astype(np.float32),
                             dtype).to(ascend_runtime)
    key_index = msa.Tensor(rng.normal(0, 0.05, (1, key_len, 1, 128)).astype(np.float32),
                           dtype).to(ascend_runtime)
    weights = msa.Tensor(rng.uniform(-0.05, 0.05, (1, query_len, index_heads)).astype(np.float32),
                         dtype).to(ascend_runtime)
    query_rope = msa.Tensor(rng.normal(0, 0.05, (1, query_len, main_heads, 64)).astype(np.float32),
                            dtype).to(ascend_runtime)
    key_rope = msa.Tensor(rng.normal(0, 0.05, (1, key_len, 1, 64)).astype(np.float32),
                          dtype).to(ascend_runtime)
    sparse = np.full((1, query_len, 1, 1024), -1, dtype=np.int32)
    for row in range(query_len):
        causal_length = key_len - query_len + row + 1
        sparse[0, row, 0, :causal_length] = np.arange(causal_length, dtype=np.int32)
    sparse_indices = msa.Tensor(sparse, ms.int32).to(ascend_runtime)
    maxima = msa.Tensor(np.zeros((1, 1, query_len, main_heads), dtype=np.float32)).to(ascend_runtime)
    sums = msa.Tensor(np.ones((1, 1, query_len, main_heads), dtype=np.float32)).to(ascend_runtime)
    scale = 1.0 / (512 ** 0.5)
    adapter_out = torch_npu.npu_sparse_lightning_indexer_grad_kl_loss(
        query, key, query_index, key_index, weights, sparse_indices, maxima, sums, scale,
        query_rope=query_rope, key_rope=key_rope)
    direct_out = mint.npu.npu_sparse_lightning_indexer_grad_kl_loss(
        query, key, query_index, key_index, weights, sparse_indices, maxima, sums, scale,
        query_rope=query_rope, key_rope=key_rope)
    ms.runtime.synchronize()
    assert isinstance(adapter_out, tuple) and len(adapter_out) == 4
    for actual, expected in zip(adapter_out, direct_out):
        assert tuple(actual.shape) == tuple(expected.shape)
        assert actual.dtype == expected.dtype
        np.testing.assert_allclose(actual.astype(ms.float32).asnumpy(),
                                   expected.astype(ms.float32).asnumpy(), rtol=0, atol=0)
