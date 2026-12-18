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
"""Public contract and equivalence ST for mint.npu.npu_sparse_flash_attention.

The native ``mint.npu.npu_sparse_flash_attention`` chain drives its own
``NpuSparseFlashAttention`` Primitive / infer / pyboost. Because the native
execution path uses the same ACLNN kernel as the established
``ops.sparse_flash_attention`` primitive, this ST validates the new public entry
(forward outputs and bprop) by equivalence against that primitive, plus the
public contract (signature / unsupported-argument rejection).
"""
import inspect

import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, mint, ops
from mindspore._c_expression import MSContext

from tests.mark_utils import arg_mark

FP16_RTOL = 4e-3
FP16_ATOL = 4e-3
BF16_RTOL = 8e-3
BF16_ATOL = 8e-3

# ACLNN constraints for this operator:
# - attention_mode=2 (MLA-absorb) requires query_rope / key_rope
# - D of query/key/value is 512, D of rope parts is 64
# - N2 is 1, N1 supports 64
# - sparse_block_size=1 and sparse_indices are block ids
_B, _S1, _S2, _N1, _N2, _D, _DR = 1, 1, 256, 64, 1, 512, 64
# The ACLNN backward tiling only accepts selected_block_count in
# {1024, 2048, 2051, 3072, 4096, 5120, 6144, 7168, 8192}. The forward path is
# fine with 256 blocks, but the backward equivalence case must use a supported
# block count.
_S2_BWD = 1024
_SCALE = 1.0 / (_D ** 0.5)


@pytest.fixture(autouse=True)
def pynative_context():
    """Select the execution mode supported by the public API."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")


def _gen_inputs(seed=42, s2=_S2):
    rng = np.random.default_rng(seed)
    query = rng.uniform(-1, 1, (_B, _S1, _N1, _D)).astype(np.float32)
    key = rng.uniform(-1, 1, (_B, s2, _N2, _D)).astype(np.float32)
    value = key.copy()
    query_rope = rng.uniform(-1, 1, (_B, _S1, _N1, _DR)).astype(np.float32)
    key_rope = rng.uniform(-1, 1, (_B, s2, _N2, _DR)).astype(np.float32)
    # Every block id participates exactly once; sparse_indices are block ids.
    block_ids = np.arange(s2, dtype=np.int32)
    sparse_indices = np.tile(block_ids, (_B, _S1, _N2, 1)).astype(np.int32)
    return query, key, value, query_rope, key_rope, sparse_indices


def _to_ms(np_arrays, dtype):
    return [Tensor(a, dtype) if a.dtype != np.int32 else Tensor(a) for a in np_arrays]


def _as_np(tensor):
    if tensor.dtype in (ms.float16, ms.bfloat16):
        return tensor.float().asnumpy()
    return tensor.asnumpy()


def _new_forward(query, key, value, sparse_indices, query_rope, key_rope, *,
                 layout_query="BSND", layout_kv="BSND", return_softmax_lse=True, seq_kv=_S2):
    return mint.npu.npu_sparse_flash_attention(
        query, key, value, sparse_indices, _SCALE,
        actual_seq_lengths_query=Tensor([_S1] * _B, ms.int32),
        actual_seq_lengths_kv=Tensor([seq_kv] * _B, ms.int32),
        query_rope=query_rope, key_rope=key_rope,
        layout_query=layout_query, layout_kv=layout_kv,
        attention_mode=2, return_softmax_lse=return_softmax_lse)


def _old_forward(query, key, value, sparse_indices, query_rope, key_rope, *,
                 layout_query="BSND", layout_kv="BSND", return_softmax_lse=True, seq_kv=_S2):
    return ops.sparse_flash_attention(
        query, key, value, sparse_indices, _SCALE,
        actual_seq_lengths_query=Tensor([_S1] * _B, ms.int32),
        actual_seq_lengths_kv=Tensor([seq_kv] * _B, ms.int32),
        query_rope=query_rope, key_rope=key_rope,
        layout_query=layout_query, layout_kv=layout_kv,
        attention_mode=2, return_softmax_lse=return_softmax_lse)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_sparse_flash_attention_contract():
    """
    Feature: mint.npu.npu_sparse_flash_attention.
    Description: Check the public keyword-only signature and exported name.
    Expectation: The signature is exported and matches the PTA keyword set.
    """
    from mindspore.mint.npu import npu_sparse_flash_attention
    assert mint.npu.npu_sparse_flash_attention is npu_sparse_flash_attention
    params = inspect.signature(npu_sparse_flash_attention).parameters
    for name in ("query", "key", "value", "sparse_indices", "scale_value", "block_table", "sinks"):
        assert name in params
    assert 'npu_sparse_flash_attention' in mint.npu.__all__


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.float16, ms.bfloat16])
def test_npu_sparse_flash_attention_value_none(dtype):
    """
    Feature: mint.npu.npu_sparse_flash_attention with value=None.
    Description: MLA-absorb forward without a value tensor (matches PTA value=None).
    Expectation: Executes and returns finite attention_out / softmax max / sum.
    """
    q_np, k_np, _, qr_np, kr_np, si_np = _gen_inputs()
    q = Tensor(q_np, dtype)
    k = Tensor(k_np, dtype)
    qr = Tensor(qr_np, dtype)
    kr = Tensor(kr_np, dtype)
    si = Tensor(si_np)
    out = mint.npu.npu_sparse_flash_attention(
        q, k, None, si, _SCALE,
        query_rope=qr, key_rope=kr, attention_mode=2, return_softmax_lse=True)
    assert tuple(out[0].shape) == (_B, _S1, _N1, _D)
    assert tuple(out[1].shape) == (_B, _N2, _S1, _N1 // _N2)
    assert np.isfinite(_as_np(out[0])).all()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.float16, ms.bfloat16])
def test_npu_sparse_flash_attention_sinks(dtype):
    """
    Feature: mint.npu.npu_sparse_flash_attention with non-None sinks.
    Description: MLA-absorb forward with attention sinks (ACLNN V2 path).
    Expectation: Executes and returns finite outputs with the expected shapes.
    """
    soc = MSContext.get_instance().get_ascend_soc_version().lower()
    if "ascend950" not in soc:
        pytest.skip("sinks of aclnnSparseFlashAttentionV2 is only supported on Ascend350/950/960 (not A2).")
    q_np, k_np, v_np, qr_np, kr_np, si_np = _gen_inputs()
    q = Tensor(q_np, dtype)
    k = Tensor(k_np, dtype)
    v = Tensor(v_np, dtype)
    qr = Tensor(qr_np, dtype)
    kr = Tensor(kr_np, dtype)
    si = Tensor(si_np)
    sinks = Tensor(np.random.default_rng(7).uniform(-1, 1, (_N1,)).astype(np.float32))
    out = mint.npu.npu_sparse_flash_attention(
        q, k, v, si, _SCALE,
        query_rope=qr, key_rope=kr, attention_mode=2, return_softmax_lse=True, sinks=sinks)
    assert tuple(out[0].shape) == (_B, _S1, _N1, _D)
    assert np.isfinite(_as_np(out[0])).all()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.float16, ms.bfloat16])
def test_npu_sparse_flash_attention_forward_eq(dtype):
    """
    Feature: mint.npu.npu_sparse_flash_attention forward.
    Description: Compare the native public API against ops.sparse_flash_attention (BSND).
    Expectation: attention_out / softmax_max / softmax_sum match for fp16 and bf16.
    """
    inputs = _gen_inputs()
    q, k, v, qr, kr, si = _to_ms(inputs, dtype)
    new_out = _new_forward(q, k, v, si, qr, kr)
    old_out = _old_forward(q, k, v, si, qr, kr)
    rtol, atol = (BF16_RTOL, BF16_ATOL) if dtype == ms.bfloat16 else (FP16_RTOL, FP16_ATOL)
    for idx in range(3):
        np.testing.assert_allclose(_as_np(new_out[idx]), _as_np(old_out[idx]), rtol=rtol, atol=atol)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_sparse_flash_attention_backward_eq():
    """
    Feature: mint.npu.npu_sparse_flash_attention bprop.
    Description: Compare gradients of query/key/value/query_rope/key_rope (BSND, fp16).
    Expectation: The native bprop chain matches ops.sparse_flash_attention gradients.
    """
    inputs = _gen_inputs(s2=_S2_BWD)
    q, k, v, qr, kr, si = _to_ms(inputs, ms.float16)

    def new_sum(query, key, value, query_rope, key_rope):
        return _new_forward(query, key, value, si, query_rope, key_rope, seq_kv=_S2_BWD)[0].sum()

    def old_sum(query, key, value, query_rope, key_rope):
        return _old_forward(query, key, value, si, query_rope, key_rope, seq_kv=_S2_BWD)[0].sum()

    new_grads = ms.grad(new_sum, grad_position=(0, 1, 2, 3, 4))(q, k, v, qr, kr)
    old_grads = ms.grad(old_sum, grad_position=(0, 1, 2, 3, 4))(q, k, v, qr, kr)
    for new_g, old_g in zip(new_grads, old_grads):
        np.testing.assert_allclose(_as_np(new_g), _as_np(old_g), rtol=FP16_RTOL, atol=FP16_ATOL)


def _bsnd_to_tnd(x, seq_lens):
    """Pack BSND (B, S, N, D) to TND (T, N, D)."""
    x_np = x if isinstance(x, np.ndarray) else x.asnumpy()
    b, _, n, d = x_np.shape
    total = sum(seq_lens)
    out = np.zeros((total, n, d), dtype=x_np.dtype)
    start = 0
    for b_idx in range(b):
        s_len = seq_lens[b_idx]
        out[start:start + s_len] = x_np[b_idx, :s_len]
        start += s_len
    return out


def _sparse_bsnd_to_tnd(sparse, seq_lens):
    """Pack sparse_indices BSND (B, S1, N2, K) to TND (T, N2, K)."""
    b, _, n2, k = sparse.shape
    total = sum(seq_lens)
    out = np.zeros((total, n2, k), dtype=sparse.dtype)
    start = 0
    for b_idx in range(b):
        s_len = seq_lens[b_idx]
        out[start:start + s_len] = sparse[b_idx, :s_len]
        start += s_len
    return out


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_sparse_flash_attention_forward_tnd_eq():
    """
    Feature: mint.npu.npu_sparse_flash_attention TND layout forward.
    Description: Compare the native public API against ops.sparse_flash_attention with TND inputs.
    Expectation: attention_out / softmax_max / softmax_sum match for fp16.
    """
    q_np, k_np, v_np, qr_np, kr_np, si_np = _gen_inputs()
    seq_q = [_S1] * _B
    seq_kv = [_S2] * _B
    q = Tensor(_bsnd_to_tnd(q_np, seq_q), ms.float16)
    k = Tensor(_bsnd_to_tnd(k_np, seq_kv), ms.float16)
    v = Tensor(_bsnd_to_tnd(v_np, seq_kv), ms.float16)
    qr = Tensor(_bsnd_to_tnd(qr_np, seq_q), ms.float16)
    kr = Tensor(_bsnd_to_tnd(kr_np, seq_kv), ms.float16)
    si = Tensor(_sparse_bsnd_to_tnd(si_np, seq_q))
    new_out = _new_forward(q, k, v, si, qr, kr, layout_query="TND", layout_kv="TND")
    old_out = _old_forward(q, k, v, si, qr, kr, layout_query="TND", layout_kv="TND")
    for idx in range(3):
        np.testing.assert_allclose(_as_np(new_out[idx]), _as_np(old_out[idx]),
                                   rtol=FP16_RTOL, atol=FP16_ATOL)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_sparse_flash_attention_sinks_backward_unsupported():
    """
    Feature: mint.npu.npu_sparse_flash_attention backward with sinks.
    Description: sinks do not participate in gradients; backward must reject the combination explicitly.
    Expectation: ms.grad over a sinks forward raises instead of returning silently wrong gradients.
    """
    soc = MSContext.get_instance().get_ascend_soc_version().lower()
    if "ascend950" not in soc:
        pytest.skip("sinks of aclnnSparseFlashAttentionV2 is only supported on Ascend350/950/960 (not A2).")
    q, k, v, qr, kr, si = _to_ms(_gen_inputs(), ms.float16)
    sinks = Tensor(np.random.default_rng(7).uniform(-1, 1, (_N1,)).astype(np.float32))

    def fwd(query):
        return mint.npu.npu_sparse_flash_attention(
            query, k, v, si, _SCALE, query_rope=qr, key_rope=kr,
            attention_mode=2, return_softmax_lse=True, sinks=sinks)[0].sum()

    with pytest.raises(RuntimeError):
        ms.grad(fwd)(q)
