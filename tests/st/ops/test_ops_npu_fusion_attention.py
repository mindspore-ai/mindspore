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
"""Tests for the standalone Ascend fused attention API."""
import inspect
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, mint
from mindspore.graph.api import _pynative_executor
from tests.mark_utils import arg_mark


@pytest.fixture(autouse=True)
def pynative_context():
    """Use the execution mode supported by the new API."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")


def reference_forward(query, key, value, scale):
    """Plain softmax attention reference for a (B, N, S, D) input."""
    scores = np.matmul(query, np.swapaxes(key, -1, -2)) * scale
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probabilities = np.exp(scores)
    probabilities = probabilities / np.sum(probabilities, axis=-1, keepdims=True)
    return np.matmul(probabilities, value)


def reference_backward(query, key, value, dout, scale):
    """Analytic first-order gradients of the plain softmax attention."""
    scores = np.matmul(query, np.swapaxes(key, -1, -2)) * scale
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probabilities = np.exp(scores)
    probabilities = probabilities / np.sum(probabilities, axis=-1, keepdims=True)
    dprobabilities = np.matmul(dout, np.swapaxes(value, -1, -2))
    dscores = probabilities * (dprobabilities -
                               np.sum(dprobabilities * probabilities, axis=-1, keepdims=True))
    dquery = np.matmul(dscores, key) * scale
    dkey = np.matmul(np.swapaxes(dscores, -1, -2), query) * scale
    dvalue = np.matmul(np.swapaxes(probabilities, -1, -2), dout)
    return dquery, dkey, dvalue


def bnsd_to_bsh(tensor):
    """(B, N, S, D) -> (B, S, N * D)."""
    batch, head_num, seq_len, head_dim = tensor.shape
    return np.transpose(tensor, (0, 2, 1, 3)).reshape(batch, seq_len, head_num * head_dim)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.float16, ms.bfloat16, ms.float32])
def test_npu_fusion_attention_bnsd_forward(dtype):
    """
    Feature: mint.npu.npu_fusion_attention.
    Description: Run the BNSD layout without mask and without dropout.
    Expectation: The attention output matches the plain softmax attention reference.
    """
    rng = np.random.default_rng(42)
    shape = (2, 2, 8, 8)
    query_np = rng.uniform(-1, 1, shape).astype(np.float32)
    key_np = rng.uniform(-1, 1, shape).astype(np.float32)
    value_np = rng.uniform(-1, 1, shape).astype(np.float32)
    scale = 1.0 / np.sqrt(shape[-1])

    outputs = mint.npu.npu_fusion_attention(Tensor(query_np, dtype), Tensor(key_np, dtype), Tensor(value_np, dtype),
                                            2, "BNSD", scale=scale)
    attention_out, softmax_max, softmax_sum, softmax_out, seed, offset, numels = outputs
    expected = reference_forward(query_np, key_np, value_np, scale)

    assert attention_out.shape == shape and attention_out.dtype == dtype
    assert softmax_max.shape == (2, 2, 8, 8) and softmax_max.dtype == ms.float32
    assert softmax_sum.shape == (2, 2, 8, 8) and softmax_sum.dtype == ms.float32
    assert softmax_out.shape == (0,) and softmax_out.dtype == dtype
    assert (isinstance(seed, int), isinstance(offset, int), isinstance(numels, int)) == (True, True, True)
    # Without dropout no mask is generated, so the torch_npu contract returns zeroed seed/offset/numels.
    assert seed == 0 and offset == 0 and numels == shape[0] * shape[1] * shape[2] * shape[2]
    tol = 1e-5 if dtype == ms.float32 else (1e-2 if dtype == ms.bfloat16 else 2e-3)
    np.testing.assert_allclose(attention_out.astype(ms.float32).asnumpy(), expected, rtol=tol, atol=tol)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_fusion_attention_bsh_forward():
    """
    Feature: mint.npu.npu_fusion_attention.
    Description: Run the BSH layout, whose value head dim is derived from the key head dim.
    Expectation: The flattened attention output matches the BNSD reference.
    """
    rng = np.random.default_rng(7)
    batch, head_num, seq_len, head_dim = 2, 2, 8, 8
    shape = (batch, seq_len, head_num * head_dim)
    query_np = rng.uniform(-1, 1, shape).astype(np.float32)
    key_np = rng.uniform(-1, 1, shape).astype(np.float32)
    value_np = rng.uniform(-1, 1, shape).astype(np.float32)
    scale = 1.0 / np.sqrt(head_dim)

    attention_out = mint.npu.npu_fusion_attention(Tensor(query_np, ms.float16), Tensor(key_np, ms.float16),
                                                  Tensor(value_np, ms.float16), head_num, "BSH", scale=scale)[0]
    expected = reference_forward(query_np.reshape(batch, seq_len, head_num, head_dim).transpose(0, 2, 1, 3),
                                 key_np.reshape(batch, seq_len, head_num, head_dim).transpose(0, 2, 1, 3),
                                 value_np.reshape(batch, seq_len, head_num, head_dim).transpose(0, 2, 1, 3), scale)
    assert attention_out.shape == shape and attention_out.dtype == ms.float16
    np.testing.assert_allclose(attention_out.astype(ms.float32).asnumpy(), bnsd_to_bsh(expected), rtol=2e-3,
                               atol=2e-3)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_fusion_attention_bnsd_backward():
    """
    Feature: mint.npu.npu_fusion_attention.
    Description: Differentiate the attention output with respect to query, key and value.
    Expectation: The gradients match the analytic softmax attention gradients.
    """
    rng = np.random.default_rng(11)
    shape = (1, 2, 4, 4)
    scale = 1.0 / np.sqrt(shape[-1])
    query_np = rng.uniform(-1, 1, shape).astype(np.float32)
    key_np = rng.uniform(-1, 1, shape).astype(np.float32)
    value_np = rng.uniform(-1, 1, shape).astype(np.float32)
    dout_np = rng.uniform(-1, 1, shape).astype(np.float32)
    query = Tensor(query_np, ms.float32)
    key = Tensor(key_np, ms.float32)
    value = Tensor(value_np, ms.float32)
    dout = Tensor(dout_np, ms.float32)

    dquery, dkey, dvalue = ms.grad(
        lambda q, k, v: (mint.npu.npu_fusion_attention(q, k, v, 2, "BNSD", scale=scale)[0] * dout).sum(),
        (0, 1, 2))(query, key, value)
    expected = reference_backward(query_np, key_np, value_np, dout_np, scale)

    for actual, expect in zip((dquery, dkey, dvalue), expected):
        assert actual.shape == shape and actual.dtype == ms.float32
        np.testing.assert_allclose(actual.asnumpy(), expect, rtol=1e-3, atol=1e-4)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('layouts', [("BSH", (2, 8, 16)), ("SBH", (8, 2, 16)), ("BNSD", (2, 2, 8, 8)),
                                     ("BSND", (2, 8, 2, 8))])
def test_npu_fusion_attention_layouts(layouts):
    """
    Feature: mint.npu.npu_fusion_attention.
    Description: Check the shape of the attention output for every supported dense layout.
    Expectation: The shape follows the layout while the values stay identical.
    """
    input_layout, shape = layouts
    query = Tensor(np.ones(shape, dtype=np.float32), ms.float16)
    attention_out, softmax_max, softmax_sum, _, _, _, _ = mint.npu.npu_fusion_attention(
        query, query, query, 2, input_layout)
    assert attention_out.shape == shape and attention_out.dtype == ms.float16
    expected_stat_shape = (2, 2, 8, 8)
    assert softmax_max.shape == expected_stat_shape and softmax_sum.shape == expected_stat_shape
    # A uniform attention over identical tensors returns the value tensor itself.
    np.testing.assert_allclose(attention_out.astype(ms.float32).asnumpy(), np.ones(shape, np.float32), rtol=1e-3,
                               atol=1e-3)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_fusion_attention_tnd_forward():
    """
    Feature: mint.npu.npu_fusion_attention.
    Description: Run the variable length TND layout, where the packed sequences must stay isolated.
    Expectation: Each sequence attends to the keys of its own segment only. This matches torch_npu: `sparse_mode`
        without an `atten_mask` does not create a causal mask, so the rows of a segment see the whole segment.
    """
    rng = np.random.default_rng(3)
    head_num, head_dim = 2, 8
    seq_lens = [4, 4]
    total = int(np.sum(seq_lens))
    shape = (total, head_num, head_dim)
    scale = 1.0 / np.sqrt(head_dim)
    query_np = rng.uniform(-1, 1, shape).astype(np.float32)
    key_np = rng.uniform(-1, 1, shape).astype(np.float32)
    value_np = rng.uniform(-1, 1, shape).astype(np.float32)
    cu_seqlens = np.cumsum(seq_lens).tolist()

    def run(sparse_mode):
        return mint.npu.npu_fusion_attention(Tensor(query_np, ms.float16), Tensor(key_np, ms.float16),
                                             Tensor(value_np, ms.float16), head_num, "TND", scale=scale,
                                             actual_seq_qlen=cu_seqlens, actual_seq_kvlen=cu_seqlens,
                                             sparse_mode=sparse_mode)[0]

    attention_out = run(3)

    expected = np.zeros(shape, np.float32)
    start = 0
    for seq_len in seq_lens:
        stop = start + seq_len
        segment_q = query_np[start:stop].transpose(1, 0, 2)
        segment_k = key_np[start:stop].transpose(1, 0, 2)
        segment_v = value_np[start:stop].transpose(1, 0, 2)
        scores = np.matmul(segment_q, np.swapaxes(segment_k, -1, -2)) * scale
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probabilities = np.exp(scores)
        probabilities = probabilities / np.sum(probabilities, axis=-1, keepdims=True)
        expected[start:stop] = np.matmul(probabilities, segment_v).transpose(1, 0, 2)
        start = stop

    assert attention_out.shape == shape and attention_out.dtype == ms.float16
    np.testing.assert_allclose(attention_out.astype(ms.float32).asnumpy(), expected, rtol=2e-3, atol=2e-3)
    # Without an atten_mask the sparse mode is inert, which is what torch_npu does as well.
    np.testing.assert_allclose(attention_out.astype(ms.float32).asnumpy(),
                               run(0).astype(ms.float32).asnumpy(), rtol=2e-3, atol=2e-3)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_fusion_attention_dropout_state():
    """
    Feature: mint.npu.npu_fusion_attention.
    Description: Run with a keep probability below one so the dropout mask has to be generated.
    Expectation: The output stays finite and every call advances the returned random state.
    """
    shape = (1, 2, 8, 8)
    query = Tensor(np.ones(shape, dtype=np.float32), ms.float16)
    states = []
    for _ in range(2):
        attention_out, _, _, _, seed, offset, numels = mint.npu.npu_fusion_attention(
            query, query, query, 2, "BNSD", scale=0.125, keep_prob=0.9)
        assert attention_out.shape == shape and attention_out.dtype == ms.float16
        assert np.all(np.isfinite(attention_out.astype(ms.float32).asnumpy()))
        assert isinstance(seed, int) and isinstance(offset, int) and isinstance(numels, int)
        assert numels == shape[0] * shape[1] * shape[2] * shape[2]
        states.append((seed, offset))
    assert states[0] != states[1]


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_fusion_attention_public_contract():
    """
    Feature: mint.npu.npu_fusion_attention.
    Description: Verify the public import, the argument names and the non-differentiable outputs.
    Expectation: The API follows the torch_npu contract.
    """
    from mindspore.mint.npu import npu_fusion_attention
    assert mint.npu.npu_fusion_attention is npu_fusion_attention
    assert str(inspect.signature(npu_fusion_attention)) == (
        '(query, key, value, head_num, input_layout, pse=None, padding_mask=None, atten_mask=None, scale=1.0, '
        'keep_prob=1.0, pre_tockens=2147483647, next_tockens=2147483647, inner_precise=0, prefix=None, '
        'actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, gen_mask_parallel=True, sync=False, '
        'softmax_layout=\'\', sink=None, dropout_mask=None, seed=0, offset=0)')
    assert 'npu_fusion_attention' in mint.npu.__all__

    shape = (1, 2, 8, 8)
    query = Tensor(np.ones(shape, dtype=np.float32), ms.float16)
    query.requires_grad_()
    previous = _pynative_executor.grad_flag()
    try:
        _pynative_executor.set_grad_flag(True)
        outputs = npu_fusion_attention(query, query, query, 2, "BNSD")
    finally:
        _pynative_executor.set_grad_flag(previous)
    assert outputs[0]._requires_grad  # pylint: disable=protected-access
    for auxiliary in outputs[1:4]:
        assert not auxiliary._requires_grad  # pylint: disable=protected-access
    assert isinstance(outputs[4], int) and isinstance(outputs[5], int) and isinstance(outputs[6], int)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('kwargs', [{"keep_prob": 0.0}, {"keep_prob": 1.5}, {"input_layout": "BSHD"},
                                    {"softmax_layout": "BSH"}, {"sparse_mode": 7}])
def test_npu_fusion_attention_invalid_args(kwargs):
    """
    Feature: mint.npu.npu_fusion_attention.
    Description: Check the argument validation performed by the infer function.
    Expectation: Raise ValueError without launching an unsupported kernel.
    """
    shape = (1, 2, 8, 8)
    query = Tensor(np.ones(shape, dtype=np.float32), ms.float16)
    arguments = {"input_layout": "BNSD", "softmax_layout": ""}
    arguments.update(kwargs)
    with pytest.raises(ValueError):
        mint.npu.npu_fusion_attention(query, query, query, 2, **arguments)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_fusion_attention_rank_layout_mismatch():
    """
    Feature: mint.npu.npu_fusion_attention.
    Description: Reject a 3-D input for the 4-D-only BNSD/BSND layouts before the shape inference reads index 3.
    Expectation: Raise ValueError that names the layout instead of reading the value head dim out of bounds.
    """
    shape = (2, 8, 16)
    rank3 = Tensor(np.ones(shape, dtype=np.float32), ms.float16)
    rank4 = Tensor(np.ones((2, 2, 8, 16), dtype=np.float32), ms.float16)
    for layout in ("BNSD", "BSND"):
        with pytest.raises(ValueError, match="must be 4 when 'input_layout' is 'BNSD' or 'BSND'"):
            mint.npu.npu_fusion_attention(rank3, rank3, rank3, 2, layout)
            # The pyboost pipeline reports infer failures at the next join; force it inside this block.
            _pynative_executor.sync()

    # The guard covers key and value as well; name the offending tensor in the message.
    for args, name in (((rank4, rank3, rank4), "key"), ((rank4, rank4, rank3), "value")):
        with pytest.raises(ValueError, match="the rank of '" + name + "' must be 4"):
            mint.npu.npu_fusion_attention(*args, 2, "BNSD")
            _pynative_executor.sync()
