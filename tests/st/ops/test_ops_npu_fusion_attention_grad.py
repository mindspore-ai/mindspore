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
"""Tests for the standalone Ascend fused attention gradient API."""
import inspect

import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, mint
from mindspore._c_expression import MSContext
from tests.mark_utils import arg_mark


@pytest.fixture(autouse=True)
def pynative_context():
    """Use the execution mode supported by the new API."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")


def reference_grad(query, key, value, dy, scale, pse=None):
    """Analytic first-order gradients for plain softmax attention in BNSD layout."""
    scores = np.matmul(query, np.swapaxes(key, -1, -2))
    if pse is not None:
        scores = scores + pse
    scores = scores * scale
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probabilities = np.exp(scores)
    probabilities = probabilities / np.sum(probabilities, axis=-1, keepdims=True)
    dprobabilities = np.matmul(dy, np.swapaxes(value, -1, -2))
    dscores = probabilities * (dprobabilities -
                               np.sum(dprobabilities * probabilities, axis=-1, keepdims=True))
    dquery = np.matmul(dscores, key) * scale
    dkey = np.matmul(np.swapaxes(dscores, -1, -2), query) * scale
    dvalue = np.matmul(np.swapaxes(probabilities, -1, -2), dy)
    return dquery, dkey, dvalue


def _inputs(dtype, shape=(1, 2, 8, 8), seed=42):
    rng = np.random.default_rng(seed)
    query = rng.uniform(-1, 1, shape).astype(np.float32)
    key = rng.uniform(-1, 1, shape).astype(np.float32)
    value = rng.uniform(-1, 1, shape).astype(np.float32)
    dy = rng.uniform(-1, 1, shape).astype(np.float32)
    return ([Tensor(x, dtype) for x in (query, key, value, dy)],
            (query, key, value, dy))



def _sink_case():
    """Build matching forward statistics and gradients for a single extra logit per head."""
    shape = (1, 2, 8, 8)
    q, k, v, dy = [(np.random.default_rng(i).integers(-3, 4, size=shape) / 8).astype(np.float32)
                   for i in range(100, 104)]
    sink = np.array([0.1, -0.2], np.float32)
    scores = (q @ k.swapaxes(-1, -2)) * 0.5
    extra = np.broadcast_to(sink[None, :, None, None], shape[:-1] + (1,))
    logits = np.concatenate((scores, extra), axis=-1)
    maximum = logits.max(axis=-1, keepdims=True)
    weights = np.exp(logits - maximum)
    denominator = weights.sum(axis=-1, keepdims=True)
    p = weights[..., :-1] / denominator
    out = p @ v
    delta = (dy * out).sum(axis=-1, keepdims=True)
    ds = p * (dy @ v.swapaxes(-1, -2) - delta)
    dsink = (-(weights[..., -1:] / denominator) * delta).sum(axis=(0, 2, 3))
    expected = (0.5 * (ds @ k), 0.5 * (ds.swapaxes(-1, -2) @ q), p.swapaxes(-1, -2) @ dy, dsink)
    return (q, k, v, dy, sink), (out, maximum.repeat(8, -1), denominator.repeat(8, -1)), expected


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_fusion_attention_grad_sink():
    """
    Feature: Explicit fused attention gradients for a nonzero sink per head on Ascend 950.
    Description: Use matching forward statistics so the test does not depend on a separate forward kernel.
    Expectation: Gradients for query, key, value and sink agree with the analytic reference.
    """
    if "950" not in MSContext.get_instance().get_ascend_soc_version().lower():
        pytest.skip("This test exercises the Ascend 950 GradV4 sink input.")
    (q, k, v, dy, sink), (out, maximum, denominator), expected = _sink_case()
    inputs = [Tensor(data, ms.float16) for data in (q, k, v, dy)]
    dq, dk, dv, dpse, dsink = mint.npu.npu_fusion_attention_grad(
        *inputs, 2, "BNSD", sink=Tensor(sink), scale_value=0.5, attention_in=Tensor(out, ms.float16),
        softmax_max=Tensor(maximum), softmax_sum=Tensor(denominator))
    assert dpse is None and dsink.dtype == ms.float32 and dsink.shape == (2,)
    for actual, ref in zip((dq, dk, dv, dsink), expected):
        assert actual.shape == ref.shape
        np.testing.assert_allclose(actual.asnumpy(), ref, rtol=3e-3, atol=3e-3)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.float16, ms.bfloat16])
def test_npu_fusion_attention_grad_bnsd(dtype):
    """
    Feature: mint.npu.npu_fusion_attention_grad.
    Description: Compute explicit gradients for BNSD fp16 and bf16 inputs using forward auxiliary outputs.
    Expectation: Return dquery/dkey/dvalue matching the analytic reference, dpse is None and dsink is empty.
    """
    tensors, (query_np, key_np, value_np, dy_np) = _inputs(dtype)
    query, key, value, dy = tensors
    scale = 0.5
    attention_out, softmax_max, softmax_sum, _, _, _, _ = mint.npu.npu_fusion_attention(
        query, key, value, 2, "BNSD", scale=scale)
    outputs = mint.npu.npu_fusion_attention_grad(
        query, key, value, dy, 2, "BNSD", softmax_max=softmax_max, softmax_sum=softmax_sum,
        attention_in=attention_out, scale_value=scale)
    assert len(outputs) == 5
    dquery, dkey, dvalue, dpse, dsink = outputs
    expected = reference_grad(query_np, key_np, value_np, dy_np, scale)
    tol = 2e-2 if dtype == ms.bfloat16 else 3e-3
    for actual, expect in zip((dquery, dkey, dvalue), expected):
        assert actual.shape == query.shape and actual.dtype == dtype
        np.testing.assert_allclose(actual.astype(ms.float32).asnumpy(), expect, rtol=tol, atol=tol)
    assert dpse is None
    assert dsink.shape == (0,) and dsink.dtype == ms.float32


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_fusion_attention_grad_pse():
    """
    Feature: mint.npu.npu_fusion_attention_grad with pse.
    Description: Provide a pse tensor and its forward auxiliary outputs.
    Expectation: dquery/dkey/dvalue match the reference; dpse is a tensor shaped like pse.
    """
    tensors, (query_np, key_np, value_np, dy_np) = _inputs(ms.float16, seed=7)
    query, key, value, dy = tensors
    rng = np.random.default_rng(17)
    pse_np = rng.uniform(-1, 1, query_np.shape).astype(np.float32)
    pse = Tensor(pse_np, ms.float16)
    scale = 0.5
    attention_out, softmax_max, softmax_sum, _, _, _, _ = mint.npu.npu_fusion_attention(
        query, key, value, 2, "BNSD", pse=pse, scale=scale)
    dquery, dkey, dvalue, dpse, dsink = mint.npu.npu_fusion_attention_grad(
        query, key, value, dy, 2, "BNSD", pse=pse, softmax_max=softmax_max, softmax_sum=softmax_sum,
        attention_in=attention_out, scale_value=scale)
    expected = reference_grad(query_np, key_np, value_np, dy_np, scale, pse=pse_np)
    for actual, expect in zip((dquery, dkey, dvalue), expected):
        np.testing.assert_allclose(actual.astype(ms.float32).asnumpy(), expect, rtol=3e-3, atol=3e-3)
    assert dpse is not None and dpse.shape == pse.shape and dpse.dtype == ms.float16
    assert dsink.shape == (0,) and dsink.dtype == ms.float32


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_fusion_attention_grad_export_and_signature():
    """
    Feature: Public export and signature of mint.npu.npu_fusion_attention_grad.
    Description: Inspect the exported function signature and default int dropout-state arguments.
    Expectation: Signature matches torch_npu 2.13.0 and the function is importable from mindspore.mint.npu.
    """
    from mindspore.mint.npu import npu_fusion_attention_grad  # pylint: disable=import-outside-toplevel
    assert mint.npu.npu_fusion_attention_grad is npu_fusion_attention_grad
    assert str(inspect.signature(npu_fusion_attention_grad)) == (
        "(query, key, value, dy, head_num, input_layout, *, pse=None, padding_mask=None, atten_mask=None, "
        "softmax_max=None, softmax_sum=None, softmax_in=None, attention_in=None, scale_value=1.0, keep_prob=1.0, "
        "pre_tockens=2147483647, next_tockens=2147483647, inner_precise=0, seed=0, offset=0, numels=0, prefix=None, "
        "actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, gen_mask_parallel=True, sync=False, "
        "softmax_layout='', sink=None)")
    assert npu_fusion_attention_grad.__doc__


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('kwargs,expected', [
    ({'keep_prob': 0.0}, ValueError),
    ({'keep_prob': 1.1}, ValueError),
    ({'input_layout': 'BAD'}, ValueError),
    ({'sparse_mode': 7}, ValueError),
    ({'head_num': 0}, ValueError),
])
def test_npu_fusion_attention_grad_rejected_options(kwargs, expected):
    """
    Feature: npu_fusion_attention_grad option validation.
    Description: Supply an invalid keep_prob, input_layout, sparse_mode or head_num.
    Expectation: The call is rejected by inference before executing the kernel.
    """
    tensors, _ = _inputs(ms.float16)
    query, key, value, dy = tensors
    attention_out, softmax_max, softmax_sum, _, _, _, _ = mint.npu.npu_fusion_attention(
        query, key, value, 2, "BNSD", scale=0.5)
    call = {'softmax_max': softmax_max, 'softmax_sum': softmax_sum, 'attention_in': attention_out,
            'scale_value': 0.5}
    call.update(kwargs)
    head_num = call.pop('head_num', 2)
    input_layout = call.pop('input_layout', 'BNSD')
    with pytest.raises(expected):
        mint.npu.npu_fusion_attention_grad(query, key, value, dy, head_num, input_layout, **call)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_fusion_attention_grad_rejects_rank2_query():
    """
    Feature: npu_fusion_attention_grad rank validation.
    Description: Reshape query to a 2-D tensor while keeping valid forward auxiliary outputs.
    Expectation: Infer raises ValueError because query must be 3-D or 4-D.
    """
    tensors, _ = _inputs(ms.float16)
    query, key, value, dy = tensors
    attention_out, softmax_max, softmax_sum, _, _, _, _ = mint.npu.npu_fusion_attention(
        query, key, value, 2, "BNSD", scale=0.5)
    query_2d = query.reshape((2, 64))
    with pytest.raises(ValueError):
        mint.npu.npu_fusion_attention_grad(query_2d, key, value, dy, 2, "BNSD",
                                           softmax_max=softmax_max, softmax_sum=softmax_sum,
                                           attention_in=attention_out, scale_value=0.5)
        ms.runtime.synchronize()
