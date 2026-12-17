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
"""Normal ST for mint.npu.npu_moe_token_unpermute and mint.npu.npu_moe_token_unpermute_grad."""
import inspect
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, mint
from mindspore.mint.npu import npu_moe_token_unpermute, npu_moe_token_unpermute_grad
from tests.mark_utils import arg_mark


@pytest.fixture(autouse=True)
def pynative_context():
    """Select Ascend PyNative execution mode."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")


def reference_unpermute_and_grad(permuted_tokens, sorted_indices, probs, dout):
    """NumPy reference for MoE token unpermute forward and first-order gradients."""
    total_slots, hidden_size = permuted_tokens.shape
    topk = 1 if probs is None else probs.shape[1]
    num_tokens = total_slots // topk
    if num_tokens == 0:
        out = np.zeros((0, hidden_size), dtype=np.float32)
        d_tokens = np.zeros_like(permuted_tokens, dtype=np.float32)
        d_probs = None if probs is None else np.zeros_like(probs, dtype=np.float32)
        return out, d_tokens, d_probs

    gathered = permuted_tokens[sorted_indices].reshape(num_tokens, topk, hidden_size)
    if probs is not None:
        out = np.sum(gathered * probs[:, :, None], axis=1)
        d_gathered = dout[:, None, :] * probs[:, :, None]
        d_probs = np.sum(dout[:, None, :] * gathered, axis=-1)
    else:
        out = np.sum(gathered, axis=1)
        d_gathered = np.repeat(dout[:, None, :], topk, axis=1)
        d_probs = None

    d_tokens = np.zeros_like(permuted_tokens, dtype=np.float32)
    d_tokens[sorted_indices] = d_gathered.reshape(total_slots, hidden_size)
    return out, d_tokens, d_probs


def make_sorted_indices(rng, num_tokens, topk):
    """Generate a valid permutation of [0, num_tokens * topk - 1]."""
    total = num_tokens * topk
    if total == 0:
        return np.empty((0,), dtype=np.int32)
    expert_ids = rng.integers(0, 8, size=(total,), dtype=np.int32)
    order = np.argsort(expert_ids, kind="stable")
    return np.argsort(order, kind="stable").astype(np.int32)


def tolerance_for(token_dtype, probs_dtype=None):
    """Return comparison tolerance for the given MindSpore floating dtypes."""
    dtypes = {token_dtype} if probs_dtype is None else {token_dtype, probs_dtype}
    if ms.bfloat16 in dtypes:
        return 2e-2
    if ms.float16 in dtypes:
        return 3e-3
    return 1e-5


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
def test_npu_moe_token_unpermute_public_exports_and_calling():
    """
    Feature: mint.npu.npu_moe_token_unpermute and mint.npu.npu_moe_token_unpermute_grad public API contract.
    Description: Verify namespace exports, __all__, signature parameters, and positional/keyword/restore_shape calls.
    Expectation: Both import paths expose identical callables and positional/keyword invocations match expected output.
    """
    assert mint.npu.npu_moe_token_unpermute is npu_moe_token_unpermute
    assert mint.npu.npu_moe_token_unpermute_grad is npu_moe_token_unpermute_grad
    assert "npu_moe_token_unpermute" in mint.npu.__all__
    assert "npu_moe_token_unpermute_grad" not in mint.npu.__all__

    fwd_params = list(inspect.signature(npu_moe_token_unpermute).parameters.keys())
    assert fwd_params == ["permuted_tokens", "sorted_indices", "probs", "padded_mode", "restore_shape"]
    grad_params = list(inspect.signature(npu_moe_token_unpermute_grad).parameters.keys())
    assert grad_params == [
        "permuted_tokens",
        "grad_unpermuted_tokens",
        "sorted_indices",
        "probs",
        "padded_mode",
        "restore_shape",
    ]

    pt = Tensor(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], np.float32))
    si = Tensor(np.array([0, 2, 1, 3], np.int32))
    pr = Tensor(np.array([[0.25, 0.75], [0.5, 0.5]], np.float32))

    out_pos = mint.npu.npu_moe_token_unpermute(pt, si, pr, False, None)
    out_kw = npu_moe_token_unpermute(
        permuted_tokens=pt, sorted_indices=si, probs=pr, padded_mode=False, restore_shape=(2, 2)
    )
    out_list_restore = npu_moe_token_unpermute(pt, si, probs=pr, padded_mode=False, restore_shape=[2, 2])
    expected = np.array([[4.0, 5.0], [5.0, 6.0]], dtype=np.float32)
    np.testing.assert_allclose(out_pos.asnumpy(), expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out_kw.asnumpy(), expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out_list_restore.asnumpy(), expected, rtol=1e-5, atol=1e-5)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
@pytest.mark.parametrize("dtype", [ms.float16, ms.bfloat16, ms.float32])
@pytest.mark.parametrize("num_tokens,hidden_size,topk,use_probs", [
    (8, 16, 1, False),
    (8, 16, 1, True),
    (12, 32, 4, True),
])
def test_npu_moe_token_unpermute_forward_and_backward(dtype, num_tokens, hidden_size, topk, use_probs):
    """
    Feature: mint.npu.npu_moe_token_unpermute and mint.npu.npu_moe_token_unpermute_grad numerical accuracy.
    Description: Validate forward output, autograd first-order gradients, and explicit grad API across dtypes and topk.
    Expectation: Outputs and gradients match the NumPy reference in shape, dtype, and numerical values.
    """
    rng = np.random.default_rng(123)
    pt = Tensor(rng.uniform(-1.5, 1.5, (num_tokens * topk, hidden_size)).astype(np.float32), dtype)
    si_np = make_sorted_indices(rng, num_tokens, topk)
    si = Tensor(si_np, ms.int32)
    dout = Tensor(rng.uniform(-1.0, 1.0, (num_tokens, hidden_size)).astype(np.float32), dtype)

    pt_ref = pt.astype(ms.float32).asnumpy()
    dout_ref = dout.astype(ms.float32).asnumpy()
    tol = tolerance_for(dtype)

    if use_probs:
        pr_raw = rng.uniform(0.1, 1.0, (num_tokens, topk)).astype(np.float32)
        pr_raw = pr_raw / np.sum(pr_raw, axis=1, keepdims=True)
        pr = Tensor(pr_raw, dtype)
        pr_ref = pr.astype(ms.float32).asnumpy()
        exp_out, exp_dpt, exp_dpr = reference_unpermute_and_grad(pt_ref, si_np, pr_ref, dout_ref)

        out = mint.npu.npu_moe_token_unpermute(pt, si, probs=pr)
        assert out.shape == (num_tokens, hidden_size) and out.dtype == dtype
        np.testing.assert_allclose(out.astype(ms.float32).asnumpy(), exp_out, rtol=tol, atol=tol)

        def forward_with_probs(x, p):
            return mint.sum(mint.npu.npu_moe_token_unpermute(x, si, probs=p) * dout)

        d_pt_auto, d_pr_auto = ms.grad(forward_with_probs, grad_position=(0, 1))(pt, pr)
        assert d_pt_auto.shape == pt.shape and d_pt_auto.dtype == dtype
        assert d_pr_auto.shape == pr.shape and d_pr_auto.dtype == dtype
        np.testing.assert_allclose(d_pt_auto.astype(ms.float32).asnumpy(), exp_dpt, rtol=tol, atol=tol)
        np.testing.assert_allclose(d_pr_auto.astype(ms.float32).asnumpy(), exp_dpr, rtol=tol, atol=tol)

        d_pt_api, d_pr_api = mint.npu.npu_moe_token_unpermute_grad(pt, dout, si, probs=pr)
        assert d_pt_api.shape == pt.shape and d_pt_api.dtype == dtype
        assert d_pr_api.shape == pr.shape and d_pr_api.dtype == dtype
        np.testing.assert_allclose(d_pt_api.astype(ms.float32).asnumpy(), exp_dpt, rtol=tol, atol=tol)
        np.testing.assert_allclose(d_pr_api.astype(ms.float32).asnumpy(), exp_dpr, rtol=tol, atol=tol)
    else:
        exp_out, exp_dpt, _ = reference_unpermute_and_grad(pt_ref, si_np, None, dout_ref)
        out = mint.npu.npu_moe_token_unpermute(pt, si, probs=None)
        assert out.shape == (num_tokens, hidden_size) and out.dtype == dtype
        np.testing.assert_allclose(out.astype(ms.float32).asnumpy(), exp_out, rtol=tol, atol=tol)

        def forward_no_probs(x):
            return mint.sum(mint.npu.npu_moe_token_unpermute(x, si) * dout)

        d_pt_auto = ms.grad(forward_no_probs, grad_position=0)(pt)
        assert d_pt_auto.shape == pt.shape and d_pt_auto.dtype == dtype
        np.testing.assert_allclose(d_pt_auto.astype(ms.float32).asnumpy(), exp_dpt, rtol=tol, atol=tol)

        d_pt_api, d_pr_api = mint.npu.npu_moe_token_unpermute_grad(pt, dout, si, probs=None)
        assert d_pt_api.shape == pt.shape and d_pt_api.dtype == dtype
        assert d_pr_api.shape == () and d_pr_api.dtype == dtype
        np.testing.assert_allclose(d_pt_api.astype(ms.float32).asnumpy(), exp_dpt, rtol=tol, atol=tol)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
@pytest.mark.parametrize("token_dtype,probs_dtype", [
    (ms.bfloat16, ms.float32),
    (ms.float16, ms.float32),
    (ms.float32, ms.float16),
    (ms.float16, ms.bfloat16),
])
def test_npu_moe_token_unpermute_mixed_dtype(token_dtype, probs_dtype):
    """
    Feature: Mixed-precision probs support in npu_moe_token_unpermute and npu_moe_token_unpermute_grad.
    Description: Test different floating-point dtypes between permuted_tokens and probs in forward and backward.
    Expectation: Output dtype matches permuted_tokens, and each gradient preserves its corresponding input dtype.
    """
    rng = np.random.default_rng(77)
    num_tokens, hidden_size, topk = 8, 24, 4
    pt = Tensor(rng.uniform(-1.0, 1.0, (num_tokens * topk, hidden_size)).astype(np.float32), token_dtype)
    si_np = make_sorted_indices(rng, num_tokens, topk)
    si = Tensor(si_np, ms.int32)
    pr = Tensor(rng.uniform(0.1, 0.9, (num_tokens, topk)).astype(np.float32), probs_dtype)
    dout = Tensor(rng.uniform(-0.5, 0.5, (num_tokens, hidden_size)).astype(np.float32), token_dtype)

    exp_out, exp_dpt, exp_dpr = reference_unpermute_and_grad(
        pt.astype(ms.float32).asnumpy(),
        si_np,
        pr.astype(ms.float32).asnumpy(),
        dout.astype(ms.float32).asnumpy(),
    )
    tol = tolerance_for(token_dtype, probs_dtype)

    out = mint.npu.npu_moe_token_unpermute(pt, si, probs=pr)
    assert out.dtype == token_dtype and out.shape == (num_tokens, hidden_size)
    np.testing.assert_allclose(out.astype(ms.float32).asnumpy(), exp_out, rtol=tol, atol=tol)

    def loss_fn(x, p):
        return mint.sum(mint.npu.npu_moe_token_unpermute(x, si, probs=p).astype(ms.float32) * dout.astype(ms.float32))

    d_pt, d_pr = ms.grad(loss_fn, grad_position=(0, 1))(pt, pr)
    assert d_pt.dtype == token_dtype and d_pt.shape == pt.shape
    assert d_pr.dtype == probs_dtype and d_pr.shape == pr.shape
    np.testing.assert_allclose(d_pt.astype(ms.float32).asnumpy(), exp_dpt, rtol=tol, atol=tol)
    np.testing.assert_allclose(d_pr.astype(ms.float32).asnumpy(), exp_dpr, rtol=tol, atol=tol)

    d_pt_direct, d_pr_direct = mint.npu.npu_moe_token_unpermute_grad(pt, dout, si, probs=pr)
    assert d_pt_direct.dtype == token_dtype and d_pr_direct.dtype == probs_dtype
    np.testing.assert_allclose(d_pt_direct.astype(ms.float32).asnumpy(), exp_dpt, rtol=tol, atol=tol)
    np.testing.assert_allclose(d_pr_direct.astype(ms.float32).asnumpy(), exp_dpr, rtol=tol, atol=tol)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
def test_npu_moe_token_unpermute_zero_tokens_and_non_contiguous():
    """
    Feature: Edge cases (zero-token input and non-contiguous tensors) for npu_moe_token_unpermute.
    Description: Verify (0, H) forward/autograd with and without probs, and transposed/sliced non-contiguous inputs.
    Expectation: Zero-token calls return empty outputs/gradients; non-contiguous inputs match contiguous reference.
    """
    pt_empty = Tensor(np.empty((0, 8), np.float32), ms.bfloat16)
    si_empty = Tensor(np.empty((0,), np.int32), ms.int32)
    out_empty = mint.npu.npu_moe_token_unpermute(pt_empty, si_empty)
    assert out_empty.shape == (0, 8) and out_empty.dtype == ms.bfloat16

    d_pt_empty = ms.grad(lambda x: mint.sum(mint.npu.npu_moe_token_unpermute(x, si_empty)))(pt_empty)
    assert d_pt_empty.shape == (0, 8) and d_pt_empty.dtype == ms.bfloat16

    pr_empty = Tensor(np.empty((0, 2), np.float32), ms.float32)
    out_empty_p = mint.npu.npu_moe_token_unpermute(pt_empty, si_empty, probs=pr_empty)
    assert out_empty_p.shape == (0, 8) and out_empty_p.dtype == ms.bfloat16
    d_pt_ep, d_pr_ep = ms.grad(
        lambda x, p: mint.sum(mint.npu.npu_moe_token_unpermute(x, si_empty, probs=p)), grad_position=(0, 1)
    )(pt_empty, pr_empty)
    assert d_pt_ep.shape == (0, 8) and d_pt_ep.dtype == ms.bfloat16
    assert d_pr_ep.shape == (0, 2) and d_pr_ep.dtype == ms.float32

    rng = np.random.default_rng(99)
    pt_base = Tensor(rng.uniform(-1.0, 1.0, (16, 6)).astype(np.float32))
    pt_nc = mint.transpose(pt_base, 0, 1)  # (6, 16) non-contiguous
    si_np = make_sorted_indices(rng, 3, 2)
    si_full = Tensor(np.stack([si_np, np.arange(6, dtype=np.int32)], axis=1), ms.int32)
    si_nc = si_full[:, 0]  # (6,) non-contiguous
    pr_base = Tensor(rng.uniform(0.1, 0.9, (2, 3)).astype(np.float32))
    pr_nc = mint.transpose(pr_base, 0, 1)  # (3, 2) non-contiguous
    dout = Tensor(rng.uniform(-1.0, 1.0, (3, 16)).astype(np.float32))

    exp_out, exp_dpt, exp_dpr = reference_unpermute_and_grad(
        pt_nc.asnumpy(), si_np, pr_nc.asnumpy(), dout.asnumpy()
    )
    out_nc = mint.npu.npu_moe_token_unpermute(pt_nc, si_nc, probs=pr_nc)
    np.testing.assert_allclose(out_nc.asnumpy(), exp_out, rtol=1e-5, atol=1e-5)

    d_pt_nc, d_pr_nc = ms.grad(
        lambda x, p: mint.sum(mint.npu.npu_moe_token_unpermute(x, si_nc, probs=p) * dout), grad_position=(0, 1)
    )(pt_nc, pr_nc)
    np.testing.assert_allclose(d_pt_nc.asnumpy(), exp_dpt, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(d_pr_nc.asnumpy(), exp_dpr, rtol=1e-5, atol=1e-5)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", mem_peak=1024)
def test_npu_moe_token_unpermute_invalid_inputs():
    """
    Feature: Exception contracts for mint.npu.npu_moe_token_unpermute and mint.npu.npu_moe_token_unpermute_grad.
    Description: Check rejection of unsupported dtypes, invalid tensor ranks, topk<=0, padded_mode=True, and non-Tensor.
    Expectation: Raise TypeError or ValueError consistently before kernel execution.
    """
    pt_valid = Tensor(np.ones((4, 2), np.float16))
    dy_valid = Tensor(np.ones((4, 2), np.float16))
    si_valid = Tensor(np.array([0, 1, 2, 3], np.int32))
    ms.runtime.synchronize()

    with pytest.raises(TypeError):
        mint.npu.npu_moe_token_unpermute(Tensor(np.ones((4, 2), np.float64)), si_valid)
        ms.runtime.synchronize()

    with pytest.raises(TypeError):
        mint.npu.npu_moe_token_unpermute(Tensor(np.ones((4, 2), np.int32)), si_valid)
        ms.runtime.synchronize()

    with pytest.raises(TypeError):
        mint.npu.npu_moe_token_unpermute(pt_valid, Tensor(np.array([0, 1, 2, 3], np.int64)))
        ms.runtime.synchronize()

    with pytest.raises(TypeError):
        mint.npu.npu_moe_token_unpermute(pt_valid, si_valid, probs=Tensor(np.ones((2, 2), np.float64)))
        ms.runtime.synchronize()

    with pytest.raises(TypeError):
        mint.npu.npu_moe_token_unpermute([[1.0, 2.0]], si_valid)
        ms.runtime.synchronize()

    with pytest.raises(ValueError):
        mint.npu.npu_moe_token_unpermute(Tensor(np.ones((4,), np.float16)), si_valid)
        ms.runtime.synchronize()

    with pytest.raises(ValueError):
        mint.npu.npu_moe_token_unpermute(pt_valid, Tensor(np.zeros((2, 2), np.int32)))
        ms.runtime.synchronize()

    with pytest.raises(ValueError):
        mint.npu.npu_moe_token_unpermute(pt_valid, si_valid, probs=Tensor(np.ones((4,), np.float16)))
        ms.runtime.synchronize()

    with pytest.raises(ValueError):
        mint.npu.npu_moe_token_unpermute(
            Tensor(np.empty((0, 2), np.float16)),
            Tensor(np.empty((0,), np.int32)),
            probs=Tensor(np.empty((2, 0), np.float16)),
        )
        ms.runtime.synchronize()

    with pytest.raises(ValueError):
        mint.npu.npu_moe_token_unpermute(pt_valid, si_valid, padded_mode=True)
        ms.runtime.synchronize()

    with pytest.raises(TypeError):
        mint.npu.npu_moe_token_unpermute_grad(pt_valid, dy_valid, Tensor(np.array([0, 1, 2, 3], np.int64)))
        ms.runtime.synchronize()

    with pytest.raises(ValueError):
        mint.npu.npu_moe_token_unpermute_grad(Tensor(np.ones((4,), np.float16)), dy_valid, si_valid)
        ms.runtime.synchronize()

    with pytest.raises(ValueError):
        mint.npu.npu_moe_token_unpermute_grad(pt_valid, dy_valid, si_valid, padded_mode=True)
        ms.runtime.synchronize()
