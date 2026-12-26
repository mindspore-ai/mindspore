"""MSAdapter BwdDhu contract and terminal-gradient tests on the real DUT.

The numerical cases reimplement the analytic construction of the vendored
upstream ``test_dht.py`` (all-zero q/w/dO/dv/gate plus a one-hot k, so dht
propagates exactly): they keep that test's own standard, an exact
``rtol=0``/``atol=0`` comparison, and do not use an ATK or CPU tolerance.
"""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from tests.mark_utils import arg_mark

EXPECTED_SIGNATURE = (
    "(q, k, w, d_o, dv, scale, chunk_size, *, g=None, gK=None, h0=None, dht=None, "
    "cu_seqlens=None, chunk_indices=None, use_exp2=False, transpose_state_layout=False)")


def _digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


@pytest.fixture(name="runtime_report", scope="session")
def _runtime_report():
    """Write provenance beside the JUnit path the host gave us; no shared conftest change.

    The name follows the JUnit file rather than a fixed ``runtime-report.json``:
    this module backs two separate host categories (contract and numerical) in
    the same attempt directory, and a shared name would let the second category's
    report overwrite the first category's bytes. The receipt stores one report
    per category, so each must keep the provenance of its own run.
    """
    junit = None
    for index, value in enumerate(sys.argv):
        if value.startswith("--junitxml="):
            junit = Path(value.split("=", 1)[1])
        elif value == "--junitxml" and index + 1 < len(sys.argv):
            junit = Path(sys.argv[index + 1])
        else:
            continue
        break
    if junit is None:
        return None
    return str(junit.with_name("runtime-" + junit.stem + ".json"))


@pytest.fixture(name="dut", scope="session")
def _dut(runtime_report):
    """Initialize the adapter, load the shared bridge and record what was loaded."""
    import mindspore as ms
    import msadapter as torch
    from mindspore.msa_thirdparty._extension import load_extension
    from fla_npu.ops.ascendc import chunk_gated_delta_rule_bwd_dhu as operator

    ms.set_context(mode=ms.PYNATIVE_MODE)
    device = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device)
    extension = load_extension()
    # The package re-exports the function under its submodule's name, so plain
    # attribute access yields the function. Resolve the defining module through
    # sys.modules (already imported by the package) instead of re-importing it,
    # which would overwrite the package attribute with the module object.
    api = Path(sys.modules[operator.__module__].__file__).resolve()
    if runtime_report:
        Path(runtime_report).write_text(json.dumps({
            "api": str(api), "api_sha256": _digest(api), "python": os.environ.get("PYTHON", ""),
            "mindspore": ms.__file__, "extension": str(Path(extension.__file__).resolve()),
            "extension_sha256": _digest(extension.__file__), "device": device,
            "device_type": "npu"}, indent=2) + "\n", encoding="utf-8")
    return ms, torch, operator


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=296.0)
def test_chunk_gated_delta_rule_bwd_dhu_contract(dut):
    """
    Feature: BwdDhu public contract.
    Description: Check the two import aliases, the published signature and the documented validation errors.
    Expectation: Aliases match, the signature is exact and invalid gate/chunk combinations raise RuntimeError.
    """
    import inspect
    ms, torch, operator = dut
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_bwd_dhu

    assert operator is npu_chunk_gated_delta_rule_bwd_dhu
    assert str(inspect.signature(operator)) == EXPECTED_SIGNATURE

    q = torch.zeros((1, 2, 64, 128), dtype=torch.bfloat16).npu()
    w = torch.zeros((1, 2, 64, 128), dtype=torch.bfloat16).npu()
    o = torch.zeros((1, 2, 64, 128), dtype=torch.bfloat16).npu()
    gate = torch.zeros((1, 2, 64), dtype=torch.float32).npu()
    key_gate = torch.zeros((1, 2, 64, 128), dtype=torch.bfloat16).npu()

    ms.runtime.synchronize()
    with pytest.raises(RuntimeError, match="exactly one of g and gK"):
        operator(q, q, w, o, o, 0.088, 64)
        # PyNative reports the rejected launch at the next dispatch boundary;
        # without this the deferred error leaks into the following test.
        ms.runtime.synchronize()
    with pytest.raises(RuntimeError, match="exactly one of g and gK"):
        operator(q, q, w, o, o, 0.088, 64, g=gate, gK=key_gate)
        ms.runtime.synchronize()
    with pytest.raises(RuntimeError, match="use_exp2 must be true"):
        operator(q, q, w, o, o, 0.088, 64, gK=key_gate)
        ms.runtime.synchronize()
    with pytest.raises(RuntimeError, match="chunk_size must be 64 or 128"):
        operator(q, q, w, o, o, 0.088, 32, g=gate)
        ms.runtime.synchronize()
    # cu_seqlens without chunk_indices is rejected by the operator, matching the
    # upstream public API (real torch_npu returns 161002 "must be provided together").
    with pytest.raises(RuntimeError, match="cu_seqlens and chunk_indices must be provided together"):
        operator(q, q, w, o, o, 0.088, 64, g=gate, cu_seqlens=ms.Tensor([0, 64], ms.int64))
        ms.runtime.synchronize()

    dh, dh0, dv2 = operator(q, q, w, o, o, 0.088, 64, g=gate)
    assert dh0 is None
    assert tuple(dh.shape) == (1, 1, 2, 128, 128)
    assert tuple(dv2.shape) == (1, 2, 64, 128)
    assert dh.dtype == ms.bfloat16 and dv2.dtype == ms.bfloat16
    assert dh.device.type == "npu" and dh.device.index == int(os.environ.get("DEVICE_ID", "0"))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=392.0)
@pytest.mark.parametrize("dtype,v_dim,varlen,v_first,chunk_size",
                         [(np.float16, 128, False, False, 64),
                          (np.float32, 256, False, True, 64),
                          (np.float16, 128, True, False, 64)])
def test_chunk_gated_delta_rule_bwd_dhu_terminal_gradient(dut, dtype, v_dim, varlen, v_first, chunk_size):
    """
    Feature: Exact terminal-gradient propagation through dht.
    Description: Run the vendored upstream analytic construction (zero gates and one-hot k) on the DUT.
    Expectation: dh, dh0 and dv2 match the analytic values exactly, as upstream test_dht asserts.
    """
    ms, torch, operator = dut
    hk, hv, k_dim, seq_count = 2, 6, 128, 3
    low = torch.float16 if dtype is np.float16 else torch.bfloat16
    lengths = [chunk_size + 1 + (index % 3) for index in range(seq_count)]
    if not varlen:
        lengths = [lengths[0]] * seq_count
    batch = 1 if varlen else seq_count
    tokens = sum(lengths) if varlen else lengths[0]

    # Build every input in NumPy: the values are binary fractions, so the
    # low-precision casts are exact and no device-side indexing is involved.
    q_np = np.zeros((batch, hk, tokens, k_dim), np.float32)
    k_np = np.zeros_like(q_np)
    token_rows = np.arange(tokens)
    for head in range(hk):
        k_np[:, head, token_rows, (token_rows * 3 + head * 7) % k_dim] = (head + 1) / 8.0
    w_np = np.zeros((batch, hv, tokens, k_dim), np.float32)
    d_o_np = np.zeros((batch, hv, tokens, v_dim), np.float32)
    dv_np = np.zeros_like(d_o_np)
    q = ms.Tensor(q_np, ms.float32).astype(low).npu()
    k = ms.Tensor(k_np, ms.float32).astype(low).npu()
    w = ms.Tensor(w_np, ms.float32).astype(low).npu()
    d_o = ms.Tensor(d_o_np, ms.float32).astype(low).npu()
    dv = ms.Tensor(dv_np, ms.float32).astype(low).npu()

    n, h, r, c = np.meshgrid(np.arange(seq_count), np.arange(hv), np.arange(k_dim),
                             np.arange(v_dim), indexing="ij")
    # Every value is a multiple of 1/16 in [-0.5, 0.5], exact in FP16 and BF16.
    state = (((n * 3 + h * 5 + r + c * 3) % 17) - 8).astype(np.float32) / 16.0
    boundary = state.transpose(0, 1, 3, 2) if v_first else state
    gate = torch.zeros((batch, hv, tokens), dtype=torch.float32).npu()

    cu, ci = [0], []
    for sequence, length in enumerate(lengths):
        cu.append(cu[-1] + length)
        for chunk in range((length + chunk_size - 1) // chunk_size):
            ci.extend((sequence, chunk))
    cu_tensor = ms.Tensor(cu, ms.int64)
    ci_tensor = ms.Tensor(ci, ms.int64)
    tail = boundary.astype(np.float32)
    h0 = ms.Tensor(tail, ms.float32).astype(low).npu()
    dht = ms.Tensor(tail, ms.float32).astype(low).npu()

    dh, dh0, dv2 = operator(
        q, k, w, d_o, dv, 1.0, chunk_size,
        g=gate, h0=h0, dht=dht,
        cu_seqlens=cu_tensor if varlen else None,
        chunk_indices=ci_tensor if varlen else None,
        transpose_state_layout=v_first,
    )
    dh_np = dh.astype(ms.float32).asnumpy()
    dh0_np = dh0.astype(ms.float32).asnumpy()
    dv2_np = dv2.astype(ms.float32).asnumpy()
    assert tuple(dh.shape) == (batch, len(ci) // 2 if varlen else (tokens + chunk_size - 1) // chunk_size,
                               hv, k_dim, v_dim)

    expected_dh = np.zeros(dh_np.shape, np.float32)
    expected_dv2 = np.zeros(dv2_np.shape, np.float32)
    chunk_base = 0
    for sequence, length in enumerate(lengths):
        b = 0 if varlen else sequence
        bos = cu[sequence] if varlen else 0
        chunks = (length + chunk_size - 1) // chunk_size
        if varlen:
            expected_dh[0, chunk_base:chunk_base + chunks] = state[sequence]
        else:
            expected_dh[sequence] = state[sequence]
        for head in range(hv):
            key_head = head // (hv // hk)
            token_rows = (np.arange(bos, bos + length) * 3 + key_head * 7) % k_dim
            expected_dv2[b, head, bos:bos + length] = state[sequence, head, token_rows] * ((key_head + 1) / 8.0)
        chunk_base += chunks

    # The upstream test's own standard for this analytic construction is exact equality.
    np.testing.assert_array_equal(dh_np, expected_dh)
    np.testing.assert_array_equal(dh0_np, tail)
    np.testing.assert_array_equal(dv2_np, expected_dv2)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=304.0)
def test_chunk_gated_delta_rule_bwd_dhu_noncontiguous_inputs(dut):
    """
    Feature: Strided (non-contiguous) input descriptors.
    Description: Pass every tensor as an every-other-element view over a padded BF16 buffer.
    Expectation: The bridge declares the full backing extent, so the operator runs and matches the
        same values copied into fresh contiguous tensors, as real torch_npu does for the same view.
    """
    ms, torch, operator = dut
    hk, hv, tokens, k_dim, v_dim = 2, 4, 96, 128, 128
    rng = np.random.default_rng(20261203)
    dense = {name: rng.standard_normal(shape).astype(np.float32)
             for name, shape in (("q", (1, hk, tokens, k_dim)), ("k", (1, hk, tokens, k_dim)),
                                 ("w", (1, hv, tokens, k_dim)), ("d_o", (1, hv, tokens, v_dim)),
                                 ("dv", (1, hv, tokens, v_dim)))}
    gate_np = rng.standard_normal((1, hv, tokens)).astype(np.float32)

    def padded_view(array, axis):
        """Place `array` on every other slot of a doubled axis, then slice it back out."""
        shape = list(array.shape)
        shape[axis] *= 2
        padded = np.zeros(shape, np.float32)
        index = [slice(None)] * array.ndim
        index[axis] = slice(None, None, 2)
        padded[tuple(index)] = array
        tensor = ms.Tensor(padded, ms.float32).astype(ms.bfloat16).npu()
        return tensor[tuple(index)]

    views = {name: padded_view(value, 3) for name, value in dense.items()}
    assert all(not tensor.is_contiguous() for tensor in views.values())
    gate = torch.from_numpy(gate_np).npu()
    contiguous = {name: ms.Tensor(value, ms.float32).astype(ms.bfloat16).npu() for name, value in dense.items()}

    ms.runtime.synchronize()
    strided = operator(views["q"], views["k"], views["w"], views["d_o"], views["dv"], 1.0 / np.sqrt(k_dim), 64, g=gate)
    packed = operator(contiguous["q"], contiguous["k"], contiguous["w"], contiguous["d_o"], contiguous["dv"],
                      1.0 / np.sqrt(k_dim), 64, g=gate)
    ms.runtime.synchronize()
    assert tuple(strided[0].shape) == (1, 2, hv, k_dim, v_dim)
    assert strided[1] is None and packed[1] is None  # no h0, so no initial-state gradient
    for actual, expected in ((strided[0], packed[0]), (strided[2], packed[2])):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        np.testing.assert_array_equal(actual.astype(ms.float32).asnumpy(), expected.astype(ms.float32).asnumpy())
