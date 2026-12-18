"""Real OPP tests: chunk-local states h, v_new and the optional final state."""

import inspect
import os

import numpy as np
import pytest

from tests.mark_utils import arg_mark


CHUNK = 64
KEY = VALUE = 128
CASES = [(mode, gate_dtype, state_dtype, state_v_first, use_exp2, varlen)
         for mode in ("g", "gk")
         for gate_dtype in ("bf16", "fp32")
         for state_dtype in ("none", "bf16", "fp32")
         for state_v_first in (False, True)
         for use_exp2 in (False, True)
         for varlen in (False, True)]


def _bf16(values):
    """Round FP32 values to BF16 bit patterns without importing a framework."""
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def _exp(values, use_exp2):
    return np.exp2(values) if use_exp2 else np.exp(values)


def _spans(batch, tokens, cu):
    """Per-(physical batch, sequence) token spans, as the OPP walks them."""
    if cu is None:
        return [(physical, 0, tokens) for physical in range(batch)]
    return [(0, begin, end) for begin, end in zip(cu, cu[1:])]


def _reference(arrays, attrs, output_final_state):
    """Independent recurrence over the exact arrays handed to the OPP."""
    k, w, u = arrays["k"], arrays["w"], arrays["u"]
    g, gk = arrays.get("g"), arrays.get("gk")
    cu, use_exp2, state_v_first = attrs["cu_seqlens"], attrs["use_exp2"], attrs["state_v_first"]
    batch, _, tokens, _ = k.shape
    heads = u.shape[1]
    spans = _spans(batch, tokens, cu)
    sequences = len(cu) - 1 if cu else batch
    state_np = np.float32
    total_chunks = sum((end - begin + CHUNK - 1) // CHUNK for _, begin, end in spans)

    h_logical = np.zeros((batch, total_chunks, heads, KEY, VALUE), dtype=np.float32)
    v_new = np.zeros((batch, heads, tokens, VALUE), dtype=np.float32)
    state_logical = np.zeros((sequences, heads, KEY, VALUE), dtype=np.float32)
    initial = arrays.get("initial_state")
    global_chunk = 0
    for sequence, (physical, begin, end) in enumerate(spans):
        for head in range(heads):
            if initial is None:
                state = np.zeros((KEY, VALUE), dtype=np.float32)
            else:
                # Physical [V, K] input, logical [K, V] recurrence.
                physical_state = np.asarray(initial[sequence, head], dtype=np.float32)
                state = np.ascontiguousarray(physical_state.T if state_v_first else physical_state)
            sequence_chunk = 0
            for start in range(begin, end, CHUNK):
                stop = min(start + CHUNK, end)
                slot = (global_chunk + sequence_chunk) if cu is not None else sequence_chunk
                h_current = _bf16(state)
                h_logical[physical, slot, head] = h_current
                p = (w[physical, head, start:stop] @ h_current).astype(state_np)
                v_new_fp32 = u[physical, head, start:stop] - p.astype(np.float32)
                v_new_chunk = _bf16(v_new_fp32)
                v_new[physical, head, start:stop] = v_new_chunk
                if g is not None:
                    chunk_gate = np.asarray(g[physical, head, start:stop], dtype=np.float32)
                    right = _bf16(v_new_fp32 * _exp(chunk_gate[-1] - chunk_gate, use_exp2)[:, None])
                    # g-only shares one key head across HV/HK value heads.
                    key_head = head // (heads // k.shape[1])
                    nxt = (_exp(chunk_gate[-1], use_exp2) * state
                           + k[physical, key_head, start:stop].T @ right)
                else:
                    chunk_gate = np.asarray(gk[physical, head, stop - 1], dtype=np.float32)
                    nxt = _exp(chunk_gate, use_exp2)[:, None] * state + k[physical, head, start:stop].T @ v_new_chunk
                state = nxt
                sequence_chunk += 1
            state_logical[sequence, head] = state
        if cu is not None:
            global_chunk += (end - begin + CHUNK - 1) // CHUNK

    h_expected = np.ascontiguousarray(h_logical.swapaxes(-1, -2) if state_v_first else h_logical)
    state_expected = np.ascontiguousarray(state_logical.swapaxes(-1, -2) if state_v_first else state_logical)
    final = state_expected if output_final_state else None
    return h_expected, v_new, final


def _make_case(mode, gate_dtype, state_dtype, state_v_first, use_exp2, varlen):
    """Build BF16-exact inputs, then evaluate the recurrence independently."""
    rng = np.random.default_rng(20261201)
    batch, heads, tokens = 1, 2, 130 if varlen else 129
    cu = [0, 67, tokens] if varlen else None
    spans = _spans(batch, tokens, cu)
    k = _bf16(rng.standard_normal((batch, heads, tokens, KEY)) * 0.05)
    w = _bf16(rng.standard_normal((batch, heads, tokens, KEY)) * 0.05)
    u = _bf16(rng.standard_normal((batch, heads, tokens, VALUE)) * 0.05)

    # Raw cumulative gate; the recurrence applies exp/exp2 itself.
    steps = -rng.random((batch, heads, tokens)) * 0.02 - 0.002
    gate = np.empty_like(steps)
    for _, begin, end in spans:
        gate[:, :, begin:end] = np.cumsum(steps[:, :, begin:end], axis=2)
    gate = _bf16(gate) if gate_dtype == "bf16" else gate.astype(np.float32)
    g = gate if mode == "g" else None
    gk = (_bf16(gate[..., None] * np.ones((1, 1, 1, KEY))) if mode == "gk" else None)

    sequences = len(cu) - 1 if cu else batch
    initial = None
    if state_dtype != "none":
        logical = _bf16(rng.standard_normal((sequences, heads, KEY, VALUE)) * 0.05)
        logical = np.ascontiguousarray(logical, dtype=np.float32)
        # Physical [V, K] layout handed to the OPP when state_v_first.
        initial = np.ascontiguousarray(logical.swapaxes(-1, -2) if state_v_first else logical)

    arrays = {"k": k, "w": w, "u": u}
    if g is not None:
        arrays["g"] = g
    if gk is not None:
        arrays["gk"] = gk
    if initial is not None:
        arrays["initial_state"] = initial
    attrs = {"cu_seqlens": cu, "use_exp2": use_exp2, "state_v_first": state_v_first,
             "gate_dtype": gate_dtype, "state_dtype": state_dtype}
    return arrays, attrs, _reference(arrays, attrs, False), _reference(arrays, attrs, True)


_DTYPES = {"bf16": "bfloat16", "fp32": "float32"}


@pytest.fixture(name="backend", scope="module")
def _backend():
    import mindspore as ms
    import msadapter as torch

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", int(os.environ.get("DEVICE_ID", "0")))
    return ms, torch


def _device_proof(torch, *values):
    """Verify the returned tensors live on the allocated logical npu before copying.

    ``torch`` is the framework module, matching common/worker.py which passes
    ``torch.Tensor`` as the tensor type; neither real PyTorch nor msadapter
    exposes a module-level ``new_tensor``.
    """
    import conftest

    from common.artifacts import check_output_devices

    check_output_devices(values, torch.Tensor, int(os.environ.get("DEVICE_ID", "0")))
    conftest.DEVICE_PROOF["verified"] += 1


def _tensor(torch, array, dtype_name):
    """Wrap a NumPy array in the active backend's tensor type."""
    return torch.tensor(np.array(array, copy=True), dtype=getattr(torch, _DTYPES[dtype_name])).npu()


def _call(torch, arrays, attrs, output_final_state):
    """Call the public API with the framework-specific tensors for one case."""
    from fla_npu.ops.ascendc import chunk_fwd_h

    gate_dtype = attrs["gate_dtype"]
    inputs = {"k": _tensor(torch, arrays["k"], "bf16"), "w": _tensor(torch, arrays["w"], "bf16"),
              "u": _tensor(torch, arrays["u"], "bf16")}
    if "g" in arrays:
        inputs["g"] = _tensor(torch, arrays["g"], gate_dtype)
    if "gk" in arrays:
        inputs["gk"] = _tensor(torch, arrays["gk"], gate_dtype)
    if "initial_state" in arrays:
        inputs["initial_state"] = _tensor(torch, arrays["initial_state"], attrs["state_dtype"])
    return chunk_fwd_h(inputs["k"], inputs["w"], inputs["u"], g=inputs.get("g"), gk=inputs.get("gk"),
                       initial_state=inputs.get("initial_state"), output_final_state=output_final_state,
                       chunk_size=CHUNK, cu_seqlens=attrs["cu_seqlens"], use_exp2=attrs["use_exp2"],
                       state_v_first=attrs["state_v_first"])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=360.0)
@pytest.mark.parametrize("mode,gate_dtype,state_dtype,state_v_first,use_exp2,varlen", CASES)
def test_chunk_fwd_h_states(backend, mode, gate_dtype, state_dtype, state_v_first, use_exp2, varlen):
    """
    Feature: chunk_fwd_h gate, state and layout coverage.
    Description: Exercise g/gk, both gate dtypes, three state dtypes, both state layouts, exp/exp2 and varlen.
    Expectation: h and v_new match the independent NumPy recurrence.
    """
    import mindspore as ms

    _, torch = backend
    arrays, attrs, expected, _ = _make_case(mode, gate_dtype, state_dtype, state_v_first, use_exp2, varlen)
    h, v_new, final_state = _call(torch, arrays, attrs, output_final_state=False)
    _device_proof(torch, h, v_new)
    assert final_state is None
    assert h.dtype == ms.bfloat16 and v_new.dtype == ms.bfloat16
    assert tuple(h.shape) == expected[0].shape and tuple(v_new.shape) == expected[1].shape
    np.testing.assert_allclose(h.astype(ms.float32).asnumpy(), expected[0], rtol=0.02, atol=0.004)
    np.testing.assert_allclose(v_new.astype(ms.float32).asnumpy(), expected[1], rtol=0.02, atol=0.004)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=360.0)
@pytest.mark.parametrize("state_dtype,state_v_first", [("none", False), ("bf16", True), ("fp32", False)])
def test_chunk_fwd_h_final_state(backend, state_dtype, state_v_first):
    """
    Feature: chunk_fwd_h final state lifecycle.
    Description: Request the final state with and without an initial state in both layouts.
    Expectation: final_state matches the recurrence and follows the initial state dtype, defaulting to FP32.
    """
    import mindspore as ms

    _, torch = backend
    arrays, attrs, _, with_state = _make_case("g", "fp32", state_dtype, state_v_first, False, False)
    h, v_new, final_state = _call(torch, arrays, attrs, output_final_state=True)
    _device_proof(torch, h, v_new, final_state)
    assert final_state is not None
    wanted = torch.bfloat16 if state_dtype == "bf16" else torch.float32
    assert final_state.dtype == wanted
    assert tuple(final_state.shape) == with_state[2].shape
    np.testing.assert_allclose(final_state.astype(ms.float32).asnumpy(), with_state[2], rtol=0.02, atol=0.004)
    plain_h, plain_v, plain_state = _call(torch, arrays, attrs, output_final_state=False)
    _device_proof(torch, plain_h, plain_v)
    assert plain_state is None
    np.testing.assert_array_equal(plain_h.asnumpy().view(np.uint16), h.asnumpy().view(np.uint16))
    np.testing.assert_array_equal(plain_v.asnumpy().view(np.uint16), v_new.asnumpy().view(np.uint16))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_chunk_fwd_h_alias_and_signature():
    """
    Feature: chunk_fwd_h public surface.
    Description: Check the alias and the documented parameter list.
    Expectation: npu_chunk_fwd_h is the same function and the signature keeps the upstream defaults.
    """
    from fla_npu.ops.ascendc import chunk_fwd_h, npu_chunk_fwd_h

    assert chunk_fwd_h is npu_chunk_fwd_h
    params = inspect.signature(chunk_fwd_h).parameters
    assert list(params) == ["k", "w", "u", "g", "gk", "initial_state", "output_final_state", "chunk_size",
                            "save_new_value", "cu_seqlens", "chunk_indices", "use_exp2", "state_v_first"]
    defaults = {name: value.default for name, value in params.items()}
    assert defaults["output_final_state"] is False and defaults["chunk_size"] == 64
    assert defaults["save_new_value"] is True and defaults["use_exp2"] is False
    assert defaults["state_v_first"] is False and defaults["g"] is None and defaults["gk"] is None


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=464.0)
def test_chunk_fwd_h_metadata_and_stream(backend):
    """
    Feature: chunk_fwd_h descriptor metadata and stream support.
    Description: Supply explicit tensor metadata, a non-contiguous view and a non-default stream.
    Expectation: Values match the contiguous run on the same inputs.
    """
    import mindspore as ms

    _, torch = backend
    arrays, attrs, expected, _ = _make_case("g", "fp32", "fp32", True, False, True)
    contiguous = _call(torch, arrays, attrs, output_final_state=False)
    _device_proof(torch, *contiguous)
    padded = np.zeros(arrays["u"].shape[:3] + (VALUE * 2,), dtype=np.float32)
    padded[..., ::2] = arrays["u"]
    view = _tensor(torch, padded, "bf16")[..., ::2]
    assert not view.is_contiguous()
    cu_tensor = ms.Tensor(attrs["cu_seqlens"], ms.int64)
    # The OPP requires one (sequence, local_chunk) pair per chunk implied by
    # cu_seqlens; the canonical list for [0, 67, 130] has three chunks.
    indices = ms.Tensor([0, 0, 0, 1, 1, 0], ms.int64)
    ms.runtime.synchronize()
    stream = ms.runtime.Stream()
    with ms.runtime.StreamCtx(stream):
        from fla_npu.ops.ascendc import chunk_fwd_h

        outputs = chunk_fwd_h(_tensor(torch, arrays["k"], "bf16"), _tensor(torch, arrays["w"], "bf16"), view,
                              g=_tensor(torch, arrays["g"], "fp32"),
                              initial_state=_tensor(torch, arrays["initial_state"], "fp32"),
                              chunk_size=CHUNK, cu_seqlens=cu_tensor, chunk_indices=indices,
                              state_v_first=True)
    stream.synchronize()
    _device_proof(torch, *outputs)
    for actual, wanted in zip(outputs[:2], expected[:2]):
        np.testing.assert_allclose(actual.astype(ms.float32).asnumpy(), wanted, rtol=0.02, atol=0.004)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
@pytest.mark.parametrize("override,message", [
    ("both_gates", "exactly one of g and gk"),
    ("chunk_size", "chunk_size must be 64"),
    ("save_new_value", "save_new_value must be True"),
])
def test_chunk_fwd_h_rejects_invalid_arguments(backend, override, message):
    """
    Feature: chunk_fwd_h argument validation.
    Description: Call with both gates, a smaller chunk and save_new_value=False.
    Expectation: Raise RuntimeError naming the violated contract.
    """
    import mindspore as ms

    _, torch = backend
    from fla_npu.ops.ascendc import chunk_fwd_h

    arrays, _, _, _ = _make_case("g", "fp32", "none", False, False, False)
    kwargs = {"g": _tensor(torch, arrays["g"], "fp32")}
    if override == "both_gates":
        kwargs["gk"] = _tensor(torch, arrays["u"], "bf16")
    elif override == "chunk_size":
        kwargs["chunk_size"] = 32
    else:
        kwargs["save_new_value"] = False
    ms.runtime.synchronize()
    with pytest.raises(RuntimeError, match=message):
        chunk_fwd_h(_tensor(torch, arrays["k"], "bf16"), _tensor(torch, arrays["w"], "bf16"),
                    _tensor(torch, arrays["u"], "bf16"), **kwargs)
        # PyNative reports the rejected launch at the next dispatch boundary.
        ms.runtime.synchronize()
