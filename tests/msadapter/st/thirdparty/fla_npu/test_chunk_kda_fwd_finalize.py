"""Real OPP tests: qg @ h + aqk @ v_new, independently evaluated per chunk."""

import os

import numpy as np
import pytest

from tests.mark_utils import arg_mark


CASES = [(layout, varlen, state_v_first)
         for layout in ("BSND", "BNSD", "TND", "NTD")
         for varlen in (False, True)
         for state_v_first in (False, True)]


def _make_case(layout, varlen, state_v_first):
    """Create BF16-exact inputs without importing either tensor framework."""
    packed = layout in ("TND", "NTD")
    batch = 1 if packed or varlen else 2
    heads, tokens = 3, 103 if varlen else 129
    cu = [0, 17, 82, tokens] if varlen else None
    boundaries = cu or [0, tokens]
    chunks = [(start, min(start + 64, end))
              for begin, end in zip(boundaries, boundaries[1:])
              for start in range(begin, end, 64)]
    rng = np.random.default_rng(20261127)

    def bf16(shape):
        values = (rng.standard_normal(shape) * 0.1).astype(np.float32)
        bits = values.view(np.uint32)
        rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
        return rounded.view(np.float32)

    q = bf16((batch, heads, tokens, 128))
    a = bf16((batch, heads, tokens, 64))
    v = bf16((batch, heads, tokens, 128))
    h = bf16((batch, len(chunks), heads, 128, 128))
    expected = np.empty_like(q)
    for chunk, (start, end) in enumerate(chunks):
        rows = end - start
        a[:, :, start:end, :rows] = np.tril(a[:, :, start:end, :rows])
        state = h[:, chunk].astype(np.float64)
        if state_v_first:
            state = state.swapaxes(-1, -2)
        expected[:, :, start:end] = (
            q[:, :, start:end].astype(np.float64) @ state
            + a[:, :, start:end, :rows].astype(np.float64) @ v[:, :, start:end].astype(np.float64)
        )
    if packed:
        q, a, v, expected = q[0], a[0], v[0], expected[0]
    if layout == "BSND":
        expected = expected.transpose(0, 2, 1, 3)
    elif layout == "TND":
        expected = expected.transpose(1, 0, 2)
    return (q, a, v, h), cu, expected


@pytest.fixture(name="backend", scope="module")
def _backend():
    import mindspore as ms
    import msadapter as torch

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", int(os.environ.get("DEVICE_ID", "0")))
    return ms, torch


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
@pytest.mark.parametrize("layout,varlen,state_v_first", CASES)
def test_chunk_kda_fwd_finalize(backend, layout, varlen, state_v_first):
    """
    Feature: Finalize layout and chunk accuracy.
    Description: Exercise batched/packed layouts, tail chunks, variable lengths and state orientation.
    Expectation: BF16 output shape/dtype and numerical values match the independent NumPy reference.
    """
    ms, torch = backend
    from fla_npu.ops.ascendc import chunk_kda_fwd_finalize

    arrays, cu, expected = _make_case(layout, varlen, state_v_first)
    inputs = [torch.tensor(array, dtype=torch.bfloat16).npu() for array in arrays]
    output = chunk_kda_fwd_finalize(*inputs, output_layout=layout, state_v_first=state_v_first, cu_seqlens=cu)
    actual = output.astype(ms.float32).asnumpy()
    assert tuple(output.shape) == expected.shape
    assert output.dtype == ms.bfloat16
    np.testing.assert_allclose(actual, expected, rtol=0.01, atol=0.003)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=296.0)
def test_chunk_kda_fwd_finalize_metadata_and_stream(backend):
    """
    Feature: Finalize metadata, views and stream support.
    Description: Supply explicit tensor metadata, a non-contiguous input and a non-default stream.
    Expectation: The public alias matches and output satisfies the independent reference.
    """
    ms, torch = backend
    from fla_npu.ops.ascendc import chunk_kda_fwd_finalize, npu_chunk_kda_fwd_finalize

    assert chunk_kda_fwd_finalize is npu_chunk_kda_fwd_finalize
    arrays, cu, expected = _make_case("BNSD", True, False)
    inputs = [torch.tensor(array, dtype=torch.bfloat16).npu() for array in arrays]
    # Preserve values while presenting non-contiguous qg_scaled strides.
    inputs[0] = ms.Tensor(arrays[0].transpose(0, 2, 1, 3).copy(), ms.bfloat16).npu().transpose(0, 2, 1, 3)
    cu_tensor = ms.Tensor(cu, ms.int64)
    indices = ms.Tensor([0, 0, 1, 0, 1, 1, 2, 0], ms.int64)
    ms.runtime.synchronize()
    stream = ms.runtime.Stream()
    with ms.runtime.StreamCtx(stream):
        output = chunk_kda_fwd_finalize(*inputs, output_layout="BNSD", cu_seqlens=cu_tensor,
                                       chunk_indices=indices)
    stream.synchronize()
    np.testing.assert_allclose(output.astype(ms.float32).asnumpy(), expected, rtol=0.01, atol=0.003)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
@pytest.mark.parametrize("layout,message", [("invalid", "output_layout must be"),
                                           ("NTD", "rank does not match")])
def test_chunk_kda_fwd_finalize_invalid_layout(backend, layout, message):
    """
    Feature: Finalize invalid layout handling.
    Description: Call with an unknown layout or a packed layout and incompatible input rank.
    Expectation: Raise RuntimeError with the corresponding validation message.
    """
    ms, torch = backend
    from fla_npu.ops.ascendc import chunk_kda_fwd_finalize

    arrays, _, _ = _make_case("BNSD", False, False)
    inputs = [torch.tensor(array, dtype=torch.bfloat16).npu() for array in arrays]
    ms.runtime.synchronize()
    with pytest.raises(RuntimeError, match=message):
        chunk_kda_fwd_finalize(*inputs, output_layout=layout)
        ms.runtime.synchronize()
