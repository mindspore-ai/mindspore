"""MSAdapter CausalConv1d BWD contract and numerical cases on the real DUT.

The numerical cases replay the upstream ``torch_custom/fla_npu/test/
test_npu_causal_conv1d_bwd.py`` scenarios for this operator and keep that module's
own standard: a CPU golden built from the copied upstream reference with
``rtol=8e-2, atol=8e-2`` for FP16/BF16 (``2e-4`` for FP32).  They are
independent of the ATK paired baseline, which stays the primary acceptance gate.
The golden is computed from the exact values the device actually holds, so the
upstream "cast then promote" rounding is reproduced rather than approximated.
"""
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from tests.mark_utils import arg_mark

EXPECTED_SIGNATURE = (
    "(x, y, weight, dy, initial_state=None, dht=None, *, query_start_loc=None, "
    "activation=0, input_layout='BSND')")
RTOL, ATOL = 8e-2, 8e-2
F32_TOL = 2e-4


def _digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


@pytest.fixture(name="runtime_report", scope="session")
def _runtime_report():
    """Write provenance beside the JUnit path the host gave us; no shared conftest change."""
    for index, value in enumerate(sys.argv):
        if value.startswith("--junitxml="):
            return str(Path(value.split("=", 1)[1]).with_name("runtime-report.json"))
        if value == "--junitxml" and index + 1 < len(sys.argv):
            return str(Path(sys.argv[index + 1]).with_name("runtime-report.json"))
    return None


@pytest.fixture(name="dut", scope="session")
def _dut(runtime_report):
    """Bind the real adapter API and record the loaded source/extension provenance."""
    import mindspore as ms
    import msadapter as torch
    from mindspore.msa_thirdparty._extension import load_extension
    # ``fla_npu.ops.ascendc`` re-exports the function under the submodule name, so an
    # ``import ... as record`` would bind the callable. Resolve the real module for
    # provenance instead.
    record = importlib.import_module("fla_npu.ops.ascendc.causal_conv1d_bwd")

    ms.set_context(mode=ms.PYNATIVE_MODE)
    device = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device)
    extension = load_extension()
    api = Path(record.__file__).resolve()
    if runtime_report:
        Path(runtime_report).write_text(json.dumps({
            "api": str(api), "api_sha256": _digest(api), "python": sys.executable,
            "mindspore": ms.__file__, "extension": str(Path(extension.__file__).resolve()),
            "extension_sha256": _digest(extension.__file__), "device": device,
            "device_type": "npu"}, indent=2) + "\n", encoding="utf-8")
    return ms, torch, record.causal_conv1d_bwd


def _make_tensor(shape, *, offset=0):
    """Mirror the upstream ``make_tensor`` pattern as float32 source values."""
    numel = int(np.prod(shape)) if shape else 1
    values = np.arange(offset, offset + numel, dtype=np.float32)
    values = (np.remainder(values, 37) - 18.0) / 64.0
    return np.ascontiguousarray(values.reshape(shape), dtype=np.float32)


def _device(array, torch, ms_dtype):
    return torch.tensor(np.ascontiguousarray(array), dtype=ms_dtype).npu()


def _held(tensor, ms):
    """The exact values a device tensor holds, as float32 on the host."""
    return tensor.astype(ms.float32).asnumpy()


def _preactivation(x, weight, initial_state=None):
    """FP32 forward preactivation for logical [B, T, D] (upstream golden)."""
    x32 = x.astype(np.float32)
    w32 = weight.astype(np.float32)
    batch, seqlen, dim = x32.shape
    width = w32.shape[0]
    out = np.zeros((batch, seqlen, dim), dtype=np.float32)
    for offset in range(width):
        rows = seqlen - offset
        if rows <= 0:
            break
        kernel = width - 1 - offset
        out[:, offset:, :] += x32[:, :rows, :] * w32[kernel]
    if initial_state is not None:
        init32 = initial_state.astype(np.float32)
        for offset in range(1, width):
            kernel = width - 1 - offset
            for row in range(min(seqlen, offset)):
                state_slot = width - offset + row
                out[:, row, :] += init32[:, state_slot, :] * w32[kernel]
    return out


def _bwd_ref(x, y, weight, dy, initial_state, dht, activation, cast=True):
    """Upstream CPU golden: FP16/BF16 inputs are promoted to FP32 before computing."""
    dtype_in = x.dtype
    x32, w32 = x.astype(np.float32), weight.astype(np.float32)
    grad = dy.astype(np.float32)
    init32 = None if initial_state is None else initial_state.astype(np.float32)
    dht32 = None if dht is None else dht.astype(np.float32)
    if activation in (1, 2):
        y32 = y.astype(np.float32)
        sig = 1.0 / (1.0 + np.exp(-y32))
        grad = grad * sig * (1.0 + y32 * (1.0 - sig))
    batch, seqlen, dim = x32.shape
    width = w32.shape[0]
    dx = np.zeros((batch, seqlen, dim), dtype=np.float32)
    dw = np.zeros((width, dim), dtype=np.float32)
    db = grad.sum(axis=(0, 1))
    dh0 = np.zeros((batch, width, dim), dtype=np.float32)
    for offset in range(width):
        rows = seqlen - offset
        if rows <= 0:
            break
        kernel = width - 1 - offset
        grad_slice = grad[:, offset:, :]
        dx[:, :rows, :] += grad_slice * w32[kernel]
        dw[kernel] += (grad_slice * x32[:, :rows, :]).sum(axis=(0, 1))
    if init32 is not None:
        for offset in range(1, width):
            kernel = width - 1 - offset
            for row in range(min(seqlen, offset)):
                state_slot = width - offset + row
                dw[kernel] += (grad[:, row, :] * init32[:, state_slot, :]).sum(axis=0)
        for state_slot in range(1, width):
            for row in range(min(seqlen, state_slot)):
                kernel = state_slot - 1 - row
                dh0[:, state_slot, :] += grad[:, row, :] * w32[kernel]
    if dht32 is not None:
        tail_start = max(0, seqlen - (width - 1))
        tail_rows = seqlen - tail_start
        dx[:, tail_start:, :] += dht32[:, 1:1 + tail_rows, :]
    if cast:
        dw = dw.astype(dtype_in)
        db = db.astype(dtype_in)
    return dx.astype(dtype_in), dw, db, dh0.astype(dtype_in)


def _logical_to_bnsd(tensor, num_heads):
    batch, seqlen, dim = tensor.shape
    head_dim = dim // num_heads
    return np.ascontiguousarray(
        tensor.reshape(batch, seqlen, num_heads, head_dim).transpose(0, 2, 1, 3))


def _logical_to_ntd(tensor, num_heads):
    total, dim = tensor.shape
    head_dim = dim // num_heads
    return np.ascontiguousarray(tensor.reshape(total, num_heads, head_dim).transpose(1, 0, 2))


def _assert_outputs(ms, actual, expected, tol=RTOL):
    assert len(actual) == len(expected) == 4
    for index, (got, want) in enumerate(zip(actual, expected)):
        got_cpu = _held(got, ms)
        assert got_cpu.shape == want.shape, f"output {index} shape {got_cpu.shape} != {want.shape}"
        assert got_cpu.dtype == want.dtype, f"output {index} dtype {got_cpu.dtype} != {want.dtype}"
        np.testing.assert_allclose(got_cpu, want, rtol=tol, atol=tol, err_msg=f"output {index}")


def _assert_defined_outputs(ms, actual, expected, tol=RTOL):
    """Compare (dx, dw, db) only; dh0 is undefined without an initial_state."""
    assert len(actual) == 4 and len(expected) == 4
    for index, (got, want) in enumerate(zip(actual[:3], expected[:3])):
        got_cpu = _held(got, ms)
        assert got_cpu.shape == want.shape, f"output {index} shape {got_cpu.shape} != {want.shape}"
        assert got_cpu.dtype == want.dtype, f"output {index} dtype {got_cpu.dtype} != {want.dtype}"
        np.testing.assert_allclose(got_cpu, want, rtol=tol, atol=tol, err_msg=f"output {index}")
    dh0 = actual[3]
    assert dh0.dtype == ms.bfloat16 and tuple(dh0.shape) == tuple(expected[3].shape)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_causal_conv1d_bwd_contract(dut):
    """
    Feature: CausalConv1d BWD public contract.
    Description: Check both import aliases, the published signature and the documented refusals.
    Expectation: Aliases match, the signature is exact and invalid arguments raise.
    """
    ms, torch, operator = dut
    from fla_npu.ops.ascendc import npu_causal_conv1d_bwd

    assert operator is npu_causal_conv1d_bwd
    assert str(inspect.signature(operator)) == EXPECTED_SIGNATURE
    x = torch.zeros((1, 8, 16), dtype=torch.bfloat16)
    weight = torch.zeros((4, 16), dtype=torch.bfloat16)
    dy = torch.zeros((1, 8, 16), dtype=torch.bfloat16)
    for activation in (3, -1):
        with pytest.raises(RuntimeError, match="activation must be"):
            operator(x, None, weight, dy, activation=activation)
    with pytest.raises(RuntimeError, match="y is required"):
        operator(x, None, weight, dy, activation=1)
    with pytest.raises(RuntimeError, match="input_layout must be"):
        operator(x, None, weight, dy, input_layout="CHW")
    with pytest.raises(RuntimeError, match="query_start_loc is required"):
        operator(x, None, weight, dy, input_layout="TND")
    dx, dw, db, dh0 = operator(x, None, weight, dy)
    assert dx.shape == (1, 8, 16) and dx.dtype == ms.bfloat16
    assert dw.shape == (4, 16) and db.shape == (16,) and dh0.shape == (1, 4, 16)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_causal_conv1d_bwd_fixed_bsh_all_activations(dut):
    """
    Feature: Fixed BSND/BSH backward across dtypes and activations.
    Description: Replay the upstream ``test_fixed_bsh_all_activations_matches_cpu_golden`` matrix.
    Expectation: Each output matches the upstream CPU golden within its own tolerance.
    """
    ms, torch, operator = dut
    batch, seqlen, dim, width = 2, 17, 80, 4
    for ms_dtype, tol, is_f32 in (
            (ms.float16, RTOL, False),
            (ms.bfloat16, RTOL, False),
            (ms.float32, F32_TOL, True)):
        xd = _device(_make_tensor((batch, seqlen, dim), offset=1), torch, ms_dtype)
        wd = _device(_make_tensor((width, dim), offset=101), torch, ms_dtype)
        dyd = _device(_make_tensor((batch, seqlen, dim), offset=201), torch, ms_dtype)
        initd = _device(_make_tensor((batch, width, dim), offset=301), torch, ms_dtype)
        dhtd = _device(_make_tensor((batch, width, dim), offset=401), torch, ms_dtype)
        x, weight, dy = _held(xd, ms), _held(wd, ms), _held(dyd, ms)
        initial, dht = _held(initd, ms), _held(dhtd, ms)
        preact = _preactivation(x, weight, initial)
        preact = preact.astype(np.float32) if is_f32 else np.float16(preact)
        for activation in (0, 1, 2):
            y = None if activation == 0 else preact
            expected = _bwd_ref(x, y, weight, dy, initial, dht, activation)
            yd = None if y is None else _device(y, torch, ms_dtype)
            actual = operator(xd, yd, wd, dyd, initial_state=initd, dht=dhtd,
                              activation=activation, input_layout="BSND")
            _assert_outputs(ms, actual, expected, tol=tol)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_causal_conv1d_bwd_bnsd(dut):
    """
    Feature: BNSD physical y/dy layout.
    Description: Replay the upstream ``test_bnsd_matches_cpu_golden`` case.
    Expectation: dx/weight-grads/state-grad match the logical-layout CPU golden.
    """
    ms, torch, operator = dut
    batch, heads, seqlen, head_dim, width = 2, 2, 9, 16, 2
    dim = heads * head_dim
    xd = _device(_make_tensor((batch, seqlen, dim), offset=11), torch, ms.bfloat16)
    wd = _device(_make_tensor((width, dim), offset=111), torch, ms.bfloat16)
    dyd = _device(_make_tensor((batch, seqlen, dim), offset=211), torch, ms.bfloat16)
    initd = _device(_make_tensor((batch, width, dim), offset=311), torch, ms.bfloat16)
    dhtd = _device(_make_tensor((batch, width, dim), offset=411), torch, ms.bfloat16)
    x, weight, dy = _held(xd, ms), _held(wd, ms), _held(dyd, ms)
    initial, dht = _held(initd, ms), _held(dhtd, ms)
    y = np.float16(_preactivation(x, weight, initial))
    expected = _bwd_ref(x, y.astype(np.float32), weight, dy, initial, dht, activation=2)
    actual = operator(
        xd, _device(_logical_to_bnsd(np.float32(y), heads), torch, ms.bfloat16), wd,
        _device(_logical_to_bnsd(dy, heads), torch, ms.bfloat16),
        initial_state=initd, dht=dhtd, activation=2, input_layout="BNSD")
    _assert_outputs(ms, actual, expected)


def _varlen_preactivation(x, weight, initial, qsl):
    total, dim = x.shape
    y = np.empty((total, dim), dtype=np.float32)
    for index, (start, end) in enumerate(zip(qsl[:-1], qsl[1:])):
        seg_init = None if initial is None else initial[index:index + 1]
        y[start:end] = _preactivation(x[start:end][np.newaxis], weight, seg_init)[0]
    return y


def _varlen_bwd_ref(x, y, weight, dy, initial, dht, qsl, activation):
    """Segment-wise golden: run the fixed-length reference per packed segment and recombine."""
    batch = len(qsl) - 1
    width, dim = weight.shape
    dx = np.empty_like(x)
    dw = np.zeros((width, dim), dtype=np.float32)
    db = np.zeros((dim,), dtype=np.float32)
    dh0 = np.empty((batch, width, dim), dtype=x.dtype)
    for index, (start, end) in enumerate(zip(qsl[:-1], qsl[1:])):
        y_seq = None if y is None else y[start:end][np.newaxis]
        dx_seq, dw_seq, db_seq, dh0_seq = _bwd_ref(
            x[start:end][np.newaxis], y_seq, weight, dy[start:end][np.newaxis],
            initial[index:index + 1], dht[index:index + 1], activation, cast=False)
        dx[start:end] = dx_seq[0]
        dw += dw_seq
        db += db_seq
        dh0[index] = dh0_seq[0]
    return dx, dw.astype(x.dtype), db.astype(x.dtype), dh0


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_causal_conv1d_bwd_varlen_tnd_ntd(dut):
    """
    Feature: Variable-length TND/NTD layouts.
    Description: Replay the upstream ``test_varlen_tnd_and_ntd_match_cpu_golden`` case.
    Expectation: Both layouts match the segment-wise CPU golden with per-segment dh0.
    """
    ms, torch, operator = dut
    qsl = [0, 5, 13]
    total, dim, width, heads = qsl[-1], 32, 4, 2
    xd = _device(_make_tensor((total, dim), offset=21), torch, ms.float16)
    wd = _device(_make_tensor((width, dim), offset=121), torch, ms.float16)
    dyd = _device(_make_tensor((total, dim), offset=221), torch, ms.float16)
    initd = _device(_make_tensor((len(qsl) - 1, width, dim), offset=321), torch, ms.float16)
    dhtd = _device(_make_tensor((len(qsl) - 1, width, dim), offset=421), torch, ms.float16)
    x, weight, dy = _held(xd, ms), _held(wd, ms), _held(dyd, ms)
    initial, dht = _held(initd, ms), _held(dhtd, ms)
    y = np.float16(_varlen_preactivation(x, weight, initial, qsl))
    expected = _varlen_bwd_ref(x, y.astype(np.float32), weight, dy, initial, dht, qsl, activation=1)
    for layout in ("TND", "NTD"):
        y_in = y.astype(np.float32) if layout == "TND" else _logical_to_ntd(y.astype(np.float32), heads)
        dy_in = dy if layout == "TND" else _logical_to_ntd(dy, heads)
        actual = operator(
            xd, _device(y_in, torch, ms.float16), wd, _device(dy_in, torch, ms.float16),
            initial_state=initd, dht=dhtd, query_start_loc=qsl, activation=1, input_layout=layout)
        _assert_outputs(ms, actual, expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=360.0)
def test_causal_conv1d_bwd_noncontiguous_and_stream(dut):
    """
    Feature: Non-contiguous logical input and non-default stream.
    Description: Present x/dy with a transposed-then-reversed view and run on a fresh ms StreamCtx.
    Expectation: Results equal the contiguous-input golden within the upstream tolerance.
    """
    ms, torch, operator = dut
    batch, seqlen, dim, width = 2, 11, 32, 3
    base = _make_tensor((batch, seqlen, dim), offset=51)
    xd_contig = _device(base, torch, ms.bfloat16)
    wd = _device(_make_tensor((width, dim), offset=151), torch, ms.bfloat16)
    dy_base = _make_tensor((batch, seqlen, dim), offset=251)
    x, weight, dy = _held(xd_contig, ms), _held(wd, ms), _held(_device(dy_base, torch, ms.bfloat16), ms)
    expected = _bwd_ref(x, None, weight, dy, None, None, activation=0)
    # Non-contiguous view with identical logical values: (B, T, D) -> (B, D, T) -> back.
    x_view = ms.Tensor(base.transpose(0, 2, 1).copy(), ms.bfloat16).npu().transpose(0, 2, 1)
    dy_view = ms.Tensor(dy_base.transpose(0, 2, 1).copy(), ms.bfloat16).npu().transpose(0, 2, 1)
    ms.runtime.synchronize()
    stream = ms.runtime.Stream()
    with ms.runtime.StreamCtx(stream):
        actual = operator(x_view, None, wd, dy_view, activation=0, input_layout="BSND")
    stream.synchronize()
    # No initial_state was supplied, so dh0 is not defined for this case; compare
    # the upstream-defined (dx, dw, db) triple and keep dh0's shape/dtype contract.
    _assert_defined_outputs(ms, actual, expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_causal_conv1d_bwd_metadata_and_zero_state(dut):
    """
    Feature: Host metadata and a zero initial state.
    Description: query_start_loc as a MindSpore host Tensor with a real zero initial_state tensor.
    Expectation: dx/dw/db/dh0 match the zero-state CPU golden (dh0 is defined because a state is given).
    """
    ms, torch, operator = dut
    qsl = [0, 4, 10]
    total, dim, width = qsl[-1], 16, 4
    xd = _device(_make_tensor((total, dim), offset=31), torch, ms.float16)
    wd = _device(_make_tensor((width, dim), offset=131), torch, ms.float16)
    dyd = _device(_make_tensor((total, dim), offset=231), torch, ms.float16)
    zeros = np.zeros((len(qsl) - 1, width, dim), np.float32)
    initd = _device(zeros, torch, ms.float16)
    dhtd = _device(zeros, torch, ms.float16)
    x, weight, dy = _held(xd, ms), _held(wd, ms), _held(dyd, ms)
    expected = _varlen_bwd_ref(x, None, weight, dy, zeros, zeros, qsl, activation=0)
    actual = operator(
        xd, None, wd, dyd, initial_state=initd, dht=dhtd,
        query_start_loc=ms.Tensor(np.asarray(qsl, dtype=np.int64), ms.int64),
        activation=0, input_layout="TND")
    _assert_outputs(ms, actual, expected)
