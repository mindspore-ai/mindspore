"""MSAdapter CausalConv1d FN contract and numerical cases on the real DUT.

The numerical cases replay the upstream ``torch_custom/fla_npu/test/
test_npu_causal_conv1d.py`` scenarios for this operator and keep that module's
own standard: an independent CPU golden with ``rtol=1e-1, atol=2e-1``.  They
are independent of the ATK paired baseline, which stays the primary gate.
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
    "(x, weight, bias, conv_states=None, query_start_loc=None, cache_indices=None, "
    "has_initial_state=None, activation='silu', pad_slot_id=-1, null_block_id=0, "
    "block_idx_first_scheduled_token=None, block_idx_last_scheduled_token=None, "
    "initial_state_idx=None, num_computed_tokens=None, block_size_to_align=0, "
    "metadata=None, validate_data=False, *, query_start_loc_cpu=None, "
    "cache_indices_cpu=None, has_initial_state_cpu=None, head_num=0)")
RTOL, ATOL = 1e-1, 2e-1
# Incremented only after a real npu output device check; recorded at teardown.
DEVICE_PROOF = {"verified": 0}


def _digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


@pytest.fixture(name="runtime_report", scope="session")
def _runtime_report():
    """Write provenance beside the JUnit path the host gave us; no shared conftest change.

    ``junit-contract.xml`` maps to ``runtime-contract.json`` so the contract and
    numerical categories never overwrite each other's receipt.
    """
    for index, value in enumerate(sys.argv):
        if value.startswith("--junitxml="):
            junit = Path(value.split("=", 1)[1])
        elif value == "--junitxml" and index + 1 < len(sys.argv):
            junit = Path(sys.argv[index + 1])
        else:
            continue
        stem = junit.stem
        return str(junit.with_name("runtime-" + stem.split("-", 1)[-1] + ".json"))
    return None


@pytest.fixture(name="dut", scope="session")
def _dut(request, runtime_report):
    """Use the installed adapter API and record the loaded extension."""
    import mindspore as ms
    import msadapter as torch
    from mindspore.msa_thirdparty._extension import load_extension

    # The package re-exports the function under the module's own name, so
    # `import ... .causal_conv1d_fn as record` binds the function, not the
    # module. Resolve the module through the import system instead.
    record = importlib.import_module("fla_npu.ops.ascendc.causal_conv1d_fn")

    ms.set_context(mode=ms.PYNATIVE_MODE)
    device = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device)
    extension = load_extension()
    # The provenance must name the real bound adapter function's source, not the
    # module's wrapper filename.
    api = Path(record.causal_conv1d_fn.__code__.co_filename).resolve()

    def write_report():
        if not runtime_report:
            return
        Path(runtime_report).write_text(json.dumps({
            "api": str(api), "api_sha256": _digest(api), "python": sys.executable,
            "mindspore": ms.__file__, "extension": str(Path(extension.__file__).resolve()),
            "extension_sha256": _digest(extension.__file__), "device": device,
            "device_type": "npu", "device_checks": DEVICE_PROOF["verified"]}, indent=2) + "\n",
            encoding="utf-8")

    write_report()
    request.addfinalizer(write_report)
    return ms, torch, record.causal_conv1d_fn


def _silu(values):
    return values / (1.0 + np.exp(-values))


def _cpu_golden(x, weight, bias, query_start_loc, activation, conv_states=None,
                cache_indices=None, has_initial_state=None):
    """vllm-style causal conv1d over the operator's own layouts.

    ``x`` is ``(T, D)``, ``weight`` is ``(W, D)``, ``conv_states`` is the
    operator's row-major ``(N, W-1, D)``.  Returns the ``(T, D)`` output and the
    rolled state (``(N, W-1, D)``) when states were supplied.
    """
    width, dim = weight.shape[0], weight.shape[1]
    rows = None
    if conv_states is not None:
        rows = np.array(conv_states, dtype=np.float64, copy=True)
    outputs = []
    for index, (start, end) in enumerate(zip(query_start_loc[:-1], query_start_loc[1:])):
        seqlen = end - start
        history = np.zeros((dim, width - 1), dtype=np.float64)
        if rows is not None and has_initial_state is not None and has_initial_state[index]:
            slot = 0 if cache_indices is None else int(cache_indices[index])
            history = rows[slot].T  # (D, W-1)
        seq = x[start:end].astype(np.float64).T  # (D, S)
        # The upstream reference left-pads with W-1 zeros (no history) or with
        # the stored history row, which is exactly a causal W-tap window.
        padded = np.concatenate([history, seq], axis=-1)
        out = np.zeros((dim, seqlen), dtype=np.float64)
        for offset in range(width):
            out += weight[offset].astype(np.float64)[:, np.newaxis] * padded[:, offset:offset + seqlen]
        if bias is not None:
            out += bias.astype(np.float64)[:, np.newaxis]
        out = out[:, :seqlen]
        if activation == "silu":
            out = _silu(out)
        outputs.append(out.T)
        if rows is not None:
            slot = 0 if cache_indices is None else int(cache_indices[index])
            rows[slot] = padded[:, padded.shape[-1] - (width - 1):].T
    result = np.concatenate(outputs, axis=0) if outputs else np.zeros((0, dim), np.float64)
    return result, (rows if rows is not None else None)


def _tensor(values, dtype, torch):
    return torch.tensor(np.asarray(values, dtype=np.float32), dtype=dtype).npu()


def _float(tensor, ms):
    return tensor.astype(ms.float32).asnumpy()


def _proof(*values):
    """Verify the returned tensors live on the allocated logical NPU before copying."""
    from common.artifacts import check_output_devices

    check_output_devices(values, type(values[0]), int(os.environ.get("DEVICE_ID", "0")))
    DEVICE_PROOF["verified"] += 1


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=260.0)
def test_causal_conv1d_fn_contract(dut):
    """
    Feature: CausalConv1d FN public contract.
    Description: Check both import aliases, the published signature and the documented refusals.
    Expectation: Aliases match, the signature is exact and unsupported inputs raise.
    """
    ms, torch, operator = dut
    from fla_npu.ops.ascendc import npu_causal_conv1d_fn

    assert operator is npu_causal_conv1d_fn
    assert str(inspect.signature(operator)) == EXPECTED_SIGNATURE
    x = torch.zeros((8, 16), dtype=torch.bfloat16)
    weight = torch.zeros((4, 16), dtype=torch.bfloat16)
    qsl = torch.tensor([0, 8], dtype=torch.int32).npu()
    for activation in ("relu", "SiLU", 1):
        with pytest.raises(ValueError, match="activation must be"):
            operator(x, weight, None, activation=activation)
    for kwargs in ({"block_idx_first_scheduled_token": torch.zeros((1,), dtype=torch.int32)},
                   {"num_computed_tokens": torch.zeros((1,), dtype=torch.int32)},
                   {"metadata": object()}):
        with pytest.raises(NotImplementedError, match="APC/block-cache"):
            operator(x, weight, None, **kwargs)
    with pytest.raises(NotImplementedError, match="block_size_to_align"):
        operator(x, weight, None, block_size_to_align=64)
    # The upstream wrapper validates structure in Python and raises ValueError;
    # keeping it there avoids reporting an error only at process exit.
    with pytest.raises(ValueError, match="head_num must be 0 or divide dim"):
        operator(x, weight, None, head_num=5)
    with pytest.raises(ValueError, match="weight dim must be divisible by 16"):
        operator(x, torch.zeros((4, 15), dtype=torch.bfloat16), None)
    with pytest.raises(ValueError, match="weight width must be one of"):
        operator(x, torch.zeros((5, 16), dtype=torch.bfloat16), None)
    # The accepted prefill path still runs with a zero-history state.
    out = operator(x, weight, None, activation=None, query_start_loc=qsl)
    _proof(out)
    assert out.shape == (8, 16)
    assert out.dtype == ms.bfloat16


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=260.0)
def test_causal_conv1d_fn_varlen_zero_history(dut):
    """
    Feature: Packed prefill without initial state.
    Description: Two segments split by query_start_loc and no conv_states.
    Expectation: Output matches the upstream zero-history CPU golden.
    """
    ms, torch, operator = dut
    total_tokens, dim, width = 5, 32, 4
    rng = np.random.default_rng(20261201)
    x = rng.standard_normal((total_tokens, dim)).astype(np.float32) * 0.05
    weight = rng.standard_normal((width, dim)).astype(np.float32) * 0.05
    qsl = np.array([0, 2, total_tokens], dtype=np.int32)
    x_t, w_t = _tensor(x, torch.bfloat16, torch), _tensor(weight, torch.bfloat16, torch)
    expected, _ = _cpu_golden(_float(x_t, ms), _float(w_t, ms), None, qsl, None)
    out = operator(x_t, w_t, None, activation=None,
                   query_start_loc=torch.tensor(qsl, dtype=torch.int32).npu())
    _proof(out)
    np.testing.assert_allclose(_float(out, ms), expected, rtol=RTOL, atol=ATOL)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=260.0)
def test_causal_conv1d_fn_batched_activation(dut):
    """
    Feature: Fixed-batch prefill with bias and SiLU.
    Description: A 3-D ``(B, S, D)`` input without query_start_loc.
    Expectation: Output matches the upstream CPU golden in the same (B, S, D) layout.
    """
    ms, torch, operator = dut
    batch, seqlen, dim, width = 2, 4, 16, 4
    rng = np.random.default_rng(20261202)
    x = rng.standard_normal((batch, seqlen, dim)).astype(np.float32) * 0.05
    weight = rng.standard_normal((width, dim)).astype(np.float32) * 0.05
    bias = rng.standard_normal((dim,)).astype(np.float32) * 0.05
    x_t = _tensor(x, torch.bfloat16, torch)
    w_t = _tensor(weight, torch.bfloat16, torch)
    b_t = _tensor(bias, torch.bfloat16, torch)
    rows = _float(x_t, ms)
    batches = []
    for index in range(batch):
        batch_out, _ = _cpu_golden(rows[index], _float(w_t, ms), _float(b_t, ms),
                                   np.array([0, seqlen], dtype=np.int32), "silu")
        batches.append(batch_out)
    expected = np.stack(batches)
    out = operator(x_t, w_t, b_t, activation="silu")
    _proof(out)
    assert out.shape == (batch, seqlen, dim)
    np.testing.assert_allclose(_float(out, ms), expected, rtol=RTOL, atol=ATOL)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_causal_conv1d_fn_varlen_head_num_reshape(dut):
    """
    Feature: Head-split prefill output with a real initial state.
    Description: Packed 2-D input, head_num=2, cache indices and per-row history flags.
    Expectation: Output is (head_num, T, D/head_num) and matches the flat golden.
    """
    ms, torch, operator = dut
    total_tokens, dim, width, head_num = 5, 32, 4, 2
    rng = np.random.default_rng(20261203)
    x = rng.standard_normal((total_tokens, dim)).astype(np.float32) * 0.05
    weight = rng.standard_normal((width, dim)).astype(np.float32) * 0.05
    qsl = np.array([0, 2, total_tokens], dtype=np.int32)
    indices = np.array([0, 1], dtype=np.int32)
    initial = np.array([1, 0], dtype=np.int32)
    states = rng.standard_normal((2, width - 1, dim)).astype(np.float32) * 0.05
    x_t, w_t = _tensor(x, torch.bfloat16, torch), _tensor(weight, torch.bfloat16, torch)
    state_t = _tensor(states, torch.bfloat16, torch)
    expected, _ = _cpu_golden(_float(x_t, ms), _float(w_t, ms), None, qsl, None,
                              _float(state_t, ms), indices, initial)
    out = operator(x_t, w_t, None, state_t, activation=None,
                   query_start_loc=torch.tensor(qsl, dtype=torch.int32).npu(),
                   cache_indices=torch.tensor(indices, dtype=torch.int32).npu(),
                   has_initial_state=torch.tensor(initial, dtype=torch.bool).npu(),
                   # Cache row 0 is a real state row here, so the null-block filter
                   # (default 0) would skip it; the upstream tests disable it.
                   null_block_id=None,
                   head_num=head_num)
    _proof(out, state_t)
    assert out.shape == (head_num, total_tokens, dim // head_num)
    # The head-split view is (head_num, T, D/head_num); the golden is (T, D).
    expected_heads = expected.reshape((total_tokens, head_num, dim // head_num)).transpose(1, 0, 2)
    np.testing.assert_allclose(_float(out, ms), expected_heads, rtol=RTOL, atol=ATOL)


def _strided_bf16_tensor(values, torch):
    """Build a BF16 tensor whose device descriptor carries real non-unit strides.

    ``torch.tensor(numpy)`` re-contiguates non-C arrays inside MindSpore's numpy
    constructor, so a strided *numpy* array cannot produce a strided device
    tensor. Build the BF16 base first, then slice it, so the resulting view keeps
    the doubled row stride.
    """
    rows = np.asarray(values, dtype=np.float32)
    base = torch.tensor(np.ascontiguousarray(np.concatenate([rows, rows], axis=0)),
                        dtype=torch.bfloat16)
    return base.npu()[0::2]


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=328.0)
def test_causal_conv1d_fn_view_and_stream(dut):
    """
    Feature: Non-contiguous input view and non-default stream.
    Description: A strided BF16 x view (double-row-stride) into a larger buffer, under a fresh stream.
    Expectation: The descriptor keeps the strided view, and output matches the CPU golden after sync.
    """
    ms, torch, operator = dut
    total_tokens, dim, width = 8, 16, 4
    rng = np.random.default_rng(20261206)
    weight = rng.standard_normal((width, dim)).astype(np.float32) * 0.05
    x = rng.standard_normal((total_tokens, dim)).astype(np.float32) * 0.05
    qsl = np.array([0, total_tokens], dtype=np.int32)
    x_t = _strided_bf16_tensor(x, torch)
    # The tensor itself must be a non-contiguous view, not just the numpy source.
    if x_t.is_contiguous() or tuple(x_t.stride()) != (2 * dim, 1):
        raise AssertionError(f"expected a doubled-row-stride view, got stride {tuple(x_t.stride())}")
    w_t = _tensor(weight, torch.bfloat16, torch)
    expected, _ = _cpu_golden(_float(x_t, ms), _float(w_t, ms), None, qsl, None)
    qsl_t = torch.tensor(qsl, dtype=torch.int32).npu()
    ms.runtime.synchronize()
    stream = ms.runtime.Stream()
    with ms.runtime.StreamCtx(stream):
        out = operator(x_t, w_t, None, activation=None, query_start_loc=qsl_t)
    stream.synchronize()
    _proof(out)
    np.testing.assert_allclose(_float(out, ms), expected, rtol=RTOL, atol=ATOL)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_causal_conv1d_fn_host_metadata_matches_device(dut):
    """
    Feature: Host metadata twins.
    Description: Same call through device metadata and through the host arrays.
    Expectation: Both paths produce the same output and the host copy is accepted.
    """
    ms, torch, operator = dut
    total_tokens, dim, width = 5, 16, 4
    rng = np.random.default_rng(20261204)
    x = rng.standard_normal((total_tokens, dim)).astype(np.float32) * 0.05
    weight = rng.standard_normal((width, dim)).astype(np.float32) * 0.05
    bias = rng.standard_normal((dim,)).astype(np.float32) * 0.05
    qsl = [0, 2, total_tokens]
    # State rows 1 and 2, as the upstream host-metadata test uses, so the default
    # null_block_id=0 filter has nothing to skip and stays covered.
    indices = [1, 2]
    initial = [0, 1]
    x_t = _tensor(x, torch.bfloat16, torch)
    w_t = _tensor(weight, torch.bfloat16, torch)
    b_t = _tensor(bias, torch.bfloat16, torch)
    seed_state = rng.standard_normal((3, width - 1, dim)).astype(np.float32) * 0.05
    host_state = _tensor(seed_state, torch.bfloat16, torch)
    device_state = _tensor(seed_state, torch.bfloat16, torch)
    host = operator(x_t, w_t, b_t, host_state, query_start_loc_cpu=qsl,
                    cache_indices_cpu=indices, has_initial_state_cpu=initial, activation="silu")
    device = operator(x_t, w_t, b_t, device_state,
                      query_start_loc=torch.tensor(qsl, dtype=torch.int32).npu(),
                      cache_indices=torch.tensor(indices, dtype=torch.int32).npu(),
                      has_initial_state=torch.tensor(initial, dtype=torch.bool).npu(),
                      activation="silu")
    _proof(host, device, host_state, device_state)
    np.testing.assert_allclose(_float(host, ms), _float(device, ms), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(_float(host_state, ms), _float(device_state, ms), rtol=RTOL, atol=ATOL)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_causal_conv1d_fn_rolls_state_tail(dut):
    """
    Feature: In-place conv_states update.
    Description: Varlen prefill with one zero-history row and one history row.
    Expectation: The written rows hold the last W-1 tokens of padded input, as upstream defines.
    """
    ms, torch, operator = dut
    total_tokens, dim, width = 5, 16, 4
    rng = np.random.default_rng(20261205)
    x = rng.standard_normal((total_tokens, dim)).astype(np.float32) * 0.05
    weight = rng.standard_normal((width, dim)).astype(np.float32) * 0.05
    seed_state = rng.standard_normal((2, width - 1, dim)).astype(np.float32) * 0.05
    qsl = [0, 2, total_tokens]
    indices = [0, 1]
    initial = [0, 1]
    x_t = _tensor(x, torch.bfloat16, torch)
    w_t = _tensor(weight, torch.bfloat16, torch)
    state_t = _tensor(seed_state, torch.bfloat16, torch)
    before = _float(state_t, ms)
    _, expected_states = _cpu_golden(_float(x_t, ms), _float(w_t, ms), None, np.array(qsl),
                                     None, before, indices, initial)
    out = operator(x_t, w_t, None, state_t, activation=None,
                   query_start_loc=torch.tensor(qsl, dtype=torch.int32).npu(),
                   cache_indices=torch.tensor(indices, dtype=torch.int32).npu(),
                   has_initial_state=torch.tensor(initial, dtype=torch.bool).npu(),
                   null_block_id=None)
    _proof(out, state_t)
    np.testing.assert_allclose(_float(state_t, ms), expected_states, rtol=RTOL, atol=ATOL)
