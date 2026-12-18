"""Public bwd-prepare contract, metadata and error handling.

The upstream ATK CPU reference for this operator is an all-zero ABI placeholder,
so it can never serve as a numerical golden. Numerical acceptance lives in the
paired real-torch_npu entry; the cases here check the public call contract, the
documented metadata rules and the head-major output shapes.
"""
import hashlib
import inspect
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.mark_utils import arg_mark


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module", autouse=True)
def _runtime_provenance(request):
    """Record the real DUT binding next to the JUnit report.

    The host refuses a passing pytest run whose report cannot show which MSAdapter
    library API the process actually bound, so the module records it itself.
    """
    os.environ.setdefault("DEVICE_ID", os.environ.get("DEVICE_ID", "0"))
    try:
        import msadapter as torch
        from fla_npu.ops.ascendc import chunk_kda_bwd_prepare

        api_file = Path(inspect.getsourcefile(chunk_kda_bwd_prepare)).resolve()
    except Exception:  # pylint: disable=broad-except
        api_file = None
        torch = None
    yield
    try:
        import mindspore as ms

        mindspore_path = Path(ms.__file__).resolve()
    except Exception:  # pylint: disable=broad-except
        mindspore_path = None
    try:
        from mindspore.msa_thirdparty._extension import load_extension

        extension = Path(load_extension().__file__).resolve()
    except Exception:  # pylint: disable=broad-except
        extension = None
    try:
        probe = torch.zeros((2, 2), dtype=torch.float32).to("Ascend")
        device = int(os.environ.get("DEVICE_ID", "0"))
        device_type = "npu" if str(probe.device).startswith("Ascend") or "npu" in str(probe.device) else None
    except Exception:  # pylint: disable=broad-except
        device, device_type = None, None
    junit = getattr(request.config.option, "xmlpath", None)
    if not junit:
        return
    report = Path(junit).with_name("pytest-contract-runtime.json")
    record = {"api": str(api_file) if api_file else "",
              "api_sha256": _digest(api_file) if api_file and api_file.is_file() else "",
              "mindspore": str(mindspore_path) if mindspore_path else "",
              "extension": str(extension) if extension else "",
              "extension_sha256": _digest(extension) if extension and extension.is_file() else "",
              "device": device, "device_type": device_type,
              "python": __import__("sys").executable}
    report.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def _a5():
    import mindspore as ms
    return ms.hal.get_device_name(int(os.environ.get("DEVICE_ID", "0")), "Ascend").startswith("Ascend950")


def _expect_a5_layout_error(function, **kwargs):
    import mindspore as ms
    with pytest.raises(RuntimeError, match="fixed BNSD and variable NTD only"):
        function(**kwargs)
        ms.runtime.synchronize()


def _bf16(shape, seed):
    rng = np.random.default_rng(seed)
    values = (rng.standard_normal(shape) * 0.5).astype(np.float32)
    bits = values.view(np.uint32)
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(np.float32)


def _inputs(torch, layout, tokens=64, batch=2, heads=2, varlen=False):
    """Build contiguous BF16 inputs for the selected public layout."""
    rank3 = layout in ("NTD", "TND")
    heads_, batch_ = heads, (1 if (rank3 or varlen) else batch)
    cu = [0, 0, tokens // 2, tokens] if varlen else None
    chunks = (sum((end - begin + 63) // 64 for begin, end in zip(cu, cu[1:])) if varlen
              else (tokens + 63) // 64)
    prefix = [heads_, tokens] if rank3 else [batch_, heads_, tokens]
    state_shape = [chunks, heads_, 128, 128] if rank3 else [batch_, chunks, heads_, 128, 128]

    def bf(shape, seed):
        return torch.tensor(_bf16(shape, seed), dtype=torch.bfloat16).npu()

    aqk = bf(prefix + [64], 1)
    values = bf(prefix + [128], 2)
    if layout == "BSND":
        aqk, values = (x.transpose(1, 2).contiguous() for x in (aqk, values))
    elif layout == "TND":
        aqk, values = (x.transpose(0, 1).contiguous() for x in (aqk, values))
    tensors = {"aqk": aqk, "v_new": values, "d_o": values.clone(), "h": bf(state_shape, 3)}
    indices = None
    if varlen:
        indices = [entry for seq, (begin, end) in enumerate(zip(cu, cu[1:]))
                   for chunk in range((end - begin + 63) // 64) for entry in (seq, chunk)]
    return tensors, cu, indices


def _expected(torch, layout, batch, heads, tokens):
    """Head-major output axes for the selected public layout."""
    prefix = (heads, tokens) if layout in ("NTD", "TND") else (batch, heads, tokens)
    return [(prefix + (64,), torch.float32),
            (prefix + (128,), torch.bfloat16),
            (prefix + (128,), torch.float32)]


@pytest.fixture(name="backend", scope="module")
def _backend():
    import mindspore as ms
    import msadapter as torch

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", int(os.environ.get("DEVICE_ID", "0")))
    return ms, torch


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_public_signature_and_aliases():
    """
    Feature: bwd-prepare public entry and alias.
    Description: Import the operator from its documented module paths.
    Expectation: The alias is the same object and the signature keeps the upstream defaults.
    """
    from fla_npu.ops import ascendc
    from fla_npu.ops.ascendc import chunk_kda_bwd_prepare, npu_chunk_kda_bwd_prepare

    assert chunk_kda_bwd_prepare is npu_chunk_kda_bwd_prepare
    assert ascendc.chunk_kda_bwd_prepare is chunk_kda_bwd_prepare
    parameters = inspect.signature(chunk_kda_bwd_prepare).parameters
    for name in ("scale", "layout", "chunk_size", "state_v_first", "cu_seqlens", "chunk_indices"):
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
    defaults = {name: parameter.default for name, parameter in parameters.items()}
    assert defaults["chunk_size"] == 64
    assert defaults["state_v_first"] is False
    assert defaults["cu_seqlens"] is None and defaults["chunk_indices"] is None
    assert defaults["scale"] is inspect.Parameter.empty and defaults["layout"] is inspect.Parameter.empty


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
@pytest.mark.parametrize("layout", ["BSND", "BNSD", "TND", "NTD"])
def test_output_contract_all_layouts(backend, layout):
    """
    Feature: bwd-prepare output shapes and dtypes for every layout.
    Description: Execute rank-4 and packed layouts and inspect the three returned gradients.
    Expectation: Shapes/dtypes are head-major, follow 64/128/128 widths and stay on npu:0.
    """
    ms, torch = backend
    from fla_npu.ops.ascendc import chunk_kda_bwd_prepare

    del ms
    tensors, _, _ = _inputs(torch, layout)
    if _a5() and layout != "BNSD":
        _expect_a5_layout_error(chunk_kda_bwd_prepare, **tensors, scale=0.125, layout=layout)
        return
    result = chunk_kda_bwd_prepare(**tensors, scale=0.125, layout=layout)
    assert isinstance(result, tuple) and len(result) == 3
    rank3 = layout in ("NTD", "TND")
    for value, (shape, dtype) in zip(result, _expected(torch, layout, 1 if rank3 else 2, 2, 64)):
        assert tuple(value.shape) == shape, f"{value.shape} != {shape}"
        assert value.dtype == dtype
        assert value.device.type == "npu" and value.device.index == int(os.environ.get("DEVICE_ID", "0"))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
@pytest.mark.parametrize("layout", ["BNSD", "BSND", "NTD", "TND"])
@pytest.mark.parametrize("tokens", [1, 63, 64, 65, 129])
def test_chunk_tails(backend, layout, tokens):
    """
    Feature: bwd-prepare chunk-tail handling.
    Description: Run token counts around the chunk-64 boundary in every layout.
    Expectation: The state and every gradient keep the documented head-major shapes.
    """
    _, torch = backend
    from fla_npu.ops.ascendc import chunk_kda_bwd_prepare

    tensors, _, _ = _inputs(torch, layout, tokens=tokens)
    if _a5() and layout != "BNSD":
        _expect_a5_layout_error(chunk_kda_bwd_prepare, **tensors, scale=0.125, layout=layout)
        return
    result = chunk_kda_bwd_prepare(**tensors, scale=0.125, layout=layout)
    rank3 = layout in ("NTD", "TND")
    for value, (shape, dtype) in zip(result, _expected(torch, layout, 1 if rank3 else 2, 2, tokens)):
        assert tuple(value.shape) == shape and value.dtype == dtype
        assert value.device.type == "npu"


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_varlen_metadata(backend):
    """
    Feature: bwd-prepare variable-length metadata.
    Description: Pass canonical cu_seqlens for a packed layout and derive chunk_indices in the operator.
    Expectation: B=1 metadata is accepted and the documented gradients are returned.
    """
    _, torch = backend
    from fla_npu.ops.ascendc import chunk_kda_bwd_prepare

    tokens = 129
    tensors, cu, indices = _inputs(torch, "TND", tokens=tokens, varlen=True)
    if _a5():
        _expect_a5_layout_error(chunk_kda_bwd_prepare, **tensors, scale=0.125, layout="TND", cu_seqlens=cu)
        _expect_a5_layout_error(chunk_kda_bwd_prepare, **tensors, scale=0.125, layout="TND",
                                cu_seqlens=cu, chunk_indices=indices)
        # Also exercise the supported variable NTD path with identical lengths.
        tensors, cu, indices = _inputs(torch, "NTD", tokens=tokens, varlen=True)
        for explicit in (None, indices):
            result = chunk_kda_bwd_prepare(**tensors, scale=0.125, layout="NTD", cu_seqlens=cu, chunk_indices=explicit)
            for value, (shape, dtype) in zip(result, _expected(torch, "NTD", 1, 2, tokens)):
                assert tuple(value.shape) == shape and value.dtype == dtype
        return
    result = chunk_kda_bwd_prepare(**tensors, scale=0.125, layout="TND", cu_seqlens=cu)
    for value, (shape, dtype) in zip(result, _expected(torch, "TND", 1, 2, tokens)):
        assert tuple(value.shape) == shape and value.dtype == dtype
    # An explicit canonical list must produce the same contract.
    result = chunk_kda_bwd_prepare(**tensors, scale=0.125, layout="TND", cu_seqlens=cu, chunk_indices=indices)
    for value, (shape, dtype) in zip(result, _expected(torch, "TND", 1, 2, tokens)):
        assert tuple(value.shape) == shape and value.dtype == dtype


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
@pytest.mark.parametrize("state_v_first", [False, True])
def test_state_orientation(backend, state_v_first):
    """
    Feature: bwd-prepare state orientation.
    Description: Run both [K,V] and [V,K] state interpretations.
    Expectation: Both are accepted and the dq_raw contract is unchanged.
    """
    _, torch = backend
    from fla_npu.ops.ascendc import chunk_kda_bwd_prepare

    tensors, _, _ = _inputs(torch, "BNSD")
    result = chunk_kda_bwd_prepare(**tensors, scale=0.125, layout="BNSD", state_v_first=state_v_first)
    for value, (shape, dtype) in zip(result, _expected(torch, "BNSD", 2, 2, 64)):
        assert tuple(value.shape) == shape and value.dtype == dtype


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_error_contract(backend):
    """
    Feature: bwd-prepare documented rejections.
    Description: Trigger the adapter and bridge level argument checks.
    Expectation: Invalid metadata and layout/rank mismatches raise RuntimeError synchronously.
    """
    _, torch = backend
    from fla_npu.ops.ascendc import chunk_kda_bwd_prepare

    tensors, cu, _ = _inputs(torch, "TND", varlen=True)
    with pytest.raises(RuntimeError, match="chunk_indices requires cu_seqlens"):
        chunk_kda_bwd_prepare(**tensors, scale=0.125, layout="TND", chunk_indices=[0, 0])
    del cu
    tensors, _, _ = _inputs(torch, "BNSD")
    with pytest.raises(RuntimeError, match="layout"):
        chunk_kda_bwd_prepare(**tensors, scale=0.125, layout="TND")
    with pytest.raises(RuntimeError, match="layout"):
        chunk_kda_bwd_prepare(**tensors, scale=0.125, layout="NCHW")
    with pytest.raises(RuntimeError, match="chunk_size"):
        chunk_kda_bwd_prepare(**tensors, scale=0.125, layout="BNSD", chunk_size=32)
    with pytest.raises(RuntimeError, match="scale"):
        chunk_kda_bwd_prepare(**tensors, scale=float("inf"), layout="BNSD")
