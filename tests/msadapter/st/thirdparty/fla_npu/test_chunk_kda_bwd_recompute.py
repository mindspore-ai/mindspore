"""Public recompute contract, metadata and error handling for fla_npu on A5.

The upstream numerical golden lives in the paired real-torch_npu ATK test. This
file covers the public Python entry, dtype/shape contracts, optional gk,
chunk tails and synchronous rejection rules.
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
    """Record the real DUT binding next to the JUnit report."""
    os.environ.setdefault("DEVICE_ID", os.environ.get("DEVICE_ID", "0"))
    try:
        import msadapter as torch
        from fla_npu.ops.ascendc import chunk_kda_bwd_recompute

        api_file = Path(inspect.getsourcefile(chunk_kda_bwd_recompute)).resolve()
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


def _bf16(shape, seed):
    rng = np.random.default_rng(seed)
    values = (rng.standard_normal(shape) * 0.5).astype(np.float32)
    bits = values.view(np.uint32)
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(np.float32)


def _make_inputs(torch, *, batch=1, hk=1, hv=1, tokens=64, g_dtype=None,
                 beta_dtype=None, with_dt_bias=True):
    """Build deterministic dense BNSD inputs with actual BF16/FP32 dtypes."""
    if g_dtype is None:
        g_dtype = torch.bfloat16
    if beta_dtype is None:
        beta_dtype = torch.bfloat16

    def bf(shape, seed):
        return torch.tensor(_bf16(shape, seed), dtype=torch.bfloat16).npu()

    def fp32(shape, seed):
        return torch.tensor((np.random.default_rng(seed).standard_normal(shape) * 0.1).astype(np.float32)).npu()

    v = bf((batch, hv, tokens, 128), 3)
    g_value = _bf16((batch, hv, tokens, 128), 4)
    beta_value = _bf16((batch, hv, tokens), 5)
    inputs = {
        "q": bf((batch, hk, tokens, 128), 1),
        "k": bf((batch, hk, tokens, 128), 2),
        "v": v,
        "g": torch.tensor(g_value).npu().to(g_dtype),
        "beta": torch.tensor(beta_value).npu().to(beta_dtype),
        "a": bf((batch, hv, tokens, 64), 6),
        "A_log": fp32((hv,), 7),
    }
    if with_dt_bias:
        inputs["dt_bias"] = fp32((hv, 128), 8)
    return inputs


def _call(torch, function, inputs, **overrides):
    kwargs = {"A_log": inputs.get("A_log"), "dt_bias": inputs.get("dt_bias")}
    kwargs.update(overrides)
    return function(inputs["q"], inputs["k"], inputs["v"], inputs["g"], inputs["beta"], inputs["a"],
                    kwargs.pop("chunk_size", 64), **kwargs)


def _assert_outputs(torch, result, inputs, *, use_gate=True):
    """Surface asynchronous errors before checking the output contract."""
    torch.npu.synchronize()
    assert isinstance(result, tuple) and len(result) == 5
    g = inputs["g"]
    v = inputs["v"]
    expected = [(g.shape, torch.float32) if use_gate else (None, type(None)),
                (v.shape, torch.bfloat16), (v.shape, torch.bfloat16),
                (g.shape, torch.bfloat16), (g.shape, torch.bfloat16)]
    for value, (shape, dtype) in zip(result, expected):
        if shape is None:
            assert value is None
            continue
        assert tuple(value.shape) == tuple(shape)
        assert value.dtype == dtype
        assert value.device.type == "npu"
        assert value.device.index == int(os.environ.get("DEVICE_ID", "0"))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=512.0)
def test_public_signature_and_aliases():
    """
    Feature: recompute public entry and alias.
    Description: Import the operator from the documented package path and inspect its signature.
    Expectation: The alias is the same object and all upstream keyword defaults are preserved.
    """
    from fla_npu.ops import ascendc
    from fla_npu.ops.ascendc import chunk_kda_bwd_recompute, npu_chunk_kda_bwd_recompute

    assert chunk_kda_bwd_recompute is npu_chunk_kda_bwd_recompute
    assert ascendc.chunk_kda_bwd_recompute is chunk_kda_bwd_recompute
    signature = inspect.signature(chunk_kda_bwd_recompute)
    params = signature.parameters
    assert list(params)[:7] == ["q", "k", "v", "g", "beta", "a", "chunk_size"]
    assert params["chunk_size"].default is inspect.Parameter.empty
    for name in ("A_log", "dt_bias", "cu_seqlens", "chunk_indices", "use_gate_in_kernel",
                 "use_exp2", "lower_bound", "input_layout"):
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY
    defaults = {name: parameter.default for name, parameter in params.items()}
    assert defaults["A_log"] is None and defaults["dt_bias"] is None
    assert defaults["cu_seqlens"] is None and defaults["chunk_indices"] is None
    assert defaults["use_gate_in_kernel"] is True and defaults["use_exp2"] is True
    assert defaults["lower_bound"] == -5.0 and defaults["input_layout"] == "BNSD"


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=512.0)
def test_recompute_stream_and_metadata():
    """
    Feature: Variable-length recompute on a non-default stream.
    Description: Compare strided queries and Tensor metadata to contiguous inputs and host lists.
    Expectation: Every output agrees after stream synchronization.
    """
    import mindspore as ms
    import msadapter as torch
    from fla_npu.ops.ascendc import chunk_kda_bwd_recompute

    stream = ms.runtime.Stream()
    with ms.runtime.StreamCtx(stream):
        inputs = _make_inputs(torch, tokens=96)
        boundaries = [0, 32, 96]
        indices = [0, 0, 1, 0]
        expected = _call(torch, chunk_kda_bwd_recompute, inputs, input_layout="NTD",
                         cu_seqlens=boundaries, chunk_indices=indices)
        inputs["q"] = inputs["q"].transpose(2, 3).contiguous().transpose(2, 3)
        assert not inputs["q"].is_contiguous()
        actual = _call(torch, chunk_kda_bwd_recompute, inputs, input_layout="NTD",
                       cu_seqlens=ms.Tensor(boundaries, ms.int64), chunk_indices=ms.Tensor(indices, ms.int64))
    stream.synchronize()
    for left, right in zip(actual, expected):
        np.testing.assert_array_equal(left.float().cpu().numpy(), right.float().cpu().numpy())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=512.0)
def test_output_contract_bnsd():
    """
    Feature: recompute five-output contract.
    Description: Run the dense BNSD operator with all documented inputs.
    Expectation: gk is FP32; w/u/qg/kg are BF16 with the documented head-major shapes.
    """
    import msadapter as torch

    from fla_npu.ops.ascendc import chunk_kda_bwd_recompute

    torch.npu.set_device(int(os.environ.get("DEVICE_ID", "0")))
    inputs = _make_inputs(torch)
    result = _call(torch, chunk_kda_bwd_recompute, inputs)
    _assert_outputs(torch, result, inputs)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=512.0)
@pytest.mark.parametrize("tokens", [16, 63, 64, 65, 129])
def test_chunk_tails(tokens):
    """
    Feature: recompute chunk boundary handling.
    Description: Run the last partial chunk and the first full multi-chunk sizes.
    Expectation: The five output shapes and dtypes follow g/v even when T is not a multiple of 64.
    """
    import msadapter as torch

    from fla_npu.ops.ascendc import chunk_kda_bwd_recompute

    torch.npu.set_device(int(os.environ.get("DEVICE_ID", "0")))
    inputs = _make_inputs(torch, tokens=tokens)
    result = _call(torch, chunk_kda_bwd_recompute, inputs)
    _assert_outputs(torch, result, inputs)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=512.0)
def test_gqa_and_batch_shapes():
    """
    Feature: recompute GQA expansion and batch handling.
    Description: Run HK=1/HV=2 and HK=2/HV=4 with an integer batch and a tail chunk.
    Expectation: Outputs follow the value heads and keep all five documented shapes/dtypes.
    """
    import msadapter as torch

    from fla_npu.ops.ascendc import chunk_kda_bwd_recompute

    torch.npu.set_device(int(os.environ.get("DEVICE_ID", "0")))
    for batch, hk, hv, tokens in ((1, 1, 2, 64), (2, 2, 4, 129)):
        inputs = _make_inputs(torch, batch=batch, hk=hk, hv=hv, tokens=tokens)
        result = _call(torch, chunk_kda_bwd_recompute, inputs)
        _assert_outputs(torch, result, inputs)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=512.0)
@pytest.mark.parametrize("g_dtype,beta_dtype", [
    ("bf16", "bf16"), ("fp32", "bf16"), ("bf16", "fp32"), ("fp32", "fp32")])
def test_gate_beta_dtype_contracts(g_dtype, beta_dtype):
    """
    Feature: recompute g/beta dtype support.
    Description: Run all BF16/FP32 pairs while q/k/v/A remain BF16.
    Expectation: qg/kg/c remain BF16; gk is FP32 and follows g's shape.
    """
    import msadapter as torch

    from fla_npu.ops.ascendc import chunk_kda_bwd_recompute

    torch.npu.set_device(int(os.environ.get("DEVICE_ID", "0")))
    dtypes = {"bf16": torch.bfloat16, "fp32": torch.float32}
    inputs = _make_inputs(torch, g_dtype=dtypes[g_dtype], beta_dtype=dtypes[beta_dtype])
    result = _call(torch, chunk_kda_bwd_recompute, inputs)
    _assert_outputs(torch, result, inputs)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=512.0)
@pytest.mark.parametrize("with_log", [True, False])
def test_optional_gk_none(with_log):
    """
    Feature: recompute optional gate-cumsum output.
    Description: Call with use_gate_in_kernel=False, with and without A_log.
    Expectation: The public gk slot is None and the four recomputed tensors keep their contract.
    """
    import msadapter as torch

    from fla_npu.ops.ascendc import chunk_kda_bwd_recompute

    torch.npu.set_device(int(os.environ.get("DEVICE_ID", "0")))
    inputs = _make_inputs(torch)
    if not with_log:
        inputs.pop("A_log")
    result = _call(torch, chunk_kda_bwd_recompute, inputs, use_gate_in_kernel=False)
    _assert_outputs(torch, result, inputs, use_gate=False)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=512.0)
def test_nondefault_gate_options():
    """
    Feature: recompute optional gate attributes.
    Description: Run use_exp2=False, lower_bound=-1.5, dt_bias=None and input_layout="NTD".
    Expectation: All documented pass-through options execute and preserve the five-output contract.
    """
    import msadapter as torch

    from fla_npu.ops.ascendc import chunk_kda_bwd_recompute

    torch.npu.set_device(int(os.environ.get("DEVICE_ID", "0")))
    inputs = _make_inputs(torch)
    result = _call(torch, chunk_kda_bwd_recompute, inputs, use_exp2=False, lower_bound=-1.5,
                   dt_bias=None, input_layout="NTD")
    _assert_outputs(torch, result, inputs)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=512.0)
def test_invalid_layout_raises_value_error():
    """
    Feature: recompute reserved input_layout rejection.
    Description: Pass BSND and TND, which upstream host policy does not accept for this raw stage.
    Expectation: A synchronous ValueError names the two accepted layouts; no kernel is launched.
    """
    import msadapter as torch

    from fla_npu.ops.ascendc import chunk_kda_bwd_recompute

    inputs = _make_inputs(torch)
    for layout in ("BSND", "TND"):
        with pytest.raises(ValueError, match="Recompute input_layout must be BNSD or NTD"):
            _call(torch, chunk_kda_bwd_recompute, inputs, input_layout=layout)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=512.0)
@pytest.mark.parametrize("size", [32, 64.9])
def test_reject_invalid_chunk_size(size):
    """
    Feature: Recompute chunk size validation.
    Description: Supply an unsupported size or a fractional value that would truncate to 64.
    Expectation: The API rejects the value before converting it to an integer.
    """
    import msadapter as torch
    from fla_npu.ops.ascendc import chunk_kda_bwd_recompute

    inputs = _make_inputs(torch)
    with pytest.raises(RuntimeError, match="chunk_size must be 64"):
        _call(torch, chunk_kda_bwd_recompute, inputs, chunk_size=size)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=512.0)
def test_default_gate_requires_log():
    """
    Feature: Recompute gate inputs.
    Description: Omit A_log while using the default enabled gate.
    Expectation: The public entry reports the missing gate parameter synchronously.
    """
    import msadapter as torch
    from fla_npu.ops.ascendc import chunk_kda_bwd_recompute

    inputs = _make_inputs(torch)
    inputs.pop("A_log")
    with pytest.raises(RuntimeError, match="A_log is required when use_gate_in_kernel=True"):
        chunk_kda_bwd_recompute(**inputs, chunk_size=64)
