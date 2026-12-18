"""Public bwd-finalize contract, metadata and error handling.

The upstream ATK CPU reference for this operator is an all-zero ABI placeholder,
so it can never serve as a numerical golden. Numerical acceptance lives in the
paired real-torch_npu entry; the cases here check the public call contract.
"""
import hashlib
import inspect
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.mark_utils import arg_mark

BF16 = "bfloat16"


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module", autouse=True)
def _runtime_provenance(request):
    """Record the real DUT binding next to the JUnit report.

    The host refuses a passing pytest run whose report cannot show which MSAdapter
    library API the process actually bound, so the module records it itself.
    """
    os.environ.setdefault("DEVICE_ID", os.environ.get("DEVICE_ID", "0"))
    api_file = None
    extension = None
    mindspore_path = None
    device = None
    device_type = None
    try:
        import msadapter as torch
        from fla_npu.ops.ascendc import chunk_kda_bwd_finalize

        api_file = Path(inspect.getsourcefile(chunk_kda_bwd_finalize)).resolve()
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


def _inputs(torch, layout, tokens=64, batch=2, heads=2, varlen=False, beta_dtype=None, raw_dtype=None,
            with_rstd=False):
    """Create deterministic inputs for the declared layout and optional tensors."""
    rank3 = layout in ("NTD", "TND")
    heads_, batch_ = heads, (1 if (rank3 or varlen) else batch)
    q_shape = (heads_, tokens, 128) if rank3 else (batch_, heads_, tokens, 128)
    low_shape = q_shape[:-1] + (64,)
    chunks = (tokens + 63) // 64
    # dense and packed states both carry one state chunk per token chunk
    state_shape = (chunks, heads_, 128, 128) if rank3 else (batch_, chunks, heads_, 128, 128)
    def bf(shape, seed):
        return torch.tensor(_bf16(shape, seed), dtype=torch.bfloat16).npu()

    def fp(shape, seed):
        return torch.tensor(_bf16(shape, seed), dtype=torch.float32).npu()
    tensors = {
        "q": bf(q_shape, 1), "k": bf(q_shape, 2), "v": bf(q_shape, 3),
        "gk": fp(q_shape, 4),
        "raw_g": bf(q_shape, 5) if raw_dtype == "bf16" else fp(q_shape, 5),
        "beta": bf(q_shape[:-1], 6) if beta_dtype == "bf16" else fp(q_shape[:-1], 6),
        "a_log": fp((heads_,), 7), "dt_bias": fp((heads_, 128), 8),
        "akk": bf(low_shape, 9), "v_new": bf(q_shape, 10),
        "h": bf(state_shape, 11), "dh": bf(state_shape, 12),
        "dv_scan": bf(q_shape, 13), "d_aqk": fp(low_shape, 14), "dq_raw": fp(q_shape, 15),
    }
    if with_rstd:
        rstd = fp(q_shape[:-1], 16)
        tensors["q_rstd"] = rstd
        tensors["k_rstd"] = rstd
    return tensors


def _expected(torch, tensors, layout):
    q_shape = list(tensors["q"].shape)
    rank3 = len(q_shape) == 3
    first = 0 if rank3 else 1
    token = list(q_shape)
    if layout in ("BSND", "TND"):
        token[first], token[first + 1] = token[first + 1], token[first]
    qkv = token if layout in ("BSND", "TND") else q_shape
    return [(tuple(qkv), torch.bfloat16)] * 3 + [
        (tuple(token[:-1]), tensors["beta"].dtype),
        (tuple(token), tensors["raw_g"].dtype),
        (tuple(tensors["a_log"].shape), torch.float32),
        (tuple(tensors["dt_bias"].shape), torch.float32),
    ]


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
    Feature: bwd-finalize public entry and alias.
    Description: Import the operator from its documented module paths.
    Expectation: The alias is the same object and the signature keeps the upstream defaults.
    """
    from fla_npu.ops import ascendc
    from fla_npu.ops.ascendc import chunk_kda_bwd_finalize, npu_chunk_kda_bwd_finalize

    assert chunk_kda_bwd_finalize is npu_chunk_kda_bwd_finalize
    assert ascendc.chunk_kda_bwd_finalize is chunk_kda_bwd_finalize
    signature = inspect.signature(chunk_kda_bwd_finalize)
    parameters = signature.parameters
    for name in ("scale", "lower_bound", "chunk_size", "safe_gate", "use_gate_in_kernel", "use_exp2",
                 "state_v_first", "q_rstd", "k_rstd", "cu_seqlens", "chunk_indices",
                 "use_beta_sigmoid_in_kernel", "allow_neg_eigval", "output_layout"):
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
    defaults = {name: parameter.default for name, parameter in parameters.items()}
    assert defaults["lower_bound"] == -5.0 and defaults["chunk_size"] == 64
    assert defaults["safe_gate"] is True and defaults["use_exp2"] is True
    assert defaults["state_v_first"] is False and defaults["output_layout"] is None


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=296.0)
@pytest.mark.parametrize("layout", ["BSND", "BNSD", "TND", "NTD"])
def test_output_contract_all_layouts(backend, layout):
    """
    Feature: bwd-finalize output shapes and dtypes for every layout.
    Description: Execute rank-4 and packed layouts and inspect the seven returned gradients.
    Expectation: Shapes/dtypes follow the input layout contract and all outputs stay on npu:0.
    """
    _, torch = backend
    from fla_npu.ops.ascendc import chunk_kda_bwd_finalize

    tensors = _inputs(torch, layout)
    result = chunk_kda_bwd_finalize(**tensors, scale=0.125, output_layout=layout)
    assert isinstance(result, tuple) and len(result) == 7
    for value, (shape, dtype) in zip(result, _expected(torch, tensors, layout)):
        assert tuple(value.shape) == shape, f"{value.shape} != {shape}"
        assert value.dtype == dtype
        assert value.device.type == "npu" and value.device.index == int(os.environ.get("DEVICE_ID", "0"))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=296.0)
@pytest.mark.parametrize("tokens", [1, 63, 64, 65, 129])
def test_chunk_tails(backend, tokens):
    """
    Feature: bwd-finalize chunk-tail handling.
    Description: Run token counts around the chunk-64 boundary in the packed TND layout.
    Expectation: The state tensors and every gradient keep the documented shapes.
    """
    ms, torch = backend
    from fla_npu.ops.ascendc import chunk_kda_bwd_finalize

    tensors = _inputs(torch, "TND", tokens=tokens)
    result = chunk_kda_bwd_finalize(**tensors, scale=0.125, output_layout="TND")
    for value, (shape, dtype) in zip(result, _expected(torch, tensors, "TND")):
        assert tuple(value.shape) == shape and value.dtype == dtype
        assert value.device.type == "npu"
    del ms


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=296.0)
def test_varlen_metadata_and_rstd_pair(backend):
    """
    Feature: bwd-finalize variable-length metadata and the optional rstd pair.
    Description: Pass cu_seqlens with derived chunk_indices and both normalization statistics.
    Expectation: Accept canonical metadata with B=1 and return the documented gradients.
    """
    _, torch = backend
    import mindspore as ms
    from fla_npu.ops.ascendc import chunk_kda_bwd_finalize

    tensors = _inputs(torch, "TND", tokens=129, varlen=True, with_rstd=True)
    cu = [0, 0, 64, 129]
    indices = [entry for seq, (begin, end) in enumerate(zip(cu, cu[1:]))
               for chunk in range((end - begin + 63) // 64) for entry in (seq, chunk)]
    result = chunk_kda_bwd_finalize(**tensors, scale=0.125, output_layout="TND", cu_seqlens=cu,
                                    chunk_indices=ms.Tensor(indices, ms.int64))
    for value, (shape, dtype) in zip(result, _expected(torch, tensors, "TND")):
        assert tuple(value.shape) == shape and value.dtype == dtype


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=296.0)
def test_gate_dtypes_follow_inputs(backend):
    """
    Feature: d_beta/d_g dtype contract.
    Description: Run both raw_g and beta dtype combinations.
    Expectation: Each gradient matches its own input dtype while dq/dk/dv stay BF16.
    """
    _, torch = backend
    from fla_npu.ops.ascendc import chunk_kda_bwd_finalize

    for raw_dtype, beta_dtype in (("bf16", "fp32"), ("fp32", "bf16")):
        tensors = _inputs(torch, "BNSD", raw_dtype=raw_dtype, beta_dtype=beta_dtype)
        result = chunk_kda_bwd_finalize(**tensors, scale=0.125, output_layout="BNSD")
        assert result[3].dtype == tensors["beta"].dtype
        assert result[4].dtype == tensors["raw_g"].dtype
        assert result[5].dtype == torch.float32 and result[6].dtype == torch.float32


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=296.0)
def test_default_layout_and_error_contract(backend):
    """
    Feature: bwd-finalize defaults and documented rejections.
    Description: Rely on the default layout, then trigger each documented ValueError.
    Expectation: Rank-based defaults apply and invalid combinations raise ValueError.
    """
    _, torch = backend
    from fla_npu.ops.ascendc import chunk_kda_bwd_finalize

    tensors = _inputs(torch, "BNSD")
    result = chunk_kda_bwd_finalize(**tensors, scale=0.125)
    for value, (shape, dtype) in zip(result, _expected(torch, tensors, "BNSD")):
        assert tuple(value.shape) == shape and value.dtype == dtype

    tensors = _inputs(torch, "BNSD")
    with pytest.raises(ValueError, match="output_layout does not match"):
        chunk_kda_bwd_finalize(**tensors, scale=0.125, output_layout="TND")
    with pytest.raises(ValueError, match="allow_neg_eigval"):
        chunk_kda_bwd_finalize(**tensors, scale=0.125, allow_neg_eigval=True)
    with pytest.raises(ValueError, match="q_rstd and k_rstd"):
        chunk_kda_bwd_finalize(**tensors, scale=0.125, q_rstd=tensors["q"][..., 0])
    with pytest.raises(ValueError, match="chunk_indices requires cu_seqlens"):
        chunk_kda_bwd_finalize(**tensors, scale=0.125, chunk_indices=[0, 0])
    with pytest.raises(ValueError, match="q must have rank 3 or 4"):
        chunk_kda_bwd_finalize(**{**tensors, "q": tensors["q"].reshape(-1)[:128]}, scale=0.125)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=260.0)
def test_beta_sigmoid_branches(backend):
    """
    Feature: A2/A3 fused beta-sigmoid and negative-eigenvalue branches.
    Description: Enable the beta-sigmoid path and then the dependent neg-eigval path
    that the upstream op_host accepts on A2/A3.
    Expectation: Both execute and return the documented seven BF16/FP32 gradients.
    """
    _, torch = backend
    from fla_npu.ops.ascendc import chunk_kda_bwd_finalize

    for use_negeig in (False, True):
        tensors = _inputs(torch, "BNSD", tokens=64, batch=2, heads=2, beta_dtype="fp32", raw_dtype="fp32")
        import mindspore as ms
        if ms.hal.get_device_name(int(os.environ.get("DEVICE_ID", "0")), "Ascend").startswith("Ascend950"):
            with pytest.raises(RuntimeError, match="use_beta_sigmoid_in_kernel=true"):
                chunk_kda_bwd_finalize(**tensors, scale=0.125, output_layout="BNSD",
                                       use_beta_sigmoid_in_kernel=True, allow_neg_eigval=use_negeig)
                ms.runtime.synchronize()
            continue
        result = chunk_kda_bwd_finalize(**tensors, scale=0.125, output_layout="BNSD",
                                        use_beta_sigmoid_in_kernel=True, allow_neg_eigval=use_negeig)
        for value, (shape, dtype) in zip(result, _expected(torch, tensors, "BNSD")):
            assert tuple(value.shape) == shape and value.dtype == dtype


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=296.0)
def test_layout_permutation_invariance(backend):
    """
    Feature: output_layout is a pure re-spelling of one computation.
    Description: Run the identical logical case under BNSD and the token-major
    spelling, then undo the documented permutation.
    Expectation: The five layout-controlled gradients are bit-identical, so the
    layout argument never changes the math.
    """
    ms, torch = backend
    from fla_npu.ops.ascendc import chunk_kda_bwd_finalize

    tensors = _inputs(torch, "BNSD")
    head = chunk_kda_bwd_finalize(**tensors, scale=0.125, output_layout="BNSD")
    token = chunk_kda_bwd_finalize(**tensors, scale=0.125, output_layout="BSND")
    # BSND qkv/d_g are [B,T,H,D]; undo the T<->H swap before comparing.
    for index in range(3):
        assert torch.equal(token[index].transpose(1, 2).contiguous().to(ms.bfloat16), head[index])
    assert torch.equal(token[3].transpose(1, 2).contiguous(), head[3])
    assert torch.equal(token[4].transpose(1, 2).contiguous(), head[4])
    # a_log/dt_bias shapes do not depend on output_layout.
    assert torch.equal(token[5], head[5]) and torch.equal(token[6], head[6])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=300.0)
def test_packed_matches_dense_single_sequence(backend):
    """
    Feature: packed/varlen metadata is a pure squeeze of one dense sequence.
    Description: Generate the same single-sequence values once, run them as dense
    BNSD and as natively-built packed NTD/TND tensors with explicit metadata.
    Expectation: Every gradient equals the dense result re-spelled for the packed
    layout, so variable-length metadata never changes the computation.
    """
    ms, torch = backend
    from fla_npu.ops.ascendc import chunk_kda_bwd_finalize

    tokens, heads = 129, 2
    dense = _inputs(torch, "BNSD", tokens=tokens, batch=1)
    head = [value.astype(ms.float32).asnumpy() for value in
            chunk_kda_bwd_finalize(**dense, scale=0.125, output_layout="BNSD")]
    # Rebuild packed tensors from contiguous CPU payloads so the device tensor's
    # storage rank is the packed rank; reshaping a device view keeps the source
    # storage shape and the host rejects it as non-contiguous.
    packed = {}
    for name, value in dense.items():
        array = value.astype(ms.float32).asnumpy()
        target = list(value.shape) if name in ("a_log", "dt_bias") else list(value.shape)[1:]
        packed[name] = ms.Tensor(np.ascontiguousarray(array.reshape(target)), value.dtype).npu()
    cu = [0, tokens]
    indices = [entry for seq, (begin, end) in enumerate(zip(cu, cu[1:]))
               for chunk in range((end - begin + 63) // 64) for entry in (seq, chunk)]
    for layout in ("NTD", "TND"):
        result = [value.astype(ms.float32).asnumpy() for value in
                  chunk_kda_bwd_finalize(**packed, scale=0.125, output_layout=layout, cu_seqlens=cu,
                                         chunk_indices=indices)]

        def spell(value, dims, layout=layout):
            """[H, T, ...] -> NTD keeps order, TND swaps the two token axes."""
            packed_value = value.reshape(dims)
            order = (1, 0) if len(dims) == 2 else (1, 0, 2)
            return packed_value if layout == "NTD" else packed_value.transpose(order)

        # The dense reference keeps the batch axis of size 1; packed drops it.
        for index in range(3):
            np.testing.assert_array_equal(result[index], spell(head[index][0], (heads, tokens, 128)),
                                         err_msg=f"{layout} gradient {index}")
        np.testing.assert_array_equal(result[3], spell(head[3][0], (heads, tokens)),
                                     err_msg=f"{layout} d_beta")
        np.testing.assert_array_equal(result[4], spell(head[4][0], (heads, tokens, 128)),
                                     err_msg=f"{layout} d_g")
        np.testing.assert_array_equal(result[5], head[5], err_msg=f"{layout} d_a_log")
        np.testing.assert_array_equal(result[6], head[6], err_msg=f"{layout} d_dt_bias")
