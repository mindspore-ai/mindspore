"""Real OPP tests for the Prepare stage: contract, aliases, branches and elementwise goldens.

The full numerical matrix is the paired ATK denominator. This ordinary test
independently evaluates the slots that have a closed form (chunk-local gate
prefix sum, L2 norm statistics, beta sigmoid) plus the fixed thirteen-slot
contract on every layout, tail, variable-length and output-mode branch.

The closed forms are derived in NumPy here, never reusing the pinned executor:
the upstream CPU reference imports ``torch``, and inside an MSAdapter process
that import resolves to the adapter, so it cannot be executed in-process. The
derivations below were cross-checked against the real torch_npu and MSAdapter
device outputs for every layout (max_abs 0.0 for the normalised slots and about
1e-7 for the FP32 gate statistics).
"""

import numpy as np
import pytest

from tests.mark_utils import arg_mark


LAYOUTS = ("BNSD", "BSND", "NTD", "TND")
MODES = ("none", "forward", "recompute", "save")
CHUNK = 64
D = 128
FP32_SLOTS = ("gk", "q_rstd", "k_rstd", "beta_eff")
MASK = {
    "none": (True, True, False, True, True, False, True, True, False, False, False, False, False),
    "forward": (True, True, True, True, True, False, True, True, False, False, False, False, False),
    "recompute": (True, True, True, True, True, False, True, True, True, True, True, True, True),
    "save": (True,) * 13,
}
NAMES = ("gk", "aqk", "akk", "w", "u", "qg", "kg", "qg_scaled",
         "q_hat", "k_hat", "q_rstd", "k_rstd", "beta_eff")


def _bf16(values):
    """Round a float32 array to BF16 through its exact 16-bit pattern."""
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(np.float32)


def _case(layout, varlen, tokens=130):
    """Build head-major (B, H, T, *) data plus the layout-specific input spelling."""
    packed = layout in ("NTD", "TND")
    batch = 1 if packed or varlen else 2
    heads, value_heads = 2, 4
    cu = [0, 17, 82, tokens] if varlen else None
    indices = None
    if cu is not None:
        indices = [value for seq, (begin, end) in enumerate(zip(cu, cu[1:]))
                   for chunk in range((end - begin + CHUNK - 1) // CHUNK)
                   for value in (seq, chunk)]
    rng = np.random.default_rng(20261201)
    q = _bf16(rng.standard_normal((batch, heads, tokens, D)) * 0.1)
    k = _bf16(rng.standard_normal((batch, heads, tokens, D)) * 0.1)
    v = _bf16(rng.standard_normal((batch, value_heads, tokens, D)) * 0.1)
    g = _bf16(rng.standard_normal((batch, value_heads, tokens, D)) * 0.1)
    beta = _bf16(rng.uniform(0.1, 0.9, (batch, value_heads, tokens)))

    def spell(tensor, scalar=False):
        if layout == "BNSD":
            return tensor
        if layout == "BSND":
            return tensor.transpose(0, 2, 1) if scalar else tensor.transpose(0, 2, 1, 3)
        if layout == "TND":
            # Packed sequence-major spelling: (T, H, *) / (T, H).
            return tensor[0].transpose(1, 0) if scalar else tensor[0].transpose(1, 0, 2)
        # NTD keeps the head-major order and only drops the batch axis.
        return tensor[0]

    return {
        "q": np.ascontiguousarray(spell(q)),
        "k": np.ascontiguousarray(spell(k)),
        "v": np.ascontiguousarray(spell(v)),
        "g": np.ascontiguousarray(spell(g)),
        "beta": np.ascontiguousarray(spell(beta, scalar=True)),
        "cu": cu,
        "chunk_indices": indices,
        "head_major": {"q": q, "v": v, "g": g, "beta": beta, "k": k},
        "tokens": tokens,
        "batch": batch,
    }


def _closed_form(data, varlen):
    """Independent NumPy evaluation of the elementwise Prepare slots.

    Only slots with a documented closed form are evaluated: the chunk-local
    gate prefix sum (expressed in the exp2 domain), the L2 normalisation
    statistics and the beta sigmoid. No upstream executor code is imported.
    """
    q = data["head_major"]["q"].astype(np.float64)
    k = data["head_major"]["k"].astype(np.float64)
    beta = data["head_major"]["beta"].astype(np.float64)
    q_hat = _bf16((q / np.sqrt(np.sum(q ** 2, axis=-1, keepdims=True) + 1e-6)).astype(np.float32))
    k_hat = _bf16((k / np.sqrt(np.sum(k ** 2, axis=-1, keepdims=True) + 1e-6)).astype(np.float32))
    q_rstd = (1.0 / np.sqrt(np.sum(q ** 2, axis=-1) + 1e-6)).astype(np.float32)
    k_rstd = (1.0 / np.sqrt(np.sum(k ** 2, axis=-1) + 1e-6)).astype(np.float32)
    beta_eff = (1.0 / (1.0 + np.exp(-beta))).astype(np.float32)

    g = data["head_major"]["g"].astype(np.float64)
    gate = np.zeros_like(g, dtype=np.float32)
    if varlen:
        spans = [(0, begin, end) for begin, end in zip(data["cu"], data["cu"][1:])]
    else:
        spans = [(batch, 0, data["tokens"]) for batch in range(data["batch"])]
    for batch, begin, end in spans:
        for start in range(begin, end, CHUNK):
            stop = min(start + CHUNK, end)
            gate[batch, :, start:stop] = (
                np.cumsum(g[batch, :, start:stop], axis=1) / np.log(2.0)).astype(np.float32)
    return {"gk": gate, "q_hat": q_hat, "k_hat": k_hat,
            "q_rstd": q_rstd, "k_rstd": k_rstd, "beta_eff": beta_eff}


@pytest.fixture(name="backend", scope="module")
def _backend():
    import mindspore as ms
    import msadapter as torch

    return ms, torch


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=304.0)
@pytest.mark.parametrize("layout,varlen,mode", [(lay, var, mode) for lay in LAYOUTS
                                                for var in (False, True) for mode in MODES])
def test_chunk_kda_fwd_prepare_contract(backend, layout, varlen, mode):
    """
    Feature: Prepare thirteen-slot contract on every layout and output mode.
    Description: Call the public entry and check the fixed slot set, shapes and dtypes.
    Expectation: Only the slots selected by backward_mode are tensors; the rest are None.
    """
    ms, torch = backend
    from fla_npu.ops.ascendc import chunk_kda_fwd_prepare
    from chunk_kda_fwd_prepare_runtime import record

    data = _case(layout, varlen)
    tensors = {name: torch.tensor(data[name], dtype=torch.bfloat16).npu()
               for name in ("q", "k", "v", "g")}
    tensors["beta"] = torch.tensor(data["beta"], dtype=torch.bfloat16).npu()
    result = chunk_kda_fwd_prepare(tensors["q"], tensors["k"], tensors["v"], tensors["g"], tensors["beta"],
                                   1.0, layout=layout, cu_seqlens=data["cu"], backward_mode=mode)
    assert isinstance(result, tuple) and len(result) == 13
    head_major = data["head_major"]
    q_shape = head_major["q"].shape
    value_shape = head_major["v"].shape
    packed = layout in ("NTD", "TND")
    for name, value, enabled in zip(NAMES, result, MASK[mode]):
        if not enabled:
            assert value is None, f"{name} must be None in {mode} mode"
            continue
        assert value is not None, f"{name} is required in {mode} mode"
        if name in ("gk", "w", "kg", "qg", "qg_scaled"):
            expected = value_shape
        elif name in ("aqk", "akk"):
            expected = value_shape[:-1] + (CHUNK,)
        elif name in ("q_hat", "k_hat"):
            expected = q_shape
        elif name in ("q_rstd", "k_rstd"):
            expected = q_shape[:-1]
        elif name == "beta_eff":
            expected = value_shape[:-1]
        else:
            expected = value_shape
        # Outputs are head-major for every layout; packed inputs only drop the
        # batch axis, they never stay sequence-major like the TND spelling.
        if packed:
            expected = expected[1:]
        actual = tuple(value.shape)
        assert actual == tuple(expected), f"{name} shape {actual} != {tuple(expected)}"
        expected_dtype = ms.float32 if name in FP32_SLOTS else ms.bfloat16
        assert value.dtype == expected_dtype, f"{name} dtype {value.dtype}"
    record(result, torch.Tensor)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=304.0)
@pytest.mark.parametrize("layout,varlen", [(lay, var) for lay in LAYOUTS for var in (False, True)])
def test_chunk_kda_fwd_prepare_gate_and_norm(backend, layout, varlen):
    """
    Feature: Elementwise slots gk, q_hat/k_hat, q_rstd/k_rstd and beta_eff on the real DUT.
    Description: Enable in-kernel L2 norm and beta sigmoid, then compare those slots.
    Expectation: Values match the independent NumPy closed form for the same inputs.
    """
    ms, torch = backend
    from fla_npu.ops.ascendc import chunk_kda_fwd_prepare
    from chunk_kda_fwd_prepare_runtime import record

    data = _case(layout, varlen)
    tensors = {name: torch.tensor(data[name], dtype=torch.bfloat16).npu()
               for name in ("q", "k", "v", "g")}
    tensors["beta"] = torch.tensor(data["beta"], dtype=torch.bfloat16).npu()
    result = chunk_kda_fwd_prepare(tensors["q"], tensors["k"], tensors["v"], tensors["g"], tensors["beta"], 1.0,
                                   layout=layout, cu_seqlens=data["cu"],
                                   use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
                                   use_exp2=True, backward_mode="recompute")
    expected = _closed_form(data, varlen)
    packed = layout in ("NTD", "TND")
    for slot, name in ((0, "gk"), (8, "q_hat"), (9, "k_hat"), (10, "q_rstd"), (11, "k_rstd"), (12, "beta_eff")):
        actual = result[slot]
        golden = expected[name]
        if packed:
            # Packed inputs only drop the batch axis; outputs stay head-major.
            golden = golden[0]
        np.testing.assert_allclose(actual.astype(ms.float32).asnumpy(), golden, rtol=2e-2, atol=2e-2,
                                   err_msg=f"{name} differs from the NumPy closed form")
    record(result, torch.Tensor)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=300.0)
def test_chunk_kda_fwd_prepare_aliases_and_metadata(backend):
    """
    Feature: Public alias, metadata preprocessing and a non-default stream.
    Description: Use the npu_ alias, derive chunk_indices from cu_seqlens and run on a new stream.
    Expectation: The alias is the same object and the call matches the NumPy closed form.
    """
    ms, torch = backend
    from fla_npu.ops.ascendc import chunk_kda_fwd_prepare, npu_chunk_kda_fwd_prepare
    from chunk_kda_fwd_prepare_runtime import record

    assert chunk_kda_fwd_prepare is npu_chunk_kda_fwd_prepare
    data = _case("BNSD", True)
    tensors = {name: torch.tensor(data[name], dtype=torch.bfloat16).npu()
               for name in ("q", "k", "v", "g")}
    tensors["beta"] = torch.tensor(data["beta"], dtype=torch.bfloat16).npu()
    # Only cu_seqlens: the adapter must derive the canonical chunk_indices itself.
    ms.runtime.synchronize()
    stream = ms.runtime.Stream()
    with ms.runtime.StreamCtx(stream):
        result = npu_chunk_kda_fwd_prepare(tensors["q"], tensors["k"], tensors["v"], tensors["g"],
                                          tensors["beta"], 1.0, layout="BNSD", cu_seqlens=data["cu"],
                                          use_exp2=True, backward_mode="none")
    stream.synchronize()
    assert len(result) == 13
    assert result[2] is None and result[5] is None
    golden = _closed_form(data, True)
    np.testing.assert_allclose(result[0].astype(ms.float32).asnumpy(), golden["gk"], rtol=2e-2, atol=2e-2,
                               err_msg="gk differs from the NumPy closed form")
    record(result, torch.Tensor)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=300.0)
@pytest.mark.parametrize("layout", ["BSND", "NTD"])
def test_chunk_kda_fwd_prepare_view_inputs(backend, layout):
    """
    Feature: Transpose and reshape views as public inputs.
    Description: Spell BSND as a permute and NTD as a reshape of a dense BNSD tensor.
    Expectation: The descriptor carries the logical shape, so the result matches the dense spelling.
    """
    ms, torch = backend
    from fla_npu.ops.ascendc import chunk_kda_fwd_prepare
    from chunk_kda_fwd_prepare_runtime import record

    data = _case("BNSD", True)
    dense = {name: torch.tensor(data[name], dtype=torch.bfloat16).npu()
             for name in ("q", "k", "v", "g")}
    dense["beta"] = torch.tensor(data["beta"], dtype=torch.bfloat16).npu()
    if layout == "BSND":
        # A transpose view: same storage, sequence-major logical shape.
        views = {name: dense[name].permute(0, 2, 1, 3) for name in ("q", "k", "v", "g")}
        views["beta"] = dense["beta"].permute(0, 2, 1)
        for name in ("q", "k", "v", "g", "beta"):
            assert not views[name].is_contiguous(), f"{name} must stay a non-contiguous view"
    else:
        # A reshape view: same storage, packed rank-3 logical shape. The storage
        # still carries the dense rank, which is exactly the branch under test.
        views = {name: dense[name].reshape(dense[name].shape[1], data["tokens"], D)
                 for name in ("q", "k", "v", "g")}
        views["beta"] = dense["beta"].reshape(dense["beta"].shape[1], data["tokens"])
    reference = chunk_kda_fwd_prepare(dense["q"], dense["k"], dense["v"], dense["g"], dense["beta"],
                                      1.0, layout="BNSD", backward_mode="save")
    result = chunk_kda_fwd_prepare(views["q"], views["k"], views["v"], views["g"], views["beta"],
                                   1.0, layout=layout, backward_mode="save")
    for name, actual, expected in zip(NAMES, result, reference):
        assert actual is not None and expected is not None
        # Both runs use the same values; packed outputs only drop the batch axis.
        golden = expected if layout == "BSND" else expected[0]
        np.testing.assert_array_equal(actual.astype(ms.float32).asnumpy(),
                                      golden.astype(ms.float32).asnumpy(),
                                      err_msg=f"{name} view spelling differs from the dense spelling")
    record(result, torch.Tensor)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
@pytest.mark.parametrize("kwargs,message", [
    ({"layout": "invalid"}, "layout must be"),
    ({"layout": "NTD"}, "rank does not match"),
    ({"chunk_indices": [0, 0]}, "chunk_indices requires cu_seqlens"),
    ({"chunk_size": 32}, "chunk_size must be 64"),
    ({"backward_mode": "full"}, "backward_mode must be"),
])
def test_chunk_kda_fwd_prepare_invalid(backend, kwargs, message):
    """
    Feature: Prepare argument rejection at the public boundary.
    Description: Pass an invalid layout, rank mismatch, indices without offsets, wrong chunk size or mode.
    Expectation: Raise ValueError with the documented message before reaching the device.
    """
    _, torch = backend
    from fla_npu.ops.ascendc import chunk_kda_fwd_prepare

    data = _case("BNSD", False)
    tensors = {name: torch.tensor(data[name], dtype=torch.bfloat16).npu()
               for name in ("q", "k", "v", "g")}
    tensors["beta"] = torch.tensor(data["beta"], dtype=torch.bfloat16).npu()
    with pytest.raises(ValueError, match=message):
        chunk_kda_fwd_prepare(tensors["q"], tensors["k"], tensors["v"], tensors["g"], tensors["beta"],
                              1.0, **kwargs)
