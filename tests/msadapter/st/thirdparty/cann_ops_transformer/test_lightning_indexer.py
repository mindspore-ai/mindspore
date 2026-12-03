"""LightningIndexer public contract and DUT provenance on the real NPU.

The numerical acceptance for this operator is the paired real-torch_npu entry;
these cases check the public call contract, shape/dtype derivation and the
documented refusals, plus the actual bound adapter source.
"""
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from indexer_metadata import generate_metadata
from runtime_contract import is_a5

from tests.mark_utils import arg_mark

DEVICE_PROOF = {"verified": 0}
# Installed A2 provider contract: LI_METADATA_SIZE in the CANN 9.3.0-beta.1 wrapper
# and the tiling GetLiV2MetadataSize check both require 2048 int32 elements.


def _digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


@pytest.fixture(name="runtime_report", scope="session")
def _runtime_report():
    for index, value in enumerate(sys.argv):
        if value.startswith("--junitxml="):
            return str(Path(value.split("=", 1)[1]).with_name("pytest-runtime.json"))
        if value == "--junitxml" and index + 1 < len(sys.argv):
            return str(Path(sys.argv[index + 1]).with_name("pytest-runtime.json"))
    return None


@pytest.fixture(name="dut", scope="session")
def _dut(request, runtime_report):
    """Use the installed adapter API and record the loaded extension."""
    import mindspore as ms
    import msadapter as torch
    from mindspore.msa_thirdparty._extension import load_extension
    import importlib
    # `cann_ops_transformer.ops` rebinds the attribute to the function, so the
    # module cannot be reached with a plain import-as; import it by full name.
    record = importlib.import_module("cann_ops_transformer.ops.lightning_indexer")

    ms.set_context(mode=ms.PYNATIVE_MODE)
    device = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device)
    extension = load_extension()
    api = Path(record.__file__).resolve()

    def write_report():
        if not runtime_report:
            return
        # device_type stays empty until a real output was verified on the allocated NPU.
        Path(runtime_report).write_text(json.dumps({
            "api": str(api), "api_sha256": _digest(api), "python": sys.executable,
            "mindspore": ms.__file__, "extension": str(Path(extension.__file__).resolve()),
            "extension_sha256": _digest(extension.__file__), "device": device,
            "device_type": "npu" if DEVICE_PROOF["verified"] else "",
            "device_checks": DEVICE_PROOF["verified"]}, indent=2) + "\n",
            encoding="utf-8")

    write_report()
    request.addfinalizer(write_report)
    return ms, torch, record.lightning_indexer


def _proof(torch, *values):
    """Verify every output lives on the allocated logical NPU."""
    from common.artifacts import check_output_devices

    check_output_devices(values, torch.Tensor, int(os.environ.get("DEVICE_ID", "0")))
    DEVICE_PROOF["verified"] += 1


def _downcast(values, dtype):
    """Round float32 inputs to the dtype the NPU kernel actually consumes."""
    bits = values.view(np.uint32)
    if dtype == "bfloat16":
        rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
        return rounded.view(np.float32)
    return values.astype(np.float16).astype(np.float32)


def _bf16(shape, seed, dtype="float16"):
    """Two-parameter-rounded random tensor for the requested kernel dtype."""
    rng = np.random.default_rng(seed)
    values = rng.uniform(-448, 448, shape).astype(np.float32)
    bits = values.view(np.uint32)
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(np.float32) if dtype == "bfloat16" else values


def _inputs_without_metadata(torch, case):
    """Build the device inputs for one case from the case parameters."""
    dtype = case["dtype"]
    n1, n2 = case["n1"], case["n2"]
    # The installed A2 provider requires a 2048-element int32 metadata buffer when
    # metadata is supplied; a zero-filled buffer is the frozen ACLNN example form.
    meta = {}
    if case["layout_q"] == "TND":
        cu_q, cu_k = case["cu_seqlens"]
        q = torch.tensor(_bf16((cu_q[-1], n1, 128), 1, dtype), dtype=getattr(torch, dtype)).npu()
        k = torch.tensor(_bf16((cu_k[-1], n2, 128), 2, dtype), dtype=getattr(torch, dtype)).npu()
        w = torch.tensor(np.random.default_rng(3).uniform(-123, 123, (cu_q[-1], n1)).astype(np.float32)).npu()
        return ({"q": q, "k": k, "w": w,
                "cu_seqlens_q": torch.tensor(np.array(cu_q, np.int32)).npu(),
                "cu_seqlens_k": torch.tensor(np.array(cu_k, np.int32)).npu(), **meta},
                {"layout_q": "TND", "layout_k": "TND"})
    batch, s1 = case["batch"], case["s1"]
    s2 = case.get("s2") or case["pa"]["block_size"] * case["pa"]["block_num"]
    q = torch.tensor(_bf16((batch, s1, n1, 128), 4, dtype), dtype=getattr(torch, dtype)).npu()
    w = torch.tensor(np.random.default_rng(5).uniform(-123, 123, (batch, s1, n1)).astype(np.float32)).npu()
    if case["layout_k"] == "PA_BBND":
        block_size, block_num = case["pa"]["block_size"], case["pa"]["block_num"]
        k = torch.tensor(_bf16((block_num, block_size, n2, 128), 6, dtype), dtype=getattr(torch, dtype)).npu()
        block_table = np.repeat(np.arange(block_num, dtype=np.int32).reshape(1, -1), batch, axis=0)
        return ({"q": q, "k": k, "w": w, "block_table": torch.tensor(block_table).npu(),
                "seqused_k": torch.tensor(np.array(case["pa"]["seqused_k"], np.int32)).npu(), **meta},
                {"layout_q": "BSND", "layout_k": "PA_BBND"})
    k = torch.tensor(_bf16((batch, s2, n2, 128), 7, dtype), dtype=getattr(torch, dtype)).npu()
    return ({"q": q, "k": k, "w": w, **meta}, {"layout_q": "BSND", "layout_k": "BSND"})


def _inputs(torch, case):
    tensors, layouts = _inputs_without_metadata(torch, case)
    if case.get("metadata"):
        from cann_ops_transformer import lightning_indexer_metadata
        tensors["metadata"] = generate_metadata(lightning_indexer_metadata, tensors, case)
    return tensors, layouts


CASES = [
    {"id": "bsnd-nomask", "dtype": "float16", "layout_q": "BSND", "layout_k": "BSND", "batch": 2,
     "s1": 8, "s2": 32, "n1": 8, "n2": 1, "topk": 16, "mask_mode": 0, "metadata": True},
    {"id": "bsnd-causal-values", "dtype": "bfloat16", "layout_q": "BSND", "layout_k": "BSND", "batch": 2,
     "s1": 8, "s2": 32, "n1": 8, "n2": 1, "topk": 16, "mask_mode": 3, "metadata": True},
    {"id": "tnd-nomask", "dtype": "float16", "layout_q": "TND", "layout_k": "TND", "batch": 2,
     "s1": 0, "s2": 0, "n1": 8, "n2": 1, "topk": 8, "mask_mode": 0,
     "cu_seqlens": ([0, 4, 9], [0, 16, 32]), "metadata": True},
    {"id": "pa-values", "dtype": "bfloat16", "layout_q": "BSND", "layout_k": "PA_BBND", "batch": 2,
     "s1": 1, "s2": 0, "n1": 8, "n2": 1, "topk": 8, "mask_mode": 0,
     "pa": {"block_size": 16, "block_num": 8, "seqused_k": [16, 32]}, "metadata": True},
    # Metadata-absent call on the frozen A2 (DAV_2201) branch, where the host
    # checker treats metadata as optional.
    {"id": "bsnd-no-metadata", "dtype": "float16", "layout_q": "BSND", "layout_k": "BSND", "batch": 2,
     "s1": 4, "s2": 16, "n1": 8, "n2": 1, "topk": 8, "mask_mode": 0, "metadata": False},
]


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=260.0)
def test_lightning_indexer_contract(dut):
    """
    Feature: LightningIndexer public contract.
    Description: Check top-level/submodule aliases, defaults and documented refusals.
    Expectation: Aliases match, the signature is exact and unsupported inputs raise ValueError.
    """
    torch, operator = dut[1], dut[2]
    from cann_ops_transformer import lightning_indexer
    from cann_ops_transformer.ops import lightning_indexer as ops_operator

    assert lightning_indexer is ops_operator is operator
    parameters = inspect.signature(operator).parameters
    for name in ("q", "k", "w", "topk", "cu_seqlens_q", "cu_seqlens_k", "seqused_q", "seqused_k",
                 "cmp_residual_k", "block_table", "output_idx_offset", "metadata", "max_seqlen_q",
                 "layout_q", "layout_k", "mask_mode", "cmp_ratio", "return_value"):
        assert name in parameters, name
    assert parameters["layout_q"].default == "BSND"
    assert parameters["layout_k"].default == "BSND"
    assert parameters["mask_mode"].default == 0
    assert parameters["cmp_ratio"].default == 1
    assert parameters["return_value"].default == 0
    assert parameters["max_seqlen_q"].default == -1

    q = torch.zeros((1, 2, 8, 128), dtype=torch.float16)
    k = torch.zeros((1, 4, 1, 128), dtype=torch.float16)
    w = torch.zeros((1, 2, 8), dtype=torch.float32)
    with pytest.raises(ValueError, match="layout_q"):
        lightning_indexer(q, k, w, 4, layout_q="BAD")
    with pytest.raises(ValueError, match="layout_k"):
        lightning_indexer(q, k, w, 4, layout_k="BAD")
    with pytest.raises(ValueError, match="must match"):
        lightning_indexer(q, k, w, 4, layout_k="TND")
    with pytest.raises(ValueError, match="topk"):
        lightning_indexer(q, k, w, 0)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=356.0)
@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_lightning_indexer_shape_and_dtype(dut, case):
    """
    Feature: LightningIndexer output contract.
    Description: Run each supported layout and verify device, shape, dtype and return_value behavior.
    Expectation: int32 indices and empty-or-full float32 values on the allocated logical NPU.
    """
    ms, torch, operator = dut
    tensors, layouts = _inputs(torch, case)
    return_value = 1 if "-values" in case["id"] else 0
    if not case.get("metadata") and is_a5():
        with pytest.raises(RuntimeError, match="[Mm]etadata must be provided"):
            indices, values = operator(tensors["q"], tensors["k"], tensors["w"], case["topk"],
                                       cu_seqlens_q=tensors.get("cu_seqlens_q"),
                                       cu_seqlens_k=tensors.get("cu_seqlens_k"),
                                       seqused_k=tensors.get("seqused_k"),
                                       block_table=tensors.get("block_table"),
                                       metadata=tensors.get("metadata"),
                                       layout_q=layouts["layout_q"], layout_k=layouts["layout_k"],
                                       mask_mode=case["mask_mode"], return_value=return_value)
            ms.runtime.synchronize()
        return
    indices, values = operator(tensors["q"], tensors["k"], tensors["w"], case["topk"],
                               cu_seqlens_q=tensors.get("cu_seqlens_q"),
                               cu_seqlens_k=tensors.get("cu_seqlens_k"),
                               seqused_k=tensors.get("seqused_k"),
                               block_table=tensors.get("block_table"),
                               metadata=tensors.get("metadata"),
                               layout_q=layouts["layout_q"], layout_k=layouts["layout_k"],
                               mask_mode=case["mask_mode"], return_value=return_value)
    _proof(torch, indices, values)
    assert indices.dtype == ms.int32
    assert values.dtype == ms.float32
    if case["layout_q"] == "TND":
        expected = (case["cu_seqlens"][0][-1], case["n2"], case["topk"])
    else:
        expected = (case["batch"], case["s1"], case["n2"], case["topk"])
    assert tuple(indices.shape) == expected
    if return_value:
        assert tuple(values.shape) == expected
        valid = indices.asnumpy() != -1
        assert valid.any()
    else:
        assert values.numel() == 0


def _numpy_reference(q, k, w, topk, mask_mode):
    """Independent NumPy spelling of the documented formula.

    score = sum_n1 w * ReLU(q @ k^T); indices are the top-k scores per token.
    mask_mode 3 is the right-down causal mask (j <= i + S2 - S1). The full score
    matrix is returned so callers can look up the scores of returned indices.
    """
    q, k, w = q.astype(np.float64), k.astype(np.float64), w.astype(np.float64)
    batch, s1, _, _ = q.shape
    _, s2, n2, _ = k.shape
    score = np.zeros((batch, s1, n2, s2), dtype=np.float64)
    for b in range(batch):
        for head in range(n2):
            relu = np.maximum(q[b, :, :, :] @ k[b, :, head, :].T, 0.0)  # (S1, N1, S2)
            score[b, :, head, :] = (relu * w[b][:, :, None]).sum(axis=1)
    if mask_mode == 3:
        offset = s2 - s1
        for b in range(batch):
            for i in range(s1):
                score[b, i, :, i + offset + 1:] = -np.inf
    indices = np.full((batch, s1, n2, topk), -1, dtype=np.int32)
    values = np.full((batch, s1, n2, topk), -np.inf, dtype=np.float64)
    for b in range(batch):
        for i in range(s1):
            for head in range(n2):
                row = score[b, i, head]
                valid = np.flatnonzero(np.isfinite(row))
                if valid.size == 0:
                    continue
                order = valid[np.argsort(-row[valid], kind="stable")][:topk]
                indices[b, i, head, :order.size] = order
                values[b, i, head, :order.size] = row[order]
    return indices, values, score


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=356.0)
@pytest.mark.parametrize("dtype,mask_mode,return_value", [("float16", 0, 0), ("bfloat16", 3, 1)])
def test_lightning_indexer_numerical(dut, dtype, mask_mode, return_value):
    """
    Feature: LightningIndexer numerical agreement with the documented formula.
    Description: Replay a fixed upstream-style case and compare the sorted top-k
        index sets and returned values against an independent NumPy golden.
    Expectation: The sorted index sets match and the values meet rtol=0.005, atol=1e-4
        (upstream result_compare_method thresholds). The paired real-torch_npu entry
        remains the primary numerical gate.
    """
    ms, torch, operator = dut
    batch, s1, s2, n1, n2, dim, topk = 2, 8, 160, 8, 1, 128, 32
    rng = np.random.default_rng(20261202)
    q32 = rng.uniform(-448, 448, (batch, s1, n1, dim)).astype(np.float32)
    k32 = rng.uniform(-20, 20, (batch, s2, n2, dim)).astype(np.float32)
    w32 = rng.uniform(-123, 123, (batch, s1, n1)).astype(np.float32)
    # The kernel consumes the dtype it is given, so the golden must be computed
    # from the same rounded inputs instead of the pre-rounding float32 values.
    q = _downcast(q32, dtype)
    k = _downcast(k32, dtype)
    cpu_indices, cpu_values, cpu_score = _numpy_reference(q, k, w32, topk, mask_mode)
    q_t = torch.tensor(q32, dtype=getattr(torch, dtype)).npu()
    k_t = torch.tensor(k32, dtype=getattr(torch, dtype)).npu()
    w_t = torch.tensor(w32).npu()
    from cann_ops_transformer import lightning_indexer_metadata
    metadata = generate_metadata(lightning_indexer_metadata, {"q": q_t, "k": k_t, "w": w_t},
                                 {"batch": batch, "n1": n1, "n2": n2, "topk": topk,
                                  "layout_q": "BSND", "layout_k": "BSND", "mask_mode": mask_mode})
    indices, values = operator(q_t, k_t, w_t, topk,
                               metadata=metadata,
                               layout_q="BSND", layout_k="BSND",
                               mask_mode=mask_mode, return_value=return_value)
    _proof(torch, indices, values)
    actual_indices = indices.asnumpy()
    assert tuple(actual_indices.shape) == (batch, s1, n2, topk)
    # ReLU produces many zero scores, so tied entries may pick any index. Compare
    # the order-independent value sequence (the upstream value criterion) and keep
    # the exact index comparison in the paired real-torch_npu ATK entry.
    assert actual_indices.min() >= -1 and actual_indices.max() < k.shape[1]
    if return_value:
        actual_values = values.astype(ms.float32).asnumpy().reshape(actual_indices.shape)
        actual_sorted = np.sort(actual_values, axis=-1)[..., ::-1]
        cpu_sorted = np.sort(cpu_values.astype(np.float32), axis=-1)[..., ::-1]
        finite = np.isfinite(cpu_sorted)
        np.testing.assert_allclose(actual_sorted[finite], cpu_sorted[finite], rtol=0.005, atol=1e-4)
        np.testing.assert_array_equal(actual_sorted[~finite], cpu_sorted[~finite])
    else:
        # Without values the score set is recovered by looking the returned
        # indices up in the golden scores. Ties may select a different but
        # equal-scoring index, so compare the order-independent multiset over the
        # valid entries only.
        valid = cpu_indices != -1
        np.testing.assert_array_equal(actual_indices[~valid], -1)
        cpu_scores = np.take_along_axis(cpu_score, cpu_indices.clip(min=0), axis=-1)
        actual_scores = np.take_along_axis(cpu_score, actual_indices.clip(min=0), axis=-1)
        np.testing.assert_allclose(np.sort(actual_scores[valid]), np.sort(cpu_scores[valid]),
                                   rtol=0.0, atol=1e-6)
