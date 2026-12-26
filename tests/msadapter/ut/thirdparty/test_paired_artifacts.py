"""CPU tests for paired serialization and failure accounting; requires real PyTorch/ATK."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "st" / "thirdparty"))
from common.artifacts import (  # pylint: disable=wrong-import-position
    check_output_devices, check_sources, digest, load_inputs, read_json, read_outputs, save_inputs,
    save_outputs, write_json,
)
from common.worker import compare  # pylint: disable=wrong-import-position


def _adapter_output(path, tensor):
    """Construct the documented adapter format without importing MindSpore."""
    path.mkdir()
    dtype = str(tensor.dtype).rsplit(".", maxsplit=1)[-1]
    array = tensor.view(torch.uint16).numpy() if tensor.dtype == torch.bfloat16 else tensor.numpy()
    np.savez(path / "outputs.npz", output_0=array)
    write_json(path / "outputs.json", {"structure": {"kind": "tensor", "index": 0},
        "tensors": [{"key": "output_0", "dtype": dtype, "shape": list(tensor.shape)}],
        "npz_sha256": digest(path / "outputs.npz")})


def test_bfloat16_bits(tmp_path):
    """
    Feature: Lossless BF16 paired artifacts.
    Description: Round-trip positive/negative zero, finite values and subnormals through ATK PT and raw NPZ.
    Expectation: Both formats preserve every uint16 bit pattern and return metadata.
    """
    bits = np.array([0, 0x8000, 1, 0x3f80, 0xbf80], dtype=np.uint16)
    tensor = torch.from_numpy(bits).view(torch.bfloat16)
    save_outputs(tmp_path / "torch_npu", tensor, "torch_npu")
    _adapter_output(tmp_path / "msadapter", tensor)
    tree, reference = read_outputs(tmp_path / "torch_npu", "torch_npu")
    other, actual = read_outputs(tmp_path / "msadapter", "msadapter")
    assert tree == other
    assert torch.equal(actual[0].view(torch.uint16), reference[0].view(torch.uint16))
    assert np.array_equal(actual[0].view(torch.uint16).numpy(), bits)


def test_return_structure(tmp_path):
    """
    Feature: Multiple output correspondence.
    Description: Save nested tuple/list/dict returns containing tensors, None and scalar values.
    Expectation: Preserve container types, keys, tensor numbering and scalar types.
    """
    save_outputs(tmp_path / "torch_npu", (torch.ones(2), {"items": [None, 3, torch.zeros(1)]}), "torch_npu")
    tree, tensors = read_outputs(tmp_path / "torch_npu", "torch_npu")
    assert tree["kind"] == "tuple"
    assert tree["items"][1]["items"]["items"]["kind"] == "list"
    assert len(tensors) == 2
    assert tensors[0].shape == (2,) and tensors[1].shape == (1,)


def test_changed_input_rejected(tmp_path):
    """
    Feature: Same-input integrity.
    Description: Alter the saved input after its hash was recorded.
    Expectation: Reject the payload before framework tensor reconstruction or device execution.
    """
    metadata = save_inputs(tmp_path, {"x": torch.ones(2)})
    np.savez(tmp_path / "tensors.npz", x=np.zeros(2, np.float32))
    with pytest.raises(ValueError, match="Input payload changed"):
        load_inputs(tmp_path, metadata, "torch_npu", torch, 0)


def test_changed_output_rejected(tmp_path):
    """
    Feature: Output integrity.
    Description: Replace a saved ATK output after recording its digest.
    Expectation: Reject the output rather than compare a substituted baseline.
    """
    save_outputs(tmp_path / "torch_npu", torch.ones(2), "torch_npu")
    (tmp_path / "torch_npu/output_0.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Reference output changed"):
        read_outputs(tmp_path / "torch_npu", "torch_npu")


@pytest.mark.parametrize("failure", ["none", "numeric", "shape", "dtype", "both_errors", "missing", "nonfinite"])
def test_comparison_failure_accounting(tmp_path, failure):
    """
    Feature: Paired accuracy denominator and failures.
    Description: Compare a valid pair or introduce output, execution and missing-data failures.
    Expectation: Only the valid pair passes; every failed case remains in the denominator.
    """
    provider = str(tmp_path / "libopapi.so")
    info = {"cann": "/same-cann", "device": 0, "native_sha256": {provider: "same-hash"}}
    for backend in ("torch_npu", "msadapter"):
        write_json(tmp_path / (backend + "-runtime.json"), info)
        write_json(tmp_path / (backend + "-execution.json"), [{"id": "0", "executed": failure != "both_errors"}])
    directory = tmp_path / "0"
    directory.mkdir()
    reference = torch.ones(2)
    actual = torch.zeros(2) if failure == "numeric" else reference.clone()
    if failure == "shape":
        actual = actual.reshape(1, 2)
    if failure == "dtype":
        actual = actual.half()
    if failure == "nonfinite":
        reference[0] = actual[0] = float("nan")
    save_outputs(directory / "torch_npu", reference, "torch_npu")
    if failure != "missing":
        _adapter_output(directory / "msadapter", actual)
    case = {"id": "0", "group": "atk", "atk_case": {"id": 0, "name": "pair",
            "inputs": [], "standard": {"acc": "single_bm"}}}
    args = SimpleNamespace(output=tmp_path)
    if failure == "none":
        compare(args, [case])
    else:
        with pytest.raises(RuntimeError, match="Paired accuracy failed"):
            compare(args, [case])
    report = read_json(tmp_path / "summary.json")
    assert report["total"] == 1
    assert report["passed"] == (1 if failure == "none" else 0)


def test_cpu_fallback_rejected():
    """
    Feature: Actual NPU output validation.
    Description: Return a nested CPU tensor from a purported NPU worker.
    Expectation: Reject the output before host serialization.
    """
    with pytest.raises(ValueError, match="Output device"):
        check_output_devices({"outputs": [torch.ones(2)]}, torch.Tensor, 0)


def test_source_change_rejected(tmp_path):
    """
    Feature: Execution source identity.
    Description: Change an operator helper after recording its source snapshot.
    Expectation: Stop the run instead of attributing new code to an old hash.
    """
    path = tmp_path / "helper.py"
    path.write_text("old", encoding="utf-8")
    sources = {str(path): digest(path)}
    path.write_text("new", encoding="utf-8")
    with pytest.raises(ValueError, match="Execution source changed"):
        check_sources(sources)


@pytest.mark.parametrize("actual", [
    {"executed": True},
    {"executed": False, "error_type": "ValueError", "error": "ValueError: reserved option"},
    {"executed": False, "error_type": "RuntimeError", "error": "RuntimeError: out of memory"},
])
def test_declared_rejection_does_not_hide_other_failures(actual):
    """
    Feature: Explicit exception contract failure accounting.
    Description: Check acceptance, another error class and an unrelated OOM.
    Expectation: Each outcome fails the declared unsupported-option contract.
    """
    from common.worker import check_expected_exception
    expected = {"type": "RuntimeError", "match": "reserved option"}
    good = {"executed": False, "error_type": "RuntimeError", "error": "RuntimeError: reserved option"}
    with pytest.raises(ValueError):
        check_expected_exception(expected, {"torch_npu": good, "msadapter": actual})


def test_explicit_rejection_is_separate_from_accuracy(tmp_path):
    """
    Feature: Exception and tensor-accuracy counters remain separate.
    Description: Compare two matching, explicitly declared provider rejections.
    Expectation: One exception passes and zero tensor-accuracy cases are counted.
    """
    for backend in ("torch_npu", "msadapter"):
        write_json(tmp_path / (backend + "-runtime.json"), {"cann": "/same/cann", "device": 0})
        write_json(tmp_path / (backend + "-execution.json"), [
            {"id": "negative", "executed": False, "error_type": "RuntimeError",
             "error": "RuntimeError: reserved option"}])
    (tmp_path / "negative").mkdir()
    compare(SimpleNamespace(output=tmp_path), [{"id": "negative", "group": "extra",
             "expect_error": {"type": "RuntimeError", "match": "reserved option"}}])
    report = read_json(tmp_path / "summary.json")
    assert report["exceptions"] == {"total": 1, "passed": 1}
    assert report["accuracy"] == {"total": 0, "passed": 0}


@pytest.mark.parametrize("threshold", [1023, 1024])
def test_sfa_contiguous_block_cache_preserves_causal_keys(threshold):
    """
    Feature: Semantically equivalent real SFA forward cache.
    Description: Compare block8 and scalar-prefix causal key selection.
    Expectation: Ordered keys agree and an unproven index layout is rejected.
    """
    import importlib.util
    path = Path(__file__).resolve().parents[2] / "st/thirdparty/cann_ops_transformer/sfa_cache.py"
    spec = importlib.util.spec_from_file_location("sfa_cache", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    indices = np.zeros((2, 2, 1, 1024), dtype=np.int32)
    indices[..., :128] = np.arange(128, dtype=np.int32)
    case = {"id": 2, "layout": "BSND", "sparse_block_size": 8, "sparse_mode": 3,
            "S1": 2, "S2": 1024, "K": 1024}
    expanded = module.scalar_cache_indices(indices, case)
    # Fixed upstream gatherKV: visit only ceil(threshold/block) active blocks,
    # then clip their ranges at the causal threshold. Tail zero slots are unused.
    original_keys = [key for block in indices[0, 0, 0, : (threshold + 7) // 8]
                     for key in range(int(block) * 8, min(int(block) * 8 + 8, threshold))]
    assert expanded[0, 0, 0, :threshold].tolist() == original_keys
    indices[..., 0] = 1
    with pytest.raises(ValueError, match="leading-prefix"):
        module.scalar_cache_indices(indices, case)
