"""Isolated CPU worker for Finalize; imports upstream reference, never an NPU DUT."""

import argparse
import copy
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


TENSORS = ("qg_scaled", "aqk", "v_new", "h")
ATTRS = ("cu_seqlens", "chunk_indices", "output_layout", "state_v_first")
PIN = Path(__file__).with_name("upstream.json")
SOURCE = Path(__file__).parent / "upstream" / "chunk_kda_fwd_finalize"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_cases():
    """Validate vendored assets before importing any upstream Python code."""
    pin = json.loads(PIN.read_text(encoding="utf-8"))
    for relative, expected in pin["files"].items():
        path = SOURCE / relative
        if digest(path) != expected:
            raise ValueError(f"Upstream file differs from upstream.json: {path}")
    cases = json.loads((SOURCE / pin["cases"]).read_text(encoding="utf-8"))
    if [case["id"] for case in cases] != list(range(200)):
        raise ValueError("Finalize acceptance requires all 200 upstream cases, in order")
    for case in cases:
        if case["standard"]["acc"] != "mixed_tolerance_bm":
            raise ValueError(f"Unexpected accuracy standard: {case['name']}")
        names = tuple((item[0] if isinstance(item, list) else item)["name"] for item in case["inputs"])
        if names != TENSORS + ATTRS or case.get("tensor_input") or case.get("method_inputs"):
            raise ValueError(f"Unexpected upstream input contract: {case['name']}")
    return pin, cases


def check_cpu_environment(pin):
    """Pin generation/comparison code and reject adapter contamination."""
    import atk
    import torch

    if any(name in sys.modules for name in ("mindspore", "msadapter", "torch_npu")):
        raise RuntimeError("CPU reference process imported an adapter or NPU backend")
    versions = {name: importlib.metadata.version(name) for name in pin["cpu_versions"]}
    if versions != pin["cpu_versions"]:
        raise ValueError(f"CPU generation environment differs: {versions}; expected {pin['cpu_versions']}")
    root = Path(atk.__file__).parent
    for relative, expected in pin["atk_files"].items():
        if digest(root / relative) != expected:
            raise ValueError(f"ATK source differs: {root / relative}")
    if torch.Tensor.__module__ != "torch" or torch.version.cuda is not None:
        raise RuntimeError("Reference requires the pinned real CPU PyTorch")
    return {"versions": versions, "torch": torch.__file__, "atk": atk.__file__,
            "python": sys.executable, "isolated": bool(sys.flags.isolated)}


def prepare(output, pin, cases, cpu_reference=True):
    """Use ATK's default case-id seed and the original executor preprocessing."""
    import torch
    from atk.case_generator.utils.plugins_register import init_registry
    from atk.tasks.dataset.base_dataset import OpsDataset

    init_registry()
    spec = importlib.util.spec_from_file_location("finalize_upstream_executor", SOURCE / pin["executor"])
    executor = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = executor
    spec.loader.exec_module(executor)
    rows = []
    for case in cases:
        data = next(OpsDataset([copy.deepcopy(case)], case["id"]))
        if len(data.args) != len(TENSORS + ATTRS):
            raise ValueError(f"Unexpected generated arguments for {case['id']}")
        # The pinned executor owns these original input preprocessing helpers.
        inputs = executor._prepare(dict(zip(TENSORS + ATTRS, data.args)))  # pylint: disable=protected-access
        executor._clear_aqk_upper_(inputs)  # pylint: disable=protected-access
        arrays = {}
        for name in TENSORS:
            tensor = getattr(inputs, name)
            if tensor.dtype != torch.bfloat16 or tensor.device.type != "cpu":
                raise ValueError(f"Expected BF16 CPU input: {name}")
            # FP32 is lossless transport for this operator's BF16 tensors.
            arrays[name] = tensor.float().numpy()
        # Matches FunctionApi.__call__: FP64 accumulation, FP32 golden payload.
        golden = executor.run_cpu(inputs, high_precision=True).float() if cpu_reference else None
        if golden is not None and not torch.isfinite(golden).all():
            raise ValueError(f"Non-finite upstream reference: {case['id']}")
        case_dir = output / str(case["id"])
        case_dir.mkdir()
        np.savez(case_dir / "inputs.npz", **arrays)
        if golden is not None:
            np.save(case_dir / "golden.npy", golden.numpy())
        write_json(case_dir / "attrs.json", {name: getattr(inputs, name) for name in ATTRS})
        rows.append({"id": case["id"], "name": case["name"], "seed": case["id"],
                     "tensor_sha256": {name: hashlib.sha256(value.tobytes()).hexdigest()
                                       for name, value in arrays.items()},
                     "shapes": {name: list(value.shape) for name, value in arrays.items()},
                     "input_dtype": "bfloat16", "transport_dtype": "float32",
                     "attrs_sha256": digest(case_dir / "attrs.json"),
                     "golden_sha256": digest(case_dir / "golden.npy") if golden is not None else None})
    write_json(output / "inputs.json", rows)


def compare(output, cases):
    """Keep failures and missing outputs in the original 200-case denominator."""
    import torch
    from atk.configs.case_config import CaseConfig
    from atk.tasks.post_process import AccuracyFactory

    rows = []
    for case in cases:
        row = {"id": case["id"], "name": case["name"], "standard": case["standard"]["acc"]}
        try:
            case_dir = output / str(case["id"])
            array = np.load(case_dir / "actual.npy", allow_pickle=False)
            golden_array = np.load(case_dir / "golden.npy", allow_pickle=False)
            if array.dtype != np.float32 or np.any(array.view(np.uint32) & 0xffff):
                raise ValueError("DUT output is not losslessly transported BF16")
            if array.shape != golden_array.shape or not np.isfinite(array).all() or not np.isfinite(golden_array).all():
                raise ValueError("Invalid output shape or non-finite DUT/reference")
            actual = torch.from_numpy(array).to(torch.bfloat16)
            golden = torch.from_numpy(golden_array)
            comparator = AccuracyFactory.get_accuracy(case["standard"]["acc"])(CaseConfig(**case))
            row.update(comparator.compute_accuracy_result(actual, golden, "output_0.pt").model_dump())
        except Exception as error:  # pylint: disable=broad-exception-caught
            # Record failed/missing cases without reducing the denominator.
            row.update(result=False, error_info=f"{type(error).__name__}: {error}")
        rows.append(row)
    report = {"total": len(cases), "passed": sum(row["result"] is True for row in rows), "cases": rows}
    write_json(output / "accuracy.json", report)
    if report["passed"] != report["total"]:
        raise RuntimeError(f"ATK comparison failed: {report['passed']}/{report['total']}; see accuracy.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "compare"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pin, cases = load_cases()
    environment = check_cpu_environment(pin)
    write_json(args.output / f"cpu-{args.phase}.json", environment)
    if args.phase == "prepare":
        prepare(args.output, pin, cases)
    else:
        compare(args.output, cases)
    check_cpu_environment(pin)


if __name__ == "__main__":
    main()
