"""Isolated CPU worker for CausalConv1d BWD; imports upstream, never an NPU DUT."""
import argparse
import copy
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

# The upstream executor builds x/weight/dy only (activation fixed to 0, no state).
TENSORS = ("x", "weight", "dy")
PIN = Path(__file__).with_name("upstream.json")
SOURCE = Path(__file__).parent / "upstream" / "causal_conv1d_bwd"
COMMON = SOURCE.parent / "common"
_OP_KEY = "causal_conv1d_bwd"
_DTYPE = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _case_spec(case):
    raw = next(item for item in case["inputs"] if item["name"] == "case_spec")["range_values"]
    return json.loads(raw) if isinstance(raw, str) else raw


def dtype_of(case):
    return _DTYPE[str(_case_spec(case)["dtype"]).lower()]


def load_cases():
    """Validate vendored assets before importing any upstream Python code."""
    pin = json.loads(PIN.read_text(encoding="utf-8"))
    section = pin[_OP_KEY]
    for relative, expected in section["files"].items():
        if digest(SOURCE / relative) != expected:
            raise ValueError(f"Upstream file differs from upstream.json: {SOURCE / relative}")
    for relative, expected in section["common_files"].items():
        if digest(COMMON / relative) != expected:
            raise ValueError(f"Upstream file differs from upstream.json: {COMMON / relative}")
    cases = json.loads((SOURCE / section["cases"]).read_text(encoding="utf-8"))
    if [case["id"] for case in cases] != list(range(section["case_count"])):
        raise ValueError("CausalConv1d BWD acceptance requires the pinned upstream case ids, in order")
    for case in cases:
        if case["standard"]["acc"] != section["standard"]:
            raise ValueError("Unexpected accuracy standard: " + case["name"])
        if not _case_spec(case):
            raise ValueError("Missing upstream case_spec: " + case["name"])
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


def executor_module():
    """Load the vendored upstream executor with its own sibling common helper."""
    if str(COMMON) not in sys.path:
        sys.path.insert(0, str(COMMON))
    spec = importlib.util.spec_from_file_location("causal_conv1d_bwd_upstream_executor",
                                                  SOURCE / "executor_causal_conv1d_bwd.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def prepare(output, pin, cases, cpu_reference=True):
    """Use ATK's default case-id seed and the original executor input construction."""
    import torch
    from atk.case_generator.utils.plugins_register import init_registry
    from atk.tasks.dataset.base_dataset import OpsDataset

    init_registry()
    executor = executor_module()
    rows = []
    for case in cases:
        data = next(OpsDataset([copy.deepcopy(case)], case["id"]))
        names = [item["name"] for item in case["inputs"]]
        values = dict(zip(names, data.args))
        values.update(data.kwargs)
        raw_spec = values.get("case_spec")
        if raw_spec is None:
            raise ValueError(f"Missing upstream case_spec: {case['id']}")
        spec = json.loads(raw_spec) if isinstance(raw_spec, (str, bytes)) else raw_spec
        built = executor.build_inputs(spec, torch.device("cpu"))
        expected_dtype = getattr(torch, dtype_of(case))
        arrays = {}
        for name in TENSORS:
            tensor = built[name]
            if tensor.dtype != expected_dtype or tensor.device.type != "cpu":
                raise ValueError(f"Expected {expected_dtype} CPU input: {name}")
            # FP32 is lossless transport for this operator's FP16/BF16 payloads.
            arrays[name] = tensor.float().numpy()
        # The upstream executor always runs BSND, activation=0, no state/dht.
        attrs = {"y": None, "initial_state": None, "dht": None,
                 "activation": 0, "input_layout": "BSND"}
        golden = None
        if cpu_reference:
            # Optional diagnostic only; the ATK main gate compares real torch_npu
            # against MSAdapter on the same saved inputs, never this CPU value.
            golden = executor.run_cpu(spec, high_precision=True)
            golden = [value.float().numpy() for value in golden]
            if not all(np.isfinite(value).all() for value in golden):
                raise ValueError(f"Non-finite upstream reference: {case['id']}")
        case_dir = output / str(case["id"])
        case_dir.mkdir()
        np.savez(case_dir / "inputs.npz", **arrays)
        if golden is not None:
            for index, value in enumerate(golden):
                np.save(case_dir / f"golden_{index}.npy", value)
        write_json(case_dir / "attrs.json", attrs)
        rows.append({"id": case["id"], "name": case["name"], "seed": case["id"],
                     "tensor_sha256": {name: hashlib.sha256(value.tobytes()).hexdigest()
                                       for name, value in arrays.items()},
                     "shapes": {name: list(value.shape) for name, value in arrays.items()},
                     "input_dtype": str(expected_dtype).rsplit(".", maxsplit=1)[-1],
                     "transport_dtype": "float32",
                     "attrs_sha256": digest(case_dir / "attrs.json"),
                     "golden_sha256": [digest(case_dir / f"golden_{index}.npy")
                                       for index in range(len(golden or []))] or None})
    write_json(output / "inputs.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare",))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pin, cases = load_cases()
    environment = check_cpu_environment(pin)
    write_json(args.output / "cpu-prepare.json", environment)
    prepare(args.output, pin, cases)
    check_cpu_environment(pin)


if __name__ == "__main__":
    main()
