"""Isolated CPU worker for CausalConv1d FN; imports upstream, never an NPU DUT."""
import argparse
import copy
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

TENSORS = ("x", "weight", "bias", "conv_states", "query_start_loc")
# Float payloads travel as FP32 (lossless for FP16/BF16); the sequence offsets
# are INT32 in the upstream executor itself.
DATA_TENSORS = ("x", "weight", "bias", "conv_states")
INT_TENSORS = ("query_start_loc",)
PIN = Path(__file__).with_name("upstream.json")
SOURCE = Path(__file__).parent / "upstream" / "causal_conv1d_fn"
# The upstream executor imports `_ascendc_common_executor` from its sibling
# `tests/atk/common` directory; the vendored copy keeps that layout.
COMMON = SOURCE.parent / "common"
_DTYPE = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_pin():
    """Read this operator's own section plus the shared pinned CPU/ATK versions."""
    shared = json.loads(PIN.read_text(encoding="utf-8"))
    own = shared.get("causal_conv1d_fn")
    if not own:
        raise ValueError("upstream.json has no causal_conv1d_fn pin")
    for key in ("files", "common_files", "cases", "cases_sha256"):
        if key not in own:
            raise ValueError("causal_conv1d_fn pin lacks " + key)
    if own["repository"] != shared.get("repository") or own["commit"] != shared.get("commit"):
        raise ValueError("causal_conv1d_fn pin disagrees with the shared upstream repository/commit")
    pin = dict(own, cpu_versions=shared["cpu_versions"], atk_files=shared["atk_files"])
    return pin


def _case_spec(case):
    """The upstream case fixes its own dtype/shape through the case_spec attr."""
    raw = next(item for item in case["inputs"] if item["name"] == "case_spec")["range_values"]
    return json.loads(raw) if isinstance(raw, str) else raw


def dtype_of(case):
    """The upstream case's declared data dtype as a transport name."""
    return _DTYPE[str(_case_spec(case)["dtype"]).lower()]


def load_cases():
    """Validate vendored assets before importing any upstream Python code."""
    pin = load_pin()
    for relative, expected in pin["files"].items():
        if digest(SOURCE / relative) != expected:
            raise ValueError(f"Upstream file differs from upstream.json: {SOURCE / relative}")
    for relative, expected in pin["common_files"].items():
        if digest(COMMON / relative) != expected:
            raise ValueError(f"Upstream file differs from upstream.json: {COMMON / relative}")
    case_path = SOURCE / pin["cases"]
    if digest(case_path) != pin["cases_sha256"]:
        raise ValueError("Upstream case file differs from upstream.json: " + str(case_path))
    cases = json.loads(case_path.read_text(encoding="utf-8"))
    if [case["id"] for case in cases] != list(range(len(cases))) or not cases:
        raise ValueError("CausalConv1d FN acceptance requires the pinned upstream case ids, in order")
    for case in cases:
        if case["standard"]["acc"] != "mixed_tolerance_bm":
            raise ValueError("Unexpected accuracy standard: " + case["name"])
        spec = _case_spec(case)
        if sorted(spec) != ["B", "D", "T", "W", "case_id", "dtype", "name", "op", "route", "seed", "soc"]:
            raise ValueError("Unexpected upstream case_spec: " + case["name"])
        if str(spec["dtype"]).lower() not in _DTYPE:
            raise ValueError("Unexpected upstream dtype: " + case["name"])
        if case.get("tensor_input") or case.get("method_inputs"):
            raise ValueError("Unexpected upstream input contract: " + case["name"])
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
    spec = importlib.util.spec_from_file_location("causal_conv1d_fn_upstream_executor",
                                                  SOURCE / "executor_causal_conv1d.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _generated_spec(case):
    """Ask ATK's own generator for the case's attributes, then keep case_spec."""
    from atk.tasks.dataset.base_dataset import OpsDataset

    data = next(OpsDataset([copy.deepcopy(case)], case["id"]))
    names = [item["name"] for item in case["inputs"]]
    values = dict(zip(names, data.args))
    values.update(data.kwargs)
    raw = values.get("case_spec")
    if raw is None:
        raise ValueError(f"Missing upstream case_spec: {case['id']}")
    return json.loads(raw) if isinstance(raw, (str, bytes)) else raw


def prepare(output, pin, cases, cpu_reference=True):
    """Use ATK's default case-id seed and the original executor input construction."""
    import torch
    from atk.case_generator.utils.plugins_register import init_registry

    init_registry()
    executor = executor_module()
    rows = []
    for case in cases:
        spec = _generated_spec(case)
        if spec != _case_spec(case):
            raise ValueError(f"ATK generation changed the case_spec: {case['id']}")
        built = executor.build_inputs(spec, torch.device("cpu"))
        expected_dtype = getattr(torch, dtype_of(case))
        arrays = {}
        for name in DATA_TENSORS:
            tensor = built[name]
            if tensor.dtype != expected_dtype or tensor.device.type != "cpu":
                raise ValueError(f"Expected {expected_dtype} CPU input: {name}")
            # FP32 is lossless transport for this operator's FP16/BF16 payloads.
            arrays[name] = tensor.float().numpy()
        for name in INT_TENSORS:
            tensor = built[name]
            if tensor.dtype != torch.int32 or tensor.device.type != "cpu":
                raise ValueError(f"Expected torch.int32 CPU input: {name}")
            arrays[name] = tensor.numpy()
        # The upstream executor calls the forward with activation=None.
        attrs = {"activation": None}
        golden = None
        if cpu_reference:
            # Optional diagnostic only: the ATK main gate compares real torch_npu
            # against MSAdapter on the same saved inputs, never this CPU value.
            golden = executor.run_cpu(spec, high_precision=True)
            if not torch.isfinite(golden).all():
                raise ValueError(f"Non-finite upstream reference: {case['id']}")
        case_dir = output / str(case["id"])
        case_dir.mkdir()
        np.savez(case_dir / "inputs.npz", **arrays)
        if golden is not None:
            np.save(case_dir / "golden.npy", golden.float().numpy())
        write_json(case_dir / "attrs.json", attrs)
        rows.append({"id": case["id"], "name": case["name"], "seed": case["id"],
                     "tensor_sha256": {name: hashlib.sha256(value.tobytes()).hexdigest()
                                       for name, value in arrays.items()},
                     "shapes": {name: list(value.shape) for name, value in arrays.items()},
                     "dtypes": {name: str(value.dtype) for name, value in arrays.items()},
                     "input_dtype": str(expected_dtype).rsplit(".", maxsplit=1)[-1],
                     "transport_dtype": {"x": "float32", "weight": "float32", "bias": "float32",
                                         "conv_states": "float32", "query_start_loc": "int32"},
                     "attrs_sha256": digest(case_dir / "attrs.json"),
                     "golden_sha256": digest(case_dir / "golden.npy") if golden is not None else None})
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
