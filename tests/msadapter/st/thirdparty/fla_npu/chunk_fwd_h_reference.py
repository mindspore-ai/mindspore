"""chunk_fwd_h pinned asset loader plus optional CPU diagnostic reference."""

import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


PIN = Path(__file__).with_name("upstream.json")
SOURCE = Path(__file__).parent / "upstream" / "chunk_fwd_h"
TENSORS = ("k", "w", "u", "g", "gk", "initial_state")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cases():
    """Validate the vendored upstream assets before importing their code."""
    pin = json.loads(PIN.read_text(encoding="utf-8"))
    entry = pin["operators"]["chunk_fwd_h"]
    for relative, expected in entry["files"].items():
        path = SOURCE / relative
        if digest(path) != expected:
            raise ValueError(f"Upstream file differs from upstream.json: {path}")
    for relative, expected in entry["shared_files"].items():
        path = SOURCE.parent / relative
        if digest(path) != expected:
            raise ValueError(f"Upstream shared helper differs from upstream.json: {path}")
    cases = json.loads((SOURCE / entry["cases"]).read_text(encoding="utf-8"))
    if [case["id"] for case in cases] != list(range(entry["case_count"])):
        raise ValueError("chunk_fwd_h acceptance requires all 200 upstream cases, in order")
    for case in cases:
        if case["standard"]["acc"] != "mixed_tolerance_bm":
            raise ValueError(f"Unexpected accuracy standard: {case['name']}")
    return pin, cases


def check_cpu_environment(pin):
    """Pin generation/comparison code and reject adapter contamination."""
    import atk
    import torch

    if any(name in sys.modules for name in ("mindspore", "msadapter", "torch_npu")):
        raise RuntimeError("CPU reference process imported an adapter or NPU backend")
    versions = {name: importlib.metadata.version(name) for name in pin["cpu_versions"]}
    if versions != pin["cpu_versions"]:
        raise ValueError(f"CPU generation environment differs: {versions}; "
                         f"expected {pin['cpu_versions']}")
    root = Path(atk.__file__).parent
    for relative, expected in pin["atk_files"].items():
        if digest(root / relative) != expected:
            raise ValueError(f"ATK source differs: {root / relative}")
    if torch.Tensor.__module__ != "torch" or torch.version.cuda is not None:
        raise RuntimeError("Reference requires the pinned real CPU PyTorch")
    return {"versions": versions, "torch": torch.__file__, "atk": atk.__file__,
            "python": sys.executable, "isolated": bool(sys.flags.isolated)}


def executor_module():
    """Load the copied upstream executor without registering it as a DUT."""
    spec = importlib.util.spec_from_file_location("chunk_fwd_h_upstream_executor",
                                                  SOURCE / "executor_chunk_fwd_h.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def case_spec(case):
    """Read one frozen case's case_spec attribute without importing ATK."""
    for item in case["inputs"]:
        entry = item[0] if isinstance(item, list) else item
        if entry["name"] == "case_spec":
            return json.loads(entry["range_values"])
    raise ValueError(f"Missing case_spec in {case['name']}")


def build_inputs(spec, device):
    """Use the upstream executor's own deterministic input construction."""
    return executor_module().build_inputs(spec, device)


def run_reference(cases, output):
    """Optional CPU diagnostic: keep the upstream FP64 golden beside the pair."""
    import torch

    executor = executor_module()
    rows = []
    for case in cases:
        spec = case_spec(case)
        inputs = build_inputs(spec, torch.device("cpu"))
        values = executor.run_cpu(spec, inputs)
        arrays = {}
        names = ["h", "v_new", "final_state"]
        for name, value in zip(names, values):
            if value is None:
                continue
            arrays[name] = value.float().numpy()
        directory = output / str(case["id"])
        np.savez(directory / "cpu_golden.npz", **arrays)
        rows.append({"id": case["id"], "outputs": sorted(arrays),
                     "sha256": digest(directory / "cpu_golden.npz")})
    return rows
