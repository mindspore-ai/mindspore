"""Pinned upstream MhcPreSinkhorn case matrix, input building and CPU golden."""

import ast
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

PIN = Path(__file__).with_name("upstream_mhc_pre_sinkhorn.json")
SOURCE = Path(__file__).parent / "upstream" / "mhc_pre_sinkhorn"
N = 4


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_cases():
    """Validate the pinned assets and return the A2-reachable ACLNN rows.

    The frozen ``ttk_aclnn_mhc_pre_sinkhorn.csv`` is the fixed upstream case
    matrix (50 rows). Rank-3 TND rows are an Ascend950-only ACLNN path that A2
    rejects, so they are outside this A2 denominator instead of being counted as
    a pass. Every remaining row keeps its original shape, dtype, attributes and
    per-output ``precision_tolerances``.
    """
    pin = json.loads(PIN.read_text(encoding="utf-8"))
    adjustments = pin.get("local_adjustments", {})
    adjusted_files = set(adjustments.get("files", ()))
    adjusted_hashes = adjustments.get("adjusted_hashes", {})
    for name, expected in pin["files"].items():
        path = SOURCE / name
        relative = path.relative_to(PIN.parent).as_posix()
        if relative in adjusted_files:
            if relative not in adjusted_hashes:
                raise ValueError(f"Adjusted upstream asset missing hash: {name}")
            expected = adjusted_hashes[relative]
        if digest(path) != expected:
            raise ValueError(f"Upstream asset differs: {name}")
    raw = list(csv.DictReader((SOURCE / pin["cases"]).open(encoding="utf-8")))
    if len(raw) != pin["row_count"]:
        raise ValueError(f"Upstream ACLNN ST matrix row count differs: got {len(raw)}")
    cases = []
    for row in raw:
        shapes = ast.literal_eval(row["tensor_view_shapes"])
        dtypes = ast.literal_eval(row["tensor_dtypes"])
        attrs = ast.literal_eval(row["attributes"])
        tolerances = ast.literal_eval(row["precision_tolerances"])
        indexes = ast.literal_eval(row["output_tensor_indexes"].rstrip(","))
        if len(shapes[0]) == 3:
            continue
        cases.append({
            "id": row["testcase_name"],
            "x_shape": list(shapes[0]),
            "x_dtype": dtypes[0],
            "phi_shape": list(shapes[1]),
            "alpha_shape": list(shapes[2]),
            "bias_shape": list(shapes[3]),
            "attrs": {"hc_mult": int(attrs["hcMult"]), "num_iters": int(attrs["numIters"]),
                      "hc_eps": float(attrs["hcEps"]), "norm_eps": float(attrs["normEps"]),
                      "out_flag": bool(attrs["needBackward"])},
            "output_indexes": [int(i) for i in indexes],
            # per-output (rtol, atol); hin=1e-3, the float32 outputs=1e-4
            "tolerances": [list(pair) for pair in tolerances[:3]],
            "soc_series": row["soc_series"],
        })
    if len(cases) != pin["a2_row_count"]:
        raise ValueError(f"A2 ACLNN row count differs: got {len(cases)}")
    return pin, cases


def check_cpu_environment(pin):
    """Reject adapter contamination and mismatched reference dependencies."""
    import atk

    if any(name in sys.modules for name in ("mindspore", "msadapter", "torch_npu")):
        raise RuntimeError("Reference process imported an adapter or NPU backend")
    versions = {name: importlib.metadata.version(name) for name in pin["cpu_versions"]}
    if versions != pin["cpu_versions"]:
        raise ValueError(f"CPU environment differs: {versions}")
    for name, expected in pin["atk_files"].items():
        if digest(Path(atk.__file__).parent / name) != expected:
            raise ValueError(f"ATK source differs: {name}")
    return {"versions": versions, "atk": atk.__file__, "python": sys.executable,
            "isolated": bool(sys.flags.isolated)}


GOLDEN = None


def golden_module():
    """Load the pinned upstream golden once; TTK helpers are optional there."""
    global GOLDEN
    if GOLDEN is None:
        spec = importlib.util.spec_from_file_location("mhc_pre_sinkhorn_golden", SOURCE / "golden.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        GOLDEN = module
    return GOLDEN


def build_inputs(case):
    """Reproduce the frozen input customizer on the CSV shapes and dtypes.

    ``golden._set_stable_inputs`` supersedes the CSV ``input_data_ranges`` with
    the documented stable values (x=0.125, phi=1/sqrt(N*C), alpha=0.25,
    bias=0), so the same values are used here for both frameworks.
    """
    g = golden_module()
    x = np.empty(case["x_shape"], dtype=np.float32)
    phi = np.empty(case["phi_shape"], dtype=np.float32)
    alpha = np.empty(case["alpha_shape"], dtype=np.float32)
    bias = np.empty(case["bias_shape"], dtype=np.float32)
    # The golden is deliberately driven through its own private helpers: the
    # pinned upstream asset exposes the input customizer and compute kernel only
    # under those TTK entry-point names, and vendored assets stay immutable.
    g._set_stable_inputs(  # pylint: disable=protected-access
        x, phi, alpha, bias, case["attrs"]["hc_mult"])
    return {"x": x, "phi": phi, "alpha": alpha, "bias": bias}


def compute_reference(case, inputs):
    """Run the frozen upstream NumPy golden on the exact saved inputs."""
    g = golden_module()
    attrs = case["attrs"]
    return g._compute(  # pylint: disable=protected-access
        inputs["x"], inputs["phi"], inputs["alpha"], inputs["bias"],
        attrs["hc_mult"], attrs["num_iters"], attrs["hc_eps"],
        attrs["norm_eps"], True)


def prepare(output, pin, cases, cpu_reference=False):  # pylint: disable=unused-argument
    """Generate each fixed input once; the CPU golden stays optional/diagnostic."""
    rows = []
    for case in cases:
        directory = output / case["id"]
        directory.mkdir()
        inputs = build_inputs(case)
        np.savez(directory / "inputs.npz", **inputs)
        if cpu_reference:
            (directory / "golden").mkdir()
            for index, value in enumerate(compute_reference(case, inputs)[:3]):
                np.save(directory / "golden" / f"output_{index}.npy", value)
        row = {"id": case["id"], "group": "atk", "x_dtype": case["x_dtype"],
               "attrs": case["attrs"], "output_indexes": case["output_indexes"],
               "tolerances": case["tolerances"],
               "input_sha256": digest(directory / "inputs.npz"),
               "golden_present": cpu_reference}
        write_json(directory / "case.json", row)
        rows.append(row)
    write_json(output / "cases.json", rows)
