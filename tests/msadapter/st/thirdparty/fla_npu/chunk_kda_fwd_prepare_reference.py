"""chunk_kda_fwd_prepare pinned assets, upstream input generation and CPU golden."""

import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


PIN = Path(__file__).with_name("upstream.json")
SOURCE = Path(__file__).parent / "upstream" / "chunk_kda_fwd_prepare"
TENSORS = ("q", "k", "v", "g", "beta", "a_log", "dt_bias")
OUTPUT_NAMES = ("gk", "aqk", "akk", "w", "u", "qg", "kg", "qg_scaled",
                "q_hat", "k_hat", "q_rstd", "k_rstd", "beta_eff")
OUTPUT_MASKS = {
    "none": (True, True, False, True, True, False, True, True, False, False, False, False, False),
    "forward": (True, True, True, True, True, False, True, True, False, False, False, False, False),
    "recompute": (True, True, True, True, True, False, True, True, True, True, True, True, True),
    "save": (True,) * 13,
}
# FP32 slots; every other slot is BF16 in the upstream documented table.
OUTPUT_FP32 = ("gk", "q_rstd", "k_rstd", "beta_eff")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cases():
    """Validate the vendored upstream assets before importing their code."""
    pin = json.loads(PIN.read_text(encoding="utf-8"))
    entry = pin["operators"]["chunk_kda_fwd_prepare"]
    for relative, expected in entry["files"].items():
        path = SOURCE / relative
        if digest(path) != expected:
            raise ValueError(f"Upstream file differs from upstream.json: {path}")
    cases = json.loads((SOURCE / entry["cases"]).read_text(encoding="utf-8"))
    if [case["id"] for case in cases] != list(range(entry["case_count"])):
        raise ValueError("chunk_kda_fwd_prepare acceptance requires all 200 upstream cases, in order")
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
    """Load the copied upstream executor without registering it as a DUT."""
    spec = importlib.util.spec_from_file_location("chunk_kda_fwd_prepare_upstream_executor",
                                                  SOURCE / "executor_chunk_kda_fwd_prepare.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def case_entry(name, case):
    """One frozen case's declaration for the requested public input name."""
    for item in case["inputs"]:
        entry = item[0] if isinstance(item, list) else item
        if entry["name"] == name:
            return entry
    raise ValueError(f"case {case['id']} declares no input {name!r}")


def scalar_values(case):
    """Non-tensor public inputs, read from the frozen case declaration."""
    return {name: case_entry(name, case)["range_values"]
            for name in ("layout", "scale", "chunk_size", "epsilon", "use_qk_l2norm_in_kernel",
                         "use_gate_in_kernel", "use_beta_sigmoid_in_kernel", "allow_neg_eigval",
                         "safe_gate", "lower_bound", "use_exp2", "backward_mode")}


def case_spec(inputs, case):
    """The executor's own scalar spec: real tensors plus the frozen scalar inputs."""
    values = {name: getattr(inputs, name) for name in TENSORS}
    values.update(scalar_values(case))
    return executor_module()._derive_spec(values, case["id"])  # pylint: disable=protected-access


def build_inputs(case):
    """Run the pinned ATK dataset plus the upstream executor's preprocessing."""
    from atk.case_generator.utils.plugins_register import init_registry
    from atk.tasks.dataset.base_dataset import OpsDataset

    init_registry()
    data = next(OpsDataset([json.loads(json.dumps(case))], case["id"]))
    names = [(item[0] if isinstance(item, list) else item)["name"] for item in case["inputs"]]
    executor = executor_module()
    # The pinned executor owns this preprocessing; it is not reimplemented here.
    return executor._direct_inputs(dict(zip(names, data.args)),  # pylint: disable=protected-access
                                   high_precision=False)


def case_attrs(inputs, case):
    """The attribute set both worker ends pass to the public API."""
    spec = case_spec(inputs, case)
    return {
        "layout": str(spec["layout"]),
        "scale": float(spec["scale"]),
        "chunk_size": int(spec["chunk_size"]),
        "epsilon": float(spec["epsilon"]),
        "use_qk_l2norm_in_kernel": bool(spec["use_qk_l2norm_in_kernel"]),
        "use_gate_in_kernel": bool(spec["use_gate_in_kernel"]),
        "use_beta_sigmoid_in_kernel": bool(spec["use_beta_sigmoid_in_kernel"]),
        "allow_neg_eigval": bool(spec["allow_neg_eigval"]),
        "safe_gate": bool(spec["safe_gate"]),
        "lower_bound": float(spec["lower_bound"]),
        "use_exp2": bool(spec["use_exp2"]),
        "cu_seqlens": list(inputs.cu_seqlens) if inputs.cu_seqlens is not None else None,
        "chunk_indices": list(inputs.chunk_indices) if inputs.chunk_indices is not None else None,
        "backward_mode": str(spec["backward_mode"]),
    }


def expected_shapes(inputs, attrs):
    """Shapes from the upstream documented head-major output table."""
    q = tuple(inputs.q.shape)
    v = tuple(inputs.v.shape)
    layout = attrs["layout"]
    packed = layout in ("NTD", "TND")
    if layout == "NTD":
        heads, tokens, key_dim = q
        value_heads, value_dim, batch = v[0], v[2], 1
    elif layout == "TND":
        tokens, heads, key_dim = q
        value_heads, value_dim, batch = v[1], v[2], 1
    elif layout == "BSND":
        batch, tokens, heads, key_dim = q
        value_heads, value_dim = v[2], v[3]
    else:
        batch, heads, tokens, key_dim = q
        value_heads, value_dim = v[1], v[3]
    prefix = (value_heads, tokens) if packed else (batch, value_heads, tokens)
    qk_prefix = (heads, tokens) if packed else (batch, heads, tokens)
    return (prefix + (key_dim,), prefix + (64,), prefix + (64,), prefix + (key_dim,),
            prefix + (value_dim,), prefix + (key_dim,), prefix + (key_dim,), prefix + (key_dim,),
            qk_prefix + (key_dim,), qk_prefix + (key_dim,), qk_prefix, qk_prefix, prefix)


def validate_contract(result, inputs, attrs, torch, check_dtype):
    """Check the fixed thirteen-slot contract on either backend."""
    if not isinstance(result, (tuple, list)) or len(result) != len(OUTPUT_NAMES):
        raise TypeError("chunk_kda_fwd_prepare must return exactly 13 output slots")
    mask = OUTPUT_MASKS[attrs["backward_mode"]]
    shapes = expected_shapes(inputs, attrs)
    for name, value, enabled, shape in zip(OUTPUT_NAMES, result, mask, shapes):
        if not enabled:
            if value is not None:
                raise ValueError(f"output {name} must be None in {attrs['backward_mode']} mode")
            continue
        if value is None:
            raise ValueError(f"output {name} is required in {attrs['backward_mode']} mode")
        if tuple(value.shape) != tuple(shape):
            raise ValueError(f"output {name} shape {tuple(value.shape)} != {tuple(shape)}")
        if check_dtype:
            expected = torch.float32 if name in OUTPUT_FP32 else torch.bfloat16
            if value.dtype != expected:
                raise TypeError(f"output {name} dtype {value.dtype} != {expected}")
    return result


def run_reference(cases, output):
    """Optional CPU diagnostic: keep the upstream FP64 golden beside the pair."""
    executor = executor_module()
    rows = []
    for case in cases:
        inputs = build_inputs(case)
        values = executor.run_cpu(case_spec(inputs, case), inputs)
        arrays = {}
        for name, value in zip(OUTPUT_NAMES, values):
            if value is None:
                continue
            arrays[name] = value.float().numpy()
        directory = output / str(case["id"])
        directory.mkdir(exist_ok=True)
        np.savez(directory / "cpu_golden.npz", **arrays)
        rows.append({"id": case["id"], "outputs": sorted(arrays),
                     "sha256": digest(directory / "cpu_golden.npz")})
    return rows


def cpu_golden(tensors, attrs):
    """The pinned upstream FP64 reference for a caller-supplied input set.

    The ordinary pytest uses this instead of reimplementing the gate prefix,
    L2 statistics or beta sigmoid: those formulas stay the upstream executor's,
    so a local derivation bug cannot masquerade as an operator defect.
    """
    executor = executor_module()
    values = dict(tensors)
    values.update({name: attrs[name] for name in
                   ("layout", "scale", "chunk_size", "epsilon", "use_qk_l2norm_in_kernel",
                    "use_gate_in_kernel", "use_beta_sigmoid_in_kernel", "allow_neg_eigval",
                    "safe_gate", "lower_bound", "use_exp2", "backward_mode")})
    prepared = executor._direct_inputs(values, high_precision=False)  # pylint: disable=protected-access
    spec = executor._derive_spec(values, 0)  # pylint: disable=protected-access
    return executor.run_cpu(spec, prepared)
