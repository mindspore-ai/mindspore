"""Recompute upstream ATK generation plus explicit MS-owned extra cases."""
import copy
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
from pathlib import Path
import sys

from common.artifacts import distribution_info, digest, save_inputs, write_json


PIN = Path(__file__).with_name("upstream.json")
SOURCE = Path(__file__).parent / "upstream" / "chunk_kda_bwd_recompute"

TENSORS = ("q", "k", "v", "g", "beta", "A", "A_log", "dt_bias")
PUBLIC_ATTRS = ("chunk_size", "use_gate", "use_exp2", "lower_bound", "input_layout")


def load_pin():
    """Validate the vendored upstream assets before importing their code."""
    pin = json.loads(PIN.read_text(encoding="utf-8"))
    entry = pin["chunk_kda_bwd_recompute"]
    for relative, expected in entry["files"].items():
        if digest(SOURCE / relative) != expected:
            raise ValueError(f"Upstream asset differs from upstream.json: {relative}")
    return pin, entry


def _executor_module(entry):
    spec = importlib.util.spec_from_file_location("kda_recompute_upstream_executor", SOURCE / entry["executor"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_environment():
    """Pin the generation environment and reject adapter contamination."""
    import atk
    import torch

    pin, entry = load_pin()
    if any(name in sys.modules for name in ("mindspore", "msadapter", "torch_npu")):
        raise RuntimeError("Reference process imported an adapter or NPU backend")
    versions = {name: importlib.metadata.version(name) for name in pin["cpu_versions"]}
    if versions == entry["a5_reference"]["cpu_versions"]:
        pin = entry["a5_reference"]
    if versions != pin["cpu_versions"]:
        raise ValueError(f"Reference environment differs: {versions}")
    root = Path(atk.__file__).parent
    for relative, expected in pin["atk_files"].items():
        if digest(root / relative) != expected:
            raise ValueError(f"ATK source differs: {root / relative}")
    if torch.Tensor.__module__ != "torch":
        raise RuntimeError("Reference requires the pinned real PyTorch")
    return {"versions": versions, "torch": torch.__file__, "atk": atk.__file__, "python": sys.executable}


def _case_spec(case):
    """Read the generated case's case_spec without importing ATK's data loader."""
    for item in case.get("inputs", []):
        if item.get("name") == "case_spec":
            value = item.get("range_values")
            return json.loads(value) if isinstance(value, str) else value
    raise ValueError(f"case {case.get('id')} has no case_spec input")


def extra_specs():
    """MS-owned coverage beyond the three pinned upstream ATK cases."""
    base = {"dtype": "bf16", "B": 1, "HK": 1, "HV": 1, "T": 64, "K": 128, "V": 128, "chunk_size": 64,
            "g_dtype": "bf16", "beta_dtype": "bf16", "use_gate": True, "use_exp2": True,
            "has_dt_bias": True, "lower_bound": -5.0, "input_layout": "BNSD"}
    specs = []

    def add(**updates):
        spec = dict(base)
        spec.update(updates)
        spec["seed"] = 2026122900 + len(specs)
        specs.append(spec)

    # Chunk tail boundaries on the supported dense BNSD contract.
    for tokens in (16, 63, 64, 65, 129, 257):
        add(T=tokens, name=f"bf16_tail{tokens}")
    # Batch and GQA head ratios.
    add(B=2, HK=2, HV=2, T=65, name="bf16_batch2_h2")
    add(HK=1, HV=2, T=64, name="bf16_gqa_1to2")
    add(HK=2, HV=4, T=48, name="bf16_gqa_2to4_short")
    add(B=2, HK=1, HV=4, T=129, name="bf16_batch2_gqa_1to4")
    # Both supported gate/beta dtypes, including mixed pairs.
    add(g_dtype="fp32", name="g_fp32_beta_bf16")
    add(beta_dtype="fp32", name="g_bf16_beta_fp32")
    add(g_dtype="fp32", beta_dtype="fp32", name="g_beta_fp32")
    add(g_dtype="fp32", beta_dtype="fp32", T=65, name="g_beta_fp32_tail65")
    # Explicit attribute branches.
    add(use_exp2=False, name="no_exp2")
    add(use_exp2=False, g_dtype="fp32", name="no_exp2_g_fp32")
    add(lower_bound=-1.5, name="lower_bound_minus1_5")
    add(lower_bound=-0.5, T=65, name="lower_bound_minus0_5_tail65")
    add(has_dt_bias=False, name="no_dt_bias")
    add(has_dt_bias=False, T=63, g_dtype="fp32", name="no_dt_bias_g_fp32_tail63")
    add(use_gate=False, name="no_gate")
    add(use_gate=False, T=16, name="no_gate_tail16")
    # input_layout is a pass-through attribute; NTD accepts a dense rank-4 view.
    add(input_layout="NTD", name="layout_ntd_dense")
    add(T=96, input_layout="NTD", cu_seqlens=[0, 32, 96], chunk_indices=[0, 0, 1, 0],
        name="two_sequences")
    return specs


def _manifest_case(executor, torch, spec, atk_case):
    """Generate one shared set of tensors and preserve its call attributes."""
    inputs = executor.build_inputs(spec, torch.device("cpu"))
    tensors = {name: inputs[name] for name in TENSORS if inputs.get(name) is not None}
    attrs = {
        "chunk_size": int(inputs["chunk_size"]),
        "use_gate": bool(inputs["use_gate"]),
        "use_exp2": bool(inputs["use_exp2"]),
        "lower_bound": float(inputs["lower_bound"]),
        "input_layout": str(spec.get("input_layout", "BNSD")),
        "cu_seqlens": spec.get("cu_seqlens"),
        "chunk_indices": spec.get("chunk_indices"),
    }
    return tensors, attrs, atk_case


def prepare(output):
    """Keep the fixed upstream ATK set and add explicit MS-owned extra cases."""
    pin, entry = load_pin()
    write_json(output / "prepare-runtime.json", check_environment())
    write_json(output / "upstream.json", pin)
    import torch

    executor = _executor_module(entry)
    manifest = []
    cases = json.loads((SOURCE / entry["cases"]).read_text(encoding="utf-8"))
    for case in cases:
        spec = _case_spec(case)
        tensors, attrs, atk_case = _manifest_case(executor, torch, spec, copy.deepcopy(case))
        directory = output / str(case["id"])
        directory.mkdir()
        manifest.append({"id": str(case["id"]), "group": "atk", "attrs": attrs, "atk_case": atk_case,
                         "payload": save_inputs(directory, tensors)})
    for index, spec in enumerate(extra_specs()):
        atk_case = {"id": index, "name": "chunk_kda_bwd_recompute"}
        tensors, attrs, atk_case = _manifest_case(executor, torch, spec, atk_case)
        directory = output / ("extra-" + str(index))
        directory.mkdir()
        manifest.append({"id": "extra-" + str(index), "group": "extra", "attrs": attrs, "atk_case": atk_case,
                         "payload": save_inputs(directory, tensors)})
    # Both framework bindings dispatch the identical OPP on identical tensor bytes.
    # Require exact numeric equality for this pair. The upstream double benchmark
    # config is for CPU references and remains intact in each original ATK case.
    for case in manifest:
        case["comparison"] = {"kind": "allclose", "rtol": 0.0, "atol": 0.0}
    write_json(output / "paired-cases.json", manifest)


def api(backend, upstream_module):
    """Bind the public API from the package this worker actually imported."""
    package = upstream_module if backend == "torch_npu" and upstream_module else "fla_npu"
    module = importlib.import_module(package + ".ops.ascendc")
    function = module.chunk_kda_bwd_recompute
    return function, inspect.getfile(function)


def invoke(function, tensors, case, backend, torch):
    """Call the unmodified public signature and check the five-output contract."""
    if backend not in ("torch_npu", "msadapter"):
        raise ValueError("Unknown chunk_kda_bwd_recompute test backend")
    attrs = case["attrs"]
    result = function(
        tensors["q"], tensors["k"], tensors["v"], tensors["g"], tensors["beta"], tensors["A"],
        attrs["chunk_size"], A_log=tensors.get("A_log"), dt_bias=tensors.get("dt_bias"),
        cu_seqlens=attrs["cu_seqlens"], chunk_indices=attrs["chunk_indices"],
        use_gate_in_kernel=attrs["use_gate"], use_exp2=attrs["use_exp2"],
        lower_bound=attrs["lower_bound"], input_layout=attrs.get("input_layout", "BNSD"))
    if not isinstance(result, (tuple, list)) or len(result) != 5:
        raise TypeError("chunk_kda_bwd_recompute must return five outputs")
    g = tensors["g"]
    v = tensors["v"]
    if attrs["use_gate"]:
        if result[0] is None or tuple(result[0].shape) != tuple(g.shape) or result[0].dtype != torch.float32:
            raise TypeError("gk contract differs")
    elif result[0] is not None:
        raise TypeError("gk must be None when use_gate_in_kernel is false")
    expected_shapes = (tuple(g.shape), tuple(v.shape), tuple(v.shape), tuple(g.shape), tuple(g.shape))
    actual_shapes = tuple(None if value is None else tuple(value.shape) for value in result)
    if actual_shapes[1:] != expected_shapes[1:]:
        raise ValueError(f"recompute output shapes {actual_shapes} differ from {expected_shapes}")
    expected_dtypes = (None, torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16)
    for index in range(1, 5):
        if result[index].dtype != expected_dtypes[index]:
            raise TypeError(f"recompute output {index} dtype differs: {result[index].dtype}")
    return tuple(result)


def upstream_provenance(upstream_module):
    """Record the wheel and its real Python/ABI launcher sources."""
    module = importlib.import_module(upstream_module or "fla_npu")
    installed = []
    for name in ("flash-linear-attention-npu-a2", "flash-linear-attention-npu-a3",
                 "flash-linear-attention-npu-a5"):
        try:
            importlib.metadata.distribution(name)
            installed.append(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    if len(installed) != 1:
        raise ValueError("Expected exactly one installed FLA NPU chip distribution")
    return distribution_info(installed[0], Path(module.__file__).resolve().parent)
