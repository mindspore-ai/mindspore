"""BwdDhu's upstream ATK input generation and public two-framework call binding.

The saved tensors come from the vendored upstream executor's own helpers, so they
are the ones the fixed 200-case manifest describes. The original ATK executor
resolves its shared helpers and CPU golden through repository-relative paths that
only exist in the upstream checkout; this module reuses the identical vendored
functions and the original case manifest instead of rewriting that file.
"""
import importlib
import importlib.metadata
import importlib.util
import inspect
from pathlib import Path

import numpy as np

from common.artifacts import digest, distribution_info, read_json, save_inputs, write_json

# The vendored executor keeps its generation helpers module-private and its
# public `build_inputs` calls them the same way; this plugin reproduces that
# exactly, so it reads the pinned helpers directly instead of forking them.
# pylint: disable=protected-access

SOURCE = Path(__file__).with_name("upstream") / "chunk_gated_delta_rule_bwd_dhu"
PIN = SOURCE / "upstream.json"
TENSORS = ("q", "k", "w", "d_o", "dv", "g", "gK", "h0", "dht")
LORES = ("q", "k", "w", "d_o", "dv", "gK", "h0", "dht")
ATTRS = ("scale", "chunk_size", "use_exp2", "transpose_state_layout")
EXPECTED_CASES = 200
STANDARD = "mixed_tolerance_bm"


def _load(name, path):
    """Import one vendored upstream module under its own private name."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _helpers():
    return _load("bwd_dhu_vendored_common", SOURCE / "_ascendc_common_executor.py")


def _prepare_chunk_indices(cu_seqlens, chunk_size=64):
    """Verbatim canonical derivation from the vendored upstream pytest module.

    The upstream `test_chunk_gated_delta_rule_bwd_dhu.py` imports `ct`, a helper
    of the upstream test harness that is not part of this repository, so its
    single 8-line pure function is reproduced here rather than importing the
    module. It fills the canonical (sequence, local chunk) list, which the
    operator itself also derives when `chunk_indices` is omitted.
    """
    indices = []
    for sequence in range(len(cu_seqlens) - 1):
        length = cu_seqlens[sequence + 1] - cu_seqlens[sequence]
        for local in range((length + chunk_size - 1) // chunk_size):
            indices.extend((sequence, local))
    return indices


def load_pin():
    """Validate every vendored byte against upstream.json before using it."""
    pin = read_json(PIN)
    for relative, expected in pin["files"].items():
        if digest(SOURCE / relative) != expected:
            raise ValueError(f"Vendored upstream file differs from its pin: {SOURCE / relative}")
    return pin, read_json(SOURCE / pin["cases"])


def check_environment():
    """Pin generation/comparison code and reject adapter contamination."""
    import sys
    import atk
    import torch

    if any(name in sys.modules for name in ("mindspore", "msadapter", "torch_npu")):
        raise RuntimeError("CPU preparation process imported an adapter or NPU backend")
    pin, cases = load_pin()
    versions = {name: importlib.metadata.version(name) for name in pin["cpu_versions"]}
    if versions != pin["cpu_versions"]:
        raise ValueError(f"CPU generation environment differs: {versions}; expected {pin['cpu_versions']}")
    if len(cases) != EXPECTED_CASES or [case["id"] for case in cases] != list(range(EXPECTED_CASES)):
        raise ValueError("BwdDhu acceptance requires all 200 upstream cases, in order")
    root = Path(atk.__file__).parent
    for relative, expected in pin["atk_files"].items():
        if digest(root / relative) != expected:
            raise ValueError(f"ATK source differs: {root / relative}")
    if torch.Tensor.__module__ != "torch" or torch.version.cuda is not None:
        raise RuntimeError("Reference requires the pinned real CPU PyTorch")
    return {"versions": versions, "torch": torch.__file__, "atk": atk.__file__,
            "python": sys.executable, "isolated": bool(sys.flags.isolated)}


def _case_spec(case):
    """The original generator embeds the concrete case attributes as JSON."""
    for item in case["inputs"]:
        if item["name"] == "case_spec":
            return dict(__import__("json").loads(item["range_values"]))
    raise ValueError(f"Case {case['id']} has no case_spec")


def _build_inputs(spec, device):
    """Reproduce the upstream executor's build_inputs, including optional tensors."""
    import torch

    helpers = _helpers()
    dtype_name = str(spec.get("dtype", "bf16")).lower()
    calc_dtype = helpers._calc_dtype(dtype_name, False)
    seed = int(spec.get("seed", 20260817))
    B, HK, HV, T, K, V = (int(spec[name]) for name in ("B", "HK", "HV", "T", "K", "V"))
    chunk_size = int(spec["chunk_size"])
    state_v_first = bool(spec.get("state_v_first", False))
    state_tail = (V, K) if state_v_first else (K, V)
    cu_seqlens = spec.get("cu_seqlens")
    if cu_seqlens is not None and (B != 1 or cu_seqlens[-1] != T):
        raise ValueError("Variable-length cases require B=1 and cu_seqlens[-1]=T")
    state_count = len(cu_seqlens) - 1 if cu_seqlens is not None else B
    use_gk = bool(spec.get("use_gk", False))
    inputs = {
        "q": helpers._randn((B, HK, T, K), dtype_name, calc_dtype, device, seed + 1),
        "k": helpers._randn((B, HK, T, K), dtype_name, calc_dtype, device, seed + 2),
        "w": helpers._randn((B, HV, T, K), dtype_name, calc_dtype, device, seed + 3),
        "d_o": helpers._randn((B, HV, T, V), dtype_name, calc_dtype, device, seed + 4),
        "dv": helpers._randn((B, HV, T, V), dtype_name, calc_dtype, device, seed + 5),
        "g": None if use_gk else helpers._gate((B, HV, T), torch.float32, device, seed + 6),
        "gK": helpers._kda_gate((B, HV, T, K), dtype_name, calc_dtype, device, seed + 6) if use_gk else None,
        "h0": (helpers._randn((state_count, HV, *state_tail), dtype_name, calc_dtype, device, seed + 7)
               if bool(spec.get("with_h0", False)) else None),
        "dht": (helpers._randn((state_count, HV, *state_tail), dtype_name, calc_dtype, device, seed + 8)
                if bool(spec.get("with_dht", False)) else None),
        "cu_seqlens": cu_seqlens,
        "chunk_indices": (_prepare_chunk_indices(cu_seqlens, chunk_size)
                          if cu_seqlens is not None else None),
        "chunk_size": chunk_size,
        "scale": float(spec.get("scale", 1.0 / np.sqrt(K))),
        "use_exp2": use_gk,
        "transpose_state_layout": state_v_first,
    }
    return inputs


def prepare(output):
    """Save one pinned input set per case; no CPU golden is computed for the gate."""
    import torch

    pin, cases = load_pin()
    write_json(output / "prepare-runtime.json", check_environment())
    write_json(output / "upstream.json", pin)
    manifest = []
    for case in cases:
        directory = output / str(case["id"])
        directory.mkdir()
        cpu = _build_inputs(_case_spec(case), torch.device("cpu"))
        tensors = {}
        attrs = {name: None for name in TENSORS}
        for name in LORES:
            value = cpu[name]
            if value is None:
                continue
            if value.dtype not in (torch.bfloat16, torch.float16):
                raise ValueError(f"Expected a low-precision input: {name}")
            tensors[name] = value
            attrs[name] = {"dtype": str(value.dtype).rsplit(".", 1)[-1], "shape": list(value.shape)}
        if cpu["g"] is not None:
            if cpu["g"].dtype != torch.float32:
                raise ValueError("The upstream gate g is FP32")
            tensors["g"] = cpu["g"]
            attrs["g"] = {"dtype": "float32", "shape": list(cpu["g"].shape)}
        for name in ATTRS:
            attrs[name] = cpu[name]
        if cpu["cu_seqlens"] is not None:
            attrs["cu_seqlens"] = list(cpu["cu_seqlens"])
            attrs["chunk_indices"] = list(cpu["chunk_indices"])
        write_json(directory / "attrs.json", attrs)
        manifest.append({"id": str(case["id"]), "group": "atk", "atk_case": case,
                         "attrs": attrs, "attrs_sha256": digest(directory / "attrs.json"),
                         "payload": save_inputs(directory, tensors)})
    write_json(output / "paired-cases.json", manifest)


def api(backend, upstream_module):
    """Bind the public API from the package visible to this worker."""
    package = upstream_module if backend == "torch_npu" and upstream_module else "fla_npu"
    module = importlib.import_module(package + ".ops.ascendc")
    function = module.chunk_gated_delta_rule_bwd_dhu
    return function, inspect.getfile(function)


def _metadata_tensor(values, backend, torch, like):
    """The int64 metadata arrays travel as each framework's own tensor type."""
    if backend == "torch_npu":
        return torch.tensor(list(values), dtype=torch.int64, device=like.device)
    import mindspore as ms
    return ms.Tensor(list(values), ms.int64)


def invoke(function, tensors, case, backend, torch):
    """Call the unmodified public signature and check its output contract.

    MindSpore is imported only on the adapter end. The reference end must stay
    free of the adapter framework: the shared worker rejects a torch_npu process
    that has imported mindspore, and importing it here (after provenance was
    written) would bypass that check and quietly contaminate the baseline.
    """
    attrs = case["attrs"]
    inputs = {name: (tensors[name] if attrs[name] is not None else None) for name in TENSORS}
    cu_tensor = None
    if attrs.get("cu_seqlens") is not None:
        cu_tensor = _metadata_tensor(attrs["cu_seqlens"], backend, torch, inputs["q"])
    ci_tensor = None
    if attrs.get("chunk_indices") is not None:
        ci_tensor = _metadata_tensor(attrs["chunk_indices"], backend, torch, inputs["q"])
    result = function(
        inputs["q"], inputs["k"], inputs["w"], inputs["d_o"], inputs["dv"],
        attrs["scale"], attrs["chunk_size"],
        g=inputs["g"], gK=inputs["gK"], h0=inputs["h0"], dht=inputs["dht"],
        cu_seqlens=cu_tensor, chunk_indices=ci_tensor,
        use_exp2=attrs["use_exp2"], transpose_state_layout=attrs["transpose_state_layout"],
    )
    if not isinstance(result, (tuple, list)) or len(result) != 3:
        raise TypeError("BwdDhu must return a three-element (dh, dh0, dv2) tuple")
    dh, dh0, dv2 = result
    has_h0 = attrs["h0"] is not None
    if has_h0 != (dh0 is not None):
        raise ValueError("dh0 presence must mirror whether h0 was supplied")
    q_shape = inputs["q"].shape
    dv_shape = inputs["dv"].shape
    chunks = len(attrs["chunk_indices"]) // 2 if attrs.get("chunk_indices") is not None \
        else (int(q_shape[2]) + int(attrs["chunk_size"]) - 1) // int(attrs["chunk_size"])
    expected_dh = (int(q_shape[0]), chunks, int(dv_shape[1]), int(q_shape[3]), int(dv_shape[3]))
    if tuple(int(size) for size in dh.shape) != expected_dh:
        raise ValueError(f"dh shape {tuple(dh.shape)} differs from {expected_dh}")
    if tuple(int(size) for size in dv2.shape) != tuple(int(size) for size in dv_shape):
        raise ValueError("dv2 shape must match dv")
    if backend == "msadapter":
        import mindspore as ms
        low = (ms.bfloat16, ms.float16)
    else:
        low = (torch.bfloat16, torch.float16)
    for name, value in (("dh", dh), ("dh0", dh0)):
        if value is not None and value.dtype not in low:
            raise TypeError(f"{name} dtype must be one of the low-precision input dtypes")
    if dh.dtype != dv2.dtype:
        raise TypeError("dh and dv2 must share one low-precision dtype")
    return result


def upstream_provenance(upstream_module):
    """Record the selected chip wheel and its runtime source hashes."""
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
