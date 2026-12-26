"""Finalize's upstream ATK generation and public two-framework call binding."""
import importlib
import importlib.metadata
import inspect
from pathlib import Path

import numpy as np

from common.artifacts import distribution_info, read_json, save_inputs, write_json
import finalize_reference as original


def check_environment():
    pin, _ = original.load_cases()
    return original.check_cpu_environment(pin)


def prepare(output):
    """Keep original ATK generation while skipping optional CPU golden computation."""
    import torch
    pin, cases = original.load_cases()
    write_json(output / "prepare-runtime.json", check_environment())
    write_json(output / "upstream.json", pin)
    original.prepare(output, pin, cases, cpu_reference=False)
    manifest = []
    for case in cases:
        directory = output / str(case["id"])
        with np.load(directory / "inputs.npz", allow_pickle=False) as arrays:
            tensors = {name: torch.from_numpy(arrays[name]).to(torch.bfloat16) for name in original.TENSORS}
        attrs = read_json(directory / "attrs.json")
        manifest.append({"id": str(case["id"]), "group": "atk", "attrs": attrs, "atk_case": case,
                         "payload": save_inputs(directory, tensors)})
    write_json(output / "paired-cases.json", manifest)


def api(backend, upstream_module):
    """Bind the public API from the package visible to this worker."""
    package = upstream_module if backend == "torch_npu" and upstream_module else "fla_npu"
    module = importlib.import_module(package + ".ops.ascendc")
    function = module.chunk_kda_fwd_finalize
    return function, inspect.getfile(function)


def invoke(function, tensors, case, backend, torch):
    """Call the unmodified Finalize signature and check its output contract."""
    if backend not in ("torch_npu", "msadapter"):
        raise ValueError("Unknown Finalize test backend")
    result = function(*(tensors[name] for name in original.TENSORS), **case["attrs"])
    if result.dtype != torch.bfloat16:
        raise TypeError("Finalize output must be BF16")
    shape = tensors["qg_scaled"].shape
    layout = case["attrs"]["output_layout"]
    if layout in ("TND", "NTD"):
        expected = (shape[1], shape[0], 128) if layout == "TND" else (shape[0], shape[1], 128)
    else:
        expected = (shape[0], shape[2], shape[1], 128) if layout == "BSND" else tuple(shape[:-1]) + (128,)
    if tuple(result.shape) != expected:
        raise ValueError("Finalize output shape differs from its contract")
    return result


def upstream_provenance(upstream_module):
    """Record the wheel and all Python/ABI launchers, including ctypes implementation."""
    module = importlib.import_module(upstream_module or "fla_npu")
    installed = []
    for name in ("flash-linear-attention-npu-a2", "flash-linear-attention-npu-a3", "flash-linear-attention-npu-a5"):
        try:
            importlib.metadata.distribution(name)
            installed.append(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    if len(installed) != 1:
        raise ValueError("Expected exactly one installed FLA NPU chip distribution")
    return distribution_info(installed[0], Path(module.__file__).resolve().parent)
