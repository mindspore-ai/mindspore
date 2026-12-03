"""CausalConv1d FN's fixed upstream generation and public two-framework binding."""
import importlib
import inspect
from pathlib import Path

import numpy as np

from common.artifacts import distribution_info, read_json, save_inputs, write_json
import causal_conv1d_fn_reference as original


def check_environment():
    pin, _ = original.load_cases()
    return original.check_cpu_environment(pin)


def _dtype(name, case):
    """The saved tensor names carry their own transport dtype."""
    return original.dtype_of(case) if name in original.DATA_TENSORS else "int32"


def prepare(output):
    """Keep the original ATK input generation; the CPU golden stays optional."""
    import torch
    pin, cases = original.load_cases()
    write_json(output / "prepare-runtime.json", check_environment())
    write_json(output / "upstream.json", pin)
    original.prepare(output, pin, cases, cpu_reference=False)
    manifest = []
    for case in cases:
        directory = output / str(case["id"])
        with np.load(directory / "inputs.npz", allow_pickle=False) as arrays:
            tensors = {name: torch.from_numpy(arrays[name]).to(getattr(torch, _dtype(name, case)))
                       for name in original.TENSORS}
        attrs = read_json(directory / "attrs.json")
        manifest.append({"id": str(case["id"]), "group": "atk", "attrs": attrs, "atk_case": case,
                         "payload": save_inputs(directory, tensors)})
    write_json(output / "paired-cases.json", manifest)


def api(backend, upstream_module):
    """Bind the public API from the package visible to this worker."""
    package = upstream_module if backend == "torch_npu" and upstream_module else "fla_npu"
    module = importlib.import_module(package + ".ops.ascendc")
    function = module.causal_conv1d_fn
    return function, inspect.getfile(function)


def invoke(function, tensors, case, backend, torch):
    """Call the unmodified upstream signature and check its output contract."""
    if backend not in ("torch_npu", "msadapter"):
        raise ValueError("Unknown CausalConv1d FN test backend")
    result = function(*(tensors[name] for name in original.TENSORS), **case["attrs"])
    if result.dtype != tensors["x"].dtype:
        raise TypeError("CausalConv1d FN output dtype must match x")
    if tuple(result.shape) != tuple(tensors["x"].shape):
        raise ValueError("CausalConv1d FN output shape must match x")
    return result


def upstream_provenance(upstream_module):
    """Record the wheel and the Python/ABI launcher that really answers the op."""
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
