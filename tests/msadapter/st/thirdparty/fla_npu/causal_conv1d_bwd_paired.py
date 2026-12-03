"""CausalConv1d BWD's fixed upstream generation and public two-framework binding."""
import importlib
import inspect
from pathlib import Path

import numpy as np

from common.artifacts import distribution_info, read_json, save_inputs, write_json
import causal_conv1d_bwd_reference as original


def check_environment():
    pin, _ = original.load_cases()
    return original.check_cpu_environment(pin)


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
            # dtype_of returns a transport name such as "bfloat16"; Tensor.to()
            # interprets a bare string as a device, so resolve the real dtype.
            tensors = {name: torch.from_numpy(arrays[name]).to(getattr(torch, original.dtype_of(case)))
                       for name in original.TENSORS}
        attrs = read_json(directory / "attrs.json")
        manifest.append({"id": str(case["id"]), "group": "atk", "attrs": attrs, "atk_case": case,
                         "payload": save_inputs(directory, tensors)})
    write_json(output / "paired-cases.json", manifest)


def api(backend, upstream_module):
    """Bind the public API from the package visible to this worker."""
    package = upstream_module if backend == "torch_npu" and upstream_module else "fla_npu"
    module = importlib.import_module(package + ".ops.ascendc")
    function = module.causal_conv1d_bwd
    return function, inspect.getfile(function)


def invoke(function, tensors, case, backend, torch):
    """Call the unmodified upstream signature; gate on the upstream-defined outputs.

    The fixed upstream ATK executor returns only ``[:3]`` (dx, dw, db) and never
    compares dh0, because with ``initial_state=None`` the vendor kernel leaves
    dh0 unwritten (uninitialized buffer contents). The public call still returns
    four tensors, so the dh0 shape/dtype contract is checked, but its values are
    only gated when the case actually supplies an initial_state.
    """
    if backend not in ("torch_npu", "msadapter"):
        raise ValueError("Unknown CausalConv1d BWD test backend")
    attrs = case["attrs"]
    # Upstream positional order is x, y, weight, dy, initial_state, dht; the saved
    # payload only carries x/weight/dy and the optional tensors stay None here.
    result = function(tensors["x"], attrs["y"], tensors["weight"], tensors["dy"],
                      initial_state=attrs["initial_state"], dht=attrs["dht"],
                      activation=attrs["activation"], input_layout=attrs["input_layout"])
    if not isinstance(result, (tuple, list)) or len(result) != 4:
        raise TypeError("CausalConv1d BWD must return (dx, dw, db, dh0)")
    x, weight = tensors["x"], tensors["weight"]
    dx, dw, db, dh0 = result
    if tuple(dx.shape) != tuple(x.shape) or dx.dtype != x.dtype:
        raise ValueError("dx must match x's logical shape and dtype")
    if tuple(dw.shape) != tuple(weight.shape) or dw.dtype != weight.dtype:
        raise ValueError("dw must match weight's shape and dtype")
    if tuple(db.shape) != (weight.shape[1],) or db.dtype != weight.dtype:
        raise ValueError("db must have shape (D,) and weight's dtype")
    # dh0 shape/dtype is part of the public contract regardless of the values.
    if dh0.dtype != x.dtype or tuple(dh0.shape[1:]) != tuple(weight.shape):
        raise ValueError("dh0 must be [rows, W, D] in x's dtype")
    # The upstream ATK main gate compares only dx, dw and db. dh0 carries
    # meaningful values only when an initial_state is supplied.
    if attrs["initial_state"] is None:
        return (dx, dw, db)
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
