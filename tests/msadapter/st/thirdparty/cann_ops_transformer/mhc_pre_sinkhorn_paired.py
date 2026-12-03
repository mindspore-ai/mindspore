"""MhcPreSinkhorn's pinned case matrix and public two-framework call binding.

The ATK main standard compares real torch_npu ``cann_ops_transformer`` with the
MSAdapter adapter on the same saved inputs. The frozen CSV assigns different
tolerances per output (hin 1e-3 fp16 / 4e-3 bf16, the float32 outputs 1e-4), and
the shared runner applies one (rtol, atol) per case, so each row becomes two
comparison groups: ``hin`` and the float32 pair. The CPU golden is diagnostic only.
"""
import importlib
import inspect
from pathlib import Path

import numpy as np

from common.artifacts import distribution_info, save_inputs, write_json
import mhc_pre_sinkhorn_reference as original


def check_environment():
    pin, _ = original.load_cases()
    return original.check_cpu_environment(pin)


def _dtype_of(name, torch):
    return torch.float16 if name == "float16" else torch.bfloat16


def prepare(output):
    """Generate each fixed input once; the CPU golden is not computed here."""
    import torch
    pin, cases = original.load_cases()
    write_json(output / "prepare-runtime.json", check_environment())
    write_json(output / "upstream.json", pin)
    manifest = []
    for case in cases:
        staging = output / case["id"]
        staging.mkdir()
        inputs = original.build_inputs(case)
        np.savez(staging / "inputs.npz", **inputs)
        x = torch.from_numpy(inputs["x"]).to(_dtype_of(case["x_dtype"], torch))
        tensors = {"x": x,
                   "phi": torch.from_numpy(inputs["phi"]),
                   "alpha": torch.from_numpy(inputs["alpha"]),
                   "bias": torch.from_numpy(inputs["bias"])}
        # hin follows the x-dtype tolerance; hPost/hRes share the 1e-4 float32
        # tolerance that the frozen CSV assigns to every float32 output. The
        # shared runner applies one (rtol, atol) per case, so each row becomes
        # two comparison groups and the payload is written into each group dir.
        for suffix, group, selection, tolerance in (
                ("hin", "atk_hin", [0], case["tolerances"][0]),
                ("f32", "atk_f32", [1, 2], case["tolerances"][1])):
            case_id = f"{case['id']}-{suffix}"
            directory = output / case_id
            directory.mkdir()
            manifest.append({
                "id": case_id,
                "group": group,
                "attrs": case["attrs"],
                "selection": selection,
                "payload": save_inputs(directory, tensors),
                "comparison": {"kind": "allclose", "rtol": float(tolerance[0]),
                               "atol": float(tolerance[1])},
            })
    write_json(output / "paired-cases.json", manifest)


def api(backend, upstream_module):
    """Bind the public callable visible to this worker and its defining file."""
    package = upstream_module if backend == "torch_npu" and upstream_module else "cann_ops_transformer"
    module = importlib.import_module(package + ".ops")
    function = module.mhc_pre_sinkhorn
    return function, inspect.getfile(function)


def invoke(function, tensors, case, backend, torch):
    """Call the unmodified upstream signature and check the three-output contract."""
    if backend not in ("torch_npu", "msadapter"):
        raise ValueError("Unknown MhcPreSinkhorn test backend")
    attrs = case["attrs"]
    hin, h_post, h_res = function(tensors["x"], tensors["phi"], tensors["alpha"], tensors["bias"],
                                  attrs["hc_mult"], attrs["num_iters"], attrs["hc_eps"],
                                  attrs["norm_eps"])
    x_shape = tensors["x"].shape
    n = attrs["hc_mult"]
    expected = {
        0: tuple(x_shape[:-2]) + (x_shape[-1],),
        1: tuple(x_shape[:-2]) + (n,),
        2: tuple(x_shape[:-2]) + (n * n,),
    }
    output_dtypes = {0: tensors["x"].dtype, 1: torch.float32, 2: torch.float32}
    values = (hin, h_post, h_res)
    for index in case["selection"]:
        if tuple(values[index].shape) != expected[index]:
            raise ValueError(f"output {index} shape differs from its contract")
        if values[index].dtype != output_dtypes[index]:
            raise TypeError(f"output {index} dtype differs from its contract")
    return tuple(values[index] for index in case["selection"])


def upstream_provenance(upstream_module):
    """Record the installed cann_ops_transformer distribution that torch_npu used."""
    package = upstream_module or "cann_ops_transformer"
    module = importlib.import_module(package)
    return distribution_info(package, Path(module.__file__).resolve().parent)
