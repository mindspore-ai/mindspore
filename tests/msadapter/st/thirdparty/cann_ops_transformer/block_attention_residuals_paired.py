"""Operator-only case binding for the shared paired acceptance runner."""
import importlib
from pathlib import Path

import numpy as np

from common.artifacts import distribution_info, save_inputs, write_json
import block_attention_residuals_reference as reference


def check_environment():
    """Confirm the comparison process stayed free of both device runtimes."""
    import sys

    forbidden = ("mindspore", "msadapter", "torch_npu")
    contaminated = [name for name in forbidden if name in sys.modules]
    if contaminated:
        raise RuntimeError("Reference process imported a device runtime: " + ",".join(contaminated))
    import torch

    return {"torch": torch.__file__, "numpy": np.__version__}


def prepare(output):
    """Write the case manifest once; both ends replay the same saved inputs."""
    write_json(output / "prepare-runtime.json", check_environment())
    reference.prepare(output, save_inputs, write_json)


def api(backend, upstream_module):
    """Resolve the real upstream package on one end and the adapter on the other."""
    if backend == "torch_npu":
        package = upstream_module or "cann_ops_transformer"
        module = importlib.import_module(package)
        wrapper = importlib.import_module(package + ".ops.mhc.block_attention_residuals.block_attention_residuals")
        return module.block_attention_residuals, wrapper.__file__
    module = importlib.import_module("cann_ops_transformer.ops.attention_residuals")
    return module.block_attention_residuals, module.__file__


def invoke(function, tensors, case, backend, torch):
    """Present the same non-contiguous views on both ends and check the result.

    ``torch`` is the framework module of whichever end is running; ``backend``
    names that end and must be one the shared runner dispatches to.
    """
    if backend not in ("torch_npu", "msadapter"):
        raise ValueError(f"Unknown paired backend: {backend}")
    values = dict(tensors)
    view = case["view"]
    # new_zeros inherits dtype and device in both frameworks, so the padded buffer
    # always lands where its source tensor lives.
    if view == "history_slice":
        padded = values["block_res"].new_zeros((case["tokens"], case["blocks"] + 2, case["hidden"]))
        padded[:, 1:-1, :] = values["block_res"]
        contiguous_stride = tuple(tensors["block_res"].stride())
        values["block_res"] = padded[:, 1:-1, :]
        if values["block_res"].stride() == contiguous_stride:
            raise AssertionError("history_slice must produce a non-contiguous block_res")
    elif view == "prefix_slice":
        padded = values["partial_block"].new_zeros((case["tokens"] * 2, case["hidden"]))
        padded[::2] = values["partial_block"]
        contiguous_stride = tuple(tensors["partial_block"].stride())
        values["partial_block"] = padded[::2]
        if values["partial_block"].stride() == contiguous_stride:
            raise AssertionError("prefix_slice must produce a non-contiguous partial_block")
    elif view == "weight_slice":
        padded = values["norm_weight"].new_zeros((case["hidden"] * 2,))
        padded[::2] = values["norm_weight"]
        contiguous_stride = tuple(tensors["norm_weight"].stride())
        values["norm_weight"] = padded[::2]
        if values["norm_weight"].stride() == contiguous_stride:
            raise AssertionError("weight_slice must produce a non-contiguous norm_weight")
    result = function(values["partial_block"], values["block_res"], values["proj_weight"],
                      values["norm_weight"], valid_block_num=case["valid_block_num"],
                      norm_eps=case["norm_eps"])
    dtype_name = case["dtype"]
    expected_dtype = reference.torch_dtype(torch, dtype_name)
    if result.dtype != expected_dtype:
        raise TypeError("block_attention_residuals output dtype differs from partial_block")
    if tuple(result.shape) != (case["tokens"], case["hidden"]):
        raise ValueError("block_attention_residuals output shape differs from [T,H]")
    return result


def upstream_provenance(upstream_module):
    """Record the installed upstream distribution used by the reference end."""
    name = upstream_module or "cann_ops_transformer"
    module = importlib.import_module(name)
    return distribution_info(name, Path(module.__file__).resolve().parent)
