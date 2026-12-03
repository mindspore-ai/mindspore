"""MhcPostBackward case space, deterministic inputs and public call binding.

The frozen upstream commit has no ATK JSON and no Python accuracy suite for
this operator (tests/test_config.yaml declares test.examples=true and
test.ut=false), so the numeric standard is the paired real torch_npu
``cann_ops_transformer`` entry versus MSAdapter on the same saved inputs, using
the verbatim upstream ``tests/assets/golden.py`` formulas and its declared
``cross_check``/L1 tolerance. The CPU reference kept here is diagnostic only.
"""
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
from pathlib import Path

import numpy as np

from common.artifacts import digest, distribution_info, read_json, save_inputs, write_json

PIN = Path(__file__).with_name("upstream_mhc_post_backward.json")
GOLDEN = Path(__file__).with_name("upstream") / "mhc_post_backward" / "golden.py"
TENSORS = ("grad_output", "x", "h_res", "h_out", "h_post")

# Every case is derived from the frozen README/aclnn contract: ND only, n=4 and
# a 128-aligned D on A2/A3, TND [T,n,D] and BSND [B,S,n,D]. The rows cover the
# upstream-declared network values (BSND 1x1024 x n4 x D5120 from the ACLNN
# example, TND/T=1024 x n4 x D2560 from the tiling suite), the task brief's
# 4096-row configuration, both supported dtypes, both layouts, and the smallest
# legal D. Big tensors are only instantiated once per (layout, dtype) pair that
# needs the network scale; the rest stay small so a paired run stays affordable.
# (name, group, dtype, layout, first, second, dim, continuation)
CASES = (
    ("atk-bsnd-fp16-b1-s512-d5120", "atk", "float16", "BSND", 512, 1, 5120, "tensor"),
    ("atk-tnd-fp16-t1024-d2560", "atk", "float16", "TND", 1024, 1, 2560, "tensor"),
    ("atk-tnd-bf16-t2048-d128", "atk", "bfloat16", "TND", 2048, 1, 128, "tensor"),
    ("atk-tnd-bf16-t4096-d128", "atk", "bfloat16", "TND", 4096, 1, 128, "tensor"),
    ("atk-bsnd-bf16-b1-s2048-d128", "atk", "bfloat16", "BSND", 2048, 1, 128, "tensor"),
    ("atk-bsnd-fp16-b2-s512-d2560", "atk", "float16", "BSND", 512, 2, 2560, "tensor"),
    ("atk-bsnd-bf16-b1-s512-d2560", "atk", "bfloat16", "BSND", 512, 1, 2560, "tensor"),
    ("atk-tnd-fp16-t512-d128", "atk", "float16", "TND", 512, 1, 128, "tensor"),
    ("extra-bsnd-bf16-strided", "extra", "bfloat16", "BSND", 256, 1, 256, "strided"),
    ("extra-tnd-fp16-strided", "extra", "float16", "TND", 256, 1, 256, "strided"),
)

N_VALUE = 4
DEFAULT_N = N_VALUE


def _shapes(layout, first, second, dim):
    """Build the four non-x tensors' shapes from the x shape."""
    if layout == "TND":
        x = (first, DEFAULT_N, dim)
        return {"x": x, "grad_output": x, "h_res": (first, DEFAULT_N, DEFAULT_N),
                "h_out": (first, dim), "h_post": (first, DEFAULT_N)}
    x = (second, first, DEFAULT_N, dim)
    return {"x": x, "grad_output": x, "h_res": (second, first, DEFAULT_N, DEFAULT_N),
            "h_out": (second, first, dim), "h_post": (second, first, DEFAULT_N)}


def check_environment():
    """Pin the CPU generation/comparison code and reject adapter contamination."""
    import atk
    import sys
    import torch

    if any(name in sys.modules for name in ("mindspore", "msadapter", "torch_npu")):
        raise RuntimeError("Reference process imported an adapter or NPU backend")
    pin = read_json(PIN)
    versions = {name: importlib.metadata.version(name) for name in pin["cpu_versions"]}
    if versions != pin["cpu_versions"]:
        raise ValueError(f"CPU generation environment differs: {versions}; expected {pin['cpu_versions']}")
    root = Path(atk.__file__).parent
    for relative, expected in pin["atk_files"].items():
        if digest(root / relative) != expected:
            raise ValueError(f"Pinned ATK source differs: {relative}")
    if digest(GOLDEN) != pin["files"]["golden.py"]:
        raise ValueError("Vendored upstream golden.py differs from the pinned hash")
    if torch.Tensor.__module__ != "torch" or torch.version.cuda is not None:
        raise RuntimeError("Reference requires real CPU PyTorch")
    return {"versions": versions, "torch": torch.__file__, "atk": atk.__file__,
            "python": sys.executable, "isolated": bool(sys.flags.isolated)}


def _upstream_golden():
    """Load the verbatim upstream golden module from the vendored copy."""
    spec = importlib.util.spec_from_file_location("mhc_post_backward_upstream_golden", GOLDEN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MhcPostBackwardTestSpec


def _values(torch, dtype, shapes):
    """Deterministic inputs whose magnitudes stay in range for fp16 and bf16."""
    seed = 20261201 + sum(shapes["x"]) * 7 + {"float16": 3, "bfloat16": 11}[dtype]
    gen = torch.Generator().manual_seed(seed)
    target = getattr(torch, dtype)
    return {"grad_output": torch.randn(shapes["grad_output"], generator=gen, dtype=torch.float32).to(target),
            "x": torch.randn(shapes["x"], generator=gen, dtype=torch.float32).to(target),
            "h_res": torch.randn(shapes["h_res"], generator=gen, dtype=torch.float32),
            "h_out": torch.randn(shapes["h_out"], generator=gen, dtype=torch.float32).to(target),
            "h_post": torch.randn(shapes["h_post"], generator=gen, dtype=torch.float32)}


def _strided_view(torch, backend, tensor):
    """Recreate the same non-contiguous logical view in either framework."""
    last = tensor.shape[-1]
    padded = torch.zeros(tuple(tensor.shape[:-1]) + (last * 2,), dtype=tensor.dtype,
                         **({"device": tensor.device} if backend == "torch_npu" else {}))
    padded[..., ::2] = tensor
    view = padded[..., ::2]
    assert not view.is_contiguous() and view.storage_offset() == 0
    return view


def cpu_diagnostic(values):
    """Upstream golden formulas on CPU (diagnostic only, never the acceptance gate).

    NumPy has no native bfloat16 scalar type, so every payload is widened
    losslessly to float32 before it reaches the upstream golden; the golden
    itself also computes in float32 and casts its result back.
    """
    spec = _upstream_golden()
    arrays = {key: value.float().numpy() for key, value in values.items()}
    return spec.golden(arrays["grad_output"], arrays["x"], arrays["h_res"], arrays["h_out"], arrays["h_post"])


def prepare(output):
    """Generate the fixed case space once and save the exact inputs for both workers."""
    import torch

    write_json(output / "prepare-runtime.json", check_environment())
    write_json(output / "upstream.json", read_json(PIN))
    manifest = []
    for index, (name, group, dtype, layout, first, second, dim, continuation) in enumerate(CASES):
        directory = output / name
        directory.mkdir()
        shapes = _shapes(layout, first, second, dim)
        values = _values(torch, dtype, shapes)
        payload = save_inputs(directory, {key: values[key] for key in TENSORS})
        golden = cpu_diagnostic(values)
        np.savez(directory / "cpu-golden.npz",
                 **{f"golden_{position}": np.asarray(value) for position, value in enumerate(golden)})
        manifest.append({"id": name, "group": group, "dtype": dtype, "layout": layout,
                         "shape": {key: list(value) for key, value in shapes.items()},
                         "continuation": continuation, "payload": payload,
                         "cpu_golden": "cpu-golden.npz",
                         "cpu_golden_sha256": hashlib.sha256((directory / "cpu-golden.npz").read_bytes()).hexdigest(),
                         "atk_case": {"id": index, "name": name, "standard": {"acc": "mixed_tolerance_bm"}}})
    write_json(output / "paired-cases.json", manifest)


def api(backend, upstream_module):
    """Bind the public entry visible to this worker and prove where it came from."""
    if backend == "torch_npu":
        package = upstream_module or "cann_ops_transformer"
        module = importlib.import_module(package + ".ops.mhc.mhc_post_backward")
        function = module.mhc_post_backward
        return function, inspect.getfile(function)
    module = importlib.import_module("cann_ops_transformer.ops.mhc.mhc_post_backward.mhc_post_backward")
    return module.mhc_post_backward, module.__file__


def invoke(function, tensors, case, backend, torch):
    """Call the unmodified upstream signature and check the four-output contract."""
    if backend not in ("torch_npu", "msadapter"):
        raise ValueError("Unknown MhcPostBackward test backend")
    values = dict(tensors)
    if case["continuation"] == "strided":
        for key in ("grad_output", "x"):
            values[key] = _strided_view(torch, backend, values[key])
    result = function(values["grad_output"], values["x"], values["h_res"], values["h_out"], values["h_post"])
    if not isinstance(result, (tuple, list)) or len(result) != 4:
        raise TypeError("mhc_post_backward must return four tensors")
    rank = len(tuple(values["x"].shape))
    expected = [tuple(values["x"].shape), tuple(values["x"].shape[:-1]) + (values["x"].shape[-2],),
                tuple(values["h_out"].shape), tuple(values["h_post"].shape)]
    expected_dtypes = [values["x"].dtype, torch.float32, values["h_out"].dtype, torch.float32]
    for index, (value, shape, dtype) in enumerate(zip(result, expected, expected_dtypes)):
        if tuple(value.shape) != shape:
            raise ValueError(f"output {index} shape {tuple(value.shape)} differs from {shape}")
        if value.dtype != dtype:
            raise TypeError(f"output {index} dtype {value.dtype} differs from {dtype}")
    del rank
    return list(result)


def upstream_provenance(upstream_module):
    """Record the installed upstream distribution and its real runtime sources."""
    name = upstream_module or "cann_ops_transformer"
    module = importlib.import_module(name)
    return distribution_info(name, Path(module.__file__).resolve().parent)
