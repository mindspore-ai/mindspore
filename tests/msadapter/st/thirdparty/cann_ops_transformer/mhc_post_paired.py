"""MhcPost case space, deterministic inputs and public call binding.

The frozen upstream commit has no ATK JSON and no Python accuracy suite for
this operator (tests/test_config.yaml declares test.examples=true and
test.ut=false). The numeric standard is the paired real torch_npu
``cann_ops_transformer`` entry versus MSAdapter on the same saved inputs, using
the verbatim upstream ``tests/assets/golden.py`` formula.

Tolerance disclosure: the vendored golden declares
``standard=cross_check, level=L1`` for float16/bfloat16, but the installed ATK
26.9.8 accuracy registry does not register a ``cross_check`` comparator (only
``equal`` / ``default`` / ``single_bm`` / ``mixed_tolerance_bm`` /
``mixed_tolerance_bm_v2``). The paired gate therefore uses the registered
``mixed_tolerance_bm`` ULP/ratio comparator on the real torch_npu output; the
upstream ``cross_check``/L1 declaration is preserved verbatim in the vendored
golden and in ``upstream.json`` rather than invented away. The CPU reference
kept here is diagnostic only and never the acceptance gate.
"""
import hashlib
import importlib
import importlib.util
import importlib.metadata
import inspect
import os
from pathlib import Path

import numpy as np

from common.artifacts import digest, distribution_info, read_json, save_inputs, write_json

PIN = Path(__file__).with_name("upstream_mhc_post.json")
GOLDEN = Path(__file__).with_name("upstream") / "mhc_post" / "golden.py"
TENSORS = ("x", "h_res", "h_out", "h_post")

# Every case is derived from the frozen README/torchapi contract: ND only, n=4
# and a 128-aligned D on A2/A3, TND [T,n,D] and BSND [B,S,n,D]. The rows cover
# the frozen ACLNN example shape (BSND B1/S1024/n4/D5120), both supported dtypes,
# both layouts, the smallest legal D, and the task brief's 4096-row
# configuration. Big tensors are only instantiated for the network-scale rows;
# the rest stay small so a paired run stays affordable.
# (name, group, dtype, layout, first, second, dim, continuation)
CASES = (
    ("atk-bsnd-fp16-b1-s512-d5120", "atk", "float16", "BSND", 512, 1, 5120, "tensor"),
    ("atk-tnd-fp16-t1024-d2560", "atk", "float16", "TND", 1024, 1, 2560, "tensor"),
    ("atk-tnd-bf16-t2048-d128", "atk", "bfloat16", "TND", 2048, 1, 128, "tensor"),
    ("atk-tnd-bf16-t4096-d4096", "atk", "bfloat16", "TND", 4096, 1, 4096, "tensor"),
    ("atk-bsnd-bf16-b1-s2048-d128", "atk", "bfloat16", "BSND", 2048, 1, 128, "tensor"),
    ("atk-bsnd-fp16-b2-s512-d2560", "atk", "float16", "BSND", 512, 2, 2560, "tensor"),
    ("atk-bsnd-bf16-b1-s512-d2560", "atk", "bfloat16", "BSND", 512, 1, 2560, "tensor"),
    ("atk-tnd-fp16-t512-d128", "atk", "float16", "TND", 512, 1, 128, "tensor"),
    ("extra-tnd-bf16-strided", "extra", "bfloat16", "TND", 256, 1, 256, "strided"),
    ("extra-bsnd-fp16-strided", "extra", "float16", "BSND", 256, 1, 256, "strided"),
)

N_VALUE = 4
DEFAULT_N = N_VALUE


def _shapes(layout, first, second, dim):
    """Build the output shape and the three auxiliary input shapes from x."""
    if layout == "TND":
        x = (first, DEFAULT_N, dim)
        return {"x": x, "h_res": (first, DEFAULT_N, DEFAULT_N),
                "h_out": (first, dim), "h_post": (first, DEFAULT_N)}
    x = (second, first, DEFAULT_N, dim)
    return {"x": x, "h_res": (second, first, DEFAULT_N, DEFAULT_N),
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
    spec = importlib.util.spec_from_file_location("mhc_post_upstream_golden", GOLDEN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MhcPostTestSpec


def _values(torch, dtype, shapes):
    """Deterministic inputs whose magnitudes stay in range for fp16 and bf16."""
    seed = 20261201 + sum(shapes["x"]) * 7 + {"float16": 3, "bfloat16": 11}[dtype]
    gen = torch.Generator().manual_seed(seed)
    target = getattr(torch, dtype)
    return {"x": torch.randn(shapes["x"], generator=gen, dtype=torch.float32).to(target),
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
    """Upstream golden formula on CPU (diagnostic only, never the acceptance gate)."""
    spec = _upstream_golden()
    arrays = {key: value.float().numpy() for key, value in values.items()}
    return spec.golden(arrays["x"], arrays["h_res"], arrays["h_out"], arrays["h_post"])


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
    for dtype in ("float16", "bfloat16"):
        for layout in ("TND", "BSND"):
            for variant in ("missing_hres", "n6", "d130"):
                n, dim = (6 if variant == "n6" else 4), (130 if variant == "d130" else 128)
                leading = (8,) if layout == "TND" else (2, 4)
                shapes = {"x": leading + (n, dim), "h_res": leading + (n, n),
                          "h_out": leading + (dim,), "h_post": leading + (n,)}
                values = _values(torch, dtype, shapes)
                if variant == "missing_hres":
                    values.pop("h_res")
                name = f"chip-{layout}-{dtype}-{variant}"
                directory = output / name
                directory.mkdir()
                case = {"id": name, "group": "chip_contract", "dtype": dtype, "layout": layout,
                        "continuation": "tensor", "omitted_hres": variant == "missing_hres",
                        "payload": save_inputs(directory, values),
                        "atk_case": {"id": len(manifest), "name": "mhc_post",
                                     "standard": {"acc": "mixed_tolerance_bm"}}}
                if os.environ.get("MSA_THIRDPARTY_TEST_CHIP") == "A2":
                    messages = {"missing_hres": "hRes must not be nullptr|Optional h_res.*only supported on Ascend950",
                                "n6": "It should be 4", "d130": "divisible by 128"}
                    case["expect_error"] = {"type": "RuntimeError", "match": messages[variant]}
                manifest.append(case)
    write_json(output / "paired-cases.json", manifest)


def api(backend, upstream_module):
    """Bind the public entry visible to this worker and prove where it came from."""
    if backend == "torch_npu":
        package = upstream_module or "cann_ops_transformer"
        module = importlib.import_module(package + ".ops.mhc.mhc_post")
        function = module.mhc_post
        return function, inspect.getfile(function)
    module = importlib.import_module("cann_ops_transformer.ops.mhc.mhc_post.mhc_post")
    return module.mhc_post, module.__file__


def invoke(function, tensors, case, backend, torch):
    """Call the unmodified upstream signature and check the single-output contract."""
    if backend not in ("torch_npu", "msadapter"):
        raise ValueError("Unknown MhcPost test backend")
    values = dict(tensors)
    if case["continuation"] == "strided":
        for key in ("x", "h_out"):
            values[key] = _strided_view(torch, backend, values[key])
    result = function(values["x"], values.get("h_res"), values["h_out"], values["h_post"])
    expected_shape = tuple(values["x"].shape)
    if tuple(result.shape) != expected_shape:
        raise ValueError(f"output shape {tuple(result.shape)} differs from {expected_shape}")
    if result.dtype != values["x"].dtype:
        raise TypeError(f"output dtype {result.dtype} differs from x dtype {values['x'].dtype}")
    return result


def upstream_provenance(upstream_module):
    """Record the installed upstream distribution and its real runtime sources."""
    name = upstream_module or "cann_ops_transformer"
    module = importlib.import_module(name)
    return distribution_info(name, Path(module.__file__).resolve().parent)
