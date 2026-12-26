"""Bwd-prepare upstream ATK generation plus explicit MS-owned extra cases."""
import copy
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import sys
from pathlib import Path
import numpy as np

from common.artifacts import distribution_info, digest, save_inputs, write_json


PIN = Path(__file__).with_name("upstream.json")
SOURCE = Path(__file__).parent / "upstream" / "chunk_kda_bwd_prepare"

TENSORS = ("aqk", "v_new", "d_o", "h")
# Optional metadata slots sit after the tensors, before the attrs and controls.
OPTIONAL = ("cu_seqlens", "chunk_indices")
INPUTS = TENSORS + OPTIONAL
ATTRS = ("layout", "scale", "chunk_size", "state_v_first")
# The upstream ATK executor consumes these controls and turns them into canonical
# host metadata; they are not public parameters of the operator.
CONTROLS = ("is_varlen", "explicit_chunk_indices")
PUBLIC_ATTRS = ATTRS + ("cu_seqlens", "chunk_indices")


def load_pin():
    """Validate the vendored upstream assets before importing their code."""
    pin = json.loads(PIN.read_text(encoding="utf-8"))
    entry = pin["chunk_kda_bwd_prepare"]
    for relative, expected in entry["files"].items():
        if digest(SOURCE / relative) != expected:
            raise ValueError(f"Upstream asset differs from upstream.json: {relative}")
    return pin, entry


def _executor_module(entry):
    spec = importlib.util.spec_from_file_location("bwd_prepare_upstream_executor", SOURCE / entry["executor"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_environment():
    """Pin the generation environment and reject adapter contamination."""
    import atk
    import torch

    pin, _ = load_pin()
    if any(name in sys.modules for name in ("mindspore", "msadapter", "torch_npu")):
        raise RuntimeError("Reference process imported an adapter or NPU backend")
    versions = {name: importlib.metadata.version(name) for name in pin["cpu_versions"]}
    if versions != pin["cpu_versions"]:
        raise ValueError(f"Reference environment differs: {versions}")
    root = Path(atk.__file__).parent
    for relative, expected in pin["atk_files"].items():
        if digest(root / relative) != expected:
            raise ValueError(f"ATK source differs: {root / relative}")
    if torch.Tensor.__module__ != "torch":
        raise RuntimeError("Reference requires the pinned real PyTorch")
    return {"versions": versions, "torch": torch.__file__, "atk": atk.__file__, "python": sys.executable}


def _bf16(values):
    """Round FP32 to BF16 by value so both NPU ends start from identical bits."""
    bits = np.array(values, np.float32, copy=True).view(np.uint32)
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(np.float32)


def _canonical(tokens):
    cu = [0, 0, tokens // 2, tokens]
    indices = [entry for seq, (begin, end) in enumerate(zip(cu, cu[1:]))
               for chunk in range((end - begin + 63) // 64) for entry in (seq, chunk)]
    return cu, indices


def _head_major(layout, aqk_shape):
    """Output axes are head-major regardless of the input token order."""
    if layout == "BNSD":
        return [aqk_shape[0], aqk_shape[1], aqk_shape[2]]
    if layout == "BSND":
        return [aqk_shape[0], aqk_shape[2], aqk_shape[1]]
    if layout == "NTD":
        return [aqk_shape[0], aqk_shape[1]]
    return [aqk_shape[1], aqk_shape[0]]


def extra_specs():
    """MS-owned coverage: four layouts, chunk tails, varlen and both state orientations."""
    specs = []
    for layout in ("BNSD", "BSND", "NTD", "TND"):
        for tokens in (1, 63, 64, 65):
            for state_v_first in (False, True):
                specs.append((layout, tokens, state_v_first, False))
    for layout in ("NTD", "TND"):
        specs.append((layout, 129, False, True))
    return specs


def make_extra(index, spec):
    """Build one case with explicit contiguous BF16 inputs and a finite scale."""
    layout, tokens, state_v_first, varlen = spec
    rng = np.random.default_rng(20261201 + index)
    rank3 = layout in ("NTD", "TND")
    heads = 3
    batch = 1 if (rank3 or varlen) else 2
    cu, indices = _canonical(tokens) if varlen else (None, None)
    chunks = (sum((end - begin + 63) // 64 for begin, end in zip(cu, cu[1:])) if varlen
              else (tokens + 63) // 64)
    prefix = ([heads, tokens] if rank3 else [batch, heads, tokens])
    aqk = _bf16(rng.standard_normal(prefix + [64]) * 0.5)
    values = _bf16(rng.standard_normal(prefix + [128]) * 0.5)
    state_shape = [chunks, heads, 128, 128] if rank3 else [batch, chunks, heads, 128, 128]
    state = _bf16(rng.standard_normal(state_shape) * 0.1)
    if layout == "BSND":
        aqk, values = (np.ascontiguousarray(x.transpose(0, 2, 1, 3)) for x in (aqk, values))
    elif layout == "TND":
        aqk, values = (np.ascontiguousarray(x.transpose(1, 0, 2)) for x in (aqk, values))
    attrs = {"layout": layout, "scale": 0.125, "chunk_size": 64,
             "state_v_first": state_v_first, "cu_seqlens": cu, "chunk_indices": indices}
    return {"aqk": aqk, "v_new": values, "d_o": values.copy(), "h": state}, attrs


def _json_attr(value):
    """Attrs must be JSON-native: the upstream ATK args carry NumPy scalars."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.reshape(-1).tolist()
    if isinstance(value, (list, tuple)):
        return [_json_attr(item) for item in value]
    raise TypeError(f"unsupported attr type {type(value).__name__}")


def prepare(output):
    """Keep the fixed upstream ATK set and add explicit MS-owned extra cases."""
    import torch
    from atk.case_generator.utils.plugins_register import init_registry
    from atk.tasks.dataset.base_dataset import OpsDataset

    pin, entry = load_pin()
    write_json(output / "prepare-runtime.json", check_environment())
    write_json(output / "upstream.json", pin)
    # The archive uses the custom "tensor" parameter type; ATK only resolves it
    # after its own generator/data-type modules are imported.
    init_registry()
    executor = _executor_module(entry)
    cases = json.loads((SOURCE / entry["cases"]).read_text(encoding="utf-8"))
    manifest = []
    order = INPUTS + ATTRS + CONTROLS
    for case in cases:
        data = next(OpsDataset([copy.deepcopy(case)], case["id"]))
        if len(data.args) != len(order):
            raise ValueError(f"Unexpected generated arguments for {case['id']}: {len(data.args)}")
        kwargs = dict(zip(order, data.args))
        # Reuse the upstream executor's module-level preprocessing instead of
        # instantiating its BaseApi subclass (which requires an ATK task_result).
        # This reproduces FunctionApi.init_by_input_data exactly, including its
        # token-axis rule for each public layout.
        shape = kwargs["aqk"].shape
        if kwargs["layout"] in ("BSND", "NTD"):
            tokens = shape[1]
        elif kwargs["layout"] == "BNSD":
            tokens = shape[-2]
        else:
            tokens = shape[0]
        executor.prepare_metadata(kwargs, tokens)
        tensors = {name: kwargs[name] for name in TENSORS}
        attrs = {name: _json_attr(kwargs.get(name)) for name in PUBLIC_ATTRS}
        case_dir = output / str(case["id"])
        case_dir.mkdir()
        payload = save_inputs(case_dir, tensors)
        write_json(case_dir / "attrs.json", attrs)
        manifest.append({"id": str(case["id"]), "group": "atk", "attrs": attrs, "payload": payload,
                         "atk_case": case})
    for index, spec in enumerate(extra_specs()):
        arrays, attrs = make_extra(index, spec)
        # All four inputs are BF16 at the ACLNN boundary. _bf16 only rounds the
        # values; the array keeps float32 dtype, so the payload must be cast to
        # real bfloat16 or the operator rejects it with EZ0019 dtype error.
        tensors = {name: torch.from_numpy(np.ascontiguousarray(value)).to(torch.bfloat16)
                   for name, value in arrays.items()}
        case_id = "extra-" + str(index)
        case_dir = output / case_id
        case_dir.mkdir()
        payload = save_inputs(case_dir, tensors)
        write_json(case_dir / "attrs.json", attrs)
        atk_case = {"id": index, "name": "chunk_kda_bwd_prepare",
                    "standard": {"acc": "mixed_tolerance_bm"}}
        manifest.append({"id": case_id, "group": "extra", "attrs": attrs, "payload": payload,
                         "atk_case": atk_case})
    if os.environ.get("MSA_THIRDPARTY_TEST_CHIP") == "A5":
        for case in manifest:
            attrs = case["attrs"]
            supported = ((attrs["layout"] == "BNSD" and not attrs["cu_seqlens"])
                         or (attrs["layout"] == "NTD" and attrs["cu_seqlens"]))
            if not supported:
                case["expect_error"] = {"type": "RuntimeError", "match": "fixed BNSD and variable NTD only"}
    write_json(output / "paired-cases.json", manifest)


def api(backend, upstream_module):
    """Bind the public API from the package this worker actually imported."""
    package = upstream_module if backend == "torch_npu" and upstream_module else "fla_npu"
    module = importlib.import_module(package + ".ops.ascendc")
    function = module.chunk_kda_bwd_prepare
    return function, inspect.getfile(function)


def invoke(function, tensors, case, backend, torch):
    """Call the unmodified public signature and check the three-output contract."""
    if backend not in ("torch_npu", "msadapter"):
        raise ValueError("Unknown bwd-prepare test backend")
    kwargs = dict(tensors)
    kwargs.update(case["attrs"])
    result = function(**kwargs)
    if not isinstance(result, (tuple, list)) or len(result) != 3:
        raise TypeError("bwd prepare must return three gradients")
    aqk_shape = list(tensors["aqk"].shape)
    layout = case["attrs"]["layout"]
    prefix = _head_major(layout, aqk_shape)
    expected = [tuple(prefix + [64]), tuple(prefix + [128]), tuple(prefix + [128])]
    actual = [tuple(value.shape) for value in result]
    if actual != expected:
        raise ValueError(f"gradient shapes {actual} differ from {expected}")
    if tuple(value.dtype for value in result) != (torch.float32, torch.bfloat16, torch.float32):
        raise TypeError(f"gradient dtypes differ: {[str(v.dtype) for v in result]}")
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
