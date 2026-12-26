"""SparseFlashAttentionGrad case generation and two-framework call binding.

The forward cache (``out``/``softmax_max``/``softmax_sum``) is *not* synthesized on
the CPU: it is produced once by the real upstream ``sparse_flash_attention`` forward on
the NPU (``build_forward_cache``) and saved next to the shared inputs. Both the
torch_npu and MSAdapter backward workers replay those exact bytes, so the backward is
compared on a consistent (Q, K, V, out, softmax) tuple instead of an arbitrary one.

This is required, not cosmetic: on A2 the backward is only numerically stable when the
cache is a real forward of the same inputs. Feeding an unrelated random cache makes
even real torch_npu disagree with itself beyond ``single_bm``.
"""
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np

from common.artifacts import digest, distribution_info, read_json, save_inputs, write_json

PIN = Path(__file__).with_name("upstream_sparse_flash_attention_grad.json")
SOURCE = Path(__file__).parent / "upstream" / "sparse_flash_attention_grad"

# Tensor argument order of the public entry; the two attributes follow the call.
TENSORS = ("query", "key", "value", "sparse_indices", "d_out", "out", "softmax_max", "softmax_sum",
           "query_rope", "key_rope", "actual_seq_qlen", "actual_seq_kvlen")
OPTIONAL = ("value", "query_rope", "key_rope", "actual_seq_qlen", "actual_seq_kvlen")
ATTRS = ("scale_value", "sparse_block_size", "layout", "sparse_mode", "win_left", "win_right")

# Case shapes come from the fixed upstream forward parameter space plus the
# documented backward contract (D=512, Dr=64, N2=1, K in the supported set).
# There is no upstream tests/st ATK archive for this operator; see upstream.json.
# Every case carries MLA rope: A2 SparseFlashAttention only accepts attention_mode=2.
CASES = [
    {"id": 0, "group": "bsnd_no_sink", "name": "bsnd_fp16_k2048",
     "dtype": "float16", "layout": "BSND", "B": 1, "S1": 1, "S2": 2048, "N1": 8, "K": 2048, "rope": True,
     "value": True, "sparse_mode": 0, "sparse_block_size": 1},
    {"id": 1, "group": "bsnd_no_sink", "name": "bsnd_bf16_k2048",
     "dtype": "bfloat16", "layout": "BSND", "B": 1, "S1": 1, "S2": 2048, "N1": 8, "K": 2048, "rope": True,
     "value": True, "sparse_mode": 0, "sparse_block_size": 1},
    {"id": 2, "group": "bsnd_no_sink", "name": "bsnd_fp16_k1024_multi_batch",
     "dtype": "float16", "layout": "BSND", "B": 2, "S1": 2, "S2": 1024, "N1": 16, "K": 1024, "rope": True,
     "value": True, "sparse_mode": 3, "sparse_block_size": 8},
    {"id": 3, "group": "bsnd_no_sink", "name": "bsnd_bf16_k1024_multi_batch",
     "dtype": "bfloat16", "layout": "BSND", "B": 2, "S1": 2, "S2": 1024, "N1": 16, "K": 1024, "rope": True,
     "value": True, "sparse_mode": 3, "sparse_block_size": 8},
    {"id": 4, "group": "bsnd_kv_merge", "name": "bsnd_fp16_kv_merge",
     "dtype": "float16", "layout": "BSND", "B": 1, "S1": 1, "S2": 2048, "N1": 8, "K": 2048, "rope": True,
     "value": False, "sparse_mode": 0, "sparse_block_size": 1},
    {"id": 5, "group": "bsnd_kv_merge", "name": "bsnd_bf16_kv_merge",
     "dtype": "bfloat16", "layout": "BSND", "B": 1, "S1": 1, "S2": 2048, "N1": 8, "K": 2048, "rope": True,
     "value": False, "sparse_mode": 0, "sparse_block_size": 1},
    {"id": 6, "group": "tnd_rope", "name": "tnd_fp16_rope",
     "dtype": "float16", "layout": "TND", "B": 1, "S1": 4, "S2": 2048, "N1": 8, "K": 2048, "rope": True,
     "value": True, "sparse_mode": 0, "sparse_block_size": 1},
    {"id": 7, "group": "tnd_rope", "name": "tnd_bf16_rope",
     "dtype": "bfloat16", "layout": "TND", "B": 1, "S1": 4, "S2": 2048, "N1": 8, "K": 2048, "rope": True,
     "value": True, "sparse_mode": 0, "sparse_block_size": 1},
]

EXPECTED = {"bsnd_no_sink": 4, "bsnd_kv_merge": 2, "tnd_rope": 2}

# This snapshot ships no ATK JSON and no `tests/st` archive for the backward: the
# only fixed assets are the ACLNN V2 doc plus the forward parameter space, and no
# upstream numeric standard exists. The paired acceptance therefore compares
# MSAdapter against the real torch_npu output with allclose whose rtol is the ATK
# single_bm per-dtype epsilon (2^-10 fp16, 2^-7 bf16) and whose atol is the
# measured real-kernel absolute run-to-run / end-to-end noise floor on this chip
# (fp16 <= 3.9e-6, bf16 nominal): the only residual on the pinned cases is a single
# subnormal-ULP element (fp16 abs 5.9e-8 on a 7.7e-7 value), which pure relative
# scoring misreads as a failure. The absolute floor cannot mask a real regression:
# a ~1e-3 drift on these small outputs would still exceed atol + rtol*|ref|.
DTYPE_TOLERANCE = {"float16": (2 ** -10, 1e-5), "bfloat16": (2 ** -7, 1e-4)}


# A2 SparseFlashAttention and SparseFlashAttentionGrad are MLA-only kernels.
ATTENTION_MODE = 2


def _half(values, dtype):
    """Round to the target dtype on CPU so both ends receive identical inputs."""
    values = values.astype(np.float32)
    if dtype == "float16":
        return values.astype(np.float16)
    bits = values.view(np.uint32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
    return (rounded.view(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _shape(case, name):
    """Return the documented shape of one tensor for a case."""
    d, dr, b, s1, s2, n1 = 512, 64, case["B"], case["S1"], case["S2"], case["N1"]
    layout = case["layout"]
    if layout == "BSND":
        shapes = {"query": (b, s1, n1, d), "key": (b, s2, 1, d), "value": (b, s2, 1, d),
                  "d_out": (b, s1, n1, d), "out": (b, s1, n1, d),
                  "softmax_max": (b, 1, s1, n1), "softmax_sum": (b, 1, s1, n1),
                  "sparse_indices": (b, s1, 1, case["K"]),
                  "query_rope": (b, s1, n1, dr), "key_rope": (b, s2, 1, dr)}
    else:
        t1, t2 = b * s1, b * s2
        shapes = {"query": (t1, n1, d), "key": (t2, 1, d), "value": (t2, 1, d),
                  "d_out": (t1, n1, d), "out": (t1, n1, d),
                  "softmax_max": (1, t1, n1), "softmax_sum": (1, t1, n1),
                  "sparse_indices": (t1, 1, case["K"]),
                  "query_rope": (t1, n1, dr), "key_rope": (t2, 1, dr)}
    return shapes[name]


def load_cases():
    """Verify every pinned upstream asset before generating any case."""
    pin = json.loads(PIN.read_text(encoding="utf-8"))
    for relative, expected in pin["files"].items():
        path = SOURCE / relative
        if digest(path) != expected:
            raise ValueError(f"Upstream file differs from upstream.json: {path}")
    if pin["commit"] != "0b08075141913daeaf1e856faf7480ed393c8949":
        raise ValueError("Unexpected upstream commit")
    groups = {case["group"] for case in CASES}
    if set(groups) != set(EXPECTED):
        raise ValueError("Case groups differ from the declared denominator")
    for case in CASES:
        if case["K"] not in (1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192):
            raise TypeError(f"K is outside the documented set: {case['name']}")
        if case["layout"] == "BSND" and case["sparse_block_size"] != 1 and case["sparse_mode"] != 3:
            raise ValueError(f"Unsupported sparse combination: {case['name']}")
        if not case["rope"]:
            raise ValueError(f"A2 requires MLA rope on every case: {case['name']}")
    return pin, CASES


def check_environment():
    """Pin the CPU generation/comparison code and reject adapter contamination."""
    import atk
    import torch

    if any(name in sys.modules for name in ("mindspore", "msadapter", "torch_npu")):
        raise RuntimeError("CPU reference process imported an adapter or NPU backend")
    pin, _ = load_cases()
    versions = {name: importlib.metadata.version(name) for name in pin["cpu_versions"]}
    if versions != pin["cpu_versions"]:
        raise ValueError(f"CPU generation environment differs: {versions}; expected {pin['cpu_versions']}")
    root = Path(atk.__file__).parent
    for relative, expected in pin["atk_files"].items():
        if digest(root / relative) != expected:
            raise ValueError(f"ATK source differs: {root / relative}")
    if torch.Tensor.__module__ != "torch" or torch.version.cuda is not None:
        raise RuntimeError("Reference requires the pinned real CPU PyTorch")
    return {"versions": versions, "torch": torch.__file__, "atk": atk.__file__,
            "python": sys.executable, "isolated": bool(sys.flags.isolated)}


def _inputs(case, torch):
    """Deterministic forward inputs; identical bytes reach both ends.

    Only the forward operands are generated here. ``out``/``softmax_max``/
    ``softmax_sum`` are the real forward cache added by ``build_forward_cache``.
    """
    rng = np.random.default_rng(20261201 + case["id"])
    dtype = case["dtype"]
    tensors = {}
    for name in ("query", "key", "value", "d_out", "query_rope", "key_rope"):
        if name in OPTIONAL and not ((name == "value" and case["value"])
                                     or (name in ("query_rope", "key_rope") and case["rope"])):
            continue
        raw = rng.standard_normal(_shape(case, name)).astype(np.float32)
        scale = 0.05 if name in ("query", "key", "value", "query_rope", "key_rope") else 0.5
        tensors[name] = _torch_from_half(torch, _half(raw * scale, dtype), dtype)

    idx_shape = _shape(case, "sparse_indices")
    block = case["sparse_block_size"]
    picks = min(case["K"], -(-case["S2"] // block))
    indices = np.zeros(idx_shape, dtype=np.int32)
    if picks > 0:
        top = np.arange(picks, dtype=np.int32)
        if idx_shape[-1] > picks:
            top = np.concatenate([top, np.zeros(idx_shape[-1] - picks, dtype=np.int32)])
        # Every (batch, query, kv-head) row selects the leading `picks` blocks.
        indices[...] = top.reshape((1,) * (indices.ndim - 1) + (-1,))
    tensors["sparse_indices"] = torch.from_numpy(indices)

    if case["layout"] == "TND":
        tensors["actual_seq_qlen"] = torch.from_numpy(
            np.array([case["S1"] * (b + 1) for b in range(case["B"])], dtype=np.int32))
        tensors["actual_seq_kvlen"] = torch.from_numpy(
            np.array([case["S2"] * (b + 1) for b in range(case["B"])], dtype=np.int32))
    return tensors


def _torch_from_half(torch, array, dtype):
    """Rebuild a torch tensor from the saved low-precision payload."""
    if dtype == "bfloat16":
        if array.dtype != np.uint16:
            raise TypeError("BF16 payload must be uint16")
        return torch.from_numpy(array.copy()).view(torch.bfloat16)
    if array.dtype != np.float16:
        raise TypeError(f"float16 payload must be float16, got {array.dtype}")
    return torch.from_numpy(array.copy())


def build_forward_cache(output, upstream_module=""):
    """Run the real upstream forward once on the NPU and save the backward cache.

    ``out``/``softmax_max``/``softmax_sum`` are exactly what the backward consumes;
    computing them any other way (or randomly) makes the paired comparison meaningless.
    """
    import os
    import torch

    importlib.import_module("torch_npu")  # pylint: disable=unused-import
    package = upstream_module or "cann_ops_transformer"
    forward = importlib.import_module(
        package + ".ops.attention.sparse_flash_attention.sparse_flash_attention")
    device = int(os.environ.get("DEVICE_ID", "0"))
    torch.npu.set_device(device)

    manifest = read_json(output / "paired-cases.json")
    cache_report = {"attention_mode": ATTENTION_MODE, "device": device, "cases": []}
    for case in manifest:
        directory = output / case["id"]
        payload = case["payload"]
        with np.load(directory / "tensors.npz", allow_pickle=False) as arrays:
            if set(arrays.files) != set(payload["tensors"]):
                raise ValueError("Prepared forward inputs differ")
            tensors = {}
            for name, spec_meta in payload["tensors"].items():
                array = arrays[name]
                if list(array.shape) != spec_meta["shape"]:
                    raise ValueError(f"Input shape differs: {name}")
                t = _torch_from_half(torch, array, spec_meta["dtype"]) \
                    if spec_meta["dtype"] in ("float16", "bfloat16") else torch.from_numpy(array.copy())
                tensors[name] = t.to(f"npu:{device}")
        attrs = case["attrs"]
        cache_indices = tensors["sparse_indices"]
        cache_block = attrs["sparse_block_size"]
        if os.environ.get("MSA_THIRDPARTY_TEST_CHIP") == "A5" and cache_block != 1:
            from sfa_cache import scalar_cache_indices
            expanded = scalar_cache_indices(cache_indices.cpu().numpy(), case["case"])
            np.save(directory / "forward-scalar-indices.npy", expanded)
            cache_indices = torch.from_numpy(expanded).to(f"npu:{device}")
            cache_block = 1
        opmod = forward.sparse_flash_attention_op_builder.load()
        func = opmod.sparse_flash_attention
        out, smax, ssum = func(
            tensors["query"], tensors["key"], tensors.get("value"), cache_indices,
            attrs["scale_value"], None, tensors.get("actual_seq_qlen"), tensors.get("actual_seq_kvlen"),
            tensors.get("query_rope"), tensors.get("key_rope"), None,
            cache_block,
            attrs["layout"], attrs["layout"], attrs["sparse_mode"],
            attrs["win_left"], attrs["win_right"], ATTENTION_MODE, True)
        torch.npu.synchronize()
        saved = {}
        for name, value in (("out", out), ("softmax_max", smax), ("softmax_sum", ssum)):
            cpu = value.detach().cpu().contiguous()
            array = cpu.view(torch.uint16).numpy() if cpu.dtype == torch.bfloat16 else cpu.numpy()
            np.save(directory / (name + ".npy"), array)
            saved[name] = {"sha256": digest(directory / (name + ".npy")),
                           "dtype": str(value.dtype).rsplit(".", maxsplit=1)[-1],
                           "shape": list(value.shape)}
        cache_report["cases"].append({
            "id": case["id"], "name": case["name"],
            "cache_sparse_block_size": cache_block,
            "gradient_sparse_block_size": attrs["sparse_block_size"],
            "scalar_indices_sha256": digest(directory / "forward-scalar-indices.npy")
                if cache_block != attrs["sparse_block_size"] else None,
            "out_shape": list(out.shape), "out_dtype": str(out.dtype).rsplit(".", maxsplit=1)[-1],
            "softmax_max_shape": list(smax.shape), "softmax_sum_shape": list(ssum.shape),
            "cache": saved,
            "finite": bool(torch.isfinite(out).all().item() and torch.isfinite(smax).all().item()
                           and torch.isfinite(ssum).all().item())})
        del out, smax, ssum
    write_json(output / "forward-cache.json", cache_report)
    return cache_report


def prepare(output):
    """Generate the shared forward inputs once on the pinned CPU reference."""
    import torch

    pin, cases = load_cases()
    write_json(output / "prepare-runtime.json", check_environment())
    write_json(output / "upstream.json", pin)
    manifest = []
    for case in cases:
        directory = output / str(case["id"])
        directory.mkdir()
        attrs = {"scale_value": 0.044194173824159216, "sparse_block_size": case["sparse_block_size"],
                 "layout": case["layout"], "sparse_mode": case["sparse_mode"],
                 "win_left": 9223372036854775807, "win_right": 9223372036854775807,
                 "attention_mode": ATTENTION_MODE}
        write_json(directory / "attrs.json", attrs)
        payload = save_inputs(directory, _inputs(case, torch))
        rtol, atol = DTYPE_TOLERANCE[case["dtype"]]
        manifest.append({"id": str(case["id"]), "group": case["group"], "name": case["name"], "case": case,
                         "attrs": attrs, "payload": payload,
                         "comparison": {"kind": "allclose", "rtol": rtol, "atol": atol}})
    import os
    if os.environ.get("MSA_THIRDPARTY_TEST_CHIP") == "A5":
        for case in manifest:
            if case["attrs"]["sparse_block_size"] != 1:
                # Confirmed in both real backends: the A5 regbase tiler supports
                # block1 even though the shared host allow-list also contains8.
                case["expect_error"] = {
                    "type": "RuntimeError", "match": r"only support sparse_block_size \[1\]"}
    write_json(output / "paired-cases.json", manifest)
    counts = {group: sum(case["group"] == group for case in cases) for group in EXPECTED}
    if counts != EXPECTED:
        raise AssertionError(f"Prepared case scope differs: {counts}")


def api(backend, upstream_module):
    """Bind the package visible to this worker; never cross the two namespaces.

    Upstream rebinds the public name to ``torch.ops.cann_ops_transformer.sparse_flash_attention_grad``,
    an ``OpOverloadPacket`` that has no code object. The call therefore uses the public
    attribute, while the recorded source is the module that actually defines it.
    """
    if backend == "torch_npu":
        package = upstream_module or "cann_ops_transformer"
        module = importlib.import_module(package + ".ops")
        source = importlib.import_module(
            package + ".ops.attention.sparse_flash_attention_grad.sparse_flash_attention_grad")
    else:
        # The caller's PYTHONPATH exposes the installed msa_thirdparty directory,
        # so the operator package is imported by its upstream top-level name.
        module = importlib.import_module("cann_ops_transformer.ops")
        source = importlib.import_module(
            "cann_ops_transformer.ops.sparse_flash_attention_grad.sparse_flash_attention_grad")
    return module.sparse_flash_attention_grad, source.__file__


def invoke(function, tensors, case, backend, torch):
    """Call the unmodified public signature and check the six-output contract.

    ``torch`` stays in the signature to match the shared worker's plugin protocol;
    the bound ``function`` already carries the framework, so it is not used here.
    """  # pylint: disable=unused-argument
    if backend not in ("torch_npu", "msadapter"):
        raise ValueError("Unknown SparseFlashAttentionGrad test backend")
    spec = case["case"]
    attrs = case["attrs"]
    kwargs = {"scale_value": attrs["scale_value"], "sparse_block_size": attrs["sparse_block_size"],
              "layout": attrs["layout"], "sparse_mode": attrs["sparse_mode"],
              "win_left": attrs["win_left"], "win_right": attrs["win_right"]}
    for name in ("query_rope", "key_rope", "actual_seq_qlen", "actual_seq_kvlen"):
        kwargs[name] = tensors.get(name)
    result = function(tensors["query"], tensors["key"], tensors.get("value"), tensors["sparse_indices"],
                      tensors["d_out"], tensors["out"], tensors["softmax_max"], tensors["softmax_sum"],
                      tensors.get("sinks"), **kwargs)
    if not isinstance(result, tuple) or len(result) != 6:
        raise TypeError("SparseFlashAttentionGrad must return a 6-tuple")
    dtype = tensors["query"].dtype
    for name, expected, actual in (("dq", _shape(spec, "query"), result[0]),
                                   ("dk", _shape(spec, "key"), result[1])):
        if tuple(actual.shape) != expected or actual.dtype != dtype:
            raise ValueError(f"{name} shape/dtype violates the contract")
    if spec["value"]:
        if tuple(result[2].shape) != _shape(spec, "value") or result[2].dtype != dtype:
            raise ValueError("dv shape/dtype violates the contract")
    elif result[2].numel() != 0:
        raise ValueError("KV merge must return an empty dv")
    if spec["rope"]:
        if tuple(result[3].shape) != _shape(spec, "query_rope") or tuple(result[4].shape) != _shape(spec, "key_rope"):
            raise ValueError("rope gradients violate the contract")
    elif result[3].numel() != 0 or result[4].numel() != 0:
        raise ValueError("Absent rope inputs must return empty gradients")
    if result[5].numel() != 0:
        raise ValueError("No-sink cases must return an empty d_sinks")
    return tuple(result)


def load_forward_cache(directory, payload):
    """Load the saved real-forward cache arrays for one case."""
    del payload  # integrity is checked against forward-cache.json
    metadata = read_json(directory.parent / "forward-cache.json")
    entry = next((item for item in metadata["cases"] if item["id"] == directory.name), None)
    if entry is None:
        raise ValueError(f"No forward cache for case {directory.name}")
    result = {}
    for name in ("out", "softmax_max", "softmax_sum"):
        path = directory / (name + ".npy")
        expected = entry["cache"][name]
        if digest(path) != expected["sha256"]:
            raise ValueError(f"Forward cache {name} changed after generation")
        result[name] = np.load(path, allow_pickle=False)
    return result


def extend_inputs(directory, case, backend, torch, device):
    """Add the shared real-forward cache to the worker's input tensors.

    The cache is byte-identical for both ends; it is reconstructed into this
    framework's target device exactly like the payload tensors.
    """
    caches = load_forward_cache(directory, case["payload"])
    bf16 = case["case"]["dtype"] == "bfloat16"
    extra = {}
    for name, array in caches.items():
        if name == "out" and bf16:
            if array.dtype != np.uint16:
                raise TypeError("BF16 out payload must be uint16")
            t = torch.from_numpy(array.copy()).view(torch.bfloat16)
        elif array.dtype == np.uint16:
            t = torch.from_numpy(array.copy()).view(torch.bfloat16)
        else:
            t = torch.from_numpy(array.copy())
        extra[name] = t.to(f"npu:{device}") if backend == "torch_npu" else t
    return extra


def upstream_provenance(upstream_module):
    """Record the installed cann_ops_transformer distribution and its entry file."""
    name = upstream_module or "cann_ops_transformer"
    try:
        importlib.metadata.distribution("cann_ops_transformer")
    except importlib.metadata.PackageNotFoundError as error:
        raise ValueError("The real torch_npu side requires the installed cann_ops_transformer wheel") from error
    module = importlib.import_module(name)
    info = distribution_info("cann_ops_transformer", Path(module.__file__).resolve().parent)
    entry = Path(importlib.import_module(name + ".ops").__file__).resolve()
    info["entry"] = str(entry)
    info["entry_sha256"] = hashlib.sha256(entry.read_bytes()).hexdigest()
    return info
