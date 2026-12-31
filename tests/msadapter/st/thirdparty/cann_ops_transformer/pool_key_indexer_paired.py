"""Real CANN and MSAdapter executions on a shared PoolKeyIndexer payload.

The two eager examples follow attention/pool_key_indexer/docs/pool_key_indexer.md
in https://gitcode.com/cann/ops-transformer at bf792a315334832f2743f930fb5ecb26f7bba86e.
That release has C++ unit tests but no Python reference or ATK executor for this op.
All remaining configurations are MS regression cases.
"""
import importlib
import importlib.metadata
import math
import os
from pathlib import Path

from common.artifacts import digest, save_inputs, write_json
from metadata_paired import bind_reference_package


def check_environment():
    """Identify the comparison target used by the shared test runner."""
    return {"baseline": "CANN pool_key_indexer on torch_npu"}


def _cases():
    """Separate the quantized Ascend 950 configurations from the common cases."""
    yield "example-bsnd", {"topk": 128, "pool_size": 16, "mask_mode": 3, "return_value": True}
    yield "example-tnd", {"layout_q": "TND", "layout_k": "TND", "topk": 64, "pool_size": 1, "mask_mode": 0}
    yield "defaults", {}
    yield "cpu-sequences", {"layout_q": "TND", "layout_k": "TND", "topk": 128, "pool_size": 4, "return_value": True}
    yield "mixed-sequences", {"layout_q": "TND", "layout_k": "TND", "topk": 64, "pool_size": 8, "mask_mode": 0}
    yield "cpu-tail", {"topk": 32, "pool_size": 1, "mask_mode": 0, "return_value": True}
    yield "bf16", {"topk": 256, "pool_size": 8, "mask_mode": 3, "return_value": True}
    yield "pages", {"topk": 64, "pool_size": 4, "layout_k": "PA_BBND", "mask_mode": 0, "return_value": True}
    yield "strided-pages", {"topk": 128, "pool_size": 8, "layout_k": "PA_BBND", "return_value": True}
    yield "bad-topk", {"topk": 31, "pool_size": 4}
    yield "missing-scales", {"quant_mode": 0}
    if os.environ["MSA_THIRDPARTY_TEST_CHIP"] == "A5":
        quantized = {"topk": 128, "pool_size": 8, "return_value": True}
        for suffix in ("", "-scales", "-pages"):
            options = {"layout_k": "PA_BBND", "mask_mode": 0} if suffix == "-pages" else {}
            yield "fp8" + suffix, {**quantized, **options, "quant_mode": 0}
            yield "mx-fp8" + suffix, {**quantized, **options, "quant_mode": 1}


def _quantize(torch, tensors, mode, name):
    """Use the same powers of two for FP32 and E8M0, varying heads, keys and MX groups."""
    for key, scale in (("query", "q_descale"), ("pool_key", "k_descale")):
        source = tensors[key]
        tensors[key] = source.to(torch.float8_e4m3fn).view(torch.uint8)
        shape = source.shape[:-1]
        if key == "pool_key" and name.endswith("-pages"):
            # Reserve 96 scale rows per 64-row page, independently of the 128 key rows.
            shape = (shape[0], 96, shape[2])
        if mode == 1:
            shape = (*shape, 2, 2)
            levels = torch.tensor([126, 127, 128], dtype=torch.uint8)
        else:
            levels = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float32)
        if name in ("fp8", "mx-fp8"):
            tensors[scale] = torch.full(shape, levels[1].item(), dtype=levels.dtype)
        else:
            tensors[scale] = levels[torch.arange(math.prod(shape)) % 3].reshape(shape)


def _inputs(torch, name, options):
    """Serialize FP8 and packed scale data as bytes, with identical views on both devices."""
    tnd = options.get("layout_q") == "TND"
    paged = options.get("layout_k") == "PA_BBND"
    size = options.get("pool_size", 16)
    tail = [0, size // 2]
    tensors = {"pool_tail_k": torch.tensor(tail, dtype=torch.int64)}
    q_shape = (80, 8, 128) if tnd else (2, 64, 8, 128)
    k_shape = (320, 1, 128) if tnd else (2, 256, 1, 128)
    if tnd:
        tensors.update(actual_seq_q=torch.tensor([32, 80]), actual_seq_k=torch.tensor([128, 320]))
    if paged:
        q_shape = (2, 1, 8, 128)
        k_shape = (8, 128 if name.endswith("-pages") else 64, 1, 128)
        tensors.update(block_table=torch.arange(8, dtype=torch.int32).reshape(2, 4),
                       actual_seq_k=torch.tensor([192, 256]))
    dtype = torch.bfloat16 if name in ("bf16", "cpu-sequences") else torch.float16
    tensors.update(query=torch.randn(q_shape, dtype=dtype), pool_key=torch.randn(k_shape, dtype=dtype),
                   weights=torch.randn(q_shape[:-1], dtype=dtype))
    if "fp8" in name:
        _quantize(torch, tensors, options["quant_mode"], name)
    return tensors


def prepare(output):
    """Freeze one set of inputs for the reference and the implementation."""
    import torch

    torch.manual_seed(329)
    cases = []
    errors = {"bad-topk": "divisible", "missing-scales": "q_descale.*k_descale"}
    for name, options in _cases():
        directory = output / name
        directory.mkdir()
        case = {"id": name, "group": "accuracy", "options": options,
                "comparison": {"kind": "allclose", "atol": 0.0, "rtol": 0.0},
                "payload": save_inputs(directory, _inputs(torch, name, options))}
        if name in errors:
            case.update(group="exceptions", expect_error={"type": "RuntimeError", "match": errors[name]})
        cases.append(case)
    write_json(output / "paired-cases.json", cases)


def upstream_provenance(upstream_module):
    """Record the real Python package distributed with CANN."""
    if not upstream_module:
        bind_reference_package("torch_npu")
    name = upstream_module or "cann_ops_transformer"
    root = Path(importlib.import_module(name).__file__).resolve().parent
    # CANN records the packaging host's private wheel path. Hash the installed sources used by the operator.
    sources = [root / "__init__.py", root / "ops/attention/pool_key_indexer/pool_key_indexer.py",
               root / "csrc/attention/pool_key_indexer.cpp"]
    return {"name": name, "version": importlib.metadata.version(name),
            "files": {str(path): digest(path) for path in sources}}


def api(backend, upstream_module):
    """Select the public entry point and record the underlying Python source."""
    name = upstream_module if backend == "torch_npu" and upstream_module else "cann_ops_transformer"
    package = importlib.import_module(name)
    source = importlib.import_module(name + ".ops.attention.pool_key_indexer.pool_key_indexer")
    return package.pool_key_indexer, source.__file__


def invoke(function, tensors, case, backend, torch_module):
    """Apply the same placement and storage views before each public call."""
    del backend
    name = case["id"]
    if name in ("cpu-sequences", "cpu-tail", "mixed-sequences"):
        tensors["pool_tail_k"] = tensors["pool_tail_k"].cpu()
    if name == "cpu-sequences":
        for key in ("actual_seq_q", "actual_seq_k"):
            tensors[key] = tensors[key].cpu()
    if "q_descale" in tensors:
        for key in ("query", "pool_key"):
            tensors[key] = tensors[key].view(torch_module.float8_e4m3fn)
        if case["options"]["quant_mode"] == 1:
            for key in ("q_descale", "k_descale"):
                tensors[key] = tensors[key].view(torch_module.float8_e8m0fnu)
    if name.endswith("-pages"):
        for key in ("pool_key", "k_descale"):
            if key in tensors:
                page = tensors[key][:, :64]
                if page.is_contiguous() or page.stride(0) != tensors[key].stride(0):
                    raise AssertionError(f"Expected {key} to keep its padded page stride")
                tensors[key] = page
    result = function(**tensors, **case["options"])
    if name == "mixed-sequences":
        torch_module.npu.synchronize()
        if tensors["pool_tail_k"].device.type != "cpu":
            raise AssertionError("The original host tail tensor must stay on CPU")
    return result
