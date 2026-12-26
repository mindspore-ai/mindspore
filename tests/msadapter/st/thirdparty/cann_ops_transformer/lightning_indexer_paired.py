"""LightningIndexer input cases and framework call binding for the shared paired runner.

Case parameters follow the fixed upstream pytest definition
(attention/lightning_indexer_v2/tests/pytest/test_lightning_indexer_v2_paramset.py).

A real upstream metadata call creates one saved scheduling tensor from each
case's actual descriptors. Both frameworks replay its identical bytes; the
separate metadata suite and ordinary Indexer tests cover MS metadata generation.
"""
import importlib
import inspect
import os
from pathlib import Path

import numpy as np

from common.artifacts import distribution_info, save_inputs, write_json

# Both ends execute the identical installed kernel on identical bytes, so the
# int32 indices and the float32 values must match exactly.
EXACT = {"kind": "allclose", "rtol": 0.0, "atol": 0.0}

CASES = [
    {"id": "bsnd-fp16-nomask", "dtype": "float16", "layout_q": "BSND", "layout_k": "BSND",
     "batch": 2, "s1": 16, "s2": 160, "n1": 8, "n2": 1, "topk": 32, "mask_mode": 0,
     "return_value": 0, "metadata": True},
    {"id": "bsnd-bf16-causal-values", "dtype": "bfloat16", "layout_q": "BSND", "layout_k": "BSND",
     "batch": 2, "s1": 16, "s2": 160, "n1": 8, "n2": 1, "topk": 32, "mask_mode": 3,
     "return_value": 1, "metadata": True},
    {"id": "tnd-fp16-nomask", "dtype": "float16", "layout_q": "TND", "layout_k": "TND",
     "batch": 2, "cu_seqlens": ([0, 7, 19], [0, 64, 130]), "n1": 8, "n2": 1, "topk": 16,
     "mask_mode": 0, "return_value": 0, "metadata": True},
    {"id": "pa-bf16-values", "dtype": "bfloat16", "layout_q": "BSND", "layout_k": "PA_BBND",
     "batch": 2, "s1": 1, "n1": 16, "n2": 1, "topk": 8, "mask_mode": 0, "return_value": 1,
     "pa": {"block_size": 16, "block_num": 16, "seqused_k": [32, 64]}, "metadata": True},
    {"id": "bsnd-fp16-full-key", "dtype": "float16", "layout_q": "BSND", "layout_k": "BSND",
     "batch": 1, "s1": 4, "s2": 32, "n1": 64, "n2": 1, "topk": 32, "mask_mode": 3,
     "return_value": 0, "metadata": True},
    # Frozen A2 host checkers treat metadata as optional (DAV_2201 branch), so the
    # absent-metadata call must still work and stay numerically identical.
    {"id": "bsnd-fp16-no-metadata", "dtype": "float16", "layout_q": "BSND", "layout_k": "BSND",
     "batch": 2, "s1": 8, "s2": 64, "n1": 8, "n2": 1, "topk": 16, "mask_mode": 0,
     "return_value": 1, "metadata": False},
]


def check_environment():
    """Declare the provider both engines must load for a valid paired baseline."""
    return {"baseline": "installed cann_ops_transformer Python package and CANN component ACLNN"}


def _arrays(case):
    """Materialize one case's CPU arrays; shared by both engines byte-for-byte."""
    rng = np.random.default_rng(20261201 + len(case["id"]))
    dtype = np.float16 if case["dtype"] == "float16" else np.float32
    meta = {}  # Populated by the real upstream metadata pre-run hook.
    if case["layout_q"] == "TND":
        cu_q, cu_k = case["cu_seqlens"]
        q = rng.uniform(-448, 448, (cu_q[-1], case["n1"], 128)).astype(dtype)
        k = rng.uniform(-20, 20, (cu_k[-1], case["n2"], 128)).astype(dtype)
        w = rng.uniform(-123, 123, (cu_q[-1], case["n1"])).astype(np.float32)
        extras = {"cu_seqlens_q": np.array(cu_q, np.int32), "cu_seqlens_k": np.array(cu_k, np.int32)}
        return {"q": q, "k": k, "w": w, **extras, **meta}
    q = rng.uniform(-448, 448, (case["batch"], case["s1"], case["n1"], 128)).astype(dtype)
    w = rng.uniform(-123, 123, (case["batch"], case["s1"], case["n1"])).astype(np.float32)
    if case["layout_k"] == "PA_BBND":
        block_size, block_num = case["pa"]["block_size"], case["pa"]["block_num"]
        k = rng.uniform(-20, 20, (block_num, block_size, case["n2"], 128)).astype(dtype)
        block_table = np.repeat(np.arange(block_num, dtype=np.int32).reshape(1, -1), case["batch"], axis=0)
        extras = {"block_table": block_table, "seqused_k": np.array(case["pa"]["seqused_k"], np.int32)}
        return {"q": q, "k": k, "w": w, **extras, **meta}
    k = rng.uniform(-20, 20, (case["batch"], case["s2"], case["n2"], 128)).astype(dtype)
    return {"q": q, "k": k, "w": w, **meta}


def prepare(output):
    """Write the fixed case inputs once so both engines read identical bytes."""
    import torch

    write_json(output / "prepare-runtime.json", check_environment())
    manifest = []
    for case in CASES:
        tensors = {}
        for name, array in _arrays(case).items():
            tensor = torch.from_numpy(np.array(array, copy=True))
            tensors[name] = tensor.to(getattr(torch, case["dtype"])) if name in ("q", "k") else tensor
        directory = output / case["id"]
        directory.mkdir()
        manifest.append({"id": case["id"], "group": "atk", "topk": case["topk"],
                         "mask_mode": case["mask_mode"], "cmp_ratio": case.get("cmp_ratio", 1),
                         "return_value": case["return_value"], "metadata": case["metadata"],
                         "layout_q": case["layout_q"], "layout_k": case["layout_k"], "spec": case,
                         **({"expect_error": {"type": "RuntimeError", "match": "[Mm]etadata must be provided"}}
                            if not case["metadata"] and os.environ.get("MSA_THIRDPARTY_TEST_CHIP") == "A5" else {}),
                         "comparison": EXACT, "payload": save_inputs(directory, tensors)})
    write_json(output / "paired-cases.json", manifest)


def build_forward_cache(output, upstream_module=""):
    """Save genuine upstream metadata once instead of manufacturing zeros."""
    import torch
    importlib.import_module("torch_npu")
    if not upstream_module:
        from metadata_paired import bind_reference_package
        bind_reference_package("torch_npu")
    from common.artifacts import digest, load_inputs, read_json
    from indexer_metadata import generate_metadata
    torch.npu.set_device(int(os.environ.get("DEVICE_ID", "0")))
    package = upstream_module or "cann_ops_transformer"
    module = importlib.import_module(package + ".ops.attention.lightning_indexer_v2")
    function = module.lightning_indexer_metadata
    report = {"api": inspect.getfile(function), "cases": []}
    for case in read_json(output / "paired-cases.json"):
        if not case["metadata"]:
            continue
        directory = output / case["id"]
        tensors = load_inputs(directory, case["payload"], "torch_npu", torch, int(os.environ.get("DEVICE_ID", "0")))
        value = generate_metadata(function, tensors, case["spec"]).cpu().numpy()
        np.save(directory / "metadata.npy", value)
        report["cases"].append({"id": case["id"], "sha256": digest(directory / "metadata.npy"),
                                "shape": list(value.shape)})
    write_json(output / "metadata-cache.json", report)


def extend_inputs(directory, case, backend, torch, device):
    """Replay the same hash-checked metadata on both backends."""
    if not case["metadata"]:
        return {}
    from common.artifacts import digest, read_json
    records = read_json(directory.parent / "metadata-cache.json")["cases"]
    record = next(row for row in records if row["id"] == case["id"])
    path = directory / "metadata.npy"
    if digest(path) != record["sha256"]:
        raise ValueError("Shared Indexer metadata changed")
    value = torch.from_numpy(np.load(path, allow_pickle=False).copy())
    return {"metadata": value.to(f"npu:{device}") if backend == "torch_npu" else value}


def api(backend, upstream_module):
    if backend == "torch_npu":
        if not upstream_module:
            from metadata_paired import bind_reference_package
            bind_reference_package(backend)
        package = upstream_module or "cann_ops_transformer"
        module = importlib.import_module(package + ".ops")
        return module.lightning_indexer, inspect.getsourcefile(module.lightning_indexer)
    module = importlib.import_module("cann_ops_transformer.ops")
    return module.lightning_indexer, inspect.getsourcefile(module.lightning_indexer)


def invoke(function, tensors, case, backend, torch_module):
    """Call the unmodified upstream signature and check the output structure."""
    del torch_module  # the framework tensor module is only needed for the call itself
    if backend not in ("torch_npu", "msadapter"):
        raise ValueError("Unknown LightningIndexer backend")
    result = function(tensors["q"], tensors["k"], tensors["w"], case["topk"],
                      cu_seqlens_q=tensors.get("cu_seqlens_q"),
                      cu_seqlens_k=tensors.get("cu_seqlens_k"),
                      seqused_k=tensors.get("seqused_k"), block_table=tensors.get("block_table"),
                      metadata=tensors.get("metadata"), layout_q=case["layout_q"], layout_k=case["layout_k"],
                      mask_mode=case["mask_mode"], cmp_ratio=case["cmp_ratio"],
                      return_value=case["return_value"])
    if not isinstance(result, (tuple, list)) or len(result) != 2:
        raise TypeError("lightning_indexer must return (sparse_indices, sparse_values)")
    indices, values = result
    if int(indices.numel()) == 0:
        raise ValueError("sparse_indices must not be empty")
    if case["return_value"]:
        if tuple(values.shape) != tuple(indices.shape):
            raise ValueError("sparse_values must match sparse_indices when return_value is 1")
    elif int(values.numel()) != 0:
        raise ValueError("sparse_values must be empty when return_value is 0")
    return indices, values


def upstream_provenance(upstream_module):
    if not upstream_module:
        from metadata_paired import bind_reference_package
        bind_reference_package("torch_npu")
    name = upstream_module or "cann_ops_transformer"
    module = importlib.import_module(name)
    return distribution_info(name, Path(module.__file__).resolve().parent)
