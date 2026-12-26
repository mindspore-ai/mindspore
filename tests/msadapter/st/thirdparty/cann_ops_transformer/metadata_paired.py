"""Paired acceptance binding for the upstream lightning_indexer_metadata matrix.

The pinned upstream repository has no ATK JSON for this metadata operator; its
fixed coverage is the ordinary pytest ``META_*`` matrix. Real torch_npu against
MSAdapter on the same saved descriptors is therefore the primary standard, and
the comparison is integer exact because metadata is int32 scheduling data.
"""

import importlib
import importlib.metadata
import inspect
import os
import sys
from pathlib import Path

import numpy as np

from common.artifacts import distribution_info, save_inputs, write_json
import metadata_cases as original
from runtime_contract import metadata_contract


TENSOR_FIELDS = ("cu_seqlens_q", "cu_seqlens_k", "seqused_q", "seqused_k", "cmp_residual_k")
SCALAR_FIELDS = ("num_heads_q", "num_heads_k", "head_dim", "topk", "batch_size", "max_seqlen_q", "max_seqlen_k",
                 "layout_q", "layout_k", "mask_mode", "cmp_ratio")



# Real-PyTorch phases use ``python -I`` to exclude the adapter's PYTHONPATH.
# This also hides the released upstream package that CANN appends from set_env.sh:
# ``$ASCEND_HOME_PATH/python/site-packages``. A stale source-built
# ``cann_ops_transformer`` in the framework interpreter's own site-packages then
# wins and no longer matches the installed ACLNN kernel (its pinned-commit
# wrapper allocates 1024 metadata slots while the CANN 9.3.0-beta.1 kernel
# requires 2048). Bind the reference side to the package that ships with the
# installed CANN release, exactly as a normal operator process would resolve it.
REFERENCE_ROOT_ENV = "CANN_OPS_TRANSFORMER_REFERENCE_ROOT"


def reference_root():
    """Directory that holds the release upstream package for this CANN."""
    explicit = os.environ.get(REFERENCE_ROOT_ENV)
    if explicit:
        candidate = Path(explicit).expanduser().resolve()
        if not (candidate / "cann_ops_transformer").is_dir():
            raise ValueError(f"{REFERENCE_ROOT_ENV} has no cann_ops_transformer package: {candidate}")
        return candidate
    ascend = os.environ.get("ASCEND_HOME_PATH")
    if not ascend:
        raise ValueError("Set ASCEND_HOME_PATH (or " + REFERENCE_ROOT_ENV + ") so the real torch_npu "
                         "reference binds the upstream package shipped with the installed CANN")
    candidate = (Path(ascend) / "python" / "site-packages").resolve()
    if not (candidate / "cann_ops_transformer").is_dir():
        raise ValueError(f"Installed CANN has no released cann_ops_transformer package: {candidate}")
    return candidate


def bind_reference_package(backend):
    """Make the release upstream package win for the real torch_npu worker only."""
    if backend != "torch_npu":
        return None
    root = reference_root()
    if "cann_ops_transformer" in sys.modules:
        module = sys.modules["cann_ops_transformer"]
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise RuntimeError(f"cann_ops_transformer was already imported from {module.__file__} "
                               f"before the release package at {root} was bound")
    else:
        sys.path.insert(0, str(root))
    return root


def check_environment():
    """Record the reference interpreter and the release upstream package it binds."""
    import torch

    root = reference_root()
    # ``importlib.metadata.distribution`` searches the *interpreter* site-packages,
    # which holds a stale source-built cann_ops_transformer from the pinned commit.
    # Record the release package actually bound for the reference side instead.
    sys.path.insert(0, str(root))
    try:
        distribution = importlib.metadata.distribution("cann_ops_transformer")
    finally:
        sys.path.pop(0)
    return {"torch": torch.__version__, "torch_npu": importlib.metadata.version("torch_npu"),
            "atk": importlib.metadata.version("atk"), "cann_ops_transformer": distribution.version,
            "cann_ops_transformer_root": str(root), "python": sys.executable}


def prepare(output):
    """Save the exact int32 descriptors once for both isolated workers."""
    import torch

    capacity, defined_size = metadata_contract()
    combinations = original.load_combinations()
    write_json(output / "prepare-runtime.json", check_environment())
    write_json(output / "upstream.json", {
        "snapshot": "cann_ops_transformer",
        "commit": "0b08075141913daeaf1e856faf7480ed393c8949",
        "matrix": str(original.VENDORED.relative_to(Path(__file__).resolve().parent)),
        "matrix_sha256": _digest(original.VENDORED),
        "case_derivation": "mirrors lightning_indexer_v2_golden.build_liv2_metadata_input",
    })
    manifest = []
    for case in combinations:
        directory = output / case["id"]
        directory.mkdir()
        arguments = case["arguments"]
        tensors = {}
        for field in TENSOR_FIELDS:
            values = arguments[field]
            if values is not None:
                tensors[field] = torch.from_numpy(np.asarray(values, dtype=np.int32))
        scalars = {field: arguments[field] for field in SCALAR_FIELDS}
        payload = save_inputs(directory, tensors)
        manifest.append({"id": case["id"], "group": "upstream_metadata", "arguments": scalars,
                         "payload": payload,
                         "comparison": {"kind": "defined_prefix", "defined_size": defined_size,
                                        "expected_shape": [capacity], "rtol": 0, "atol": 0}})
    write_json(output / "paired-cases.json", manifest)


def _digest(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def api(backend, upstream_module):
    """Bind the public upstream entry visible to this worker."""
    bind_reference_package(backend)
    package = upstream_module or "cann_ops_transformer"
    module = importlib.import_module(package + ".ops.attention.lightning_indexer_v2")
    function = module.lightning_indexer_metadata
    return function, inspect.getfile(function)


def invoke(function, tensors, case, backend, torch):
    """Call the unmodified upstream signature and check the metadata contract."""
    if backend not in ("torch_npu", "msadapter"):
        raise ValueError(f"Unknown metadata test backend: {backend}")
    arguments = dict(case["arguments"])
    for field in TENSOR_FIELDS:
        arguments[field] = tensors.get(field)
    result = function(arguments["num_heads_q"], arguments["num_heads_k"], arguments["head_dim"],
                      arguments["topk"], cu_seqlens_q=arguments["cu_seqlens_q"],
                      cu_seqlens_k=arguments["cu_seqlens_k"], seqused_q=arguments["seqused_q"],
                      seqused_k=arguments["seqused_k"], cmp_residual_k=arguments["cmp_residual_k"],
                      batch_size=arguments["batch_size"], max_seqlen_q=arguments["max_seqlen_q"],
                      max_seqlen_k=arguments["max_seqlen_k"], layout_q=arguments["layout_q"],
                      layout_k=arguments["layout_k"], mask_mode=arguments["mask_mode"],
                      cmp_ratio=arguments["cmp_ratio"])
    if result.dtype != torch.int32:
        raise TypeError(f"metadata dtype must be int32, got {result.dtype}")
    if result.dim() != 1:
        raise ValueError(f"metadata must be rank-1, got rank {result.dim()}")
    return result


def upstream_provenance(upstream_module):
    """Record the installed upstream distribution and every runtime source file."""
    bind_reference_package("torch_npu")
    module = importlib.import_module(upstream_module or "cann_ops_transformer")
    package = Path(module.__file__).resolve().parent
    return distribution_info("cann_ops_transformer", package)
