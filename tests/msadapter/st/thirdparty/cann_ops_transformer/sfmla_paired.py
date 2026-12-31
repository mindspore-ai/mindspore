"""SparseFlashMla input cases and framework call binding for the shared paired runner.

Cases follow the build-verified forward recipes (CANN 9.3.0-beta.1, Ascend 950DT):
- sparse TopK over the original KV cache: ``BSND``/``BSND``, ``ori_mask_mode=0`` with real
  ``ori_sparse_indices``/``ori_topk_length``, ``sinks``, planner metadata (bf16 tensors);
- the CSA scenario: ``TND`` query + ``PA_BBND`` paged caches, window 127/0, ``cmp_mask_mode=3``,
  ``cmp_ratio=4`` TopK=512 over the compressed cache (the official planner-example recipe),
  with the compressed indices drawn per token from the causal visible bound like the upstream
  grad executor's ``get_cmp_topk``.

One case group, ``selfbuilt`` (there is no upstream ATK case set for this operator): both
frameworks replay one saved upstream planner schedule per case, so any divergence can only come
from the engines. The attention outputs and the LSE are compared at the operator's documented
gates with bitwise agreement recorded.
"""
import importlib
import inspect
import os
import sys
from pathlib import Path

import numpy as np

from common.artifacts import digest, read_json, save_inputs, write_json

BOUND = False
SCALE = 0.04419417  # 1/sqrt(512), the operator ST's frozen softmax scale
HEAD_DIM = 512
TOLERANCE = {"kind": "allclose", "rtol": 2e-2, "atol": 2e-2}
LSE_TOLERANCE = {"kind": "allclose", "rtol": 1e-5, "atol": 1e-6}

if os.environ.get("GBSA_PAIRED_DEBUG"):
    # Debug mode keeps only the non-sensitive per-tensor device/type prints inside invoke(); the
    # process environment is no longer dumped anywhere (it can carry tokens or credentials).
    pass

# The pytest parent's MindSpore session leaks MS_DEV_DISABLE_AUTO_H2D=1 into the
# runner's child environment (msadapter imports set it after the C library has
# already latched the flag). With auto host-to-device disabled at library load,
# the shared-input .to(npu) moves fail the mixed-device dispatch check, so the
# child must start from the same fresh state as a standalone MindSpore process.
os.environ.pop("MS_DEV_DISABLE_AUTO_H2D", None)

REFERENCE_ROOT_ENV = "CANN_OPS_TRANSFORMER_REFERENCE_ROOT"


def _bind_reference_package():
    """Bind the release upstream package once per process."""
    global BOUND
    if BOUND:
        return
    explicit = os.environ.get(REFERENCE_ROOT_ENV)
    if explicit:
        root = Path(explicit).expanduser().resolve()
    else:
        root = (Path(os.environ["ASCEND_HOME_PATH"]) / "python" / "site-packages").resolve()
    if not (root / "cann_ops_transformer").is_dir():
        raise ValueError(f"{REFERENCE_ROOT_ENV} has no cann_ops_transformer package: {root}")
    if "cann_ops_transformer" in sys.modules:
        module = sys.modules["cann_ops_transformer"]
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise RuntimeError(f"cann_ops_transformer was already imported from {module.__file__} "
                               f"before the release package at {root} was bound")
    else:
        sys.path.insert(0, str(root))
    BOUND = True


def check_environment():
    """Declare the provider both engines must load for a valid paired baseline."""
    return {"baseline": "installed cann_ops_transformer Python package and CANN component ACLNN"}


def _bsnd_arrays(seed=11):
    """A legal BSND sparse TopK case: every index is valid and every count is the full K."""
    rng = np.random.default_rng(seed)
    case = {"batch": 1, "seq_q": 2, "seq_kv": 64, "num_heads": 2, "num_kv_heads": 1,
            "head_dim": HEAD_DIM, "topk": 16}
    q = rng.standard_normal((case["batch"], case["seq_q"], case["num_heads"], HEAD_DIM)).astype(np.float32)
    kv = rng.standard_normal(
        (case["batch"], case["seq_kv"], case["num_kv_heads"], HEAD_DIM)).astype(np.float32)
    sinks = rng.standard_normal(case["num_heads"]).astype(np.float32)
    indices = rng.integers(
        0, case["seq_kv"], (case["batch"], case["seq_q"], case["num_kv_heads"], case["topk"])).astype(np.int32)
    counts = np.full((case["batch"], case["seq_q"], case["num_kv_heads"]), case["topk"], dtype=np.int32)
    return {"q": q, "kv": kv, "sinks": sinks, "indices": indices, "counts": counts}, case


def _csa_arrays(seed=23):
    """The official CSA planner-example recipe: TND query, paged 128-token blocks, window 127/0.

    ``cmp_indices`` follows the upstream grad executor's ``get_cmp_topk`` sampling: for every
    query token the candidates are drawn WITHOUT replacement from the per-token visible
    compressed bound ``clamp(floor(max(0, s1 + ori_len - q_len + 1) / cmp_ratio), max=cmp_len)``
    (the ``cmp_mask_mode=3`` causal rule), with ``-1`` padding the unused tail slots.
    """
    rng = np.random.default_rng(seed)
    case = {"total_q": 10, "seq_kv": 8192, "num_heads": 128, "num_kv_heads": 1,
            "head_dim": HEAD_DIM, "cmp_ratio": 4, "cmp_topk": 512, "block": 128}
    seq_cmp = case["seq_kv"] // case["cmp_ratio"]
    case["seq_cmp"] = seq_cmp
    q = rng.standard_normal((case["total_q"], case["num_heads"], HEAD_DIM)).astype(np.float32)
    ori_kv = rng.standard_normal(
        (case["seq_kv"] // case["block"], case["block"], case["num_kv_heads"], HEAD_DIM)).astype(np.float32)
    cmp_kv = rng.standard_normal(
        (seq_cmp // case["block"], case["block"], case["num_kv_heads"], HEAD_DIM)).astype(np.float32)
    sinks = rng.standard_normal(case["num_heads"]).astype(np.float32)
    cmp_indices = np.full((case["total_q"], case["num_kv_heads"], case["cmp_topk"]), -1, dtype=np.int32)
    for s1 in range(case["total_q"]):
        limit = min(max((s1 + case["seq_kv"] - case["total_q"] + 1) // case["cmp_ratio"], 0), seq_cmp)
        count = min(case["cmp_topk"], limit)
        for head in range(case["num_kv_heads"]):
            if count:
                cmp_indices[s1, head, :count] = rng.choice(limit, count, replace=False)
    ori_table = np.arange(case["seq_kv"] // case["block"], dtype=np.int32).reshape(1, -1)
    cmp_table = np.arange(seq_cmp // case["block"], dtype=np.int32).reshape(1, -1)
    cu_q = np.array([0, case["total_q"]], dtype=np.int32)
    seqused_ori = np.array([case["seq_kv"]], dtype=np.int32)
    seqused_cmp = np.array([seq_cmp], dtype=np.int32)
    residual = np.array([case["seq_kv"] % case["cmp_ratio"]], dtype=np.int32)
    return {"q": q, "ori_kv": ori_kv, "cmp_kv": cmp_kv, "sinks": sinks, "cmp_indices": cmp_indices,
            "ori_table": ori_table, "cmp_table": cmp_table, "cu_q": cu_q,
            "seqused_ori": seqused_ori, "seqused_cmp": seqused_cmp, "residual": residual}, case


CASES = [
    {"id": "bsnd-sparse-topk", "scenario": "bsnd", "seed": 11, "return_lse": False,
     "comparison": TOLERANCE},
    {"id": "bsnd-sparse-topk-lse", "scenario": "bsnd", "seed": 11, "return_lse": True,
     "comparison": LSE_TOLERANCE},
    {"id": "csa-paged", "scenario": "csa", "seed": 23, "return_lse": True,
     "comparison": LSE_TOLERANCE},
]


def prepare(output):
    """Write the fixed case inputs once so both engines read identical bytes."""
    import torch

    write_json(output / "prepare-runtime.json", check_environment())
    manifest = []
    for case in CASES:
        if case["scenario"] == "bsnd":
            arrays, spec = _bsnd_arrays(case["seed"])
            tensors = {
                "q": torch.from_numpy(arrays["q"]).to(torch.bfloat16),
                "kv": torch.from_numpy(arrays["kv"]).to(torch.bfloat16),
                "sinks": torch.from_numpy(arrays["sinks"]),
                "indices": torch.from_numpy(arrays["indices"]),
                "counts": torch.from_numpy(arrays["counts"]),
            }
        else:
            arrays, spec = _csa_arrays(case["seed"])
            tensors = {
                "q": torch.from_numpy(arrays["q"]).to(torch.bfloat16),
                "ori_kv": torch.from_numpy(arrays["ori_kv"]).to(torch.bfloat16),
                "cmp_kv": torch.from_numpy(arrays["cmp_kv"]).to(torch.bfloat16),
                "sinks": torch.from_numpy(arrays["sinks"]),
                "cmp_indices": torch.from_numpy(arrays["cmp_indices"]),
                "ori_table": torch.from_numpy(arrays["ori_table"]),
                "cmp_table": torch.from_numpy(arrays["cmp_table"]),
                "cu_q": torch.from_numpy(arrays["cu_q"]),
                "seqused_ori": torch.from_numpy(arrays["seqused_ori"]),
                "seqused_cmp": torch.from_numpy(arrays["seqused_cmp"]),
                "residual": torch.from_numpy(arrays["residual"]),
            }
        directory = output / case["id"]
        directory.mkdir()
        manifest.append({"id": case["id"], "group": "selfbuilt", "scenario": case["scenario"],
                         "return_lse": case["return_lse"], "spec": spec,
                         "softmax_scale": SCALE, "comparison": case["comparison"],
                         "payload": save_inputs(directory, tensors)})
    write_json(output / "paired-cases.json", manifest)


def build_forward_cache(output, upstream_module=""):
    """Save genuine upstream schedule plans once instead of manufacturing zeros."""
    import torch
    importlib.import_module("torch_npu")
    if not upstream_module:
        _bind_reference_package()
    from common.artifacts import load_inputs
    device = int(os.environ.get("DEVICE_ID", "0"))
    torch.npu.set_device(device)
    package = upstream_module or "cann_ops_transformer"
    module = importlib.import_module(package + ".ops")
    metadata_fn = module.sparse_flash_mla_metadata
    wrapper = importlib.import_module(package + ".ops.attention.sparse_flash_mla")
    report = {"api": wrapper.__file__,
              "binding": "release wrapper module", "cases": []}
    for case in read_json(output / "paired-cases.json"):
        directory = output / case["id"]
        tensors = load_inputs(directory, case["payload"], "torch_npu", torch, device)
        spec = case["spec"]
        if case["scenario"] == "bsnd":
            value = metadata_fn(
                spec["num_heads"], spec["num_kv_heads"], spec["head_dim"],
                ori_topk_length=tensors["counts"], batch_size=spec["batch"],
                max_seqlen_q=spec["seq_q"], max_seqlen_ori_kv=spec["seq_kv"],
                ori_topk=spec["topk"], ori_mask_mode=0,
                layout_q="BSND", layout_kv="BSND", has_ori_kv=True, has_cmp_kv=False).cpu().numpy()
        else:
            value = metadata_fn(
                spec["num_heads"], spec["num_kv_heads"], spec["head_dim"],
                cu_seqlens_q=tensors["cu_q"], seqused_ori_kv=tensors["seqused_ori"],
                seqused_cmp_kv=tensors["seqused_cmp"], cmp_residual_kv=tensors["residual"],
                batch_size=1, max_seqlen_q=spec["total_q"], max_seqlen_ori_kv=spec["seq_kv"],
                max_seqlen_cmp_kv=spec["seq_cmp"], ori_topk=0, cmp_topk=spec["cmp_topk"],
                cmp_ratio=spec["cmp_ratio"], ori_mask_mode=4, cmp_mask_mode=3,
                ori_win_left=127, ori_win_right=0, layout_q="TND", layout_kv="PA_BBND",
                has_ori_kv=True, has_cmp_kv=True).cpu().numpy()
        np.save(directory / "metadata.npy", value)
        report["cases"].append({"id": case["id"], "sha256": digest(directory / "metadata.npy"),
                                "shape": list(value.shape)})
    write_json(output / "metadata-cache.json", report)


def extend_inputs(directory, case, backend, torch, device):
    """Replay the same hash-checked schedule plan on both backends."""
    del backend
    from common.artifacts import read_json
    records = read_json(directory.parent / "metadata-cache.json")["cases"]
    record = next(row for row in records if row["id"] == case["id"])
    path = directory / "metadata.npy"
    if digest(path) != record["sha256"]:
        raise ValueError("Shared SparseFlashMla schedule metadata changed")
    value = torch.from_numpy(np.load(path, allow_pickle=False).copy())
    return {"metadata": value.to(f"npu:{device}")}


def api(backend, upstream_module):
    if backend == "torch_npu":
        if not upstream_module:
            _bind_reference_package()
        package = upstream_module or "cann_ops_transformer"
        module = importlib.import_module(package + ".ops")
        return module.sparse_flash_mla, inspect.getsourcefile(module.sparse_flash_mla)
    module = importlib.import_module("cann_ops_transformer.ops")
    return module.sparse_flash_mla, inspect.getsourcefile(module.sparse_flash_mla)


def invoke(function, tensors, case, backend, torch_module):
    """Call the unmodified upstream signature and check the output structure."""
    del torch_module  # the framework tensor module is only needed for the call itself
    if backend not in ("torch_npu", "msadapter"):
        raise ValueError("Unknown SparseFlashMla backend")
    if os.environ.get("GBSA_PAIRED_DEBUG"):
        for name, value in tensors.items():
            print(f"DBG invoke {backend} {name}: device={getattr(value, 'device', '?')} "
                  f"type={type(value).__module__}.{type(value).__name__}", flush=True)
    if case["scenario"] == "bsnd":
        spec = case["spec"]
        result = function(tensors["q"], ori_kv=tensors["kv"],
                          ori_sparse_indices=tensors["indices"],
                          ori_topk_length=tensors["counts"], sinks=tensors["sinks"],
                          metadata=tensors["metadata"], softmax_scale=case["softmax_scale"],
                          cmp_ratio=1, ori_mask_mode=0, layout_q="BSND", layout_kv="BSND",
                          return_softmax_lse=case["return_lse"])
        expected_lse = (spec["batch"], spec["num_kv_heads"], spec["seq_q"], spec["num_heads"])
    else:
        spec = case["spec"]
        result = function(tensors["q"], ori_kv=tensors["ori_kv"], cmp_kv=tensors["cmp_kv"],
                          cmp_sparse_indices=tensors["cmp_indices"],
                          ori_block_table=tensors["ori_table"],
                          cmp_block_table=tensors["cmp_table"],
                          cu_seqlens_q=tensors["cu_q"], seqused_ori_kv=tensors["seqused_ori"],
                          seqused_cmp_kv=tensors["seqused_cmp"],
                          cmp_residual_kv=tensors["residual"], sinks=tensors["sinks"],
                          metadata=tensors["metadata"], softmax_scale=case["softmax_scale"],
                          cmp_ratio=spec["cmp_ratio"], ori_mask_mode=4, cmp_mask_mode=3,
                          ori_win_left=127, ori_win_right=0, layout_q="TND", layout_kv="PA_BBND",
                          return_softmax_lse=True)
        expected_lse = (spec["num_kv_heads"], spec["total_q"], spec["num_heads"])
    if not isinstance(result, (tuple, list)) or len(result) != 2:
        raise TypeError("sparse_flash_mla must return (attention, softmax_lse)")
    attn, lse = result
    if case["scenario"] == "bsnd":
        expected_attn = (spec["batch"], spec["seq_q"], spec["num_heads"], spec["head_dim"])
    else:
        expected_attn = (spec["total_q"], spec["num_heads"], spec["head_dim"])
    if tuple(attn.shape) != expected_attn:
        raise ValueError(f"attention output shape {tuple(attn.shape)} differs from the plan")
    if case["return_lse"]:
        if tuple(lse.shape) != expected_lse:
            raise ValueError(f"softmax_lse shape {tuple(lse.shape)} differs from the contract")
    elif int(lse.numel()) != 0:
        raise ValueError("softmax_lse must be the empty placeholder when return_softmax_lse is False")
    return attn, lse


def upstream_provenance(upstream_module):
    """Record the installed upstream distribution and every runtime source file."""
    if not upstream_module:
        _bind_reference_package()
    name = upstream_module or "cann_ops_transformer"
    module = importlib.import_module(name)
    package = Path(module.__file__).resolve().parent
    from common.artifacts import distribution_info
    try:
        return distribution_info(name, package)
    except Exception:  # pylint: disable=broad-except
        # The release package ships without interpreter-visible dist-info, so hash
        # the runtime files directly and pin the exact code both sides ran.
        record = {"name": name, "version": None, "direct_url": None, "files": {}}
        for path in sorted(package.rglob("*")):
            if path.is_file() and path.suffix in (".py", ".cpp", ".h", ".so"):
                record["files"][str(path)] = digest(path)
        if not record["files"]:
            raise ValueError("Upstream package does not identify any runtime files")
        return record
