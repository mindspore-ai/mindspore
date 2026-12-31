"""SparseLightningIndexerKlLossGrad input cases and framework call binding for the shared paired runner.

Cases follow the build-verified backward recipe (CANN 9.3.0-beta.1, Ascend 950DT): ``TND`` with
``N2=1``, ``mask_mode=3`` right-down-causal, ``cmp_ratio=4``, and the planner metadata pre-computed
with all five optional descriptors provided for real (on this build the AICPU planner reads its
batch from the first provided input, so placeholders cannot be used -- the operator ST's PIN json
discloses the full story). The fp16 inputs and the fp32 ``attn_softmax_l1_norm`` come from the
numpy port of the upstream pytest harness, generated once on CPU so both engines read identical
bytes; the planner schedule is created by the real upstream metadata entry on the reference side
and replayed hash-checked on both ends.
"""
import importlib
import inspect
import os
import sys
from pathlib import Path

import numpy as np

from common.artifacts import digest, read_json, save_inputs, write_json
from sli_kl_loss_grad_reference import kl_loss_grad_reference, make_inputs

BOUND = False
N_QUERY_INDEX = 64
N_KEY = 1
D_INDEX = 128
TOPK = 512
CMP_RATIO = 4
TOLERANCE = {"kind": "allclose", "rtol": 5e-3, "atol": 5e-3}

if os.environ.get("GBSA_PAIRED_DEBUG"):
    import json as _json
    _dump = os.environ.get("GBSA_ENV_DUMP", "/tmp/gbsa_env")
    Path(f"{_dump}_{os.getpid()}.json").write_text(
        _json.dumps(dict(os.environ), indent=2), encoding="utf-8")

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


CASES = [
    {"id": "kl-grad-single-batch", "q_lens": [16], "kv_lens": [4], "seed": 20260103},
    {"id": "kl-grad-multi-batch", "q_lens": [128, 16, 8], "kv_lens": [32, 4, 2], "seed": 20260104},
]


def prepare(output):
    """Write the fixed case inputs once so both engines read identical bytes."""
    import torch

    write_json(output / "prepare-runtime.json", check_environment())
    manifest = []
    for case in CASES:
        q_lens, kv_lens = case["q_lens"], case["kv_lens"]
        cmp_residuals = tuple(0 for _ in q_lens)
        inputs = make_inputs(q_lens, kv_lens, N_QUERY_INDEX, N_KEY, D_INDEX, TOPK, CMP_RATIO,
                             cmp_residuals, seed=case["seed"])
        ref = kl_loss_grad_reference(inputs["q"], inputs["k"], inputs["w"], inputs["sparse_indices"],
                                     q_lens, kv_lens, CMP_RATIO, cmp_residuals, attn_l1_scale=0.39)
        tensors = {
            "q": torch.from_numpy(np.array(inputs["q"], copy=True)),
            "k": torch.from_numpy(np.array(inputs["k"], copy=True)),
            "w": torch.from_numpy(np.array(inputs["w"], copy=True)),
            "sparse_indices": torch.from_numpy(np.array(inputs["sparse_indices"], copy=True)),
            "l1_norm": torch.from_numpy(np.array(ref["attn_softmax_l1_norm"], dtype=np.float32, copy=True)),
            "cu_seqlens_q": torch.from_numpy(np.array([0] + list(np.cumsum(q_lens)), dtype=np.int32)),
            "cu_seqlens_k": torch.from_numpy(np.array([0] + list(np.cumsum(kv_lens)), dtype=np.int32)),
            "seqused_q": torch.from_numpy(np.array(q_lens, dtype=np.int32)),
            "seqused_k": torch.from_numpy(np.array(kv_lens, dtype=np.int32)),
            "cmp_residual_k": torch.from_numpy(np.array(cmp_residuals, dtype=np.int32)),
        }
        directory = output / case["id"]
        directory.mkdir()
        manifest.append({"id": case["id"], "group": "atk",
                         "batch_size": len(q_lens), "max_seqlen_q": max(q_lens),
                         "max_seqlen_k": max(kv_lens),
                         "spec": case, "comparison": TOLERANCE,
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
    metadata_fn = module.sparse_lightning_indexer_kl_loss_grad_metadata
    wrapper = importlib.import_module(package + ".ops.attention.sparse_lightning_indexer_kl_loss_grad")
    report = {"api": wrapper.__file__, "binding": "release wrapper module", "cases": []}
    for case in read_json(output / "paired-cases.json"):
        directory = output / case["id"]
        tensors = load_inputs(directory, case["payload"], "torch_npu", torch, device)
        value = metadata_fn(
            N_QUERY_INDEX, N_KEY, D_INDEX, cu_seqlens_q=tensors["cu_seqlens_q"],
            cu_seqlens_k=tensors["cu_seqlens_k"], seqused_q=tensors["seqused_q"],
            seqused_k=tensors["seqused_k"], cmp_residual_k=tensors["cmp_residual_k"],
            batch_size=case["batch_size"], max_seqlen_q=case["max_seqlen_q"],
            max_seqlen_k=case["max_seqlen_k"], topk=TOPK, layout_q="TND", layout_k="TND",
            mask_mode=3, cmp_ratio=CMP_RATIO).cpu().numpy()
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
        raise ValueError("Shared KL-loss-grad schedule metadata changed")
    value = torch.from_numpy(np.load(path, allow_pickle=False).copy())
    return {"metadata": value.to(f"npu:{device}")}


def api(backend, upstream_module):
    if backend == "torch_npu":
        if not upstream_module:
            _bind_reference_package()
        package = upstream_module or "cann_ops_transformer"
        module = importlib.import_module(package + ".ops")
        return module.sparse_lightning_indexer_kl_loss_grad, inspect.getsourcefile(
            module.sparse_lightning_indexer_kl_loss_grad)
    module = importlib.import_module("cann_ops_transformer.ops")
    return module.sparse_lightning_indexer_kl_loss_grad, inspect.getsourcefile(
        module.sparse_lightning_indexer_kl_loss_grad)


def invoke(function, tensors, case, backend, torch_module):
    """Call the unmodified upstream signature and check the output structure."""
    del torch_module  # the framework tensor module is only needed for the call itself
    if backend not in ("torch_npu", "msadapter"):
        raise ValueError("Unknown KL-loss-grad backend")
    if os.environ.get("GBSA_PAIRED_DEBUG"):
        for name, value in tensors.items():
            print(f"DBG invoke {backend} {name}: device={getattr(value, 'device', '?')} "
                  f"type={type(value).__module__}.{type(value).__name__}", flush=True)
    result = function(tensors["q"], tensors["k"], tensors["w"], tensors["sparse_indices"],
                      tensors["l1_norm"], cu_seqlens_q=tensors["cu_seqlens_q"],
                      cu_seqlens_k=tensors["cu_seqlens_k"], seqused_q=tensors["seqused_q"],
                      seqused_k=tensors["seqused_k"], cmp_residual_k=tensors["cmp_residual_k"],
                      metadata=tensors["metadata"], layout_q="TND", layout_k="TND", mask_mode=3,
                      cmp_ratio=CMP_RATIO)
    if not isinstance(result, (tuple, list)) or len(result) != 4:
        raise TypeError("sparse_lightning_indexer_kl_loss_grad must return (dq, dk, dw, softmax_out)")
    return result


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
