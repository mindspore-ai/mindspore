"""GenericBlockSparseAttention input cases and framework call binding for the shared paired runner.

Cases follow the build-verified forward recipe (CANN 9.3.0-beta.1, Ascend 950DT): ``TND``
query + ``PA_BBND`` paged KV with page size == ``block_shape[1]``, ``layout_sparse_pattern=4``,
``mask_mode=1`` causal, planner metadata pre-computed by the real upstream metadata entry,
int64 ``cu_seqlens_q`` and int32 ``seqused_kv``. The same recipe is the operator's own ST
matrix, so paired coverage exercises exactly the configuration the PR documents as runnable.

Two case groups, both generated here (there is no upstream ATK case set for this operator):

- ``selfbuilt``: both frameworks replay one saved upstream planner schedule per case, so any
  divergence can only come from the engines. The skip-block case selects only blocks 0 and 2
  (head 0) or 1 and 3 (head 1) out of at least three visible blocks, with inflated values on
  the skipped blocks, so a kernel that ignores the sparse selection cannot agree.
- ``selfbuilt_msplan``: the torch side replays the upstream cache while the MS side plans
  live with its own metadata entry on the same saved inputs; the native contract treats the
  metadata as opaque, so only the final attention outputs are compared.

Attention outputs are compared at the operator's documented 2e-2 gate; bitwise agreement and
the true max abs error are recorded per output.
"""
import importlib
import inspect
import os
from pathlib import Path

import numpy as np

from common.artifacts import digest, read_json, save_inputs, write_json
from metadata_paired import bind_reference_package

# The pytest parent's MindSpore session leaks MS_DEV_DISABLE_AUTO_H2D=1 into the
# runner's child environment (msadapter imports set it after the C library has
# already latched the flag). With auto host-to-device disabled at library load,
# the shared-input .to(npu) moves fail the mixed-device dispatch check, so the
# child must start from the same fresh state as a standalone MindSpore process.
os.environ.pop("MS_DEV_DISABLE_AUTO_H2D", None)

_BOUND = False
HEAD_DIM = 128
BLOCK_Y = 128
TOLERANCE = {"kind": "allclose", "rtol": 2e-2, "atol": 2e-2}


def _bind_reference_package(backend):
    """Bind the release upstream package once per process.

    metadata_paired's guard re-resolves module paths; once the release package
    is imported from our reference root, rebinding must simply be a no-op.
    """
    global _BOUND
    if backend == "torch_npu" and not _BOUND:
        bind_reference_package(backend)
        _BOUND = True

CASES = [
    {"id": "paged-causal-single", "q_lens": [24], "kv_lens": [48],
     "num_heads": 1, "num_kv_heads": 1, "seed": 7},
    {"id": "paged-causal-two-batch", "q_lens": [24, 40], "kv_lens": [48, 56],
     "num_heads": 1, "num_kv_heads": 1, "seed": 11},
    {"id": "paged-causal-gqa", "q_lens": [32], "kv_lens": [64],
     "num_heads": 2, "num_kv_heads": 1, "seed": 13},
    {"id": "paged-causal-gqa-wide", "q_lens": [16, 24], "kv_lens": [64, 80],
     "num_heads": 4, "num_kv_heads": 2, "seed": 17},
    {"id": "paged-causal-multi-page", "q_lens": [24, 40], "kv_lens": [160, 136],
     "num_heads": 2, "num_kv_heads": 1, "seed": 23},
    {"id": "paged-causal-skip-blocks", "q_lens": [64, 64], "kv_lens": [512, 448],
     "num_heads": 2, "num_kv_heads": 2, "seed": 29, "skip_blocks": True},
]

# Independent-planner evidence: the MS side plans with its own metadata entry instead of
# replaying the upstream cache; the torch side keeps the shared upstream plan.
MSPLAN_CASES = [
    {"id": "paged-causal-msplan-single", "q_lens": [24], "kv_lens": [48],
     "num_heads": 1, "num_kv_heads": 1, "seed": 31, "group": "selfbuilt_msplan"},
    {"id": "paged-causal-msplan-two-batch", "q_lens": [24, 40], "kv_lens": [48, 56],
     "num_heads": 2, "num_kv_heads": 1, "seed": 37, "group": "selfbuilt_msplan"},
]


def check_environment():
    """Declare the provider both engines must load for a valid paired baseline."""
    return {"baseline": "installed cann_ops_transformer Python package and CANN component ACLNN"}


def _paged_arrays(q_lens, kv_lens, num_heads, num_kv_heads, head_dim, block_y, seed=7, skip_blocks=False):
    """Materialize one case's CPU arrays; shared by both engines byte-for-byte.

    Mirrors the operator ST's ``_paged_case`` builder: the KV cache holds
    ``ceilDiv(kv_len, block_y)`` pages of ``block_y`` slots per batch, zero-padded beyond
    the real length; token t of batch b lives at ``k_page[page_of(t), t % block_y, head, :]``
    with the page table mapping pages in order. The plan selects, per query token, every KV
    block intersecting the causal window of the paged history. With ``skip_blocks`` every
    row with at least three visible blocks keeps only blocks 0 and 2 (KV head 0) or 1 and 3
    (KV head 1), and the value rows of the first four blocks are inflated twenty-fold, so a
    kernel that ignores the sparse selection diverges from the reference unmistakably.
    """
    rng = np.random.default_rng(seed)
    total_q = sum(q_lens)
    pages_per_batch = [(kv + block_y - 1) // block_y for kv in kv_lens]
    num_blocks = sum(pages_per_batch)
    j = max(pages_per_batch)
    idx = np.full((num_kv_heads, total_q, j), -1, dtype=np.int32)
    cnt = np.zeros((num_kv_heads, total_q), dtype=np.int32)
    kv_dense = rng.standard_normal((sum(kv_lens), num_kv_heads, head_dim)).astype(np.float16)
    v_dense = rng.standard_normal((sum(kv_lens), num_kv_heads, head_dim)).astype(np.float16)
    if skip_blocks:
        for b, kv_len in enumerate(kv_lens):
            kv_offset = sum(kv_lens[:b])
            for block in range(min(4, (kv_len + block_y - 1) // block_y)):
                first = block * block_y
                v_dense[kv_offset + first:min(first + block_y, kv_len)] *= 20.0
    page_kv = np.zeros((num_blocks, block_y, num_kv_heads, head_dim), dtype=np.float16)
    page_v = np.zeros((num_blocks, block_y, num_kv_heads, head_dim), dtype=np.float16)
    page_cursor = 0
    kv_cursor = 0
    for b, (q_len, kv_len) in enumerate(zip(q_lens, kv_lens)):
        history = kv_len - q_len
        q_begin = sum(q_lens[:b])
        for slot in range(pages_per_batch[b]):
            tokens = min(kv_len - slot * block_y, block_y)
            page_kv[page_cursor + slot, :tokens, :, :] = kv_dense[kv_cursor + slot * block_y:
                                                                  kv_cursor + slot * block_y + tokens]
            page_v[page_cursor + slot, :tokens, :, :] = v_dense[kv_cursor + slot * block_y:
                                                                kv_cursor + slot * block_y + tokens]
        for t in range(q_len):
            visible = history + t + 1
            blocks = min((visible + block_y - 1) // block_y, j)
            global_q = q_begin + t
            for kv_h in range(num_kv_heads):
                idx[kv_h, global_q, :blocks] = range(blocks)
                cnt[kv_h, global_q] = blocks
        if skip_blocks:
            for t in range(q_len):
                visible = history + t + 1
                if (visible + block_y - 1) // block_y < 3:
                    continue
                global_q = q_begin + t
                for kv_h in range(num_kv_heads):
                    chosen = (0, 2) if kv_h % 2 == 0 else (1, 3)
                    idx[kv_h, global_q, :len(chosen)] = chosen
                    idx[kv_h, global_q, len(chosen):] = -1
                    cnt[kv_h, global_q] = len(chosen)
        page_cursor += pages_per_batch[b]
        kv_cursor += kv_len
    cu = np.array([0] + list(np.cumsum(q_lens)), dtype=np.int64)
    seq_kv = np.array(kv_lens, dtype=np.int32)
    max_pages = max(pages_per_batch)
    table_rows = []
    offset = 0
    for count in pages_per_batch:
        row = list(range(offset, offset + count)) + [0] * (max_pages - count)
        table_rows.append(row)
        offset += count
    table = np.array(table_rows, dtype=np.int32)
    q = rng.standard_normal((total_q, num_heads, head_dim)).astype(np.float16)
    return {"q": q, "k_page": page_kv, "v_page": page_v, "idx": idx, "cnt": cnt,
            "cu_seqlens_q": cu, "seqused_kv": seq_kv, "block_table": table}


def prepare(output):
    """Write the fixed case inputs once so both engines read identical bytes."""
    import torch

    write_json(output / "prepare-runtime.json", check_environment())
    manifest = []
    for case in CASES + MSPLAN_CASES:
        arrays = _paged_arrays(case["q_lens"], case["kv_lens"], case["num_heads"],
                               case["num_kv_heads"], HEAD_DIM, BLOCK_Y, case["seed"],
                               case.get("skip_blocks", False))
        tensors = {name: torch.from_numpy(np.array(array, copy=True))
                   for name, array in arrays.items()}
        directory = output / case["id"]
        directory.mkdir()
        manifest.append({"id": case["id"], "group": case.get("group", "selfbuilt"),
                         "total_q": sum(case["q_lens"]),
                         "num_heads": case["num_heads"], "num_kv_heads": case["num_kv_heads"],
                         "block_shape": [1, BLOCK_Y], "softmax_scale": HEAD_DIM ** -0.5,
                         "max_seqlen_q": max(case["q_lens"]), "max_seqlen_kv": max(case["kv_lens"]),
                         "spec": case, "comparison": TOLERANCE,
                         "payload": save_inputs(directory, tensors)})
    write_json(output / "paired-cases.json", manifest)


def build_forward_cache(output, upstream_module=""):
    """Save genuine upstream schedule plans once instead of manufacturing zeros."""
    import torch
    importlib.import_module("torch_npu")
    if not upstream_module:
        _bind_reference_package("torch_npu")
    from common.artifacts import load_inputs
    device = int(os.environ.get("DEVICE_ID", "0"))
    torch.npu.set_device(device)
    package = upstream_module or "cann_ops_transformer"
    module = importlib.import_module(package + ".ops")
    metadata_fn = module.generic_block_sparse_attention_metadata
    # The release package rebinds its entries to torch.ops packets whose NPU
    # dispatch lands in this wrapper module; the file is the provenance record.
    wrapper = importlib.import_module(package + ".ops.attention.generic_block_sparse_attention")
    report = {"api": wrapper.__file__,
              "binding": "torch.ops PrivateUse1 kernel over the release wrapper", "cases": []}
    for case in read_json(output / "paired-cases.json"):
        directory = output / case["id"]
        tensors = load_inputs(directory, case["payload"], "torch_npu", torch, device)
        value = metadata_fn(
            tensors["idx"], tensors["cnt"], case["num_heads"], case["num_kv_heads"], HEAD_DIM,
            case["block_shape"], cu_seqlens_q=tensors["cu_seqlens_q"],
            seqused_kv=tensors["seqused_kv"], max_seqlen_q=case["max_seqlen_q"],
            max_seqlen_kv=case["max_seqlen_kv"], layout_kv="PA_BBND", mask_mode=1).cpu().numpy()
        np.save(directory / "metadata.npy", value)
        report["cases"].append({"id": case["id"], "sha256": digest(directory / "metadata.npy"),
                                "shape": list(value.shape)})
    write_json(output / "metadata-cache.json", report)


def extend_inputs(directory, case, backend, torch, device):
    """Add the schedule plan: shared upstream replay, or live MS planning for msplan cases."""
    if case.get("group") == "selfbuilt_msplan" and backend == "msadapter":
        # Independent-planner evidence: plan on the MS side with its own metadata entry
        # over the same saved inputs. The native contract treats the metadata as opaque,
        # so the paired comparison judges the final attention outputs only.
        from common.artifacts import load_inputs

        from cann_ops_transformer import generic_block_sparse_attention_metadata

        tensors = load_inputs(directory, case["payload"], backend, torch, device)
        return {"metadata": generic_block_sparse_attention_metadata(
            tensors["idx"], tensors["cnt"], case["num_heads"], case["num_kv_heads"], HEAD_DIM,
            case["block_shape"], cu_seqlens_q=tensors["cu_seqlens_q"],
            seqused_kv=tensors["seqused_kv"], max_seqlen_q=case["max_seqlen_q"],
            max_seqlen_kv=case["max_seqlen_kv"], layout_kv="PA_BBND", mask_mode=1)}
    from common.artifacts import read_json
    records = read_json(directory.parent / "metadata-cache.json")["cases"]
    record = next(row for row in records if row["id"] == case["id"])
    path = directory / "metadata.npy"
    if digest(path) != record["sha256"]:
        raise ValueError("Shared GBSA schedule metadata changed")
    value = torch.from_numpy(np.load(path, allow_pickle=False).copy())
    moved = value.to(f"npu:{device}")
    if os.environ.get("GBSA_PAIRED_DEBUG"):
        print(f"DBG extend metadata: raw_device={getattr(value, 'device', '?')} "
              f"moved_device={getattr(moved, 'device', '?')}", flush=True)
    return {"metadata": moved}


def api(backend, upstream_module):
    if backend == "torch_npu":
        if not upstream_module:
            _bind_reference_package("torch_npu")
        package = upstream_module or "cann_ops_transformer"
        module = importlib.import_module(package + ".ops")
        wrapper = importlib.import_module(package + ".ops.attention.generic_block_sparse_attention")
        # The release entry is a torch.ops packet; the wrapper module defining
        # its PrivateUse1 dispatch is the meaningful provenance record.
        return module.generic_block_sparse_attention, wrapper.__file__
    module = importlib.import_module("cann_ops_transformer.ops")
    return module.generic_block_sparse_attention, inspect.getsourcefile(
        module.generic_block_sparse_attention)


def invoke(function, tensors, case, backend, torch_module):
    """Call the unmodified upstream signature and check the output structure."""
    del torch_module  # the framework tensor module is only needed for the call itself
    if backend not in ("torch_npu", "msadapter"):
        raise ValueError("Unknown GBSA backend")
    if os.environ.get("GBSA_PAIRED_DEBUG"):
        for name, value in tensors.items():
            print(f"DBG invoke {backend} {name}: device={getattr(value, 'device', '?')} "
                  f"type={type(value).__module__}.{type(value).__name__}", flush=True)
    result = function(tensors["q"], tensors["k_page"], tensors["v_page"], tensors["idx"],
                      tensors["cnt"], case["block_shape"], metadata=tensors["metadata"],
                      cu_seqlens_q=tensors["cu_seqlens_q"], seqused_kv=tensors["seqused_kv"],
                      block_table=tensors["block_table"], layout_kv="PA_BBND",
                      softmax_scale=case["softmax_scale"], mask_mode=1)
    if not isinstance(result, (tuple, list)) or len(result) != 2:
        raise TypeError("generic_block_sparse_attention must return (attention, softmax_lse)")
    attn, lse = result
    if tuple(attn.shape) != (case["total_q"], case["num_heads"], HEAD_DIM):
        raise ValueError(f"attention output shape {tuple(attn.shape)} differs from the plan")
    if int(lse.numel()) != 0:
        raise ValueError("softmax_lse must be empty when return_softmax_lse is not requested")
    return attn, lse


def upstream_provenance(upstream_module):
    """Record the installed upstream distribution and every runtime source file."""
    if not upstream_module:
        _bind_reference_package("torch_npu")
    name = upstream_module or "cann_ops_transformer"
    module = importlib.import_module(name)
    package = Path(module.__file__).resolve().parent
    from common.artifacts import distribution_info
    try:
        return distribution_info(name, package)
    except Exception:  # pylint: disable=broad-except
        # The release package ships without interpreter-visible dist-info (the
        # renamed CANN site-packages directory has no RECORD on this path), so
        # hash the runtime files directly and pin the exact code both sides ran.
        record = {"name": name, "version": None, "direct_url": None, "files": {}}
        for path in sorted(package.rglob("*")):
            if path.is_file() and path.suffix in (".py", ".cpp", ".h", ".so"):
                record["files"][str(path)] = digest(path)
        if not record["files"]:
            raise ValueError("Upstream package does not identify any runtime files")
        return record
