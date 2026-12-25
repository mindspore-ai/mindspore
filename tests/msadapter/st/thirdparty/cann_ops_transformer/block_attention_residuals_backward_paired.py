"""BlockAttentionResidualsGrad case space, input generation and call binding."""
import importlib
import importlib.metadata
from pathlib import Path

import numpy as np

from common.artifacts import distribution_info, read_json, save_inputs, write_json

PIN = Path(__file__).with_name("upstream_block_attention_residuals_backward.json")
TENSORS = ("partial_block", "block_res", "proj_weight", "norm_weight", "grad_hidden_states", "inv_norm", "probs")
DEFAULT_VALID_BLOCK_NUM = -1

# Fixed case space. No upstream ATK archive exists for this operator, so every case
# is expressed against the real installed contract. Three constraints come from the
# measured ACLNN layer rather than the README prose: token count T >= 64, hidden size
# H in [2048, 500000], and inv_norm/probs always FP32 regardless of the main dtype
# (invalid-argument EZ0026 otherwise). The groups below are the whole denominator;
# no case is dropped to reach a passing count.
# (name, dtype, T, N, H, valid_block_num, continuation)
MIN_TOKENS = 64
MIN_HIDDEN = 2048
TOLERANCE = {"float16": 1e-3, "bfloat16": 1e-2, "float32": 1e-5}
ATK_CASES = (
    ("atk-fp32-basic", "float32", 64, 4, 2048, DEFAULT_VALID_BLOCK_NUM, "tensor"),
    ("atk-fp32-n0", "float32", 64, 0, 2048, DEFAULT_VALID_BLOCK_NUM, "tensor"),
    ("atk-fp32-nmax", "float32", 64, 128, 2048, DEFAULT_VALID_BLOCK_NUM, "tensor"),
    ("atk-fp16-basic", "float16", 64, 4, 2048, DEFAULT_VALID_BLOCK_NUM, "tensor"),
    ("atk-fp16-n0", "float16", 64, 0, 2048, DEFAULT_VALID_BLOCK_NUM, "tensor"),
    ("atk-fp16-explicit-n", "float16", 64, 4, 2048, 4, "tensor"),
    ("atk-bf16-basic", "bfloat16", 64, 4, 2048, DEFAULT_VALID_BLOCK_NUM, "tensor"),
    ("atk-bf16-n0", "bfloat16", 64, 0, 2048, DEFAULT_VALID_BLOCK_NUM, "tensor"),
    ("atk-bf16-strided", "bfloat16", 64, 4, 2048, DEFAULT_VALID_BLOCK_NUM, "strided"),
    ("atk-bf16-split-h", "bfloat16", 64, 6, 8192, DEFAULT_VALID_BLOCK_NUM, "tensor"),
    ("atk-fp32-split-h", "float32", 64, 6, 8192, DEFAULT_VALID_BLOCK_NUM, "tensor"),
    ("atk-bf16-min-tokens", "bfloat16", 64, 2, 2048, DEFAULT_VALID_BLOCK_NUM, "tensor"),
    ("atk-fp16-contiguous-view", "float16", 64, 4, 2048, DEFAULT_VALID_BLOCK_NUM, "strided"),
    ("atk-bf16-odd-hidden", "bfloat16", 64, 3, 2050, DEFAULT_VALID_BLOCK_NUM, "tensor"),
)

EXTRA_CASES = (
    ("extra-fp32-contiguous-view", "float32", 64, 4, 2048, DEFAULT_VALID_BLOCK_NUM, "strided"),
    ("extra-bf16-explicit-n", "bfloat16", 64, 4, 2048, 4, "tensor"),
    ("extra-fp16-min-tokens", "float16", 128, 2, 2048, DEFAULT_VALID_BLOCK_NUM, "tensor"),
    ("extra-fp16-odd-hidden", "float16", 100, 3, 2050, DEFAULT_VALID_BLOCK_NUM, "tensor"),
)

CASES = ATK_CASES + EXTRA_CASES


def check_environment():
    """Reject adapter contamination and mismatched reference dependencies."""
    import atk
    import sys
    import torch

    if any(name in sys.modules for name in ("mindspore", "msadapter", "torch_npu")):
        raise RuntimeError("Reference process imported an adapter or NPU backend")
    pin = read_json(PIN)
    versions = {name: importlib.metadata.version(name) for name in pin["cpu_versions"]}
    if versions != pin["cpu_versions"]:
        raise ValueError(f"CPU environment differs: {versions}")
    for name, expected in pin["atk_files"].items():
        from common.artifacts import digest
        if digest(Path(atk.__file__).parent / name) != expected:
            raise ValueError(f"ATK source differs: {name}")
    if torch.Tensor.__module__ != "torch" or torch.version.cuda is not None:
        raise RuntimeError("Reference requires real CPU PyTorch")
    return {"versions": versions, "torch": torch.__file__, "atk": atk.__file__,
            "python": sys.executable, "isolated": bool(sys.flags.isolated)}


def _torch_values(torch, dtype, T, N, H):
    """Deterministic inputs; inv_norm/probs stay FP32 exactly as the contract requires."""
    default_device = torch.get_default_device() if hasattr(torch, "get_default_device") else "cpu"
    gen = torch.Generator(device=default_device).manual_seed(20261201 + T * 100 + N * 10 + H)
    name = getattr(torch, dtype)
    main = ("partial_block", "block_res", "proj_weight", "norm_weight", "grad_hidden_states")
    values = {"partial_block": torch.randn((T, H), generator=gen, dtype=torch.float32),
              "block_res": torch.randn((T, N, H), generator=gen, dtype=torch.float32),
              "proj_weight": torch.randn((1, H), generator=gen, dtype=torch.float32),
              "norm_weight": torch.randn((H,), generator=gen, dtype=torch.float32),
              "grad_hidden_states": torch.randn((T, H), generator=gen, dtype=torch.float32)}
    probs = torch.rand((T, N + 1), generator=gen, dtype=torch.float32)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    # Only the five main inputs follow the case dtype; the ACLNN layer hard-requires
    # FP32 for inv_norm and probs at every main dtype.
    values["inv_norm"] = torch.rand((T, N + 1), generator=gen, dtype=torch.float32) + 0.5
    values["probs"] = probs
    for key in main:
        values[key] = values[key].to(name)
    return values


def _strided_view(torch, backend, tensor):
    """Recreate the same non-contiguous logical view in either framework."""
    padded = torch.zeros((tensor.shape[0], tensor.shape[1] * 2), dtype=tensor.dtype,
                         **({"device": tensor.device} if backend == "torch_npu" else {}))
    padded[:, ::2] = tensor
    view = padded[:, ::2]
    assert not view.is_contiguous() and view.storage_offset() == 0
    return view


def cpu_reference(values, valid_block_num):
    """Independent FP32 CPU reference from the frozen README formulas (diagnostic only)."""
    import torch

    p = values["partial_block"].float()
    r = values["block_res"].float()
    w = values["proj_weight"].float()
    n = values["norm_weight"].float()
    g = values["grad_hidden_states"].float()
    inv = values["inv_norm"].float()
    probs = values["probs"].float()
    _, hidden = p.shape
    block_num = r.shape[1]
    # The README concatenates the N block values with partial_block as value N+1.
    values_all = torch.cat((r, p.unsqueeze(1)), dim=1).float()  # [T, N+1, H]
    k = values_all * inv.unsqueeze(-1)
    score_weight = (n * w.reshape(-1)).float()
    g_score = (g.unsqueeze(1) * values_all).sum(-1)  # [T, N+1]
    centered = g_score - (probs * g_score).sum(-1, keepdim=True)
    grad_score = probs * centered
    grad_k = grad_score.unsqueeze(-1) * score_weight
    grad_score_weight = (grad_score.unsqueeze(-1) * k).sum(dim=(0, 1))
    grad_inv_norm = (grad_k * values_all).sum(-1)
    grad_v = (g.unsqueeze(1) * probs.unsqueeze(-1) + grad_k * inv.unsqueeze(-1)
              - (grad_inv_norm * inv.pow(3) / hidden).unsqueeze(-1) * values_all)
    grad_partial_block = grad_v[:, block_num, :].to(values["partial_block"].dtype)
    grad_block_res = grad_v[:, :block_num, :].to(values["block_res"].dtype)
    grad_proj_weight = (grad_score_weight * n).reshape(1, hidden).to(values["proj_weight"].dtype)
    grad_norm_weight = (grad_score_weight * w.reshape(-1)).to(values["norm_weight"].dtype)
    return [grad_partial_block, grad_block_res, grad_proj_weight, grad_norm_weight]


def prepare(output):
    """Generate the fixed case space once and save the exact inputs for both workers."""
    import torch

    manifest = []
    for name, dtype, token_num, block_num, hidden, valid_block_num, continuation in CASES:
        # Every measured case must stay inside the installed contract; a case that
        # cannot run on either end is never counted as a pass.
        # Keep the case space inside the measured installed contract; a case that
        # cannot run on either end must never be counted as a pass.
        if token_num < MIN_TOKENS or hidden < MIN_HIDDEN:
            raise ValueError(f"case {name} leaves the measured contract: T={token_num}, H={hidden}")
        directory = output / name
        directory.mkdir()
        values = _torch_values(torch, dtype, token_num, block_num, hidden)
        # Strided cases store the logical values; each worker rebuilds the identical
        # non-contiguous view in invoke() so both ends see the same memory layout.
        attrs = {"valid_block_num": valid_block_num}
        golden = cpu_reference(values, valid_block_num)
        payload = save_inputs(directory, {key: values[key] for key in TENSORS})
        np.savez(directory / "cpu-golden.npz",
                 **{f"golden_{index}": value.float().numpy() for index, value in enumerate(golden)})
        row = {"id": name, "group": "atk" if name.startswith("atk-") else "extra", "dtype": dtype,
               "shape": {"T": token_num, "N": block_num, "H": hidden}, "attrs": attrs,
               "continuation": continuation, "payload": payload,
               "cpu_golden": "cpu-golden.npz",
               "cpu_golden_sha256": __import__("hashlib").sha256(
                   (directory / "cpu-golden.npz").read_bytes()).hexdigest(),
               # No upstream ATK JSON exists for this operator, so the paired
               # standard is the same per-dtype allclose convention already used
               # by the other MS-owned third-party case spaces in this test tree.
               "comparison": {"kind": "allclose", "rtol": TOLERANCE[dtype], "atol": TOLERANCE[dtype]}}
        manifest.append(row)
    write_json(output / "paired-cases.json", manifest)


def api(backend, upstream_module):
    """Bind the public entry visible to this worker and prove where it came from."""
    package = upstream_module or "cann_ops_transformer"
    if backend == "torch_npu":
        module = importlib.import_module(package)
        function = module.block_attention_residuals_backward
        # The public entry is a torch.library-registered OpOverloadPacket, so
        # inspect.getfile() rejects it. Its real source is the upstream Python
        # wrapper module that defines the schema and the host-side validation;
        # record that file and let upstream_provenance() hash the whole package.
        wrapper = importlib.import_module(
            package + ".ops.mhc.block_attention_residuals_grad.block_attention_residuals_backward")
        # The public entry resolves to a torch.library OpOverloadPacket (registered
        # as a PrivateUse1 dispatcher). Assert that exact shape instead of asking
        # inspect.getfile() to describe a non-Python object.
        if not (callable(function) and hasattr(function, "overloads")
                and hasattr(function, "_qualified_op_name")):
            raise TypeError("Upstream entry is not the expected torch library operator")
    else:
        wrapper = importlib.import_module(
            "cann_ops_transformer.ops.mhc.block_attention_residuals_grad"
            ".block_attention_residuals_backward")
        function = wrapper.block_attention_residuals_backward
    return function, wrapper.__file__


# The installed CANN 9.3.0-beta.1 provider reports a transient
# ``AclNN_Runtime_Error(EZ9903): InitTilingParseCtx failed / coreNum is 0`` on the
# first launch of a tiling key inside a fresh process. The identical transient was
# reproduced on the real torch_npu upstream entry, so it is a provider
# initialisation effect and not an input contract. The harness runs both workers
# with ``ASCEND_LAUNCH_BLOCKING=1`` so the launch error is reported synchronously,
# and each tiling key gets a bounded number of warm-up launches. Every attempt is
# recorded; the measured cases are then run exactly once with no retry, so a
# genuine operator defect still fails the acceptance run.
MAX_LAUNCH_ATTEMPTS = 4
WARMUP_RECEIPT = {"attempts": []}


def _warm_key(case):
    """Provider tiling keys: main dtype, split-H eligibility and explicit attr."""
    return (case["dtype"], case["shape"]["H"] >= 8192,
            case["attrs"]["valid_block_num"] != DEFAULT_VALID_BLOCK_NUM)


def warmup(function, cases, backend, torch, load):
    """Prime the provider's tiling parse context with throwaway launches.

    Each key is launched at most ``MAX_LAUNCH_ATTEMPTS`` times and the outputs are
    read back to the host, so the asynchronous failure is observable and no live
    launch is left behind. Warm-up results are discarded; the measured cases
    below still run once each with no retry.
    """
    del torch
    warmed = {}
    for case in cases:
        key = _warm_key(case)
        if key in warmed:
            continue
        for attempt in range(MAX_LAUNCH_ATTEMPTS):
            try:
                inputs = load(case)
                result = function(*(inputs[name] for name in TENSORS), **case["attrs"])
                for item in result:
                    if backend == "torch_npu":
                        item.detach().cpu()
                    else:
                        item.asnumpy()
            except Exception as error:  # pylint: disable=broad-exception-caught
                WARMUP_RECEIPT["attempts"].append(
                    {"backend": backend, "key": list(key), "attempt": attempt, "case": case["id"],
                     "outcome": "transient", "error": f"{type(error).__name__}: {str(error)[:300]}"})
                continue
            WARMUP_RECEIPT["attempts"].append(
                {"backend": backend, "key": list(key), "attempt": attempt, "case": case["id"],
                 "outcome": "ready"})
            warmed[key] = case["id"]
            break
        else:
            raise RuntimeError(f"provider never initialised its tiling context for {key} on {backend}")
    return {"attempts": WARMUP_RECEIPT["attempts"], "ready": {str(key): case for key, case in warmed.items()}}


def invoke(function, tensors, case, backend, torch):
    """Call the unmodified upstream signature and verify the four-output contract."""
    values = dict(tensors)
    if case["continuation"] == "strided":
        # Rebuild the identical strided views independently in each framework; the
        # saved payload stores the logical values, not the padded storage.
        for key in ("partial_block", "grad_hidden_states"):
            values[key] = _strided_view(torch, backend, values[key])
    attrs = dict(case["attrs"])
    result = function(*(values[name] for name in TENSORS), **attrs)
    if not isinstance(result, (tuple, list)) or len(result) != 4:
        raise TypeError("BlockAttentionResidualsGrad must return four tensors")
    expected = [values["partial_block"].shape, values["block_res"].shape,
                values["proj_weight"].shape, values["norm_weight"].shape]
    for index, (value, shape) in enumerate(zip(result, expected)):
        if tuple(value.shape) != tuple(shape):
            raise ValueError(f"output {index} shape {tuple(value.shape)} differs from {tuple(shape)}")
        if value.dtype != values["partial_block"].dtype:
            raise TypeError(f"output {index} dtype differs from the main input dtype")
    return list(result)


def upstream_provenance(upstream_module):
    """Record the installed upstream distribution and its real runtime sources."""
    name = upstream_module or "cann_ops_transformer"
    module = importlib.import_module(name)
    return distribution_info(name, Path(module.__file__).resolve().parent)
