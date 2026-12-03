"""Pinned MhcPreSinkhornBackward cases, generated on the real torch_npu end.

The A2 acceptance inputs are produced by the fixed upstream generator
(mhc/mhc_pre_sinkhorn_backward/tests/assets/input.py, copied verbatim) and the
documented A2 shape envelope. Nothing here imports an adapter: the CPU worker
only reads hashes/metadata, and the torch_npu worker runs the real upstream
operator to obtain h_pre/hc_before_norm/inv_rms/sum_out/norm_out.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

PIN = Path(__file__).with_name("upstream_mhc_pre_sinkhorn_backward.json")
SOURCE = Path(__file__).parent / "upstream" / "mhc_pre_sinkhorn_backward"

# Channel widths come from the operator's own documented examples and the MHC
# Sinkhorn shape families; both are legal A2 values (C % 128 == 0).
CHANNELS = (256, 4096, 7168)
SINKHORN_ITERS = 20


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_pin():
    """Verify every copied upstream asset before it is used as an input source."""
    pin = json.loads(PIN.read_text(encoding="utf-8"))
    for name, expected in pin["files"].items():
        if digest(SOURCE / name) != expected:
            raise ValueError(f"Upstream asset differs: {name}")
    return pin


def load_generator():
    """Load the verbatim upstream input generator without importing an adapter."""
    pin = load_pin()
    path = SOURCE / pin["generator"]
    spec = importlib.util.spec_from_file_location("mhc_psb_upstream_input", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["mhc_psb_upstream_input"] = module
    spec.loader.exec_module(module)
    return module


def case_matrix():
    """Fix the A2 groups: one group per legal channel width, both dtypes and tails.

    A2 accepts only BSND rank-4 with N == 4, so N is pinned to 4 and C stays
    divisible by 128. Each channel width carries several (B, S) pairs, including
    S values that are not multiples of a tiling block, so the tail path is
    exercised alongside full blocks. ``c256`` includes the documented aclnn
    example (B=2, S=128, N=4, C=256).
    """
    matrix = {
        "c256": [("B2_S128_N4_C256_example", 2, 128, 4, 256, "bfloat16"),
                 ("B1_S3_N4_C256_tail", 1, 3, 4, 256, "float16")],
        "c4096": [("B1_S1_N4_C4096", 1, 1, 4, 4096, "float16"),
                  ("B1_S7_N4_C4096_tail", 1, 7, 4, 4096, "float16"),
                  ("B2_S64_N4_C4096", 2, 64, 4, 4096, "bfloat16"),
                  ("B2_S127_N4_C4096_tail", 2, 127, 4, 4096, "bfloat16"),
                  ("B1_S128_N4_C4096", 1, 128, 4, 4096, "float16")],
        "c7168": [("B1_S1_N4_C7168", 1, 1, 4, 7168, "bfloat16"),
                  ("B1_S17_N4_C7168_tail", 1, 17, 4, 7168, "bfloat16"),
                  ("B2_S64_N4_C7168", 2, 64, 4, 7168, "float16"),
                  ("B2_S128_N4_C7168", 2, 128, 4, 7168, "float16"),
                  ("B1_S33_N4_C7168_tail", 1, 33, 4, 7168, "bfloat16")],
    }
    return matrix


def case_ids():
    return [entry[0] for group in case_matrix().values() for entry in group]


def generate_cases():
    """Run the upstream generator once per case and return real torch tensors."""
    import torch

    generator = load_generator()
    rows = []
    for group, entries in case_matrix().items():
        for name, batch, seq_len, experts, channels, dtype_name in entries:
            dtype = getattr(torch, dtype_name)
            grad_hin = torch.empty((batch, seq_len, channels), dtype=dtype)
            grad_h_post = torch.empty((batch, seq_len, experts), dtype=torch.float32)
            grad_h_res = torch.empty((batch, seq_len, experts, experts), dtype=torch.float32)
            x = torch.empty((batch, seq_len, experts, channels), dtype=dtype)
            phi = torch.empty((experts * experts + 2 * experts, experts * channels), dtype=torch.float32)
            alpha = torch.empty((3,), dtype=torch.float32)
            bias = torch.empty((experts * experts + 2 * experts,), dtype=torch.float32)
            h_pre = torch.empty((batch, seq_len, experts), dtype=torch.float32)
            hc_before_norm = torch.empty((batch, seq_len, experts * experts + 2 * experts), dtype=torch.float32)
            inv_rms = torch.empty((batch, seq_len, 1), dtype=torch.float32)
            sum_out = torch.empty((SINKHORN_ITERS * 2, batch, seq_len, experts), dtype=torch.float32)
            norm_out = torch.empty((SINKHORN_ITERS * 2, batch, seq_len, experts, experts), dtype=torch.float32)
            outputs = generator.mhc_pre_sinkhorn_backward_input(
                grad_hin, grad_h_post, grad_h_res, x, phi, alpha, bias, h_pre, hc_before_norm,
                inv_rms, sum_out, norm_out, 1e-6,
                torch.empty_like(x), torch.empty_like(phi), torch.empty_like(alpha), torch.empty_like(bias),
            )
            # The generator fills its arguments in place and returns the same
            # context; take the tensors back from the returned sequence.
            grad_hin, grad_h_post, grad_h_res, x, phi, alpha, bias, h_pre, hc_before_norm, inv_rms, sum_out, \
                norm_out = outputs[:12]
            rows.append({"id": name, "group": group, "dtype": dtype_name,
                         "tensors": {"grad_hin": grad_hin, "grad_h_post": grad_h_post, "grad_h_res": grad_h_res,
                                     "x": x, "phi": phi, "alpha": alpha, "bias": bias, "h_pre": h_pre,
                                     "hc_before_norm": hc_before_norm, "inv_rms": inv_rms, "sum_out": sum_out,
                                     "norm_out": norm_out}, "hc_eps": 1e-6})
    return rows


def case_metadata():
    """Static case identity shared by the adapter manifest and the CPU worker."""
    rows = []
    for group, entries in case_matrix().items():
        for name, batch, seq_len, experts, channels, dtype_name in entries:
            rows.append({
                "id": f"{group}-{name}",
                "group": group,
                "dtype": dtype_name,
                "shape": [batch, seq_len, experts, channels],
                "experts": experts,
                "channels": channels,
                "hc_eps": 1e-6,
            })
    return rows
