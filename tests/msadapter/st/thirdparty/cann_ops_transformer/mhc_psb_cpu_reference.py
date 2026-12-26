"""CPU-only reference producer for the MhcPreSinkhornBackward diagnostic.

Runs in an isolated REAL-CPU-PyTorch process (never the MSAdapter interpreter)
so the pinned upstream generator and golden see their own torch.

It emits TWO cases from the same saved NPZ payloads:
  * ``B2_S128_N4_C256_example`` — the pinned generator's unit-scale random weights,
    which make the Sinkhorn/softmax gradient path ill-conditioned; device and
    real torch_npu agree with each other but drift from the frozen CPU golden.
  * ``mhc_psb_scaled`` — the same shapes with small deterministic coefficients,
    a well-conditioned case the CPU golden tracks closely.

Both are diagnostics. Neither is the paired accuracy baseline.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

NAMES = ("grad_hin", "grad_h_post", "grad_h_res", "x", "phi", "alpha", "bias",
         "h_pre", "hc_before_norm", "inv_rms", "sum_out", "norm_out")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _golden_tensors(golden, arrays, hc_eps):
    from ml_dtypes import bfloat16 as np_bfloat16

    inputs = []
    for name in NAMES:
        array = arrays[name]
        inputs.append(array.view(np_bfloat16) if name in ("grad_hin", "x") else array)
    cpu = golden.mhc_pre_sinkhorn_backward_golden(*inputs, hc_eps=hc_eps)
    return {f"grad_{i}": np.asarray(v).astype(np.float32) for i, v in enumerate(cpu)}


def _scaled_arrays(rng, batch, seq_len, experts, channels, dtype):
    """A deterministic, well-conditioned forward-consistent case."""
    import torch

    n = experts
    hm = n * n + 2 * n
    x = torch.from_numpy((rng.standard_normal((batch, seq_len, n, channels)) * 0.05).astype(np.float32))
    phi = torch.from_numpy((rng.standard_normal((hm, n * channels)) * 0.02).astype(np.float32))
    alpha = torch.tensor([0.1, -0.15, 0.2], dtype=torch.float32)
    bias = torch.from_numpy((rng.standard_normal(hm) * 0.05).astype(np.float32))
    xflat = x.reshape(batch, seq_len, n * channels)
    hcbn = xflat @ phi.T + bias
    inv_rms = torch.rsqrt(xflat.square().mean(-1, keepdim=True) + 1e-6)
    nf = hcbn * inv_rms
    zres = (nf[..., 2 * n:] * alpha[2] + bias[2 * n:]).reshape(batch, seq_len, n, n)
    comb = torch.exp(zres - zres.max(-1, keepdim=True).values)
    sums, norms = [], []
    for it in range(20):
        row = comb.sum(-1, keepdim=True)
        comb = (comb / row + 1e-6) if it == 0 else (comb / (row + 1e-6))
        norms.append(comb)
        sums.append(row[..., 0] + 1e-6)
        col = comb.sum(-2, keepdim=True)
        comb = comb / (col + 1e-6)
        sums.append(col[..., 0, :] + 1e-6)
        norms.append(comb)
    h_pre = torch.sigmoid(nf[..., :n] * alpha[0] + bias[:n]) + 1e-6
    grad_hin = torch.from_numpy((rng.standard_normal((batch, seq_len, channels)) * 0.05).astype(np.float32)).to(dtype)
    grad_h_post = torch.from_numpy((rng.standard_normal((batch, seq_len, n)) * 0.05).astype(np.float32))
    grad_h_res = torch.from_numpy((rng.standard_normal((batch, seq_len, n, n)) * 0.05).astype(np.float32))
    tensors = {
        "grad_hin": grad_hin.to(dtype), "grad_h_post": grad_h_post, "grad_h_res": grad_h_res,
        "x": x.to(dtype), "phi": phi, "alpha": alpha, "bias": bias,
        "h_pre": h_pre, "hc_before_norm": hcbn, "inv_rms": inv_rms,
        "sum_out": torch.stack(sums).to(torch.float32), "norm_out": torch.stack(norms).to(torch.float32),
    }
    return tensors


def main(out_dir):
    import torch

    here = Path(__file__).resolve().parent
    golden = _load(here / "upstream" / "mhc_pre_sinkhorn_backward" / "golden.py", "mhc_psb_golden")
    reference = _load(here / "mhc_psb_reference.py", "mhc_psb_reference_cpu")
    out = Path(out_dir)

    for case_id, row in ((r["id"], r) for r in reference.generate_cases()
                         if r["id"] in ("B2_S128_N4_C256_example",)):
        arrays = {name: (v.view(torch.uint16).numpy() if str(v.dtype) == "torch.bfloat16" else v.numpy())
                  for name, v in row["tensors"].items()}
        np.savez(out / f"{case_id}-inputs.npz", **arrays)
        np.savez(out / f"{case_id}-golden.npz", **_golden_tensors(golden, arrays, row["hc_eps"]))

    rng = np.random.default_rng(20261203)
    scaled = _scaled_arrays(rng, 2, 128, 4, 256, torch.bfloat16)
    scaled_arrays = {name: (v.view(torch.uint16).numpy() if str(v.dtype) == "torch.bfloat16" else v.numpy())
                     for name, v in scaled.items()}
    np.savez(out / "mhc_psb_scaled-inputs.npz", **scaled_arrays)
    np.savez(out / "mhc_psb_scaled-golden.npz", **_golden_tensors(golden, scaled_arrays, 1e-6))


if __name__ == "__main__":
    main(sys.argv[1])
