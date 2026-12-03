"""Case matrix and CPU diagnostic reference for block_attention_residuals.

The frozen upstream snapshot ships no ATK JSON and no kernel UT for this
operator; the only fixed test asset is the ACLNN example
``examples/test_aclnn_block_attention_residuals.cpp`` together with the torch
API document. Case 0 therefore reproduces the example's canonical shapes and
attributes (T=2, N=4, H=64, BF16, valid_block_num=-1, need_backward=false,
proj_weight [1,H]); the remaining cases extend that contract over the declared
dtype/shape scope. These cases are MS-owned, not upstream ATK cases, and the
paired acceptance compares them against real torch_npu on the same saved inputs.

The CPU formula follows the upstream torch API document exactly: the value rows
are ``block_res`` then ``partial_block``; RMS is ``1/sqrt(mean(v^2)+eps)``; the
score is ``sum_h(v * inv_rms * norm_weight * proj_weight)``; the fusion uses the
*original* ``v``. It is diagnostic only and never counts as a paired pass.
"""
import numpy as np

DTYPE_TOLERANCE = {"float16": 1e-3, "bfloat16": 1e-2, "float32": 1e-5}
NORM_EPS = 1e-6
VALID_BLOCK_NUM = -1

# (id, dtype, tokens, blocks, hidden, proj_is_2d, view, valid_block_num, norm_eps)
#   case 0 mirrors the frozen upstream ACLNN example. Cases 13-15 add the
#   remaining contract branches the fixed upstream example cannot exercise:
#   the N=100 upper bound, explicit valid_block_num=N, and a non-default norm_eps.
CASES = [
    (0, "bfloat16", 2, 4, 64, True, None, VALID_BLOCK_NUM, NORM_EPS),
    (1, "float16", 2, 4, 64, True, None, VALID_BLOCK_NUM, NORM_EPS),
    (2, "float32", 2, 4, 64, True, None, VALID_BLOCK_NUM, NORM_EPS),
    (3, "float32", 2, 4, 64, False, None, VALID_BLOCK_NUM, NORM_EPS),
    (4, "float16", 2, 1, 16, False, None, VALID_BLOCK_NUM, NORM_EPS),
    (5, "bfloat16", 3, 2, 16, True, None, VALID_BLOCK_NUM, NORM_EPS),
    (6, "float32", 5, 3, 32, False, None, VALID_BLOCK_NUM, NORM_EPS),
    (7, "float16", 1, 2, 16, True, None, VALID_BLOCK_NUM, NORM_EPS),
    (8, "bfloat16", 8, 5, 32, False, None, VALID_BLOCK_NUM, NORM_EPS),
    (9, "float32", 2, 4, 1, False, None, VALID_BLOCK_NUM, NORM_EPS),
    (10, "float16", 6, 4, 64, False, "history_slice", VALID_BLOCK_NUM, NORM_EPS),
    (11, "float32", 7, 2, 48, True, "prefix_slice", VALID_BLOCK_NUM, NORM_EPS),
    (12, "bfloat16", 9, 3, 48, True, "weight_slice", VALID_BLOCK_NUM, NORM_EPS),
    (13, "float32", 2, 100, 16, True, None, VALID_BLOCK_NUM, NORM_EPS),
    (14, "float16", 3, 2, 16, True, None, 2, NORM_EPS),
    (15, "bfloat16", 2, 3, 32, False, None, VALID_BLOCK_NUM, 1.0e-3),
]


def case_count():
    return len(CASES)


def round_low_precision(array, dtype):
    """Round float32 values to the target dtype's exact representable values."""
    if dtype == "bfloat16":
        bits = array.astype(np.float32).view(np.uint32)
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
        return rounded.view(np.float32)
    if dtype == "float16":
        return array.astype(np.float16).astype(np.float32)
    return array.astype(np.float32)


def reference(values, norm_eps=NORM_EPS):
    """Float64 CPU evaluation of the frozen formula; diagnostic only.

    ``norm_eps`` must be the eps the device actually ran with; a case with a
    non-default eps (e.g. 1e-3) would otherwise store a mislabeled diagnostic.
    """
    concatenated = np.concatenate(
        (values["block_res"].astype(np.float64), values["partial_block"].astype(np.float64)[:, None, :]), axis=1)
    inv = 1.0 / np.sqrt((concatenated ** 2).mean(axis=-1, keepdims=True) + np.float64(norm_eps))
    weight = (values["norm_weight"].astype(np.float64)
              * values["proj_weight"].astype(np.float64).reshape(-1))
    score = (concatenated * inv * weight).sum(axis=-1)
    score = score - score.max(axis=-1, keepdims=True)
    probabilities = np.exp(score)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    return (probabilities[..., None] * concatenated).sum(axis=1)


def generate():
    """Deterministic inputs already rounded to each case's dtype."""
    rows = []
    for ident, case_dtype, tokens, blocks, hidden, proj_2d, view, vbn, eps in CASES:
        rng = np.random.default_rng(20261201 + ident)
        block_res = round_low_precision(rng.standard_normal((tokens, blocks, hidden)) * 0.5, case_dtype)
        partial_block = round_low_precision(rng.standard_normal((tokens, hidden)) * 0.5, case_dtype)
        proj_shape = (1, hidden) if proj_2d else (hidden,)
        proj_weight = round_low_precision(rng.standard_normal(proj_shape) * 0.5, case_dtype)
        norm_weight = round_low_precision(rng.standard_normal((hidden,)) * 0.5 + 1.0, case_dtype)
        rows.append({"case": {"id": ident, "group": "atk", "dtype": case_dtype, "tokens": tokens,
                              "blocks": blocks, "hidden": hidden, "proj_2d": proj_2d, "view": view,
                              "norm_eps": eps, "valid_block_num": vbn,
                              "comparison": {"kind": "allclose",
                                             "rtol": DTYPE_TOLERANCE[case_dtype],
                                             "atol": DTYPE_TOLERANCE[case_dtype]}},
                     "values": {"block_res": block_res, "partial_block": partial_block,
                                "proj_weight": proj_weight, "norm_weight": norm_weight}})
    return rows


def torch_dtype(torch, name):
    """Map the declared dtype name to the framework's attribute."""
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]


def prepare(output, save_inputs, write_json):
    """Save every device-side case exactly once and keep the fixed manifest."""
    import torch
    manifest = []
    for row in generate():
        case = row["case"]
        # The shared worker resolves every case directory as str(case["id"]).
        directory = output / str(case["id"])
        directory.mkdir(parents=True, exist_ok=True)
        dtype = torch_dtype(torch, case["dtype"])
        tensors = {name: torch.from_numpy(np.ascontiguousarray(array)).to(dtype)
                   for name, array in row["values"].items()}
        case["payload"] = save_inputs(directory, tensors)
        np.save(directory / "cpu-reference.npy", reference(row["values"], case["norm_eps"]))
        manifest.append(case)
    write_json(output / "paired-cases.json", manifest)
    return manifest
