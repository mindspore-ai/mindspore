"""Read and expand the vendored upstream case matrix without executing it.

The upstream LightningIndexer V2 metadata coverage lives in the copied
``upstream/metadata/test_lightning_indexer_v2_stc.py``. That module calls
``torch.npu.get_device_properties()`` at import time, so it cannot be imported
in the CPU-only prepare phase. Its entries are static literals, so they are
parsed instead of executed; every value and the upstream ``itertools.product``
expansion are preserved verbatim.
"""

from ast import literal_eval
import ast
import itertools
from pathlib import Path


VENDORED = Path(__file__).with_name("upstream") / "metadata" / "test_lightning_indexer_v2_stc.py"

# The META_* entries exercise the scheduling inputs this operator consumes.
CASE_PREFIX = "META"

# Upstream parameterisations expanded per group (test_lightning_indexer_v2_stc.py).
PARAMETERS = (
    "batch_size",
    "q_seq",
    "k_seq",
    "q_t_size",
    "k_t_size",
    "q_head_num",
    "k_head_num",
    "head_dim",
    "block_size",
    "block_num",
    "qk_dtype",
    "cu_seqlens_q",
    "cu_seqlens_k",
    "seqused_q",
    "seqused_k",
    "cmp_residual_k",
    "output_idx_offset",
    "layout_q",
    "layout_k",
    "topk",
    "mask_mode",
    "query_datarange",
    "key_datarange",
    "weights_datarange",
    "cmp_ratio",
    "return_value",
    "max_seqlen_q",
)


class _Dynamic:
    def __repr__(self):
        return "<dynamic>"


_DYNAMIC = _Dynamic()


def _value(node):
    """Evaluate a static literal, or return the dynamic sentinel.

    ``torch.float16``-style attributes appear in the upstream matrix as dtype
    selectors. They are kept as an opaque marker so list lengths (which drive the
    combinatorics) stay exact without importing torch.
    """
    if isinstance(node, ast.Attribute):
        return ("dtype", node.attr)
    if isinstance(node, ast.List):
        return [_value(element) for element in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_value(element) for element in node.elts)
    try:
        return literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        return _DYNAMIC


def _dict(node):
    """Turn a dict literal (possibly with ``**BASE``) into plain Python values."""
    if not isinstance(node, ast.Dict):
        raise ValueError(f"expected a dict literal, got {type(node).__name__}")
    result = {}
    for key, value in zip(node.keys, node.values):
        if key is None:
            continue
        try:
            name = literal_eval(key)
        except (ValueError, TypeError, SyntaxError):
            continue
        if not isinstance(name, str):
            continue
        parsed = _value(value)
        if parsed is not _DYNAMIC:
            result[name] = parsed
    return result


def load_groups():
    """Return ordered (group_name, merged case dict) pairs from the vendored module."""
    tree = ast.parse(VENDORED.read_text(encoding="utf-8"), filename=str(VENDORED))
    assignments = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            assignments[node.targets[0].id] = node.value
    base = _dict(assignments["BASE"])
    cases_node = assignments["TestCases"]
    if not isinstance(cases_node, ast.Dict):
        raise ValueError("vendored upstream TestCases is not a dict literal")
    groups = []
    for key, value in zip(cases_node.keys, cases_node.values):
        name = literal_eval(key)
        if not isinstance(name, str) or not name.startswith(CASE_PREFIX):
            continue
        merged = dict(base)
        merged.update(_dict(value))
        groups.append((name, merged))
    return groups


def expand(name, case):
    """Expand one group exactly as the upstream parametrize does."""
    values = []
    for field in PARAMETERS:
        if field not in case:
            raise ValueError(f"vendored group {name} lacks parameter {field}")
        values.append(case[field])
    combinations = []
    total = 1
    for value in values:
        total *= len(value)
    for index, combo in enumerate(itertools.product(*values), start=1):
        parameters = dict(zip(PARAMETERS, combo))
        suffix = "" if total == 1 else f"_{index:03d}"
        combinations.append((f"{name}{suffix}", parameters))
    return combinations


def metadata_arguments(case):
    """Mirror the upstream metadata argument derivation for one combination.

    ``lightning_indexer_v2_golden.build_liv2_metadata_input`` and
    ``npu_preprocess.build_metadata_arguments`` define these rules; the same
    values are reproduced here instead of importing the attention golden.
    """
    layout_q = case["layout_q"]
    layout_k = case["layout_k"]
    max_seqlen_q = case["q_seq"] if layout_q == "BSND" else case["max_seqlen_q"]
    if layout_k == "TND":
        if case["seqused_k"] is not None:
            max_seqlen_k = max(case["seqused_k"])
        else:
            offsets = case["cu_seqlens_k"]
            max_seqlen_k = max(offsets[index + 1] - offsets[index] for index in range(len(offsets) - 1))
    elif layout_k == "PA_BBND":
        max_seqlen_k = max(case["seqused_k"])
    else:
        max_seqlen_k = case["k_seq"]
    cmp_residual_k = case["cmp_residual_k"] if case["mask_mode"] == 3 and case["cmp_ratio"] != 1 else None
    return {
        "num_heads_q": case["q_head_num"],
        "num_heads_k": case["k_head_num"],
        "head_dim": case["head_dim"],
        "topk": case["topk"],
        "cu_seqlens_q": case["cu_seqlens_q"],
        "cu_seqlens_k": case["cu_seqlens_k"],
        "seqused_q": case["seqused_q"],
        "seqused_k": case["seqused_k"],
        "cmp_residual_k": cmp_residual_k,
        "batch_size": case["batch_size"],
        "max_seqlen_q": max_seqlen_q,
        "max_seqlen_k": max_seqlen_k,
        "layout_q": layout_q,
        "layout_k": layout_k,
        "mask_mode": case["mask_mode"],
        "cmp_ratio": case["cmp_ratio"],
    }


def load_combinations():
    """Every (case_id, metadata arguments) pair in the fixed upstream denominator."""
    combinations = []
    for name, case in load_groups():
        for case_id, parameters in expand(name, case):
            combinations.append({"id": case_id, "group": name, "arguments": metadata_arguments(parameters)})
    return combinations
