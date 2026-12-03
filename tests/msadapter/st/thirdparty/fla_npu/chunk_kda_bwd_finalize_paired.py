"""Bwd-finalize upstream ATK generation plus explicit MS-owned extra cases."""
import copy
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np

from common.artifacts import distribution_info, digest, save_inputs, write_json


PIN = Path(__file__).with_name("upstream.json")
SOURCE = Path(__file__).parent / "upstream" / "chunk_kda_bwd_finalize"

REQUIRED = ("q", "k", "v", "gk", "raw_g", "beta", "a_log", "dt_bias", "akk", "v_new",
            "h", "dh", "dv_scan", "d_aqk", "dq_raw")
# Optional inputs occupy their own archive slots before the attrs; the mapped
# int64 metadata placeholders are replaced by the executor with canonical lists.
OPTIONAL = ("q_rstd", "k_rstd", "cu_seqlens", "chunk_indices")
# The upstream archive lists inputs first, then attrs, then the test controls.
INPUTS = REQUIRED + OPTIONAL
ATTRS = ("scale", "lower_bound", "chunk_size", "safe_gate", "use_gate_in_kernel", "use_exp2",
         "state_v_first", "use_beta_sigmoid_in_kernel", "allow_neg_eigval", "output_layout")
# The upstream ATK executor consumes these controls and turns them into canonical
# host metadata and the optional rstd pair; they are not public parameters.
CONTROLS = ("with_rstd", "is_varlen", "explicit_chunk_indices")
PUBLIC_ATTRS = ATTRS + ("cu_seqlens", "chunk_indices")
# Tensor dtype contract of this operator, read by the extra-case generator.
BF16_TENSORS = ("q", "k", "v", "v_new", "dv_scan", "h", "dh", "akk")
FP32_TENSORS = ("gk", "d_aqk", "dq_raw", "a_log", "dt_bias")


def load_pin():
    """Validate the vendored upstream assets before importing their code."""
    pin = json.loads(PIN.read_text(encoding="utf-8"))
    entry = pin["chunk_kda_bwd_finalize"]
    for relative, expected in entry["files"].items():
        if digest(SOURCE / relative) != expected:
            raise ValueError(f"Upstream asset differs from upstream.json: {relative}")
    return pin, entry


def _executor_module(entry):
    spec = importlib.util.spec_from_file_location("bwd_finalize_upstream_executor", SOURCE / entry["executor"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_environment():
    """Pin the generation environment and reject adapter contamination."""
    import atk
    import torch

    pin, _ = load_pin()
    if any(name in sys.modules for name in ("mindspore", "msadapter", "torch_npu")):
        raise RuntimeError("Reference process imported an adapter or NPU backend")
    versions = {name: importlib.metadata.version(name) for name in pin["cpu_versions"]}
    if versions != pin["cpu_versions"]:
        raise ValueError(f"Reference environment differs: {versions}")
    root = Path(atk.__file__).parent
    for relative, expected in pin["atk_files"].items():
        if digest(root / relative) != expected:
            raise ValueError(f"ATK source differs: {root / relative}")
    if torch.Tensor.__module__ != "torch":
        raise RuntimeError("Reference requires the pinned real PyTorch")
    return {"versions": versions, "torch": torch.__file__, "atk": atk.__file__, "python": sys.executable}


def _bf16(values):
    """Round FP32 to BF16 by value so both NPU ends start from identical bits."""
    bits = np.array(values, np.float32, copy=True).view(np.uint32)
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(np.float32)


def _canonical(tokens):
    cu = [0, 0, tokens // 2, tokens]
    indices = [entry for seq, (begin, end) in enumerate(zip(cu, cu[1:]))
               for chunk in range((end - begin + 63) // 64) for entry in (seq, chunk)]
    return cu, indices


def extra_specs():
    """MS-owned coverage: four layouts, chunk tails, varlen and both gate dtypes."""
    specs = []
    for layout in ("BNSD", "BSND", "NTD", "TND"):
        for tokens in (1, 63, 64, 65):
            for beta_dtype, raw_dtype in (("bf16", "fp32"), ("fp32", "bf16")):
                specs.append((layout, tokens, beta_dtype, raw_dtype, False, False, "none"))
    for layout in ("NTD", "TND"):
        specs.append((layout, 129, "bf16", "fp32", True, True, "none"))
        specs.append((layout, 129, "fp32", "bf16", True, False, "none"))
    # A2/A3 support the fused beta-sigmoid backward; allow_neg_eigval requires it.
    for mode in ("sigmoid", "neg_eigval"):
        for layout in ("BNSD", "TND"):
            specs.append((layout, 64, "fp32", "fp32", False, False, mode))
    return specs


def make_extra(index, spec):
    """Build one case with explicit dtypes; no dtype is inferred from a name."""
    layout, tokens, beta_dtype, raw_dtype, varlen, with_rstd, gate_mode = spec
    rng = np.random.default_rng(20261201 + index)

    def fp32(shape):
        """A genuine FP32 payload; only BF16 tensors go through _bf16."""
        return (rng.standard_normal(shape) * 0.5).astype(np.float32)

    rank3 = layout in ("NTD", "TND")
    heads = 2
    batch = 1 if (rank3 or varlen) else 2
    cu, indices = _canonical(tokens) if varlen else (None, None)
    chunks = (sum((end - begin + 63) // 64 for begin, end in zip(cu, cu[1:])) if varlen
              else (tokens + 63) // 64)
    q_shape = [heads, tokens, 128] if rank3 else [batch, heads, tokens, 128]
    low_shape = q_shape[:-1] + [64]
    state_shape = [chunks, heads, 128, 128] if rank3 else [batch, chunks, heads, 128, 128]
    arrays = {}
    for name in ("q", "k", "v", "v_new", "dv_scan"):
        arrays[name] = _bf16(rng.standard_normal(q_shape) * 0.5)
    arrays["gk"] = fp32(q_shape)
    arrays["dq_raw"] = fp32(q_shape)
    arrays["raw_g"] = _bf16(rng.standard_normal(q_shape) * 0.5) if raw_dtype == "bf16" else fp32(q_shape)
    arrays["beta"] = _bf16(rng.standard_normal(q_shape[:-1]) * 0.5) if beta_dtype == "bf16" \
        else fp32(q_shape[:-1])
    arrays["akk"] = _bf16(rng.standard_normal(low_shape) * 0.5)
    arrays["d_aqk"] = fp32(low_shape)
    arrays["a_log"] = fp32((heads,))
    arrays["dt_bias"] = fp32((heads, 128))
    for name in ("h", "dh"):
        arrays[name] = _bf16(rng.standard_normal(state_shape) * 0.1)
    if with_rstd:
        rstd = fp32(q_shape[:-1])
        arrays["q_rstd"] = rstd
        arrays["k_rstd"] = rstd.copy()
    # beta-sigmoid keeps beta FP32 (the saved effective beta); neg-eigval builds on it.
    attrs = {"scale": 0.125, "lower_bound": -5.0, "chunk_size": 64, "safe_gate": True,
             "use_gate_in_kernel": True, "use_exp2": True, "state_v_first": False,
             "use_beta_sigmoid_in_kernel": gate_mode != "none",
             "allow_neg_eigval": gate_mode == "neg_eigval",
             "output_layout": layout, "cu_seqlens": cu, "chunk_indices": indices}
    return arrays, attrs


def _json_attr(value):
    """Attrs must be JSON-native: the upstream ATK args carry NumPy scalars."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.reshape(-1).tolist()
    if isinstance(value, (list, tuple)):
        return [_json_attr(item) for item in value]
    raise TypeError(f"unsupported attr type {type(value).__name__}")


def _declared_bf16(name, spec):
    """The operator's dtype contract for one extra-case tensor."""
    _, _, beta_dtype, raw_dtype, _, _, _ = spec
    if name == "beta":
        return beta_dtype == "bf16"
    if name == "raw_g":
        return raw_dtype == "bf16"
    if name in ("q_rstd", "k_rstd"):
        return False  # FP32 per the upstream contract
    return name in BF16_TENSORS


def prepare(output):
    """Keep the fixed upstream ATK set and add explicit MS-owned extra cases."""
    import torch
    from atk.case_generator.utils.plugins_register import init_registry
    from atk.tasks.dataset.base_dataset import OpsDataset

    _, entry = load_pin()
    write_json(output / "prepare-runtime.json", check_environment())
    write_json(output / "upstream.json", load_pin()[0])
    init_registry()
    executor = _executor_module(entry)
    cases = json.loads((SOURCE / entry["cases"]).read_text(encoding="utf-8"))
    manifest = []
    order = INPUTS + ATTRS + CONTROLS
    for case in cases:
        data = next(OpsDataset([copy.deepcopy(case)], case["id"]))
        if len(data.args) != len(order):
            raise ValueError(f"Unexpected generated arguments for {case['id']}: {len(data.args)}")
        kwargs = dict(zip(order, data.args))
        # Reuse the upstream executor's own module-level preprocessing instead of
        # instantiating its BaseApi subclass (which needs an ATK task_result).
        # This is exactly what FunctionApi.init_by_input_data does.
        executor.prepare_metadata(kwargs, kwargs["q"].shape[-2])
        if not kwargs.pop("with_rstd"):
            kwargs["q_rstd"] = kwargs["k_rstd"] = None
        tensors = {name: kwargs[name] for name in REQUIRED}
        for name in ("q_rstd", "k_rstd"):
            if kwargs.get(name) is not None:
                tensors[name] = kwargs[name]
        attrs = {name: _json_attr(kwargs.get(name)) for name in PUBLIC_ATTRS}
        case_dir = output / str(case["id"])
        case_dir.mkdir()
        payload = save_inputs(case_dir, tensors)
        write_json(case_dir / "attrs.json", attrs)
        manifest.append({"id": str(case["id"]), "group": "atk", "attrs": attrs, "payload": payload,
                         "atk_case": case})
    for index, spec in enumerate(extra_specs()):
        arrays, attrs = make_extra(index, spec)
        # arrays hold BF16-rounded or genuine FP32 values, but both are stored as
        # float32; the torch tensor must carry the operator's declared dtype.
        tensors = {}
        for name, value in arrays.items():
            dtype = torch.bfloat16 if _declared_bf16(name, spec) else torch.float32
            tensor = torch.from_numpy(np.ascontiguousarray(value))
            tensors[name] = tensor.to(dtype) if tensor.dtype != dtype else tensor
        case_id = "extra-" + str(index)
        case_dir = output / case_id
        case_dir.mkdir()
        payload = save_inputs(case_dir, tensors)
        write_json(case_dir / "attrs.json", attrs)
        # ATK's CaseConfig.id is an int; the manifest keeps the unique string
        # directory/id, while the comparator receives an integer case id.
        atk_case = {"id": index, "name": "chunk_kda_bwd_finalize",
                    "standard": {"acc": "mixed_tolerance_bm"}}
        manifest.append({"id": case_id, "group": "extra", "attrs": attrs, "payload": payload,
                         "atk_case": atk_case})
    if os.environ.get("MSA_THIRDPARTY_TEST_CHIP") == "A5":
        for case in manifest:
            if case["attrs"]["use_beta_sigmoid_in_kernel"]:
                case["expect_error"] = {"type": "RuntimeError", "match": "use_beta_sigmoid_in_kernel=true"}
    write_json(output / "paired-cases.json", manifest)


def api(backend, upstream_module):
    """Bind the public API from the package this worker actually imported."""
    package = upstream_module if backend == "torch_npu" and upstream_module else "fla_npu"
    module = importlib.import_module(package + ".ops.ascendc")
    function = module.chunk_kda_bwd_finalize
    return function, inspect.getfile(function)


def invoke(function, tensors, case, backend, torch):
    """Call the unmodified public signature and check the seven-output contract."""
    if backend not in ("torch_npu", "msadapter"):
        raise ValueError("Unknown bwd-finalize test backend")
    kwargs = dict(tensors)
    kwargs.update(case["attrs"])
    result = function(**kwargs)
    if not isinstance(result, (tuple, list)) or len(result) != 7:
        raise TypeError("bwd finalize must return seven gradients")
    q_shape = list(tensors["q"].shape)
    layout = case["attrs"]["output_layout"]
    rank3 = len(q_shape) == 3
    first = 0 if rank3 else 1
    token = list(q_shape)
    if layout in ("BSND", "TND"):
        token[first], token[first + 1] = token[first + 1], token[first]
    qkv = token if layout in ("BSND", "TND") else q_shape
    expected = [tuple(qkv), tuple(qkv), tuple(qkv), tuple(token[:-1]), tuple(token),
                tuple(tensors["a_log"].shape), tuple(tensors["dt_bias"].shape)]
    actual = [tuple(value.shape) for value in result]
    if actual != expected:
        raise ValueError(f"gradient shapes {actual} differ from {expected}")
    expected_dtypes = (torch.bfloat16, torch.bfloat16, torch.bfloat16, tensors["beta"].dtype,
                       tensors["raw_g"].dtype, torch.float32, torch.float32)
    if tuple(value.dtype for value in result) != expected_dtypes:
        raise TypeError(f"gradient dtypes differ: {[str(v.dtype) for v in result]}")
    return tuple(result)


def upstream_provenance(upstream_module):
    """Record the wheel and its real Python/ABI launcher sources."""
    module = importlib.import_module(upstream_module or "fla_npu")
    installed = []
    for name in ("flash-linear-attention-npu-a2", "flash-linear-attention-npu-a3",
                 "flash-linear-attention-npu-a5"):
        try:
            importlib.metadata.distribution(name)
            installed.append(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    if len(installed) != 1:
        raise ValueError("Expected exactly one installed FLA NPU chip distribution")
    return distribution_info(installed[0], Path(module.__file__).resolve().parent)
