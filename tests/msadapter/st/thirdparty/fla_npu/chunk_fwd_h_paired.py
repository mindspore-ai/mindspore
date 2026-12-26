"""chunk_fwd_h upstream ATK generation and public two-framework call binding."""
import importlib
import importlib.metadata
import inspect
from pathlib import Path

from common.artifacts import distribution_info, save_inputs, write_json
import chunk_fwd_h_reference as original


TENSORS = ("k", "w", "u", "g", "gk", "initial_state")
CHUNK_SIZE = 64
HEAD_DIM = 128


def check_environment():
    """Pin generation code and reject any adapter contamination in the CPU worker."""
    pin, _ = original.load_cases()
    return original.check_cpu_environment(pin)


def prepare(output):
    """Use the pinned executor's own input generation once; no CPU golden."""
    import torch
    pin, cases = original.load_cases()
    write_json(output / "prepare-runtime.json", check_environment())
    write_json(output / "upstream.json", pin)
    manifest = []
    for case in cases:
        spec = original.case_spec(case)
        inputs = original.build_inputs(spec, torch.device("cpu"))
        tensors = {name: getattr(inputs, name) for name in TENSORS
                   if getattr(inputs, name) is not None}
        attrs = {"cu_seqlens": list(inputs.cu_seqlens) if inputs.cu_seqlens is not None else None,
                 "chunk_indices": (list(inputs.chunk_indices)
                                   if inputs.chunk_indices is not None else None),
                 "output_final_state": bool(spec.get("output_final_state", False)),
                 "use_exp2": bool(spec.get("use_exp2", False)),
                 "state_v_first": bool(spec.get("state_v_first", False))}
        directory = output / str(case["id"])
        directory.mkdir()
        manifest.append({"id": str(case["id"]), "group": "atk", "attrs": attrs, "atk_case": case,
                         "payload": save_inputs(directory, tensors)})
    write_json(output / "paired-cases.json", manifest)


def api(backend, upstream_module):
    """Bind the public API and record the file that really defines it."""
    package = upstream_module if backend == "torch_npu" and upstream_module else "fla_npu"
    module = importlib.import_module(package + ".ops.ascendc")
    function = module.chunk_fwd_h
    return function, inspect.getfile(function)


def _total_chunks(cu_seqlens, chunk_indices, tokens):
    if chunk_indices is not None:
        return len(chunk_indices) // 2
    if cu_seqlens is None:
        return (tokens + CHUNK_SIZE - 1) // CHUNK_SIZE
    return sum((end - begin + CHUNK_SIZE - 1) // CHUNK_SIZE
               for begin, end in zip(cu_seqlens, cu_seqlens[1:]))


def _state_axes():
    """Both state axes are the fixed K=V=128 head dimension."""
    return (HEAD_DIM, HEAD_DIM)


def invoke(function, tensors, case, backend, torch):
    """Call the unmodified public signature and check the three-output contract."""
    if backend not in ("torch_npu", "msadapter"):
        raise ValueError("Unknown chunk_fwd_h test backend")
    attrs = case["attrs"]
    result = function(tensors["k"], tensors["w"], tensors["u"],
                      g=tensors.get("g"), gk=tensors.get("gk"),
                      initial_state=tensors.get("initial_state"),
                      output_final_state=attrs["output_final_state"], chunk_size=CHUNK_SIZE,
                      save_new_value=True, cu_seqlens=attrs["cu_seqlens"],
                      chunk_indices=attrs["chunk_indices"], use_exp2=attrs["use_exp2"],
                      state_v_first=attrs["state_v_first"])
    if not isinstance(result, tuple) or len(result) != 3:
        raise TypeError("chunk_fwd_h must return (h, v_new, final_state)")
    h, v_new, final_state = result
    if h.dtype != torch.bfloat16 or v_new.dtype != torch.bfloat16:
        raise TypeError("h and v_new must be BF16")
    k_shape = tuple(tensors["k"].shape)
    u_shape = tuple(tensors["u"].shape)
    chunks = _total_chunks(attrs["cu_seqlens"], attrs["chunk_indices"], k_shape[2])
    expected_h = (k_shape[0], chunks, u_shape[1]) + _state_axes()
    if tuple(h.shape) != expected_h:
        raise ValueError("h shape differs from [B, chunks, HV, K, V] with the state_v_first layout")
    if tuple(v_new.shape) != u_shape:
        raise ValueError("v_new shape must match u")
    if attrs["output_final_state"]:
        sequences = len(attrs["cu_seqlens"]) - 1 if attrs["cu_seqlens"] is not None else k_shape[0]
        expected_state = (sequences, u_shape[1]) + _state_axes()
        if final_state is None or tuple(final_state.shape) != expected_state:
            raise ValueError("final_state shape differs from [N, HV, K, V]")
        initial = tensors.get("initial_state")
        expected_dtype = initial.dtype if initial is not None else torch.float32
        if final_state.dtype != expected_dtype:
            raise TypeError("final_state dtype must follow the initial state or default to FP32")
    elif final_state is not None:
        raise ValueError("final_state must be absent when output_final_state is False")
    return result


def upstream_provenance(upstream_module):
    """Record the wheel that actually provides the operator."""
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
