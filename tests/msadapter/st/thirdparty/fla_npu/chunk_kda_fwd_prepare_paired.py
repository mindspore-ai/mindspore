"""chunk_kda_fwd_prepare upstream ATK generation and public call binding."""
import importlib
import importlib.metadata
import inspect
from pathlib import Path
from types import SimpleNamespace

from common.artifacts import distribution_info, save_inputs, write_json
import chunk_kda_fwd_prepare_reference as original


TENSORS = ("q", "k", "v", "g", "beta", "a_log", "dt_bias")


def check_environment():
    """Pin generation code and reject adapter contamination in the CPU worker."""
    pin, _ = original.load_cases()
    return original.check_cpu_environment(pin)


def prepare(output):
    """Use the pinned executor's own input generation once; no CPU golden."""
    pin, cases = original.load_cases()
    write_json(output / "prepare-runtime.json", check_environment())
    write_json(output / "upstream.json", pin)
    manifest = []
    for case in cases:
        inputs = original.build_inputs(case)
        attrs = original.case_attrs(inputs, case)
        tensors = {name: getattr(inputs, name) for name in TENSORS
                   if getattr(inputs, name) is not None}
        directory = output / str(case["id"])
        directory.mkdir()
        manifest.append({"id": str(case["id"]), "group": "atk", "attrs": attrs, "atk_case": case,
                         "payload": save_inputs(directory, tensors)})
    write_json(output / "paired-cases.json", manifest)


def api(backend, upstream_module):
    """Bind the public API and record the file that really defines it."""
    package = upstream_module if backend == "torch_npu" and upstream_module else "fla_npu"
    module = importlib.import_module(package + ".ops.ascendc")
    function = module.chunk_kda_fwd_prepare
    return function, inspect.getfile(function)


def invoke(function, tensors, case, backend, torch):
    """Call the unmodified public signature and check the thirteen-slot contract."""
    if backend not in ("torch_npu", "msadapter"):
        raise ValueError("Unknown chunk_kda_fwd_prepare test backend")
    attrs = case["attrs"]
    result = function(tensors["q"], tensors["k"], tensors["v"], tensors["g"], tensors["beta"],
                      attrs["scale"], chunk_size=attrs["chunk_size"], layout=attrs["layout"],
                      cu_seqlens=attrs["cu_seqlens"], chunk_indices=attrs["chunk_indices"],
                      safe_gate=attrs["safe_gate"], lower_bound=attrs["lower_bound"],
                      use_gate_in_kernel=attrs["use_gate_in_kernel"],
                      A_log=tensors.get("a_log"), dt_bias=tensors.get("dt_bias"),
                      epsilon=attrs["epsilon"],
                      use_qk_l2norm_in_kernel=attrs["use_qk_l2norm_in_kernel"],
                      use_beta_sigmoid_in_kernel=attrs["use_beta_sigmoid_in_kernel"],
                      allow_neg_eigval=attrs["allow_neg_eigval"], use_exp2=attrs["use_exp2"],
                      backward_mode=attrs["backward_mode"])
    inputs = SimpleNamespace(q=tensors["q"], v=tensors["v"])
    original.validate_contract(result, inputs, attrs, torch, check_dtype=True)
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
