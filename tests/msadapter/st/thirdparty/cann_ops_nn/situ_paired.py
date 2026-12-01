"""SiTU input cases and framework-specific call binding for shared paired tools."""
import importlib
from pathlib import Path

import numpy as np

from common.artifacts import distribution_info, read_json, save_inputs, write_json
import situ_reference as original


def check_environment():
    pin, _ = original.load_cases()
    return original.check_cpu_environment(pin)


def prepare(output):
    """Keep all 90 ATK, 6 network and 24 MS-owned cases without a CPU golden."""
    import torch
    pin, cases = original.load_cases()
    write_json(output / "prepare-runtime.json", check_environment())
    write_json(output / "upstream.json", pin)
    original.prepare(output, pin, cases, cpu_reference=False)
    manifest = read_json(output / "cases.json")
    for case in manifest:
        directory = output / case["id"]
        array = np.load(directory / "input.npy", allow_pickle=False)
        x = torch.from_numpy(array).to(getattr(torch, case["dtype"]))
        case["payload"] = save_inputs(directory, {"x": x})
        if case["group"] == "atk":
            case["atk_case"] = cases[int(case["id"].split("-")[1])]
        else:
            tolerance = {"float16": 1e-3, "bfloat16": 1e-2, "float32": 1e-5}[case["dtype"]]
            case["comparison"] = {"kind": "allclose", "rtol": tolerance, "atol": tolerance}
    write_json(output / "paired-cases.json", manifest)


def api(backend, upstream_module):
    if backend == "torch_npu":
        package = upstream_module or "cann_ops_nn"
        module = importlib.import_module(package)
        wrapper = importlib.import_module(package + ".ops.activation.situ_glu.situ_glu")
        return module.situ_glu, wrapper.__file__
    module = importlib.import_module("cann_ops_nn.ops.activation.situ_glu.situ_glu")
    return module.situ_glu, module.__file__


def invoke(function, tensors, case, backend, torch):
    """Recreate the same views/stream semantics independently in each framework."""
    x = tensors["x"]
    view = case["view"]
    if view == "transpose":
        x = x.transpose(0, 1).contiguous().transpose(0, 1)
        assert not x.is_contiguous()
    elif view == "offset":
        padded = torch.zeros((x.shape[0] + 2, x.shape[1] * 2), dtype=x.dtype,
                             **({"device": x.device} if backend == "torch_npu" else {}))
        padded[1:-1, ::2] = x
        x = padded[1:-1, ::2]
        assert not x.is_contiguous() and x.storage_offset() > 0
    if view == "stream":
        if backend == "torch_npu":
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                result = function(x, **case["attrs"])
        else:
            import mindspore as ms
            stream = ms.runtime.Stream()
            stream.wait_stream(ms.runtime.current_stream())
            with ms.runtime.StreamCtx(stream):
                result = function(x, **case["attrs"])
        stream.synchronize()
    else:
        result = function(x, **case["attrs"])
    if result.dtype != x.dtype:
        raise TypeError("SiTU output dtype differs from input")
    shape = list(x.shape)
    shape[case["attrs"].get("dim", -1)] //= 2
    if tuple(result.shape) != tuple(shape):
        raise ValueError("SiTU output shape differs from its contract")
    return result


def upstream_provenance(upstream_module):
    """Include the original bridge sources and installed vendor wheel identity."""
    name = upstream_module or "cann_ops_nn"
    module = importlib.import_module(name)
    return distribution_info(name, Path(module.__file__).resolve().parent)
