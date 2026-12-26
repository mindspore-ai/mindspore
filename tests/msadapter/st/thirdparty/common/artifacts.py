"""Lossless tensor payloads, output structure and artifact integrity."""
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    """Hash artifacts without loading large files in memory."""
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def write_json(path, value):
    """Write readable metadata outside the source tree."""
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    """Read metadata written by the same temporary test run."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def tensor_array(value, backend):
    """Keep native dtype; BF16 is an uninterpreted uint16 payload."""
    dtype = str(value.dtype).rsplit(".", maxsplit=1)[-1]
    if backend == "torch_npu":
        import torch
        cpu = value.detach().cpu().contiguous()
        array = cpu.view(torch.uint16).numpy() if dtype == "bfloat16" else cpu.numpy()
    else:
        import mindspore as ms
        dtype = next(name for name in ("float16", "bfloat16", "float32", "float64",
                     "int8", "uint8", "int16", "uint16", "int32", "int64", "bool")
                     if value.dtype == getattr(ms, name))
        array = value.view(ms.uint16).asnumpy() if dtype == "bfloat16" else value.asnumpy()
    return np.asarray(array), dtype


def save_inputs(directory, tensors):
    """Serialize real CPU PyTorch inputs once for both workers."""
    arrays, metadata = {}, {}
    for name, tensor in tensors.items():
        array, dtype = tensor_array(tensor, "torch_npu")
        arrays[name] = array
        metadata[name] = {"dtype": dtype, "shape": list(tensor.shape)}
    path = directory / "tensors.npz"
    np.savez(path, **arrays)
    return {"tensors": metadata, "sha256": digest(path)}


def load_inputs(directory, metadata, backend, torch, device):
    """Verify the shared input payload before reconstructing device tensors."""
    path = directory / "tensors.npz"
    if digest(path) != metadata["sha256"]:
        raise ValueError(f"Input payload changed: {path}")
    result = {}
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != set(metadata["tensors"]):
            raise ValueError("Input tensor names differ")
        for name, spec in metadata["tensors"].items():
            array = arrays[name]
            dtype = spec["dtype"]
            if list(array.shape) != spec["shape"]:
                raise ValueError(f"Input shape differs: {name}")
            if backend == "torch_npu":
                tensor = torch.from_numpy(array.copy())
                if dtype == "bfloat16":
                    if array.dtype != np.uint16:
                        raise TypeError("BF16 inputs require uint16 payloads")
                    tensor = tensor.view(torch.bfloat16)
                elif tensor.dtype != getattr(torch, dtype):
                    raise TypeError(f"Input dtype differs: {name}")
                tensor = tensor.to(f"npu:{device}")
            else:
                if dtype == "bfloat16":
                    if array.dtype != np.uint16:
                        raise TypeError("BF16 inputs require uint16 payloads")
                    tensor = torch.tensor(array, dtype=torch.uint16).view(torch.bfloat16)
                else:
                    if array.dtype != np.dtype(dtype):
                        raise TypeError(f"Input dtype differs: {name}")
                    tensor = torch.tensor(array, dtype=getattr(torch, dtype))
            result[name] = tensor
    return result


def save_outputs(directory, value, backend):
    """Use ATK .pt saving on the real side and raw NPZ on the adapter side."""
    directory.mkdir(parents=True, exist_ok=False)
    metadata, arrays = [], {}

    def visit(item):
        if isinstance(item, (tuple, list)):
            return {"kind": type(item).__name__, "items": [visit(child) for child in item]}
        if isinstance(item, dict):
            if not all(isinstance(key, str) for key in item):
                raise TypeError("Output dictionaries require string keys")
            return {"kind": "dict", "items": {key: visit(child) for key, child in item.items()}}
        if item is None or isinstance(item, (bool, int, float, str)):
            return {"kind": "scalar", "type": type(item).__name__, "value": item}
        index = len(metadata)
        array, dtype = tensor_array(item, backend)
        key = f"output_{index}"
        row = {"key": key, "dtype": dtype, "shape": list(array.shape)}
        if backend == "torch_npu":
            from atk.common.utils import torch_save_safe
            path = directory / (key + ".pt")
            torch_save_safe(item.detach().cpu(), str(path))
            row.update(file=path.name, sha256=digest(path))
        else:
            arrays[key] = array
        metadata.append(row)
        return {"kind": "tensor", "index": index}

    tree = visit(value)
    if arrays:
        path = directory / "outputs.npz"
        np.savez(path, **arrays)
    write_json(directory / "outputs.json", {"structure": tree, "tensors": metadata,
               "npz_sha256": digest(directory / "outputs.npz") if arrays else None})


def read_outputs(directory, backend):
    """Decode both formats in an isolated real CPU PyTorch comparison process."""
    import torch
    from atk.common.utils import torch_load_safe
    meta = read_json(directory / "outputs.json")
    tensors = []
    if backend == "msadapter" and meta["tensors"]:
        path = directory / "outputs.npz"
        if digest(path) != meta["npz_sha256"]:
            raise ValueError("Output NPZ changed")
    for row in meta["tensors"]:
        if backend == "torch_npu":
            path = directory / row["file"]
            if digest(path) != row["sha256"]:
                raise ValueError("Reference output changed")
            tensor = torch_load_safe(str(path))
            if tensor.device.type != "cpu":
                raise ValueError("Reference outputs must be saved on CPU")
        else:
            with np.load(directory / "outputs.npz", allow_pickle=False) as arrays:
                array = arrays[row["key"]].copy()
            tensor = torch.from_numpy(array)
            if row["dtype"] == "bfloat16":
                if array.dtype != np.uint16:
                    raise TypeError("BF16 output payload must be uint16")
                tensor = tensor.view(torch.bfloat16)
        if list(tensor.shape) != row["shape"] or tensor.dtype != getattr(torch, row["dtype"]):
            raise ValueError("Output payload does not match declared shape/dtype")
        tensors.append(tensor)
    return meta["structure"], tensors


def check_output_devices(value, tensor_type, device):
    """Reject CPU fallback or another NPU before copying output to the host."""
    if isinstance(value, (tuple, list)):
        for child in value:
            check_output_devices(child, tensor_type, device)
    elif isinstance(value, dict):
        for child in value.values():
            check_output_devices(child, tensor_type, device)
    elif isinstance(value, tensor_type):
        if value.device.type != "npu" or value.device.index != device:
            raise ValueError(f"Output device {value.device} differs from npu:{device}")
    elif value is not None and not isinstance(value, (bool, int, float, str)):
        raise TypeError(f"Unsupported output type: {type(value).__name__}")


def check_sources(sources):
    """Keep every subprocess tied to the same execution-source snapshot."""
    for path, expected in sources.items():
        if digest(path) != expected:
            raise ValueError(f"Execution source changed during paired run: {path}")


def distribution_info(name, package):
    """Record the selected distribution, source URL and runtime source hashes."""
    import importlib.metadata
    from urllib.parse import unquote, urlparse
    distribution = importlib.metadata.distribution(name)
    direct = distribution.read_text("direct_url.json")
    origin = json.loads(direct) if direct else None
    record = {"name": distribution.metadata["Name"], "version": distribution.version,
              "direct_url": origin, "files": {}}
    for entry in distribution.files or ():
        path = Path(distribution.locate_file(entry)).resolve()
        if path.is_relative_to(package) and path.suffix in (".py", ".cpp", ".h", ".so"):
            record["files"][str(path)] = digest(path)
    if not record["files"]:
        raise ValueError("Distribution does not identify any original runtime files")
    if origin and urlparse(origin["url"]).scheme == "file":
        archive = Path(unquote(urlparse(origin["url"]).path))
        if archive.is_file():
            record["archive_sha256"] = digest(archive)
    return record
