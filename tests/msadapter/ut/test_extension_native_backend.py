"""Tests for the native MindSpore route of the cpp_extension shim."""

import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest


CPP_EXTENSION = (
    Path(__file__).parents[3]
    / "mindspore"
    / "python"
    / "mindspore"
    / "msadapter"
    / "utils"
    / "cpp_extension.py"
)


def load_cpp_extension(monkeypatch, builder_factory=None):
    """Import the shim with narrow fake MindSpore modules."""
    ops_module = types.ModuleType("mindspore.ops")
    if builder_factory is not None:
        ops_module.CustomOpBuilder = builder_factory
    monkeypatch.setitem(sys.modules, "mindspore", types.ModuleType("mindspore"))
    monkeypatch.setitem(sys.modules, "mindspore.ops", ops_module)
    spec = importlib.util.spec_from_file_location("cpp_extension_under_test", CPP_EXTENSION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_native_load_passes_resolved_sources_name_and_deterministic_build_dir(monkeypatch, tmp_path):
    """Pass the resolved source and stable build directory to the native builder."""
    source = tmp_path / "native.cpp"
    source.write_text("// native source", encoding="utf-8")
    header = tmp_path / "header.h"
    header.write_text("// header", encoding="utf-8")
    calls = []
    native_module = types.SimpleNamespace(exported=lambda: "ok")

    class Builder:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))

        def load(self):
            return native_module

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    module = load_cpp_extension(monkeypatch, Builder)
    result = module.load(
        "sample_ext",
        [str(source)],
        extra_cflags=["-O2"],
        extra_include_paths=[str(tmp_path)],
        extra_ldflags=["-lnot-forwarded"],
        with_cuda=True,
        verbose=True,
    )

    assert result is native_module
    assert calls == [((), {
        "name": "sample_ext",
        "sources": [str(source.resolve())],
        "backend": "Ascend",
        "build_dir": str((tmp_path / "extensions" / "sample_ext").resolve()),
    })]
    assert not list(tmp_path.rglob("*.translated.cpp"))


def test_compatibility_hooks_use_expected_shared_object_and_importer(monkeypatch, tmp_path):
    """Verify the private cpp_extension hooks used by PyTorch-style builders."""
    extension_root = tmp_path / "extensions"
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(extension_root))
    module = load_cpp_extension(monkeypatch)
    imported = object()
    spec_calls = []
    fake_spec = types.SimpleNamespace(loader=types.SimpleNamespace(exec_module=lambda value: None))
    monkeypatch.setattr(module.importlib.util, "spec_from_file_location", lambda *args: spec_calls.append(args) or fake_spec)
    monkeypatch.setattr(module.importlib.util, "module_from_spec", lambda spec: imported)
    build_dir = module._get_build_directory("my_ext", False)  # pylint: disable=protected-access
    os.makedirs(build_dir)
    Path(build_dir, "my_ext.so").touch()

    assert build_dir == str((extension_root / "my_ext").resolve())
    assert module._import_module_from_library("my_ext", build_dir, True) is imported  # pylint: disable=protected-access
    assert spec_calls == [("my_ext", os.path.join(build_dir, "my_ext.so"))]


def test_native_load_rejects_missing_source_and_propagates_builder_errors(monkeypatch, tmp_path):
    """Report missing sources and propagate errors from the native builder."""
    module = load_cpp_extension(monkeypatch)
    with pytest.raises(FileNotFoundError):
        module.load("missing", [str(tmp_path / "missing.cpp")])

    source = tmp_path / "source.cpp"
    source.write_text("// source", encoding="utf-8")

    class BrokenBuilder:
        def __init__(self, *args, **kwargs):
            pass

        def load(self):
            raise RuntimeError("native build failed")

    module = load_cpp_extension(monkeypatch, BrokenBuilder)
    with pytest.raises(RuntimeError, match="native build failed"):
        module.load("broken", [str(source)])


def load_library_and_ops(monkeypatch):
    """Load the registry and its torch.ops frontend without a device runtime."""
    library_path = CPP_EXTENSION.parents[1] / "library.py"
    ops_path = CPP_EXTENSION.parents[1] / "ops" / "__init__.py"
    package_modules = [
        "msadapter.ops", "msadapter.ops.optim", "msadapter.ops.array", "msadapter.ops.blas",
        "msadapter.ops.comparison", "msadapter.ops.pointwise", "msadapter.ops.creation",
        "msadapter.ops.random", "msadapter.ops.reduction", "msadapter.ops.other",
        "msadapter.ops.tensor", "msadapter.ops.spectral", "msadapter.ops._inner",
        "msadapter.ops.comm_func", "msadapter.ops.prim", "msadapter.ops._promotion",
        "mindspore.ops.auto_generate",
    ]
    for name in package_modules:
        stub = types.ModuleType(name)
        stub.__all__ = []
        if name.endswith("comparison"):
            stub._topk_op = object()  # pylint: disable=protected-access
        if name.endswith("auto_generate"):
            stub.sigmoid_grad_op = lambda output, grad: (output, grad)
        if name.endswith("_promotion"):
            stub.promote_types = lambda type1, type2: type1
        monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.setitem(sys.modules, "msadapter", types.ModuleType("msadapter"))
    library_spec = importlib.util.spec_from_file_location("msadapter.library", library_path)
    library = importlib.util.module_from_spec(library_spec)
    monkeypatch.setitem(sys.modules, "msadapter.library", library)
    library_spec.loader.exec_module(library)
    ops_spec = importlib.util.spec_from_file_location("msadapter.ops", ops_path)
    ops = importlib.util.module_from_spec(ops_spec)
    monkeypatch.setitem(sys.modules, "msadapter.ops", ops)
    ops_spec.loader.exec_module(ops)
    return library, ops


def test_library_define_impl_and_torch_ops_dispatch_generic_schema(monkeypatch):
    """Dispatch a schema through torch.ops using its arguments and devices."""
    library, ops = load_library_and_ops(monkeypatch)
    definition = library.Library("generic_fixture", "DEF")
    assert "generic_fixture" not in vars(ops)
    name = definition.define("scale(Tensor x, int factor=2) -> Tensor")
    assert name == "scale"

    class DeviceTensor:
        def __init__(self, device_type):
            self.device = types.SimpleNamespace(type=device_type)

    library.impl(definition, name, "Meta")(lambda x, factor=2: ("meta", factor))
    library.impl(definition, "scale", "PrivateUse1")(lambda x, factor=2: ("private", factor))
    result = ops.generic_fixture.scale
    assert ops.generic_fixture.scale.default is result.default
    assert result(DeviceTensor("meta"), factor=4) == ("meta", 4)
    assert result(DeviceTensor("npu"), 3) == ("private", 3)
    assert result(DeviceTensor("npu"), factor=5) == ("private", 5)
    with pytest.raises(TypeError, match="Multiple values"):
        result(DeviceTensor("meta"), 3, factor=4)
    with pytest.raises(TypeError, match="Unexpected keyword"):
        result(DeviceTensor("meta"), unrelated=4)
    with pytest.raises(RuntimeError, match="No CPU implementation"):
        result(DeviceTensor("cpu"))
    library.impl(definition, name, "CPU")(lambda x, factor=2: ("cpu", factor))
    assert result(DeviceTensor("cpu")) == ("cpu", 2)
    assert result(DeviceTensor("npu")) == ("private", 2)

    definition.define("mix(Tensor left, Tensor right) -> Tensor")
    library.impl(definition, "mix", "Meta")(lambda left, right: left)
    library.impl(definition, "mix", "PrivateUse1")(lambda left, right: right)
    with pytest.raises(RuntimeError, match="Ambiguous Tensor devices"):
        ops.generic_fixture.mix(DeviceTensor("meta"), DeviceTensor("npu"))

    definition.define("legacy(*, Tensor(a!)[] values) -> Tensor")
    library.impl(definition, "legacy", "PrivateUse1")(lambda *, values: "npu")
    library.impl(definition, "legacy", "CUDA")(lambda *, values: "cuda")
    library.impl(definition, "legacy", "Functionalize")(lambda *, values: "functionalize")
    library.impl(definition, "legacy", "Meta")(lambda *, values: "meta")
    legacy = ops.generic_fixture.legacy.default
    assert legacy(values=[DeviceTensor("npu")]) == "npu"
    assert legacy(values=[DeviceTensor("meta")]) == "meta"
    assert legacy(values=[DeviceTensor("cuda")]) == "cuda"
    with pytest.raises(RuntimeError, match="Cannot determine a device"):
        legacy(values=[])
    with pytest.raises(RuntimeError, match="Ambiguous Tensor devices"):
        legacy(values=[DeviceTensor("npu"), DeviceTensor("meta")])
    with pytest.raises(RuntimeError, match="No CPU implementation"):
        legacy(values=[DeviceTensor("cpu")])
    definition.define("optional(Tensor x, Tensor? y=None) -> (Tensor, Tensor?)")
    library.impl(definition, "optional", "Meta")(lambda x, y: (x, y))
    meta_tensor = DeviceTensor("meta")
    assert ops.generic_fixture.optional(meta_tensor) == (meta_tensor, None)


def test_mindspeed_gmm_overloads(monkeypatch):
    """MindSpeed registers named kernels but calls the packet with tensor or list groups."""
    library, ops = load_library_and_ops(monkeypatch)
    definition = library.Library("mindspeed", "DEF")
    for suffix, group_type in (("Tensor", "Tensor?"), ("List", "int[]?")):
        name = definition.define(
            f"npu_gmm.{suffix}(Tensor original_weight, Tensor x, Tensor weight, *, Tensor? bias=None, "
            f"{group_type} group_list=None, int? group_type=0, bool? gemm_fusion=False) -> Tensor"
        )
        assert name == "npu_gmm"
    library.impl(definition, "npu_gmm.Tensor", "PrivateUse1")(lambda *args, **kwargs: "tensor")
    library.impl(definition, "npu_gmm.List", "PrivateUse1")(lambda *args, **kwargs: "list")
    library.impl(definition, "npu_gmm.Tensor", "Meta")(lambda *args, **kwargs: "meta")
    packet = ops.mindspeed.npu_gmm
    x = types.SimpleNamespace(device="npu")
    meta = types.SimpleNamespace(device="meta")
    assert packet.Tensor is ops.mindspeed.npu_gmm.Tensor
    assert packet.Tensor(meta, meta, meta) == "meta"
    assert packet.List(x, x, x, group_list=None) == "list"
    assert packet(x, x, x, group_list=x) == "tensor"
    assert packet(x, x, x, group_list=[1, 2]) == "list"
    assert packet(None, x, x, group_list=[1, 2]) == "list"
    assert packet(x, x, x) == "tensor"
    assert not hasattr(packet, "default")
    with pytest.raises(AttributeError):
        _ = packet.unknown
    with pytest.raises(TypeError, match="No matching overload"):
        packet(x, x, x, group_list=["bad"])
    with pytest.raises(ValueError, match="Unsupported operator schema"):
        definition.define("bad..Tensor(Tensor x) -> Tensor")


def test_named_overload_coexists_with_default(monkeypatch):
    """Keep the original handle and distinguish an optional list from optional elements."""
    library, ops = load_library_and_ops(monkeypatch)
    definition = library.Library("overloads", "DEF")
    definition.define("apply(Tensor x, Tensor y) -> Tensor")
    library.impl(definition, "apply", "CPU")(lambda x, y: "default")
    original = ops.overloads.apply.default
    definition.define("apply.Many(Tensor x, Tensor[]? values=None) -> Tensor")
    library.impl(definition, "apply.Many", "CPU")(lambda x, values=None: "many")
    x = types.SimpleNamespace(device="cpu")
    packet = ops.overloads.apply
    assert packet.default is original
    assert packet(x, x) == "default"
    assert packet(x, [x]) == "many"
    assert packet(x, values=None) == "many"
    with pytest.raises(TypeError, match="No matching overload"):
        packet(x, [None])
    with pytest.raises(RuntimeError, match="already defined"):
        definition.define("apply.Many(Tensor x) -> Tensor")


def test_library_rejects_duplicate_missing_ambiguous_and_invalid_calls(monkeypatch):
    """Reject duplicate registrations and invalid keys and schemas."""
    library_path = CPP_EXTENSION.parents[1] / "library.py"
    spec = importlib.util.spec_from_file_location("library_validation", library_path)
    library = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(library)
    definition = library.Library("validation", "DEF")
    definition.define("combine(Tensor x, Tensor y) -> Tensor")
    with pytest.raises(RuntimeError, match="already has a DEF library"):
        library.Library("validation", "DEF")
    fragment = library.Library("validation", "FRAGMENT")
    fragment.define("another(Tensor x) -> Tensor")
    with pytest.raises(RuntimeError, match="already defined"):
        fragment.define("combine(Tensor x, Tensor y) -> Tensor")
    library.impl(definition, "combine", "Meta")(lambda x, y: (x, y))
    with pytest.raises(ValueError, match="not registered"):
        library.impl(definition, "missing", "Meta")(lambda: None)
    with pytest.raises(ValueError, match="dispatch key"):
        library.impl(definition, "combine", "")(lambda x, y: None)
    with pytest.raises(ValueError, match="Unsupported operator schema"):
        definition.define("bad")
    with pytest.raises(ValueError, match="Unsupported schema result"):
        definition.define("bad_result(Tensor[] x) -> Bogus")
