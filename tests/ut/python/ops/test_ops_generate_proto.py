# Copyright 2026 MindSpore Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Exercise the operator and API YAML loaders before any code is emitted."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml


@pytest.fixture(scope="module")
def generator():
    """Load the build scripts without leaking their top-level packages into other tests."""
    root = Path(__file__).resolve().parents[4]
    scripts = root / "mindspore/python/mindspore/ops_generate"
    # gen_ops.py imports these as top-level packages, including the generic name 'common'.
    packages = {"api", "common", "resources"}

    def script_modules():
        return {key: value for key, value in sys.modules.copy().items() if key.split(".")[0] in packages}

    saved = script_modules()
    for key in saved:
        del sys.modules[key]
    sys.path.insert(0, str(scripts))
    try:
        ops = importlib.import_module("common.op_proto")
        api = importlib.import_module("api.op_api_proto")
        return SimpleNamespace(ops=ops, api=api, keys=ops.ResourceType)
    finally:
        sys.path.remove(str(scripts))
        for key in script_modules():
            del sys.modules[key]
        sys.modules.update(saved)


@pytest.fixture
def definition():
    """A fresh operator definition for each test."""
    return {
        "args": {"x": {"dtype": "tensor"}},
        "returns": {"out": {"dtype": "tensor"}},
    }


def test_minimal_operator(generator, definition):
    """
    Feature: Operator naming and defaults.
    Description: Load an operator with only a required input and output.
    Expectation: Derive the primitive name without enabling optional generation paths.
    """
    op = generator.ops.OpProto.load_from_yaml("reduce_sum", definition)
    assert op.op_name == "reduce_sum"
    assert op.op_class.name == "ReduceSum"
    assert op.op_function.name == "reduce_sum"
    assert not op.op_function.disable
    assert not op.op_class.disable
    assert op.op_dispatch is None
    assert op.op_args_signature is None
    assert op.struct_info is None
    assert not op.op_inplace
    assert not op.op_view
    assert not op.op_graph_view
    assert op.bprop_expander
    assert not op.non_differentiable
    assert not op.composite


def test_custom_names_and_flags(generator, definition):
    """
    Feature: Independent class and function generation.
    Description: Suppress the function while keeping a renamed primitive and graph view.
    Expectation: Names and flags apply only to their corresponding generation paths.
    """
    definition.update({
        "class": {"name": "SliceView"},
        "function": {"name": "slice_view", "disable": True},
        "graph_view": True,
        "bprop_expander": False,
        "non-differentiable": True,
        "composite": True,
    })
    op = generator.ops.OpProto.load_from_yaml("slice_ext", definition)
    assert op.op_name == "slice_ext"
    assert op.op_class.name == "SliceView"
    assert not op.op_class.disable
    assert op.op_function.name == "slice_view"
    assert op.op_function.disable
    assert op.op_graph_view
    assert not op.op_view
    assert not op.bprop_expander
    assert op.non_differentiable
    assert op.composite


@pytest.mark.parametrize("dtype, handler", [
    ("int", "_scalar_tensor_to_int"),
    ("float", "_scalar_tensor_to_float"),
    ("number", "_scalar_tensor_to_scalar"),
    ("tuple[int]", "_normalize_int_sequence"),
    ("list[int]", "_normalize_int_sequence"),
    ("tensor", ""),
    ("bool", ""),
])
def test_implicit_handlers(generator, definition, dtype, handler):
    """
    Feature: Automatic input conversion.
    Description: Parse scalar, sequence and tensor arguments without an explicit handler.
    Expectation: Only supported types acquire a conversion handler.
    """
    definition["args"]["value"] = {"dtype": dtype}
    op = generator.ops.OpProto.load_from_yaml("fill", definition)
    value = op.op_args[1]
    assert value.arg_dtype == dtype
    assert value.arg_handler == handler
    assert not value.is_type_id


def test_handler_precedence(generator, definition):
    """
    Feature: Explicit conversion rules.
    Description: Mix tensor casts, scalar opt-out and a user-specified handler in one signature.
    Expectation: No implicit scalar conversion overrides a declared conversion policy.
    """
    definition["args"] = {
        "axis": {"dtype": "int", "type_cast": "float, tensor, float"},
        "scale": {"dtype": "float", "disable_tensor_to_scalar": True},
        "shape": {"dtype": "tuple[int]", "arg_handler": "normalize_shape"},
        "offset": {"dtype": "number", "type_cast": "int, float"},
    }
    op = generator.ops.OpProto.load_from_yaml("transform", definition)
    axis, scale, shape, offset = op.op_args
    assert axis.type_cast == {"float", "tensor"}
    assert not axis.arg_handler
    assert not scale.arg_handler
    assert shape.arg_handler == "normalize_shape"
    assert offset.type_cast == {"int", "float"}
    assert offset.arg_handler == "_scalar_tensor_to_scalar"


def test_type_id_and_initialization(generator, definition):
    """
    Feature: Primitive construction parameters.
    Description: Combine a required input, a zero default and an explicit dtype conversion.
    Expectation: A default of zero is preserved and does not by itself request prim_init.
    """
    definition["args"].update({
        "axis": {"dtype": "int", "default": 0},
        "dtype": {"dtype": "TypeId", "arg_handler": "dtype_to_type_id", "prim_init": True},
    })
    op = generator.ops.OpProto.load_from_yaml("sum_ext", definition)
    x, axis, dtype = op.op_args
    assert [arg.arg_name for arg in op.op_args] == ["x", "axis", "dtype"]
    assert not x.as_init_arg
    assert axis.as_init_arg
    assert axis.default == 0
    assert not axis.is_prim_init
    assert dtype.arg_dtype == "int"
    assert dtype.is_type_id
    assert dtype.arg_handler == "dtype_to_type_id"
    assert dtype.is_prim_init
    assert not dtype.as_init_arg


def test_argument_signature_and_inplace_output(generator, definition):
    """
    Feature: Read/write annotations and output aliasing.
    Description: Only the second return updates an input.
    Expectation: The whole operator is marked in-place without aliasing the first result.
    """
    definition["args"]["state"] = {"dtype": "tensor"}
    definition["args_signature"] = {"rw_write": "state", "rw_read": "x", "dtype_group": "(x,state)"}
    definition["returns"]["updated"] = {"dtype": "tensor", "inplace": "state"}
    op = generator.ops.OpProto.load_from_yaml("update", definition)
    assert op.op_args_signature.rw_write == "state"
    assert op.op_args_signature.rw_read == "x"
    assert op.op_args_signature.rw_ref is None
    assert op.op_args_signature.dtype_group == "(x,state)"
    assert op.op_inplace
    out, updated = op.op_returns
    assert out.arg_name == "out"
    assert not out.inplace
    assert updated.arg_name == "updated"
    assert updated.inplace == "state"


def test_partial_dispatch(generator, definition):
    """
    Feature: Backend dispatch.
    Description: Override CPU and Ascend implementations on a communication operator.
    Expectation: Other targets retain their own defaults.
    """
    definition["dispatch"] = {
        "enable": True,
        "is_comm_op": True,
        "CPU": "CollectCpu",
        "Ascend": "CollectAscend",
        "InternalOpAscend": "CollectInternal",
    }
    dispatch = generator.ops.OpProto.load_from_yaml("collect", definition).op_dispatch
    assert dispatch.enable
    assert dispatch.is_comm_op
    assert dispatch.cpu == "CollectCpu"
    assert dispatch.ascend == "CollectAscend"
    assert dispatch.internal_op_ascend == "CollectInternal"
    assert dispatch.gpu == "default"
    assert dispatch.meta == "default"


@pytest.mark.parametrize("missing", ["args", "returns"])
def test_required_sections(generator, definition, missing):
    """
    Feature: Required operator fields.
    Description: Remove one required section at a time.
    Expectation: Identify both the missing key and the offending operator.
    """
    del definition[missing]
    with pytest.raises(TypeError, match=f"'{missing}'.*sample_op"):
        generator.ops.OpProto.load_from_yaml("sample_op", definition)


@pytest.mark.parametrize("path", [
    (),
    ("args", "x"),
    ("returns", "out"),
    ("args_signature",),
    ("class",),
    ("function",),
    ("dispatch",),
])
def test_unknown_operator_key(generator, definition, path):
    """
    Feature: Operator schema diagnostics.
    Description: Insert an unsupported field into each independently validated mapping.
    Expectation: Report the operator and the unrecognized field before generation.
    """
    section = definition
    for name in path:
        section = section.setdefault(name, {})
    section["misspelled"] = True
    with pytest.raises(TypeError, match="sample_op.*misspelled"):
        generator.ops.OpProto.load_from_yaml("sample_op", definition)


@pytest.mark.parametrize("field, value, diagnostic", [
    ("view", "false", "view"),
    ("graph_view", 1, "graph view"),
    ("class", {"disable": "true"}, "class disable"),
    ("function", {"disable": 0}, "function disable"),
    ("dispatch", {"enable": "on"}, "dispatch enable"),
])
def test_strict_boolean_fields(generator, definition, field, value, diagnostic):
    """
    Feature: Boolean switches.
    Description: Supply quoted booleans or integers instead of YAML booleans.
    Expectation: Reject the value with a field-specific diagnostic.
    """
    definition[field] = value
    with pytest.raises(TypeError, match=f"{diagnostic}.*bool.*sample_op"):
        generator.ops.OpProto.load_from_yaml("sample_op", definition)


def test_missing_output_dtype(generator, definition):
    """
    Feature: Output validation.
    Description: A later result has no dtype even though the first is valid.
    Expectation: The loader rejects the incomplete result list.
    """
    definition["returns"]["indices"] = {}
    with pytest.raises(TypeError, match="return.*dtype"):
        generator.ops.OpProto.load_from_yaml("sort", definition)


def test_structured_multi_output(generator, definition):
    """
    Feature: Structural operator result metadata.
    Description: Use argument references and literal expressions in different results.
    Expectation: Resolve references only and infer command order from the declaration.
    """
    definition["args"]["y"] = {"dtype": "tensor"}
    definition["returns"]["indices"] = {"dtype": "tensor"}
    definition["gen_opapi"] = {
        "exec": "aclnnSelect",
        "out": {"size": "x", "dtype": "y"},
        "indices": {"size": "x->shape()", "dtype": "kNumberTypeInt64"},
    }
    info = generator.ops.OpProto.load_from_yaml("select_ext", definition).struct_info
    assert info.cmd_args == ["aclnnSelect", "x", "y", "out", "indices"]
    assert info.results == [
        generator.ops.ResInfo("out", "x->shape()", "y->data_type()"),
        generator.ops.ResInfo("indices", "x->shape()", "kNumberTypeInt64"),
    ]
    assert not info.new_params


def test_structured_explicit_command(generator, definition):
    """
    Feature: Custom command arguments.
    Description: Place a derived parameter before the input in an explicit command.
    Expectation: Preserve the specified order without appending implicit arguments.
    """
    definition["gen_opapi"] = {
        "exec": "aclnnScale, factor, x , out",
        "new_params": {"factor": "2.0"},
        "out": {"size": "x", "dtype": "x"},
    }
    info = generator.ops.OpProto.load_from_yaml("scale", definition).struct_info
    assert info.cmd_args == ["aclnnScale", "factor", "x", "out"]
    assert info.new_params == {"factor": "2.0"}


def test_structured_inplace_command(generator, definition):
    """
    Feature: Structural in-place operators.
    Description: The output reuses x and has no separate allocation metadata.
    Expectation: Pass x exactly once and allocate no new result.
    """
    definition["returns"]["out"]["inplace"] = "x"
    definition["gen_opapi"] = {"exec": "aclnnInplaceZero"}
    info = generator.ops.OpProto.load_from_yaml("zero_", definition).struct_info
    assert info.cmd_args == ["aclnnInplaceZero", "x"]
    assert not info.results


def test_structured_missing_command(generator, definition):
    """
    Feature: Structural command validation.
    Description: Provide complete output metadata without an execution command.
    Expectation: Reject the incomplete structural definition.
    """
    definition["gen_opapi"] = {"out": {"size": "x", "dtype": "x"}}
    with pytest.raises(RuntimeError, match="no exec"):
        generator.ops.OpProto.load_from_yaml("scale", definition)


def write_yaml(path, data):
    """Keep declaration order, since the loader uses it for positional arguments."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def test_custom_directory(generator, definition, tmp_path):
    """
    Feature: Loading custom operator definitions.
    Description: Place multiple definitions in one YAML file alongside a non-YAML file.
    Expectation: Return only the declared custom operators without the functional flag.
    """
    write_yaml(tmp_path / "custom.yaml", {"first": definition, "second": definition})
    (tmp_path / "README.md").write_text("Not an operator", encoding="utf-8")
    resources = generator.ops.CustomOpProtoLoader(str(tmp_path)).load()
    assert set(resources) == {generator.keys.OP_PROTO}
    ops = resources[generator.keys.OP_PROTO]
    assert {op.op_name for op in ops} == {"first", "second"}
    assert all(not op.func_op for op in ops)


def test_duplicate_operator(generator, definition, tmp_path):
    """
    Feature: Duplicate detection across YAML files.
    Description: Give the same operator two different definitions in one directory.
    Expectation: Report the conflict independently of filesystem enumeration order.
    """
    write_yaml(tmp_path / "first.yaml", {"shared_op": definition})
    definition["view"] = True
    write_yaml(tmp_path / "second.yaml", {"shared_op": definition})
    with pytest.raises(ValueError, match="Duplicate.*shared_op"):
        generator.ops.CustomOpProtoLoader(str(tmp_path)).load()


def test_standard_operator_directories(generator, definition, tmp_path, monkeypatch):
    """
    Feature: Discovery of specialized operator definitions.
    Description: Put distinct definitions in the root and each supported subdirectory.
    Expectation: Load all four operators exactly once, excluding unrelated subdirectories.
    """
    monkeypatch.setattr(generator.ops.K, "WORK_DIR", str(tmp_path))
    root = tmp_path / generator.ops.K.MS_OP_DEF_YAML_PATH
    for folder, name in [("", "base"), ("infer", "infer_op"), ("communication", "collect"),
                         ("structure", "struct_op"), ("unrelated", "ignored")]:
        write_yaml(root / folder / f"{name}_op.yaml", {name: definition})
    resources = generator.ops.OpProtoLoader().load()
    ops = resources[generator.keys.OP_PROTO]
    assert sorted(op.op_name for op in ops) == ["base", "collect", "infer_op", "struct_op"]


@pytest.fixture
def load_api(generator, definition, tmp_path, monkeypatch):
    """Run the real API loader against temporary YAML and a Python method source file."""
    constants = generator.ops.K
    monkeypatch.setattr(constants, "WORK_DIR", str(tmp_path))
    methods = tmp_path / constants.PY_MS_DIR / "ops/tensor_method.py"
    methods.parent.mkdir(parents=True)
    methods.write_text(
        "def scale(x, *, factor=1, offset=0): pass\n"
        "def reverse_scale(x, *, offset=0, factor=1): pass\n"
        "def reshape(x, *shape): pass\n",
        encoding="utf-8",
    )
    definition["args"].update({
        "factor": {"dtype": "float", "default": 1},
        "offset": {"dtype": "float", "default": 0},
    })
    scale = generator.ops.OpProto.load_from_yaml("scale", definition)
    api_file = tmp_path / constants.MS_OP_API_YAML_PATH / "sample.yaml"

    def load(data, deprecated=(), functional=()):
        write_yaml(api_file, data)
        loader = generator.api.OpApiProtoLoader([scale], list(deprecated), list(functional))
        return loader.load()

    return load


@pytest.fixture
def scale_api():
    """A method definition whose keyword-only arguments match both sources."""
    return {
        "op_yaml": "scale_op.yaml",
        "py_method": "scale",
        "interface": "tensor",
        "kwonlyargs": "factor, offset",
    }


@pytest.mark.parametrize("interface, tensor, function", [
    ("tensor", True, False),
    ("function", False, True),
    ("tensor,function", True, True),
    (" function , tensor ", True, True),
])
def test_api_routing(generator, load_api, scale_api, interface, tensor, function):
    """
    Feature: Public API selection.
    Description: Request a tensor method, a functional API or both in either order.
    Expectation: Expose the public name only in the requested collections.
    """
    scale_api["interface"] = interface
    resources = load_api({"rescale": scale_api})
    methods = resources[generator.keys.TENSOR_METHOD_PROTOS]
    functions = resources[generator.keys.MINT_FUNC_PROTOS]
    assert ("rescale" in methods) == tensor
    assert ("rescale" in functions) == function
    for collection in (methods, functions):
        if collection:
            proto, = collection["rescale"]
            assert proto.func_name == "rescale"
            assert proto.op_proto.op_name == "scale"
            assert proto.py_method == "scale"
            assert proto.kw_only_args == ["factor", "offset"]


def test_api_conversion_and_backend_overrides(generator, load_api, scale_api):
    """
    Feature: Per-API backend and conversion policy.
    Description: Override two devices and exclude two keyword arguments from scalar conversion.
    Expectation: Preserve the unaffected backend default and strip whitespace from names.
    """
    scale_api.update({"CPU": "custom_cpu", "GPU": "custom_gpu", "disable_scalar_tensor": "factor , offset "})
    resources = load_api({"scale": scale_api})
    proto, = resources[generator.keys.TENSOR_METHOD_PROTOS]["scale"]
    assert proto.cpu == "custom_cpu"
    assert proto.gpu == "custom_gpu"
    assert proto.ascend == "aclnn"
    assert proto.disable_scalar_tensor == ["factor", "offset"]
    assert proto.varargs is None


def test_aliases_do_not_create_prototypes(generator, load_api, scale_api):
    """
    Feature: Alias grouping.
    Description: Define two aliases for an existing API without repeating its operator metadata.
    Expectation: Record both aliases and keep a single concrete method.
    """
    resources = load_api({"scale": scale_api, "stretch": {"alias": "scale"}, "resize": {"alias": "scale"}})
    aliases = resources[generator.keys.ALIAS_API_MAPPING]
    assert set(aliases) == {"scale"}
    assert sorted(aliases["scale"]) == ["resize", "stretch"]
    assert set(resources[generator.keys.TENSOR_METHOD_PROTOS]) == {"scale"}
    assert not resources[generator.keys.MINT_FUNC_PROTOS]


def test_functional_and_deprecated_overloads(generator, load_api, definition, tmp_path):
    """
    Feature: Overload resolution across operator sources.
    Description: Bind one API to both a functional operator and its deprecated method.
    Expectation: Preserve overload order, distinguish legacy names and group primitive classes.
    """
    constants = generator.ops.K
    definition["args"]["shape"] = {"dtype": "tuple[int]"}
    write_yaml(tmp_path / constants.MS_OP_DEF_FUNC_OP_YAML_PATH / "reshape_op.yaml", {"reshape": definition})
    definition["class"] = {"name": "LegacyReshape"}
    legacy = tmp_path / constants.MS_OP_DEPRECATED_DEF_YAML_PATH / "reshape_method.yaml"
    write_yaml(legacy, {"reshape": definition})
    functional = generator.ops.FuncOpProtoLoader().load()[generator.keys.FUNC_OP_PROTO]
    deprecated = generator.ops.DeprecatedOpProtoLoader().load()[generator.keys.DEPRECATED_OP_PROTO]
    assert functional[0].func_op
    assert deprecated[0].func_op
    entry = {"py_method": "reshape", "interface": "tensor", "varargs": " shape "}
    resources = load_api({
        "reshape": [
            dict(entry, op_yaml="reshape_op.yaml"),
            dict(entry, op_yaml="deprecated/reshape_method.yaml"),
        ],
        "view": dict(entry, op_yaml="reshape_op.yaml"),
    }, deprecated, functional)
    methods = resources[generator.keys.TENSOR_METHOD_PROTOS]
    current, old = methods["reshape"]
    assert current.op_proto.op_name == "reshape"
    assert old.op_proto.op_name == "deprecated_reshape"
    assert current.varargs == ["shape"]
    assert current.kw_only_args is None
    all_methods, singles, overloads, classes = generator.api.categorize_func_data(methods)
    assert all_methods == methods
    assert singles == {"view": methods["view"][0]}
    assert overloads == {"reshape": [current, old]}
    assert classes == {"Reshape", "LegacyReshape"}


@pytest.mark.parametrize("field, value, error, message", [
    ("unknown", True, TypeError, "rescale.*unknown"),
    ("op_yaml", "", TypeError, "op yaml.*rescale"),
    ("op_yaml", "_op.yaml", TypeError, "op name.*rescale"),
    ("op_yaml", "missing_op.yaml", TypeError, "op_proto.*rescale"),
    ("py_method", "", TypeError, "py method.*rescale"),
    ("py_method", "undefined", TypeError, "undefined.*tensor_method"),
    ("interface", None, ValueError, "interface must exist.*rescale"),
    ("interface", "tensor, tensor", ValueError, "interface.*rescale"),
    ("interface", "method", ValueError, "interface.*rescale"),
    ("varargs", "axis, shape", ValueError, "only one variable argument.*scale"),
])
def test_invalid_api_definition(load_api, scale_api, field, value, error, message):
    """
    Feature: API schema diagnostics.
    Description: Introduce one invalid field in an otherwise valid public interface.
    Expectation: Reject the definition at the corresponding validation step.
    """
    scale_api[field] = value
    with pytest.raises(error, match=message):
        load_api({"rescale": scale_api})


@pytest.mark.parametrize("arguments, method, diagnostic", [
    ("offset, factor", "scale", "scale_op.yaml"),
    ("factor, offset", "reverse_scale", "reverse_scale"),
    ("offset", "scale", "in scale should"),
])
def test_keyword_only_mismatch(load_api, scale_api, arguments, method, diagnostic):
    """
    Feature: Alignment of keyword-only parameters across YAML and Python.
    Description: Mismatch the operator suffix, Python parameter order or Python parameter count.
    Expectation: The diagnostic identifies the inconsistent source.
    """
    scale_api.update({"kwonlyargs": arguments, "py_method": method})
    with pytest.raises(TypeError, match=diagnostic):
        load_api({"rescale": scale_api})
