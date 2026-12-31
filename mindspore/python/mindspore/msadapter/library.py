"""Minimal schema and dispatch registry for MSAdapter custom operators."""

import re


_REGISTRY = {}
_OVERLOADS = {}
_DEF_NAMESPACES = set()
_IDENTIFIER = r"[A-Za-z_]\w*"
_SCHEMA = re.compile(rf"({_IDENTIFIER}(?:\.{_IDENTIFIER})?)\(([^;]*)\)\s*->\s*(.+)", re.DOTALL)
_BASIC_TYPES = {"Tensor", "Tensor?", "int", "float", "bool", "str"}
_SCALAR_TYPES = {"int": int, "SymInt": int, "float": (int, float), "str": str, "bool": bool}
_DEVICE_KEYS = {"cpu": "CPU", "cuda": "CUDA", "meta": "Meta", "npu": "PrivateUse1", "privateuseone": "PrivateUse1"}
# Keep legacy schema types for device lookup without changing how their kernels are called.
_TYPE = r"(?:Tensor(?:\([A-Za-z_]\w*!?\))?|int|float|bool|str|SymInt|ScalarType|Device)\??(?:\[\]\??)?"
_ARGUMENT = re.compile(rf"({_TYPE})\s+({_IDENTIFIER})(?:\s*=\s*(.+))?")
_RESULT = re.compile(_TYPE)


def _parse_default(default):
    """Convert a schema default, using Ellipsis when no default is supplied."""
    if default is None:
        return ...
    if default == "True":
        return True
    if default == "False":
        return False
    if default in ("None", "null"):
        return None
    try:
        return int(default)
    except ValueError:
        try:
            return float(default)
        except ValueError as exc:
            raise ValueError(f"Unsupported schema default: {default!r}") from exc


def _parse_schema(schema):
    """Parse argument metadata and record whether the kernel needs the original call signature."""
    if not isinstance(schema, str):
        raise TypeError("Operator schema must be a string")
    match = _SCHEMA.fullmatch(schema.strip())
    if match is None:
        raise ValueError(f"Unsupported operator schema: {schema!r}")
    name, argument_text, result = match.groups()
    result = result.strip()
    result_types = [result]
    if result.startswith("(") and result.endswith(")"):
        contents = result[1:-1].strip()
        result_types = [item.strip() for item in contents.split(",")] if contents else []
    if any(not _RESULT.fullmatch(item) for item in result_types):
        raise ValueError(f"Unsupported schema result: {result!r}")
    legacy = any(item not in _BASIC_TYPES for item in result_types)
    args = []
    names = set()
    keyword_marker = False
    if argument_text.strip():
        items = argument_text.split(",")
        for index, item in enumerate(items):
            item = item.strip()
            if item == "*" and not keyword_marker and index < len(items) - 1:
                keyword_marker = legacy = True
                continue
            arg_match = _ARGUMENT.fullmatch(item)
            if arg_match is None:
                raise ValueError(f"Unsupported schema argument: {item!r}")
            type_name, arg_name, default = arg_match.groups()
            if arg_name in names:
                raise ValueError(f"Duplicate schema argument: {arg_name!r}")
            names.add(arg_name)
            legacy |= type_name not in _BASIC_TYPES
            args.append((arg_name, type_name, _parse_default(default)))
    return name, args, result, legacy


class Library:
    """Define schemas in a namespace or register implementations."""

    def __init__(self, namespace, kind):
        if not isinstance(namespace, str) or not re.fullmatch(_IDENTIFIER, namespace):
            raise ValueError("Library namespace must be an identifier")
        if kind not in ("DEF", "FRAGMENT", "IMPL"):
            raise ValueError(f"Unsupported Library kind: {kind!r}")
        if kind == "DEF" and namespace in _DEF_NAMESPACES:
            raise RuntimeError(f"Namespace {namespace!r} already has a DEF library")
        if kind == "DEF":
            _DEF_NAMESPACES.add(namespace)
        self.name = namespace
        self.kind = kind

    def define(self, schema):
        """Register each overload by its full name and return the operator packet name."""
        if self.kind not in ("DEF", "FRAGMENT"):
            raise ValueError("Only DEF or FRAGMENT libraries may define schemas")
        name, args, result, legacy = _parse_schema(schema)
        key = (self.name, name)
        if key in _REGISTRY:
            raise RuntimeError(f"Operator {self.name}::{name} is already defined")
        _REGISTRY[key] = {"args": args, "result": result, "legacy": legacy, "implementations": {}}
        base, separator, _ = name.partition(".")
        if separator:
            _OVERLOADS.setdefault((self.name, base), []).append(name)
        return base


def impl(library, name, dispatch_key):
    """Register an implementation for a defined operator and dispatch key."""
    if not isinstance(dispatch_key, str) or not dispatch_key:
        raise ValueError(f"Invalid dispatch key {dispatch_key!r}")
    key = (library.name, name)
    if key not in _REGISTRY:
        raise ValueError(f"Operator {library.name}::{name} is not registered")

    def register(function):
        operator = _REGISTRY[key]
        implementations = operator["implementations"]
        if dispatch_key in implementations:
            raise ValueError(f"Implementation for {library.name}::{name} at {dispatch_key} is already registered")
        implementations[dispatch_key] = function
        return function

    return register


def _bind_arguments(operator, positional, keywords):
    """Bind call arguments in schema order and fill in defaults."""
    schema_args = operator["args"]
    if len(positional) > len(schema_args):
        raise TypeError(f"Expected at most {len(schema_args)} positional arguments, got {len(positional)}")
    values = {}
    for (name, _, default), value in zip(schema_args, positional):
        values[name] = value
    valid_names = {item[0] for item in schema_args}
    unknown = set(keywords) - valid_names
    if unknown:
        raise TypeError(f"Unexpected keyword argument(s): {', '.join(sorted(unknown))}")
    for name, value in keywords.items():
        if name in values:
            raise TypeError(f"Multiple values for argument {name!r}")
        values[name] = value
    for name, _, default in schema_args:
        if name not in values:
            if default is ...:
                raise TypeError(f"Missing required argument {name!r}")
            values[name] = default
    return [values[item[0]] for item in schema_args]


def _device_key(device):
    """Translate a device type to its dispatch key without guessing a fallback."""
    device_type = getattr(device, "type", str(device).split(":", 1)[0])
    if device_type not in _DEVICE_KEYS:
        raise RuntimeError(f"Unsupported dispatch device: {device_type!r}")
    return _DEVICE_KEYS[device_type]


def _tensor_device_keys(value, type_name):
    """Read devices from a tensor or a sequence of tensors declared in the schema."""
    if type_name.endswith("[]?"):
        if value is None:
            return
        type_name = type_name[:-1]
    sequence = type_name.endswith("[]")
    if sequence and not isinstance(value, (list, tuple)):
        raise TypeError("Tensor list schema arguments must be lists or tuples")
    optional = type_name.removesuffix("[]").endswith("?")
    for tensor in value if sequence else (value,):
        if optional and tensor is None:
            continue
        device = getattr(tensor, "device", None)
        if device is None:
            raise TypeError("Tensor schema arguments must expose a device")
        yield _device_key(device)


def _select_dispatch_key(schema_args, args, qualified_name, *, named=False):
    """Select a device independently of the kernel's argument binding convention."""
    tensor_keys = set()
    explicit_devices = set()
    for value, (_, type_name, _) in zip(args, schema_args):
        # PyTorch accepts an undefined tensor for e.g. MindSpeed's original_weight.
        if named and value is None and type_name == "Tensor":
            continue
        if type_name.startswith("Tensor"):
            tensor_keys.update(_tensor_device_keys(value, type_name))
        elif type_name == "Device" and value is not None:
            explicit_devices.add(_device_key(value))
    keys = tensor_keys or explicit_devices
    if len(keys) > 1:
        raise RuntimeError(f"Ambiguous Tensor devices for {qualified_name}: {sorted(keys)}")
    if not keys:
        raise RuntimeError(f"Cannot determine a device for {qualified_name}")
    return next(iter(keys))


def _matches_type(value, type_name):
    """Distinguish optional containers (T[]?) from containers of optional items (T?[])."""
    if type_name.endswith("?"):
        return value is None or _matches_type(value, type_name[:-1])
    if type_name.endswith("[]"):
        return isinstance(value, (list, tuple)) and all(_matches_type(v, type_name[:-2]) for v in value)
    if type_name.startswith("Tensor"):
        return hasattr(value, "device")
    scalar = _SCALAR_TYPES.get(type_name)
    return scalar is None or isinstance(value, scalar)


def _resolve_overload(namespace, name, positional, keywords):
    """Try the unnamed schema first, then named schemas in registration order."""
    names = _OVERLOADS[(namespace, name)]
    if (namespace, name) in _REGISTRY:
        names = [name, *names]
    for candidate in names:
        operator = _REGISTRY[(namespace, candidate)]
        try:
            values = _bind_arguments(operator, positional, keywords)
        except TypeError:
            continue
        if all((candidate != name and value is None and kind == "Tensor") or _matches_type(value, kind)
               for value, (_, kind, _) in zip(values, operator["args"])):
            return candidate, operator, values
    raise TypeError(f"No matching overload for {namespace}::{name}")


def _call(namespace, name, positional, keywords, *, packet=False):
    """Dispatch a registered operator based on its tensor argument devices."""
    if packet:
        name, operator, args = _resolve_overload(namespace, name, positional, keywords)
    else:
        try:
            operator = _REGISTRY[(namespace, name)]
        except KeyError as exc:
            raise RuntimeError(f"Operator {namespace}::{name} is not registered") from exc
        args = _bind_arguments(operator, positional, keywords)
    dispatch_key = _select_dispatch_key(operator["args"], args, f"{namespace}::{name}", named="." in name)
    implementation = operator["implementations"].get(dispatch_key)
    if implementation is None:
        raise RuntimeError(f"No {dispatch_key} implementation registered for {namespace}::{name}")
    if operator["legacy"]:
        return implementation(*positional, **keywords)
    return implementation(*args)


__all__ = ["Library", "impl", "register_fake"]


def register_fake(op, func=None, /, *, lib=None, _stacklevel=1, allow_override=False):
    """Compatibility decorator; fake registrations share the Meta dispatch slot."""
    del _stacklevel, allow_override
    if not isinstance(op, str):
        raise ValueError(f"register_fake({op!r}): expected an operator name")

    def register(function):
        if lib is None:
            return function
        namespace, separator, name = op.partition("::")
        target = Library(namespace if separator else lib.name, "IMPL")
        return impl(target, name if separator else op, "Meta")(function)

    return register(func) if func is not None else register
