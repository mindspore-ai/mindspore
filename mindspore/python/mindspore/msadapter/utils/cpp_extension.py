"""Torch-compatible entry points for MindSpore native C++ extensions."""

import importlib.util
import os
import sys


def load(
    name,
    sources,
    extra_cflags=None,
    extra_cuda_cflags=None,
    extra_ldflags=None,
    extra_include_paths=None,
    build_directory=None,
    verbose=False,
    with_cuda=None,
    is_python_module=True,
    is_standalone=False,
    keep_intermediates=True,
):
    """Build and load a native MindSpore custom operator module.

    PyTorch build settings, including include paths, are not forwarded.
    """
    del extra_cflags, extra_cuda_cflags, extra_ldflags, extra_include_paths, with_cuda
    if not is_python_module:
        raise ValueError("MindSpore native extensions must be loaded as Python modules")
    if is_standalone:
        raise ValueError("Standalone native extensions are not supported by MindSpore CustomOpBuilder")
    if isinstance(sources, str):
        source_paths = [sources]
    elif isinstance(sources, (list, tuple)):
        source_paths = list(sources)
    else:
        raise TypeError("sources must be a path or a sequence of paths")
    if not source_paths:
        raise ValueError("At least one native source path is required")
    resolved_sources = []
    for source in source_paths:
        if not isinstance(source, str):
            raise TypeError("Each native source path must be a string")
        resolved = os.path.realpath(os.path.expanduser(source))
        if not os.path.isfile(resolved):
            raise FileNotFoundError(f"MindSpore native source not found: {resolved}")
        resolved_sources.append(resolved)

    if build_directory is None:
        build_directory = _get_build_directory(name, is_standalone)
    build_directory = os.path.realpath(os.path.expanduser(build_directory))

    from mindspore.ops import CustomOpBuilder

    builder = CustomOpBuilder(
        name=name,
        sources=resolved_sources,
        backend="Ascend",
        build_dir=build_directory,
    )
    return builder.load()


def _get_build_directory(name, is_standalone=False):
    """Return the deterministic artifact directory used by customer Builders."""
    del is_standalone  # MindSpore extensions always produce an importable shared object.
    extension_root = os.path.expanduser(
        os.environ.get("TORCH_EXTENSIONS_DIR", os.path.join("~", ".cache", "torch_extensions"))
    )
    return os.path.realpath(os.path.join(extension_root, name))


def _import_module_from_library(name, build_directory, is_python_module=True, **kwargs):
    """Import ``name.so`` from a build directory using Python's extension loader."""
    del kwargs
    if not is_python_module:
        raise ValueError("MindSpore native extensions must be loaded as Python modules")
    module_path = os.path.join(build_directory, name + ".so")
    if not os.path.isfile(module_path):
        raise FileNotFoundError(f"Native extension shared object not found: {module_path}")
    spec = importlib.util.spec_from_file_location(name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create an import spec for native extension: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
