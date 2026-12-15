# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0.
"""Initialize the optional native operator plugin when MSAdapter starts."""
import ctypes
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

_handle = None
_path = None


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _check_installed_torch(manifest):
    """Reject an installed Python Torch that could later load incompatible libraries."""
    try:
        distribution = importlib.metadata.distribution('torch')
    except importlib.metadata.PackageNotFoundError:
        return
    if distribution.version != manifest['torch_version']:
        raise RuntimeError(f"Installed Torch {distribution.version} conflicts with the bundled "
                           f"CPU plugin built against {manifest['torch_version']}")
    for name in ('libtorch_cpu.so', 'libc10.so'):
        library = Path(distribution.locate_file('torch/lib/' + name))
        if not library.is_file() or _sha256(library) != manifest['libraries'][name]:
            raise RuntimeError(f'Installed Torch runtime does not match the bundled CPU plugin: {library}')


def _check_loaded_torch(manifest, bundle):
    """Reject already loaded Torch libraries that differ from the bundled build."""
    maps = Path('/proc/self/maps')
    if not maps.is_file():
        return
    checked = set()
    for line in maps.read_text(encoding='utf-8').splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[5].startswith('/'):
            continue
        library = Path(fields[5])
        expected = manifest['libraries'].get(library.name)
        if expected is None or library in checked or library.resolve() == (bundle / library.name).resolve():
            continue
        checked.add(library)
        if _sha256(library) != expected:
            raise RuntimeError(f'Incompatible Torch library already loaded: {library}; '
                               'use the same Torch build as the MindSpore CPU plugin')


def initialize():
    """Load an explicit plugin or the bundled plugin and validate its registry."""
    global _handle, _path
    if _handle is not None:
        return True
    bundle = Path(__file__).resolve().parent / '_bundled' / 'ms_op_plugin'
    configured = os.environ.get('MS_OP_PLUGIN_PATH')
    if configured:
        path = Path(configured).expanduser().resolve()
    elif bundle.is_dir():
        path = bundle / 'libms_op_plugin.so'
        try:
            manifest = json.loads((bundle / 'component.json').read_text(encoding='utf-8'))
            _check_loaded_torch(manifest, bundle)
            _check_installed_torch(manifest)
        except (OSError, ValueError, KeyError) as error:
            raise RuntimeError(f'Invalid bundled CPU plugin metadata in {bundle}: {error}') from error
    else:
        return False
    if not path.is_file():
        raise RuntimeError(f'MindSpore operator plugin does not exist: {path}')
    try:
        handle = ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
        count = handle.GetRegisteredOpCount
        handle.GetAllRegisteredOps
        count.restype = ctypes.c_int
        if count() <= 0:
            raise RuntimeError('the operator registry is empty')
    except (OSError, AttributeError, RuntimeError) as error:
        raise RuntimeError(f'Cannot load MindSpore operator plugin {path}: {error}') from error
    os.environ['MS_OP_PLUGIN_PATH'] = str(path)
    _handle, _path = handle, str(path)
    return True


def is_enabled():
    """Return whether the plugin was successfully loaded in this process."""
    return _handle is not None
