"""Pytest bootstrap for loading a local or installed ms_op_plugin package."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path


def _plugin_lib_name() -> str:
    if sys.platform == "darwin":
        return "libms_op_plugin.dylib"
    if os.name == "nt":
        return "ms_op_plugin.dll"
    return "libms_op_plugin.so"


def _ensure_plugin_loaded() -> None:
    """Initialize a local build, installed wheel or CI-deployed wheel package."""
    root_dir = Path(__file__).resolve().parents[1]
    build_dir = root_dir / "build"
    package_dir = build_dir / "ms_op_plugin"
    if package_dir.exists():
        build_path = str(build_dir)
        if build_path not in sys.path:
            sys.path.insert(0, build_path)

        lib_path = package_dir / "lib" / _plugin_lib_name()
        if lib_path.exists():
            os.environ.setdefault("MS_OP_PLUGIN_PATH", str(lib_path))

    if importlib.util.find_spec("ms_op_plugin") is None:
        plugin_path = os.environ.get("MS_OP_PLUGIN_PATH")
        if plugin_path:
            lib_path = Path(plugin_path).resolve()
            package_dir = lib_path.parent.parent
            if (lib_path.is_file() and lib_path.parent.name == "lib"
                    and package_dir.name == "ms_op_plugin"
                    and (package_dir / "__init__.py").is_file()):
                sys.path.insert(0, str(package_dir.parent))

    from mindspore import _op_plugin  # pylint: disable=import-outside-toplevel
    if _op_plugin.initialize():
        return
    __import__("ms_op_plugin")
    if not _op_plugin.initialize():
        raise RuntimeError("The operator plugin is not available")


def _patch_mindspore_set_device() -> None:
    """Allow idempotent CPU device setup after runtime init during pytest."""
    try:
        import mindspore as ms  # pylint: disable=import-outside-toplevel
    except Exception:  # pylint: disable=broad-exception-caught
        return

    original = getattr(ms, "set_device", None)
    if original is None or getattr(original, "_ms_op_plugin_patched", False):
        return

    def _safe_set_device(device_target, device_id=None):
        try:
            return original(device_target, device_id) if device_id is not None else original(device_target)
        except RuntimeError as exc:
            message = str(exc)
            if device_target == "CPU" and device_id in (None, 0) and "runtime has been initialized" in message:
                return None
            raise

    _safe_set_device._ms_op_plugin_patched = True  # pylint: disable=protected-access
    ms.set_device = _safe_set_device


_ensure_plugin_loaded()
_patch_mindspore_set_device()
