"""Check the upstream OPP provider's installed distribution version."""

from importlib import metadata

from packaging.version import InvalidVersion, Version


# HyperParallel's functional README pins upstream 131fd3e937bd7607e372cf80c1022a80ed5fb853.
# Its default main-source wheel version is 26.10.0+main.dev131fd3e. This numeric
# floor does not establish commit ancestry or validate the installed OPP payload.
_MIN_VERSION = Version("26.10.0")
_DISTRIBUTIONS = (
    "flash-linear-attention-npu-a2",
    "flash-linear-attention-npu-a3",
    "flash-linear-attention-npu-a5",
)


def check_fla_npu_version():
    """Raise ImportError unless exactly one supported upstream wheel meets the minimum."""
    installed = []
    for name in _DISTRIBUTIONS:
        try:
            installed.append((name, metadata.version(name)))
        except metadata.PackageNotFoundError:
            continue

    requirements = ", ".join(f"{name}>={_MIN_VERSION}" for name in _DISTRIBUTIONS)
    hint = (
        f"Install exactly one upstream distribution in this Python environment: {requirements}. "
        "Choose the wheel matching your Ascend chip and CANN version, then restart Python."
    )
    if not installed:
        raise ImportError(f"The MindSpore fla_npu adapter requires an installed upstream FLA NPU wheel. {hint}")
    if len(installed) != 1:
        found = ", ".join(f"{name}=={version}" for name, version in installed)
        raise ImportError(
            f"Multiple upstream FLA NPU distributions are installed: {found}. "
            f"They share the fla_npu package and OPP files; remove the conflicting installations. {hint}"
        )

    name, raw_version = installed[0]
    try:
        version = Version(raw_version or "")
    except InvalidVersion as exc:
        raise ImportError(f"Cannot validate {name}: invalid installed version {raw_version!r}. {hint}") from exc
    if version < _MIN_VERSION:
        raise ImportError(
            f"The MindSpore fla_npu adapter requires {name}>={_MIN_VERSION}, "
            f"but found {name}=={raw_version}. {hint}"
        )
