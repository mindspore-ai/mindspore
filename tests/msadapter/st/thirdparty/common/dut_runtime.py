"""Optional runtime reports for installed-package ST.

Tests import packages through the caller's normal PYTHONPATH. This module only
records the API and native extension that actually ran; it never overrides a
package path or selects a source tree.
"""
import hashlib
import importlib
import json
import os
from pathlib import Path

collect_ignore = ["upstream"]

# Shared across operators: a session that runs several suites accumulates the
# total the report claims, and each suite adds only the outputs it accepted.
DEVICE_PROOF = {"verified": 0}


def _public_callable(module):
    """Return the operator entry the module defines itself, never an import."""
    candidates = [value for name, value in vars(module).items()
                  if callable(value) and not name.startswith("_")
                  and getattr(value, "__module__", "") == module.__name__
                  and getattr(value, "__code__", None) is not None]
    if not candidates:
        return None
    # Prefer the one named after the module's last component, then a public alias.
    last = module.__name__.rsplit(".", 1)[-1]
    for value in candidates:
        if value.__name__ == last:
            return value
    return candidates[0]


def _operator_api_files(session, package):
    """Operator entry files that the collected tests actually imported.

    Inspecting each item module's globals is exact: the callable whose
    ``__module__`` lives in the operator package is the one the test bound, so
    the report names the API that really ran instead of a guessed name table.
    """
    seen = {}
    for item in session.items:
        module = getattr(item, "module", None)
        if module is None:
            continue
        for value in vars(module).values():
            name = getattr(value, "__module__", "") or ""
            if not name.startswith(package + "."):
                continue
            code = getattr(value, "__code__", None)
            if code is None:
                continue
            path = Path(code.co_filename).resolve()
            seen.setdefault(path, name)
    return seen


def resolve_api(session, package, stem):
    """Pick the single operator API file the test run exercised."""
    explicit = session.config.getoption("--runtime-report-module", default=None)
    if explicit:
        module = importlib.import_module(explicit)
        entry = _public_callable(module)
        if entry is None:
            raise ValueError(f"--runtime-report-module {explicit} exposes no operator callable")
        return Path(entry.__code__.co_filename).resolve(), explicit
    candidates = _operator_api_files(session, package)
    matching = {path: name for path, name in candidates.items() if path.stem == stem}
    if len(candidates) != 1:
        if not candidates:
            raise ValueError("No operator entry was imported by the collected tests; "
                             "pass --runtime-report-module with its dotted module name")
        # Several operators ran in one session: the report can name only one API
        # file, and guessing which one is the whole bug this report must avoid.
        raise ValueError("Several operator entries ran in one session (" +
                         ', '.join(sorted(n for n in candidates.values())) +
                         "); run one operator per invocation or pass --runtime-report-module")
    path, name = next(iter(candidates.items()))
    if matching and path.stem != stem:
        raise ValueError(f"Reported API {path.name} does not match the selected test {stem}")
    return path, name


def write_report(session, package, exitstatus):
    """Write the provenance report the caller asked for, or nothing at all."""
    config = session.config
    report = config.getoption("--runtime-report")
    if not report or exitstatus != 0:
        return
    import mindspore as ms
    from mindspore.msa_thirdparty._extension import load_extension

    stems = sorted({Path(argument).stem for argument in config.args if Path(argument).stem.startswith("test_")})
    stem = stems[0][len("test_"):] if stems else ""
    api, module_name = resolve_api(session, package, stem)
    extension = Path(load_extension().__file__).resolve()

    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    checked = DEVICE_PROOF["verified"]
    Path(report).write_text(json.dumps({
        "api": str(api), "api_sha256": digest(api), "api_module": module_name,
        "extension": str(extension), "extension_sha256": digest(extension),
        "mindspore": str(Path(ms.__file__).resolve()), "version": ms.__version__,
        "device": int(os.environ.get("DEVICE_ID", "0")), "device_type": "npu" if checked else "",
        "device_checks": checked,
        "device_check": ("common.artifacts.check_output_devices accepted every returned tensor "
                         "on npu:0") if checked else "Contract-only checks; no numerical device output was verified",
    }, indent=2) + "\n", encoding="utf-8")
