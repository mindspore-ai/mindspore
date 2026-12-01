"""Pytest-facing orchestration for paired third-party ATK tests."""
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .artifacts import check_sources, digest, read_json, write_json


def _defines_forward_cache(plugin):
    """Whether the operator plugin declares a shared pre-run artifact phase.

    The check is static (AST only): executing the plugin would import operator
    modules and could fail for reasons unrelated to this capability.
    """
    import ast

    tree = ast.parse(Path(plugin).read_text(encoding="utf-8"), filename=str(plugin))
    return any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
               and node.name == "build_forward_cache" for node in tree.body)


def run_paired(request, record_property, plugin, name, expected, launch_blocking=False):
    """Run isolated input generation, upstream NPU, adapter NPU and comparison."""
    options = {key: request.config.getoption(key) for key in
               ("reference_python", "torch_npu_python", "thirdparty_chip", "thirdparty_output",
                "msadapter_path", "msadapter_mindspore_path", "thirdparty_upstream_module")}
    for required in ("reference_python", "torch_npu_python", "thirdparty_chip"):
        if not options[required]:
            raise ValueError("Paired acceptance requires --" + required.replace("_", "-"))
    parent = Path(options["thirdparty_output"]).expanduser().resolve() if options["thirdparty_output"] else None
    if parent:
        parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=name + "-", dir=parent))
    record_property("artifact_dir", str(output))
    print(f"Paired test artifacts: {output}", flush=True)
    worker = Path(__file__).with_name("worker.py")
    receipt = {"started": datetime.now(timezone.utc).isoformat(), "chip": options["thirdparty_chip"],
               "device": int(os.environ.get("DEVICE_ID", "0")), "expected": expected, "status": "running",
               "baseline": "real upstream torch_npu", "plugin_sha256": digest(plugin),
               "worker_sha256": digest(worker), "runner_sha256": digest(__file__),
               "artifacts_sha256": digest(Path(__file__).with_name("artifacts.py")), "phases": []}
    sources = sorted(set(Path(__file__).parent.glob("*.py")) | set(plugin.parent.glob("*.py")))
    receipt["sources"] = {str(path.resolve()): digest(path) for path in sources}
    write_json(output / "run.json", receipt)
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    if launch_blocking:
        # The operator under test can fail asynchronously inside the provider's
        # tiling step; without this flag the failure is only observed at the next
        # synchronisation point and is attributed to the wrong case.
        env["ASCEND_LAUNCH_BLOCKING"] = "1"
    env.pop("PYTHONPATH", None)
    env["MSA_THIRDPARTY_TEST_CHIP"] = options["thirdparty_chip"]
    # A plugin may need a shared artifact built once from the real upstream entry
    # before either side runs (e.g. a real forward cache). The phase is inserted
    # only when the plugin declares the hook, so every other operator keeps its
    # original phase sequence untouched.
    phases = [("prepare", options["reference_python"])]
    if _defines_forward_cache(Path(plugin)):
        phases.append(("forward_cache", options["torch_npu_python"]))
    phases += [("torch_npu", options["torch_npu_python"]), ("msadapter", sys.executable),
               ("compare", options["reference_python"])]
    try:
        for phase, python in phases:
            check_sources(receipt["sources"])
            argv = [python, "-I", str(worker), phase, str(plugin.resolve()), str(output),
                    "--device", str(receipt["device"])]
            if phase in ("torch_npu", "forward_cache") and options["thirdparty_upstream_module"]:
                argv += ["--upstream-module", options["thirdparty_upstream_module"]]
            if phase == "msadapter":
                for key, flag in (("msadapter_path", "--adapter-path"),
                                  ("msadapter_mindspore_path", "--mindspore-path")):
                    if options[key]:
                        argv += [flag, str(Path(options[key]).expanduser().resolve())]
            with (output / (phase + ".log")).open("w", encoding="utf-8") as log:
                result = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        check=False, timeout=1800)
            check_sources(receipt["sources"])
            if phase == "prepare" and result.returncode == 0:
                manifest = read_json(output / "paired-cases.json")
                counts = {group: sum(case["group"] == group for case in manifest) for group in expected}
                if counts != expected or len(manifest) != sum(expected.values()):
                    raise AssertionError("Prepared case scope differs")
                if len({case["id"] for case in manifest}) != len(manifest):
                    raise AssertionError("Duplicate case IDs")
                receipt["manifest_sha256"] = digest(output / "paired-cases.json")
            receipt["phases"].append({"phase": phase, "argv": argv, "exit_code": result.returncode})
            write_json(output / "run.json", receipt)
            if result.returncode:
                raise RuntimeError(f"Paired {phase} failed ({result.returncode}); see {output / (phase + '.log')}")
        report = read_json(output / "summary.json")
        if report["groups"] != {group: {"total": count, "passed": count} for group, count in expected.items()}:
            raise AssertionError("Case scope or paired comparison results differ")
        receipt["status"] = "passed"
    finally:
        if receipt["status"] == "running":
            receipt["status"] = "failed"
        receipt["finished"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "run.json", receipt)
    return output
