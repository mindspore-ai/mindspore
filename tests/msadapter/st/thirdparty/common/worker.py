"""Isolated prepare, real torch_npu, MSAdapter and comparison phases.

Shared by all third-party operator acceptance suites. The behaviour is the exact
union of what each operator needed; every extension is opt-in, so a plugin that
does not use it gets the base sequence unchanged.
"""
import argparse
import importlib
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import re
import sys

# -I removes PYTHONPATH and the script directory. Add only our test utilities.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.artifacts import (  # pylint: disable=wrong-import-position
    check_output_devices, check_sources, digest, load_inputs, read_json, read_outputs, save_outputs, write_json,
)


def plugin_module(path):
    """Load only the selected operator's parameter/call bindings."""
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("paired_operator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def runtime(backend, args, plugin):
    """Set up one framework, and retain its real import and native provenance."""
    forbidden = ("mindspore", "msadapter") if backend == "torch_npu" else ("torch", "torch_npu")
    if any(name in sys.modules for name in forbidden):
        raise RuntimeError(f"Contaminated {backend} process")
    if backend == "torch_npu":
        import torch
        import torch_npu
        torch.npu.set_device(args.device)
        versions = {name: importlib.metadata.version(name) for name in ("torch", "torch_npu")}
        info = {"torch": torch.__file__, "torch_npu": torch_npu.__file__, "versions": versions,
                "upstream_distribution": plugin.upstream_provenance(args.upstream_module)}
    else:
        import mindspore as ms
        import msadapter as torch
        ms.set_context(mode=ms.PYNATIVE_MODE)
        ms.set_device("Ascend", args.device)
        from mindspore.msa_thirdparty._extension import load_extension
        extension = load_extension()
        info = {"mindspore": ms.__file__, "msadapter": torch.__file__,
                "extension": extension.__file__, "extension_sha256": digest(extension.__file__)}
    api, api_file = plugin.api(backend, args.upstream_module)
    api_path = Path(api_file).resolve()
    if backend == "msadapter":
        adapter_root = Path(ms.__file__).resolve().parent / "msa_thirdparty"
    else:
        adapter_root = Path(torch.__file__).resolve().parent.parent / "msa_thirdparty"
    if backend == "msadapter" and not api_path.is_relative_to(adapter_root):
        raise RuntimeError(f"Expected an MSAdapter third-party API, got {api_path}")
    if backend == "torch_npu" and ("msa_thirdparty" in api_path.parts or any(
            name in sys.modules for name in forbidden)):
        raise RuntimeError("Reference API resolved to MSAdapter")
    info.update(api=str(api_path), api_sha256=digest(api_path), python=sys.executable,
                isolated=bool(sys.flags.isolated), device=args.device,
                # An unset ASCEND_HOME_PATH is recorded as None, never as the
                # realpath of an empty string (which would look like the cwd).
                cann=(os.path.realpath(os.environ["ASCEND_HOME_PATH"])
                      if os.environ.get("ASCEND_HOME_PATH") else None),
                opp=os.environ.get("ASCEND_CUSTOM_OPP_PATH", ""))
    return torch, api, info


def execute(args, plugin, backend, manifest):
    """Execute all cases and keep per-case errors in the full denominator."""
    torch, api, provenance = runtime(backend, args, plugin)
    write_json(args.output / (backend + "-runtime.json"), provenance)
    # Optional per-operator warm-up hook. It is opt-in via a plugin-level
    # ``warmup`` callable and runs identical throwaway launches on both backends
    # before measurement, so provider-initialisation effects never enter the
    # measured cases and never differ between the two ends.
    if hasattr(plugin, "warmup"):
        def load(case):
            return load_inputs(args.output / str(case["id"]), case["payload"], backend, torch, args.device)
        write_json(args.output / (backend + "-warmup.json"), plugin.warmup(api, manifest, backend, torch, load))
    rows = []
    for case in manifest:
        # Case ids may be integers (MS-owned matrices) or strings (upstream ATK
        # ids); the prepare phase writes one directory named after the id.
        directory = args.output / str(case["id"])
        row = {"id": case["id"], "executed": False}
        try:
            inputs = load_inputs(directory, case["payload"], backend, torch, args.device)
            # Optional operator hook: prepared artifacts that both ends must replay
            # byte-identically (here: the real forward cache) are added by the plugin,
            # never synthesized inside the shared runner.
            extend = getattr(plugin, "extend_inputs", None)
            if extend is not None:
                inputs.update(extend(directory, case, backend, torch, args.device))
            result = plugin.invoke(api, inputs, case, backend, torch)
            check_output_devices(result, torch.Tensor, args.device)
            save_outputs(directory / backend, result, backend)
            row["executed"] = True
        except Exception as error:  # pylint: disable=broad-exception-caught
            row["error_type"] = type(error).__name__
            row["error"] = f"{type(error).__name__}: {error}"
        rows.append(row)
        print(row, flush=True)
    write_json(args.output / (backend + "-execution.json"), rows)
    # Record the native provider libraries this process actually mapped while
    # running the operator, so the pair can be proven to share the same OPP.
    provenance["native_libraries"] = sorted({line.split()[-1] for line in
        Path("/proc/self/maps").read_text(encoding="utf-8").splitlines()
        if any(name in line for name in ("libopapi", "libcust_opapi", "libtorch_npu", "_ms_ops", "libfla"))})
    provenance["native_sha256"] = {name: digest(name) for name in provenance["native_libraries"]}
    # Record the real per-process allocator peak for the ST resource declaration.
    provenance["peak_memory_bytes"] = torch.npu.max_memory_reserved(args.device)
    write_json(args.output / (backend + "-runtime.json"), provenance)


def check_expected_exception(expected, rows):
    """Only explicitly declared provider rejections are exception contracts.

    A successful call, a different exception class or an unrelated RuntimeError
    fails the contract. The caller reports these separately from tensor accuracy.
    """
    for backend, execution in rows.items():
        if execution["executed"]:
            raise ValueError(f"{backend} accepted an input expected to raise {expected['type']}")
        if execution.get("error_type") != expected["type"]:
            raise ValueError(f"{backend} raised {execution.get('error_type')}, expected {expected['type']}")
        if not re.search(expected["match"], execution.get("error", "")):
            raise ValueError(f"{backend} failed for a reason outside the declared contract")


def compare(args, manifest):
    """Use the pinned ATK comparator on actual versus real upstream outputs."""
    import torch
    from atk.configs.case_config import CaseConfig
    from atk.tasks.post_process import AccuracyFactory
    integral_dtypes = {torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64, torch.bool}
    reference_info = read_json(args.output / "torch_npu-runtime.json")
    actual_info = read_json(args.output / "msadapter-runtime.json")
    if (not reference_info.get("cann") or reference_info["cann"] != actual_info.get("cann")
            or reference_info["device"] != actual_info["device"]):
        raise ValueError("Workers used different CANN paths or devices")
    # Both ends must have loaded the same OPP custom-op API library contents.
    # libtorch_npu/_ms_ops differ by framework, so only the shared provider counts.
    # The MSAdapter bridge resolves aclnn through dlopen each call, so its
    # /proc/self/maps view can legitimately be empty; enforce provider identity
    # whenever both ends report opapi libraries, and always enforce CANN/device.
    def providers(info):
        return {path: sha for path, sha in info.get("native_sha256", {}).items()
                if "libopapi" in path or "libcust_opapi" in path}

    reference_providers, actual_providers = providers(reference_info), providers(actual_info)
    if (reference_providers and actual_providers
            and (not set(reference_providers).intersection(actual_providers)
                 or any(actual_providers.get(path) != sha for path, sha in reference_providers.items()))):
        raise ValueError("Workers loaded different native OPP provider contents")
    executions = {backend: {row["id"]: row for row in read_json(args.output / (backend + "-execution.json"))}
                  for backend in ("torch_npu", "msadapter")}
    rows = []
    for case in manifest:
        directory = args.output / str(case["id"])
        row = {"id": case["id"], "group": case["group"], "result": False, "outputs": [],
               "kind": "exception" if "expect_error" in case else "accuracy"}
        try:
            if "expect_error" in case:
                check_expected_exception(case["expect_error"],
                                         {backend: executions[backend][case["id"]] for backend in executions})
                row["result"] = True
                row["expected_exception"] = case["expect_error"]
                write_json(directory / "comparison.json", row)
                rows.append(row)
                continue
            if not all(executions[backend][case["id"]]["executed"] for backend in executions):
                raise RuntimeError("One or both workers failed; matching errors do not count as accuracy passes")
            expected_tree, reference = read_outputs(directory / "torch_npu", "torch_npu")
            actual_tree, actual = read_outputs(directory / "msadapter", "msadapter")
            if expected_tree != actual_tree or len(reference) != len(actual):
                raise ValueError("Return structure or output count differs")
            for index, (value, expected) in enumerate(zip(actual, reference)):
                if value.dtype != expected.dtype or value.shape != expected.shape:
                    raise ValueError(f"Output {index} dtype/shape differs")
                if not torch.isfinite(value).all() or not torch.isfinite(expected).all():
                    raise ValueError("Non-finite paired output")
                policy = case.get("comparison", {})
                # A documented contract may declare that only a defined prefix is
                # output data and the remaining bytes are never written by the
                # native kernel. Compare that prefix and check the full shape.
                defined = int(policy.get("defined_size", 0))
                if policy.get("kind") == "defined_prefix":
                    if defined <= 0 or defined > value.numel():
                        raise ValueError(f"Invalid defined_size {defined} for {value.numel()} elements")
                    if list(value.shape) != policy.get("expected_shape"):
                        raise ValueError(f"Output {index} shape differs from the declared contract")
                    value, expected = value.reshape(-1)[:defined], expected.reshape(-1)[:defined]
                # Empty outputs (e.g. return_value=0) may be stride-0 views, which
                # cannot be re-viewed as bytes; emptiness alone proves bit equality.
                identical = (torch.equal(value.contiguous().reshape(-1).view(torch.uint8),
                                         expected.contiguous().reshape(-1).view(torch.uint8))
                             if value.numel() else True)
                if value.numel() == 0:
                    # An empty output (here: the unrequested softmax_lse placeholder)
                    # carries no data; mark it explicitly so summaries do not present it
                    # as a measured numeric agreement.
                    result = {"result": True, "empty_placeholder": True}
                elif policy.get("kind") in ("allclose", "defined_prefix"):
                    # An integer contract with rtol=atol=0 is exact; compare it
                    # directly so the "bitwise" claim is mechanically guaranteed
                    # instead of relying on float widening being lossless.
                    if policy["rtol"] == 0 and policy["atol"] == 0 and value.dtype in integral_dtypes:
                        result = {"result": bool(torch.equal(value.contiguous(), expected.contiguous()))}
                    else:
                        result = {"result": bool(torch.allclose(value.float(), expected.float(),
                                    rtol=policy["rtol"], atol=policy["atol"]))}
                else:
                    config = case["atk_case"]
                    comparator = AccuracyFactory.get_accuracy(config["standard"]["acc"])(CaseConfig(**config))
                    # Preserve the original output dtype for threshold selection.
                    # FP32 widening of a low-precision reference is lossless and
                    # supplies the dtype pair required by ATK's mixed comparator.
                    golden = expected.float() if expected.dtype in (torch.float16, torch.bfloat16) else expected
                    result = comparator.compute_accuracy_result(value, golden, f"output_{index}.pt").model_dump()
                result.update(index=index, bitwise_equal=identical,
                              max_abs_error=float((value.double() - expected.double()).abs().max())
                              if value.numel() else 0.0)
                row["outputs"].append(result)
            row["result"] = all(item["result"] for item in row["outputs"])
        except Exception as error:  # pylint: disable=broad-exception-caught
            row["error"] = f"{type(error).__name__}: {error}"
        write_json(directory / "comparison.json", row)
        rows.append(row)
    groups = sorted({row["group"] for row in rows})
    report = {"baseline": "real upstream torch_npu", "total": len(rows),
              "passed": sum(row["result"] for row in rows), "cases": rows,
              "accuracy": {"total": sum(row["kind"] == "accuracy" for row in rows),
                           "passed": sum(row["kind"] == "accuracy" and row["result"] for row in rows)},
              "exceptions": {"total": sum(row["kind"] == "exception" for row in rows),
                             "passed": sum(row["kind"] == "exception" and row["result"] for row in rows)},
              "groups": {group: {"total": sum(row["group"] == group for row in rows),
                          "passed": sum(row["group"] == group and row["result"] for row in rows)} for group in groups}}
    write_json(args.output / "summary.json", report)
    if report["passed"] != report["total"]:
        raise RuntimeError(f"Paired accuracy failed: {report['passed']}/{report['total']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "forward_cache", "torch_npu", "msadapter", "compare"))
    parser.add_argument("plugin", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--upstream-module", default="")
    args = parser.parse_args()
    receipt = read_json(args.output / "run.json")
    check_sources(receipt["sources"])
    plugin = plugin_module(args.plugin.resolve())
    if args.phase == "prepare":
        plugin.prepare(args.output)
        check_sources(receipt["sources"])
        return
    receipt = read_json(args.output / "run.json")
    if digest(args.output / "paired-cases.json") != receipt["manifest_sha256"]:
        raise ValueError("Prepared case manifest changed")
    manifest = read_json(args.output / "paired-cases.json")
    if args.phase == "forward_cache":
        # A real forward cache is a shared artifact both ends replay; it belongs to
        # the operator plugin, never to the CPU reference process. The runner only
        # schedules this phase for plugins that define the hook; tolerate a direct
        # manual invocation by treating an absent hook as a no-op.
        hook = getattr(plugin, "build_forward_cache", None)
        if hook is not None:
            hook(args.output, args.upstream_module)
    elif args.phase == "compare":
        plugin.check_environment()
        compare(args, manifest)
    else:
        execute(args, plugin, args.phase, manifest)
    check_sources(receipt["sources"])


if __name__ == "__main__":
    main()
