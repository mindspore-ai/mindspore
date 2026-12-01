"""CPU-only upstream SiTU references and original ATK/network comparators."""
import argparse
import copy
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
import types

import numpy as np

PIN = Path(__file__).with_name("upstream.json")
SOURCE = Path(__file__).parent / "upstream" / "situ_glu"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_cases():
    """Validate the pinned upstream files and complete ATK case set."""
    pin = json.loads(PIN.read_text(encoding="utf-8"))
    for name, expected in pin["files"].items():
        if digest(SOURCE / name) != expected:
            raise ValueError(f"Upstream asset differs: {name}")
    cases = json.loads((SOURCE / pin["cases"]).read_text(encoding="utf-8"))
    if [case["id"] for case in cases] != list(range(90)):
        raise ValueError("SiTU acceptance requires all 90 upstream ATK cases")
    if any(case["standard"]["acc"] != "single_bm" for case in cases):
        raise ValueError("Unexpected ATK standard")
    return pin, cases


def check_cpu_environment(pin):
    """Reject adapter contamination and mismatched reference dependencies."""
    import atk
    import torch

    if any(name in sys.modules for name in ("mindspore", "msadapter", "torch_npu")):
        raise RuntimeError("Reference process imported an adapter or NPU backend")
    versions = {name: importlib.metadata.version(name) for name in pin["cpu_versions"]}
    if versions != pin["cpu_versions"]:
        raise ValueError(f"CPU environment differs: {versions}")
    for name, expected in pin["atk_files"].items():
        if digest(Path(atk.__file__).parent / name) != expected:
            raise ValueError(f"ATK source differs: {name}")
    if torch.Tensor.__module__ != "torch" or torch.version.cuda is not None:
        raise RuntimeError("Reference requires real CPU PyTorch")
    return {"versions": versions, "torch": torch.__file__, "atk": atk.__file__,
            "python": sys.executable, "isolated": bool(sys.flags.isolated)}


def upstream_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def network_reference(pin):
    # Original module imports its DUT at file scope; the CPU worker must never
    # import that runtime. An empty stub permits reference/constant loading only.
    sys.modules["cann_ops_nn"] = types.ModuleType("cann_ops_nn")
    return upstream_module("situ_network_reference", SOURCE / pin["network"])


def save_case(output, name, x, golden, attrs, group, view="contiguous"):
    """Persist exact input values, independent golden and replay metadata."""
    import torch

    if golden is not None and not torch.isfinite(golden).all():
        raise ValueError(f"Non-finite reference: {name}")
    case_dir = output / name
    case_dir.mkdir()
    # FP32 exactly represents all values of the three supported input dtypes.
    np.save(case_dir / "input.npy", x.float().numpy())
    if golden is not None:
        np.save(case_dir / "golden.npy", golden.float().numpy())
    row = {"id": name, "group": group, "dtype": str(x.dtype).rsplit(".", maxsplit=1)[-1],
           "shape": list(x.shape), "attrs": attrs, "view": view,
           "input_sha256": digest(case_dir / "input.npy"),
           "golden_sha256": digest(case_dir / "golden.npy") if golden is not None else None}
    write_json(case_dir / "case.json", row)
    return row


def prepare(output, pin, cases, cpu_reference=True):
    """Generate original ATK/network inputs and isolated CPU references."""
    import torch
    from atk.case_generator.utils.plugins_register import init_registry
    from atk.configs.dataset_config import InputDataset
    from atk.tasks.dataset.base_dataset import OpsDataset

    init_registry()
    executor = upstream_module("situ_atk_reference", SOURCE / pin["executor"])
    network = network_reference(pin)
    rows = []
    for case in cases:
        data = next(OpsDataset([copy.deepcopy(case)], case["id"]))
        names = [item["name"] for item in case["inputs"]]
        values = dict(zip(names, data.args))
        values.update(data.kwargs)
        if set(values) != {"x", "dim", "beta", "linearBeta", "activateLeft"}:
            raise ValueError(f"Unexpected inputs: {case['id']}")
        x = values["x"]
        attrs = {"dim": int(values["dim"]), "beta": float(values["beta"]),
                 "linear_beta": float(values["linearBeta"]), "activate_left": bool(values["activateLeft"])}
        reference_data = InputDataset(kwargs=dict(values))
        # The original single_bm CPU task promotes FP16/BF16 to FP32, leaves
        # FP32 unchanged. Execute the original plugin with those exact inputs.
        reference_data.get_benchmark_data(is_bm_task=True)
        golden = executor.FunctionSituGlu.__call__(None, reference_data) if cpu_reference else None
        rows.append(save_case(output, f"atk-{case['id']}", x, golden, attrs, "atk"))
    for dtype in network.DTYPES:
        for shape in network.NETWORK_SHAPES:
            torch.manual_seed(len(rows))
            x = torch.randn(*shape, dtype=torch.float32).to(dtype)
            attrs = {"dim": network.NET_DIM, "beta": network.NET_BETA,
                     "linear_beta": network.NET_LINEAR_BETA, "activate_left": network.NET_ACTIVATE_LEFT}
            rows.append(save_case(output, f"network-{len(rows)-90}", x,
                                  network.situ_glu_cpu(x, **attrs) if cpu_reference else None, attrs, "network"))
    # MS-owned branch/view/stream coverage, using the same upstream CPU oracle
    # and dtype tolerances. Kept separate from the unchanged upstream cases.
    variants = [("default", {}, "contiguous"), ("right", {"activate_left": False}, "contiguous"),
                ("axis0", {"dim": 0}, "contiguous"), ("negative", {"beta": -2.5}, "contiguous"),
                ("linear_off", {"linear_beta": -1.0}, "contiguous"),
                ("transpose", {"dim": 0}, "transpose"), ("offset", {}, "offset"),
                ("stream", {"beta": 4.0, "linear_beta": 25.0}, "stream")]
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for name, attrs, view in variants:
            torch.manual_seed(len(rows))
            x = torch.randn(8, 12).to(dtype)
            rows.append(save_case(output, f"extra-{str(dtype).rsplit('.', maxsplit=1)[-1]}-{name}", x,
                                  network.situ_glu_cpu(x, **attrs) if cpu_reference else None, attrs, "extra", view))
    write_json(output / "cases.json", rows)


def compare(output, pin, cases):
    """Run the original standards and retain every failure in its denominator."""
    import torch
    from atk.configs.case_config import CaseConfig
    from atk.tasks.post_process import AccuracyFactory

    network = network_reference(pin)
    rows = []
    manifest = json.loads((output / "cases.json").read_text(encoding="utf-8"))
    for item in manifest:
        row = {"id": item["id"], "group": item["group"]}
        try:
            case_dir = output / item["id"]
            actual_array = np.load(case_dir / "actual.npy", allow_pickle=False)
            golden_array = np.load(case_dir / "golden.npy", allow_pickle=False)
            if actual_array.dtype != np.float32 or actual_array.shape != golden_array.shape:
                raise ValueError("Unexpected output dtype or shape")
            if not np.isfinite(actual_array).all() or not np.isfinite(golden_array).all():
                raise ValueError("Non-finite DUT/reference")
            dtype = getattr(torch, item["dtype"])
            actual = torch.from_numpy(actual_array).to(dtype)
            if not np.array_equal(actual.float().numpy(), actual_array):
                raise ValueError("DUT payload is not lossless for declared dtype")
            golden = torch.from_numpy(golden_array)
            if item["group"] == "atk":
                case = cases[int(item["id"].split("-")[1])]
                comparator = AccuracyFactory.get_accuracy("single_bm")(CaseConfig(**case))
                row.update(comparator.compute_accuracy_result(actual, golden, "output_0.pt").model_dump())
            else:
                network.compare_results(actual, golden.to(dtype), dtype, item["id"])
                row["result"] = True
        except Exception as error:  # pylint: disable=broad-exception-caught
            # Keep missing/invalid outputs in the denominator.
            row.update(result=False, error_info=f"{type(error).__name__}: {error}")
        rows.append(row)
    report = {"groups": {group: {"total": sum(r["group"] == group for r in rows),
                                "passed": sum(r["group"] == group and r["result"] is True for r in rows)}
                         for group in ("atk", "network", "extra")}, "cases": rows}
    write_json(output / "accuracy.json", report)
    if any(not row["result"] for row in rows):
        raise RuntimeError(f"SiTU accuracy failure; see {output / 'accuracy.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "compare"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pin, cases = load_cases()
    environment = check_cpu_environment(pin)
    write_json(args.output / f"cpu-{args.phase}.json", environment)
    if args.phase == "prepare":
        prepare(args.output, pin, cases)
    else:
        compare(args.output, pin, cases)
    check_cpu_environment(pin)


if __name__ == "__main__":
    main()
