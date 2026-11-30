"""All vendored ATK cases: MSAdapter DUT against the original CPU golden."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pytest

from finalize_reference import PIN, TENSORS, digest, load_cases, write_json


def _cpu_phase(python, phase, output):
    """No adapter PYTHONPATH or torch_npu autoload in the CPU process."""
    worker = Path(__file__).with_name("finalize_reference.py")
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    env.pop("PYTHONPATH", None)
    command = [python, "-I", str(worker), phase, str(output)]
    with (output / f"{phase}.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                check=False, timeout=1800)
    if result.returncode:
        pytest.fail(f"CPU {phase} failed ({result.returncode}); see {output / (phase + '.log')}")


def test_chunk_kda_fwd_finalize_atk(request, record_property):
    """A2 and A5 run the same 200 cases; no device-specific selection or skip."""
    options = {name: request.config.getoption(name) for name in
               ("reference_python", "thirdparty_output", "thirdparty_chip")}
    missing = ["--" + name.replace("_", "-") for name, value in options.items() if not value]
    if missing:
        pytest.fail("ATK acceptance requires " + ", ".join(missing))
    pin, cases = load_cases()
    parent = Path(options["thirdparty_output"]).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="chunk_kda_fwd_finalize-", dir=parent))
    record_property("artifact_dir", str(output))
    print(f"Finalize ATK artifacts: {output}", flush=True)
    receipt = {"started": datetime.now(timezone.utc).isoformat(), "chip": options["thirdparty_chip"],
               "device_id": os.environ.get("DEVICE_ID", "0"), "total": len(cases),
               "upstream": pin, "pin_sha256": digest(PIN),
               "test_sha256": digest(__file__),
               "worker_sha256": digest(Path(__file__).with_name("finalize_reference.py")),
               "status": "running"}
    write_json(output / "run.json", receipt)
    try:
        _cpu_phase(options["reference_python"], "prepare", output)
        # Import the DUT only after the isolated CPU preparation has finished.
        import mindspore as ms
        import msadapter as torch
        from fla_npu.ops.ascendc import chunk_kda_fwd_finalize
        from mindspore.msa_thirdparty._extension import load_extension

        import inspect
        api_path = Path(inspect.getfile(chunk_kda_fwd_finalize)).resolve()
        expected = Path(torch.__file__).resolve().parent.parent / "msa_thirdparty" / "fla_npu"
        if not api_path.is_relative_to(expected):
            pytest.fail(f"Expected MSAdapter fla_npu under {expected}, got {api_path}")
        ms.set_context(mode=ms.PYNATIVE_MODE)
        ms.set_device("Ascend", int(receipt["device_id"]))
        extension = load_extension()
        receipt.update(mindspore=ms.__file__, msadapter=torch.__file__, api=str(api_path),
                       extension=extension.__file__, extension_sha256=digest(extension.__file__))
        write_json(output / "run.json", receipt)
        executions = []
        for case in cases:
            case_dir = output / str(case["id"])
            row = {"id": case["id"], "name": case["name"]}
            try:
                with np.load(case_dir / "inputs.npz", allow_pickle=False) as arrays:
                    inputs = [torch.tensor(arrays[name], dtype=torch.bfloat16) for name in TENSORS]
                attrs = json.loads((case_dir / "attrs.json").read_text(encoding="utf-8"))
                actual = chunk_kda_fwd_finalize(*inputs, **attrs)
                if not isinstance(actual, ms.Tensor) or actual.dtype != ms.bfloat16:
                    raise TypeError("Expected MindSpore BF16 output")
                np.save(case_dir / "actual.npy", actual.astype(ms.float32).asnumpy())
                row["executed"] = True
            except Exception as error:  # Retain failed cases for the original ATK denominator.
                row.update(executed=False, error=f"{type(error).__name__}: {error}")
            executions.append(row)
        write_json(output / "execution.json", executions)
        _cpu_phase(options["reference_python"], "compare", output)
        report = json.loads((output / "accuracy.json").read_text(encoding="utf-8"))
        assert report["total"] == report["passed"] == len(cases) == 200
        assert all(row["executed"] for row in executions)
        receipt["status"] = "passed"
    finally:
        if receipt["status"] == "running":
            receipt["status"] = "failed"
        receipt["finished"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "run.json", receipt)
