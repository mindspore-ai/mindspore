# MSAdapter third-party operator tests

Tests are grouped by public library (`cann_ops_nn/`, `fla_npu/`, and future
`cann_ops_transformer/`), with shared paired ATK utilities in `common/`.
Operator directories own their pinned upstream JSON, executor, licenses, parameter
handling and public call binding. They do not duplicate process or artifact code.

## Paired ATK acceptance

Every third-party ATK entry generates its inputs once using the pinned ATK
configuration and original preprocessing, then runs two isolated Python workers
sequentially: the original third-party package with real PyTorch + torch_npu,
and the MSAdapter package with MindSpore. Both use the same input payloads,
attributes, device and native CANN/OPP provider. Neither worker imports the other
framework. The adapter worker verifies its API and shared extension paths.

The comparison worker uses real CPU PyTorch and the pinned ATK comparator with
the original case's parameters. The reference is the real torch_npu output,
not a CPU formula. Low-precision reference outputs are widened losslessly to
FP32 when required by ATK's comparator dtype pair; the DUT dtype is retained for
threshold selection. Output dtype, shape and return structure must match.
Errors, missing files, non-finite outputs and changed payload hashes fail the
case. Two matching exceptions are never counted as an accuracy pass.

CPU reference implementations remain untouched as diagnostic assets. They are
not executed by the paired ATK gate. Ordinary MS system tests keep their own
independent references and assertions.

```bash
DEVICE_ID=0 python -m pytest \
  tests/msadapter/st/thirdparty/fla_npu/test_chunk_kda_fwd_finalize_atk.py \
  --reference-python=/path/to/pinned-atk-python \
  --torch-npu-python=/path/to/real-upstream-python \
  --thirdparty-chip=A2 -v
```

Use the same commands and assets on A5, changing only the chip label/device.
The chip option records the target; it never filters cases. Required dependencies
fail explicitly rather than skip. The reference interpreter needs the versions
and ATK hashes in the operator's `upstream.json`. The upstream interpreter needs
real PyTorch, torch_npu, ATK and the fixed upstream third-party package.

`--thirdparty-output` optionally selects an artifact parent. Without it a new
system temporary directory is created. Artifacts are not committed or deleted
at the end of pytest, so a failed run remains inspectable until manually cleaned.
Source/SDK development can explicitly supply `--msadapter-path` (directory
containing msadapter) and `--msadapter-mindspore-path` (staged mindspore directory).
These options affect only the adapter worker. Installed builds do not need them.

## Shared utilities and artifacts

- `common/runner.py`: fresh run directory, sequential isolated subprocesses,
  fixed case scope, logs, timeouts and run receipt.
- `common/artifacts.py`: input hashes and native dtype NPZ, BF16 uint16 payloads,
  ATK `.pt` reference outputs, return structure and file integrity.
- `common/worker.py`: phase execution, framework/API provenance, matching native
  providers, per-case comparison and full-denominator summary.

Each case directory contains `tensors.npz`, a `torch_npu/` directory with ATK
`output_*.pt`, a `msadapter/` directory with `outputs.npz`, output metadata and
`comparison.json`. `paired-cases.json` records attributes, dtypes, shapes and input
hashes. `run.json`, the worker runtime/execution records and `summary.json` retain
versions, loaded library hashes, case counts and per-output errors/bitwise checks.
Nested returns preserve tuple/list/dict structure and scalar values.

## Current scope

- `fla_npu/test_chunk_kda_fwd_finalize_atk.py`: 200 original ATK cases using
  `mixed_tolerance_bm`, paired against the original installed fla_npu API.
- `cann_ops_nn/test_situ_glu.py`: 90 ATK cases using `single_bm`, plus 6 upstream
  network cases and 24 view/branch/stream cases with the upstream dtype tolerances.
  Contract/empty tests are separate from these numerical comparisons.
- `fla_npu/test_chunk_kda_fwd_finalize.py`: 19 ordinary MS regression cases,
  including numerical and invalid-input checks. This entry requires no ATK or
  upstream torch_npu worker.

The JSON files in the PR define case scope; PR prose reports outcomes, not a
second per-case checklist. CPU diagnostic failures and paired accuracy results
must be labeled separately in reports.
