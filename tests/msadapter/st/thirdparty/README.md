# MSAdapter third-party operator tests

Tests are grouped by public library, such as `fla_npu/`, `fla/`,
`cann_ops_transformer/`, and `cann_ops_nn/`. Add each library's tests in its own
directory; shared options belong in this directory's `conftest.py`.
Currently the Finalize tests live in `fla_npu/`.

## Chunk KDA forward finalize

`fla_npu/test_chunk_kda_fwd_finalize.py` retains the 19 ordinary ST cases:
16 numerical layout/variable-length/state-orientation cases, one numerical
metadata/stream case, and two invalid-layout cases. Numerical checks use the
existing independent NumPy reference and unchanged tolerances.

`fla_npu/test_chunk_kda_fwd_finalize_atk.py` is one pytest entry that runs all
200 cases from the vendored upstream JSON. It uses the original ATK input
generator (default case-ID seed), original executor preprocessing and CPU
reference, and original `mixed_tolerance_bm` comparator. CPU computation
accumulates in FP64 and emits FP32 golden data, matching the upstream executor.
There is no real torch_npu NPU baseline. The two suites retain separate counts
and accuracy standards; one successful pytest ATK entry means 200 successful
comparisons in `accuracy.json`.

### Environment and invocation

The DUT Python must have an Ascend MindSpore build with the prebuilt shared
`mindspore.msa_thirdparty._ms_ops`, MSAdapter aliases on its import path, and a
compatible upstream fla_npu wheel providing the OPP. Use the project's
`scripts/msadapter/set_thirdparty_path.sh` with that MindSpore package directory.
The ATK test checks that the imported Finalize API belongs to MSAdapter.

Use a separate reference Python with real CPU PyTorch and ATK. Exact tested
versions and critical ATK source hashes are recorded in `fla_npu/upstream.json`;
currently ATK 26.9.8, CPU PyTorch 2.13.0+cpu, and NumPy 1.26.4. The worker runs
with Python isolation (`-I`), no adapter `PYTHONPATH`, and torch backend autoload
disabled. A missing or mismatched dependency fails acceptance instead of skipping.

From the MindSpore checkout, with `REFERENCE_PYTHON` set to that interpreter and
`TEST_OUTPUT` set to an artifact directory outside the checkout:

```bash
DEVICE_ID=0 python -m pytest tests/msadapter/st/thirdparty/fla_npu -v \
  --reference-python="$REFERENCE_PYTHON" \
  --thirdparty-output="$TEST_OUTPUT" --thirdparty-chip=A2 \
  --junitxml="$TEST_OUTPUT/finalize-A2.xml"
```

Use the same checkout and command on A5, changing the chip label, device and
report filename. The chip label records the verified machine type; it does
not detect hardware or select a different case subset. Do not use `-k` or
`--ignore` for full acceptance. Ordinary ST can also be run alone by selecting
its file, without the reference interpreter or ATK options.

Each ATK run creates a fresh artifact subdirectory containing losslessly
transported BF16 inputs (stored as FP32 NPZ), attributes, FP32 CPU golden data,
BF16 DUT outputs (stored as FP32 NPY), input hashes, execution results,
per-case accuracy results, dependency/module provenance, timestamps and logs.
No tensors or results are written into the source tree. Failed or missing DUT
outputs remain in the 200-case denominator. Keep JUnit alongside these artifacts
to retain ordinary ST failures as well as ATK initialization failures.

Upstream JSON and executor are copied verbatim under `fla_npu/upstream/` with
source commit and license notices. Changes to scope or reference are reviewed
as test changes in the PR; PR prose only needs the test entry and results.
