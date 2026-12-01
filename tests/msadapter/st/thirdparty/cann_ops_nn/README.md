# SiTU GLU paired acceptance

The original files in `upstream/situ_glu` are copied verbatim from the commit
and paths in `upstream.json`, under the included CANN license. The paired scope
is 90 ATK cases, 6 upstream network cases and 24 MS-owned numerical cases.
Public API and empty-input tests are separate. A2/A5 use identical assets.

```bash
DEVICE_ID=0 python -m pytest tests/msadapter/st/thirdparty/cann_ops_nn/test_situ_glu.py \
  --reference-python=/path/to/pinned-atk-python \
  --torch-npu-python=/path/to/real-pta-python --thirdparty-chip=A2 -v
```

For an official ops/vendor package build, pass its module name with
`--thirdparty-upstream-module=cann_ops_nn_vendor`. The default is `cann_ops_nn`.
Install a wheel from the fixed upstream commit; no package installation or JIT
is performed by the MSAdapter worker. The original upstream worker may use its
own normal bridge build process. Configure matching CANN/OPP before Python starts.

`situ_paired.py` owns input cases and parameter/view/stream handling. The shared
[paired tools](../README.md) run the original torch_npu API and MSAdapter in
separate processes, retain raw inputs and outputs, and compare actual outputs.
ATK cases keep `single_bm` parameters; network/extra cases retain the upstream
dtype-specific tolerances. No CPU golden is computed by this gate.

The original CPU diagnostic previously passed 13/90 ATK cases on A2 with CANN
9.3.0 beta.1. Real torch_npu reproduced the same 77 CPU failures and produced the
same numerical outputs as MSAdapter for all 90 inputs. These historical CPU
results remain diagnostic evidence; the paired gate checks the adapter against
the actual upstream result. They must not be relabeled as 90 CPU precision passes.

`situ_reference.py` retains the original standalone CPU prepare/compare diagnostic
path and exact upstream reference. It is not the primary paired comparison.
Outputs are temporary artifacts, not repository files. A5 has not been verified.
