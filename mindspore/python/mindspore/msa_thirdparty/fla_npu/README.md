# FLA NPU adapter

`fla_npu.ops.ascendc.chunk_kda_fwd_finalize` implements the raw KDA forward
finalize stage for Ascend PyNative. `npu_chunk_kda_fwd_finalize` is an alias.
Other FLA NPU operators and automatic differentiation are not implemented.

The adapter uses the upstream wheel's OPP. Install the wheel for your chip
in the Python environment that runs MindSpore, and activate the matching CANN
environment before starting Python. Importing this adapter checks installed
metadata and requires exactly one of `flash-linear-attention-npu-a2`,
`flash-linear-attention-npu-a3`, or `flash-linear-attention-npu-a5`, at version
`>=26.10.0`. Missing, too-old, invalid-version, or conflicting distributions
raise `ImportError` with installation guidance. The check does not import
upstream Python code, MindSpore, PyTorch, or the native extension.

This numeric minimum follows the HyperParallel qualification source
[`131fd3e937bd7607e372cf80c1022a80ed5fb853`](https://github.com/flashserve/flash-linear-attention-npu/commit/131fd3e937bd7607e372cf80c1022a80ed5fb853),
whose default main-source wheel version is `26.10.0+main.dev131fd3e`.
HyperParallel pins that source revision rather than a released-wheel minimum.
A version check alone does not establish commit ancestry, operator completeness,
ABI compatibility, or whether the active OPP paths refer to that distribution.
Runtime ACLNN checks still apply. The tested artifact is
`flash-linear-attention-npu-a2==26.10.0` on Ascend910B3 with CANN 9.0.0.
A3/A5 use the same bridge but have not been device-tested here.

```bash
python -m pip install --no-deps /path/to/flash_linear_attention_npu_a2-26.10.0-py3-none-manylinux_2_34_aarch64.whl
source /path/to/cann/set_env.sh
# Expose the installed adapter before the upstream Python package.
export PYTHONPATH=/path/to/site-packages/mindspore/msa_thirdparty${PYTHONPATH:+:$PYTHONPATH}
```

`--no-deps` is suitable when the wheel is used only as the OPP provider for
MindSpore. Running upstream Python tests additionally requires the upstream
PyTorch/torch-npu dependencies. The wheel's startup `.pth` normally adds its
vendor directory to `ASCEND_CUSTOM_OPP_PATH`. If this startup hook is disabled,
configure that vendor directory before Python starts. The adapter reads
distribution metadata only for this version check; it does not locate binary
artifacts through metadata, change OPP paths, or copy/rebuild upstream binaries.

The Ascend MindSpore build compiles the MSAdapter third-party C++ bindings into
one shared `mindspore.msa_thirdparty._ms_ops` extension and includes it in the
MindSpore wheel. FLA NPU bindings live in its `fla_npu` submodule. The first operator
call imports that prebuilt module; runtime use does not require a compiler,
Ninja, or development headers, and never falls back to JIT compilation.
The module must match the installed MindSpore, Python ABI and architecture.
`PyboostRunner` manages device memory, workspace and the current stream;
MindSpore's existing ACLNN loader resolves both phases of
`aclnnChunkKdaFwdFinalize`. The bridge supplies ND descriptors because the
26.10.0 OPP rejects the generic rank-based NCHW/NCL descriptors.

All four inputs and the output are BF16, K = V = 128, and chunk size is 64.
Inputs are head-major; the output can be BSND, BNSD, TND or NTD. States use
`[B, C, H, K, V]` (or `[B, C, H, V, K]` when `state_v_first=True`).
Sequence offsets and explicit chunk indices are optional host integer arrays.
See the Python API docstring for the full contract and runnable example, and
[the Chinese API reference](docs/chunk_kda_fwd_finalize_zh.rst).

The local system test is
`tests/msadapter/st/thirdparty/fla_npu/test_chunk_kda_fwd_finalize.py`.
It requires the standalone `msadapter` import to be configured as well as
the `fla_npu` adapter. Keep the standard library ahead of the enclosing
`mindspore` directory when exposing `msadapter`; putting that entire directory
at the front of `PYTHONPATH` can shadow standard-library modules.

The primary comparison uses the upstream
`tests/atk/chunk_kda_fwd_finalize/atk_chunk_kda_fwd_finalize.json` and its
original input preprocessing. The ATK gate compares MSAdapter outputs against
the real installed fla_npu + torch_npu path on the same inputs, preserving the
original comparison parameters and 200-case scope. CPU references remain optional
diagnostics; they do not gate this paired test. Shared tools and invocation are
documented in `tests/msadapter/st/thirdparty/README.md`.

For source development, build the `msa_thirdparty` CMake target in a configured
Ascend MindSpore build and use the installed/staged package. A Python-only
source checkout does not contain the native extension. CPU-only and device
plugin-only builds do not build this module. Package import performs the
upstream version check; framework and native-extension loading remain lazy.

Add each new C++ operator under `../csrc/fla_npu/` and to the shared
`../csrc/CMakeLists.txt` target. Declare its registration function in
`../csrc/fla_npu/bindings.h`, and register it on the `fla_npu` submodule in
`../csrc/bindings.cpp`. Keep the single `PYBIND11_MODULE` there. Python wrappers
import `mindspore.msa_thirdparty._extension.load_extension` inside the operator
function and call `load_extension().fla_npu.<operator>`.
ACLNN symbols are resolved when the corresponding operator runs, not during
module registration, so a missing upstream operator does not prevent loading
other bindings. Building the adapter does not require the upstream wheel or
link against its PyTorch bridge or `libcust_opapi.so`.
