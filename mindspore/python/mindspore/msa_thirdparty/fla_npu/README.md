# FLA NPU compatibility namespace

This package preserves the `fla_npu`, `fla_npu.ops`, and `fla_npu.ops.ascendc`
import paths. It currently exports no operators and requires no upstream wheel
for namespace imports. Add each implemented operator and its actual runtime
dependency checks together; do not export placeholders.

Native operators use the shared `mindspore.msa_thirdparty._ms_ops` extension.
See the [third-party package guide](../README.md) for source layout and loading.
