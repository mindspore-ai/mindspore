# MSAdapter third-party packages

This directory ships compatibility packages inside the MindSpore wheel. The
`cann_ops_transformer` and `fla` packages currently provide importable namespaces only.
`cann_ops_nn.situ_glu` implements the native SiTU GLU forward API; see its
[package guide](cann_ops_nn/README.md). `fla_npu.ops.ascendc` additionally implements
`chunk_kda_fwd_finalize` through the installed upstream OPP. See its
[package guide](fla_npu/README.md). Importing these namespaces does
not import MindSpore, PyTorch, torch-npu, Triton, or a native operator library.
They do not declare upstream version numbers or export placeholder operators.

## Import paths

| Package | Available module paths |
| --- | --- |
| `cann_ops_transformer` | `cann_ops_transformer`, `cann_ops_transformer.ops` |
| `cann_ops_nn` | `cann_ops_nn`, `cann_ops_nn.ops`, `cann_ops_nn.ops.activation.situ_glu` |
| `fla` | `fla`, `fla.modules`, `fla.modules.conv`, `fla.ops`, `fla.ops.kda` |
| `fla_npu` | `fla_npu`, `fla_npu.ops`, `fla_npu.ops.ascendc` |

These modules keep the import paths used by callers. Importing a module does
not indicate that its operators are implemented. Importing an operator name
that has not been added raises the normal Python `ImportError`.

## Activate the import paths

From the repository root, source the
[path setup script](../../../../scripts/msadapter/set_thirdparty_path.sh):

```bash
source scripts/msadapter/set_thirdparty_path.sh
python -c 'import cann_ops_transformer.ops, cann_ops_nn.ops, fla.modules.conv, fla.ops.kda, fla_npu.ops.ascendc'
```

The script prepends `mindspore/python/mindspore` and its `msa_thirdparty`
directory to `PYTHONPATH`. It works from any working directory and retains
existing search paths. Repeated activation of the same directory leaves
`PYTHONPATH` unchanged.

To use the packages in an installed MindSpore wheel, pass the installed
`mindspore` package directory:

```bash
source scripts/msadapter/set_thirdparty_path.sh /path/to/site-packages/mindspore
```

Use the script before starting the Python process. The search paths also
expose the existing `torch` and `torch_npu` compatibility packages in this
directory; activate them before importing the corresponding upstream packages.
The script only sets `PYTHONPATH`; it does not import or initialize a runtime.
An ordinary `import mindspore` does not activate these paths.

## Operator backlog

The initial scope follows the `Xing4（运行核验）` column of
`model_api_dependencies_audit.csv`. The names below are the target interfaces;
`fla_npu.ops.ascendc.chunk_kda_fwd_finalize` and `cann_ops_nn.situ_glu` are implemented.

| Package | Interfaces observed in the successful Xing4 run |
| --- | --- |
| `cann_ops_transformer` | `block_attention_residuals`, `block_attention_residuals_backward`, `lightning_indexer`, `lightning_indexer_metadata`, `sparse_flash_attention_grad` |
| `fla_npu.ops.ascendc` | `causal_conv1d_fn`, `causal_conv1d_bwd`, `chunk_kda_fwd_prepare`, `chunk_fwd_h`, `chunk_kda_fwd_finalize`, `chunk_kda_bwd_prepare`, `chunk_gated_delta_rule_bwd_dhu`, `chunk_kda_bwd_finalize` |

The audit also lists optional paths that were not observed in that run:

- `cann_ops_nn`: `situ_glu`, `situ_glu_grad`, `mx_to_block_mx_quant`.
- `cann_ops_transformer`: `sparse_flash_mla`, `sparse_flash_mla_grad`,
  `sparse_flash_mla_metadata`, `sparse_lightning_indexer_kl_loss_grad`,
  `sparse_lightning_indexer_kl_loss_grad_metadata`.
- `fla.modules.conv`: `causal_conv1d`; `fla.ops.kda`: `chunk_kda`.

The conditional mHC path additionally requires
`cann_ops_transformer.ops.mhc_pre_sinkhorn` and
`cann_ops_transformer.ops.mhc_pre_sinkhorn_backward`. Its forward failed on
the audited shape, and its backward was not executed; these are not successful
execution evidence.

## Packaging and future additions

The existing `cmake/package.cmake` directory installation and `setup.py`
resource collection include these packages recursively. No independent wheel
or mandatory upstream dependency is added for the namespace skeletons.

Keep Python implementations within their owning package and export only the
interfaces that are implemented. Keep backend imports and native compilation
out of package initialization. When a CANN operator becomes available, its
package-level and `ops` exports should refer to the same implementation.

### Shared native bridge

All third-party C++ bindings share the `msa_thirdparty` CMake target, installed
as `mindspore/msa_thirdparty/_ms_ops.<Python ABI>.so` in an Ascend MindSpore wheel.
The C++ sources live under `csrc/<package>/`; add them to `csrc/CMakeLists.txt`
and register them in the single `csrc/bindings.cpp` entry point. Each package
uses a pybind submodule such as `_ms_ops.fla_npu` to keep operator names separate.

Python operator functions import the shared loader on first use:

```python
from mindspore.msa_thirdparty._extension import load_extension

bindings = load_extension().fla_npu
```

Keep this import inside the operator function so importing a compatibility
package does not initialize MindSpore. The loader imports the prebuilt module
and caches it; it never compiles code at runtime. ACLNN symbols are resolved
when their operator runs, so registering one package's bindings does not require
another package's upstream wheel or operator library. Pure Python/Triton
implementations do not need C++ registration.
