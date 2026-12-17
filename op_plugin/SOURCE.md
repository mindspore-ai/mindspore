# Source provenance

Imported from https://gitcode.com/mindspore/mindspore_op_plugin at commit
`c9f5ecc29dc496fa403b15ac2d249c5cfaa31e92` (version 0.3.0). The source and
its tests are distributed under the accompanying Apache-2.0 license. The
upstream CMake build uses the Torch selected by MindSpore and generates the
registry in the build directory.

The integrated plugin shares MindSpore's `custom_kernel_input_info.h`; strings
cross the plugin boundary as bytes because MindSpore and Torch can use different
libstdc++ string ABIs. The upstream build, Torch selection and packaging scripts
are retained. In component mode, the build stages the native plugin and Torch
runtime closure for the MindSpore unified wheel instead of an independent wheel.

The build environment must contain the supported CPU Torch. The upstream bundled
LibTorch archives and LFS binaries were not imported into MindSpore; standalone
builds in this repository also require a suitable installed Torch.

Run `scripts/build_unified.sh` from the MindSpore root. `MAX_JOBS` controls
parallelism for the plugin and source builds of torch_npu. The unified build
defaults to eight plugin jobs when `MAX_JOBS` is unset. The unified wheel contains the plugin,
its actual Torch CPU shared-library closure and Torch distribution licenses.
Inspect it with `scripts/packaging/check_unified.py --wheel <wheel> --require-op-plugin`.

The CPU plugin does not require the Python `torch` package at runtime. Native
TorchNPU Python functionality still needs its own compatible Python Torch. An
incompatible installed Python Torch or already loaded runtime is rejected before
plugin loading; other Torch libraries loaded later must use the same build to
avoid conflicts between shared libraries. `MS_OP_PLUGIN_PATH` explicitly selects
an external plugin and must be set before importing MSAdapter. The built-in plugin
is initialized by `mindspore.msadapter` startup; importing MindSpore alone does not
activate it or set `MS_OP_PLUGIN_PATH`. Import MSAdapter before executing any
MindSpore operators so the native kernel caches see the plugin configuration.
