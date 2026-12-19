# mindspore_op_plugin

> This copy is integrated into the MindSpore repository. See [SOURCE.md](SOURCE.md)
> for the unified build and component staging workflow. The original bundled
> LibTorch archives are not included here; use the configured installed Torch.

![MindSpore Logo][ms-logo]

[![LICENSE][license-badge]][license-link]
[![PRs Welcome][prs-badge]][prs-link]

[查看中文](./README_CN.md)

<!-- TOC -->

- [mindspore_op_plugin Introduction](#mindspore_op_plugin-introduction)
    - [Key Features](#key-features)
    - [How It Works](#how-it-works)
- [Installation](#installation)
    - [Runtime Requirements](#runtime-requirements)
    - [Build from Source](#build-from-source)
    - [Install via WHL Package](#install-via-whl-package)
    - [Verify Installation](#verify-installation)
- [Quick Start](#quick-start)
- [Testing](#testing)
    - [Run Test Cases](#run-test-cases)
    - [Test Case Description](#test-case-description)
- [Development Guide](#development-guide)
    - [Operator Adaptation Development](#operator-adaptation-development)
    - [Test Case Development](#test-case-development)
- [Documentation](#documentation)
- [Community](#community)
    - [Communication](#communication)
- [Contribution](#contribution)
- [License](#license)

<!-- /TOC -->

## mindspore_op_plugin Introduction

`mindspore_op_plugin` is an operator plugin library for MindSpore that quickly extends CPU/GPU operator functionality
by directly calling ATen operators from libtorch. This plugin library provides rich operator support for MindSpore,
enabling developers to quickly extend MindSpore's operator capabilities without implementing each operator from scratch.

**Repository**: [mindspore_op_plugin: op_plugin for mindspore](https://gitcode.com/mindspore/mindspore_op_plugin)

[**List of supported operators**](SUPPORTED_OPS.md)

### Key Features

- **Rapid Operator Extension**: Quickly add new operator support to MindSpore by reusing PyTorch's ATen operator library
- **High Performance**: Direct calls to underlying ATen operators with performance close to native implementations
- **Easy Development**: Provides simple adaptation interfaces, lowering the barrier to operator development
- **Complete Support**: Supports forward and backward operators, multiple interface forms (Tensor, NN, functional)

### How It Works

This plugin library is implemented based on PyTorch's ATen operator library, converting MindSpore operator calls
to ATen operator calls through an adaptation layer. The workflow is as follows:

1. **Operator Registration**: Register plugin operators in MindSpore
2. **Call Conversion**: Convert MindSpore Tensors to PyTorch Tensors
3. **Operator Execution**: Call corresponding ATen operators for computation
4. **Result Return**: Convert computation results back to MindSpore Tensors

This design enables developers to quickly adapt new operators without worrying about underlying implementation details.

## Installation

### Runtime Requirements

- **Python** ≥ 3.9
- **NumPy** `>=1.20.0, <2.0.0`
- **MindSpore** `>= 2.8.0`

### Historical Release Notes

#### Historical Compatibility Matrix for MindSpore and mindspore_op_plugin

| MindSpore Version | mindspore_op_plugin Version | Notes |
| ----------------- | --------------------------- | ----- |
| r2.8.0            | r0.2.0                      | CPU   |
| r2.7.2            | r0.1.0                      | CPU   |

#### Historical Release Downloads

We provide prebuilt WHL packages for direct download.

| Architecture | Python Version | File Name                                        | Download Link                                                                                                                                                                                                                                                                            |
| ------------ | -------------- | ------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| x86_64       | Python3.9      | ms_op_plugin-0.2.0-cp39-cp39-linux_x86_64.whl    | [https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/x86_64/ms_op_plugin-0.2.0-cp39-cp39-linux_x86_64.whl](https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/x86_64/ms_op_plugin-0.2.0-cp39-cp39-linux_x86_64.whl)         |
| x86_64       | Python3.10     | ms_op_plugin-0.2.0-cp310-cp310-linux_x86_64.whl  | [https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/x86_64/ms_op_plugin-0.2.0-cp310-cp310-linux_x86_64.whl](https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/x86_64/ms_op_plugin-0.2.0-cp310-cp310-linux_x86_64.whl)     |
| x86_64       | Python3.11     | ms_op_plugin-0.2.0-cp311-cp311-linux_x86_64.whl  | [https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/x86_64/ms_op_plugin-0.2.0-cp311-cp311-linux_x86_64.whl](https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/x86_64/ms_op_plugin-0.2.0-cp311-cp311-linux_x86_64.whl)     |
| aarch64      | Python3.9      | ms_op_plugin-0.2.0-cp39-cp39-linux_aarch64.whl   | [https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/aarch64/ms_op_plugin-0.2.0-cp39-cp39-linux_aarch64.whl](https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/aarch64/ms_op_plugin-0.2.0-cp39-cp39-linux_aarch64.whl)     |
| aarch64      | Python3.10     | ms_op_plugin-0.2.0-cp310-cp310-linux_aarch64.whl | [https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/aarch64/ms_op_plugin-0.2.0-cp310-cp310-linux_aarch64.whl](https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/aarch64/ms_op_plugin-0.2.0-cp310-cp310-linux_aarch64.whl) |
| aarch64      | Python3.11     | ms_op_plugin-0.2.0-cp311-cp311-linux_aarch64.whl | [https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/aarch64/ms_op_plugin-0.2.0-cp311-cp311-linux_aarch64.whl](https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/aarch64/ms_op_plugin-0.2.0-cp311-cp311-linux_aarch64.whl) |

### Operating System Support

The repository now bundles a trimmed `libtorch 2.7.1` runtime set instead of full upstream packages.
Runtime libraries are stored under `third_party/libtorch/lib/<os>/<arch>`, and the corresponding bundled headers
are prepared automatically during source builds.

Validated source-build targets are:

| OS      | Architecture | Compilation toolchain expectation                                        | Status        |
| ------- | ------------ | ------------------------------------------------------------------------ | ------------- |
| Linux   | x86_64       | GCC 9-11.3, CMake >= 3.14.0                                              | Supported     |
| Linux   | aarch64      | GCC 9-11.3, CMake >= 3.14.0                                              | Supported     |
| Windows | x86_64       | Visual Studio 2022 17.0 or newer, MSVC, Ninja, tar                       | Supported     |
| Windows | arm64        | Visual Studio 2022 17.0 or newer, MSVC, Ninja, tar                       | Supported     |
| macOS   | arm64        | macOS >= 11.0, Xcode Command Line Tools / Apple clang with C++17 support | Supported     |
| macOS   | x86_64       | Not supported                                                            | Not supported |

> **Note**: To run in the same process with PyTorch, use a plugin built for the installed PyTorch version.
> Builds use the headers, runtime libraries and ABI of an installed, supported CPU PyTorch; otherwise,
> they use the default version 2.7.1. Mixing versions may cause shared library conflicts, missing symbols
> and undefined behavior.
>
> **Note**: The project checks the PyTorch version on `import ms_op_plugin`. If the installed PyTorch version
> does not match the plugin's Torch build version,
> import raises `RuntimeError`. If Torch is not installed, this check is skipped. Direct wheel installation
> (`pip install ms_op_plugin-*.whl`) does not execute this import-time check.
> This checks package versions, not the actual libraries loaded or an external plugin specified by PATH.
>
> The installed package provides `ms_op_plugin.__version__` and a `.commit_id` file in its package directory.
> The commit is recorded at CMake configuration time; unavailable Git information is recorded as `unknown`.
>
> **Note**: On `import ms_op_plugin`, the project also sets `MS_OP_PLUGIN_PATH` for the current Python process
> if it is not already set. If `MS_OP_PLUGIN_PATH` is already set by the user, it prints an English info log
> and keeps the existing value unchanged.

### Build from Source

#### 1. Install MindSpore

##### Option 1: Install from Official Website (Recommended)

Download and install the latest version of MindSpore from the
[MindSpore Official Website](https://www.mindspore.cn/install), or install 2.8.0 with:

```bash
pip install mindspore==2.8.0 -i https://repo.mindspore.cn/pypi/simple --trusted-host repo.mindspore.cn --extra-index-url https://repo.huaweicloud.com/repository/pypi/simple
```

##### Option 2: Build from Source

```bash
git clone https://gitcode.com/mindspore/mindspore.git
cd mindspore
bash build.sh -e cpu -t off -z -j32
pip install output/mindspore-*.whl
```

> **Note**: Building MindSpore from source is not required.
> Users can also download and install the latest MindSpore version directly from the official website.
>
> **Note**: The source build entrypoints prepare bundled libtorch build artifacts automatically.
> If required bundled objects are missing locally, the build fetches them through Git LFS.

#### Build and Install mindspore_op_plugin on Linux

##### Environment Checklist

- **CMake** ≥ 3.14.0
- **GCC** ≥ 9.0 for Linux source builds
- **Python** ≥ 3.9
- **NumPy** `>=1.20.0, <2.0.0`
- **Git** with LFS support for source builds from the Git repository

Developers can install by building from source:

```bash
git clone https://gitcode.com/mindspore/mindspore_op_plugin
cd mindspore_op_plugin
bash build.sh
source env.source
```

> **Note**: After running `source env.source`, MindSpore links against the `libms_op_plugin.so`
> built in the current workspace, which is convenient for development and debugging.
> For testers and end users, wheel installation is recommended.

#### Build and Install mindspore_op_plugin on Windows

This section explains how to quickly build and install mindspore_op_plugin from source on a CPU Windows environment.

##### Environment Checklist

- Windows 10/11, x86_64 or arm64 OS.
- Microsoft Visual Studio 2022 17.0 or newer installed.
    - Workloads: Desktop development with C++, Universal Windows Platform development.
    - Individual components: C++ CMake tools for Windows.
- MSVC toolset and `ninja` available in `Path` (`build.bat` checks both before configuring).
- Microsoft Visual C++ Redistributable available at runtime.
    - On Windows arm64, upstream `libtorch 2.7.1` also depends on `VCOMP140.DLL` (OpenMP runtime).
- CMake ≥ 3.14.0 installed and added to `Path` (no non-ASCII characters in the path).
- Python installed (>=3.9.0).
- wheel installed.
- NumPy installed (`>=1.20.0, <2.0.0`).
- `tar` available in `Path` so `build.bat` can prepare bundled libtorch build artifacts.
- Git with LFS support available so `build.bat` can fetch bundled build artifacts on demand.

The repo keeps only the runtime `.dll`/import `.lib` files needed for build and packaging under
`third_party/libtorch/lib/win/<arch>`.

Build on Windows with `.\build.bat`. MSVC and Ninja are required:

```bat
.\build.bat
```

Incremental build is enabled by default. To do a clean build:

```bat
.\build.bat clean
```

> **Note**: If multiple Python versions are installed, CMake will select one automatically.
> Ensure `python`/`pip` match a supported target version (for example, Python 3.9 / 3.10 / 3.11).

After building from source, set environment variables before running tests or examples:

CMD:

```bat
call env.bat
```

PowerShell:

```bat
. .\env.ps1
```

Alternatively, install the wheel package (recommended) to avoid manual `PYTHONPATH` setup:

```bat
pip install output\ms_op_plugin-*.whl
```

#### Build and Install mindspore_op_plugin on macOS

##### Environment Checklist

- macOS ≥ 11.0 (Big Sur)
- Xcode Command Line Tools installed, with Apple clang that supports C++17:

  ```bash
  xcode-select --install
  ```

- CMake ≥ 3.14.0 installed:

  ```bash
  brew install cmake
  ```

- Python ≥ 3.9 installed
- Git with LFS support available so `build.sh` can fetch bundled build artifacts on demand.
- `tar` available so `build.sh` can prepare bundled libtorch build artifacts.

> **Note**: macOS currently supports only native Apple Silicon arm64 environments.
> The bundled `libtorch 2.7.1` layout in this repository does not support macOS x86_64.

##### Build op_plugin

```bash
git clone https://gitcode.com/mindspore/mindspore_op_plugin
cd mindspore_op_plugin
bash build.sh
source env.source
```

### Install via WHL Package

Testers or users can install and use via WHL package:

```bash
pip install ms_op_plugin-*.whl
```

It is recommended to import the package once at the entry of your script to prepare the environment for the
current process:

```bash
python -c "import ms_op_plugin"
```

### Verify Installation

Run the following command to verify the installation:

```bash
python tests/run_tests.py
```

If all functional test cases pass, the environment is ready.
To run performance test cases, use the `--type performance` parameter.

You can also quickly verify that import succeeds and the Torch version check passes:

```bash
python -c "import ms_op_plugin"
```

## Quick Start

After installation and setting environment variables, MindSpore will automatically load operator implementations
from the plugin library. Here is a simple usage example:

```python
import mindspore as ms
import ms_op_plugin
from mindspore import Tensor, mint
import numpy as np

# Set running mode
ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")

# Use operators from the plugin library
x = Tensor(np.array([1.0, 2.0, 3.0]).astype(np.float32))
y = mint.sin(x)
print(y)
```

For more usage examples, please refer to the test cases in the `tests/st/mint/` directory.

## Testing

### Run Test Cases

Run functional test cases with level0 and level1 by default:

```bash
python tests/run_tests.py
```

Run functional test cases (default):

```bash
python tests/run_tests.py --type functional
```

Run performance test cases:

```bash
python tests/run_tests.py --type performance
```

Run test cases for a specific level:

```bash
python tests/run_tests.py --level level0
```

Run test cases for all levels (no level filter):

```bash
python tests/run_tests.py --level all
```

Run all test cases (functional + performance):

```bash
python tests/run_tests.py --type all
```

Run functional test cases for a specific operator:

```bash
python tests/run_tests.py --type functional --op abs
```

Run performance test cases for a specific operator:

```bash
python tests/run_tests.py --type performance --op abs
```

Run all test cases (functional + performance) for a specific operator:

```bash
python tests/run_tests.py --type all --op abs
```

### Test Case Description

Test cases are divided into two categories:

- **Functional Test Cases** (`test_*.py`): Verify operator correctness and are marked as `level0`, `level1`, etc.
    - `level0`: core test cases, typically executed in CI
    - `level1`: extended coverage (e.g., dtype coverage, edge/special inputs), used as supplemental verification
- **Performance Test Cases** (`test_perf_*.py`): Verify operator performance, typically marked as `level1`,
  used for performance regression testing

For detailed test case development specifications, please refer to the [Development Guide](#development-guide).

## Development Guide

### Operator Adaptation Development

This plugin library extends MindSpore operators by directly calling ATen operators from libtorch. In practice, an
operator adaptation should ensure both **forward** execution and **backward (gradient)** execution can work end-to-end.

#### 1. Identify the forward primitive name

- **Primitive definition**: typically under `mindspore/ops/op_def/yaml/<op>_op.yaml`
- **Primitive naming**: gradient registrations often use the capitalized primitive name (e.g. `sin` -> `Sin`). If unsure, follow the source search result

#### 2. Choose the ATen interface (forward)

ATen operator interfaces are located in the `./third_party/libtorch/include/` directory. This directory is prepared
automatically during source builds. Choose the adaptation pattern
based on the ATen API shape:

- **Operators with `out` output parameters**: Prefer `at::xxx_out()` to write results into the output Tensor directly
- **Operators without `out` output parameters**: Use `at::xxx()` and then copy results into the output Tensor via `copy_()`

#### 3. Forward adaptation example (with out parameter)

```cpp
extern "C" int Sin(int nparam, void **params, int *ndims, int64_t **shapes,
                   const char **dtypes, void *stream, void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  auto at_input = tensors[0];
  auto at_output = tensors[1];
  at::sin_out(at_output, at_input);
  return 0;
}
```

#### 4. Backward / gradient dependency discovery (how to locate what you must adapt)

In MindSpore, the "backward operator" is not always an independent `XXXGrad` primitive:

- **Composed bprop**: the gradient is built from basic primitives (e.g. `Sin` uses `Cos` and `Mul`), so there is no dedicated `SinGrad`
- **Dedicated Grad primitive**: the bprop explicitly invokes `XXXGrad` (e.g. `Emit("AsinGrad", ...)`), so `AsinGrad` must be adapted

Recommended steps to derive what must be adapted for backward:

1. **Locate the bprop / grad definition entry**

    - Prefer the C++ expander path: search `REG_BPROP_BUILDER("<PrimName>")` under
      `mindspore/ccsrc/frontend/expander/grad/`
        - For example, `REG_BPROP_BUILDER("Sin")` can be found in
          `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc`
    - If not found, check Python-side grad registrations: search for `bprop_getters.register` / `get_bprop` under
      `mindspore/python/mindspore/ops/_grad_experimental/` (and related directories)
2. **Derive the "backward operator" from the bprop implementation**

    - If you see `Emit("XXXGrad", {...})` (or `P.XXXGrad()` in Python), then `XXXGrad` is the dedicated backward primitive
      that must be adapted in the plugin
    - If the bprop is built from basic primitives (`Mul` / `Add` / `Cos` / `Neg`, etc.), then there is no dedicated
      `XXXGrad`; you must ensure those dependency primitives are available in the plugin
3. **If `XXXGrad` exists, confirm its primitive signature**

    - Search `mindspore/ops/op_def/yaml/` for `xxx_grad_op.yaml`, or search for `XXXGrad:` to locate its inputs/outputs definition

#### 5. Adaptation specifications

1. Each operator has a separate `.cc` file, with filename matching the operator primitive name,
   using lowercase with underscores
2. Operator primitive definitions are located in the `mindspore/ops/op_def/yaml/` directory
3. Adaptation function name matches the operator primitive name, using camelCase style
4. Use `ConvertToATenTensors` to convert MS Tensors to PyTorch Tensors

### Test Case Development

**Functional Test Case Requirements**:

- Filename matches the interface name being tested
- Mark `level_mark` based on importance
    - Recommend `level0` for CI test cases
    - Recommend `level1` for extended coverage (e.g., dtype coverage)
- Follow MindSpore main repository standards

For common questions, please refer to:
[op_plugin Operator Development FAQ](https://gitcode.com/mindspore/mindspore_op_plugin/discussions)

## Documentation

- [0.2.0 Release Notes](RELEASE.md)
- [Supported Operator List](SUPPORTED_OPS.md)
- [op_plugin Operator Development FAQ](https://gitcode.com/mindspore/mindspore_op_plugin/discussions)
- [op plugin Operator Test Acceptance Specification](https://gitcode.com/mindspore/mindspore_op_plugin/discussions)

## Community

### Communication

- **Issue Reporting**: [Gitee Issues](https://gitcode.com/mindspore/mindspore_op_plugin/issues)
- **Pull Request**: [Gitee Pull Requests](https://gitcode.com/mindspore/mindspore_op_plugin/pulls)

## Contribution

Contributions are welcome! For more details, please refer to our [Contributing Guide](CONTRIBUTING.md).

**Contribution Process**:

1. Fork the repository
2. Create Feat_xxx branch
3. Commit your code
4. Create Pull Request

**Code Acceptance Specifications**:

For detailed code acceptance specifications, please refer to:
[op plugin Operator Test Acceptance Specification](https://gitcode.com/mindspore/mindspore_op_plugin/discussions)

**Delivery Requirements**:

- **Supported Interfaces**: Tensor, NN, functional
- **Adaptation Direction**: Forward and backward operators
- **Supported Modes**: KBK, Pynative
- **Accuracy Requirements**: CPU forward and backward accuracy compared with Torch 2.1, deviation is 0

## License

[Apache License 2.0](LICENSE)

[ms-logo]: https://raw.gitcode.com/img_proxy?p=https://gitee.com/mindspore/mindspore/raw/master/docs/MindSpore-logo.png
[license-badge]: https://img.shields.io/github/license/mindspore-ai/mindspore.svg?style=flat-square
[license-link]: https://github.com/mindspore-ai/mindspore/blob/master/LICENSE
[prs-badge]: https://img.shields.io/badge/PRs-welcome-brightgreen.svg?style=flat-square
[prs-link]: https://gitcode.com/mindspore/mindspore_op_plugin/pulls
