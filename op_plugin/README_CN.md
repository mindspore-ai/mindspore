# mindspore_op_plugin

![MindSpore标志](https://raw.gitcode.com/img_proxy?p=https://gitee.com/mindspore/mindspore/raw/master/docs/MindSpore-logo.png "MindSpore logo")

[![LICENSE][license-badge]][license-link]
[![PRs Welcome][prs-badge]][prs-link]

[View English](./README.md)

<!-- TOC -->

- [mindspore_op_plugin 介绍](#mindspore_op_plugin-介绍)
    - [核心特性](#核心特性)
    - [工作原理](#工作原理)
- [安装](#安装)
    - [运行环境要求](#运行环境要求)
    - [源码编译方式安装](#源码编译方式安装)
    - [WHL 包方式安装](#whl-包方式安装)
    - [验证安装](#验证安装)
- [快速入门](#快速入门)
- [测试](#测试)
    - [运行测试用例](#运行测试用例)
    - [测试用例说明](#测试用例说明)
- [开发指南](#开发指南)
    - [算子适配开发](#算子适配开发)
    - [测试用例开发](#测试用例开发)
- [文档](#文档)
- [社区](#社区)
    - [交流](#交流)
- [贡献](#贡献)
- [许可证](#许可证)

<!-- /TOC -->

## mindspore_op_plugin 介绍

`mindspore_op_plugin` 是 MindSpore 的算子插件库，通过直接调用 libtorch 中的 ATen 算子，快速补齐 CPU/GPU 算子功能。
该插件库为 MindSpore 提供了丰富的算子支持，使得开发者可以快速扩展 MindSpore 的算子能力，而无需从零开始实现每个算子。

**代码仓地址**：[mindspore_op_plugin: op_plugin for mindspore](https://gitcode.com/mindspore/mindspore_op_plugin)

[**已支持算子列表**](SUPPORTED_OPS_CN.md)

### 核心特性

- **快速扩展算子能力**：通过复用 PyTorch 的 ATen 算子库，快速为 MindSpore 添加新的算子支持
- **高性能**：直接调用底层 ATen 算子，性能接近原生实现
- **易于开发**：提供简洁的适配接口，降低算子开发门槛
- **完整支持**：支持正向和反向算子，支持多种接口形式（Tensor、NN、functional）

### 工作原理

本插件库基于 PyTorch 的 ATen 算子库实现，通过适配层将 MindSpore 的算子调用转换为 ATen 算子调用。具体工作流程如下：

1. **算子注册**：在 MindSpore 中注册插件算子
2. **调用转换**：将 MindSpore Tensor 转换为 PyTorch Tensor
3. **算子执行**：调用对应的 ATen 算子进行计算
4. **结果返回**：将计算结果转换回 MindSpore Tensor

这种设计使得开发者可以快速适配新的算子，而无需关心底层实现细节。

## 安装

### 运行环境要求

- **Python** ≥ 3.9
- **NumPy**：`>=1.20.0, <2.0.0`
- **MindSpore**：`>= 2.8.0`

### 历史发布版本说明

#### MindSpore 与 mindspore_op_plugin 历史发布版本对应关系表

| MindSpore版本 | mindspore_op_plugin版本 | 说明     |
| ------------- | ----------------------- | -------- |
| r2.8.0        | r0.2.0                  | CPU 版本 |
| r2.7.2        | r0.1.0                  | CPU 版本 |

#### 历史发布版本下载

我们为用户提供可直接下载的发布版本包。

| 架构    | Python版本 | 文件名                                           | 下载链接                                                                                                                                                                                                                                                                                 |
| ------- | ---------- | ------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| x86_64  | Python3.9  | ms_op_plugin-0.2.0-cp39-cp39-linux_x86_64.whl    | [https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/x86_64/ms_op_plugin-0.2.0-cp39-cp39-linux_x86_64.whl](https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/x86_64/ms_op_plugin-0.2.0-cp39-cp39-linux_x86_64.whl)         |
| x86_64  | Python3.10 | ms_op_plugin-0.2.0-cp310-cp310-linux_x86_64.whl  | [https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/x86_64/ms_op_plugin-0.2.0-cp310-cp310-linux_x86_64.whl](https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/x86_64/ms_op_plugin-0.2.0-cp310-cp310-linux_x86_64.whl)     |
| x86_64  | Python3.11 | ms_op_plugin-0.2.0-cp311-cp311-linux_x86_64.whl  | [https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/x86_64/ms_op_plugin-0.2.0-cp311-cp311-linux_x86_64.whl](https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/x86_64/ms_op_plugin-0.2.0-cp311-cp311-linux_x86_64.whl)     |
| aarch64 | Python3.9  | ms_op_plugin-0.2.0-cp39-cp39-linux_aarch64.whl   | [https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/aarch64/ms_op_plugin-0.2.0-cp39-cp39-linux_aarch64.whl](https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/aarch64/ms_op_plugin-0.2.0-cp39-cp39-linux_aarch64.whl)     |
| aarch64 | Python3.10 | ms_op_plugin-0.2.0-cp310-cp310-linux_aarch64.whl | [https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/aarch64/ms_op_plugin-0.2.0-cp310-cp310-linux_aarch64.whl](https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/aarch64/ms_op_plugin-0.2.0-cp310-cp310-linux_aarch64.whl) |
| aarch64 | Python3.11 | ms_op_plugin-0.2.0-cp311-cp311-linux_aarch64.whl | [https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/aarch64/ms_op_plugin-0.2.0-cp311-cp311-linux_aarch64.whl](https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.8.0/MindSpore_op_plugin/cpu/aarch64/ms_op_plugin-0.2.0-cp311-cp311-linux_aarch64.whl) |

### 操作系统支持

当前仓库内置的是裁剪后的 `libtorch 2.7.1` 运行库集合，而不是完整的官方压缩包。运行库保存在
`third_party/libtorch/lib/<os>/<arch>` 下，配套头文件会在源码编译时自动准备。

| 操作系统 | 架构    | 编译工具链要求                                                      | 状态   |
| -------- | ------- | ------------------------------------------------------------------- | ------ |
| Linux    | x86_64  | GCC 9-11.3，CMake >= 3.14.0                                         | 支持   |
| Linux    | aarch64 | GCC 9-11.3，CMake >= 3.14.0                                         | 支持   |
| Windows  | x86_64  | Visual Studio 2022 17.0 或更高版本，MSVC，Ninja，tar                | 支持   |
| Windows  | arm64   | Visual Studio 2022 17.0 或更高版本，MSVC，Ninja，tar                | 支持   |
| macOS    | arm64   | macOS >= 11.0，Xcode Command Line Tools / Apple clang（支持 C++17） | 支持   |
| macOS    | x86_64  | 不支持                                                              | 不支持 |

> **注意**：若需要和 PyTorch 共进程运行，应使用与当前 PyTorch 版本配套构建的插件。构建环境已安装受支持的 CPU PyTorch 时，使用其头文件、底层库和 ABI；未安装时使用默认 2.7.1。混用不同版本可能导致共享库冲突、符号缺失等未定义行为。
>
> **说明**：本项目会在 `import ms_op_plugin` 时对当前环境的 PyTorch 版本进行检查；若发现与插件内置
> Torch 构建版本不一致，导入会抛出 `RuntimeError`；未安装 Torch 时跳过检查。
> 直接安装 WHL（`pip install ms_op_plugin-*.whl`）不会执行此导入检查。
> 此检查针对包版本，不校验实际加载的底层库或 PATH 指定的外部插件。
>
> 安装包提供 `ms_op_plugin.__version__`，包目录内提供 `.commit_id` 文件。
> 提交号在 CMake 配置时记录；无法获取 Git 信息时记录为 `unknown`。
>
> **说明**：本项目会在 `import ms_op_plugin` 时为当前 Python 进程自动设置 `MS_OP_PLUGIN_PATH`
> （如果用户未提前设置）。如果用户已设置 `MS_OP_PLUGIN_PATH`，则只打印 Info 并继续使用用户设置的值。

### 源码编译方式安装

#### 1. 安装 MindSpore

##### 方式一：从官网安装 MindSpore（推荐）

从 [MindSpore官网](https://www.mindspore.cn/install) 下载并安装最新版本的 MindSpore，或使用以下命令安装 2.8.0 版本：

```bash
pip install mindspore==2.8.0 -i https://repo.mindspore.cn/pypi/simple --trusted-host repo.mindspore.cn --extra-index-url https://repo.huaweicloud.com/repository/pypi/simple
```

##### 方式二：源码编译安装 MindSpore

```bash
git clone https://gitcode.com/mindspore/mindspore.git
cd mindspore
bash build.sh -e cpu -t off -z -j32
pip install output/mindspore-*.whl
```

> **说明**：源码编译 MindSpore 并不是必须的，用户也可以直接在 MindSpore 官网上下载安装最新的 MindSpore 版本。
>
> **说明**：源码编译入口会自动准备内置的 libtorch 构建物。
> 如果本地缺少所需对象，构建过程会通过 Git LFS 自动拉取。

#### Linux 环境编译安装 mindspore_op_plugin：

##### 系统环境确认

- **CMake** ≥ 3.14.0
- **GCC** ≥ 9.0（Linux 源码编译）
- **Python** ≥ 3.9
- **NumPy**：`>=1.20.0, <2.0.0`
- **Git**：从 Git 仓源码编译时需要具备 LFS 支持

开发人员可通过编译源码方式进行安装：

```bash
git clone https://gitcode.com/mindspore/mindspore_op_plugin
cd mindspore_op_plugin
bash build.sh
source env.source
```

> **说明**：执行 `source env.source` 之后，MindSpore 就会链接使用当前工程环境中编译生成的 libms_op_plugin.so，方便开发者调试。而对于测试人员或用户，建议使用 WHL 包方式安装。

#### Windows 环境编译安装 mindspore_op_plugin：

本文档介绍如何在 CPU 环境的 Windows 系统上使用源码编译方法快速安装 mindspore_op_plugin。

##### 系统环境确认

- 确认 Windows 10/11 为 x86_64 或 arm64 架构。
- 确认安装 Microsoft Visual Studio 2022 17.0 或更高版本。
    - 工作负荷勾选：使用 C++ 的桌面开发、通用 Windows 平台开发。
    - 单个组件勾选：用于 Windows 的 C++ CMake 工具。
- 确认 `MSVC` 工具链与 `ninja` 命令可用，`build.bat` 会在配置前检查它们。
- 运行环境需要可用的 Microsoft Visual C++ Redistributable。
    - Windows arm64 上，上游 `libtorch 2.7.1` 还依赖 `VCOMP140.DLL`（OpenMP 运行时）。
- 确认安装 CMake ≥ 3.14.0，并将安装路径加入系统环境变量 `Path`（路径不得包含中文或特殊字符）。
- 确认安装 Python（>=3.9.0）。
- 确认安装 wheel。
- 确认安装 NumPy（`>=1.20.0, <2.0.0`）。
- 确认 `tar` 命令可用，用于 `build.bat` 自动准备内置的 libtorch 构建物。
- 确认本地 Git 具备 LFS 支持，以便 `build.bat` 按需自动拉取内置构建物。

仓库仅保留 `third_party/libtorch/lib/win/<arch>` 下构建和打包必需的 `.dll` 与导入 `.lib` 文件。

Windows 平台使用 `.\build.bat` 进行编译，要求已安装 MSVC 和 Ninja：

```bat
.\build.bat
```

默认增量编译；如需全量清理后编译：

```bat
.\build.bat clean
```

> **说明**：若系统存在多个 Python 版本，CMake 会自动选择一个可用版本。
> 建议确保当前 `python`/`pip` 与目标版本一致（如 Python 3.9 / 3.10 / 3.11）。

编译完成后，若直接使用源码目录运行测试或示例，需要先设置环境变量：

CMD：

```bat
call env.bat
```

PowerShell：

```bat
. .\env.ps1
```

也可以使用 WHL 包安装方式（推荐），避免手动设置 `PYTHONPATH`：

```bat
pip install output\ms_op_plugin-*.whl
```

#### macOS 环境编译安装 mindspore_op_plugin：

##### 系统环境确认

- macOS ≥ 11.0 (Big Sur)
- 安装 Xcode Command Line Tools，确保 Apple clang 支持 C++17：

  ```bash
  xcode-select --install
  ```

- 安装 CMake ≥ 3.14.0：

  ```bash
  brew install cmake
  ```

- 安装 Python ≥ 3.9
- 确认本地 Git 具备 LFS 支持，以便 `build.sh` 按需自动拉取内置构建物。
- 确认 `tar` 命令可用，用于 `build.sh` 自动准备内置的 libtorch 构建物。

> **注意**：macOS 现仅支持 Apple Silicon arm64 原生环境。
> 当前仓库内置的 `libtorch 2.7.1` 布局不支持 macOS x86_64。
> 确认本地 Git 具备 LFS 支持。

##### 编译op_plugin

```bash
git clone https://gitcode.com/mindspore/mindspore_op_plugin
cd mindspore_op_plugin
bash build.sh
source env.source
```

### WHL 包方式安装

测试人员或用户可通过 WHL 包安装使用：

```bash
pip install ms_op_plugin-*.whl
```

建议在业务脚本或用例入口处先执行一次导入，以便为当前进程完成环境准备：

```bash
python -c "import ms_op_plugin"
```

### 验证安装

执行以下命令运行功能测试用例验证安装：

```bash
python tests/run_tests.py
```

所有功能用例通过即表示环境正常。如需运行性能测试用例，请使用 `--type performance` 参数。

也可以使用如下命令快速验证导入及 Torch 版本检查是否通过：

```bash
python -c "import ms_op_plugin"
```

## 快速入门

安装并设置环境变量后，MindSpore 会自动加载插件库中的算子实现。以下是一个简单的使用示例：

```python
import mindspore as ms
import ms_op_plugin
from mindspore import Tensor, mint
import numpy as np

# 设置运行模式
ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")

# 使用插件库中的算子
x = Tensor(np.array([1.0, 2.0, 3.0]).astype(np.float32))
y = mint.sin(x)
print(y)
```

更多使用示例请参考 `tests/st/mint/` 目录下的测试用例。

## 测试

### 运行测试用例

默认执行 level0 和 level1 级别的功能测试用例：

```bash
python tests/run_tests.py
```

执行功能测试用例（默认）：

```bash
python tests/run_tests.py --type functional
```

执行性能测试用例：

```bash
python tests/run_tests.py --type performance
```

执行指定level的测试用例：

```bash
python tests/run_tests.py --level level0
```

执行所有 level 的测试用例（不加 level 过滤）：

```bash
python tests/run_tests.py --level all
```

执行所有测试用例（功能 + 性能）：

```bash
python tests/run_tests.py --type all
```

执行指定算子的功能测试用例：

```bash
python tests/run_tests.py --type functional --op abs
```

执行指定算子的性能测试用例：

```bash
python tests/run_tests.py --type performance --op abs
```

执行指定算子的所有测试用例（功能 + 性能）：

```bash
python tests/run_tests.py --type all --op abs
```

### 测试用例说明

测试用例分为两类：

- **功能测试用例**（`test_*.py`）：验证算子的正确性，按重要性/覆盖范围标记为 `level0`、`level1` 等
    - `level0`：核心用例，作为门禁执行用例
    - `level1`：扩展覆盖用例（例如 dtype coverage、边界/特殊输入等），用于补充验证
- **性能测试用例**（`test_perf_*.py`）：验证算子的性能，通常标记为 `level1`，用于性能回归测试

详细的测试用例开发规范请参考[开发指南](#开发指南)。

## 开发指南

### 算子适配开发

本插件库通过直接调用 libtorch 的 ATen 算子实现 MindSpore 算子能力补齐。算子适配通常需要同时关注 **正向** 与 **反向（梯度）** 能否闭环执行。

#### 1. 确定正向原语名（Primitive 名称）

- **原语定义**：通常在 `mindspore/ops/op_def/yaml/<op>_op.yaml`
- **原语命名**：梯度注册常用首字母大写形式（例如 `sin` -> `Sin`），以实际搜索结果为准

#### 2. 选择 ATen 接口（正向）

ATen 算子接口位于 `./third_party/libtorch/include/` 目录下。该目录会在源码编译阶段自动准备。根据接口功能及形态，选择合适的 ATen 接口：

- **带 `out` 输出参数**：优先使用 `at::xxx_out()`，将结果直接写入输出 Tensor
- **不带 `out` 输出参数**：使用 `at::xxx()` 得到返回值后，通过 `copy_()` 拷贝到输出 Tensor

#### 3. 正向适配示例（带 out 参数）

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

#### 4. 反向/梯度依赖定位（如何从 MindSpore 源码定位“需要补齐的反向算子”）

MindSpore 的“反向算子”并不总是一个独立的 `XXXGrad` 原语，常见形态如下：

- **组合型 bprop**：梯度由基础算子组合构成（例如 `Sin` 的梯度会用到 `Cos` 与 `Mul`），此时不存在单独的 `SinGrad`
- **独立 Grad 原语**：bprop 显式调用 `XXXGrad`（例如 `Emit("AsinGrad", ...)`），此时需要适配 `AsinGrad`

推荐按以下步骤确定“反向阶段需要补齐哪些算子”：

1. **定位 bprop/grad 定义入口（推荐按优先级查找）**

    - C++ expander：在 `mindspore/ccsrc/frontend/expander/grad/` 中搜索 `REG_BPROP_BUILDER("<PrimName>")`
        - 例如可在 `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc` 找到
          `REG_BPROP_BUILDER("Sin")`
    - Python 梯度注册：在 `mindspore/python/mindspore/ops/_grad_experimental/` 等目录中搜索
        `bprop_getters.register` / `get_bprop`
2. **从 bprop 实现中提取“需要补齐的算子列表”**

    - 若出现 `Emit("XXXGrad", {...})` / `P.XXXGrad()`：`XXXGrad` 为独立反向原语，需要在插件侧单独适配
    - 若 bprop 由 `Mul` / `Add` / `Cos` / `Neg` 等基础算子组合：无独立 `XXXGrad`，需要确保这些依赖算子已适配
3. **若存在 `XXXGrad`，再确认其原语签名**

    - 在 `mindspore/ops/op_def/yaml/` 中搜索 `xxx_grad_op.yaml`，或全文搜索 `XXXGrad:`，定位其输入/输出定义

#### 5. 适配规范

1. 每个算子单独一个 `.cc` 文件，文件名与算子原语名称一致，采用小写+下划线命名
2. 算子原语定义位于 `mindspore/ops/op_def/yaml/` 目录
3. 适配函数名与算子原语名称一致，采用驼峰命名风格
4. 使用 `ConvertToATenTensors` 将 MS Tensor 转换为 PyTorch Tensor

### 测试用例开发

#### 功能测试用例要求

- 文件名与被测接口名一致
- 根据用例重要性标记 `level_mark`
    - 建议 `level0` 作为门禁执行用例
    - 建议 `level1` 作为扩展覆盖用例（例如 dtype coverage）
- 编写规范遵循 MindSpore 主仓标准

常见问题请参考：[op_plugin 算子开发 FAQ](https://gitcode.com/mindspore/mindspore_op_plugin/discussions)（页面名：op_plugin 算子开发 FAQ）

## 文档

- [0.2.0 发布说明](RELEASE_CN.md)
- [已支持算子列表](SUPPORTED_OPS_CN.md)
- [op_plugin 算子开发 FAQ](https://gitcode.com/mindspore/mindspore_op_plugin/discussions)
- [op plugin 算子测试验收规范](https://gitcode.com/mindspore/mindspore_op_plugin/discussions)

## 社区

### 交流

- **Issue 反馈**：[Gitee Issues](https://gitcode.com/mindspore/mindspore_op_plugin/issues)
- **Pull Request**：[Gitee Pull Requests](https://gitcode.com/mindspore/mindspore_op_plugin/pulls)

## 贡献

欢迎参与贡献！更多详情，请参阅我们的[贡献者指南](CONTRIBUTING_CN.md)。

**贡献流程**：

1. Fork 本仓库
2. 新建 Feat_xxx 分支
3. 提交代码
4. 新建 Pull Request

**代码验收规范**：

详细的代码验收规范请参考：[op plugin 算子测试验收规范](https://gitcode.com/mindspore/mindspore_op_plugin/discussions)

**交付要求**：

- **支持接口**：Tensor、NN、functional
- **适配方向**：正向与反向算子
- **支持模式**：KBK、Pynative
- **精度要求**：CPU 正反向精度与 Torch 2.1 对比，偏差为 0

## 许可证

[Apache License 2.0](LICENSE)

[license-badge]: https://img.shields.io/github/license/mindspore-ai/mindspore.svg?style=flat-square
[license-link]: https://github.com/mindspore-ai/mindspore/blob/master/LICENSE
[prs-badge]: https://img.shields.io/badge/PRs-welcome-brightgreen.svg?style=flat-square
[prs-link]: https://gitcode.com/mindspore/mindspore_op_plugin/pulls
