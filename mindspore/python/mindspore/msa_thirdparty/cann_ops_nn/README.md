# cann_ops_nn 适配

按 `msa_thirdparty/README.md` 的路径设置说明激活顶层包路径后，可以使用：

```python
import mindspore as ms
import msadapter as torch
from cann_ops_nn import situ_glu

ms.set_context(mode=ms.PYNATIVE_MODE)
ms.set_device("Ascend", 0)
x = torch.zeros((2, 8), dtype=torch.float32)
y = situ_glu(x, dim=-1, beta=4.0, linear_beta=25.0, activate_left=True)
assert y.shape == (2, 4)
```

中文 API 说明见 [situ_glu](docs/situ_glu_zh.rst)。

## 接口与范围

```python
situ_glu(x, *, dim=-1, beta=1.0, linear_beta=0.0, activate_left=True)
```

沿 `dim` 将输入分成相等两半。`activate_left=True` 时左半为 gate，
否则右半为 gate，另一半为 up。输出为
`beta * tanh(gate / beta) * sigmoid(gate) * up`；当 `linear_beta > 0`
时，先将 up 替换为 `linear_beta * tanh(up / linear_beta)`。
`beta` 建议非零。支持 float16、bfloat16、float32，输入秩为 1～8，
`dim` 范围为 `[-x.ndim, x.ndim)`，该轴长度必须为偶数。输出 dtype 与输入一致，
仅该轴长度减半。非连续输入保留 stride 和 storage offset。

当前接入 Ascend PyNative 裸前向；上游 `situ_glu_grad` 是独立接口，
本次不包含反向、autograd 或图模式。参数无法转为原生类型时抛出 TypeError；
非法形状、缺少 ACLNN 或原生调用失败时抛出 RuntimeError。

## 原生产物与构建

依据 Hyper 固定的 [ops-nn 提交 b7af75e](https://gitcode.com/cann/ops-nn/tree/b7af75e68cc07c0912f9e020bce639e53de60700/activation/situ_glu)。
Python 包装 wheel 不包含本算子的原生 OPP。运行时需要匹配 CANN/芯片的 ops-nn
原生包，导出 `aclnnSituGluGetWorkspaceSize` 和 `aclnnSituGlu`。
已核实 CANN 9.3.0 beta.1 的 910B ops-nn 组件提供这两个符号，可直接使用，
无需额外安装自定义 SituGlu OPP。若现有 CANN 组件没有该接口，可按匹配版本的
官方构建说明生成指定算子的自定义包：

```bash
bash build.sh --pkg --ops=situ_glu --soc=ascend910b --vendor_name=msadapter_situ -j8
```

按原生包安装说明安装并在启动 Python 前加载其环境，确保
`ASCEND_CUSTOM_OPP_PATH` 包含 vendor 目录。`ascend910b` 对应 A2；A5 应构建
其对应 SoC 的产物。具体 CANN 兼容性以原生包构建与实际执行为准。
安装 Python 包或满足其版本号不能证明 ACLNN 可用。

桥接源码为公共 `csrc/cann_ops_nn/situ_glu.cpp`，加入已有 `msa_thirdparty`
编译目标，通过共享 `_ms_ops.cann_ops_nn.situ_glu` 调用。
不触发 JIT，也不依赖上游 PyTorch 桥接库。缺失符号会在调用本算子时明确提示，
不影响其他库导入。

## 固定测试

`tests/msadapter/st/thirdparty/cann_ops_nn` 保存固定版本原始用例及 SHA256：
90 个 ATK 用例保持原 `single_bm` 比较参数，6 个网络用例保持上游 dtype 容差，
另有 24 个 MS 自有分支、非连续视图、storage offset 和非默认 stream 数值用例，
以及接口、空 Tensor 检查。ATK 主验收使用同一份保存输入，分别在独立进程运行
真实上游 torch_npu 与 MSAdapter，再比较两端实际输出；不计算 CPU golden 作为门禁。
输入、输出和报告由公共测试工具保存到仓库外临时目录。
原始 CPU reference 保留为诊断资产；A2/A5 使用相同测试，不按芯片筛选。
