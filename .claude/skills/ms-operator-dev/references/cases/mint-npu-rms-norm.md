# 案例：mint.npu.npu_rms_norm

仅在需要核对 mint.npu 薄包装、YAML 生成或前反向细节时阅读。执行步骤见 [mint.npu 流程](../mint-npu-operator-workflow.md)；本案例不选择后续开发样本，也不把历史支持范围设为其他算子的默认值。

流程依据为历史 MindSpore PR !93451，核对的 head 为 `92dd99893da4abc585152e78441e48d72dc5f004`，base 为 `4033f7a59b2ce7bb23b5d0cb8b1dff81cf57f7c1`。该 PR 新增 `mint.npu` 模块及 `npu_rms_norm` 前反向。此处记录的是固定提交的实现，不能据此假定 PR 已合入或目标分支已经具备该模块；PR 中的历史测试结果也不代表后续算子的验证结果。

## 已核对实现

| 接入项 | !93451 中的实际位置 | 新任务应核对的内容 |
|---|---|---|
| 模块导出 | `mindspore/python/mindspore/mint/__init__.py` | 已有 `from mindspore.mint import npu` 时不重复添加 |
| 公开接口 | `mindspore/python/mindspore/mint/npu/__init__.py` | 函数签名、`__all__`、英文 docstring 和薄包装 |
| 前反向定义 | `mindspore/ops/op_def/yaml/npu_rms_norm_op.yaml`、`npu_rms_norm_backward_op.yaml` | args、returns、默认值、转换及 dispatch |
| 前反向推导 | `mindspore/ops/infer/ops_func_impl/npu_rms_norm*.{h,cc}` | shape、dtype、输入检查、实际推导入口及注册 |
| Ascend 执行 | `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/customize/npu_rms_norm*.{h,cc}` | 输出推导、设备搬运、分配、标量读取及 ACLNN 实参 |
| 梯度注册 | `mindspore/ccsrc/frontend/expander/grad/grad_nn_ops.cc` | 本算子 `REG_BPROP_BUILDER`、保存值、参数顺序和梯度返回 |
| MS 单算子测试 | `tests/st/ops/test_ops_npu_rms_norm.py` | 经公开入口执行数值、元数据、梯度和契约测试 |

- 公开签名为 `npu_rms_norm(input, gamma, epsilon=1e-6)`。上游 schema 的 `self` 经 Python 生成器变为 `input`；固定版本运行时接受 `input=`、拒绝 `self=`，说明必须核对实际绑定。
- `mint/npu/__init__.py` 从 `mindspore.ops.auto_generate.gen_ops_prim` 引入本次新定义的 `NpuRmsNorm` 并实例化。它没有调用已有 `ops.RmsNorm`，生成 Primitive 的所在目录不决定业务是否独立。
- 两个 op_def 的 `function.disable: True` 关闭相应自动函数导出，仍产生所需内部 Primitive/PyBoost 绑定；公开薄包装手写。本 PR 没新增 api_def YAML；后续存在重载时仍须评估生成解析。
- YAML 的 epsilon 使用 `dtype: float`、`type_cast: int, bool`；C++ 使用现有 `GetDoubleValueFromScalar` 读取保存的原始 double，但 helper 存在阈值回退。不要仅凭 FP32Imm 判定必然丢精度，也不能宣称全范围 double 一致；检查规则见 [标量取值](../implementation-alignment.md#浮点标量与-double-取值)。
- 前反向使用 `InferOutput`、`TensorToDevice`、`TensorMalloc`、`DISPATCH_ACLNN`，分别调用 `aclnnRmsNorm` / `aclnnRmsNormGrad`。
- 反向 Primitive 参数是 `(dy, input, gamma, rstd)`，ACLNN 实参顺序为 `(dy, input, rstd, gamma, ...)`；bprop 将 dgamma 转回 gamma dtype。
- 公开函数用现有 detach 使 rstd 不可导，bprop 仍使用其统计值。`FreeUselessValues_IO({i2}, {i0})` 根据该算子的保存值依赖登记；detach、cast、释放列表不能照搬到其他算子。

## 验收与文档边界

该 PR 的原始 PTA 基线为前向两个方法、反向一个方法，并另有 MS 公开接口回归；前向、梯度、辅助输出不可导和高阶拒绝分别核对。具体测试数量、dtype/shape、芯片及 ATK 排除是该任务事实，不构成后续任务豁免或新实现验证。

英文文档来自公开函数 docstring，中文为 `docs/api/api_python/mint/mindspore.mint.npu.npu_rms_norm.rst`，中英文 `mindspore.mint.rst` 添加完整公开名索引。历史 PR 自检状态不代表新的 Maintainer 评审、Doc 仓同步或最终发布状态。
