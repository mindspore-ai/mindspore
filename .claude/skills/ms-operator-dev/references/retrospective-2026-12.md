# 近期交付复盘补充（2026-12）

本页把已交付算子的 retrospective feedback 落成可复用检查项。它不改变原流程或验收门槛；冲突时以对应流程页为准。

## 近似接口名与原位语义

- 对同时存在 `xxx` 与 `xxx_` 的上游接口，必须按用户指定或固定上游的完整名字逐一核对 `op_plugin_functions.yaml`/schema、实际 C++ 实现和返回值，不能从“功能相近”猜公开名。`npu_grouped_matmul_add` 与 `npu_grouped_matmul_add_` 同时存在，但前者返回 `self.clone()`，后者原地修改并返回 `self`。
- 选择显式 in-place 接口时，同步检查 op_def 的 in-place 元数据（如 `args_signature.rw_write`、`returns.out.inplace`、`labels.side_effect_mem`）以及 customize 的返回对象。返回共享 storage 的 alias 不等于 Python 对象 `is`；用 `data_ptr`/storage alias、调用后 `self` 是否被更新、以及是否没有 clone 来验收。
- in-place 测试要同时覆盖被修改输入和返回值。PTA 按实际 binding 查/补 `inplace_registry` 映射并比较被修改输入；ATK 配置 `mutated_inputs`（例如 `[self_t]`）；ST 明确断言 `self` 原地更新及返回 alias。只比较返回 Tensor 会漏掉原地语义。

## PTA / ATK 覆盖广度

- 单布局、单 dtype、默认选项的少量方法/配置只能算 smoke，不能当作完整对拍覆盖。固定上游用例可能只覆盖某个平台（例如带 `Ascend910B` 标记并在 A5 skip），需按目标芯片和实现分支自建 parity-owned / MS 自有测试。
- 实现前从固定上游 schema、op-plugin 实现、公开文档和 CANN 约束列出可测参数空间，再选代表性组合：支持的 dtype、布局、head dim/尾块、变长序列、mask、dropout/seed 状态、scale、主要布尔开关、batch/shape 边界。至少覆盖每个可执行分支和一个有效边界；不要机械套用别的算子的固定数量。
- 测试/资产变更后同步刷新 PTA baseline 与 `quality.acceptance` 的 `original_reports`/`raw_reports` 引用/摘要，并记录实际方法和 target-check 分母。扩量后保留之前失败和成功报告，不拿旧报告冒充新测试结果。
- 测试辅助张量优先从固定上游真实前向输出取得，或照固定原测构造；不要凭维度名字猜 shape。例：torch_npu 融合注意力的 `softmax_max`/`softmax_sum` 末维固定 8 个重复，不随 head_dim 扩展；错误的自造 stats 会在 head_dim>8 时触发 ACLNN workspace/shape 错误。

## 测试 runner 与 dtype

- MindSpore 3.0 的 dtype 字符串可能为 `mindspore.bfloat16`/`mindspore.float16`，旧检查只认 `BFloat16` 会在比较时崩溃。共享 runner 的修复应规范化 dtype 再转 float32，保留原阈值并加回归测试；不要只在某个算子用例中绕开共享 runner。

## 更新测试证据后的发布门禁

- 只要 `tests`、`quality` 或 `retrospective` 变化，`rendered-pr.json` 的 `task_material_fingerprint` 就改变：修正材料后直接 `publish` 会报 “PR material inputs changed; rerender without rebuilding or retesting”；应先重新 `render`，不需要重跑已通过的 build/test。材料文字（例如只改 `A5` 计数/覆盖说明）也应重新 render。
- `publication.json`、`check-*.json` 会在发布/检查时重写，不要把它们放进 `quality.retrospective.events[].evidence` 或其它 quality evidence；否则下一次 `publish` 的 pre-push 会报该证据 hash 变化。证据应引用不随门禁重写的原始日志/报告；如已引用，先移除该引用后重新 render 再 publish，最终回读结果留在 `publication.json`/`task.json` delivery 字段。
- GitHub 的 `git ls-remote` 超时或大 `pulls?per_page=100` IncompleteRead 属于外部瞬时/响应大小问题：保留失败日志，按相同输入重试已核验动作；不要重复 build/test，也不要伪造交付状态。配对机器人给 PR 正文添加前缀后，应把 reviewer 审过的 `pr.md` 恢复到远端再执行 delivered 回读，不手改 `pr.md` 本身。
- 若已有独立复核绑定的是未变的源提交，后续只扩测试/材料不必伪造新复核；重渲染和 delivered 回读仍需执行。若源 commit 改过，则必须重新独立复核。
