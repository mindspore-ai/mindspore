# 公共特性线路

用于用户明确指定，或本轮已经授权的框架、构建和测试工具公共机制开发。按实际行为和影响面判断公共范围；共享文件里增加某个算子的注册仍属于该算子业务，不因文件共享就另开公共 PR。原生单算子和三方接入继续使用各自流程，不通过此线路省略必需验收。

公共特性使用独立源码分支和独立 PR，算子分支引用其实际版本。用户已经授权时自行实现、测试、复核和交付，无需主 agent 再逐阶段批准；未获授权的核心公共缺口仍按 [公共边界](common-boundaries.md) 处理。

## PR 模板和内容

先读取目标仓、目标分支固定版本的实际官方 PR 模板，保留官方栏目、顺序、关联 Issue 及自检项。MindSpore 使用目标分支实际提供的中文 PR 模板（按 `repository.pr_template` 配置定位）；以目标仓实际文件为准，不把本机旧模板或算子正文表格冒充官方模板。[公共特性填充示例](../assets/pr-public-feature.md) 是内容组织说明，不是替代官方模板。

正文须使不了解开发过程的 reviewer 能直接判断：

- **背景**：公共机制负责什么，为什么需要本次变更。
- **当前问题与影响**：根因、当前和预期行为；用简表列出具体接口或用例名、触发条件及失败现象。只写“影响相关算子”不足以定位问题。
- **方案**：修改层次、关键函数和行为变化；说明公共影响面、依赖 PR 及应用后仍有的限制，不复制未合入依赖制造独立性。
- **测试**：实际硬件、软件和源码版本、构建来源；已有相关用例、新增回归、实际结果和未覆盖范围。未执行、跳过、异常契约及数值比较分开记录，不凭退出码零宣称有效验收。

只按实际状态勾选官方自检项；本地开发者或 agent 的独立复核不等于 Maintainer 设计评审、接口评审或平台 CI 通过。发布前使用真实 Issue；请求结果不确定时先回读同一 Issue/PR，不重复创建。

## 测试选择与新增回归

运行时公共机制优先选择受影响的现有 **PyNative** 用例，并新增针对本次问题的正常 Python UT/ST，随公共 PR 提交。保留具体路径、场景和关键断言；新增用例覆盖原问题及必要正常／边界分支，不只检查“不崩溃”或函数返回成功。修改前执行过的结果保留原始失败；未执行则说明原因，不能编造修改前失败。

已有测试按真实影响面选择，不重写上游断言、放宽阈值或删例换取通过。新增 MindSpore Ascend ST 沿用本 skill 的平台标记、用例设计注释及代码规范，不新增 C++ UT 可执行文件。

Graph／KBK 的已有或新增结果单列为参考，不替代 PyNative 验收，不并入 PyNative 的通过率。确实只有图模式受影响时说明实际调用链及 PyNative 关联性，不把图模式失败改写成 PyNative 已通过。

CMake、生成器、发布器等非运行时特性使用实际的配置、工具或协议回归；明确 PyNative 不适用的原因。不为凑格式伪造算子身份、PTA/ATK 分母或设备精度结果。

## 公共分支与集成验证

优先在公共分支上构建和测试。确需使用包含业务修改的集成构建时，记录公共源码、集成源码、实际命令、测试输入、原始报告和逐文件对应关系。公共文件完全相同与额外业务差异分别显示；共享文件的实际 diff 必须进入独立复核，不以一句“源码一致”代替检查。

使用集成产物的报告只能证明已核对版本的公共修改在该组合中得到验证，不能写成公共分支整树单独完整构建。旧版本、失败、跳过和未执行范围按实际保留；源码或执行输入未变的有效证据不重跑，变化后只补受影响的验证。

## 独立复核和统一交付

按 [独立复核](independent-review.md) 绑定最终代码和真实回复。复核范围包括公共影响面、具体问题用例、新增测试、原始运行证据以及集成差异；不以填写字段或新增文件代替有效验证。证据或材料改变后重新核对受影响部分，不能沿用已失效的审核结论。

公共线路使用 `operator_task.py public` 的统一入口准备记录、收集证据、生成正文和发布，复用既有 Issue、PR 查重、推送和精确远端回读能力。公共记录明确标识为公共特性，不填写虚假的单算子 PTA/ATK 验收。原生 `operator_task.py check/publish` 的完整单算子门禁保持不变。

正文、源码、测试或复核缺项时，反馈给当前负责人继续修复，不另设主 agent 格式批准或公共机制阶段交接。公共特性明确授权不等于授权自动合并或额外通知。

## 入口与记录

`MS_SKILL_ROOT` 为当前读取的 skill 目录；任务目录在源码仓外。初始化只冻结已有分支和目标基线，不自动选题或创建分支：

```bash
python "$MS_SKILL_ROOT/scripts/operator_task.py" public init \
  --repo "$public_worktree" --base upstream/next_gen \
  --name "$component_name" --component runtime \
  --target-repo mindspore-ai/mindspore --target-branch next_gen \
  --directory "$public_task_dir" --config "$operator_config_file"
```

`--component` 按实际选择 `runtime/build/tooling/test`。在生成的 `task.json` 填写下列材料；不会要求额外的主 agent 阶段审批：

| 字段 | 内容 |
|---|---|
| `scope` | 完整 PR 的相对路径到修改理由，含新增回归 |
| `materials` | 背景、问题、具体影响用例、方案、环境、构建来源、依赖及未覆盖范围 |
| `pynative` | 是否适用；非运行时不适用须给出具体原因 |
| `tests.<ID>` | 实际路径 `paths`、`category`、`role`、场景 `scenarios`、断言 `assertions`；新增回归未测修改前版本时填写 `before_not_run_reason` |
| `integration_policy.allowed_paths` | 仅用于确实存在额外业务差异的集成验证，逐路径说明理由 |
| `delivery` | 真实 Issue/已有 PR、标题及正文文件 |
| `publication_authorized` | 已有用户发布授权的事实，不由工具推断或自动开启 |

运行时需要 build、lint、已有与新增 PyNative 回归。工具变更使用已有与新增 tooling 回归；确实无需构建时填写 `build_not_applicable`。Graph/KBK 使用 `role: reference`。lint 计划的 `scope_paths` 覆盖完整 PR，执行仍使用仓库现有规则、版本与原始结果，不提交手填 PASS 替代。

已有公共 PR 使用 `public import-history --task "$public_task_dir/task.json" --pr "$existing_pr"` 冻结远端身份和提交链，默认更新这个 PR。明确需要以其为前缀另开公共 PR 时才加 `--as-prefix`。后续代码须基于已核对历史，远端发生其他更新时重新核对，不以本地分支同名猜测 PR。

必需的 Python 回归使用正常框架命令；工具在框架结果钩子中记录实际用例、来源、失败和 skip，重复选择在执行前去重：

```bash
python "$MS_SKILL_ROOT/scripts/operator_task.py" public run \
  --task "$public_task_dir/task.json" --test "$test_id" \
  --result "$fresh_result_json" \
  -- python -m pytest "$actual_test_path"
python "$MS_SKILL_ROOT/scripts/operator_task.py" public lint \
  --task "$public_task_dir/task.json"
```

也支持 `python -m unittest`；结果路径须新建且位于源码仓外。`--phase before` 配合固定基线检出目录记录真实修改前结果。构建命令使用 `--artifact` 绑定实际产物，不能拿退出码零补成通过用例。PyNative 回归还核对实际 MindSpore 来源与执行模式；图模式和未观察到模式的执行不计作 PyNative。

最后准备官方 Feature Issue 草稿，使用 `public issue` 创建/核对，实际独立复核完成后执行 `public record-review --developer ... --reviewer ... --report ... --verdict passed`；随后 `public render` 和 `public publish`。`public check --remote` 只读核对，`--delivered` 增加完整 PR 回读。发布会自动执行这些检查；材料失效或不确定写入先核对并由原负责人处理，不重复创建或交接给主 agent 填表。
