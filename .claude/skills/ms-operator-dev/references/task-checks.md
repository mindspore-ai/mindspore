# 阶段记录与自动检查

适用：原生独立任务的 CLI 与阶段校验。先按 [执行协议](execution-protocols.md) 确认记录类型；本文不定义新的接入路线或三方人工字段。已授权公共特性使用 [公共特性线路](public-feature-workflow.md) 的显式 `public` 入口及记录，不套用下文原生单算子字段。

先按 [配置与依赖](environment.md) 准备本机配置并运行所需阶段的 `doctor.py`。原生独立开发任务使用 skill 自带的 `scripts/operator_task.py`。它维护一份 `task.json`，自动记录命令日志、源码 tree、退出码和文件摘要；不替代根因分析；分析、检查和 render 不提交或发布，只有显式 issue/publish 命令访问写入接口，不修改公共机制。分析任务不必建执行记录。

## 建档

首次建档前先完成 [测试仓路径确认](test-repositories.md)，缺配置时询问用户，保存并检查两仓路径；不把开发 worktree 当成测试仓默认值。随后在独立 worktree 和目标分支确定后运行。任务目录放在代码 worktree 外，避免日志和草稿进入算子提交。

```bash
# MS_SKILL_ROOT 为当前实际读取的 SKILL.md 所在目录，不假定客户端安装位置。
export MS_OPERATOR_CONFIG="$operator_config_file"
python "$MS_SKILL_ROOT/scripts/operator_task.py" init \
  --repo "$ms_task_worktree" --base upstream/next_gen \
  --operator mint.example --mode repair \
  --target-repo mindspore-ai/mindspore --target-branch next_gen \
  --directory "$operator_task_dir"
```

配置由 `MS_OPERATOR_CONFIG` 或 `init --config` 指定；新任务冻结已解析的工具和规则位置，后续 lint 不随机器配置修改而静默切换。新增算子使用 `--mode new`。命令不会选择算子或创建分支。`base_commit` 固定本次对照基线；目标引用更新后须先核对/rebase，并更新记录、重做受影响验证，不默默用过期基线验收。

直接维护生成的 `task.json`，只填已核对事实：

| 字段 | 内容与时机 |
|---|---|
| `operator / mode / repo / base_* / target_*` | 任务身份、开发源码、PR 目标；建档时确定 |
| `scope` | 精确的仓库相对文件路径到修改理由；修改前声明，方案调整时据实更新，不能自动照抄最终 diff 冒充范围审查 |
| `analysis` | PTA/MS 调用链、根因或新增方案、API 映射、反向、公共能力判断，附具体源码位置 |
| `public_mechanism_status / public_mechanism_cases` | 未核查为 `unknown`；核心路径已有能力填 `existing_sufficient`；仅精确场景受缺口影响填 `scoped_deferred` 并列出条件、失败影响、可执行核心路径和证据；核心路径不可实现才填 `blocked` |
| `api_changed / docs` | 是否改变公开接口；对应中英文文档源路径。新增接口或接口变更要求两种语言都有相应改动 |
| `test_repositories` | 引用已确认的路径配置及摘要，记录两仓实际解析路径、测试入口和资产版本；调度模式可引用宿主已有记录，不重复手填 |
| `tests` | build、PTA、ATK、直接 API 验证；存量额外有 native 回归。记录范围、结论、有效比较数和未覆盖内容 |
| `code_review` | 新任务引用实际独立 reviewer 的原回复、不同的开发/复核会话身份和对应代码指纹；由 record-review 登记。旧 manual_review 记录保留，不要求重复填写 |
| `delivery` | 真实 Issue/PR 编号、PR/Issue 正文文件位置；路径相对任务目录 |
| `current_stage / blocker / next_action` | 当前阶段、阻塞和下一步，供中断后继续 |

默认测试均 required。缺硬件、缺资产、命令未运行不能改成 `not_applicable`。仅接口语义确实不适用或用户明确缩小范围时，记录原因和授权依据后将相应项设为 `required: false, verdict: not_applicable`；这仍需人工审查，脚本不会证明理由成立。PTA 中个别公共机制场景延期时，保留该类测试为 required，填写 `verdict: passed_with_deferred`，并由原始方法报告、`quality.acceptance.exceptions`、PR 正文逐项对应；该值不等于全套通过。`effective_checks` 是报告中的有效数值/契约检查数，不能把 collected、skip 或命令退出 0 当成有效比较。

## 阶段检查入口

以下 check 命令可用于提前检查和定位缺项。正式 publish 已执行 pre-push/delivered，不再手工重复同一轮检查；它们均不运行算子测试。

```bash
python "$MS_SKILL_ROOT/scripts/operator_task.py" check \
  --task "$operator_task_dir/task.json" --stage before-code
```

修改前检查任务信息、范围、分析记录和公共机制判断是否齐全。通过只表示前置材料已填写，不能代替审阅其正确性。

```bash
python "$MS_SKILL_ROOT/scripts/operator_task.py" check \
  --task "$operator_task_dir/task.json" --stage pre-push
```

最终 push 前检查单 commit、基线、文件范围、未提交文件、最终源码对应的执行记录、lint、中英文文档及 PR 草稿模板，并只读查询真实 Feature Issue。此时不要求 PR 已存在。

```bash
python "$MS_SKILL_ROOT/scripts/operator_task.py" check \
  --task "$operator_task_dir/task.json" --stage delivered
```

交付前在上述检查基础上，只读获取远端 PR、commits、变更文件和关联 Issue，核对目标仓库/分支、head SHA、单 commit、文件范围、固定模板、草稿正文和服务器端关联。不能只在正文写 `Fixes` 就声称已关联。

退出码：0 表示本阶段可自动检查的项目通过；1 表示缺项或不一致；2 表示工具/记录错误。输出保存为 `check-<stage>.json`。结果中的 `manual_limit` 始终提醒：实现根因、测试充分性和排除理由仍需审查，不得把 0 描述为“算子正确性已被脚本证明”。

## 记录构建与测试

通过 `run` 执行本来就需要执行的命令，不额外增加测试范围。实际命令放在 `--` 后；需要激活环境时先在当前 shell 完成。支持 `build / pta / atk / native / api` 五类。

```bash
python "$MS_SKILL_ROOT/scripts/operator_task.py" run \
  --task "$operator_task_dir/task.json" --kind build \
  --source-repo "$ms_build_dir" --cwd "$ms_build_dir" \
  -- bash build.sh "${operator_build_args[@]}"
```

`ms_build_dir` 指本任务实际构建 checkout，可为独立 worktree 或旧配置的共享主目录。先将本机已验证的增量参数填入 Bash 数组 `operator_build_args`，不可使用未配置的示例直接构建。测试框架在另一个 worktree 时用 `--cwd` 指向测试目录，`--source-repo` 仍指向实际被测构建的源码目录。脚本校验两个源码 tree 一致；**实际加载的包/so 是否来自该构建仍需在测试命令中确认并记入报告**，脚本不从 cwd 推断加载路径。

命令执行前后记录源码状态、日志摘要和 argv 中实际脚本的输入指纹。通过 `tests.<kind>.inputs` 补充嵌套 runner、配置、测试输入等依赖路径，不能只指纹最外层包装脚本。执行期间源码改变、日志/输入丢失或变化、同类最近一次命令失败，旧结果不能通过。tree 变化默认使记录失效；只对已验证的非执行差异通过显式 `reuse` 复用，不篡改旧 receipt。

一条执行记录必须对应该类完整验收命令；多条子命令需由仓库已有 runner 或任务专属脚本汇总并传播退出码，不能仅凭最后一条子命令成功覆盖前面的失败。测试报告仍要填有效比较与限制，runner 返回 0 不足以证明对拍成功。

## 执行前核对与聚合任务

在长时间构建或测试启动前，确认命令已经进入对应的 `run` 包装，嵌套 runner、配置和测试来源已纳入输入指纹；先冻结本轮源码和测试范围。不能等运行结束后才发现缺回执，也不能把随后读取/汇总报告的命令登记成此前未记录的编译或测试执行。

代码或用例确需在运行中继续修改时，保留原轮记录，区分原产物、原测试版本与后续修改，按实际影响重跑或显式复用；不修改旧 commit、tree、输入哈希、日志或退出码使回执变成当前版本。只有文档/测试材料变化时也应先核实复用范围，避免为材料整理反复构建。

用户明确要求聚合多个算子交付时，在准入阶段先检查当前材料协议、PR 统计和配对工具能否表达该范围。优先保留各算子的独立身份、有效范围与原始报告，聚合层引用子项；公共机制有独立来源。多接口/多硬件、原始 PTA 方法、补充 API 场景和连续序列的分母不能混成一个数字，也不能把聚合任务假装成某个单算子迁就工具。

检查器不支持授权范围时，明确列出哪些检查实际完成、哪些协议尚未覆盖，提前确定分任务或工具补齐方式。授权聚合不等于授权跳过验收；不能伪造回执、修改原始报告、删除有效失败或把自动门禁未通过改写成通过，也不通过重复已经有效的数值测试掩盖协议缺口。调整检查脚本或调度器仍按对应任务范围另行处理。

## 显式复用证据

```bash
python "$MS_SKILL_ROOT/scripts/operator_task.py" reuse \
  --task "$operator_task_dir/task.json" --kind build \
  --reason "只改 Python ST；算子与编译输入未变，环境及已有加载产物已核对"
```

详见 [构建与产物](build.md#非执行内容变化的证据复用)。命令只生成引用原记录及差异证明的新 receipt，`executed: false`，不会执行构建或测试。来源必须是该类最近记录，失败记录不能被更旧成功覆盖。复用链、原日志和输入指纹会重新核验；不能复用 lint。

## 执行 lint

`lint` 现在按完整 PR 变更范围执行本地检查矩阵：ClangFormat、Pylint、Cpplint、Cppcheck、Lizard、Cmakelint、Markdown 和测试说明检查；不适用项记为 `not_applicable`。回执包含策略哈希和逐项文件覆盖，`pre-push` 拒绝旧的或缺项的 lint 回执。工具/配置缺失或解析失败不能记通过。

Python 环境需有 `cpplint==2.0.2`、`cmakelint==1.4.1`、`pymarkdownlnt==0.9.33`、`lizard==1.17.19`（仅适用类型需要），Cppcheck 默认 `1.90`，ClangFormat/Pylint 仍按目标仓规则。`task.json` 可通过 `lint_tools.<检查名>` 的 argv 列表指定工具路径，通过 `lint_versions.<检查名>` 记录明确的工具基线；路径只放本机任务配置，不写入可迁移 skill 默认值。Markdown 本地使用 PyMarkdown 并转换仓库 MD 规则，不宣称与 CI Ruby 引擎完全等价；Lizard 默认按 CI 阈值 `-C 19 -L 100` 检查变更的 C/C++ 与 Python 源文件，并使用仓库 `whitelizard` 过滤存量例外。共享规则改变或新增其他语言时先核对 CI 要求，不能仅凭这张本地矩阵宣称全 CI 通过。

```bash
python "$MS_SKILL_ROOT/scripts/operator_task.py" lint \
  --task "$operator_task_dir/task.json" --python "$operator_python"
```

C/C++ 在自动流水线的 develop 提交前完成格式化；`lint` 命令对相对基线的所有 C/C++ 变更逐个比较 clang-format 输出，不改写源码。手工流程如运行 `bash scripts/format_source_code.sh -l`，须审阅脚本原地修改的 diff、amend 后再跑只读 `lint`。只记录实际覆盖的文件。

Python 使用目标 checkout 的 `.claude/skills/ms-pylint-fix/SKILL.md`、pylintrc 和路径/消息过滤表。 执行时关闭 Pylint persistent cache，避免只读 HOME 下缓存写失败污染 JSON；不裁剪原始日志来伪造可解析结果。保存原始 pylint JSON、退出码、过滤依据及有效问题；不扩大禁用项。过滤语法或 skill 结构变化无法识别时停止自动判断，先核对新规则。没有相应语言文件时记录为空范围，不声称执行过该语言检查。

## 质量与反馈检查

`init` 创建 `quality` 待填记录。旧任务没有此字段时，按 [质量证据与复盘](quality-evidence.md) 补齐后再执行发布检查，不把历史记录自动视为符合新要求。`pre-push` 和 `delivered` 检查支持矩阵、内存契约、原始验收范围、文档来源与产物哈希、关键日志分类和复盘。声明为 required 的 native 用例也会检查，即使任务为新增算子。

`quality.behavior_contract` 记录本次改变的行为边界及 PTA 同输入实测，尤其是新增拒绝条件和负例用例。检查器验证字段和证据文件，不能自动证明样本已覆盖所有相邻边界；review 必须对照最终代码和测试逐项确认。原始行为证据变化时，重新审查受影响的实现和负例预期。

首次编译前运行 `python "$MS_SKILL_ROOT/scripts/operator_task.py" check --task "$operator_task_dir/task.json" --stage behavior`。此门只核对阶段计划与 PTA 行为契约，不要求尚未产生的构建和测试记录；代码变更后若影响已记录的边界，先更新契约并复查。调度器使用本 skill 时，应把此门放在构建槽之前，不能等到 PR 前才发现行为依据缺失。

检查器输出 `quality.skill_feedback` 和未闭环日志；最终答复必须向用户呈现。通过只证明结构和引用证据一致，不能自动证明支持矩阵已穷尽、人工语义判断正确或消息实际已发给用户。

## 远端核验边界

当前内置 GitHub API 只读查询，凭据由脚本内部从 `GITHUB_TOKEN`/`GH_TOKEN` 或现有 `github-skills` 本机配置读取；不把凭据放进 task.json、命令行或报告。工具只发 GET/查询请求，不发布、修改或关闭任何 Issue/PR。网络、权限、字段或分页异常均报未验证，不降级为通过。远端原始响应保存在任务目录，检查时重新查询，不用旧缓存代替实时结果。

接口依据：[Issue 详情](https://docs.github.com/en/rest/issues/issues#get-an-issue)、[PR closingIssuesReferences](https://docs.github.com/en/graphql/reference/objects#pullrequest)。PR 详情、文件及 commits 使用同版本 REST API；平台迁移或字段不兼容时先调整核验工具，不猜测远端状态。

离线自测命令：`python scripts/test_operator_task.py`（从 skill 目录运行）。测试在临时 Git 仓库和模拟 API/工具输出上执行，不代表 Ascend 算子、真实 pylint 或线上 PR 已验收。

执行模式和构建产物字段按 [执行证据](execution-evidence.md) 填写。发布检查先检查本地，失败则不查远端；本地通过后仍实时查询。新增字段不自动补齐旧任务的验收结论。标准库离线回归使用 `python -m unittest discover -s scripts -p "test_*.py"`。

调度模式的恢复、编译前实现审核和有明确授权的 commit 例外见 [阶段与恢复](scheduler-stages.md)。默认单 commit 不变；例外必须由主 agent 登记，不能由算子会话自行填写一条说明解除约束。

## 独立发布入口

以下适用于原生独立任务，不要求安装 opdev；不支持三方人工记录。`init` 的新任务启用 `workflow_contract.delivery_gate=1`。旧记录不批量改写；通过本入口发布旧任务时也须补齐实际独立复核与生成记录，不能把历史结果自动升级成新证据。

1. **登记真实复核。** 开发 agent 按独立代码复核流程启动 reviewer，实质问题闭环后，用原回复/报告登记；不另写一份同内容报告。会话身份来自实际客户端，不能编造。

   ```bash
   python "$MS_SKILL_ROOT/scripts/operator_task.py" record-review \
     --task "$operator_task_dir/task.json" \
     --developer "$actual_developer_session" --reviewer "$actual_reviewer_session" \
     --report "$actual_reviewer_report" --verdict passed
   ```

   未闭环用 `--verdict needs_changes` 并逐项 `--unresolved`。相同开发/复核身份、报告改变、代码 diff 改变均拒绝发布。仅 Markdown/RST/docs 变化不要求重新代码复核，但仍检查对应文档和最终正文。身份字段和报告摘要不能证明客户端作者真实性，不能把自审包装成独立复核。

2. **准备 Issue。** 按 Issue 填充模板维护 `issue.md`，首行为标题；`issue` 命令按目标基线真实 Feature 模板校验、查重、创建/核对并登记。可以在测试前执行，不假装已经完成验收；没有实际发布授权的分析/本地验证任务不调用。

   ```bash
   python "$MS_SKILL_ROOT/scripts/operator_task.py" issue --task "$operator_task_dir/task.json"
   ```

3. **从实际报告生成 PR。** 完成本轮测试后，在每个必需的 `tests.<类别>.result_report` 引用原始 JSON 汇总或 JUnit：`path` 和 `sha256`。JSON 需要实际的 `verdict`、`effective_checks` 和 `count_unit`；JUnit 按成功测试项计数，跳过不计通过，失败/收集错误不忽略。数量必须与任务记录一致，不从退出码、文件数或手写正文推算。

   `--materials` 传当前业务材料 JSON，可复用已有材料文件，不复制整套事实表：

   按 [固定材料字段](pr-materials.md) 填 `delivery.description`；原生和三方模板各自固定字段，case 计数来自 `results` 引用的原始逐例报告，不手填数量。`delivery.test_prs` 保留真实链接和已验 SHA，正文只显示链接。旧 api/delivery 长段落不再作为正文生成输入。`--context` 可继续绑定本轮环境证据；发布版本等展示值填写在固定 environment 字段，不能从源码 commit 推断发布版本。

   ```bash
   python "$MS_SKILL_ROOT/scripts/operator_task.py" render \
     --task "$operator_task_dir/task.json" --materials "$pr_materials" --context "$verified_context"
   ```

   生成器读取目标基线真实 PR 外层模板，新增/存量章节和检查器共用 skill 内的结构定义。保存正文、源材料、原始报告及生成器摘要。首次遇到已有手写正文先用 `--output` 预览；核对后显式传 `--replace-body-sha256` 替换对应版本，原文保存到 audit。不能静默覆盖人工修改。

4. **检查、发布、回读。** Issue 已核对后执行：

   ```bash
   python "$MS_SKILL_ROOT/scripts/operator_task.py" publish --task "$operator_task_dir/task.json"
   ```

   入口依次核对复核/生成记录、完整 pre-push、执行一次受控 GitHub 发布、完整 delivered 回读。缺 lint、必需验收失败、模板缺项、过期源码或改动正文时不会调用发布端。创建正式 `open/draft=false` PR，并核对源码、正文、提交及 Issue；回读失败保留 published_unverified，不自动重复创建。已有不确定远端结果先只读核查后再恢复。

`publish` 只复查已有回执，不执行 build/run/lint，不重跑数值用例；缺检查返回对应阶段补齐。模型无法调用独立 reviewer 时继续其余开发验证，如实报告未完成，不伪造记录。用户明确要求临时联调时仍按固定模板保留已完成/未完成边界，不使用正式 publish 将未完成任务报为交付。

opdev 使用同一 `pr_render.py`，继续由其宿主发布，不调用独立 publish 再起第二条流程。原生工具无法拦截客户端任意外部 git/API 命令；统一入口是本 skill 的使用约束，不能宣称全局禁止绕过。
