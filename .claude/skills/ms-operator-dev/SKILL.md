---
name: ms-operator-dev
description: "开发、修复或验证 MindSpore Ascend PyNative 算子，以及明确授权的公共特性；支持 A2/A5 同分支实现和跨芯片补验。普通 ATen 对齐 mint，torch_npu 接入 mint.npu，独立三方库接入 MSAdapter；公共机制独立 PR，核实源码、产物和有效测试，不授权无关重构。"
---

# MindSpore 算子开发

按指定接口开发或修复 Ascend PyNative 算子，对齐固定版本上游契约，核实实际构建产物和有效测试。用户任务决定算子、范围及交付方式；只要求分析、搭包或本地验证时完成该范围，不自行扩展到其他接口或发布。

## 使用前配置

独立使用不要求安装 opdev。执行开发任务前读取 [配置与依赖](references/environment.md)，确认本次实际 skill 目录、统一配置和目标仓资源，按当前阶段运行只读预检；缺少测试仓路径时先询问用户。纯源码分析不要求准备设备或发布凭据。本 skill 不包含调度器、PTA 对拍框架或 ATK 资产。

## 已有 PR 先判断任务类型

用户给定已有 PR 时，先读 PR 描述、变更和验证记录，按 [已有 PR 跨芯片验证](references/existing-pr-validation.md) 判断是否为换机器补验。例如 A2 开发完成后到 A5 验证，或 A5 开发完成后到 A2 验证：核实 PR 精确版本、本机目标设备及用例范围后，直接进入构建和验收，不重新启动新增开发或预先修改算子。发现失败先归因，确认算子缺陷后转入对应修复流程。普通代码审查、继续实现或范围不明的 PR 不自动归入补验。

## 再选接入路线

用户指定公共特性，或算子开发中已明确授权修复公共机制时，采用 [公共特性线路](references/public-feature-workflow.md)：公共代码独立 PR，按目标仓官方模板说明背景、问题、受影响用例、方案和测试；以相关 PyNative 回归和随 PR 提交的新增用例看护场景，图模式单列参考。构建和测试工具按其真实对象验收，不虚构算子或 PTA/ATK 通过数。该线路不授予未获得的公共改造权限，也不替代单算子完整验收。

按业务公开接口的归属选择原生或三方路线；新增、修复、已有 PR 验证是路线内的任务类型，底层使用 ACLNN 不决定公开命名空间。

| 指定接口 | 公开落点 | 首先阅读 |
|---|---|---|
| 普通 ATen / PyTorch 接口 | `mindspore.mint` 及对应子模块 | [原生算子流程](references/native-operator-workflow.md) |
| `torch_npu.npu_xxx` | `mindspore.mint.npu.npu_xxx` | [原生流程](references/native-operator-workflow.md)，再读 [mint.npu 接入差异](references/mint-npu-operator-workflow.md) |
| `fla_npu`、`cann_ops_transformer`、`cann_ops_nn` 等独立三方接口 | `msa_thirdparty/<库名>`，保持上游顶层导入 | [三方库流程](references/thirdparty-operator-workflow.md) |

每条路线自行定义上游来源、芯片/参数范围、实现、构建和测试资产要求。原生新增和修复默认在当前开发分支一次性完成 A2、A5 的相关算子业务实现；PTA 有 A5 分支时必须本轮接入，缺机器只影响实测，不能把代码留到换机补验时再写，详见 [芯片分支覆盖](references/chip-coverage.md)。PTA/ATK 仓配置、mint 参数暂不接入项在原生流程维护；三方按目标接口与原生产物支持确定。选定路线后只加载当前阶段需要的参考，不遍历全部文档。

## 再选执行协议

开发前按 [执行协议](references/execution-protocols.md) 确定任务记录、检查工具和恢复方式：原生独立任务使用现有 `operator_task.py`；已有宿主集成的原生 opdev 任务跟随 handoff（可选兼容，不随本 skill 发布调度器）；三方目前逐阶段人工核对证据。三者不混填、不伪称工具支持。分析任务不必创建开发记录。

修复先保留原失败与基线；新增先确认真实接口缺口。代码开发完成后，启动一个独立 agent，按 [独立代码复核](references/independent-review.md) 检查是否遵守本次适用的 skill 流程；发现实质问题则修改并交回复核，直至问题闭环或明确阻塞。初次复核可在耗时编译前进行，随后完成构建/加载核对、验收、必要的增量复核及 lint 与交付；复核不代替运行验证。已有 PR 纯补验不强制代码复核，发生源码修复后进入本流程；调度任务遵守当前 handoff，不重复已有的独立审查。

## 通用规则

- 修改前阅读 [范围与公共机制边界](references/common-boundaries.md)。复用框架已有机制，在已授权的算子业务层修复根因；公共缺口按核心路径阻塞或个别场景延期处理。
- 实现对齐和有效测试必须同时成立。参数处理、类型转换、输出分配、分支和前反向以固定上游语义为依据，不能用无依据的 cast、同步、后处理或替换算法换取通过。
- 修改手写源码和生成输入，不直接修补生成产物；保持只读上游源码和原始测试。MS 自有用例的契约调整须有目标依据，不改测试掩盖实现缺陷。
- 在独立分支/worktree 工作，核对精确源码、实际构建和加载产物；保留有效缓存及证据，源码/资产变化只重做受影响阶段。不覆盖无关改动。
- 固定验收范围、同输入基线和比较标准。原始失败、skip、缺资产、适配阻塞和未验证项单列，不计通过；异常一致不计数值通过。前向、一阶、高阶、芯片和执行模式分别记录，不能互相代替。存量能力按影响面回归。
- 普通 `torch`/ATen 和 `torch_npu` 算子按 [MindsporeOpTest 开发与验收](references/mindspore-optest.md) 准备 `configs/mint` 对拍 YAML、`assets/atk_addon/<完整 API>.yaml` 输入设计及仓库相对映射，用现有生成器按 `shape` 模式生成，并完整执行生成的全部 case；基于对应 MS 算子 PR 的真实产物验证前反向和异常类型。测试 PR 不改 README，不新增来源 JSON、资产清单或检查器；缺外部 ATK_CIDA 不自动阻塞，也不替代原始 PTA 和其他必验范围。
- 测试仓库的框架自身问题（包括 gen.py/run.py）可以直接修复并随该算子的测试 PR 交付，不强制拆分框架 PR 或独立 commit；用户另有明确交付指令时按已有授权执行，不因涉及共享测试代码而停工，也不在算子实现或用例中规避。保留原始失败、修复依据及受影响范围回归，不能删样本、放宽阈值或掩盖产品缺陷；详见 [测试框架修复边界](references/test-repositories.md#测试框架自身问题的修复)。
- 两个对拍测试仓的算子资产有修改时，分别基于各自仓库创建或更新独立测试 PR；链接放在 MS 算子 PR 正文末尾，已验 SHA 保留在内部配对记录和测试 PR。流程和正文生成材料见 [两个测试仓 PR 交付](references/test-repositories.md#两个测试仓的变更以-pr-交付)，不只把链接留在 Issue，不为未修改的仓创建空 PR。
- PTA 验收与正文生成按 [报告材料](references/pta-report-evidence.md) 区分独立基线和映射对拍；兼容真实 JSON/JSONL 方法记录，汇总与 JUnit 不替代逐方法调用证据。
- 存量 KBK 修改前成功、修改后失败时先尽可能修复；确认是图模式公共机制限制且本轮难修复，可按 [KBK 回归例外](references/acceptance.md#执行模式与-kbk图模式回归) 保留证据并在 PR 披露后继续创建流程。PyNative 必需验收必须通过，KBK 延期失败不计通过；普通缺陷、未归因或未运行不能使用该例外。
- 新增 MindSpore Ascend Python ST 用例统一使用 `plat_marks=['platform_ascend910b']`，按当前 A2 门禁收集；A5 实测及芯片专属场景按 [验收规则](references/acceptance.md#新增用例的平台标记) 单独记录，不从标签推断支持范围。
- 不新增或要求构建 C++ UT 可执行文件；以本轮上游对拍、公开 API 与正常 MS Python UT/ST 验收。不同来源与单位的测试数字分别报告，不能用退出码零代替有效比较。
- 新增 API 和接口变更按 [文档规则](references/api-documentation.md) 核对英文真实源、使用目标仓 `ms-document` 检查并同步中文；无关内容不扩写。
- 发布前 lint 必须按完整 PR 文件集合核对适用检查、工具版本及实际结果，缺项不得算通过，局部结果不得冒充 CI 全通过；按 [交付规则](references/pr-delivery.md) 完成最终 lint、单算子提交范围、Issue/PR 模板及远端核验。Issue 按 [填充模板](references/issue-template.md) 写清具体问题/缺口、方案边界和可执行的验收条件，不能只填齐栏目。会话中已确认的授权和例外持续有效；不增加合并或额外通知。

## 固定 PR 正文

按 [固定正文模板](references/pr-template.md) 选择原生或 MSAdapter 三方路线，填结构化字段并由同一生成器生成和检查。正文只显示 A2/A5 case 通过率、失败/未完成及原因；对拍分母排除上游原测失败和跳过，不排除 MS 失败。上游依据用实际发布版本，源码和逐阶段计数留在内部证据。行为差异只写应用本 PR 后仍存在的差异，不重复测试归因；不新增性能验证段。三方默认 PyNative，不添加模式或一阶/高阶支持行，用例随本 PR 提交。

## 发布入口

原生独立任务按 [阶段工具](references/task-checks.md#独立发布入口) 使用 `record-review → render → publish`，Issue 可在开发前用 `issue` 创建。新任务的发布检查必须核对最终代码对应的独立复核和共享生成器回执；正文、lint 或必需验收缺项时不发布。不要绕过入口直接 push/创建 PR，也不自行用“临时 PR”降低要求。只有用户明确要求预览/联调时按该范围报告未完成，不冒充正式交付。

opdev 也调用本 skill 的正文生成器，主 agent 只按配置审核 PR/Issue 格式与内容组织，不重复运行测试；代码复核和必需验收仍在算子流程内完成。三方保持其人工协议，不套用原生发布命令。

## 完成与恢复

开发持续到授权范围完成或明确阻塞。核心实现/必需验收失败不交付；三方 ATK 默认按[双端主验收](references/thirdparty-operator-workflow.md#测试资产与验收)比较同输入的真实 torch_npu 与 MSAdapter 输出，CPU reference 仅作可选诊断。已复现且双端输出一致的 CPU 诊断差异按该页非阻塞规则保留数据并交付；精确延期按公共边界披露。失败检查阻断依赖动作，可继续独立诊断，不能在同一批次无条件继续提交或发布。

只维护当前执行协议指定的事实来源。恢复时读取当前阶段、最后已证实结果、源码/资产版本、最近失败和下一步；已否决方案的结果不当作新实现证据，不因重启会话重做整套流程。

交付报告给出实际改动、有效验证、未覆盖/延期和真实远端状态；每次算子交付或 PR 更新都反馈本轮 skill 复盘：失败、规则缺口或执行偏差、已修正和未闭环项，无新增问题时明确说明。建议本身不授权修改 skill。

近期已获授权落地的复盘检查项见 [2026-12 交付复盘](references/retrospective-2026-12.md)（近似接口名与原位语义、PTA/ATK 覆盖广度、辅助张量 shape、dtype runner、更新测试证据后的 rerender/evidence 门禁）。
