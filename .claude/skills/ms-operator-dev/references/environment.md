# 配置、依赖与使用前检查

本 skill 包含算子开发规则、记录和验收检查脚本；不包含 opdev 调度器、PTA 对拍框架、ATK 测试仓、编译产物或 CANN。独立开发可以直接使用，无需安装 opdev。已有调度器调用本 skill 时继续按其 handoff 工作，兼容说明不代表本次发布调度器。

`MS_SKILL_ROOT` 应指向本次实际读取的 `SKILL.md` 所在目录，由调用方确认；不假定 Codex、Claude 或其他客户端的固定安装目录。

## 统一配置

skill 当前名称为 `ms-operator-dev`；配置继续沿用历史的 `mindspore-pta-operator` 命名空间，改名不迁移用户配置，也不要求安装旧名称的 skill。

复制 [空配置模板](../assets/config.example.json) 到本机配置位置，填写当前机器的值。默认位置为 `~/.config/mindspore-pta-operator/config.json`，可以用 `MS_OPERATOR_CONFIG` 环境变量或工具的 `--config` 指定其他文件。显式指定了不存在的文件时直接报错，不回落到另一份旧配置。

配置只保存路径、命令、版本和凭据引用；GitHub token 放在配置指定的环境变量（默认 `GITHUB_TOKEN`，兼容 `GH_TOKEN`）或独立凭据文件中。不要在配置中添加 token 明文。示例中的空值需要按任务填写，不表示相应能力已经可用。

| 配置项 | 内容 |
|---|---|
| `paths.mindspore` | 用于预检的 MS 源码根目录；具体任务仍用 `init --repo` 指定其开发 worktree |
| `paths.pta_source / op_plugin_source` | 已核对的 torch_npu 与 op-plugin 源码位置；独立仓未显式覆盖时，预检使用其 `third_party/torch_npu` 及内部 `third_party/op-plugin` |
| `paths.build_checkout / cann_env` | 本轮构建 checkout 和已验证的 CANN 环境脚本；预检不切分支、不执行脚本 |
| `test_repositories.pta_root / atk_root` | 用户确认的 MS/PTA 对拍仓与 ATK 仓根目录 |
| `python` | 本轮检查/执行使用的解释器，不写 conda 环境名；测试实际命令仍显式使用对应解释器 |
| `skills.pylint / document` | 可选的辅助 skill 文件位置；空值时在目标仓按 frontmatter 名称定位 |
| `repository` | 可覆盖 PR/Issue 模板、pylintrc、过滤表、Markdown 规则和结构化 Pylint 策略的位置 |
| `lint.tools / lint.versions` | 工具 argv 列表和目标 CI 版本；禁止填 shell 命令字符串 |
| `credentials.token_env / token_file` | GitHub token 的环境变量名或 JSON 凭据文件；文件中的键为 `access_token`，默认凭据文件为 `~/.config/github-skills/config.json` |
| `revisions` | 可固定 `pta_source`、`op_plugin_source`、`pta_tests`、`atk_tests` 的 commit，预检核对实际 HEAD |

`paths`、测试仓路径、解释器路径及工具可执行文件路径相对于配置文件目录；支持 `~` 和环境变量。工具 argv 的首项是可执行文件，`./`、`../`、`~/` 或环境变量开头的路径实参也按配置目录展开；`-m` 后的模块名等普通参数保持原样。仓库规则文件和辅助 skill 的相对路径则相对于当前 MS checkout。

工具示例只表达配置结构，实际路径由使用者填写：

```json
{
  "lint": {
    "tools": {
      "cppcheck": ["${LINT_BIN}/cppcheck"],
      "pylint": ["${LINT_PYTHON}", "-m", "pylint"]
    }
  }
}
```

该片段需要合并到完整模板。变量未定义、工具字段拼错或 argv 类型错误均报错，不静默忽略。

首次使用时仍按 [测试仓规则](test-repositories.md) 一次询问用户两仓位置。原有 `test-repositories.json` 和 `MS_OPERATOR_TEST_CONFIG` 继续兼容；已有配置不自动迁移或覆盖。新配置优先使用统一文件，更新测试仓只修改其中的 `test_repositories`，保留 lint 等其他内容；已有上游源码路径显式覆盖时，一并核对其是否仍属于目标版本。`doctor.py` 与路径检查器使用同一套测试仓选择规则，输出实际配置文件；旧文件只提供测试仓位置，不补造缺失的 MS、CANN 或工具配置。

## 环境依赖

| 阶段 | 依赖 |
|---|---|
| 记录、源码分析、离线检查 | Python 3.10 或更新版本、Git、Bash；脚本本身只用标准库 |
| Ascend 构建和运行 | Linux、可读的 `/proc/self/maps`，以及目标 MS 分支要求的编译器、CMake、CANN 与驱动；NPU 测试还需要可用设备 |
| Python/C++ 检查 | 目标 CI 对应的 Pylint、ClangFormat；C++ 检查还需 Cpplint、原生 Cppcheck，以及解析 CCN/NLOC 的 Lizard |
| CMake/Markdown 检查 | Cmakelint、PyMarkdown，以及目标仓规则文件 |
| 精度验收 | 版本相容的 MS、torch、torch_npu、原始 PTA/op-plugin 用例及单独的对拍框架；ATK 按其 README 准备 |
| 发布核验 | 可访问 GitHub API 的网络和对应凭据；只读核验使用 `remote_readback.py`，受控 Issue/PR 写入使用 `github_delivery_*.py` |

可在单独的检查环境中安装 [Python lint 依赖](../assets/requirements-lint.txt)。Pylint/ClangFormat 版本按目标 CI 确定，Cppcheck 为原生工具，不能仅靠该 requirements 文件准备；使用已验证的本机工具、工具环境或目标架构的环境包，并在配置中记录对应路径和版本。skill 不下载工具、不自动修改系统环境，也不自带某台机器临时编译的二进制。

缺少能力时在开发前列出准确缺项。预检成功不证明设备可用、构建成功或数值验收通过，也不取消本轮必验测试。用户明确缩小验收范围时记录授权，不因为缺 ATK 自动跳过。

## 只读预检

```bash
export MS_OPERATOR_CONFIG="$operator_config_file"
python "$MS_SKILL_ROOT/scripts/doctor.py" --stage analysis
python "$MS_SKILL_ROOT/scripts/doctor.py" --stage lint
python "$MS_SKILL_ROOT/scripts/doctor.py" --stage tests
python "$MS_SKILL_ROOT/scripts/doctor.py" --stage delivery
```

也可用 `--stage all` 一次核对全部，或用 `--repo` 指定本次 checkout。仅在用户已明确本轮不验另一仓时，测试预检使用 `--kind pta` 或 `--kind atk`。预检输出逐项结果，失败返回 2；不初始化 MindSpore/NPU、不执行 CANN 脚本、不编译、不发网络请求、不写配置。发布预检只确认凭据来源存在，真实网络和权限由后续远端回读确认。

`--stage lint` 是首次准备完整检查环境的预检，会检查全部工具与辅助资源；具体算子的必需检查仍由 `operator_task.py lint` 按完整 PR 的实际变更类型决定。全环境未齐不等于所有算子都无法开发，不把某个不适用工具的缺失当作该算子的失败或公共机制阻塞。

新任务使用统一配置后，`operator_task.py init` 将已解析的非秘密设置和配置摘要写入任务记录，后续 lint 使用该快照及任务显式覆盖，防止编辑机器配置后静默改变正在执行的任务。已有任务保持原设置；迁移已有任务需要核对源码、产物和证据，不能批量替换旧报告路径冒充新机器验证。凭据由当前机器配置读取，不冻结 token 值。

任务中的工具命令、版本或规则位置改变后，旧 lint 回执失效；发布前按新配置重跑对应检查，不沿用旧工具执行结果。

## 目标仓辅助资源

Pylint 和文档 skill 分别按 `ms-pylint-fix`、`ms-document` 名称，在目标仓 `.claude/skills`、`.agents/skills`、`.codex/skills`、`skills` 中定位。不按本 skill 的安装目录推断资源位置；重名或缺失时要求填写配置，不任选一个。规则文件和模板默认沿用目标 MS 仓的实际目录布局（如 `.jenkins` 与模板目录），布局不同则显式配置。

当前版本仍兼容 Pylint skill 中已有的 `Don't fix pylint issues:` 清单。目标仓改变其文本格式时，可使用 [结构化策略模板](../assets/pylint-policy.example.json)：由开发者审阅目标 skill 的实际规则后填写 `excluded_symbols`，将目标 Pylint `SKILL.md` 的 SHA256 写入 `source_skill_sha256`，并通过 `repository.pylint_policy` 引用。这里 SHA256 指目标 Pylint `SKILL.md`，不是策略 JSON 自身。检查器核对来源哈希；规则改变后必须重新审查，不猜测排除项，不扩展共享过滤表。

## 外部测试资产与发布范围

当前团队的 PTA 对拍资产位于独立仓库 `ms-pta-parity`，由用户指定本机 checkout 根目录。框架模块是 `pta_parity/`，上游 PTA 以 `third_party/torch_npu` 子模块固定，op-plugin 位于其内部的 `third_party/op-plugin`。MindSpore 从已安装包或本任务构建产物加载，不要求对拍框架放在 MS 源码仓内。

预检只在用户配置的根目录内识别独立 `pta_parity/` 或旧 `tests/st/pta_parity/` 布局，核对 README、接口登记和常用运行器及版本，不跨目录搜索替代仓。两种布局同时存在、文件缺失或仅提供普通上游 PTA checkout 时均报错。旧布局只用于明确保留的历史资产，不能将新仓命令机械替换为旧模块路径。初始化和安装按测试仓 README 执行；预检不自动下载或构建。

ATK 仍是独立测试仓；预检仅核对路径、README 和版本，具体入口与输入依赖按其仓库说明检查。

本 skill 的 [验收协议](acceptance.md) 和 paired-results 检查器适用于这套报告结构。缺少该资产时不能拿普通 PTA pytest 的通过数代替 MS/PTA 对拍；框架升级后先核对登记及报告格式，不能只替换目录继续使用旧统计。

随 skill 发布 `SKILL.md`、`agents`、`references`、`scripts` 和本页引用的配置/依赖模板。排除缓存、凭据、本机配置、任务记录、报告、框架二进制和独立调度器代码。保留离线测试用于迁移后验证：

```bash
python -m unittest discover -s "$MS_SKILL_ROOT/scripts" -p 'test_*.py'
```

上述测试不需要 NPU 或 opdev，不代表真实工具、NPU、网络及两个测试仓已验收。
