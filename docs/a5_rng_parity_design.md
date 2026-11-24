# MindSpore Generator 统一接口与 Ascend 950 随机数对齐

## 范围与参考版本

基于 next_gen `6c261c451fc`，将现有 Generator 随机算子直接迁移为 Generator 参数，不保留 seed/offset 和 Generator 两套 Primitive。公开接口统一传递句柄，Graph 与 PyNative 在实际执行时消费同一份状态。后端仍把预留得到的 seed/offset 快照传给 ACLNN；这是内核调用协议，不是另一套前端接口。

参考 PyTorch 2.13、torch_npu `c798c65`、op-plugin `79a42714` 和 CANN 9.2.1。对齐依据是本地 PTA schema、RandomUtil 及算子真实执行分支。芯片实测为 Ascend950DT。

本次覆盖 20 个 Primitive，每个算子独立提交，共享机制单独提交：

| 公开入口 | 迁移的 Primitive |
| --- | --- |
| mint.multinomial | MultinomialExt |
| Tensor.uniform_、uniform_ext | InplaceUniform、UniformExt |
| Tensor.normal_、mint.normal 的四种重载 | InplaceNormal、NormalTensorTensor、NormalTensorFloat、NormalFloatTensor、NormalFloatFloat |
| mint.rand、mint.rand_like | RandExt、RandLikeExt |
| mint.randn、mint.randn_like | Randn、RandnLike |
| mint.randint、mint.randint_like | RandInt、RandIntLike |
| mint.randperm | RandpermExt |
| mint.bernoulli、Tensor.bernoulli_ | BernoulliExt、InplaceBernoulliTensor、InplaceBernoulliScalar |
| Tensor.random_、Tensor.exponential_ | InplaceRandom、InplaceExponential |

Dropout 不迁移 Generator 协议。旧的独立 seed 型 API（例如 ops.Multinomial、StandardNormal 等）也不是此表中的 Generator API，未将其重新设计。

## 统一状态对象

`mindspore/core/include/ir/generator.h` 和 `core/ir/generator.cc` 定义框架级 Generator/GeneratorImpl。Generator 是具有资源身份的 Value，持有共享实现；复制句柄共享状态，clone 创建独立实现。相等性和 hash 使用身份，不使用会变化的 seed/offset。

基类只保留 ManualSeed、InitialSeed、GetState、SetState、Clone 和设备信息。GetState/SetState 使用后端解释的 uint8 Tensor；通用层不再要求 seed/offset 或 16 字节状态。状态管理和后端预留内部加锁，快照与后续状态修改独立。

`plugin/ascend/res_manager/ascend_generator.{h,cc}` 定义 AscendGeneratorImpl，持有 Philox 状态，PhiloxEngineInputs 原子取得旧状态并向 4 对齐推进。Ascend 算子先验证具体后端类型与设备，再调用此接口。现有 Ascend 状态序列化保留 16 字节布局。CPU/GPU 在 `core/ir/legacy_seed_generator.cc` 注册原有 host seed/counter 实现；这不等于统一了旧 CPU/GPU 随机内核，也没有新增 MT19937 采样引擎。

`RegisterGeneratorBackend` 注册创建工厂及可选的旧 seed/offset 消费回调。CreateGenerator 每次创建独立实现；GetDefaultGenerator 按设备维护唯一实例。CPU/GPU 的旧 `_step` 仍精确按请求量推进，Ascend 的 `_step` 使用后端 Philox 对齐。旧消费回调不属于通用基类的必选协议，没有注册此回调的后端仍可完整支持通用状态接口。

`pybind_api/ops/generator_impl.*` 只做参数转换和状态管理委托，不再解码 seed/offset。Python 管理接口释放 GIL、等待已提交的前后端任务，再查询或修改状态。`common/generator.py` 的 Generator 只持有 C++ handle，不创建 Parameter 状态副本；clone_state 直接调用后端 Clone。

按本次确认的语义，Generator(device=None) 绑定创建时的当前设备，与 PyTorch 默认 CPU 的构造语义有意不同；创建后设备不再漂移。显式 device 未给 index 时使用当前设备索引，CPU 固定为 0。省略 generator 的随机算子则保留 None，由 PyNative/Graph 实际执行设备取得同一默认实例。Python default_generator 是当前设备默认实例的视图，不单独拥有状态。

manual_seed 重置所有已创建的后端默认实例，并记录尚未创建实例的初始种子；显式 Generator 不受影响。get_rng_state/set_rng_state 操作当前设备的默认实例。重设种子不替换对象，Graph 已捕获的 handle 始终引用同一个状态资源。工厂初始化在注册表锁外进行，发布默认对象和全局设种子串行化，避免延迟创建漏掉最近一次 manual_seed。

内部 Generator Primitive 收敛为 `(generator, step) -> (seed, offset)`，只为 Dropout 等旧消费者提供执行期步进。其 CPU host kernel 操作同一个资源，不再修改 Parameter。状态恢复使用 GeneratorSetState host primitive，在图执行时调用后端 SetState，保持与随机算子的副作用依赖；它接受后端自己的状态 Tensor 长度，不假定 16 字节。其他状态查询和设种子走后端对象接口。

## 参数链路与前端迁移

op-def 的原 seed、offset 两个输入替换为：

```yaml
generator:
    dtype: generator
    default: None
```

C++ 生成签名为 `std::optional<random::GeneratorPtr>`。类型解析、API 重载、PyBoost 生成、Value 与 Python 转换以及 Graph 抽象都识别此类型；不将它伪装为 Tensor。涉及的主要位置是 `ops_generate`、`include/pynative/forward/pyboost/converter.h`、`frontend/operator/composite/functional_overload.cc` 和 `utils/convert_utils_py.cc`。

公开 Python 包装和 Graph 的 standard_method 对显式 Generator 传递 `_handle`，省略时传 None。删除这些随机算子原先在 Python 中调用 `_step` 的逻辑。前端不判断 SoC，也不计算消费量；没有因 Graph/PyNative 不同而分别选 Primitive。

同一个现有 Primitive 的推导、手写 PyBoost、Graph KernelMod、CPU 包装/组合调用和 bprop 输入数量同步迁移。Generator 不可微，bprop 对它返回 None；对应随机采样的 Tensor 梯度规则仍保留。没有 Generator 参数的公开 like 接口保持原签名，内部传 None，由实际执行设备解析默认实例。

直接调用旧 Primitive 的用户需改签名，例如：

```python
# 原 MultinomialExt(input, samples, replacement, seed, offset)
generator = mindspore.Generator(device="Ascend:0").manual_seed(42)
out = MultinomialExt()(input, samples, replacement, generator._handle)
# 推荐仍使用 mint.multinomial(..., generator=generator)。
```

## Ascend 执行与 PTA 策略

`ops/kernel/ascend/aclnn/random_generator.{h,cc}` 集中提供设备校验、默认实例、随机模式和消费量计算。

职责分开：`ascend_soc::IsAclnnOnly()` 只判断设备；`EnsurePytorchRandomModeInitialized()` 仅在 A5+ 按需初始化一次 CANN 的 PyTorch 随机模式，返回 void；`RandomIncrement()` 只计算步长，不初始化 CANN。支持该设置的算子在预留状态前显式调用初始化函数。DropoutV3 和 SimThreadExponential 直接判断设备、使用自己的执行路径，不调用模式初始化；Exponential 的 Uniform 路径按 Uniform 的规则初始化。没有新旧模式选择参数或用户开关。

使用公共 `ascend_soc::IsAclnnOnly()`，通过 `GetSocVersion() >= SocVersion::Ascend950` 判断硬件代际，与 PTA 的接口语义一致。设备初始化在已有硬件名称注册表中同时记录类型化 SoC 枚举，随机模块不解析或匹配字符串；未知型号明确报错，后续硬件在设备注册表接入后使用同一枚举阈值。A5 及以上固定调用 aclnnSetPytorchRandom(1)，按进程初始化一次，不读取旧模式环境开关。较老设备保留固定 12 步消费和旧内核路径。A5 及以上按实际 shape、stride、dtype 和整数范围计算：线程块 256、最大块数 624、通常 unroll 4；int64 与整数范围分支按 PTA 调整 unroll；超过 32 位索引的张量按参考拆分算法累加消费量。空输入通常为 0，但算子自身的短路/固定预留规则优先。

| 算子 | A5 路径及消费规则 |
| --- | --- |
| Uniform、Normal、Rand/Randn、有界 Random/RandInt | 原 ACLNN 接口，按实际生成张量的布局计算消费量 |
| Tensor 概率 Bernoulli、Randperm | 对应 ACLNN，非空输入请求 10、按 Philox 实际推进 12；空 Bernoulli 不推进 |
| 标量概率 Bernoulli | 按固定 PTA e356d2ca60 / op-plugin 9f8981728 的更新，A5 按 numel 动态计算，较老芯片推进 12；空输入不推进 |
| Multinomial | 无放回或单样本按输入元素数；有放回多样本按分布行分批，每批最多 65535 行，推进 4 |
| Exponential | 非 float64 用 aclnnSimThreadExponential；float64 按 PTA 的 Uniform、减法、取负、log、除法及最小正值修正组合；lambda=inf 清零且不推进状态 |

PyNative 先完成参数检查、输出推导和内存准备，再解析执行设备、预留状态并提交 ACLNN。Graph 的 Resize 不预留状态，Launch 根据本次实际输入计算并预留，再构造本次 executor。

`random_generator_kernel.h` 的 LAUNCH_RANDOM_OP 保持每个 ACLNN 调用点独立。不能把静态缓存的 executor 获取宏封装到只有参数类型区分的通用模板中：不同 ACLNN 函数可能拥有完全相同的参数类型，导致错误复用函数入口。每次调用使用新的 seed/offset 参数，不复用编译期状态。

InplaceRandom 和 InplaceExponential 增加相应原生 Graph kernel，避免旧 func_op 组合继续传 seed/offset。InplaceRandom 保持现有 from_=0、to=None 的有界接口语义，本次没有新增 PyTorch 所有无参重载。

## Graph 资源与依赖

闭包和 Cell 成员捕获的 Generator 保持同一 C++ 资源引用，KernelTensor 使用 host 资源参数，不要求其拥有设备数据指针。算子声明 side_effect_mem，实际执行才推进状态；即使随机输出未使用，也保留状态副作用。Graph 与 PyNative 交替调用同一实例时连续消费，图外 set_state 后可重放相同序列。

本次验证资源捕获、动态 shape 以及图外保存恢复。不承诺图函数每次调用替换 Generator、编译图内部 manual_seed/get_state 的完整依赖、MindIR 导出、跨进程资源恢复、重计算或 ACL Graph capture/replay。这些能力需要额外的资源绑定与状态管理设计，不能把普通 Graph 执行通过等同于 capture/replay 支持。

## Dropout2d 的依赖处理

Dropout2d 原组合实现调用 InplaceBernoulliScalar(seed, offset)。直接迁移 Bernoulli 后，这个调用必须同步消除，否则编译仍依赖旧签名。

Dropout2d 保留原 seed/offset 协议及消费量，直接使用 aclnnInplaceBernoulli 生成通道 mask。Graph 使用专用 kernel 执行相同的 mask、缩放和乘法；bprop 用原前向 seed/offset 重放 mask，不额外推进 Generator。PyBoost 内部组合关闭重复梯度记录，整体规则负责反向。此修改不将 Dropout 接入新 Generator 协议。

## 验证与限制

使用当前工作树独立生成、增量 C++ 构建和安装至 build/package。原 next_gen 依赖缓存复用；不将此描述为从空目录开始的官方全量 CI。运行前核对 mindspore.__file__ 指向当前产物。

本轮后端工厂重构的验证：

- 新增工厂/默认实例/图内恢复回归与已有随机数、Multinomial、Dropout2d、Ascend Generator 管理测试合计 128 项通过；CPU Generator 管理 6 项通过。
- 原有 Tensor normal_/uniform_/random_/bernoulli_/exponential_、mint Bernoulli、Normal/UniformExt 迁移用例合计 52 项通过，保留原 Bernoulli 图内状态恢复用法。
- 56 组输出/offset 与 PTA 对拍、24 组 dtype/布局对拍通过；MS 设置旧环境变量仍使用 PTA 新随机机制。
- 独立测试后端以 24 字节不透明状态经过 Python binding 和 Graph 状态恢复，验证 clone、默认身份、不同设备索引和懒初始化种子；真实 Ascend 实现的四对齐、快照及 4 线程 400 次预留无重叠通过。
- Dropout2d 显式状态的新旧版本对比仍为 32 组、96 项输出/梯度/状态精确一致。全部 C++ GTest、真实多卡并发采样以及非 A5 硬件仍未执行。

以下是本次后端工厂重构前已完成的验证，重构后的结果随 PR 更新：

- 19 个非 Multinomial 算子的分进程 PTA 对拍，尺寸 0、128、800000，每例连续执行两次，同时逐元素比较输出及 offset：56 组有效用例通过。NormalFloatTensor 的空 std 被 PTA 拒绝，单独检查异常与状态不推进，不计数值通过。
- `tests/st/mint/test_rng_*.py` 加 `test_multinomial.py`、`test_dropout2d_rng_dependency.py`：115 项通过，覆盖 Graph/PyNative 连续执行、图外状态恢复、交替执行、布局及 Dropout2d 反向。
- 现有 Rand、Randperm、Tensor normal_/uniform_/random_/bernoulli_/exponential_、Bernoulli 前反向测试：42 项通过。
- 迁移旧 Primitive 签名后的 Normal 和 UniformExt 测试：17 项通过，保留原动态输入形状，显式在图外重置状态比较 Graph/PyNative 重放。
- CPU Generator 管理测试 6 项通过；独立 C++ 测试覆盖快照、clone、四对齐及 4 线程 400 次预留无重叠。
- Multinomial 六组 PTA 对拍包含多于 65535 行和大类别数，输出及 offset 一致。

映射测试框架仍将随机算子标记为独立随机流，未同步本次 Generator 状态，因此会阻止数值比较。这些结果单独报告为适配阻塞，不算通过；本次未修改共享测试适配机制。四份映射文件选中 15 个方法，108 次随机调用被阻止、7 次 out 调用排除，实际数值比较为 0；相同 15 项原始 PTA 基线全部通过。

补充 Uniform/Normal/Random/Exponential 的 float16/float32/float64、连续/转置布局共 24 组：连续两次调用的输出及 offset 与 PTA 精确一致，Graph 重放与 PyNative 精确一致。Exponential 覆盖非整数 lambda=2.3。Dropout2d 使用固定相同 seed/offset 与迁移前 wheel 比较 32 种组合的输出、梯度和状态，共 96 项精确一致；公开入口回归 32 项通过。这些旧版本比较显式控制 seed/offset，未将不同进程的未设种子输出当作同种子比较。

未在其他芯片上实测，未执行全部 C++ GTest 或全仓 CI。Tensor std 非法值的前置校验、全部 dtype/布局/超大索引、跨设备默认状态、高阶梯度及随机算子全量 API 兼容性也不能由上述有效输入对拍推导。涉及失败时的状态推进仍需逐入口按 PTA 核对。

## 调试记录

本轮重构修复了 pybind module 注册的 const 用法，图推导参数校验需容纳副作用 Monad，旧步进输出需明确为 Tensor 类型；默认资源查询使用 constexpr，图内恢复使用 host primitive，避免图解析尝试解析 pybind 方法。上述失败均有原用例回归。

此前编译阶段补齐了 Generator 在 API 类型提示、PyBoost converter 和 Graph 重载中的类型映射，并同步旧调用点、推导与 bprop 的参数数量。运行时补齐 Generator 的 ValueToPyData 身份转换；修复不同 ACLNN 共享模板静态函数缓存的问题。布局测试发现 Tensor.random_ 缺少 Graph 方法映射，补齐 resource.cc 与 standard_method.py 后使用原生 kernel；Exponential Graph 路径改用 FetchRealScalar 保留 Python double 值，并按 PTA 使用除法处理 float64。Dropout2d 组合路径关闭内部重复梯度记录。以上均有定向回归。

验收流程的改进建议：Generator 迁移必须同时检查连续两次输出和 offset，并增加 Graph/PyNative 交替重放、非整数标量及非连续输入；原地组合实现新增整体 bprop 时检查内部梯度记录；包含静态函数缓存的 ACLNN 宏应保留独立调用点。共享映射机制需要单独设计随机状态同步后才能用于此类逐元素验收，本次未改写该机制。

## 通用测试、A5 策略测试与 CI 接入

通用行为测试使用 `platform_ascend910b`，不加 skip。19 个随机 Primitive 的用例保留
Graph 连续执行、PyNative 重放和两者交替执行，比较输出及完整状态快照，不依赖 A5 固定 offset。
默认实例共享、clone、设备绑定、旧 `_step` 与采样共用状态、图内状态恢复也按同一原则迁移；
已有布局、Multinomial 动态形状/异步顺序及 Dropout2d 前反向回归使用相同的 910B 标记。
Multinomial 与 Randperm 混合调用的重放另有独立通用用例。

A5 策略测试使用 `platform_ascend950` 和 `pytest.mark.skip`，等待 Ascend 950 CI 调度接入：
19 个 Primitive 的精确 offset 检查（各 3 种尺寸）、Multinomial 混合调用的 offset 序列、
忽略 PTA 旧模式环境变量的策略测试。共 21 个函数、59 个参数化测试项。
`NormalFloatTensor` 的空 std 异常和状态不推进检查仅保留在 A5 测试中；通用重放使用非空输入。
跳过结果不计数值验证通过。

两个标记之间不共享测试函数，也没有运行时芯片查询来选择预期值。
Python 不再导出 `MSContext.is_aclnn_only()`，生产随机算子仍通过 C++ `ascend_soc::IsAclnnOnly()` 判断硬件。
`platform_ascend950` 已在 `tests/mark_utils.py` 和两份 ST pytest 配置中注册。
平台标记只参与筛选，不执行硬件探测，通用部分可通过 `pytest -m platform_ascend910b` 选择；
A5 剩余部分通过 `pytest -m platform_ascend950` 选择后仍会按显式 skip 跳过。

仓库内可确认的调度相关链路：

- `arg_mark` 添加 pytest 标记；有 `npu-smi` 时，将用例路径、平台、级别、卡数和显存需求写入
  `tests_mark_info.txt`。仓库中没有找到读取此文件并分配 CI 机器池的代码。
- `.jenkins/task/config/mapping_task.yaml` / `.json` 是改动路径到任务类别的映射，未配置新平台的机器池。
- `tests/st/scripts/run_st.py` 是旧版 ST runner：从 `case_env_config` 按 `env_type` 找平台标记，
  通过 `pytest --collect-only -m` 筛选，再从配置的 `device_ids` 启动单卡进程、设置 `DEVICE_ID`。
  它是本机卡资源分配，不包含远程 worker 调度。
- 旧 runner 默认配置仍使用 `platform_arm_ascend*_training`，标记解析器仍要求 `env_onecard` 等旧卡数标记。
  `run_st.sh` 虽有 ascend910b 分支，但参数白名单不包含 ascend910b；这些脚本不能据此认定为当前 PR CI 入口。

本次未修改旧 runner 或臆造 A5 机器池名称。当前线上 CI 的任务入口、标记白名单及
`platform_ascend950` 到 A5 worker 的映射仍需在实际 CI 配置中确认；注册标记本身不代表已完成自动调度。
当前工作机只有 A5，本轮拆分后的通用测试在已有的 rebase 前构建包上检查；不能据此宣称 A2 实机通过，
也不能替代 rebase 后的全量编译或验证新二进制已移除 Python 绑定。

拆分验证：严格标记模式选择两组用例，结果为 118 passed、59 skipped、2 deselected。
118 项包含当前测试文件中的既有 910B 回归；这是在 A5 上对通用逻辑的验证，不是 A2 实机结果。
