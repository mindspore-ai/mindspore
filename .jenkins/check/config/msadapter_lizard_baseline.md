# MSAdapter 存量 Lizard 告警审计与豁免

本记录对应 PR !93461 的 CI #11452，审计基线为 `72c5d1465f692e2a867e5e0fbb45190d631db67f`。
迁入 MSAdapter 的上游基线为 `202968fb389d26693bbcd7845a36b96a39a8cedc`。本次处理保留运行逻辑，对既有复杂度建立迁移基线，后续重构单独开展。

## 来源分析

101 项告警涉及 76 个函数：51 项 CCN 告警和 50 项 NLOC 告警，其中 25 个函数同时触发两项限制。逐项对照后的分布如下。

| 类别 | 来源判断 | 函数数 | 告警数 |
| --- | --- | --- | --- |
| A | 沿用上游执行结构 | 54 | 72 |
| B | 继承上游结构并作适配 | 14 | 19 |
| C | ATen 算法移植到 Python | 2 | 3 |
| D | MSA 侧兼容实现 | 6 | 7 |

结构比对忽略命名空间、类型标注、说明和字符串文本差异，用于判断实现来源。PyTorch v2.3.1、v2.5.1、v2.6.0 是对照快照；这里不推断原项目的精确导入版本。
Apex 对照提交为 `4db540366dd9e3c1545825550685f630e3efbe01`；torch_npu 对照提交为本机 Git 对象 `06591136ba20e2f53f2135ba9ba3f6204aa76ee8`，使用该提交的 `torch_npu/testing/testcase.py`，未读取该仓库的工作区改动。

50 项 NLOC 告警中有 24 项在去掉 docstring 后降至 100 行以内。例如 `rpc.async_execution` 为 161 NLOC，去掉说明后为 5 NLOC；`register_parametrization` 为 194/73，`CommDebugModeExample.example_MLP_operation_tracing` 为 296/9。该现象涉及文档计数，应与运行逻辑复杂度分开评估。

部分高复杂度有明确上游结构依据：`Module._call_impl` 在 PyTorch v2.3.1 中为 CCN 53，MSA 中为 46，并加入 MindSpore hook 衔接；FSDP、DTensor、checkpoint、数据加载等保留了大量上游分支。
`sumproduct_pair`、`einsum` 可对应 ATen `Linear.cpp` 的求和乘积和标签解析算法，但 MSA 已将其移植为 Python 实现。`_slice_helper`、`diff`、RNN 初始化和三个 nested 辅助函数属于 MSA 侧兼容实现，保留为后续重构项。

## 豁免范围与维护约束

- 按本次迁移决策，豁免清单中的全部 101 项存量告警，包括 MSA 侧实现；这项决策不以“全部来自 PyTorch”为依据。
- 项目阈值保持 CCN ≤ 19、NLOC ≤ 100。对名称在文件内唯一的 68 个函数，使用现有 `whitelizard.txt` 的文件/函数规则。
- 其余 8 个方法存在同名方法，使用该函数内的 `# #lizard forgives` 注释，避免文件级 `__init__`、`forward`、`__call__` 或 `_step_microbatches` 规则影响其他类。
- 函数内注释使用与 CI 一致的 Lizard 1.17.19 验证，恰好忽略选定的 8 个函数；同文件其他函数的 CCN、NLOC 和 token 数保持一致。
- 新增文件和其他函数继续执行检查。修改已豁免函数时，应复查并移除豁免，或重新审核保留理由；完成对应重构后移除条目或注释。
- Lizard 原始 `-L` 输出还可能包含函数跨度超限项。本记录和本地复验按 CI 的二次过滤口径，仅计算 CCN > 19 或 NLOC > 100 的告警。

## 本地复验

- 使用 CI 的 Lizard 1.17.19 和 CCN/NLOC 二次过滤口径，告警由 101 项降为 0 项。
- 7 个加入函数注释的 Python 文件执行 AST 保持一致，8 个豁免方法之外的函数指标保持一致。
- 使用 Cpplint 2.0.2 复验整个迁入 C++ 目录，补上 Huawei 版权声明后告警为 0；ClangFormat 18.1.8 检查通过。
- 审计文档通过 Markdown 和拼写检查。以上为本地结果，新提交的 CI 仍需重新运行；开源扫描的确认事项继续由审核处理。

## 函数清单

文件路径相对 `mindspore/python/mindspore/`。NLOC 列为本次 CI 记录的原始值；未触发的指标用 `-` 表示。

| 文件 | 函数 | 类别 | CCN | NLOC | 豁免方式 | 对照依据 |
| --- | --- | --- | --- | --- | --- | --- |
| `msa_thirdparty/apex/optimizers/fused_adam.py` | `FusedAdam.step` | A | 32 | 147 | 文件/函数白名单 | [Apex](https://github.com/NVIDIA/apex/blob/4db540366dd9e3c1545825550685f630e3efbe01/apex/optimizers/fused_adam.py#L147) |
| `msa_thirdparty/apex/optimizers/fused_sgd.py` | `FusedSGD.step` | A | 36 | - | 文件/函数白名单 | [Apex](https://github.com/NVIDIA/apex/blob/4db540366dd9e3c1545825550685f630e3efbe01/apex/optimizers/fused_sgd.py#L154) |
| `msa_thirdparty/torch_npu/testing/testcase.py` | `TestCase._assertTensorsEqual._assertEqual` | A | 20 | - | 文件/函数白名单 | `torch_npu@06591136ba20` |
| `msa_thirdparty/torch_npu/testing/testcase.py` | `TestCase.assertRtolEqual._assertRtolEqual` | B | 20 | - | 文件/函数白名单 | `torch_npu@06591136ba20` |
| `msadapter/_tensor.py` | `diff` | D | 23 | - | 文件/函数白名单 | MSAdapter 迁移源码 |
| `msadapter/distributed/_composable/fsdp/_fsdp_param.py` | `FSDPParam._init_sharded_param` | A | 25 | 133 | 文件/函数白名单 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/fsdp/_fully_shard/_fsdp_param.py#L255) |
| `msadapter/distributed/_composable/fsdp/fully_shard.py` | `fully_shard` | B | - | 133 | 文件/函数白名单 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/fsdp/_fully_shard/_fully_shard.py#L51) |
| `msadapter/distributed/_shard/sharding_spec/chunk_sharding_spec_ops/embedding_bag.py` | `_validate_embedding_bag_param` | A | 29 | - | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/_shard/sharding_spec/chunk_sharding_spec_ops/embedding_bag.py#L153) |
| `msadapter/distributed/_state_dict_utils.py` | `_iterate_state_dict` | A | 28 | 112 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/_state_dict_utils.py#L85) |
| `msadapter/distributed/_tools/sac_estimator.py` | `SACEstimator.display_sac_tradeoff_stats` | A | 22 | - | 文件/函数白名单 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/_tools/sac_estimator.py#L779) |
| `msadapter/distributed/_tools/sac_ilp.py` | `sac_milp` | A | 28 | 125 | 文件/函数白名单 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/_tools/sac_ilp.py#L35) |
| `msadapter/distributed/algorithms/ddp_comm_hooks/powerSGD_hook.py` | `powerSGD_hook` | A | - | 183 | 文件/函数白名单 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/algorithms/ddp_comm_hooks/powerSGD_hook.py#L340) |
| `msadapter/distributed/algorithms/ddp_comm_hooks/powerSGD_hook.py` | `batched_powerSGD_hook` | A | - | 118 | 文件/函数白名单 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/algorithms/ddp_comm_hooks/powerSGD_hook.py#L653) |
| `msadapter/distributed/checkpoint/optimizer.py` | `load_sharded_optimizer_state_dict` | A | - | 125 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/checkpoint/optimizer.py#L214) |
| `msadapter/distributed/checkpoint/state_dict.py` | `_verify_options` | A | 21 | 101 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/checkpoint/state_dict.py#L264) |
| `msadapter/distributed/checkpoint/state_dict_loader.py` | `load` | A | - | 129 | 文件/函数白名单 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/checkpoint/state_dict_loader.py#L53) |
| `msadapter/distributed/distributed_c10d.py` | `init_process_group` | B | 24 | 203 | 文件/函数白名单 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/distributed_c10d.py#L1536) |
| `msadapter/distributed/distributed_c10d.py` | `split_group` | A | 22 | 150 | 文件/函数白名单 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/distributed_c10d.py#L4713) |
| `msadapter/distributed/elastic/multiprocessing/__init__.py` | `start_processes` | A | - | 131 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/elastic/multiprocessing/__init__.py#L100) |
| `msadapter/distributed/elastic/rendezvous/dynamic_rendezvous.py` | `_RendezvousJoinOp.__call__` | A | 24 | - | 函数内注释 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/elastic/rendezvous/dynamic_rendezvous.py#L872) |
| `msadapter/distributed/fsdp/_exec_order_utils.py` | `_ExecOrderData._check_order` | A | - | 115 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/fsdp/_exec_order_utils.py#L173) |
| `msadapter/distributed/fsdp/_flat_param.py` | `FlatParamHandle._init_flat_param_and_metadata` | A | 21 | 150 | 文件/函数白名单 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/fsdp/_flat_param.py#L625) |
| `msadapter/distributed/fsdp/_flat_param.py` | `FlatParamHandle._writeback_orig_params` | A | 29 | 118 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/fsdp/_flat_param.py#L2165) |
| `msadapter/distributed/fsdp/_optim_utils.py` | `_flatten_optim_state_dict` | A | 26 | 120 | 文件/函数白名单 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/fsdp/_optim_utils.py#L416) |
| `msadapter/distributed/fsdp/_optim_utils.py` | `_flatten_optim_state` | A | 26 | 123 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/fsdp/_optim_utils.py#L561) |
| `msadapter/distributed/fsdp/_optim_utils.py` | `_convert_all_state_info` | A | 20 | - | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/fsdp/_optim_utils.py#L1347) |
| `msadapter/distributed/fsdp/_optim_utils.py` | `_allgather_orig_param_states` | A | 26 | 118 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/fsdp/_optim_utils.py#L1502) |
| `msadapter/distributed/fsdp/_optim_utils.py` | `_optim_state_dict` | A | - | 139 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/fsdp/_optim_utils.py#L1869) |
| `msadapter/distributed/fsdp/_state_dict_utils.py` | `_common_unshard_post_state_dict_hook` | A | 22 | - | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/fsdp/_state_dict_utils.py#L180) |
| `msadapter/distributed/fsdp/fully_sharded_data_parallel.py` | `FullyShardedDataParallel.set_state_dict_type` | A | - | 111 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/fsdp/fully_sharded_data_parallel.py#L643) |
| `msadapter/distributed/fsdp/fully_sharded_data_parallel.py` | `FullyShardedDataParallel.clip_grad_norm_` | A | 25 | 129 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/fsdp/fully_sharded_data_parallel.py#L1077) |
| `msadapter/distributed/fsdp/fully_sharded_data_parallel.py` | `FullyShardedDataParallel.rekey_optim_state_dict` | A | 24 | 118 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/fsdp/fully_sharded_data_parallel.py#L1687) |
| `msadapter/distributed/optim/named_optimizer.py` | `_NamedOptimizer.load_state_dict` | A | 20 | - | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/optim/named_optimizer.py#L181) |
| `msadapter/distributed/pipelining/_IR.py` | `Pipe._from_traced` | A | 46 | 153 | 文件/函数白名单 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/pipelining/_IR.py#L667) |
| `msadapter/distributed/pipelining/schedules.py` | `PipelineScheduleMulti._step_microbatches` | B | 26 | 132 | 函数内注释 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/pipelining/schedules.py#L1202) |
| `msadapter/distributed/pipelining/schedules.py` | `_PipelineScheduleRuntime._step_microbatches` | B | 33 | 173 | 函数内注释 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/pipelining/schedules.py#L1459) |
| `msadapter/distributed/pipelining/schedules.py` | `_get_1f1b_rank_ops` | A | - | 107 | 文件/函数白名单 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/pipelining/schedules.py#L1752) |
| `msadapter/distributed/pipelining/schedules.py` | `_simulate_comms_compute` | A | 22 | - | 文件/函数白名单 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/pipelining/schedules.py#L2387) |
| `msadapter/distributed/rpc/api.py` | `remote` | A | - | 144 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/rpc/api.py#L546) |
| `msadapter/distributed/rpc/functions.py` | `async_execution` | A | - | 161 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/rpc/functions.py#L5) |
| `msadapter/distributed/run.py` | `get_args_parser` | A | - | 204 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/run.py#L418) |
| `msadapter/distributed/tensor/_api.py` | `distribute_tensor` | A | - | 110 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/tensor/_api.py#L623) |
| `msadapter/distributed/tensor/_api.py` | `distribute_module` | A | - | 101 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/tensor/_api.py#L764) |
| `msadapter/distributed/tensor/_dispatch.py` | `OpDispatcher.dispatch` | A | 26 | - | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/tensor/_dispatch.py#L152) |
| `msadapter/distributed/tensor/_ops/_common_rules.py` | `einop_rule` | A | 30 | 126 | 文件/函数白名单 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/tensor/_ops/_common_rules.py#L47) |
| `msadapter/distributed/tensor/_ops/_math_ops.py` | `nll_loss_forward_strategy` | A | - | 101 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/tensor/_ops/_math_ops.py#L551) |
| `msadapter/distributed/tensor/_ops/_math_ops.py` | `layer_norm_bwd_strategy` | A | - | 104 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/tensor/_ops/_math_ops.py#L879) |
| `msadapter/distributed/tensor/_redistribute.py` | `redistribute_local_tensor` | A | 23 | - | 文件/函数白名单 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/tensor/_redistribute.py#L156) |
| `msadapter/distributed/tensor/_sharding_prop.py` | `ShardingPropagator.propagate_op_sharding_non_cached` | A | 36 | 172 | 文件/函数白名单 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/tensor/_sharding_prop.py#L210) |
| `msadapter/distributed/tensor/_utils.py` | `compute_local_shape_and_global_offset` | A | - | 107 | 文件/函数白名单 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/tensor/_utils.py#L17) |
| `msadapter/distributed/tensor/debug/_comm_mode.py` | `CommDebugMode.generate_json_dump.add_json_information` | A | 32 | - | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/tensor/debug/_comm_mode.py#L271) |
| `msadapter/distributed/tensor/examples/comm_mode_features_example.py` | `CommDebugModeExample.example_MLP_operation_tracing` | A | - | 296 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/tensor/examples/comm_mode_features_example.py#L278) |
| `msadapter/distributed/tensor/experimental/_attention.py` | `_templated_ring_attention` | A | - | 139 | 文件/函数白名单 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/tensor/experimental/_attention.py#L358) |
| `msadapter/distributed/tensor/experimental/_attention.py` | `_templated_ring_attention_backward` | A | - | 141 | 文件/函数白名单 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/distributed/tensor/experimental/_attention.py#L606) |
| `msadapter/nested/__init__.py` | `as_nested_tensor` | D | 24 | - | 文件/函数白名单 | MSAdapter 迁移源码 |
| `msadapter/nested/_internal/nested_tensor.py` | `dense_tensor_to` | D | 21 | - | 文件/函数白名单 | MSAdapter 迁移源码 |
| `msadapter/nested/_internal/nested_tensor.py` | `NestedTensor.__init__` | D | 22 | - | 函数内注释 | MSAdapter 迁移源码 |
| `msadapter/nn/functional.py` | `multi_head_attention_forward` | B | 40 | 259 | 文件/函数白名单 | [PyTorch v2.3.1](https://github.com/pytorch/pytorch/blob/v2.3.1/torch/nn/functional.py#L5155) |
| `msadapter/nn/modules/activation.py` | `MultiheadAttention.forward` | B | - | 122 | 函数内注释 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/modules/activation.py#L1134) |
| `msadapter/nn/modules/module.py` | `Module._call_impl` | B | 46 | - | 文件/函数白名单 | [PyTorch v2.3.1](https://github.com/pytorch/pytorch/blob/v2.3.1/torch/nn/modules/module.py#L1534) |
| `msadapter/nn/modules/module.py` | `Module.__setattr__` | B | 22 | - | 文件/函数白名单 | [PyTorch v2.3.1](https://github.com/pytorch/pytorch/blob/v2.3.1/torch/nn/modules/module.py#L1711) |
| `msadapter/nn/modules/module.py` | `Module._load_from_state_dict` | B | 27 | - | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/modules/module.py#L2295) |
| `msadapter/nn/modules/rnn.py` | `_RNNBase.__init__` | D | 23 | - | 函数内注释 | MSAdapter 迁移源码 |
| `msadapter/nn/utils/parametrizations.py` | `orthogonal` | A | - | 116 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/utils/parametrizations.py#L191) |
| `msadapter/nn/utils/parametrizations.py` | `spectral_norm` | B | - | 101 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/utils/parametrizations.py#L527) |
| `msadapter/nn/utils/parametrize.py` | `register_parametrization` | A | - | 194 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/utils/parametrize.py#L417) |
| `msadapter/ops/array.py` | `_slice_helper` | D | 36 | 150 | 文件/函数白名单 | MSAdapter 迁移源码 |
| `msadapter/ops/other.py` | `sumproduct_pair` | C | 22 | - | 文件/函数白名单 | [ATen Linear.cpp](https://github.com/pytorch/pytorch/blob/v2.5.1/aten/src/ATen/native/Linear.cpp) |
| `msadapter/ops/other.py` | `einsum` | C | 54 | 180 | 文件/函数白名单 | [ATen Linear.cpp](https://github.com/pytorch/pytorch/blob/v2.5.1/aten/src/ATen/native/Linear.cpp) |
| `msadapter/optim/lr_scheduler.py` | `OneCycleLR.__init__` | A | 24 | 120 | 函数内注释 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/optim/lr_scheduler.py#L1955) |
| `msadapter/serialization.py` | `_legacy_load` | B | 21 | - | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/serialization.py#L1406) |
| `msadapter/utils/data/_utils/collate.py` | `default_convert` | A | 25 | - | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/utils/data/_utils/collate.py#L23) |
| `msadapter/utils/data/_utils/collate.py` | `collate` | A | 27 | 107 | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/utils/data/_utils/collate.py#L118) |
| `msadapter/utils/data/_utils/pin_memory.py` | `pin_memory` | A | 21 | - | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/utils/data/_utils/pin_memory.py#L62) |
| `msadapter/utils/data/dataloader.py` | `DataLoader.__init__` | B | 31 | 112 | 函数内注释 | [PyTorch v2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/utils/data/dataloader.py#L237) |
| `msadapter/utils/data/datapipes/_typing.py` | `_issubtype_with_constraints` | B | 20 | - | 文件/函数白名单 | [PyTorch v2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/utils/data/datapipes/_typing.py#L128) |
