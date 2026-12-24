/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_sparse_lightning_indexer_grad_kl_loss.h"
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "include/pynative/utils/pyboost/infer_output.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "ops_utils/op_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"

namespace mindspore::kernel::pyboost {
namespace {
template <typename... Args>
void LaunchSparseLightningIndexerGradKlLossV1(const device::DeviceContext *device_context, uint32_t stream_id,
                                              const Args &...args) {
  static const std::string aclnn_name = "aclnnSparseLightningIndexerGradKLLoss";
  static const auto simulation = common::IsCompileSimulation();
  if (simulation) {
    return;
  }

  device_context->device_res_manager_->UseStreamResInCurrentThread(stream_id);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyBoostLaunchAclnn,
                                     aclnn_name, false);
  auto stream_ptr = device_context->device_res_manager_->GetStream(stream_id);
  // Do not keep a MindSpore-side executor cache and do not refresh tensor addresses while
  // reusing an executor. Address refresh (aclSetTensorAddr) indexes the executor's internal
  // tensor slots sequentially, which depends on the CANN tensor layout and breaks when a newer
  // CANN inserts an input (e.g. the optional `sinks`) that MindSpore does not expose.
  auto executor_info = GEN_EXECUTOR(aclnn_name, args...);
  auto workspace_size = std::get<0>(executor_info);
  auto executor = std::get<1>(executor_info);
  auto release_function = std::get<3>(executor_info);
  std::function<void()> update_function = nullptr;
  if (workspace_size == 0) {
    DISPATCH_LAUNCH_KERNEL_NO_WS(device_context, aclnn_name, executor, stream_ptr, release_function, update_function);
  } else {
    auto workspace = std::make_shared<MemBlock>(device_context, workspace_size, stream_id);
    DISPATCH_LAUNCH_KERNEL(device_context, aclnn_name, workspace->ptr_, workspace_size, executor, stream_ptr,
                           release_function, update_function);
  }
  if (runtime::RuntimeConf::GetInstance()->launch_blocking()) {
    if (!device::ascend::AscendStreamMng::GetInstance().SyncAllStreams()) {
      MS_LOG(EXCEPTION) << "SyncStream failed for op " << aclnn_name;
    }
  } else {
    runtime::DeviceAddressUtils::ProcessCrossStreamAddress(aclnn_name, device_context, stream_id, args...);
  }
}
}  // namespace

std::tuple<tensor::TensorPtr, tensor::TensorPtr, tensor::TensorPtr, tensor::TensorPtr>
NpuSparseLightningIndexerGradKlLossAscendCustomize(
  const tensor::TensorPtr &query, const tensor::TensorPtr &key, const tensor::TensorPtr &query_index,
  const tensor::TensorPtr &key_index, const tensor::TensorPtr &weights, const tensor::TensorPtr &sparse_indices,
  const tensor::TensorPtr &softmax_max, const tensor::TensorPtr &softmax_sum, const FP32ImmPtr &scale_value,
  const std::optional<tensor::TensorPtr> &query_rope, const std::optional<tensor::TensorPtr> &key_rope,
  const std::optional<ValueTuplePtr> &actual_seq_qlen, const std::optional<ValueTuplePtr> &actual_seq_klen,
  const std::optional<StringImmPtr> &layout, const std::optional<Int64ImmPtr> &sparse_mode,
  const std::optional<Int64ImmPtr> &pre_tokens, const std::optional<Int64ImmPtr> &next_tokens,
  const std::optional<tensor::TensorPtr> &sinks) {
  auto outputs = InferOutput<4>(prim::kPrimNpuSparseLightningIndexerGradKlLoss, query, key, query_index, key_index,
                                weights, sparse_indices, softmax_max, softmax_sum, scale_value, query_rope, key_rope,
                                actual_seq_qlen, actual_seq_klen, layout, sparse_mode, pre_tokens, next_tokens, sinks);
  std::vector<int64_t> query_lengths;
  std::vector<int64_t> key_lengths;
  if (actual_seq_qlen.has_value()) {
    query_lengths = ConvertValueTupleToVector<int64_t>(actual_seq_qlen.value());
  }
  if (actual_seq_klen.has_value()) {
    key_lengths = ConvertValueTupleToVector<int64_t>(actual_seq_klen.value());
  }
  const auto layout_value = layout.has_value() ? GetValue<std::string>(layout.value()) : "BSND";
  const auto sparse_mode_value = sparse_mode.has_value() ? GetValue<int64_t>(sparse_mode.value()) : 3;
  const auto pre_tokens_value =
    pre_tokens.has_value() ? GetValue<int64_t>(pre_tokens.value()) : std::numeric_limits<int64_t>::max();
  const auto next_tokens_value =
    next_tokens.has_value() ? GetValue<int64_t>(next_tokens.value()) : std::numeric_limits<int64_t>::max();
  const double scale = ops::GetDoubleValueFromScalar(scale_value);
  constexpr bool deterministic = true;
  // Sequence arrays are value-dependent inputs and occupy executor input slots.
  const auto query_lengths_input = std::make_pair(query_lengths, true);
  const auto key_lengths_input = std::make_pair(key_lengths, true);
  TensorToDevice(query, key, query_index, key_index, weights, sparse_indices, softmax_max, softmax_sum, query_rope,
                 key_rope, sinks);
  TensorMalloc(outputs);
  const auto &[d_query_index, d_key_index, d_weights, loss] = outputs;
  if (sinks.has_value()) {
    DISPATCH_ACLNN(aclnnSparseLightningIndexerGradKLLossV2, query, key, query_index, key_index, weights, sparse_indices,
                   softmax_max, softmax_sum, query_rope, key_rope, query_lengths_input, key_lengths_input, sinks, scale,
                   layout_value, sparse_mode_value, pre_tokens_value, next_tokens_value, deterministic, d_query_index,
                   d_key_index, d_weights, loss);
  } else {
    auto device_context = CurrentDeviceContext::get();
    auto stream_id = CurrentStream::id();
    PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([=]() {
      LaunchSparseLightningIndexerGradKlLossV1(device_context, stream_id, query, key, query_index, key_index, weights,
                                               sparse_indices, softmax_max, softmax_sum, query_rope, key_rope,
                                               query_lengths_input, key_lengths_input, scale, layout_value,
                                               sparse_mode_value, pre_tokens_value, next_tokens_value, deterministic,
                                               d_query_index, d_key_index, d_weights, loss);
    }));
  }
  return outputs;
}
}  // namespace mindspore::kernel::pyboost
