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

#ifndef MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_NPU_SPARSE_LIGHTNING_INDEXER_GRAD_KL_LOSS_H_
#define MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_NPU_SPARSE_LIGHTNING_INDEXER_GRAD_KL_LOSS_H_
#include <optional>
#include <tuple>
#include "ir/tensor.h"
#include "ir/value.h"

namespace mindspore::kernel::pyboost {
std::tuple<tensor::TensorPtr, tensor::TensorPtr, tensor::TensorPtr, tensor::TensorPtr>
NpuSparseLightningIndexerGradKlLossAscendCustomize(
  const tensor::TensorPtr &query, const tensor::TensorPtr &key, const tensor::TensorPtr &query_index,
  const tensor::TensorPtr &key_index, const tensor::TensorPtr &weights, const tensor::TensorPtr &sparse_indices,
  const tensor::TensorPtr &softmax_max, const tensor::TensorPtr &softmax_sum, const FP32ImmPtr &scale_value,
  const std::optional<tensor::TensorPtr> &query_rope, const std::optional<tensor::TensorPtr> &key_rope,
  const std::optional<ValueTuplePtr> &actual_seq_qlen, const std::optional<ValueTuplePtr> &actual_seq_klen,
  const std::optional<StringImmPtr> &layout, const std::optional<Int64ImmPtr> &sparse_mode,
  const std::optional<Int64ImmPtr> &pre_tokens, const std::optional<Int64ImmPtr> &next_tokens,
  const std::optional<tensor::TensorPtr> &sinks);
}  // namespace mindspore::kernel::pyboost
#endif  // MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_NPU_SPARSE_LIGHTNING_INDEXER_GRAD_KL_LOSS_H_
