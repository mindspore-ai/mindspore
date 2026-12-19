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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_NPU_FUSION_ATTENTION_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_NPU_FUSION_ATTENTION_H_

#include <memory>
#include <optional>
#include <tuple>
#include "ir/tensor.h"
#include "ir/value.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
using NpuFusionAttentionResult = std::tuple<tensor::TensorPtr, tensor::TensorPtr, tensor::TensorPtr, tensor::TensorPtr,
                                            tensor::TensorPtr, tensor::TensorPtr, tensor::TensorPtr>;
NpuFusionAttentionResult NpuFusionAttentionAscendCustomize(
  const tensor::TensorPtr &query, const tensor::TensorPtr &key, const tensor::TensorPtr &value,
  const Int64ImmPtr &head_num, const StringImmPtr &input_layout, const std::optional<tensor::TensorPtr> &pse,
  const std::optional<tensor::TensorPtr> &padding_mask, const std::optional<tensor::TensorPtr> &atten_mask,
  const FP32ImmPtr &scale, const FP32ImmPtr &keep_prob, const Int64ImmPtr &pre_tockens, const Int64ImmPtr &next_tokens,
  const Int64ImmPtr &inner_precise, const std::optional<ValueTuplePtr> &prefix,
  const std::optional<ValueTuplePtr> &actual_seq_qlen, const std::optional<ValueTuplePtr> &actual_seq_kvlen,
  const Int64ImmPtr &sparse_mode, const BoolImmPtr &gen_mask_parallel, const BoolImmPtr &sync,
  const std::optional<StringImmPtr> &softmax_layout, const std::optional<tensor::TensorPtr> &sink,
  const std::optional<tensor::TensorPtr> &dropout_mask, const Int64ImmPtr &seed, const Int64ImmPtr &offset);
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_NPU_FUSION_ATTENTION_H_
