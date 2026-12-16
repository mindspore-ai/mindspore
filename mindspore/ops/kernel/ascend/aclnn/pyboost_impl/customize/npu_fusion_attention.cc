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

#include <algorithm>
#include <cctype>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_fusion_attention.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/dynamic_mx_quant_utils.h"
#include "kernel/ascend/aclnn/pyboost_impl/auto_generate/dropout_gen_mask_ext.h"
#include "plugin/ascend/res_manager/stream_manager/ascend_stream_manager.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "plugin/ascend/res_manager/op_adapter/op_adapter_base.h"
#include "include/op_enum.h"
#include "ir/tensor_new.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
constexpr int64_t kNpuFusionAttentionPseType = 1;
constexpr int64_t kNpuFusionAttentionOutDtype = 0;

bool NpuFusionAttentionIsLessThan950() {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  const auto &version = ms_context->ascend_soc_version();
  return version.find("ascend950") == std::string::npos;
}

std::string NpuFusionAttentionToUpper(const std::string &value) {
  std::string upper = value;
  std::transform(upper.begin(), upper.end(), upper.begin(),
                 [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return upper;
}

// Computes the number of dropout elements exactly like the torch_npu `calculate_fa_v3_dropout_numels` and
// `dropout_gen_mask` helpers do. For TND the value has to be derived from the cumulative sequence lengths,
// for the other layouts it only depends on the shapes.
int64_t NpuFusionAttentionCalcNumels(const TensorPtr &query, const TensorPtr &key, int64_t head_num,
                                     const std::string &layout, const std::optional<ValueTuplePtr> &actual_seq_qlen,
                                     const std::optional<ValueTuplePtr> &actual_seq_kvlen) {
  const auto &query_shape = query->shape();
  const auto &key_shape = key->shape();
  if (layout == "TND") {
    auto actual_qlen = ConvertValueTupleToVector<int64_t>(actual_seq_qlen);
    auto actual_kvlen = ConvertValueTupleToVector<int64_t>(actual_seq_kvlen);
    if (actual_qlen.empty() || actual_qlen.size() != actual_kvlen.size()) {
      return 0;
    }
    int64_t accumulation = actual_qlen[kIndex0] * actual_kvlen[kIndex0];
    for (size_t i = kIndex1; i < actual_qlen.size(); ++i) {
      accumulation += (actual_qlen[i] - actual_qlen[i - kIndex1]) * (actual_kvlen[i] - actual_kvlen[i - kIndex1]);
    }
    return query_shape[kIndex1] * accumulation;
  }
  if (layout == "BSH") {
    return query_shape[kIndex0] * head_num * query_shape[kIndex1] * key_shape[kIndex1];
  }
  if (layout == "SBH") {
    return query_shape[kIndex1] * head_num * query_shape[kIndex0] * key_shape[kIndex0];
  }
  if (layout == "BNSD") {
    return query_shape[kIndex0] * query_shape[kIndex1] * query_shape[kIndex2] * key_shape[kIndex2];
  }
  // BSND.
  return query_shape[kIndex0] * query_shape[kIndex2] * query_shape[kIndex1] * key_shape[kIndex1];
}

// Mirrors the torch_npu `dropout_gen_mask` helper: for a keep probability inside (0, 1) the mask is generated from the
// current generator state, a keep probability of 1 means "no dropout" and therefore no mask at all.
std::optional<TensorPtr> NpuFusionAttentionGenDropoutMask(const TensorPtr &query, int64_t numels, double keep_prob,
                                                          const TensorPtr &seed, const TensorPtr &offset) {
  if (keep_prob > 0.0 && keep_prob < 1.0) {
    auto p = std::make_shared<FP32Imm>(static_cast<float>(1.0 - keep_prob));
    auto shape = std::make_shared<ValueTuple>(std::vector<ValuePtr>{MakeValue<int64_t>(numels)});
    auto dtype = std::make_shared<Int64Imm>(static_cast<int64_t>(query->Dtype()->type_id()));
    auto dropout_gen_mask_ext_op = CREATE_PYBOOST_OP(DropoutGenMaskExt, device::DeviceType::kAscend);
    return dropout_gen_mask_ext_op->Call(shape, p, seed, offset, dtype);
  }
  return std::nullopt;
}

// Dispatches the pre-950 kernels: the kernel selection follows the torch_npu capability dispatch over the V3/V4/V5
// kernels, driven by `sink`, the TND layout and the APIs available in the current CANN package.
void NpuFusionAttentionDispatchLessThan950(
  const tensor::TensorPtr &query, const tensor::TensorPtr &key, const tensor::TensorPtr &value,
  const std::optional<tensor::TensorPtr> &pse, const std::optional<TensorPtr> &mask,
  const std::optional<tensor::TensorPtr> &padding_mask, const std::optional<tensor::TensorPtr> &atten_mask,
  const std::optional<tensor::TensorPtr> &sink, const std::vector<int64_t> &prefix_array,
  const std::vector<int64_t> &actual_seq_qlen_array, const std::vector<int64_t> &actual_seq_kvlen_array,
  const std::vector<int64_t> &empty_start_idx, double scale_value, double keep_prob_value, int64_t pre_tokens_value,
  int64_t next_tokens_value, int64_t head_num_value, const std::string &layout, int64_t inner_precise_value,
  int64_t sparse_mode_value, const std::string &softmax_layout_value, const std::string &softmax_out_layout,
  const TensorPtr &softmax_max, const TensorPtr &softmax_sum, const TensorPtr &softmax_out,
  const TensorPtr &attention_out) {
  const bool is_tnd = layout == "TND";
  static const bool has_sink_tnd = dynamic_mx_quant_utils::IsAclnnApiAvailable("aclnnFlashAttentionVarLenScoreV5");
  static const bool has_sink = dynamic_mx_quant_utils::IsAclnnApiAvailable("aclnnFlashAttentionScoreV3");
  static const bool has_tnd_v4 = dynamic_mx_quant_utils::IsAclnnApiAvailable("aclnnFlashAttentionVarLenScoreV4");
  if (sink.has_value() && is_tnd) {
    if (!has_sink_tnd) {
      MS_LOG(EXCEPTION) << "aclnnFlashAttentionVarLenScoreV5 is required by 'sink' while 'input_layout' is 'TND', "
                           "but it is not available on the current CANN package.";
    }
    DISPATCH_ACLNN(aclnnFlashAttentionVarLenScoreV5, query, nullptr, key, nullptr, value, pse, mask, padding_mask,
                   atten_mask, sink, prefix_array, actual_seq_qlen_array, actual_seq_kvlen_array, empty_start_idx,
                   empty_start_idx, scale_value, keep_prob_value, pre_tokens_value, next_tokens_value, head_num_value,
                   layout, inner_precise_value, sparse_mode_value, kNpuFusionAttentionPseType, softmax_out_layout,
                   softmax_max, softmax_sum, softmax_out, attention_out);
  } else if (sink.has_value()) {
    if (!has_sink) {
      MS_LOG(EXCEPTION) << "aclnnFlashAttentionScoreV3 is required by 'sink', but it is not available on the current "
                           "CANN package.";
    }
    DISPATCH_ACLNN(aclnnFlashAttentionScoreV3, query, key, value, pse, mask, padding_mask, atten_mask, sink,
                   prefix_array, empty_start_idx, empty_start_idx, scale_value, keep_prob_value, pre_tokens_value,
                   next_tokens_value, head_num_value, layout, inner_precise_value, sparse_mode_value,
                   kNpuFusionAttentionPseType, softmax_max, softmax_sum, softmax_out, attention_out);
  } else if (is_tnd && softmax_layout_value == "TND" && has_tnd_v4) {
    DISPATCH_ACLNN(aclnnFlashAttentionVarLenScoreV4, query, key, value, pse, mask, padding_mask, atten_mask,
                   prefix_array, actual_seq_qlen_array, actual_seq_kvlen_array, scale_value, keep_prob_value,
                   pre_tokens_value, next_tokens_value, head_num_value, layout, inner_precise_value, sparse_mode_value,
                   softmax_out_layout, softmax_max, softmax_sum, softmax_out, attention_out);
  } else if (is_tnd) {
    if (softmax_layout_value == "TND") {
      MS_LOG(EXCEPTION) << "The param softmax_layout is not supported while aclnnFlashAttentionVarLenScoreV4 is not "
                           "available on the current CANN package.";
    }
    DISPATCH_ACLNN(aclnnFlashAttentionVarLenScore, query, key, value, pse, mask, padding_mask, atten_mask, prefix_array,
                   actual_seq_qlen_array, actual_seq_kvlen_array, scale_value, keep_prob_value, pre_tokens_value,
                   next_tokens_value, head_num_value, layout, inner_precise_value, sparse_mode_value, softmax_max,
                   softmax_sum, softmax_out, attention_out);
  } else {
    DISPATCH_ACLNN(aclnnFlashAttentionScore, query, key, value, pse, mask, padding_mask, atten_mask, prefix_array,
                   scale_value, keep_prob_value, pre_tokens_value, next_tokens_value, head_num_value, layout,
                   inner_precise_value, sparse_mode_value, softmax_max, softmax_sum, softmax_out, attention_out);
  }
}
}  // namespace

NpuFusionAttentionResult NpuFusionAttentionAscendCustomize(
  const tensor::TensorPtr &query, const tensor::TensorPtr &key, const tensor::TensorPtr &value,
  const Int64ImmPtr &head_num, const StringImmPtr &input_layout, const std::optional<tensor::TensorPtr> &pse,
  const std::optional<tensor::TensorPtr> &padding_mask, const std::optional<tensor::TensorPtr> &atten_mask,
  const FP32ImmPtr &scale, const FP32ImmPtr &keep_prob, const Int64ImmPtr &pre_tockens, const Int64ImmPtr &next_tokens,
  const Int64ImmPtr &inner_precise, const std::optional<ValueTuplePtr> &prefix,
  const std::optional<ValueTuplePtr> &actual_seq_qlen, const std::optional<ValueTuplePtr> &actual_seq_kvlen,
  const Int64ImmPtr &sparse_mode, const BoolImmPtr &gen_mask_parallel, const BoolImmPtr &sync,
  const std::optional<StringImmPtr> &softmax_layout, const std::optional<tensor::TensorPtr> &sink,
  const std::optional<tensor::TensorPtr> &dropout_mask, const Int64ImmPtr &seed, const Int64ImmPtr &offset) {
  auto infer_outputs = InferOutput<7>(prim::kPrimNpuFusionAttention, query, key, value, head_num, input_layout, pse,
                                      padding_mask, atten_mask, scale, keep_prob, pre_tockens, next_tokens,
                                      inner_precise, prefix, actual_seq_qlen, actual_seq_kvlen, sparse_mode,
                                      gen_mask_parallel, sync, softmax_layout, sink, dropout_mask, seed, offset);
  auto attention_out = std::get<kIndex0>(infer_outputs);
  auto softmax_max = std::get<kIndex1>(infer_outputs);
  auto softmax_sum = std::get<kIndex2>(infer_outputs);
  auto softmax_out = std::get<kIndex3>(infer_outputs);

  const auto head_num_value = GetValue<int64_t>(head_num);
  const auto keep_prob_value = static_cast<double>(GetValue<float>(keep_prob));
  const auto scale_value = static_cast<double>(GetValue<float>(scale));
  const auto pre_tokens_value = GetValue<int64_t>(pre_tockens);
  const auto next_tokens_value = GetValue<int64_t>(next_tokens);
  const auto inner_precise_value = GetValue<int64_t>(inner_precise);
  const auto sparse_mode_value = GetValue<int64_t>(sparse_mode);
  const auto seed_value = GetValue<int64_t>(seed);
  const auto offset_value = GetValue<int64_t>(offset);

  const auto layout = NpuFusionAttentionToUpper(GetValue<std::string>(input_layout));
  const bool is_tnd = layout == "TND";
  const int64_t numels =
    NpuFusionAttentionCalcNumels(query, key, head_num_value, layout, actual_seq_qlen, actual_seq_kvlen);

  const bool is_less_than_950 = NpuFusionAttentionIsLessThan950();
  std::optional<TensorPtr> mask = std::nullopt;
  if (dropout_mask.has_value()) {
    mask = dropout_mask.value();
  } else if (is_less_than_950 && keep_prob_value > 0.0 && keep_prob_value < 1.0) {
    // On the 910B/910_93 chips the dropout mask must be generated up front from the seed/offset pair. On the 950 chips
    // the same pair is handed to the V4 API which regenerates the mask internally, so no separate mask is needed.
    mask = NpuFusionAttentionGenDropoutMask(query, numels, keep_prob_value, tensor::from_scalar(seed_value),
                                            tensor::from_scalar(offset_value));
  }

  auto prefix_array = ConvertValueTupleToVector<int64_t>(prefix);
  auto actual_seq_qlen_array = ConvertValueTupleToVector<int64_t>(actual_seq_qlen);
  auto actual_seq_kvlen_array = ConvertValueTupleToVector<int64_t>(actual_seq_kvlen);
  // qStartIdx/kvStartIdx are unused, the torch_npu reference always passes an empty int array.
  const std::vector<int64_t> empty_start_idx = {};

  const auto softmax_layout_value = softmax_layout.has_value() && !GetValue<std::string>(softmax_layout.value()).empty()
                                      ? NpuFusionAttentionToUpper(GetValue<std::string>(softmax_layout.value()))
                                      : std::string("");
  // torch_npu rewrites "TND" to "same_as_input" whenever `softmax_layout` asks for the TND statistics layout.
  const auto softmax_out_layout = softmax_layout_value == "TND" ? std::string("same_as_input") : softmax_layout_value;

  std::vector<tensor::TensorPtr> device_outputs = {attention_out, softmax_max, softmax_sum, softmax_out};
  TensorToDevice(query, key, value, pse, mask, padding_mask, atten_mask, sink);
  TensorMalloc(device_outputs);

  MS_LOG(DEBUG) << "NpuFusionAttention start, layout: " << layout << ", is_tnd: " << is_tnd;
  if (is_less_than_950) {
    NpuFusionAttentionDispatchLessThan950(query, key, value, pse, mask, padding_mask, atten_mask, sink, prefix_array,
                                          actual_seq_qlen_array, actual_seq_kvlen_array, empty_start_idx, scale_value,
                                          keep_prob_value, pre_tokens_value, next_tokens_value, head_num_value, layout,
                                          inner_precise_value, sparse_mode_value, softmax_layout_value,
                                          softmax_out_layout, softmax_max, softmax_sum, softmax_out, attention_out);
  } else {
    // The 950 path keeps the torch_npu behaviour: queryRope/keyRope, the dequant scales and sink are not supported yet
    // and are therefore always passed as empty tensors.
    if (sink.has_value()) {
      MS_LOG(WARNING) << "For NpuFusionAttention, 'sink' is ignored on the current Ascend 950 chip.";
    }
    DISPATCH_ACLNN(aclnnFlashAttentionScoreV4, query, key, value, pse, mask, padding_mask, atten_mask, nullptr, nullptr,
                   nullptr, nullptr, nullptr, nullptr, prefix_array, actual_seq_qlen_array, actual_seq_kvlen_array,
                   empty_start_idx, empty_start_idx, scale_value, keep_prob_value, pre_tokens_value, next_tokens_value,
                   head_num_value, layout, inner_precise_value, sparse_mode_value, kNpuFusionAttentionOutDtype,
                   kNpuFusionAttentionPseType, softmax_out_layout, seed_value, offset_value, softmax_max, softmax_sum,
                   softmax_out, attention_out);
  }
  MS_LOG(DEBUG) << "NpuFusionAttention end";

  return std::make_tuple(attention_out, softmax_max, softmax_sum, softmax_out, tensor::from_scalar(seed_value),
                         tensor::from_scalar(offset_value), tensor::from_scalar(numels));
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
