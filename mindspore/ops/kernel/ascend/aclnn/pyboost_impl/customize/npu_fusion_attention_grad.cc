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

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_fusion_attention_grad.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/dynamic_mx_quant_utils.h"
#include "kernel/ascend/aclnn/pyboost_impl/auto_generate/dropout_gen_mask_ext.h"
#include "plugin/ascend/res_manager/stream_manager/ascend_stream_manager.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "plugin/ascend/res_manager/op_adapter/op_adapter_base.h"
#include "include/op_enum.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
constexpr int64_t kNpuFusionAttentionGradPseType = 1;
constexpr int64_t kNpuFusionAttentionGradOutDtype = 0;

bool NpuFusionAttentionGradIsLessThan950() {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  const auto &version = ms_context->ascend_soc_version();
  return version.find("ascend950") == std::string::npos;
}

std::string NpuFusionAttentionGradToUpper(const std::string &value) {
  std::string upper = value;
  std::transform(upper.begin(), upper.end(), upper.begin(),
                 [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return upper;
}

// The forward returns `seed`, `offset` and `numels` as 0-D int64 tensors living on the host, so their values have to be
// read back as plain integers to drive the ACLNN APIs (which take them as `int64_t`).
int64_t NpuFusionAttentionGradGetInt64Scalar(const std::optional<TensorPtr> &value, const char *name) {
  if (!value.has_value()) {
    MS_LOG(EXCEPTION) << "For NpuFusionAttentionGrad, '" << name << "' must have value.";
  }
  auto cpu_tensor = value.value()->cpu();
  MS_EXCEPTION_IF_NULL(cpu_tensor);
  return *static_cast<const int64_t *>(cpu_tensor->data_c());
}

// Mirrors the torch_npu backward path: on the 910B/910_93 chips the dropout mask must be regenerated from the
// seed/offset/numels triple returned by the forward. On the 950 chips the V4 API regenerates it from the same
// seed/offset pair, so no mask is needed here.
std::optional<TensorPtr> NpuFusionAttentionGradGenDropoutMask(const TensorPtr &query,
                                                              const std::optional<TensorPtr> &seed,
                                                              const std::optional<TensorPtr> &offset,
                                                              const std::optional<TensorPtr> &numels,
                                                              double keep_prob) {
  if (!(keep_prob > 0.0 && keep_prob < 1.0)) {
    return std::nullopt;
  }
  const int64_t numels_value = NpuFusionAttentionGradGetInt64Scalar(numels, "numels");
  auto p = std::make_shared<FP32Imm>(static_cast<float>(1.0 - keep_prob));
  auto shape = std::make_shared<ValueTuple>(std::vector<ValuePtr>{MakeValue<int64_t>(numels_value)});
  auto dtype = std::make_shared<Int64Imm>(static_cast<int64_t>(query->Dtype()->type_id()));
  auto dropout_gen_mask_ext_op = CREATE_PYBOOST_OP(DropoutGenMaskExt, device::DeviceType::kAscend);
  return dropout_gen_mask_ext_op->Call(shape, p, seed.value(), offset.value(), dtype);
}

// Dispatches the pre-950 grad kernels: the kernel selection follows the torch_npu capability dispatch over the
// V3/V4/V5 grad kernels, driven by `sink`, the TND layout and the APIs available in the current CANN package.
void NpuFusionAttentionGradDispatchLessThan950(
  const tensor::TensorPtr &query, const tensor::TensorPtr &key, const tensor::TensorPtr &value,
  const tensor::TensorPtr &dy, const std::optional<tensor::TensorPtr> &pse, const std::optional<TensorPtr> &mask,
  const std::optional<tensor::TensorPtr> &padding_mask, const std::optional<tensor::TensorPtr> &atten_mask,
  const std::optional<tensor::TensorPtr> &softmax_max, const std::optional<tensor::TensorPtr> &softmax_sum,
  const std::optional<tensor::TensorPtr> &softmax_in, const std::optional<tensor::TensorPtr> &attention_in,
  const std::optional<tensor::TensorPtr> &sink, const std::vector<int64_t> &prefix_array,
  const std::vector<int64_t> &actual_seq_qlen_array, const std::vector<int64_t> &actual_seq_kvlen_array,
  const std::vector<int64_t> &empty_start_idx, double scale_value, double keep_prob_value, int64_t pre_tokens_value,
  int64_t next_tokens_value, int64_t head_num_value, const std::string &layout, int64_t inner_precise_value,
  int64_t sparse_mode_value, const std::string &softmax_layout_value, const std::string &softmax_in_layout,
  const TensorPtr &dquery, const TensorPtr &dkey, const TensorPtr &dvalue, const TensorPtr &dpse,
  const TensorPtr &dsink) {
  const bool is_tnd = layout == "TND";
  static const bool has_sink_tnd =
    dynamic_mx_quant_utils::IsAclnnApiAvailable("aclnnFlashAttentionUnpaddingScoreGradV5");
  static const bool has_sink = dynamic_mx_quant_utils::IsAclnnApiAvailable("aclnnFlashAttentionScoreGradV3");
  static const bool has_tnd_v4 = dynamic_mx_quant_utils::IsAclnnApiAvailable("aclnnFlashAttentionUnpaddingScoreGradV4");
  if (sink.has_value() && is_tnd) {
    if (!has_sink_tnd) {
      MS_LOG(EXCEPTION)
        << "aclnnFlashAttentionUnpaddingScoreGradV5 is required by 'sink' while 'input_layout' is 'TND', "
           "but it is not available on the current CANN package.";
    }
    DISPATCH_ACLNN(aclnnFlashAttentionUnpaddingScoreGradV5, query, nullptr, key, nullptr, value, dy, pse, mask,
                   padding_mask, atten_mask, softmax_max, softmax_sum, softmax_in, attention_in, sink, prefix_array,
                   actual_seq_qlen_array, actual_seq_kvlen_array, empty_start_idx, empty_start_idx, scale_value,
                   keep_prob_value, pre_tokens_value, next_tokens_value, head_num_value, layout, inner_precise_value,
                   sparse_mode_value, kNpuFusionAttentionGradPseType, softmax_in_layout, dquery, nullptr, dkey, nullptr,
                   dvalue, dpse, dsink);
  } else if (sink.has_value()) {
    if (!has_sink) {
      MS_LOG(EXCEPTION) << "aclnnFlashAttentionScoreGradV3 is required by 'sink', but it is not available on the "
                           "current CANN package.";
    }
    DISPATCH_ACLNN(aclnnFlashAttentionScoreGradV3, query, key, value, dy, pse, mask, padding_mask, atten_mask,
                   softmax_max, softmax_sum, softmax_in, attention_in, sink, prefix_array, empty_start_idx,
                   empty_start_idx, scale_value, keep_prob_value, pre_tokens_value, next_tokens_value, head_num_value,
                   layout, inner_precise_value, sparse_mode_value, kNpuFusionAttentionGradPseType, dquery, dkey, dvalue,
                   dpse, dsink);
  } else if (is_tnd && softmax_layout_value == "TND" && has_tnd_v4) {
    DISPATCH_ACLNN(aclnnFlashAttentionUnpaddingScoreGradV4, query, key, value, dy, pse, mask, padding_mask, atten_mask,
                   softmax_max, softmax_sum, softmax_in, attention_in, prefix_array, actual_seq_qlen_array,
                   actual_seq_kvlen_array, scale_value, keep_prob_value, pre_tokens_value, next_tokens_value,
                   head_num_value, layout, inner_precise_value, sparse_mode_value, dquery, dkey, dvalue, dpse,
                   softmax_in_layout);
  } else if (is_tnd) {
    if (softmax_layout_value == "TND") {
      MS_LOG(EXCEPTION) << "The param softmax_layout is not supported while aclnnFlashAttentionUnpaddingScoreGradV4 "
                           "is not available on the current CANN package.";
    }
    DISPATCH_ACLNN(aclnnFlashAttentionUnpaddingScoreGrad, query, key, value, dy, pse, mask, padding_mask, atten_mask,
                   softmax_max, softmax_sum, softmax_in, attention_in, prefix_array, actual_seq_qlen_array,
                   actual_seq_kvlen_array, scale_value, keep_prob_value, pre_tokens_value, next_tokens_value,
                   head_num_value, layout, inner_precise_value, sparse_mode_value, dquery, dkey, dvalue, dpse);
  } else {
    DISPATCH_ACLNN(aclnnFlashAttentionScoreGrad, query, key, value, dy, pse, mask, padding_mask, atten_mask,
                   softmax_max, softmax_sum, softmax_in, attention_in, prefix_array, scale_value, keep_prob_value,
                   pre_tokens_value, next_tokens_value, head_num_value, layout, inner_precise_value, sparse_mode_value,
                   dquery, dkey, dvalue, dpse);
  }
}
}  // namespace

NpuFusionAttentionGradResult NpuFusionAttentionGradAscendCustomize(
  const tensor::TensorPtr &query, const tensor::TensorPtr &key, const tensor::TensorPtr &value,
  const tensor::TensorPtr &dy, const Int64ImmPtr &head_num, const StringImmPtr &input_layout,
  const std::optional<tensor::TensorPtr> &pse, const std::optional<tensor::TensorPtr> &padding_mask,
  const std::optional<tensor::TensorPtr> &atten_mask, const std::optional<tensor::TensorPtr> &softmax_max,
  const std::optional<tensor::TensorPtr> &softmax_sum, const std::optional<tensor::TensorPtr> &softmax_in,
  const std::optional<tensor::TensorPtr> &attention_in, const FP32ImmPtr &scale, const FP32ImmPtr &keep_prob,
  const Int64ImmPtr &pre_tockens, const Int64ImmPtr &next_tokens, const Int64ImmPtr &inner_precise,
  const std::optional<tensor::TensorPtr> &seed, const std::optional<tensor::TensorPtr> &offset,
  const std::optional<tensor::TensorPtr> &numels, const std::optional<ValueTuplePtr> &prefix,
  const std::optional<ValueTuplePtr> &actual_seq_qlen, const std::optional<ValueTuplePtr> &actual_seq_kvlen,
  const Int64ImmPtr &sparse_mode, const BoolImmPtr &gen_mask_parallel, const BoolImmPtr &sync,
  const std::optional<StringImmPtr> &softmax_layout, const std::optional<tensor::TensorPtr> &sink) {
  auto outputs =
    InferOutput<5>(prim::kPrimNpuFusionAttentionGrad, query, key, value, dy, head_num, input_layout, pse, padding_mask,
                   atten_mask, softmax_max, softmax_sum, softmax_in, attention_in, scale, keep_prob, pre_tockens,
                   next_tokens, inner_precise, seed, offset, numels, prefix, actual_seq_qlen, actual_seq_kvlen,
                   sparse_mode, gen_mask_parallel, sync, softmax_layout, sink);
  auto dquery = std::get<kIndex0>(outputs);
  auto dkey = std::get<kIndex1>(outputs);
  auto dvalue = std::get<kIndex2>(outputs);
  auto dpse = std::get<kIndex3>(outputs);
  auto dsink = std::get<kIndex4>(outputs);

  const auto head_num_value = GetValue<int64_t>(head_num);
  const auto scale_value = static_cast<double>(GetValue<float>(scale));
  const auto keep_prob_value = static_cast<double>(GetValue<float>(keep_prob));
  const auto pre_tokens_value = GetValue<int64_t>(pre_tockens);
  const auto next_tokens_value = GetValue<int64_t>(next_tokens);
  const auto inner_precise_value = GetValue<int64_t>(inner_precise);
  const auto sparse_mode_value = GetValue<int64_t>(sparse_mode);

  const auto layout = NpuFusionAttentionGradToUpper(GetValue<std::string>(input_layout));
  const bool is_tnd = layout == "TND";
  const auto softmax_layout_value = softmax_layout.has_value() && !GetValue<std::string>(softmax_layout.value()).empty()
                                      ? NpuFusionAttentionGradToUpper(GetValue<std::string>(softmax_layout.value()))
                                      : std::string("");
  const auto softmax_in_layout = softmax_layout_value == "TND" ? std::string("same_as_input") : softmax_layout_value;

  const bool is_less_than_950 = NpuFusionAttentionGradIsLessThan950();
  std::optional<TensorPtr> mask = std::nullopt;
  if (is_less_than_950 && keep_prob_value > 0.0 && keep_prob_value < 1.0) {
    mask = NpuFusionAttentionGradGenDropoutMask(query, seed, offset, numels, keep_prob_value);
  }

  auto prefix_array = ConvertValueTupleToVector<int64_t>(prefix);
  auto actual_seq_qlen_array = ConvertValueTupleToVector<int64_t>(actual_seq_qlen);
  auto actual_seq_kvlen_array = ConvertValueTupleToVector<int64_t>(actual_seq_kvlen);
  // qStartIdx/kvStartIdx are unused, the torch_npu reference always passes an empty int array.
  const std::vector<int64_t> empty_start_idx = {};

  std::vector<tensor::TensorPtr> device_outputs = {dquery, dkey, dvalue, dpse, dsink};
  TensorToDevice(query, key, value, dy, pse, mask, padding_mask, atten_mask, softmax_max, softmax_sum, softmax_in,
                 attention_in, sink);
  TensorMalloc(device_outputs);

  MS_LOG(DEBUG) << "NpuFusionAttentionGrad start, layout: " << layout << ", is_tnd: " << is_tnd;
  if (is_less_than_950) {
    NpuFusionAttentionGradDispatchLessThan950(
      query, key, value, dy, pse, mask, padding_mask, atten_mask, softmax_max, softmax_sum, softmax_in, attention_in,
      sink, prefix_array, actual_seq_qlen_array, actual_seq_kvlen_array, empty_start_idx, scale_value, keep_prob_value,
      pre_tokens_value, next_tokens_value, head_num_value, layout, inner_precise_value, sparse_mode_value,
      softmax_layout_value, softmax_in_layout, dquery, dkey, dvalue, dpse, dsink);
  } else {
    // The 950 path keeps the torch_npu behaviour: the rope, dequant-scale and dy-scale operands are not supported yet
    // and are therefore always passed as empty tensors.
    // The 950 kernel takes no sink operand (torch_npu ignores `sink` there as well), so the eight
    // rope/dequant/sink input slots stay empty and both rope gradients are unset.
    const auto seed_value = NpuFusionAttentionGradGetInt64Scalar(seed, "seed");
    const auto offset_value = NpuFusionAttentionGradGetInt64Scalar(offset, "offset");
    DISPATCH_ACLNN(aclnnFlashAttentionScoreGradV4, query, key, value, dy, pse, mask, padding_mask, atten_mask,
                   softmax_max, softmax_sum, softmax_in, attention_in, nullptr, nullptr, nullptr, nullptr, nullptr,
                   nullptr, nullptr, nullptr, prefix_array, actual_seq_qlen_array, actual_seq_kvlen_array,
                   empty_start_idx, empty_start_idx, scale_value, keep_prob_value, pre_tokens_value, next_tokens_value,
                   head_num_value, layout, softmax_in_layout, inner_precise_value, sparse_mode_value,
                   kNpuFusionAttentionGradPseType, seed_value, offset_value, kNpuFusionAttentionGradOutDtype, dquery,
                   dkey, dvalue, nullptr, nullptr, dpse, dsink);
  }
  MS_LOG(DEBUG) << "NpuFusionAttentionGrad end";

  return std::make_tuple(dquery, dkey, dvalue, dpse, dsink);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
