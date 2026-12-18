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

#include "infer/ops_func_impl/npu_fusion_attention_grad.h"

#include <algorithm>
#include <cctype>
#include <set>
#include <string>

#include "abstract/dshape.h"
#include "include/op_enum.h"
#include "infer/ops_func_impl/npu_fusion_attention.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "ops_utils/op_constants.h"

namespace mindspore {
namespace ops {
namespace {
// Input indices of `NpuFusionAttentionGrad`, mirroring the yaml argument order.
constexpr size_t kNpuFusionAttentionGradQueryIndex = 0;
constexpr size_t kNpuFusionAttentionGradKeyIndex = 1;
constexpr size_t kNpuFusionAttentionGradValueIndex = 2;
constexpr size_t kNpuFusionAttentionGradDyIndex = 3;
constexpr size_t kNpuFusionAttentionGradHeadNumIndex = 4;
constexpr size_t kNpuFusionAttentionGradInputLayoutIndex = 5;
constexpr size_t kNpuFusionAttentionGradPseIndex = 6;
constexpr size_t kNpuFusionAttentionGradAttenMaskIndex = 8;
constexpr size_t kNpuFusionAttentionGradKeepProbIndex = 14;
constexpr size_t kNpuFusionAttentionGradActualSeqQLenIndex = 22;
constexpr size_t kNpuFusionAttentionGradActualSeqKvLenIndex = 23;
constexpr size_t kNpuFusionAttentionGradSparseModeIndex = 24;
constexpr size_t kNpuFusionAttentionGradSinkIndex = 28;

// Output indices of `NpuFusionAttentionGrad`.
constexpr size_t kNpuFusionAttentionGradOutputsNum = 5;
constexpr size_t kNpuFusionAttentionGradOutputDqIndex = 0;
constexpr size_t kNpuFusionAttentionGradOutputDkIndex = 1;
constexpr size_t kNpuFusionAttentionGradOutputDvIndex = 2;
constexpr size_t kNpuFusionAttentionGradOutputDpseIndex = 3;
constexpr size_t kNpuFusionAttentionGradOutputDsinkIndex = 4;

constexpr size_t kNpuFusionAttentionGradRank3 = 3;
constexpr size_t kNpuFusionAttentionGradRank4 = 4;

std::string NpuFusionAttentionGradToUpper(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return value;
}

void NpuFusionAttentionGradCheckRank(const std::string &op_name, const std::string &arg_name,
                                     const InferInfoPtr &input) {
  if (input->IsDynamicRank()) {
    return;
  }
  const auto rank = input->GetShape().size();
  MS_CHECK_VALUE(
    rank == kNpuFusionAttentionGradRank3 || rank == kNpuFusionAttentionGradRank4,
    "For " + op_name + ", the rank of '" + arg_name + "' must be 3 or 4, but got " + std::to_string(rank) + ".");
}

// Checks `head_num` when its value is ready, and requests a retry while it is still dynamic.
void NpuFusionAttentionGradCheckHeadNum(const std::string &op_name, const InferInfoPtr &head_num, bool *need_retry) {
  const auto head_num_opt = head_num->GetScalarValue<int64_t>();
  if (head_num_opt.has_value()) {
    MS_CHECK_VALUE(head_num_opt.value() > 0, "For " + op_name +
                                               ", the value of 'head_num' must be greater than 0, but got " +
                                               std::to_string(head_num_opt.value()) + ".");
  } else {
    *need_retry = true;
  }
}

// Checks `keep_prob` when its value is ready, and requests a retry while it is still dynamic.
void NpuFusionAttentionGradCheckKeepProb(const std::string &op_name, const InferInfoPtr &keep_prob, bool *need_retry) {
  const auto keep_prob_opt = keep_prob->GetScalarValue<float>();
  if (keep_prob_opt.has_value()) {
    MS_CHECK_VALUE(keep_prob_opt.value() > 0 && keep_prob_opt.value() <= 1,
                   "For " + op_name + ", the value of 'keep_prob' must be in range of (0, 1], but got " +
                     std::to_string(keep_prob_opt.value()) + ".");
  } else {
    *need_retry = true;
  }
}

// Parses and validates `input_layout`, returning the layout mode while it is still dynamic requests a retry.
std::optional<FASInputLayoutMode> NpuFusionAttentionGradParseLayout(const std::string &op_name,
                                                                    const InferInfoPtr &input_layout,
                                                                    bool *need_retry) {
  const auto input_layout_opt = input_layout->GetScalarValue<std::string>();
  std::optional<FASInputLayoutMode> layout;
  if (!input_layout_opt.has_value()) {
    *need_retry = true;
    return layout;
  }
  const std::string upper_layout = NpuFusionAttentionGradToUpper(input_layout_opt.value());
  MS_CHECK_VALUE(upper_layout == "BSH" || upper_layout == "SBH" || upper_layout == "BNSD" || upper_layout == "BSND" ||
                   upper_layout == "TND",
                 "For " + op_name + ", the value of 'input_layout' must be BSH/SBH/BNSD/BSND/TND, but got '" +
                   input_layout_opt.value() + "'.");
  if (upper_layout == "TND") {
    layout = FASInputLayoutMode::TND;
  } else if (upper_layout == "BSH") {
    layout = FASInputLayoutMode::BSH;
  } else if (upper_layout == "SBH") {
    layout = FASInputLayoutMode::SBH;
  } else if (upper_layout == "BNSD") {
    layout = FASInputLayoutMode::BNSD;
  } else {
    layout = FASInputLayoutMode::BSND;
  }
  return layout;
}

// Validates `sparse_mode` and the TND sequence-length inputs for the given layout.
void NpuFusionAttentionGradCheckSparseMode(const std::string &op_name, const InferInfoPtr &sparse_mode,
                                           const std::optional<FASInputLayoutMode> &layout,
                                           const InferInfoPtr &actual_seq_qlen, const InferInfoPtr &actual_seq_kvlen,
                                           bool *need_retry) {
  const auto sparse_mode_opt = sparse_mode->GetScalarValue<int64_t>();
  if (sparse_mode_opt.has_value() && layout.has_value()) {
    const int64_t sparse_mode_value = sparse_mode_opt.value();
    if (layout.value() == FASInputLayoutMode::TND) {
      MS_CHECK_VALUE((sparse_mode_value >= NpuFusionAttentionSparseMode::NPU_FUSION_ATTENTION_NO_MASK &&
                      sparse_mode_value < NpuFusionAttentionSparseMode::NPU_FUSION_ATTENTION_PREFIX) ||
                       (sparse_mode_value > NpuFusionAttentionSparseMode::NPU_FUSION_ATTENTION_PREFIX &&
                        sparse_mode_value <= NpuFusionAttentionSparseMode::NPU_FUSION_ATTENTION_BAND_LEFT_UP_CAUSAL),
                     "For " + op_name + ", the value of 'sparse_mode' must be in range of [0, 5) or (5, 8], but got " +
                       std::to_string(sparse_mode_value) + ".");
      MS_CHECK_VALUE(!actual_seq_qlen->IsNone() && !actual_seq_kvlen->IsNone(),
                     "For " + op_name +
                       ", 'actual_seq_qlen' and 'actual_seq_kvlen' can not be None while "
                       "'input_layout' is 'TND'.");
      if (actual_seq_qlen->IsSequence() && actual_seq_kvlen->IsSequence() && !actual_seq_qlen->IsDynamicSequence() &&
          !actual_seq_kvlen->IsDynamicSequence()) {
        const auto qlen_elems = actual_seq_qlen->GetSequenceElements();
        const auto kvlen_elems = actual_seq_kvlen->GetSequenceElements();
        MS_CHECK_VALUE(!qlen_elems.empty() && !kvlen_elems.empty() && qlen_elems.size() == kvlen_elems.size(),
                       "For " + op_name +
                         ", for TND layout, 'actual_seq_qlen' and 'actual_seq_kvlen' must be provided and have "
                         "same size.");
      }
    } else {
      MS_CHECK_VALUE(sparse_mode_value >= NpuFusionAttentionSparseMode::NPU_FUSION_ATTENTION_NO_MASK &&
                       sparse_mode_value <= NpuFusionAttentionSparseMode::NPU_FUSION_ATTENTION_PREFIX_COMPRESS,
                     "For " + op_name + ", the value of 'sparse_mode' must be in range of [0, 6], but got " +
                       std::to_string(sparse_mode_value) + ".");
    }
  } else {
    *need_retry = true;
  }
}
}  // namespace

int32_t NpuFusionAttentionGradFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                                        const InferInfoPtrList &input_infos) const {
  const auto &op_name = primitive->name();
  const auto &query = input_infos[kNpuFusionAttentionGradQueryIndex];
  const auto &key = input_infos[kNpuFusionAttentionGradKeyIndex];
  const auto &value = input_infos[kNpuFusionAttentionGradValueIndex];
  const auto &dy = input_infos[kNpuFusionAttentionGradDyIndex];
  const auto &head_num = input_infos[kNpuFusionAttentionGradHeadNumIndex];
  const auto &input_layout = input_infos[kNpuFusionAttentionGradInputLayoutIndex];
  const auto &keep_prob = input_infos[kNpuFusionAttentionGradKeepProbIndex];
  const auto &actual_seq_qlen = input_infos[kNpuFusionAttentionGradActualSeqQLenIndex];
  const auto &actual_seq_kvlen = input_infos[kNpuFusionAttentionGradActualSeqKvLenIndex];
  const auto &sparse_mode = input_infos[kNpuFusionAttentionGradSparseModeIndex];

  bool need_retry = false;

  NpuFusionAttentionGradCheckRank(op_name, "query", query);
  NpuFusionAttentionGradCheckRank(op_name, "key", key);
  NpuFusionAttentionGradCheckRank(op_name, "value", value);
  NpuFusionAttentionGradCheckRank(op_name, "dy", dy);
  NpuFusionAttentionGradCheckHeadNum(op_name, head_num, &need_retry);
  NpuFusionAttentionGradCheckKeepProb(op_name, keep_prob, &need_retry);
  const auto layout = NpuFusionAttentionGradParseLayout(op_name, input_layout, &need_retry);
  NpuFusionAttentionGradCheckSparseMode(op_name, sparse_mode, layout, actual_seq_qlen, actual_seq_kvlen, &need_retry);
  return need_retry ? OP_CHECK_RETRY : OP_CHECK_SUCCESS;
}

ShapeArray NpuFusionAttentionGradFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                      const InferInfoPtrList &input_infos) const {
  const auto &op_name = primitive->name();
  ShapeArray out_shapes(kNpuFusionAttentionGradOutputsNum);
  out_shapes[kNpuFusionAttentionGradOutputDqIndex] = input_infos[kNpuFusionAttentionGradQueryIndex]->GetShape();
  out_shapes[kNpuFusionAttentionGradOutputDkIndex] = input_infos[kNpuFusionAttentionGradKeyIndex]->GetShape();
  out_shapes[kNpuFusionAttentionGradOutputDvIndex] = input_infos[kNpuFusionAttentionGradValueIndex]->GetShape();

  ShapeVector dpse_shape = {0};
  const auto &pse = input_infos[kNpuFusionAttentionGradPseIndex];
  if (!pse->IsNone()) {
    dpse_shape = pse->GetShape();
  } else {
    MS_LOG(DEBUG) << "For " << op_name << ", 'pse' is not provided, 'dpse' is an empty tensor.";
  }
  out_shapes[kNpuFusionAttentionGradOutputDpseIndex] = dpse_shape;

  ShapeVector dsink_shape = {0};
  const auto &sink = input_infos[kNpuFusionAttentionGradSinkIndex];
  if (!sink->IsNone()) {
    dsink_shape = sink->GetShape();
  } else {
    MS_LOG(DEBUG) << "For " << op_name << ", 'sink' is not provided, 'dsink' is an empty tensor.";
  }
  out_shapes[kNpuFusionAttentionGradOutputDsinkIndex] = dsink_shape;

  return out_shapes;
}

std::vector<TypeId> NpuFusionAttentionGradFuncImpl::InferType(const PrimitivePtr &primitive,
                                                              const InferInfoPtrList &input_infos) const {
  const auto &op_name = primitive->name();
  const auto query_dtype = input_infos[kNpuFusionAttentionGradQueryIndex]->GetType();
  const auto key_dtype = input_infos[kNpuFusionAttentionGradKeyIndex]->GetType();
  const auto value_dtype = input_infos[kNpuFusionAttentionGradValueIndex]->GetType();

  const std::set<TypeId> valid_types = {kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeBFloat16};
  const std::vector<TypeId> inputs_dtype = {query_dtype, key_dtype, value_dtype};
  MS_CHECK_VALUE(
    std::all_of(inputs_dtype.begin(), inputs_dtype.end(),
                [&valid_types](const TypeId &dtype) { return valid_types.find(dtype) != valid_types.end(); }),
    "For " + op_name + ", the dtypes of 'query', 'key' and 'value' must be in (fp16, fp32, bf16).");

  const auto &atten_mask = input_infos[kNpuFusionAttentionGradAttenMaskIndex];
  if (!atten_mask->IsNone()) {
    const auto atten_mask_type = atten_mask->GetType();
    MS_CHECK_VALUE(atten_mask_type == kNumberTypeBool || atten_mask_type == kNumberTypeUInt8,
                   "For " + op_name + ", the dtype of 'atten_mask' must be bool or uint8, but got " +
                     TypeIdToString(atten_mask_type) + ".");
  }

  TypeId dpse_dtype = query_dtype;
  const auto &pse = input_infos[kNpuFusionAttentionGradPseIndex];
  if (!pse->IsNone()) {
    dpse_dtype = pse->GetType();
  }
  // `dsink` is always float32, matching torch_npu where the sink gradient is accumulated in fp32.
  const TypeId dsink_dtype = kNumberTypeFloat32;

  std::vector<TypeId> out_types(kNpuFusionAttentionGradOutputsNum);
  out_types[kNpuFusionAttentionGradOutputDqIndex] = query_dtype;
  out_types[kNpuFusionAttentionGradOutputDkIndex] = key_dtype;
  out_types[kNpuFusionAttentionGradOutputDvIndex] = value_dtype;
  out_types[kNpuFusionAttentionGradOutputDpseIndex] = dpse_dtype;
  out_types[kNpuFusionAttentionGradOutputDsinkIndex] = dsink_dtype;
  return out_types;
}
}  // namespace ops
}  // namespace mindspore
