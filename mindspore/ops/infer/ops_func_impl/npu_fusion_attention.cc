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

#include "infer/ops_func_impl/npu_fusion_attention.h"

#include <algorithm>
#include <cctype>
#include <optional>
#include <set>
#include <string>

#include "abstract/dshape.h"
#include "include/op_enum.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "ops_utils/op_constants.h"

namespace mindspore {
namespace ops {
namespace {
constexpr int64_t kSoftmaxMaxLastDim = 8;
constexpr size_t kNpuFusionAttentionRank3 = 3;
constexpr size_t kNpuFusionAttentionRank4 = 4;

std::string NpuFusionAttentionToUpper(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return value;
}

std::optional<FASInputLayoutMode> NpuFusionAttentionParseLayout(const std::string &input_layout) {
  const std::string upper_layout = NpuFusionAttentionToUpper(input_layout);
  if (upper_layout == "BSH") {
    return FASInputLayoutMode::BSH;
  } else if (upper_layout == "SBH") {
    return FASInputLayoutMode::SBH;
  } else if (upper_layout == "BNSD") {
    return FASInputLayoutMode::BNSD;
  } else if (upper_layout == "BSND") {
    return FASInputLayoutMode::BSND;
  } else if (upper_layout == "TND") {
    return FASInputLayoutMode::TND;
  }
  return std::nullopt;
}

bool NpuFusionAttentionIsDynamicDim(int64_t dim) { return dim < 0; }

void NpuFusionAttentionCheckRank(const std::string &op_name, const std::string &arg_name, const InferInfoPtr &input) {
  if (input->IsDynamicRank()) {
    return;
  }
  const auto rank = input->GetShape().size();
  MS_CHECK_VALUE(
    rank == kNpuFusionAttentionRank3 || rank == kNpuFusionAttentionRank4,
    "For " + op_name + ", the rank of '" + arg_name + "' must be 3 or 4, but got " + std::to_string(rank) + ".");
}

// The `BNSD` and `BSND` layouts are defined on 4-D tensors only, and `InferShape` reads the value head dim at
// `kIndex3`, so a mismatched rank would read out of bounds.
void NpuFusionAttentionCheckLayoutRank(const std::string &op_name, const std::string &arg_name,
                                       const InferInfoPtr &input, bool rank4_required) {
  if (!rank4_required || input->IsDynamicRank()) {
    return;
  }
  const auto rank = input->GetShape().size();
  MS_CHECK_VALUE(rank == kNpuFusionAttentionRank4, "For " + op_name + ", the rank of '" + arg_name +
                                                     "' must be 4 when 'input_layout' is 'BNSD' or 'BSND', but got " +
                                                     std::to_string(rank) + ".");
}

// `BNSD` and `BSND` take the value head dim from `kIndex3`. `CheckValidation` rejects a lower rank, and the bound
// keeps a direct `InferShape` call from reading past the end of the shape vector.
int64_t NpuFusionAttentionValueHeadDimAt3(const ShapeVector &value_shape) {
  return value_shape.size() > kIndex3 ? value_shape[kIndex3] : abstract::TensorShape::kShapeDimAny;
}

// Computes the value head dim `D2` the same way the torch_npu implementation does.
int64_t NpuFusionAttentionValueHeadDim(int64_t query_h, int64_t key_h, int64_t value_h, int64_t head_num) {
  if (NpuFusionAttentionIsDynamicDim(query_h) || NpuFusionAttentionIsDynamicDim(head_num) || head_num == 0) {
    return abstract::TensorShape::kShapeDimAny;
  }
  const int64_t d = query_h / head_num;
  if (d == 0 || NpuFusionAttentionIsDynamicDim(key_h) || key_h == 0 || NpuFusionAttentionIsDynamicDim(value_h)) {
    return d;
  }
  const int64_t divisor = key_h / d;
  if (divisor == 0) {
    return d;
  }
  return value_h / divisor;
}

// Checks `head_num` when its value is ready, and requests a retry while it is still dynamic.
void NpuFusionAttentionCheckHeadNum(const std::string &op_name, const InferInfoPtr &head_num, bool *need_retry) {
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
void NpuFusionAttentionCheckKeepProb(const std::string &op_name, const InferInfoPtr &keep_prob, bool *need_retry) {
  const auto keep_prob_opt = keep_prob->GetScalarValue<float>();
  if (keep_prob_opt.has_value()) {
    MS_CHECK_VALUE(keep_prob_opt.value() > 0 && keep_prob_opt.value() <= 1,
                   "For " + op_name + ", the value of 'keep_prob' must be in range of (0, 1], but got " +
                     std::to_string(keep_prob_opt.value()) + ".");
  } else {
    *need_retry = true;
  }
}

// Parses and validates `input_layout` and checks the rank of q/k/v accordingly, returning the layout mode.
std::optional<FASInputLayoutMode> NpuFusionAttentionCheckInputLayout(const std::string &op_name,
                                                                     const InferInfoPtr &input_layout,
                                                                     const InferInfoPtr &query, const InferInfoPtr &key,
                                                                     const InferInfoPtr &value, bool *need_retry) {
  const auto input_layout_opt = input_layout->GetScalarValue<std::string>();
  std::optional<FASInputLayoutMode> layout;
  if (input_layout_opt.has_value()) {
    MS_CHECK_VALUE(!input_layout_opt.value().empty(), "For " + op_name + ", 'input_layout' can not be empty.");
    layout = NpuFusionAttentionParseLayout(input_layout_opt.value());
    MS_CHECK_VALUE(layout.has_value(), "For " + op_name +
                                         ", the value of 'input_layout' must be BSH/SBH/BNSD/BSND/TND, but got '" +
                                         input_layout_opt.value() + "'.");
    const bool rank4_required =
      layout.value() == FASInputLayoutMode::BNSD || layout.value() == FASInputLayoutMode::BSND;
    NpuFusionAttentionCheckLayoutRank(op_name, "query", query, rank4_required);
    NpuFusionAttentionCheckLayoutRank(op_name, "key", key, rank4_required);
    NpuFusionAttentionCheckLayoutRank(op_name, "value", value, rank4_required);
  } else {
    *need_retry = true;
  }
  return layout;
}

// Validates `softmax_layout`: only empty or "TND", and "TND" requires the input layout to be TND as well.
void NpuFusionAttentionCheckSoftmaxLayout(const std::string &op_name, const InferInfoPtr &softmax_layout,
                                          const std::optional<FASInputLayoutMode> &layout, bool *need_retry) {
  if (softmax_layout->IsNone()) {
    return;
  }
  const auto softmax_layout_opt = softmax_layout->GetScalarValue<std::string>();
  if (softmax_layout_opt.has_value()) {
    const std::string layout_str = NpuFusionAttentionToUpper(softmax_layout_opt.value());
    MS_CHECK_VALUE(layout_str == "TND" || layout_str.empty(),
                   "For " + op_name + ", the value of 'softmax_layout' only supports 'TND' or empty, but got '" +
                     softmax_layout_opt.value() + "'.");
    const bool layout_is_tnd = layout_str == "TND";
    MS_CHECK_VALUE(!layout_is_tnd || (layout.has_value() && layout.value() == FASInputLayoutMode::TND),
                   "For " + op_name + ", 'softmax_layout' can be 'TND' only when 'input_layout' is 'TND'.");
  } else {
    *need_retry = true;
  }
}

// Validates `sparse_mode` and the TND sequence-length inputs for the given layout.
void NpuFusionAttentionCheckSparseMode(const std::string &op_name, const InferInfoPtr &sparse_mode,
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

int32_t NpuFusionAttentionFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                                    const InferInfoPtrList &input_infos) const {
  const auto &op_name = primitive->name();
  const auto &query = input_infos[kIndex0];
  const auto &key = input_infos[kIndex1];
  const auto &value = input_infos[kIndex2];
  const auto &head_num = input_infos[kIndex3];
  const auto &input_layout = input_infos[kIndex4];
  const auto &keep_prob = input_infos[kIndex9];
  const auto &actual_seq_qlen = input_infos[kIndex14];
  const auto &actual_seq_kvlen = input_infos[kIndex15];
  const auto &sparse_mode = input_infos[kIndex16];
  const auto &softmax_layout = input_infos[kIndex19];

  bool need_retry = false;

  NpuFusionAttentionCheckRank(op_name, "query", query);
  NpuFusionAttentionCheckRank(op_name, "key", key);
  NpuFusionAttentionCheckRank(op_name, "value", value);
  NpuFusionAttentionCheckHeadNum(op_name, head_num, &need_retry);
  NpuFusionAttentionCheckKeepProb(op_name, keep_prob, &need_retry);
  const auto layout = NpuFusionAttentionCheckInputLayout(op_name, input_layout, query, key, value, &need_retry);
  NpuFusionAttentionCheckSoftmaxLayout(op_name, softmax_layout, layout, &need_retry);
  NpuFusionAttentionCheckSparseMode(op_name, sparse_mode, layout, actual_seq_qlen, actual_seq_kvlen, &need_retry);
  return need_retry ? OP_CHECK_RETRY : OP_CHECK_SUCCESS;
}

ShapeArray NpuFusionAttentionFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                  const InferInfoPtrList &input_infos) const {
  const auto &op_name = primitive->name();
  const auto &query = input_infos[kIndex0];
  const auto &key = input_infos[kIndex1];
  const auto &value = input_infos[kIndex2];
  ShapeVector attention_out_shape = query->GetShape();
  ShapeVector softmax_max_shape;
  ShapeVector softmax_out_shape = {0};
  const ShapeVector seed_offset_numels_shape = {};

  const auto any = abstract::TensorShape::kShapeDimAny;
  const auto input_layout_opt = input_infos[kIndex4]->GetScalarValue<std::string>();
  const auto head_num_opt = input_infos[kIndex3]->GetScalarValue<int64_t>();
  // GCC 12 flags the `cond ? optional : std::nullopt` form as maybe-uninitialized (-Werror); assign instead.
  std::optional<FASInputLayoutMode> layout;
  if (input_layout_opt.has_value()) {
    layout = NpuFusionAttentionParseLayout(input_layout_opt.value());
  }
  if (query->IsDynamicRank() || key->IsDynamicRank() || value->IsDynamicRank() || !layout.has_value()) {
    const ShapeVector any_rank = {any};
    return {any_rank,
            any_rank,
            any_rank,
            softmax_out_shape,
            seed_offset_numels_shape,
            seed_offset_numels_shape,
            seed_offset_numels_shape};
  }

  const auto &query_shape = query->GetShape();
  const auto &key_shape = key->GetShape();
  const auto &value_shape = value->GetShape();
  const auto head_num_value = head_num_opt.has_value() ? head_num_opt.value() : int64_t(-1);

  int64_t b = any;
  int64_t s0 = any;
  int64_t s1 = any;
  int64_t n = any;
  int64_t d2 = any;
  int64_t t = any;
  switch (layout.value()) {
    case FASInputLayoutMode::BSH: {
      b = query_shape[kIndex0];
      s0 = query_shape[kIndex1];
      s1 = key_shape[kIndex1];
      d2 =
        NpuFusionAttentionValueHeadDim(query_shape[kIndex2], key_shape[kIndex2], value_shape[kIndex2], head_num_value);
      attention_out_shape = {b, s0, (d2 >= 0 && head_num_value >= 0) ? head_num_value * d2 : any};
      break;
    }
    case FASInputLayoutMode::SBH: {
      b = query_shape[kIndex1];
      s0 = query_shape[kIndex0];
      s1 = key_shape[kIndex0];
      d2 =
        NpuFusionAttentionValueHeadDim(query_shape[kIndex2], key_shape[kIndex2], value_shape[kIndex2], head_num_value);
      attention_out_shape = {s0, b, (d2 >= 0 && head_num_value >= 0) ? head_num_value * d2 : any};
      break;
    }
    case FASInputLayoutMode::BNSD: {
      b = query_shape[kIndex0];
      n = query_shape[kIndex1];
      s0 = query_shape[kIndex2];
      s1 = key_shape[kIndex2];
      d2 = NpuFusionAttentionValueHeadDimAt3(value_shape);
      attention_out_shape = {b, n, s0, d2};
      break;
    }
    case FASInputLayoutMode::BSND: {
      b = query_shape[kIndex0];
      s0 = query_shape[kIndex1];
      n = query_shape[kIndex2];
      s1 = key_shape[kIndex1];
      d2 = NpuFusionAttentionValueHeadDimAt3(value_shape);
      attention_out_shape = {b, s0, n, d2};
      break;
    }
    case FASInputLayoutMode::TND: {
      t = query_shape[kIndex0];
      n = query_shape[kIndex1];
      d2 = value_shape[kIndex2];
      attention_out_shape = {t, n, d2};
      break;
    }
    default:
      MS_EXCEPTION(ValueError) << "For " << op_name << ", the value of 'input_layout' must be BSH/SBH/BNSD/BSND/TND.";
  }

  if (layout.value() == FASInputLayoutMode::TND) {
    softmax_max_shape = {t, n, kSoftmaxMaxLastDim};
  } else {
    softmax_max_shape = {b, head_num_value, s0, kSoftmaxMaxLastDim};
  }
  MS_LOG(DEBUG) << "For " << op_name << ", attention_out shape: " << ShapeVectorToString(attention_out_shape)
                << ", softmax_max shape: " << ShapeVectorToString(softmax_max_shape) << ", s1: " << s1;
  return {attention_out_shape,      softmax_max_shape,        softmax_max_shape,       softmax_out_shape,
          seed_offset_numels_shape, seed_offset_numels_shape, seed_offset_numels_shape};
}

std::vector<TypeId> NpuFusionAttentionFuncImpl::InferType(const PrimitivePtr &primitive,
                                                          const InferInfoPtrList &input_infos) const {
  const auto &op_name = primitive->name();
  const auto query_dtype = input_infos[kIndex0]->GetType();
  const auto key_dtype = input_infos[kIndex1]->GetType();
  const auto value_dtype = input_infos[kIndex2]->GetType();

  const std::set<TypeId> valid_types = {kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeBFloat16};
  const std::vector<TypeId> inputs_dtype = {query_dtype, key_dtype, value_dtype};
  MS_CHECK_VALUE(
    std::all_of(inputs_dtype.begin(), inputs_dtype.end(),
                [&valid_types](const TypeId &dtype) { return valid_types.find(dtype) != valid_types.end(); }),
    "For " + op_name + ", the dtypes of 'query', 'key' and 'value' must be in (fp16, fp32, bf16).");

  const auto &atten_mask = input_infos[kIndex7];
  if (!atten_mask->IsNone()) {
    const auto atten_mask_type = atten_mask->GetType();
    MS_CHECK_VALUE(atten_mask_type == kNumberTypeBool || atten_mask_type == kNumberTypeUInt8,
                   "For " + op_name + ", the dtype of 'atten_mask' must be bool or uint8, but got " +
                     TypeIdToString(atten_mask_type) + ".");
  }

  return {query_dtype,      kNumberTypeFloat32, kNumberTypeFloat32, query_dtype,
          kNumberTypeInt64, kNumberTypeInt64,   kNumberTypeInt64};
}
}  // namespace ops
}  // namespace mindspore
