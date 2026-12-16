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

#ifndef MINDSPORE_OPS_INFER_OPS_FUNC_IMPL_NPU_FUSION_ATTENTION_H_
#define MINDSPORE_OPS_INFER_OPS_FUNC_IMPL_NPU_FUSION_ATTENTION_H_

#include <cstdint>
#include <vector>
#include "ops/ops_func_impl/op_func_impl.h"

namespace mindspore {
namespace ops {
// Mirrors the torch_npu `npu_fusion_attention` sparse_mode enumeration.
enum NpuFusionAttentionSparseMode : int64_t {
  NPU_FUSION_ATTENTION_NO_MASK = 0,
  NPU_FUSION_ATTENTION_ALL_MASK,
  NPU_FUSION_ATTENTION_LEFT_UP_CAUSAL,
  NPU_FUSION_ATTENTION_RIGHT_DOWN_CAUSAL,
  NPU_FUSION_ATTENTION_BAND,
  NPU_FUSION_ATTENTION_PREFIX,
  NPU_FUSION_ATTENTION_PREFIX_COMPRESS,
  NPU_FUSION_ATTENTION_RIGHT_DOWN_CAUSAL_BAND,
  NPU_FUSION_ATTENTION_BAND_LEFT_UP_CAUSAL
};

class OPS_API NpuFusionAttentionFuncImpl : public OpFuncImpl {
 public:
  ShapeArray InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override;
  std::vector<TypeId> InferType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override;
  int32_t CheckValidation(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override;
  bool GeneralInferRegistered() const override { return true; };
};
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_OPS_INFER_OPS_FUNC_IMPL_NPU_FUSION_ATTENTION_H_
